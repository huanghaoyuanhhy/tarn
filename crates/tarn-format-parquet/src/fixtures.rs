//! In-process Parquet test fixtures, generated with the `parquet` crate's own
//! writer so the scanner is exercised against real bytes (search design §12):
//! dictionary/RLE and plain encodings, null scalars, null/empty vectors,
//! multiple row groups, page indexes on and off. Columns carry the stable
//! field ids Iceberg embeds, because the scanner projects by id.
//!
//! Enabled by the `test-fixtures` feature; never compiled into production
//! builds.

use bytes::Bytes;
use parquet::basic::{Compression, LogicalType, Repetition, Type as PhysicalType};
use parquet::data_type::ByteArray;
use parquet::file::properties::{EnabledStatistics, WriterProperties, WriterVersion};
use parquet::file::reader::{FileReader, SerializedFileReader};
use parquet::file::writer::SerializedFileWriter;
use parquet::schema::types::Type;

/// A scalar column's typed values (one entry per row; `None` = null).
#[derive(Clone, Debug)]
pub enum ScalarValues {
    Bool(Vec<Option<bool>>),
    Int32(Vec<Option<i32>>),
    Int64(Vec<Option<i64>>),
    Float32(Vec<Option<f32>>),
    Float64(Vec<Option<f64>>),
    String(Vec<Option<String>>),
}

impl ScalarValues {
    #[allow(clippy::unused_self)]
    fn len(&self) -> usize {
        match self {
            Self::Bool(values) => values.len(),
            Self::Int32(values) => values.len(),
            Self::Int64(values) => values.len(),
            Self::Float32(values) => values.len(),
            Self::Float64(values) => values.len(),
            Self::String(values) => values.len(),
        }
    }

    fn repetition(nullable: bool) -> Repetition {
        if nullable {
            Repetition::OPTIONAL
        } else {
            Repetition::REQUIRED
        }
    }

    fn schema_field(&self, id: i32, name: &str, nullable: bool) -> Type {
        let builder = |physical, logical: Option<LogicalType>| {
            Type::primitive_type_builder(name, physical)
                .with_repetition(Self::repetition(nullable))
                .with_logical_type(logical)
                .with_id(Some(id))
                .build()
                .expect("scalar field builds")
        };
        match self {
            Self::Bool(_) => builder(PhysicalType::BOOLEAN, None),
            Self::Int32(_) => builder(PhysicalType::INT32, None),
            Self::Int64(_) => builder(PhysicalType::INT64, None),
            Self::Float32(_) => builder(PhysicalType::FLOAT, None),
            Self::Float64(_) => builder(PhysicalType::DOUBLE, None),
            Self::String(_) => builder(PhysicalType::BYTE_ARRAY, Some(LogicalType::String)),
        }
    }
}

/// One named scalar column. `id` is the stable field id the footer embeds —
/// the identity the scanner resolves against.
#[derive(Clone, Debug)]
pub struct FixtureColumn {
    pub id: i32,
    pub name: String,
    pub values: ScalarValues,
    /// Nullability in the Parquet schema; a required column must not carry
    /// nulls.
    pub nullable: bool,
}

/// The vector column: one row per entry — `None` = null list, `Some(vec![])` =
/// empty list, `Some(vec)` = a vector (elements may be null in the fixture
/// model only when `element_nullable`; a null element invalidates the row).
/// `id` is the outer LIST group's stable field id; the element leaf stays
/// untagged, because the reader never resolves element identities.
#[derive(Clone, Debug)]
pub struct FixtureVector {
    pub id: i32,
    pub name: String,
    pub rows: Vec<Option<Vec<Option<f32>>>>,
}

/// A Parquet file to write: scalar columns, an optional 3-level list<float>
/// vector column, and explicit row-group boundaries.
#[derive(Clone, Debug, Default)]
pub struct ParquetFixture {
    pub columns: Vec<FixtureColumn>,
    pub vector: Option<FixtureVector>,
    /// Row-group sizes in row order; the total must cover all rows.
    pub row_groups: Vec<usize>,
    /// Parquet writer version (1.0 vs 2.0 data pages).
    pub writer_version: Option<WriterVersion>,
    /// Dictionary encoding on/off.
    pub dictionary: bool,
    /// Page/offset index presence.
    pub statistics: Option<EnabledStatistics>,
    /// Maximum byte length of footer min/max values.
    pub statistics_truncate_length: Option<usize>,
    /// Write no offset index. The writer only honors this when page
    /// statistics are off (its own override rules), so pair it with
    /// `statistics: Some(EnabledStatistics::Chunk)`.
    pub offset_index_disabled: bool,
}

impl ParquetFixture {
    #[must_use]
    pub fn num_rows(&self) -> usize {
        self.columns
            .first()
            .map(|column| column.values.len())
            .or_else(|| self.vector.as_ref().map(|vector| vector.rows.len()))
            .unwrap_or(0)
    }

    /// Serialize the fixture as a Parquet file.
    ///
    /// # Panics
    /// Panics on writer failures; fixtures are expected to be infallible.
    #[must_use]
    pub fn write(&self) -> Vec<u8> {
        let mut properties = WriterProperties::builder()
            .set_dictionary_enabled(self.dictionary)
            .set_compression(Compression::SNAPPY);
        if let Some(version) = self.writer_version {
            properties = properties.set_writer_version(version);
        }
        if let Some(statistics) = self.statistics {
            properties = properties.set_statistics_enabled(statistics);
        }
        if let Some(length) = self.statistics_truncate_length {
            properties = properties.set_statistics_truncate_length(Some(length));
        }
        if self.offset_index_disabled {
            properties = properties.set_offset_index_disabled(true);
        }
        let properties = std::sync::Arc::new(properties.build());

        let mut fields: Vec<Type> = self
            .columns
            .iter()
            .map(|column| {
                column
                    .values
                    .schema_field(column.id, &column.name, column.nullable)
            })
            .collect();
        if let Some(vector) = &self.vector {
            fields.push(vector.schema_field());
        }
        let schema = Type::group_type_builder("schema")
            .with_repetition(Repetition::REQUIRED)
            .with_fields(fields.into_iter().map(std::sync::Arc::new).collect())
            .build()
            .expect("schema builds");

        let mut out = Vec::new();
        let mut writer =
            SerializedFileWriter::new(&mut out, std::sync::Arc::new(schema), properties)
                .expect("writer opens");

        let mut start = 0usize;
        for size in &self.row_groups {
            let end = (start + size).min(self.num_rows());
            if end > start {
                write_row_group(&mut writer, self, start..end).expect("row group writes");
            }
            start = end;
        }
        writer.finish().expect("writer finishes");
        drop(writer);
        out
    }
}

fn write_row_group(
    writer: &mut SerializedFileWriter<&mut Vec<u8>>,
    fixture: &ParquetFixture,
    range: std::ops::Range<usize>,
) -> parquet::errors::Result<()> {
    let mut row_group = writer.next_row_group()?;
    for column in &fixture.columns {
        let Some(mut cell) = row_group.next_column()? else {
            break;
        };
        write_scalar(&mut cell, column, range.clone())?;
        cell.close()?;
    }
    if let Some(vector) = &fixture.vector
        && let Some(mut cell) = row_group.next_column()?
    {
        write_vector(&mut cell, vector, range.clone())?;
        cell.close()?;
    }
    row_group.close()?;
    Ok(())
}

fn write_scalar(
    cell: &mut parquet::file::writer::SerializedColumnWriter<'_>,
    column: &FixtureColumn,
    range: std::ops::Range<usize>,
) -> parquet::errors::Result<()> {
    use parquet::column::writer::ColumnWriterImpl;
    macro_rules! write_typed {
        ($t:ty, $variant:path) => {{
            let $variant(values) = &column.values else {
                unreachable!("variant matches schema field")
            };
            let slice = &values[range.clone()];
            if column.nullable {
                let values: Vec<_> = slice.iter().filter_map(|value| *value).collect();
                let defs: Vec<i16> = slice
                    .iter()
                    .map(|value| i16::from(value.is_some()))
                    .collect();
                let writer: &mut ColumnWriterImpl<$t> = cell.typed::<$t>();
                writer.write_batch(&values, Some(&defs), None)?;
            } else {
                let values: Vec<_> = slice.iter().map(|value| value.unwrap()).collect();
                let writer: &mut ColumnWriterImpl<$t> = cell.typed::<$t>();
                writer.write_batch(&values, None, None)?;
            }
        }};
    }
    match &column.values {
        ScalarValues::Bool(_) => write_typed!(parquet::data_type::BoolType, ScalarValues::Bool),
        ScalarValues::Int32(_) => write_typed!(parquet::data_type::Int32Type, ScalarValues::Int32),
        ScalarValues::Int64(_) => write_typed!(parquet::data_type::Int64Type, ScalarValues::Int64),
        ScalarValues::Float32(_) => {
            write_typed!(parquet::data_type::FloatType, ScalarValues::Float32);
        }
        ScalarValues::Float64(_) => {
            write_typed!(parquet::data_type::DoubleType, ScalarValues::Float64);
        }
        ScalarValues::String(_) => {
            let ScalarValues::String(values) = &column.values else {
                unreachable!("variant matches schema field")
            };
            let slice = &values[range.clone()];
            if column.nullable {
                let values: Vec<ByteArray> = slice
                    .iter()
                    .filter_map(|value| value.as_ref())
                    .map(|value| ByteArray::from(value.as_bytes()))
                    .collect();
                let defs: Vec<i16> = slice
                    .iter()
                    .map(|value| i16::from(value.is_some()))
                    .collect();
                let writer: &mut ColumnWriterImpl<parquet::data_type::ByteArrayType> =
                    cell.typed::<parquet::data_type::ByteArrayType>();
                writer.write_batch(&values, Some(&defs), None)?;
            } else {
                let values: Vec<ByteArray> = slice
                    .iter()
                    .map(|value| ByteArray::from(value.as_ref().unwrap().as_bytes()))
                    .collect();
                let writer: &mut ColumnWriterImpl<parquet::data_type::ByteArrayType> =
                    cell.typed::<parquet::data_type::ByteArrayType>();
                writer.write_batch(&values, None, None)?;
            }
        }
    }
    Ok(())
}

/// Write the vector column of one row group as the standard 3-level LIST:
/// `optional group <name> (LIST) { repeated group list { optional element } }`.
/// Definition levels: null list 0, empty list 2, null element 2, value 3.
fn write_vector(
    cell: &mut parquet::file::writer::SerializedColumnWriter<'_>,
    vector: &FixtureVector,
    range: std::ops::Range<usize>,
) -> parquet::errors::Result<()> {
    let mut values: Vec<f32> = Vec::new();
    let mut defs: Vec<i16> = Vec::new();
    let mut reps: Vec<i16> = Vec::new();
    for row in &vector.rows[range] {
        match row {
            // Null list: the outer optional is undefined.
            None => {
                defs.push(0);
                reps.push(0);
            }
            // Empty list: the list group is defined, no element entries.
            Some(elements) if elements.is_empty() => {
                defs.push(2);
                reps.push(0);
            }
            Some(elements) => {
                for (index, element) in elements.iter().enumerate() {
                    defs.push(if element.is_some() { 3 } else { 2 });
                    reps.push(i16::from(index > 0));
                    if let Some(value) = element {
                        values.push(*value);
                    }
                }
            }
        }
    }
    let writer: &mut parquet::column::writer::ColumnWriterImpl<parquet::data_type::FloatType> =
        cell.typed::<parquet::data_type::FloatType>();
    writer.write_batch(&values, Some(&defs), Some(&reps))?;
    Ok(())
}

impl FixtureVector {
    /// The 3-level LIST schema field, tagged with the column's field id. The
    /// element leaf stays untagged: the reader resolves vectors by the
    /// column's id and never by the element's.
    fn schema_field(&self) -> Type {
        let element = Type::primitive_type_builder("element", PhysicalType::FLOAT)
            .with_repetition(Repetition::OPTIONAL)
            .build()
            .expect("element builds");
        let list = Type::group_type_builder("list")
            .with_repetition(Repetition::REPEATED)
            .with_fields(vec![std::sync::Arc::new(element)])
            .build()
            .expect("list builds");
        Type::group_type_builder(&self.name)
            .with_repetition(Repetition::OPTIONAL)
            .with_logical_type(Some(LogicalType::List))
            .with_id(Some(self.id))
            .with_fields(vec![std::sync::Arc::new(list)])
            .build()
            .expect("list field builds")
    }
}

/// Read a fixture back through the `parquet` crate's own `SerializedFileReader`
/// — the oracle's independent decode path: single thread, no pruning, no late
/// materialization, none of the engine's chunk plumbing.
///
/// # Panics
/// Panics on reader failures; fixtures are expected to be infallible.
#[must_use]
pub fn read_fixture(bytes: &[u8]) -> FixtureRows {
    use parquet::column::reader::get_typed_column_reader;

    let reader = SerializedFileReader::new(Bytes::from(bytes.to_vec())).expect("fixture reads");
    let mut rows = FixtureRows::default();
    for row_group in 0..reader.metadata().num_row_groups() {
        let metadata = reader.metadata().row_group(row_group);
        let rg = reader.get_row_group(row_group).expect("row group opens");
        for index in 0..metadata.num_columns() {
            let column = metadata.column(index);
            let parts = column.column_descr().path().parts();
            let count = usize::try_from(column.num_values()).expect("fixture value count");
            if parts.len() == 3 {
                // The 3-level list: value entries sit at max_def, any lower
                // entry (null list, empty marker, null element) invalidates.
                let mut defs = Some(Vec::new());
                let mut reps = Some(Vec::new());
                let mut values: Vec<f32> = Vec::new();
                let mut typed = get_typed_column_reader::<parquet::data_type::FloatType>(
                    rg.get_column_reader(index).expect("column exists"),
                );
                typed
                    .read_records(count, defs.as_mut(), reps.as_mut(), &mut values)
                    .expect("vector column drains");
                rows.vectors
                    .entry(parts[0].clone())
                    .or_default()
                    .extend(reconstruct_vectors(
                        &defs.expect("list defs"),
                        &reps.expect("list reps"),
                        &values,
                    ));
                continue;
            }
            let name = parts[0].clone();
            let max_def = column.column_descr().max_def_level();
            let row_count = usize::try_from(metadata.num_rows()).expect("fixture row count");
            let mut defs = (max_def > 0).then(Vec::new);
            macro_rules! drain_scalar {
                ($t:ty, $to_json:expr) => {{
                    let mut values: Vec<<$t as parquet::data_type::DataType>::T> = Vec::new();
                    let mut typed = get_typed_column_reader::<$t>(
                        rg.get_column_reader(index).expect("column exists"),
                    );
                    typed
                        .read_records(count, defs.as_mut(), None, &mut values)
                        .expect("scalar column drains");
                    let defs = defs.clone().unwrap_or_default();
                    let mut column_rows = Vec::with_capacity(row_count);
                    let mut cursor = 0usize;
                    for row in 0..row_count {
                        let present =
                            max_def == 0 || defs.get(row).is_some_and(|def| *def == max_def);
                        if present {
                            let raw = values.get(cursor).cloned();
                            cursor += 1;
                            column_rows.push(raw.map($to_json));
                        } else {
                            column_rows.push(None);
                        }
                    }
                    column_rows
                }};
            }
            let column_rows = match column.column_type() {
                PhysicalType::BOOLEAN => {
                    drain_scalar!(parquet::data_type::BoolType, |v: bool| serde_json::json!(v))
                }
                PhysicalType::INT32 => {
                    drain_scalar!(parquet::data_type::Int32Type, |v: i32| serde_json::json!(v))
                }
                PhysicalType::INT64 => {
                    drain_scalar!(parquet::data_type::Int64Type, |v: i64| serde_json::json!(v))
                }
                PhysicalType::FLOAT => drain_scalar!(
                    parquet::data_type::FloatType,
                    |v: f32| serde_json::json!(f64::from(v))
                ),
                PhysicalType::DOUBLE => {
                    drain_scalar!(parquet::data_type::DoubleType, |v: f64| serde_json::json!(
                        v
                    ))
                }
                PhysicalType::BYTE_ARRAY => drain_scalar!(
                    parquet::data_type::ByteArrayType,
                    |v: ByteArray| serde_json::json!(
                        String::from_utf8(v.data().to_vec()).expect("fixture utf8")
                    )
                ),
                other => panic!("fixture column type {other:?} unsupported"),
            };
            rows.scalars.entry(name).or_default().extend(column_rows);
        }
    }
    rows
}

/// The oracle's row model: every column of every row group, aligned by row.
#[derive(Default, Debug)]
pub struct FixtureRows {
    pub scalars: std::collections::BTreeMap<String, Vec<Option<serde_json::Value>>>,
    pub vectors: std::collections::BTreeMap<String, Vec<Option<Vec<f32>>>>,
}

/// Reconstruct per-row vectors from raw def/rep/value streams (the oracle's
/// own decoder, independent of the engine's): `rep == 0` starts a row, `def
/// == 3` values count, any lower entry marks the row unusable.
fn reconstruct_vectors(defs: &[i16], reps: &[i16], values: &[f32]) -> Vec<Option<Vec<f32>>> {
    let mut rows: Vec<Option<Vec<f32>>> = Vec::new();
    let mut cursor = 0usize;
    let mut current: Option<Vec<f32>> = None;
    let mut current_valid = false;
    for (index, rep) in reps.iter().enumerate() {
        if *rep == 0 {
            if current.is_some() {
                rows.push(current_valid.then(|| current.take().unwrap_or_default()));
            }
            current = Some(Vec::new());
            current_valid = true;
        }
        if defs[index] == 3 {
            current.as_mut().unwrap().push(values[cursor]);
            cursor += 1;
        } else {
            current_valid = false;
        }
    }
    if current.is_some() {
        rows.push(current_valid.then(|| current.unwrap()));
    }
    rows
}
