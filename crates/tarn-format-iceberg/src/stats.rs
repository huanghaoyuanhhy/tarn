//! Normalizing Iceberg schemas and manifest statistics into the format-neutral
//! vocabulary the query layer consumes. Field ids carry through untouched:
//! they are the identity the read contract projects by.

use std::collections::{BTreeMap, HashMap, HashSet};

use iceberg::spec::{DataFile, Datum, PrimitiveType, Schema as IcebergSchema, Type};
use tarn_core::data::FileStatistics;
use tarn_core::schema::{DataType, Field, FieldId, Schema};

use crate::error::{ReaderError, Result};

/// Map an Iceberg schema onto the format-neutral schema vocabulary, keeping
/// each field's stable id — the identity files and manifests resolve by.
///
/// Only the primitive types Tarn's search pipeline understands are mapped,
/// plus `list<T>` for vector columns (the element type recurses, so
/// `list<float>` becomes `Float32` inside a [`DataType::List`]). Anything
/// else — timestamps, decimals, maps, structs — is rejected explicitly
/// instead of being silently mistyped.
///
/// # Errors
/// `ReaderError::Unsupported` for field types outside the mapped subset and
/// `ReaderError::Corrupt` for a non-positive field id.
pub fn normalize_schema(schema: &IcebergSchema) -> Result<Schema> {
    let fields = schema
        .as_struct()
        .fields()
        .iter()
        .map(normalize_field)
        .collect::<Result<Vec<_>>>()?;
    Ok(Schema { fields })
}

fn normalize_field(field: &iceberg::spec::NestedFieldRef) -> Result<Field> {
    if field.id <= 0 {
        return Err(ReaderError::Corrupt(format!(
            "field `{}` has id {}; field ids must be positive",
            field.name, field.id
        )));
    }
    let data_type = normalize_type(&field.field_type)?;
    Ok(Field {
        id: FieldId(field.id),
        name: field.name.clone(),
        data_type,
        nullable: !field.required,
    })
}

fn normalize_type(field_type: &Type) -> Result<DataType> {
    match field_type {
        Type::Primitive(primitive) => normalize_primitive(primitive),
        Type::List(list) => Ok(DataType::List {
            element: Box::new(normalize_type(&list.element_field.field_type)?),
        }),
        Type::Struct(_) | Type::Map(_) => Err(ReaderError::Unsupported(format!(
            "field type `{field_type:?}` has no format-neutral mapping"
        ))),
    }
}

fn normalize_primitive(primitive: &PrimitiveType) -> Result<DataType> {
    let data_type = match primitive {
        PrimitiveType::Boolean => DataType::Boolean,
        PrimitiveType::Int => DataType::Int32,
        PrimitiveType::Long => DataType::Int64,
        PrimitiveType::Float => DataType::Float32,
        PrimitiveType::Double => DataType::Float64,
        PrimitiveType::String => DataType::String,
        other => {
            return Err(ReaderError::Unsupported(format!(
                "primitive type `{other:?}` has no format-neutral mapping"
            )));
        }
    };
    Ok(data_type)
}

/// Extract per-file statistics for the schema's top-level fields.
///
/// Bounds are keyed by field id in the manifest and stay keyed by field id
/// here — the identity that survives renames and same-named re-adds. Bounds
/// for ids outside the schema's top-level fields (nested element ids, fields
/// the current schema dropped) are dropped: the pruning layer only reasons
/// over fields the snapshot schema carries.
#[must_use]
pub fn normalize_statistics(data_file: &DataFile, schema: &IcebergSchema) -> FileStatistics {
    let ids: HashSet<i32> = schema
        .as_struct()
        .fields()
        .iter()
        .map(|field| field.id)
        .collect();
    FileStatistics {
        lower_bounds: bounds_map(data_file.lower_bounds(), &ids),
        upper_bounds: bounds_map(data_file.upper_bounds(), &ids),
        null_counts: data_file
            .null_value_counts()
            .iter()
            .filter(|(id, _)| ids.contains(id))
            .map(|(id, count)| (FieldId(*id), *count))
            .collect(),
    }
}

fn bounds_map(
    bounds: &HashMap<i32, Datum>,
    ids: &HashSet<i32>,
) -> BTreeMap<FieldId, serde_json::Value> {
    bounds
        .iter()
        .filter(|(id, _)| ids.contains(id))
        .filter_map(|(id, datum)| datum_to_json(datum).map(|value| (FieldId(*id), value)))
        .collect()
}

/// Encode a bound as a JSON scalar; bounds that do not map cleanly (NaN,
/// above-max sentinels) are dropped rather than approximated.
fn datum_to_json(datum: &Datum) -> Option<serde_json::Value> {
    if datum.is_nan() {
        return None;
    }
    // `Datum` serializes as `{"type": ..., "literal": ...}`; the literal is
    // the JSON scalar the pruning layer consumes.
    match serde_json::to_value(datum) {
        Ok(value) => value.get("literal").cloned(),
        Err(_) => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use iceberg::spec::{DataFileBuilder, DataFileFormat, NestedField};

    fn schema_of(field_type: Type) -> Schema {
        let iceberg_schema = IcebergSchema::builder()
            .with_fields([NestedField::optional(1, "value", field_type).into()])
            .build()
            .expect("test schema builds");
        normalize_schema(&iceberg_schema).expect("mapped schema")
    }

    #[test]
    fn primitives_and_lists_map_onto_the_neutral_vocabulary() {
        assert_eq!(
            schema_of(Type::Primitive(PrimitiveType::Long)).fields[0].data_type,
            DataType::Int64
        );
        assert_eq!(
            schema_of(Type::Primitive(PrimitiveType::Float)).fields[0].data_type,
            DataType::Float32
        );
        let list = Type::List(iceberg::spec::ListType {
            element_field: NestedField::list_element(
                2,
                Type::Primitive(PrimitiveType::Float),
                false,
            )
            .into(),
        });
        assert_eq!(
            schema_of(list).fields[0].data_type,
            DataType::List {
                element: Box::new(DataType::Float32),
            }
        );
    }

    #[test]
    fn unmapped_types_are_rejected_explicitly() {
        for field_type in [
            Type::Primitive(PrimitiveType::Timestamp),
            Type::Primitive(PrimitiveType::Decimal {
                precision: 10,
                scale: 2,
            }),
            Type::Struct(iceberg::spec::StructType::new(Vec::new())),
            Type::Map(iceberg::spec::MapType::new(
                std::sync::Arc::new(iceberg::spec::NestedField::map_key_element(
                    2,
                    Type::Primitive(PrimitiveType::Long),
                )),
                std::sync::Arc::new(iceberg::spec::NestedField::map_value_element(
                    3,
                    Type::Primitive(PrimitiveType::Long),
                    true,
                )),
            )),
        ] {
            let iceberg_schema = IcebergSchema::builder()
                .with_fields([NestedField::optional(1, "value", field_type).into()])
                .build()
                .expect("test schema builds");
            let error = normalize_schema(&iceberg_schema).expect_err("unmapped type");
            assert!(matches!(error, ReaderError::Unsupported(_)), "{error}");
        }
    }

    #[test]
    fn bounds_outside_the_named_schema_are_dropped() {
        let iceberg_schema = IcebergSchema::builder()
            .with_fields([
                NestedField::optional(1, "value", Type::Primitive(PrimitiveType::Long)).into(),
            ])
            .build()
            .expect("test schema builds");
        let lower = HashMap::from([(1, Datum::long(2)), (99, Datum::long(7))]);
        let data_file = DataFileBuilder::default()
            .content(iceberg::spec::DataContentType::Data)
            .file_path("s3://bucket/data/part.parquet".to_string())
            .file_format(DataFileFormat::Parquet)
            .record_count(1)
            .file_size_in_bytes(10)
            .lower_bounds(lower)
            .build()
            .expect("data file builds");
        let statistics = normalize_statistics(&data_file, &iceberg_schema);
        assert_eq!(
            statistics.lower_bounds.get(&FieldId(1)),
            Some(&serde_json::json!(2))
        );
        assert_eq!(
            statistics.lower_bounds.len(),
            1,
            "field 99 is outside the schema"
        );
    }

    #[test]
    fn schemas_keep_field_ids_and_reject_non_positive_ones() {
        let iceberg_schema = IcebergSchema::builder()
            .with_fields([
                NestedField::optional(7, "value", Type::Primitive(PrimitiveType::Long)).into(),
            ])
            .build()
            .expect("test schema builds");
        let schema = normalize_schema(&iceberg_schema).expect("mapped schema");
        assert_eq!(schema.fields[0].id, FieldId(7));

        let zero = IcebergSchema::builder()
            .with_fields([
                NestedField::optional(0, "value", Type::Primitive(PrimitiveType::Long)).into(),
            ])
            .build()
            .expect("test schema builds");
        let error = normalize_schema(&zero).expect_err("non-positive id");
        assert!(matches!(error, ReaderError::Corrupt(_)), "{error}");
    }
}
