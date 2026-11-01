//! Planning (search design §5): validation and reduction before any byte is
//! fetched. Every failure here is request-level (400): unknown fields, bad
//! literals, malformed AST structure, unresolvable id column.

// Coercing a JSON literal to a field's type narrows by the schema's declared
// type (int64->int32, f64->f32); the value is validated or rejected first.
#![allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]

use tarn_core::query::{Filter, SearchQuery};
use tarn_core::schema::{DataType, Schema};

use crate::error::SearchError;
use crate::filter::{CompiledFilter, LiteralValue};
use crate::source::ScanSource;

/// The resolved id column of a plan (search design §9).
#[derive(Clone, Debug, PartialEq)]
pub enum IdColumn {
    /// An explicit `MountSpec.id_column` or the default first non-nullable
    /// string field; the name the projection fetches.
    Field(String),
    /// No usable column: the hit id is the row locator `"{file}#{row}"`.
    Locator,
}

/// A validated, reduced plan: compiled filter, the columns each phase needs,
/// and the resolved id column.
#[derive(Clone, Debug)]
pub struct SearchPlan {
    pub filter: Option<CompiledFilter>,
    /// Distinct scalar columns the filter reads (the scan's filter pass).
    pub filter_columns: Vec<String>,
    /// Payload columns the projection fetches (the request's `columns`).
    pub projection_columns: Vec<String>,
    pub id_column: IdColumn,
    pub top_k: usize,
    pub query: Vec<f32>,
}

/// Validate the query against the snapshot schema and reduce it to a plan.
///
/// # Errors
/// [`SearchError::InvalidInput`] for unknown filter fields or columns,
/// non-coercible literals, comparisons on non-scalar fields, and an id column
/// that is not a string field.
pub fn plan(source: &ScanSource, query: &SearchQuery) -> Result<SearchPlan, SearchError> {
    let invalid = |detail: String| SearchError::InvalidInput(detail);

    let field_of = |name: &str| {
        source
            .schema
            .fields
            .iter()
            .find(|field| field.name == name)
            .ok_or_else(|| {
                invalid(format!(
                    "field `{name}` is not in the table schema; known fields: {}",
                    field_names(&source.schema)
                ))
            })
    };

    let filter = match &query.filter {
        Some(filter) => Some(compile_filter(filter, &source.schema)?),
        None => None,
    };
    let mut filter_columns: Vec<String> = Vec::new();
    collect_filter_columns(filter.as_ref(), &mut filter_columns);

    for column in &query.columns {
        let field = field_of(column)?;
        if is_list(&field.data_type) {
            return Err(invalid(format!(
                "column `{column}` is a list field; only scalar columns can be projected"
            )));
        }
    }

    let id_column = match &source.spec.id_column {
        Some(name) => {
            let field = field_of(name)?;
            if field.data_type != DataType::String {
                return Err(invalid(format!(
                    "id column `{name}` must be a string field, found {}",
                    type_description(&field.data_type)
                )));
            }
            IdColumn::Field(name.clone())
        }
        None => {
            match source
                .schema
                .fields
                .iter()
                .find(|field| !field.nullable && field.data_type == DataType::String)
                .map(|field| field.name.clone())
            {
                Some(name) => IdColumn::Field(name),
                None => IdColumn::Locator,
            }
        }
    };

    Ok(SearchPlan {
        filter,
        filter_columns,
        projection_columns: query.columns.clone(),
        id_column,
        top_k: query.top_k.get(),
        query: query.vector.clone(),
    })
}

fn compile_filter(filter: &Filter, schema: &Schema) -> Result<CompiledFilter, SearchError> {
    let invalid = |detail: String| SearchError::InvalidInput(detail);
    let field_of = |name: &str| {
        schema.fields.iter().find(|field| field.name == name).ok_or_else(|| {
            invalid(format!(
                "filter field `{name}` is not in the table schema; known fields: {}",
                field_names(schema)
            ))
        })
    };
    match filter {
        Filter::And { and } => {
            if and.is_empty() {
                return Err(invalid("`and` requires at least one filter".to_owned()));
            }
            let children = and
                .iter()
                .map(|child| compile_filter(child, schema))
                .collect::<Result<Vec<_>, _>>()?;
            Ok(CompiledFilter::And(children))
        }
        Filter::Or { or } => {
            if or.is_empty() {
                return Err(invalid("`or` requires at least one filter".to_owned()));
            }
            let children = or
                .iter()
                .map(|child| compile_filter(child, schema))
                .collect::<Result<Vec<_>, _>>()?;
            Ok(CompiledFilter::Or(children))
        }
        Filter::Not { not } => {
            Ok(CompiledFilter::Not(Box::new(compile_filter(not, schema)?)))
        }
        Filter::Comparison(comparison) => {
            let field = field_of(&comparison.field)?;
            if is_list(&field.data_type) {
                return Err(invalid(format!(
                    "filter field `{}` is a list field; only scalar fields are comparable",
                    comparison.field
                )));
            }
            let literal = coerce(&comparison.value, &field.data_type).map_err(invalid)?;
            Ok(CompiledFilter::Comparison {
                field: comparison.field.clone(),
                op: comparison.op,
                literal,
            })
        }
    }
}

/// JSON literal → the field type's vocabulary (search design §5: the literal
/// must coerce, and `null` literals are rejected).
fn coerce(value: &serde_json::Value, data_type: &DataType) -> Result<LiteralValue, String> {
    let mismatch = |expected: &str| {
        Err(format!(
            "literal {value} does not coerce to a {expected} field"
        ))
    };
    match data_type {
        DataType::Boolean => match value {
            serde_json::Value::Bool(value) => Ok(LiteralValue::Bool(*value)),
            _ => mismatch("boolean"),
        },
        DataType::Int32 => match value.as_i64() {
            Some(value) if i32::try_from(value).is_ok() => Ok(LiteralValue::Int32(value as i32)),
            _ => mismatch("int32"),
        },
        DataType::Int64 => match value.as_i64() {
            Some(value) => Ok(LiteralValue::Int64(value)),
            _ => mismatch("int64"),
        },
        DataType::Float32 => match value.as_f64() {
            Some(value) => Ok(LiteralValue::Float32(value as f32)),
            None => mismatch("float32"),
        },
        DataType::Float64 => match value.as_f64() {
            Some(value) => Ok(LiteralValue::Float64(value)),
            None => mismatch("float64"),
        },
        DataType::String => match value.as_str() {
            Some(value) => Ok(LiteralValue::Str(value.to_owned())),
            None => mismatch("string"),
        },
        DataType::List { .. } | DataType::FixedSizeList { .. } => {
            Err("list fields are not comparable".to_owned())
        }
    }
}

fn is_list(data_type: &DataType) -> bool {
    matches!(data_type, DataType::List { .. } | DataType::FixedSizeList { .. })
}

fn collect_filter_columns(filter: Option<&CompiledFilter>, columns: &mut Vec<String>) {
    let Some(filter) = filter else { return };
    match filter {
        CompiledFilter::And(children) | CompiledFilter::Or(children) => {
            for child in children {
                collect_filter_columns(Some(child), columns);
            }
        }
        CompiledFilter::Not(child) => collect_filter_columns(Some(child), columns),
        CompiledFilter::Comparison { field, .. } | CompiledFilter::InList { field, .. } => {
            if !columns.contains(field) {
                columns.push(field.clone());
            }
        }
    }
}

fn field_names(schema: &Schema) -> String {
    schema
        .fields
        .iter()
        .map(|field| field.name.as_str())
        .collect::<Vec<_>>()
        .join(", ")
}

fn type_description(data_type: &DataType) -> &'static str {
    match data_type {
        DataType::Boolean => "boolean",
        DataType::Int32 => "int32",
        DataType::Int64 => "int64",
        DataType::Float32 => "float32",
        DataType::Float64 => "float64",
        DataType::String => "string",
        DataType::List { .. } => "list",
        DataType::FixedSizeList { .. } => "fixed_size_list",
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tarn_core::mount::{CachePolicy, DistanceMetric, MountSpec, TableFormat, VectorSchema};
    use tarn_core::source::SourceName;

    fn source_of(fields: Vec<tarn_core::schema::Field>, id_column: Option<&str>) -> ScanSource {
        ScanSource {
            spec: MountSpec {
                source: SourceName::new("lake").unwrap(),
                subpath: String::new(),
                format: TableFormat::Iceberg,
                vector_schema: VectorSchema {
                    column: "embedding".into(),
                    metric: DistanceMetric::Cosine,
                },
                id_column: id_column.map(str::to_owned),
                cache_policy: CachePolicy {
                    metadata_ttl_seconds: 0,
                },
            },
            snapshot_id: Some(1),
            schema: Schema { fields },
            files: Vec::new(),
        }
    }

    fn field(name: &str, data_type: DataType, nullable: bool) -> tarn_core::schema::Field {
        tarn_core::schema::Field {
            name: name.into(),
            data_type,
            nullable,
        }
    }

    fn query(filter: Option<Filter>, columns: Vec<&str>) -> SearchQuery {
        SearchQuery {
            vector: vec![0.1, 0.2],
            top_k: std::num::NonZeroUsize::new(5).unwrap(),
            filter,
            columns: columns.into_iter().map(str::to_owned).collect(),
        }
    }

    #[test]
    fn plans_resolve_filters_columns_and_id() {
        let source = source_of(
            vec![
                field("doc_id", DataType::String, false),
                field("year", DataType::Int64, true),
                field("score", DataType::Float64, true),
                field(
                    "embedding",
                    DataType::List {
                        element: Box::new(DataType::Float32),
                    },
                    true,
                ),
            ],
            None,
        );
        let plan = plan(
            &source,
            &query(
                Some(serde_json::from_str(
                    r#"{"and": [{"field": "year", "op": "gte", "value": 2024},
                                  {"not": {"field": "score", "op": "lt", "value": 0.5}}]}"#,
                )
                .unwrap()),
                vec!["doc_id", "year"],
            ),
        )
        .unwrap();
        assert_eq!(plan.filter_columns, vec!["year", "score"]);
        assert_eq!(plan.projection_columns, vec!["doc_id", "year"]);
        // Default id: first non-nullable string field.
        assert_eq!(plan.id_column, IdColumn::Field("doc_id".into()));
        assert_eq!(plan.top_k, 5);
    }

    #[test]
    fn unknown_fields_and_columns_are_invalid_input() {
        let source = source_of(vec![field("doc_id", DataType::String, false)], None);
        let err = plan(&source, &query(None, vec!["missing"])).unwrap_err();
        assert!(matches!(err, SearchError::InvalidInput(_)), "{err}");

        let filter: Filter =
            serde_json::from_str(r#"{"field": "absent", "op": "eq", "value": 1}"#).unwrap();
        let err = plan(&source, &query(Some(filter), vec![])).unwrap_err();
        assert!(matches!(err, SearchError::InvalidInput(_)), "{err}");
    }

    #[test]
    fn literals_must_coerce_to_the_field_type() {
        let source = source_of(
            vec![
                field("year", DataType::Int64, true),
                field("label", DataType::String, true),
            ],
            None,
        );
        for (literal, expected_ok) in [
            ("2024", true),
            ("2024.5", false),
            (r#""2024""#, false),
            ("null", false),
        ] {
            let filter: Filter =
                serde_json::from_str(&format!(r#"{{"field": "year", "op": "eq", "value": {literal}}}"#))
                    .expect("comparison AST parses");
            let result = plan(&source, &query(Some(filter), vec![]));
            assert_eq!(result.is_ok(), expected_ok, "literal {literal}");
        }
    }

    #[test]
    fn id_columns_must_be_string_fields() {
        let source = source_of(vec![field("n", DataType::Int64, false)], Some("n"));
        let err = plan(&source, &query(None, vec![])).unwrap_err();
        assert!(matches!(err, SearchError::InvalidInput(_)), "{err}");

        // No non-nullable string field → locator fallback.
        let source = source_of(vec![field("n", DataType::Int64, false)], None);
        let plan = plan(&source, &query(None, vec![])).unwrap();
        assert_eq!(plan.id_column, IdColumn::Locator);
    }
}
