//! Planning (search design §5): validation and reduction before any byte is
//! fetched. Every failure here is request-level (400): unknown fields, bad
//! literals, malformed AST structure, unresolvable id column. The plan speaks
//! the read contract's vocabulary: every field it needs is carried with its
//! stable id — the identity files resolve against — plus the current name,
//! type and nullability the response and the null-fill fallback need.

use tarn_core::query::{CompareOp, Comparison, Filter, SearchQuery};
use tarn_core::schema::{DataType, Field, Schema};

use crate::error::SearchError;
use crate::filter::{CompiledFilter, LiteralValue};
use crate::source::ScanSource;

/// The resolved id column of a plan (search design §9).
#[derive(Clone, Debug, PartialEq)]
pub enum IdColumn {
    /// An explicit `MountSpec.id_column` or the default first non-nullable
    /// string field; the projection fetches it by stable id.
    Field(Field),
    /// No usable column: the hit id is the row locator `"{file}#{row}"`.
    Locator,
}

/// A validated, reduced plan: compiled filter, the fields each phase needs,
/// and the resolved id column.
#[derive(Clone, Debug)]
pub struct SearchPlan {
    pub filter: Option<CompiledFilter>,
    /// Distinct scalar fields the filter reads. Each field's position is its
    /// plan-local slot in the compiled filter and the scan's filter pass.
    pub filter_fields: Vec<Field>,
    /// Payload fields the projection fetches (the request's `columns`).
    pub projection: Vec<Field>,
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
    let schema = &source.schema;
    let field_of = |name: &str| {
        schema.field_by_name(name).ok_or_else(|| {
            invalid(format!(
                "field `{name}` is not in the table schema; known fields: {}",
                field_names(schema)
            ))
        })
    };

    let mut filter_fields = Vec::new();
    let filter = match &query.filter {
        Some(filter) => Some(compile_filter(filter, schema, &mut filter_fields)?),
        None => None,
    };

    let mut projection = Vec::with_capacity(query.columns.len());
    for column in &query.columns {
        let field = field_of(column)?;
        if is_list(&field.data_type) {
            return Err(invalid(format!(
                "column `{column}` is a list field; only scalar columns can be projected"
            )));
        }
        projection.push(field.clone());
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
            IdColumn::Field(field.clone())
        }
        None => {
            match schema
                .fields
                .iter()
                .find(|field| !field.nullable && field.data_type == DataType::String)
            {
                Some(field) => IdColumn::Field(field.clone()),
                None => IdColumn::Locator,
            }
        }
    };

    Ok(SearchPlan {
        filter,
        filter_fields,
        projection,
        id_column,
        top_k: query.top_k.get(),
        query: query.vector.clone(),
    })
}

fn compile_filter(
    filter: &Filter,
    schema: &Schema,
    used: &mut Vec<Field>,
) -> Result<CompiledFilter, SearchError> {
    let invalid = |detail: String| SearchError::InvalidInput(detail);
    match filter {
        Filter::And { and } => {
            if and.is_empty() {
                return Err(invalid("`and` requires at least one filter".to_owned()));
            }
            let children = and
                .iter()
                .map(|child| compile_filter(child, schema, used))
                .collect::<Result<Vec<_>, _>>()?;
            Ok(CompiledFilter::And(children))
        }
        Filter::Or { or } => {
            if or.is_empty() {
                return Err(invalid("`or` requires at least one filter".to_owned()));
            }
            let children = or
                .iter()
                .map(|child| compile_filter(child, schema, used))
                .collect::<Result<Vec<_>, _>>()?;
            Ok(CompiledFilter::Or(children))
        }
        Filter::Not { not } => Ok(CompiledFilter::Not(Box::new(compile_filter(
            not, schema, used,
        )?))),
        Filter::Comparison(comparison) => compile_comparison(comparison, schema, used),
    }
}

fn compile_comparison(
    comparison: &Comparison,
    schema: &Schema,
    used: &mut Vec<Field>,
) -> Result<CompiledFilter, SearchError> {
    let invalid = |detail: String| SearchError::InvalidInput(detail);
    let field_of = |name: &str| {
        schema.field_by_name(name).ok_or_else(|| {
            invalid(format!(
                "filter field `{name}` is not in the table schema; known fields: {}",
                field_names(schema)
            ))
        })
    };
    // The first-use order is the plan-local slot order. Repeated predicates
    // share one slot, and the scan fetches exactly these columns in this order.
    let mut used_field = |field: &Field| {
        if let Some(slot) = used.iter().position(|candidate| candidate.id == field.id) {
            return slot;
        }
        let slot = used.len();
        used.push(field.clone());
        slot
    };
    let field = field_of(&comparison.field)?;
    if matches!(comparison.op, CompareOp::IsNull | CompareOp::IsNotNull) {
        if comparison.value.is_some() {
            return Err(invalid(format!(
                "`{}` filter on field `{}` does not accept a value",
                operation_name(comparison.op),
                comparison.field
            )));
        }
        // A list field has no scalar slot: its rows' null answer is the
        // vector column's validity, which the batch carries when the filter
        // reads it.
        if is_list(&field.data_type) {
            return Ok(CompiledFilter::VectorNullCheck {
                is_null: comparison.op == CompareOp::IsNull,
            });
        }
        let slot = used_field(field);
        return Ok(CompiledFilter::NullCheck {
            slot,
            is_null: comparison.op == CompareOp::IsNull,
        });
    }
    if is_list(&field.data_type) {
        return Err(invalid(format!(
            "filter field `{}` is a list field; only scalar fields are comparable",
            comparison.field
        )));
    }
    let value = comparison.value.as_ref().ok_or_else(|| {
        invalid(format!(
            "`{}` filter on field `{}` requires a value",
            operation_name(comparison.op),
            comparison.field
        ))
    })?;
    if comparison.op == CompareOp::In {
        let values = value.as_array().ok_or_else(|| {
            invalid(format!(
                "`in` filter on field `{}` requires an array value",
                comparison.field
            ))
        })?;
        let literals = values
            .iter()
            .enumerate()
            .map(|(index, value)| {
                coerce(value, &field.data_type).map_err(|detail| {
                    invalid(format!(
                        "`in` filter on field `{}` has an invalid element at index {index}: {detail}",
                        comparison.field
                    ))
                })
            })
            .collect::<Result<Vec<_>, _>>()?;
        let slot = used_field(field);
        Ok(CompiledFilter::InList { slot, literals })
    } else {
        let literal = coerce(value, &field.data_type).map_err(invalid)?;
        let slot = used_field(field);
        Ok(CompiledFilter::Comparison {
            slot,
            op: comparison.op,
            literal,
        })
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
        DataType::Int32 => match value.as_i64().map(i32::try_from) {
            Some(Ok(value)) => Ok(LiteralValue::Int32(value)),
            _ => mismatch("int32"),
        },
        DataType::Int64 => match value.as_i64() {
            Some(value) => Ok(LiteralValue::Int64(value)),
            _ => mismatch("int64"),
        },
        DataType::Float32 => match value.as_f64().and_then(narrow_f32) {
            Some(value) => Ok(LiteralValue::Float32(value)),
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
    matches!(
        data_type,
        DataType::List { .. } | DataType::FixedSizeList { .. }
    )
}

/// JSON numbers arrive as `f64`; narrowing to the field's declared `f32` is
/// the coercion itself. A value outside `f32`'s finite range is rejected
/// rather than silently coerced to infinity.
#[allow(clippy::cast_possible_truncation)]
fn narrow_f32(value: f64) -> Option<f32> {
    let narrowed = value as f32;
    narrowed.is_finite().then_some(narrowed)
}

fn operation_name(op: CompareOp) -> &'static str {
    match op {
        CompareOp::Eq => "eq",
        CompareOp::Neq => "neq",
        CompareOp::Gt => "gt",
        CompareOp::Gte => "gte",
        CompareOp::Lt => "lt",
        CompareOp::Lte => "lte",
        CompareOp::In => "in",
        CompareOp::IsNull => "is_null",
        CompareOp::IsNotNull => "is_not_null",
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
                    dimension: 3,
                },
                id_column: id_column.map(str::to_owned),
                cache_policy: CachePolicy {
                    metadata_ttl_seconds: 0,
                },
            },
            snapshot_id: Some(1),
            schema: Schema { fields },
            files: Vec::new(),
            position_deletes: Vec::new(),
        }
    }

    fn field(id: i32, name: &str, data_type: DataType, nullable: bool) -> tarn_core::schema::Field {
        tarn_core::schema::Field {
            id: tarn_core::schema::FieldId(id),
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
            mode: None,
            ann: None,
        }
    }

    #[test]
    fn plans_resolve_filters_columns_and_id() {
        let source = source_of(
            vec![
                field(1, "doc_id", DataType::String, false),
                field(2, "year", DataType::Int64, true),
                field(3, "score", DataType::Float64, true),
                field(
                    4,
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
                Some(
                    serde_json::from_str(
                        r#"{"and": [{"field": "year", "op": "gte", "value": 2024},
                                  {"not": {"field": "score", "op": "lt", "value": 0.5}},
                                  {"field": "year", "op": "in", "value": [2024, 2025]}]}"#,
                    )
                    .unwrap(),
                ),
                vec!["doc_id", "year"],
            ),
        )
        .unwrap();
        assert_eq!(
            plan.filter_fields,
            vec![
                field(2, "year", DataType::Int64, true),
                field(3, "score", DataType::Float64, true)
            ]
        );
        let Some(CompiledFilter::And(children)) = plan.filter.as_ref() else {
            panic!("planned filter must be an AND");
        };
        assert_eq!(children.len(), 3);
        assert!(matches!(
            &children[0],
            CompiledFilter::Comparison { slot: 0, .. }
        ));
        assert!(matches!(
            &children[1],
            CompiledFilter::Not(child)
                if matches!(child.as_ref(), CompiledFilter::Comparison { slot: 1, .. })
        ));
        assert!(matches!(
            &children[2],
            CompiledFilter::InList { slot: 0, .. }
        ));
        assert_eq!(
            plan.projection,
            vec![
                field(1, "doc_id", DataType::String, false),
                field(2, "year", DataType::Int64, true)
            ]
        );
        // Default id: first non-nullable string field.
        assert_eq!(
            plan.id_column,
            IdColumn::Field(field(1, "doc_id", DataType::String, false))
        );
        assert_eq!(plan.top_k, 5);
    }

    #[test]
    fn unknown_fields_and_columns_are_invalid_input() {
        let source = source_of(vec![field(1, "doc_id", DataType::String, false)], None);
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
                field(1, "year", DataType::Int64, true),
                field(2, "label", DataType::String, true),
            ],
            None,
        );
        for (literal, expected_ok) in [
            ("2024", true),
            ("2024.5", false),
            (r#""2024""#, false),
            ("null", false),
        ] {
            let filter: Filter = serde_json::from_str(&format!(
                r#"{{"field": "year", "op": "eq", "value": {literal}}}"#
            ))
            .expect("comparison AST parses");
            let result = plan(&source, &query(Some(filter), vec![]));
            assert_eq!(result.is_ok(), expected_ok, "literal {literal}");
        }
    }

    /// An int32 field rejects literals outside i32: the JSON number 3000000000
    /// parses as i64 but overflows the column's declared type.
    #[test]
    fn int32_literals_outside_the_range_are_rejected() {
        let source = source_of(vec![field(1, "port", DataType::Int32, true)], None);
        let filter: Filter =
            serde_json::from_str(r#"{"field": "port", "op": "eq", "value": 3000000000}"#)
                .expect("comparison AST parses");
        let err = plan(&source, &query(Some(filter), vec![])).unwrap_err();
        assert!(matches!(err, SearchError::InvalidInput(_)), "{err}");
        assert!(err.to_string().contains("int32"), "{err}");
    }

    #[test]
    fn id_columns_must_be_string_fields() {
        let source = source_of(vec![field(1, "n", DataType::Int64, false)], Some("n"));
        let err = plan(&source, &query(None, vec![])).unwrap_err();
        assert!(matches!(err, SearchError::InvalidInput(_)), "{err}");

        // No non-nullable string field → locator fallback.
        let source = source_of(vec![field(1, "n", DataType::Int64, false)], None);
        let plan = plan(&source, &query(None, vec![])).unwrap();
        assert_eq!(plan.id_column, IdColumn::Locator);
    }

    #[test]
    fn in_filters_compile_arrays_and_reject_invalid_shapes() {
        let source = source_of(vec![field(1, "year", DataType::Int64, true)], None);
        let filter: Filter =
            serde_json::from_str(r#"{"field":"year","op":"in","value":[2024,2025]}"#).unwrap();
        let planned = plan(&source, &query(Some(filter), vec![])).unwrap();
        assert!(matches!(
            planned.filter,
            Some(CompiledFilter::InList { ref literals, .. })
                if literals == &[
                    LiteralValue::Int64(2024),
                    LiteralValue::Int64(2025),
                ]
        ));
        assert_eq!(planned.filter_fields.len(), 1);
        assert_eq!(planned.filter_fields[0].id, tarn_core::schema::FieldId(1));

        let filter: Filter =
            serde_json::from_str(r#"{"field":"year","op":"in","value":[]}"#).unwrap();
        let planned = plan(&source, &query(Some(filter), vec![])).unwrap();
        assert!(matches!(
            planned.filter,
            Some(CompiledFilter::InList { ref literals, .. }) if literals.is_empty()
        ));

        for (op, value) in [
            ("in", "2024"),
            ("in", "[2024, \"bad\"]"),
            ("in", "[null]"),
            ("eq", "[2024]"),
        ] {
            let filter: Filter = serde_json::from_str(&format!(
                r#"{{"field":"year","op":"{op}","value":{value}}}"#
            ))
            .unwrap();
            let error = plan(&source, &query(Some(filter), vec![])).unwrap_err();
            assert!(matches!(error, SearchError::InvalidInput(_)), "{error}");
        }
    }

    #[test]
    fn null_checks_have_no_value_and_list_fields_read_the_vector() {
        let source = source_of(
            vec![field(
                1,
                "embedding",
                DataType::List {
                    element: Box::new(DataType::Float32),
                },
                true,
            )],
            None,
        );
        for (op, expected) in [("is_null", true), ("is_not_null", false)] {
            let filter: Filter =
                serde_json::from_str(&format!(r#"{{"field":"embedding","op":"{op}"}}"#)).unwrap();
            let planned = plan(&source, &query(Some(filter), vec![])).unwrap();
            assert!(matches!(
                planned.filter,
                Some(CompiledFilter::VectorNullCheck { is_null }) if is_null == expected
            ));
            // A list null check takes no scalar slot: the column rides the
            // batch as the vector, and no list field can be pruned by stats.
            assert_eq!(planned.filter_fields, []);
        }

        let scalar = source_of(vec![field(1, "year", DataType::Int64, true)], None);
        let filter: Filter = serde_json::from_str(r#"{"field":"year","op":"is_null"}"#).unwrap();
        let planned = plan(&scalar, &query(Some(filter), vec![])).unwrap();
        assert!(matches!(
            planned.filter,
            Some(CompiledFilter::NullCheck {
                slot: 0,
                is_null: true
            })
        ));
        assert_eq!(planned.filter_fields.len(), 1);

        let filter: Filter =
            serde_json::from_str(r#"{"field":"embedding","op":"is_null","value":null}"#).unwrap();
        assert!(matches!(
            plan(&source, &query(Some(filter), vec![])),
            Err(SearchError::InvalidInput(_))
        ));
        let filter: Filter = serde_json::from_str(r#"{"field":"embedding","op":"eq"}"#).unwrap();
        assert!(matches!(
            plan(&source, &query(Some(filter), vec![])),
            Err(SearchError::InvalidInput(_))
        ));
    }

    #[test]
    fn float32_literals_must_fit_the_f32_range() {
        let source = source_of(vec![field(1, "score", DataType::Float32, true)], None);
        for (literal, expected_ok) in [("0.5", true), ("1e300", false)] {
            let filter: Filter = serde_json::from_str(&format!(
                r#"{{"field": "score", "op": "eq", "value": {literal}}}"#
            ))
            .expect("comparison AST parses");
            let result = plan(&source, &query(Some(filter), vec![]));
            assert_eq!(result.is_ok(), expected_ok, "literal {literal}");
        }
    }
}
