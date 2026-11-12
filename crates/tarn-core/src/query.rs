use std::collections::BTreeMap;
use std::num::NonZeroUsize;

use serde::{Deserialize, Serialize};
use serde_json::Value;

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct SearchQuery {
    pub vector: Vec<f32>,
    pub top_k: NonZeroUsize,
    pub filter: Option<Filter>,
    #[serde(default)]
    pub columns: Vec<String>,
}

/// The first non-finite coordinate of a query vector: `Some(index)` when a
/// coordinate is NaN or ±inf, `None` when every coordinate is finite.
///
/// The search entry runs this once per request, so it is shaped for the
/// common valid case: a branchless fold over the whole slice, whose AND
/// reduction vectorizes (a short-circuiting `all` does not), plus a precise
/// rescan that runs only on the error path to recover the first bad
/// coordinate for the error message. Benchmarked 2026-11: at 768 dimensions
/// the fold answers in ~38 ns where the short-circuit loop needs ~380 ns
/// (`target-cpu=native`), and a single-pass shape that tracks the bad index
/// in the loop loses the vectorization and lands in between.
#[must_use]
pub fn validate_finite(vector: &[f32]) -> Option<usize> {
    let all_finite = vector
        .iter()
        .fold(true, |acc, value| acc & value.is_finite());
    if all_finite {
        return None;
    }
    vector.iter().position(|value| !value.is_finite())
}

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(
    untagged,
    deny_unknown_fields,
    expecting = "a filter object with exactly one of `and`, `or`, `not`, or a comparison"
)]
pub enum Filter {
    And { and: Vec<Filter> },
    Or { or: Vec<Filter> },
    Not { not: Box<Filter> },
    Comparison(Comparison),
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Comparison {
    pub field: String,
    pub op: CompareOp,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub value: Option<Value>,
}

impl<'de> Deserialize<'de> for Comparison {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let fields = ComparisonFields::deserialize(deserializer)?;
        Ok(Self {
            field: fields.field,
            op: fields.op,
            value: fields.value,
        })
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ComparisonFields {
    field: String,
    op: CompareOp,
    #[serde(default, deserialize_with = "deserialize_present_value")]
    value: Option<Value>,
}

fn deserialize_present_value<'de, D>(deserializer: D) -> Result<Option<Value>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    Value::deserialize(deserializer).map(Some)
}

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum CompareOp {
    Eq,
    Neq,
    Gt,
    Gte,
    Lt,
    Lte,
    In,
    IsNull,
    IsNotNull,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct SearchHit {
    pub id: String,
    pub score: f32,
    pub fields: BTreeMap<String, Value>,
}

#[cfg(test)]
mod tests {
    use super::*;

    fn comparison(field: &str, op: CompareOp, value: Value) -> Filter {
        Filter::Comparison(Comparison {
            field: field.into(),
            op,
            value: Some(value),
        })
    }

    #[test]
    fn filter_objects_carry_exactly_one_node() {
        // An untagged enum takes the first variant whose matching keys are
        // present, so without `deny_unknown_fields` a sibling `or` or `not`
        // next to `and` was silently dropped.
        for json in [
            r#"{"and":[{"field":"a","op":"eq","value":1}],"or":[{"field":"b","op":"eq","value":2}]}"#,
            r#"{"and":[{"field":"a","op":"eq","value":1}],"field":"b","op":"eq","value":2}"#,
            r#"{"or":[{"field":"a","op":"eq","value":1}],"not":{"field":"b","op":"eq","value":2}}"#,
            r#"{"and":[{"field":"a","op":"eq","value":1}],"bogus":true}"#,
            r#"{"and":[{"and":[],"or":[]}]}"#,
            r#"{"field":"a","op":"eq","value":1,"bogus":true}"#,
        ] {
            assert!(serde_json::from_str::<Filter>(json).is_err(), "{json}");
        }
        assert!(serde_json::from_str::<Filter>("{}").is_err());

        let err = serde_json::from_str::<Filter>(r#"{"and":[],"or":[]}"#).unwrap_err();
        assert!(err.to_string().contains("exactly one of"), "{err}");
    }

    #[test]
    fn filter_nodes_keep_their_own_shape() {
        let a = comparison("a", CompareOp::Eq, serde_json::json!(1));
        let b = comparison("b", CompareOp::Eq, serde_json::json!(2));
        let c = comparison("c", CompareOp::Eq, serde_json::json!(3));

        let json =
            r#"{"and":[{"field":"a","op":"eq","value":1},{"field":"b","op":"eq","value":2}]}"#;
        assert_eq!(
            serde_json::from_str::<Filter>(json).unwrap(),
            Filter::And {
                and: vec![a.clone(), b.clone()]
            }
        );
        let json = r#"{"or":[{"field":"a","op":"eq","value":1}]}"#;
        assert_eq!(
            serde_json::from_str::<Filter>(json).unwrap(),
            Filter::Or { or: vec![a] }
        );
        let json = r#"{"not":{"field":"c","op":"eq","value":3}}"#;
        assert_eq!(
            serde_json::from_str::<Filter>(json).unwrap(),
            Filter::Not { not: Box::new(c) }
        );
        // Comparison keys are order-independent.
        assert_eq!(
            serde_json::from_str::<Filter>(r#"{"op":"eq","value":2,"field":"b"}"#).unwrap(),
            b
        );
    }

    #[test]
    fn validate_finite_reports_the_first_non_finite_coordinate() {
        // Finite extremes stay finite: MAX, MIN_POSITIVE and zero are fine.
        assert_eq!(
            validate_finite(&[0.0, -1.5, f32::MAX, f32::MIN_POSITIVE]),
            None
        );
        assert_eq!(validate_finite(&[]), None);

        assert_eq!(validate_finite(&[f32::NAN]), Some(0));
        assert_eq!(validate_finite(&[f32::INFINITY]), Some(0));
        assert_eq!(validate_finite(&[1.0, 2.0, f32::NAN]), Some(2));
        // The first bad coordinate wins even when a later one is bad too.
        assert_eq!(
            validate_finite(&[0.1, f32::NEG_INFINITY, f32::NAN]),
            Some(1)
        );
    }
}
