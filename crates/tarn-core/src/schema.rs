use std::fmt;

use serde::{Deserialize, Serialize};

/// Internal schema contract, independent of Arrow or a table-format library.
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
pub struct Schema {
    pub fields: Vec<Field>,
}

impl Schema {
    /// The field with this stable identity, if the schema carries it.
    #[must_use]
    pub fn field(&self, id: FieldId) -> Option<&Field> {
        self.fields.iter().find(|field| field.id == id)
    }

    /// The field with this current name, if the schema carries it.
    #[must_use]
    pub fn field_by_name(&self, name: &str) -> Option<&Field> {
        self.fields.iter().find(|field| field.name == name)
    }
}

/// A field's stable identity. Iceberg assigns an id when a field is added and
/// never reuses or renumbers it, so the read contract projects columns by id
/// rather than by name: a rename keeps its identity, and a field deleted and
/// re-added under the same name gets a fresh id that old files cannot answer.
/// The `i32` mirrors the two physical sources, the Iceberg schema and the
/// field ids embedded in the Parquet footer.
#[derive(Clone, Copy, Debug, Deserialize, Eq, Hash, Ord, PartialEq, PartialOrd, Serialize)]
#[serde(transparent)]
pub struct FieldId(pub i32);

impl fmt::Display for FieldId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "field id {}", self.0)
    }
}

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
pub struct Field {
    pub id: FieldId,
    pub name: String,
    #[serde(rename = "type")]
    pub data_type: DataType,
    pub nullable: bool,
}

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum DataType {
    Boolean,
    Int32,
    Int64,
    Float32,
    Float64,
    String,
    List { element: Box<DataType> },
    FixedSizeList { size: u32, element: Box<DataType> },
}

#[cfg(test)]
mod tests {
    use super::*;

    fn schema() -> Schema {
        Schema {
            fields: vec![
                Field {
                    id: FieldId(1),
                    name: "doc_id".into(),
                    data_type: DataType::String,
                    nullable: false,
                },
                Field {
                    id: FieldId(2),
                    name: "year".into(),
                    data_type: DataType::Int64,
                    nullable: true,
                },
            ],
        }
    }

    #[test]
    fn fields_resolve_by_id_and_name() {
        let schema = schema();
        assert_eq!(
            schema.field(FieldId(2)).map(|field| field.name.as_str()),
            Some("year")
        );
        assert_eq!(
            schema.field_by_name("doc_id").map(|field| field.id),
            Some(FieldId(1))
        );
        assert_eq!(schema.field(FieldId(9)), None);
        assert_eq!(schema.field_by_name("absent"), None);
    }

    #[test]
    fn serde_round_trips_field_ids_as_integers() {
        let json = serde_json::to_string(&schema()).expect("schema serializes");
        assert!(json.contains(r#""id":1"#), "{json}");
        let parsed: Schema = serde_json::from_str(&json).expect("schema parses");
        assert_eq!(parsed, schema());
    }
}
