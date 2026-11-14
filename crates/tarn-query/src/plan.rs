//! Planning (search design §5): validation and reduction before any byte is
//! fetched, then rule-based access-path choice. Binding first — every
//! failure there is request-level (400): unknown fields, bad literals,
//! malformed AST structure, unresolvable id column, illegal mode or ANN
//! parameters. Access choice consumes only already-parsed information (the
//! bound query, the fixed view and the published-meta candidate the
//! composition layer read) — the planner never touches storage or catalog.
//! The plan speaks the read contract's vocabulary: every field it needs is
//! carried with its stable id — the identity files resolve against — plus
//! the current name, type and nullability the response and the null-fill
//! fallback need.

use tarn_core::query::{CompareOp, Comparison, Filter, SearchMode, SearchQuery};
use tarn_core::schema::{DataType, Field, Schema};
use tarn_index::meta::{BindingView, IndexMeta};

use crate::ann::{PublishedIndex, ValidatedIndex, preprocess_query};
use crate::error::SearchError;
use crate::filter::{CompiledFilter, LiteralValue};
use crate::scan::SearchLimits;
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

/// The validated request parameters an ANN plan executes with (search
/// design §10): defaults applied, bounds checked. `nprobe` is clamped to
/// the index's cluster count at execution, when `K` is known.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AnnBudget {
    pub nprobe: usize,
    pub candidate_limit: usize,
}

/// A validated, reduced query: compiled filter, the fields each phase
/// needs, the resolved id column, and the effective ANN parameters.
#[derive(Clone, Debug)]
pub struct BoundQuery {
    pub filter: Option<CompiledFilter>,
    /// Distinct scalar fields the filter reads. Each field's position is its
    /// plan-local slot in the compiled filter and the scan's filter pass.
    pub filter_fields: Vec<Field>,
    /// Payload fields the projection fetches (the request's `columns`).
    pub projection: Vec<Field>,
    pub id_column: IdColumn,
    pub top_k: usize,
    pub query: Vec<f32>,
    /// `Some` for every `auto` request (defaults applied); `exact` carries
    /// none, and an `exact` request with `ann` parameters is a 400.
    pub ann: Option<AnnBudget>,
}

/// One file of the fixed snapshot, referenced by its original index — the
/// identity Top-K tie-breaks and position deletes key on, stable regardless
/// of which subset a plan scans (search design §14.4: scanning a subset
/// never renumbers files).
#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd)]
pub struct FileRef {
    pub file_idx: usize,
}

#[allow(clippy::large_enum_variant)] // Ann owns the validated generation; one per request
/// The chosen access path (search design §5.2). No `Hybrid`, no cost
/// model: `Ann` carries the same snapshot's unindexed files as its exact
/// supplement.
#[derive(Clone, Debug)]
pub enum AccessPlan {
    Scan {
        files: Vec<FileRef>,
    },
    Ann {
        index: ValidatedIndex,
        nprobe: usize,
        candidate_limit: usize,
        scan_files: Vec<FileRef>,
    },
}

/// Why the plan chose its access path — the observability vocabulary of
/// search design §11, reported verbatim in the response.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PlanReason {
    /// `mode = exact`: a full snapshot scan, and the index plane was never
    /// consulted.
    ExactRequested,
    /// No head version has ever been published for this index.
    IndexAbsent,
    /// The head version could not be read or parsed.
    IndexUnreadable(String),
    /// The head version is structurally invalid or uses unsupported
    /// vocabulary.
    IndexInvalid(String),
    /// The head version does not bind this request's resolved records,
    /// snapshot, schema or configuration.
    BindingMismatch(String),
    /// A valid generation whose indexed-row total is zero: scan only its
    /// declared supplement files.
    ZeroIndexedGeneration,
    /// A nonempty index with no scalar-predicate capability and a filtered
    /// request: full snapshot scan.
    FilterUnsupported,
    /// The query cannot be preprocessed under the index's metric contract
    /// (cosine zero norm).
    QueryUnencodable,
    /// The request runs as ANN over the validated generation.
    AnnSelected,
    /// An executing ANN attempt aborted on an index fault; the request
    /// completed as a full snapshot scan (search design §14.6). Carries the
    /// abort reason.
    AnnFallback(String),
}

impl std::fmt::Display for PlanReason {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::ExactRequested => write!(f, "exact mode requested a full snapshot scan"),
            Self::IndexAbsent => write!(f, "no index is published for this mount"),
            Self::IndexUnreadable(detail) => {
                write!(f, "the published index meta is unreadable: {detail}")
            }
            Self::IndexInvalid(detail) => {
                write!(f, "the published index meta is invalid: {detail}")
            }
            Self::BindingMismatch(detail) => {
                write!(
                    f,
                    "the published index does not bind this request: {detail}"
                )
            }
            Self::ZeroIndexedGeneration => write!(
                f,
                "the published generation indexes zero rows; scanning its declared scan files"
            ),
            Self::FilterUnsupported => write!(
                f,
                "the published index provides no scalar predicate execution; \
                 scanning the full snapshot"
            ),
            Self::QueryUnencodable => write!(
                f,
                "the query cannot be preprocessed under the index's metric contract; \
                 scanning the full snapshot"
            ),
            Self::AnnSelected => write!(f, "ann"),
            Self::AnnFallback(detail) => write!(
                f,
                "the ann attempt aborted; falling back to a full snapshot scan: {detail}"
            ),
        }
    }
}

/// A validated and access-chosen plan: the bound query plus where the rows
/// come from.
#[derive(Clone, Debug)]
pub struct SearchPlan {
    pub bound: BoundQuery,
    pub access: AccessPlan,
    pub reason: PlanReason,
}

/// Validate the query against the snapshot schema, reduce it to a bound
/// query, and choose the access path by the rules of search design §5.3:
///
/// 1. bind or parameter failure → 400, before anything else;
/// 2. `exact` → `Scan(all)`, the index plane never consulted;
/// 3. absent/unreadable/invalid/binding-mismatched meta → `Scan(all)`;
/// 4. a valid zero-indexed generation → `Scan(meta scan_files)`;
/// 5. a filter on a nonempty index → `Scan(all)`;
/// 6. a query unencodable under the metric contract → `Scan(all)`;
/// 7. otherwise → `Ann(index, min(nprobe, K), R, meta scan_files)`.
///
/// # Errors
/// [`SearchError::InvalidInput`] for unknown filter fields or columns,
/// non-coercible literals, comparisons on non-scalar fields, an id column
/// that is not a string field, an `exact` request carrying `ann`
/// parameters, and ANN parameters outside the service bounds.
/// # Panics
/// Never: the unreachable match arm guards a planner invariant that
/// `PublishedIndex::Parsed` cannot reach twice.
pub fn plan(
    source: &ScanSource,
    query: &SearchQuery,
    published: &PublishedIndex<'_>,
    limits: &SearchLimits,
) -> Result<SearchPlan, SearchError> {
    let bound = bind(source, query, limits)?;

    if query.mode.unwrap_or_default() == SearchMode::Exact {
        return Ok(SearchPlan {
            bound,
            access: AccessPlan::Scan {
                files: all_files(source),
            },
            reason: PlanReason::ExactRequested,
        });
    }

    // `auto`: rules over the published-meta candidate the composition layer
    // read. Every branch below returns a complete plan; the binding above
    // already validated the request and cannot be bypassed.
    let PublishedIndex::Parsed(meta) = published else {
        let reason = match published {
            PublishedIndex::NotConsulted => PlanReason::ExactRequested,
            PublishedIndex::Absent => PlanReason::IndexAbsent,
            PublishedIndex::Unreadable { detail } => PlanReason::IndexUnreadable(detail.clone()),
            PublishedIndex::Parsed(_) => unreachable!("handled by the branch above"),
        };
        return Ok(SearchPlan {
            bound,
            access: AccessPlan::Scan {
                files: all_files(source),
            },
            reason,
        });
    };

    if let Err(detail) = meta.validate_structure() {
        return Ok(scan_all(source, bound, PlanReason::IndexInvalid(detail)));
    }
    if let Err(detail) = validate_binding(source, meta) {
        return Ok(scan_all(source, bound, PlanReason::BindingMismatch(detail)));
    }
    let index = match ValidatedIndex::convert(source, meta) {
        Ok(index) => index,
        Err(detail) => return Ok(scan_all(source, bound, PlanReason::IndexInvalid(detail))),
    };

    // A valid generation with no indexed vectors: only its declared
    // supplement needs scanning (rule 4).
    if index.total_indexed_rows() == 0 {
        return Ok(SearchPlan {
            bound,
            access: AccessPlan::Scan {
                files: index.scan_files.clone(),
            },
            reason: PlanReason::ZeroIndexedGeneration,
        });
    }
    // The first implementation's TIDX carries no scalar-predicate
    // capability: a filtered request cannot run on a nonempty index (rule 5).
    if bound.filter.is_some() {
        return Ok(scan_all(source, bound, PlanReason::FilterUnsupported));
    }
    // The query must preprocess under the index's frozen metric contract;
    // a cosine zero-norm query cannot (rule 6).
    if preprocess_query(source.spec.vector_schema.metric, &bound.query).is_err() {
        return Ok(scan_all(source, bound, PlanReason::QueryUnencodable));
    }

    let budget = bound
        .ann
        .expect("auto requests carry effective ann parameters");
    let nprobe = budget.nprobe.min(index.routing.num_clusters() as usize);
    Ok(SearchPlan {
        bound,
        access: AccessPlan::Ann {
            nprobe,
            candidate_limit: budget.candidate_limit,
            scan_files: index.scan_files.clone(),
            index,
        },
        reason: PlanReason::AnnSelected,
    })
}

/// `Scan` over the snapshot's every file with the given reason.
fn scan_all(source: &ScanSource, bound: BoundQuery, reason: PlanReason) -> SearchPlan {
    SearchPlan {
        bound,
        access: AccessPlan::Scan {
            files: all_files(source),
        },
        reason,
    }
}

/// The binding view a published meta is checked against: the identities
/// this request resolved, compared field for field (search design §14.1).
/// The generation comes from the meta itself — the record is only trusted
/// once its own generation agrees with everything else.
fn validate_binding(source: &ScanSource, meta: &IndexMeta) -> Result<(), String> {
    let snapshot = source
        .snapshot_id
        .map(|id| ("iceberg".to_owned(), id.to_string()));
    let files: Vec<&str> = source.files.iter().map(|file| file.uri.as_str()).collect();
    let view = BindingView {
        index_id: &source.index_id,
        index_generation: &meta.index_generation,
        source_name: &source.source_name,
        source_revision: &source.source_revision,
        mount_path: &source.mount_path,
        mount_revision: &source.mount_revision,
        table_identity: &source.table_identity,
        snapshot: snapshot
            .as_ref()
            .map(|(format, id)| (format.as_str(), id.as_str())),
        schema_identity: &source.schema_identity,
        vector_field_id: source.vector_field_id,
        dimension: source.spec.vector_schema.dimension,
        metric: &tarn_index::meta::metric_name(source.spec.vector_schema.metric),
        normalization: &tarn_index::meta::normalization_name(source.spec.vector_schema.metric),
        files: &files,
    };
    meta.validate_binding(&view)
}

/// Binding only (search design §5): schema checks, literal coercion, id
/// column resolution, and the mode/ANN parameter validation.
fn bind(
    source: &ScanSource,
    query: &SearchQuery,
    limits: &SearchLimits,
) -> Result<BoundQuery, SearchError> {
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

    // Mode/parameter validation runs unconditionally: an absent, empty or
    // unusable index must not bypass it (search design §5.3 rule 1).
    let mode = query.mode.unwrap_or_default();
    if mode == SearchMode::Exact && query.ann.is_some() {
        return Err(invalid(
            "`exact` mode requires globally exact Top-K and does not accept `ann` parameters"
                .to_owned(),
        ));
    }
    let ann = if mode == SearchMode::Exact {
        None
    } else {
        let (requested_nprobe, requested_limit) = query.ann.map_or((None, None), |params| {
            (params.nprobe, params.candidate_limit)
        });
        Some(effective_ann_budget(
            query.top_k.get(),
            requested_nprobe.map(usize::from),
            requested_limit.map(usize::from),
            limits,
        )?)
    };

    Ok(BoundQuery {
        filter,
        filter_fields,
        projection,
        id_column,
        top_k: query.top_k.get(),
        query: query.vector.clone(),
        ann,
    })
}

/// Apply the documented defaults and service bounds to an auto request's
/// ANN parameters (search design §10): omitted values take bounded
/// defaults; the candidate budget is never silently shrunk — an
/// unsatisfiable combination is an explicit 400.
fn effective_ann_budget(
    top_k: usize,
    nprobe: Option<usize>,
    candidate_limit: Option<usize>,
    limits: &SearchLimits,
) -> Result<AnnBudget, SearchError> {
    let invalid = |detail: String| SearchError::InvalidInput(detail);
    let nprobe = nprobe.unwrap_or(limits.ann_default_nprobe);
    if nprobe > limits.ann_max_nprobe {
        return Err(invalid(format!(
            "ann.nprobe {nprobe} exceeds the service bound {}",
            limits.ann_max_nprobe
        )));
    }
    // The default candidate budget must cover `top_k`; an explicit budget
    // below it is refused rather than raised.
    let candidate_limit = candidate_limit.unwrap_or(limits.ann_default_candidate_limit.max(top_k));
    if candidate_limit < top_k {
        return Err(invalid(format!(
            "ann.candidate_limit {candidate_limit} must be at least top_k {top_k}"
        )));
    }
    if candidate_limit > limits.ann_max_candidate_limit {
        return Err(invalid(format!(
            "ann.candidate_limit {candidate_limit} exceeds the service bound {}",
            limits.ann_max_candidate_limit
        )));
    }
    Ok(AnnBudget {
        nprobe,
        candidate_limit,
    })
}

/// Every file of the fixed snapshot, in its own order — the fallback and
/// full-scan plans' file list.
#[must_use]
pub(crate) fn all_file_refs(source: &ScanSource) -> Vec<FileRef> {
    (0..source.files.len())
        .map(|file_idx| FileRef { file_idx })
        .collect()
}

fn all_files(source: &ScanSource) -> Vec<FileRef> {
    all_file_refs(source)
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
    use std::num::NonZeroUsize;

    use tarn_core::mount::{CachePolicy, DistanceMetric, MountSpec, TableFormat, VectorSchema};
    use tarn_core::source::SourceName;
    use tarn_index::meta::{
        META_SCHEMA_VERSION, MetaBinding, MetaFileRef, MetaIndexedFile, MetaQueryConfig,
        MetaRouting, MetaSegment, MetaSnapshot, MetaTraining, TRAINING_DESCRIPTOR_VERSION,
    };

    const FILE_A: &str = "s3://bucket/table/data/a.parquet";
    const FILE_B: &str = "s3://bucket/table/data/b.parquet";
    const INDEX_ID: &str = "01927441-8ea5-7f47-a2b5-6f42a2f79c1f";

    fn file(uri: &str) -> tarn_core::data::DataFileInfo {
        tarn_core::data::DataFileInfo {
            path: "table/data/x.parquet".into(),
            uri: uri.into(),
            file_size_in_bytes: 10,
            record_count: 2,
            sequence_number: 0,
            statistics: tarn_core::data::FileStatistics::default(),
        }
    }

    fn source_of(
        fields: Vec<tarn_core::schema::Field>,
        id_column: Option<&str>,
        metric: DistanceMetric,
    ) -> ScanSource {
        ScanSource {
            spec: MountSpec {
                source: SourceName::new("lake").unwrap(),
                subpath: String::new(),
                format: TableFormat::Iceberg,
                vector_schema: VectorSchema {
                    column: "embedding".into(),
                    metric,
                    dimension: 3,
                },
                id_column: id_column.map(str::to_owned),
                cache_policy: CachePolicy {
                    metadata_ttl_seconds: 0,
                },
            },
            tenant: "default".into(),
            index_id: INDEX_ID.into(),
            mount_path: "/x".into(),
            mount_revision: "m1".into(),
            source_name: "lake".into(),
            source_revision: "s1".into(),
            table_identity: "table".into(),
            schema_identity: "abc123".into(),
            vector_field_id: 3,
            snapshot_id: Some(1),
            schema: Schema { fields },
            files: vec![file(FILE_A), file(FILE_B)],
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

    fn schema() -> Vec<tarn_core::schema::Field> {
        vec![
            field(1, "doc_id", DataType::String, false),
            field(2, "year", DataType::Int64, true),
            field(
                3,
                "embedding",
                DataType::List {
                    element: Box::new(DataType::Float32),
                },
                true,
            ),
        ]
    }

    fn query(filter: Option<Filter>, columns: Vec<&str>) -> SearchQuery {
        SearchQuery {
            vector: vec![0.1, 0.2, 0.3],
            top_k: NonZeroUsize::new(5).unwrap(),
            filter,
            columns: columns.into_iter().map(str::to_owned).collect(),
            mode: None,
            ann: None,
        }
    }

    /// One published generation over the two pinned files: K=4, S=2 with
    /// ordinal 1 empty, file A indexed (two rows) and file B in its scan set.
    fn meta_fixture() -> IndexMeta {
        IndexMeta {
            meta_version: META_SCHEMA_VERSION,
            index_id: INDEX_ID.to_owned(),
            index_generation: "01927441-8ea5-7f47-a2b5-6f42a2f79c9e".to_owned(),
            binding: MetaBinding {
                source_name: "lake".to_owned(),
                source_revision: "s1".to_owned(),
                mount_path: "/x".to_owned(),
                mount_revision: "m1".to_owned(),
                source_identity: "lake".to_owned(),
                table_identity: "table".to_owned(),
                snapshot: Some(MetaSnapshot {
                    format: "iceberg".to_owned(),
                    id: "1".to_owned(),
                }),
                schema_identity: "abc123".to_owned(),
                delete_policy: tarn_index::meta::DELETE_POLICY.to_owned(),
            },
            query_config: MetaQueryConfig {
                vector_field_id: 3,
                dimension: 3,
                metric: "cosine".to_owned(),
                normalization: "unit_l2".to_owned(),
                zero_vector_policy: "raw_scan_fallback".to_owned(),
                scalar_field_ids: Vec::new(),
            },
            training: Some(MetaTraining {
                training_id: "01927441-8ea5-7f47-a2b5-6f42a2f79c1f".to_owned(),
                version: TRAINING_DESCRIPTOR_VERSION,
                object_key: "training.bin".to_owned(),
                file_len: "512".to_owned(),
                crc32c: "12345678".to_owned(),
            }),
            cluster_routing: Some(MetaRouting {
                version: tarn_index::routing::ROUTING_VERSION,
                strategy: tarn_index::routing::RANGE_UNIFORM.to_owned(),
                num_clusters: 4,
                num_segments: 2,
                empty_segment_ordinals: vec![1],
            }),
            indexed_files: vec![MetaIndexedFile {
                uri: FILE_A.to_owned(),
                object_identity: FILE_A.to_owned(),
                indexed_row_count: "2".to_owned(),
            }],
            segments: vec![MetaSegment {
                segment_ordinal: 0,
                segment_id: "01927441-8ea5-7f47-a2b5-6f42a2f79c2e".to_owned(),
                object_key: "segment.tidx".to_owned(),
                file_len: "4096".to_owned(),
                footer_offset: "100".to_owned(),
                footer_len: "128".to_owned(),
                referenced_files: vec![MetaFileRef {
                    uri: FILE_A.to_owned(),
                    object_identity: FILE_A.to_owned(),
                }],
            }],
            scan_files: vec![MetaFileRef {
                uri: FILE_B.to_owned(),
                object_identity: FILE_B.to_owned(),
            }],
        }
    }

    fn limits() -> SearchLimits {
        SearchLimits::default()
    }

    // ---- binding tests (preserved behavior, new plumbing) ----

    #[test]
    fn plans_resolve_filters_columns_and_id() {
        let source = source_of(schema(), None, DistanceMetric::Cosine);
        let planned = plan(
            &source,
            &query(
                Some(
                    serde_json::from_str(
                        r#"{"and": [{"field": "year", "op": "gte", "value": 2024},
                                  {"field": "year", "op": "in", "value": [2024, 2025]}]}"#,
                    )
                    .unwrap(),
                ),
                vec!["doc_id", "year"],
            ),
            &PublishedIndex::NotConsulted,
            &limits(),
        )
        .unwrap();
        assert_eq!(
            planned.bound.filter_fields,
            vec![field(2, "year", DataType::Int64, true)]
        );
        assert_eq!(
            planned.bound.projection,
            vec![
                field(1, "doc_id", DataType::String, false),
                field(2, "year", DataType::Int64, true)
            ]
        );
        assert_eq!(
            planned.bound.id_column,
            IdColumn::Field(field(1, "doc_id", DataType::String, false))
        );
        assert_eq!(planned.bound.top_k, 5);
        // The binding carries effective ANN parameters even when no index
        // applies: the request was valid.
        assert!(planned.bound.ann.is_some());
    }

    #[test]
    fn unknown_fields_and_columns_are_invalid_input() {
        let source = source_of(
            vec![field(1, "doc_id", DataType::String, false)],
            None,
            DistanceMetric::Cosine,
        );
        let err = plan(
            &source,
            &query(None, vec!["missing"]),
            &PublishedIndex::NotConsulted,
            &limits(),
        )
        .unwrap_err();
        assert!(matches!(err, SearchError::InvalidInput(_)), "{err}");

        let filter: Filter =
            serde_json::from_str(r#"{"field": "absent", "op": "eq", "value": 1}"#).unwrap();
        let err = plan(
            &source,
            &query(Some(filter), vec![]),
            &PublishedIndex::NotConsulted,
            &limits(),
        )
        .unwrap_err();
        assert!(matches!(err, SearchError::InvalidInput(_)), "{err}");
    }

    #[test]
    fn id_columns_must_be_string_fields() {
        let source = source_of(
            vec![field(1, "n", DataType::Int64, false)],
            Some("n"),
            DistanceMetric::Cosine,
        );
        let err = plan(
            &source,
            &query(None, vec![]),
            &PublishedIndex::NotConsulted,
            &limits(),
        )
        .unwrap_err();
        assert!(matches!(err, SearchError::InvalidInput(_)), "{err}");

        let source = source_of(
            vec![field(1, "n", DataType::Int64, false)],
            None,
            DistanceMetric::Cosine,
        );
        let planned = plan(
            &source,
            &query(None, vec![]),
            &PublishedIndex::NotConsulted,
            &limits(),
        )
        .unwrap();
        assert_eq!(planned.bound.id_column, IdColumn::Locator);
    }

    // ---- parameter validation (rule 1: never bypassed) ----

    #[test]
    fn exact_mode_rejects_ann_parameters() {
        let source = source_of(schema(), None, DistanceMetric::Cosine);
        let meta = meta_fixture();
        let mut request = query(None, vec![]);
        request.mode = Some(SearchMode::Exact);
        request.ann = Some(tarn_core::query::AnnParams {
            nprobe: Some(NonZeroUsize::new(2).unwrap()),
            candidate_limit: None,
        });
        let err = plan(&source, &request, &PublishedIndex::Parsed(&meta), &limits()).unwrap_err();
        assert!(err.to_string().contains("does not accept `ann`"), "{err}");
        // The same request without an index fails identically: validation
        // cannot be bypassed by an absent index.
        let err = plan(&source, &request, &PublishedIndex::Absent, &limits()).unwrap_err();
        assert!(err.to_string().contains("does not accept `ann`"), "{err}");
    }

    #[test]
    fn candidate_budgets_must_cover_top_k_and_respect_the_service_bound() {
        let source = source_of(schema(), None, DistanceMetric::Cosine);
        let with_limit = |limit: Option<usize>| {
            let mut query = query(None, vec![]);
            query.ann = Some(tarn_core::query::AnnParams {
                nprobe: None,
                candidate_limit: limit.map(|value| NonZeroUsize::new(value).unwrap()),
            });
            query
        };
        // Below top_k is refused, never silently raised.
        let err = plan(
            &source,
            &with_limit(Some(4)),
            &PublishedIndex::Absent,
            &limits(),
        )
        .unwrap_err();
        assert!(err.to_string().contains("at least top_k"), "{err}");
        // Above the service bound is refused.
        let err = plan(
            &source,
            &with_limit(Some(70_000)),
            &PublishedIndex::Absent,
            &limits(),
        )
        .unwrap_err();
        assert!(
            err.to_string().contains("exceeds the service bound"),
            "{err}"
        );
        // Omitted takes a default that still covers top_k.
        let planned = plan(
            &source,
            &with_limit(None),
            &PublishedIndex::Absent,
            &limits(),
        )
        .unwrap();
        assert_eq!(planned.bound.ann.unwrap().candidate_limit, 256);

        // A huge top_k cannot be satisfied by the default budget either.
        let mut request = query(None, vec![]);
        request.top_k = NonZeroUsize::new(70_000).unwrap();
        let err = plan(&source, &request, &PublishedIndex::Absent, &limits()).unwrap_err();
        assert!(
            err.to_string().contains("exceeds the service bound"),
            "{err}"
        );

        // nprobe above the service bound is refused.
        let mut request = query(None, vec![]);
        request.ann = Some(tarn_core::query::AnnParams {
            nprobe: Some(NonZeroUsize::new(5000).unwrap()),
            candidate_limit: None,
        });
        let err = plan(&source, &request, &PublishedIndex::Absent, &limits()).unwrap_err();
        assert!(err.to_string().contains("nprobe"), "{err}");
    }

    // ---- access rules (search design §5.3) ----

    #[test]
    fn exact_mode_scans_the_full_snapshot_without_the_index() {
        let source = source_of(schema(), None, DistanceMetric::Cosine);
        let meta = meta_fixture();
        let mut request = query(None, vec![]);
        request.mode = Some(SearchMode::Exact);
        let planned = plan(&source, &request, &PublishedIndex::Parsed(&meta), &limits()).unwrap();
        assert_eq!(planned.reason, PlanReason::ExactRequested);
        let AccessPlan::Scan { files } = &planned.access else {
            panic!("exact must scan");
        };
        assert_eq!(files.len(), 2, "every pinned file");
    }

    #[test]
    fn omitted_mode_and_explicit_auto_behave_identically() {
        let source = source_of(schema(), None, DistanceMetric::Cosine);
        let meta = meta_fixture();
        let mut explicit = query(None, vec![]);
        explicit.mode = Some(SearchMode::Auto);
        let omitted = plan(
            &source,
            &query(None, vec![]),
            &PublishedIndex::Parsed(&meta),
            &limits(),
        )
        .unwrap();
        let auto = plan(
            &source,
            &explicit,
            &PublishedIndex::Parsed(&meta),
            &limits(),
        )
        .unwrap();
        assert_eq!(omitted.reason, auto.reason);
        assert!(matches!(omitted.access, AccessPlan::Ann { .. }));
        assert!(matches!(auto.access, AccessPlan::Ann { .. }));
    }

    #[test]
    fn absent_unreadable_and_invalid_meta_scan_the_full_snapshot() {
        let source = source_of(schema(), None, DistanceMetric::Cosine);
        for (published, expected) in [
            (PublishedIndex::Absent, "no index is published"),
            (
                PublishedIndex::Unreadable {
                    detail: "bad json".to_owned(),
                },
                "unreadable",
            ),
        ] {
            let planned = plan(&source, &query(None, vec![]), &published, &limits()).unwrap();
            assert!(
                planned.reason.to_string().contains(expected),
                "{:?}",
                planned.reason
            );
            assert!(matches!(planned.access, AccessPlan::Scan { .. }));
        }

        // A structurally invalid meta: two segments on one ordinal.
        let mut broken = meta_fixture();
        broken.segments.push(broken.segments[0].clone());
        let planned = plan(
            &source,
            &query(None, vec![]),
            &PublishedIndex::Parsed(&broken),
            &limits(),
        )
        .unwrap();
        assert!(
            matches!(planned.reason, PlanReason::IndexInvalid(_)),
            "{:?}",
            planned.reason
        );
        assert!(matches!(planned.access, AccessPlan::Scan { .. }));
    }

    #[test]
    fn a_binding_mismatch_scans_the_full_snapshot() {
        let source = source_of(schema(), None, DistanceMetric::Cosine);
        // The snapshot moved; the published generation pins the old one.
        let mut drifted = meta_fixture();
        drifted.binding.snapshot.as_mut().unwrap().id = "2".to_owned();
        let planned = plan(
            &source,
            &query(None, vec![]),
            &PublishedIndex::Parsed(&drifted),
            &limits(),
        )
        .unwrap();
        assert!(matches!(planned.reason, PlanReason::BindingMismatch(_)));
        let AccessPlan::Scan { files } = &planned.access else {
            panic!("a binding mismatch must scan");
        };
        assert_eq!(files.len(), 2);
    }

    #[test]
    fn a_zero_row_generation_scans_only_its_declared_scan_files() {
        let source = source_of(schema(), None, DistanceMetric::Cosine);
        let mut zero = meta_fixture();
        zero.indexed_files[0].indexed_row_count = "0".to_owned();
        zero.validate_structure().expect("a zero-row meta is valid");
        let planned = plan(
            &source,
            &query(None, vec![]),
            &PublishedIndex::Parsed(&zero),
            &limits(),
        )
        .unwrap();
        assert_eq!(planned.reason, PlanReason::ZeroIndexedGeneration);
        let AccessPlan::Scan { files } = &planned.access else {
            panic!("a zero-row generation scans its supplement");
        };
        assert_eq!(files.len(), 1, "only the declared scan file");
        assert_eq!(files[0].file_idx, 1, "file B, at its snapshot index");
    }

    #[test]
    fn a_filtered_request_scans_the_full_snapshot() {
        let source = source_of(schema(), None, DistanceMetric::Cosine);
        let meta = meta_fixture();
        let filter: Filter =
            serde_json::from_str(r#"{"field": "year", "op": "gte", "value": 2024}"#).unwrap();
        let planned = plan(
            &source,
            &query(Some(filter), vec![]),
            &PublishedIndex::Parsed(&meta),
            &limits(),
        )
        .unwrap();
        assert_eq!(planned.reason, PlanReason::FilterUnsupported);
        let AccessPlan::Scan { files } = &planned.access else {
            panic!("a filtered request scans");
        };
        assert_eq!(files.len(), 2);
    }

    #[test]
    fn a_zero_norm_cosine_query_scans_the_full_snapshot() {
        let source = source_of(schema(), None, DistanceMetric::Cosine);
        let meta = meta_fixture();
        let mut request = query(None, vec![]);
        request.vector = vec![0.0, 0.0, 0.0];
        let planned = plan(&source, &request, &PublishedIndex::Parsed(&meta), &limits()).unwrap();
        assert_eq!(planned.reason, PlanReason::QueryUnencodable);
        assert!(matches!(planned.access, AccessPlan::Scan { .. }));

        // The same query under L2 is encodable and reaches ANN.
        let source = source_of(schema(), None, DistanceMetric::L2);
        let mut l2_meta = meta_fixture();
        l2_meta.query_config.metric = "l2".to_owned();
        l2_meta.query_config.normalization = "none".to_owned();
        let planned = plan(
            &source,
            &request,
            &PublishedIndex::Parsed(&l2_meta),
            &limits(),
        )
        .unwrap();
        assert!(matches!(planned.reason, PlanReason::AnnSelected));
    }

    #[test]
    fn an_applicable_request_selects_ann_with_effective_parameters() {
        let source = source_of(schema(), None, DistanceMetric::Cosine);
        let meta = meta_fixture();
        let planned = plan(
            &source,
            &query(None, vec![]),
            &PublishedIndex::Parsed(&meta),
            &limits(),
        )
        .unwrap();
        assert_eq!(planned.reason, PlanReason::AnnSelected);
        let AccessPlan::Ann {
            nprobe,
            candidate_limit,
            scan_files,
            ..
        } = &planned.access
        else {
            panic!("an applicable request goes ANN");
        };
        // The default nprobe clamps to the generation's K=4; the default
        // candidate budget covers top_k=5.
        assert_eq!(*nprobe, 4);
        assert_eq!(*candidate_limit, 256);
        assert_eq!(scan_files.len(), 1);
    }

    // ---- filter/literal compilation (preserved behavior) ----

    #[test]
    fn literals_must_coerce_to_the_field_type() {
        let source = source_of(
            vec![field(1, "year", DataType::Int64, true)],
            None,
            DistanceMetric::Cosine,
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
            let result = plan(
                &source,
                &query(Some(filter), vec![]),
                &PublishedIndex::NotConsulted,
                &limits(),
            );
            assert_eq!(result.is_ok(), expected_ok, "literal {literal}");
        }
    }

    #[test]
    fn in_filters_compile_arrays_and_reject_invalid_shapes() {
        let source = source_of(
            vec![field(1, "year", DataType::Int64, true)],
            None,
            DistanceMetric::Cosine,
        );
        let filter: Filter =
            serde_json::from_str(r#"{"field":"year","op":"in","value":[2024,2025]}"#).unwrap();
        let planned = plan(
            &source,
            &query(Some(filter), vec![]),
            &PublishedIndex::NotConsulted,
            &limits(),
        )
        .unwrap();
        assert!(matches!(
            planned.bound.filter,
            Some(CompiledFilter::InList { ref literals, .. })
                if literals == &[LiteralValue::Int64(2024), LiteralValue::Int64(2025)]
        ));

        let filter: Filter =
            serde_json::from_str(r#"{"field":"year","op":"in","value":"2024"}"#).unwrap();
        assert!(
            plan(
                &source,
                &query(Some(filter), vec![]),
                &PublishedIndex::NotConsulted,
                &limits()
            )
            .is_err()
        );
    }

    #[test]
    fn null_checks_have_no_value_and_list_fields_read_the_vector() {
        let source = source_of(schema(), None, DistanceMetric::Cosine);
        for (op, expected) in [("is_null", true), ("is_not_null", false)] {
            let filter: Filter =
                serde_json::from_str(&format!(r#"{{"field":"embedding","op":"{op}"}}"#)).unwrap();
            let planned = plan(
                &source,
                &query(Some(filter), vec![]),
                &PublishedIndex::NotConsulted,
                &limits(),
            )
            .unwrap();
            assert!(matches!(
                planned.bound.filter,
                Some(CompiledFilter::VectorNullCheck { is_null }) if is_null == expected
            ));
            assert_eq!(planned.bound.filter_fields, []);
        }
    }
}
