//! HTTP request/response bodies. They never echo provider credentials: the
//! Source API response carries only identity, provider kind, status and
//! creation time, and the Mount API response carries the published mapping
//! plus, for mounts a reader can resolve, the observed table state (the
//! status analogue: computed on read, never persisted).

use serde::Serialize;
use tarn_catalog::repository::{MountEntity, SourceEntity};
use tarn_core::io::ObjectReads;
use tarn_core::mount::{CachePolicy, TableFormat, VectorSchema};
use tarn_core::schema::DataType;

use crate::service::{MountError, MountView, SearchOutcome};

/// Source identity and provider kind as published in the catalog; observed
/// state lives under `status` (the k8s status analogue). `phase` is
/// `published` wherever nothing has been observed yet (PUT, list), `ready`
/// when the single-GET connectivity probe answered and `unreachable` — with
/// a `reason` — when it failed.
#[derive(Debug, Serialize)]
pub struct SourceResponse {
    pub source_name: String,
    pub provider: &'static str,
    pub status: SourceStatusResponse,
    pub revision: String,
    pub created_at: u64,
    pub updated_at: u64,
}

#[derive(Debug, Serialize)]
pub struct SourceStatusResponse {
    pub phase: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
}

impl SourceResponse {
    fn base(entity: &SourceEntity, status: SourceStatusResponse) -> Self {
        Self {
            source_name: entity.name.as_str().to_owned(),
            provider: entity.spec.provider_name(),
            status,
            revision: entity.revision.clone(),
            created_at: entity.created_at,
            updated_at: entity.updated_at,
        }
    }

    /// The catalog-published metadata only, as answered by PUT and list:
    /// nothing has been observed about the backend yet.
    #[must_use]
    pub fn published(entity: &SourceEntity) -> Self {
        Self::base(
            entity,
            SourceStatusResponse {
                phase: "published",
                reason: None,
            },
        )
    }

    /// The single-GET response with the connectivity probe outcome.
    #[must_use]
    pub fn probed(entity: &SourceEntity, probe: Result<(), String>) -> Self {
        let status = match probe {
            Ok(()) => SourceStatusResponse {
                phase: "ready",
                reason: None,
            },
            Err(reason) => SourceStatusResponse {
                phase: "unreachable",
                reason: Some(reason),
            },
        };
        Self::base(entity, status)
    }
}

/// Mount metadata as published in the catalog, with the observed table state
/// under `status` (the k8s status analogue): computed on read for formats
/// with a reader, never persisted. `phase` is `published` where nothing has
/// been observed (PUT, list, formats without a reader), `pending` for an
/// `auto` mount whose subpath holds no table yet, `ready` once the table
/// resolved, and a failure phase — `unresolvable`, `invalid`, `unreachable`
/// or `error`, always with a `reason` — otherwise.
#[derive(Debug, Serialize)]
pub struct MountResponse {
    pub path: String,
    pub source: String,
    pub subpath: String,
    pub format: TableFormat,
    pub status: MountStatusResponse,
    pub vector_schema: VectorSchema,
    pub cache_policy: CachePolicy,
    pub revision: String,
    /// The engine-minted, write-once index-plane identity of this mount.
    pub index_id: String,
    pub created_at: u64,
    pub updated_at: u64,
}

#[derive(Debug, Serialize)]
pub struct MountStatusResponse {
    pub phase: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub snapshot_id: Option<i64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub schema: Option<Vec<FieldResponse>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stats: Option<TableStatsResponse>,
}

impl MountStatusResponse {
    fn unobserved() -> Self {
        Self {
            phase: "published",
            reason: None,
            snapshot_id: None,
            schema: None,
            stats: None,
        }
    }
}

impl MountResponse {
    /// The catalog-published metadata only, as answered by PUT and list.
    #[must_use]
    pub fn published(entity: &MountEntity) -> Self {
        Self {
            path: entity.path.as_str().to_owned(),
            source: entity.spec.source.as_str().to_owned(),
            subpath: entity.spec.subpath.clone(),
            format: entity.spec.format,
            status: MountStatusResponse::unobserved(),
            vector_schema: entity.spec.vector_schema.clone(),
            cache_policy: entity.spec.cache_policy,
            revision: entity.revision.clone(),
            index_id: entity.index_id.clone(),
            created_at: entity.created_at,
            updated_at: entity.updated_at,
        }
    }

    /// The single-GET response: publishes the on-read observation under
    /// `status`. Only request-level failures (a missing mount, catalog
    /// faults) fail the request before this is built.
    #[must_use]
    pub fn of_view(view: &MountView) -> Self {
        let mut response = Self::published(&view.entity);
        match &view.observation {
            Ok(Some(snapshot)) => {
                response.status.phase = "ready";
                response.status.snapshot_id = snapshot.snapshot_id;
                response.status.schema = Some(
                    snapshot
                        .schema
                        .fields
                        .iter()
                        .map(FieldResponse::of)
                        .collect(),
                );
                response.status.stats = Some(TableStatsResponse {
                    total_data_files: snapshot.total_data_files(),
                    total_records: snapshot.total_records(),
                });
            }
            // Nothing to observe: an `auto` mount is waiting for its table to
            // appear, while formats without a reader stay at `published`.
            Ok(None) => {
                response.status.phase = if view.entity.spec.format == TableFormat::Auto {
                    "pending"
                } else {
                    "published"
                };
            }
            Err(err) => {
                response.status.phase = observation_phase(err);
                response.status.reason = Some(err.to_string());
            }
        }
        response
    }
}

/// The `status.phase` vocabulary for observed mount failures.
fn observation_phase(err: &MountError) -> &'static str {
    match err {
        MountError::SourceMissing(_) | MountError::TableNotFound(_) => "unresolvable",
        MountError::InvalidMount(_) => "invalid",
        MountError::Store(_) => "unreachable",
        // Request-level failures never reach the status channel (`view`
        // fails the request for a missing record and catalog faults, search
        // rejects a dimension mismatch before observing anything), so they
        // can only land here as a bug; classify them as `error` too.
        MountError::Corrupt(_)
        | MountError::Unsupported(_)
        | MountError::NotFound
        | MountError::DimensionMismatch { .. }
        | MountError::Repo(_) => "error",
    }
}

/// One schema field in the design's rendered form (`fixed_size_list[1536,
/// float32]`), not the serde shape of the internal vocabulary.
#[derive(Debug, Serialize)]
pub struct FieldResponse {
    pub name: String,
    #[serde(rename = "type")]
    pub field_type: String,
    pub nullable: bool,
}

impl FieldResponse {
    fn of(field: &tarn_core::schema::Field) -> Self {
        Self {
            name: field.name.clone(),
            field_type: render_data_type(&field.data_type),
            nullable: field.nullable,
        }
    }
}

#[derive(Debug, Serialize)]
pub struct TableStatsResponse {
    pub total_data_files: usize,
    pub total_records: u64,
}

/// The search response (MVP design §3.3): native-metric scores, hits ordered
/// best first. `returned_hits` is the length of `hits` (at most `top_k`), not
/// the number of matching rows. `counters`, `ann`, `io` and `index_io` are the request's loss
/// vector (search design §11) — pruning and scan work, the ANN pipeline's
/// work, and the object-store reads both planes cost — for load analysis
/// today and a cost-based optimizer later.
#[derive(Debug, Serialize)]
pub struct SearchResponse {
    pub took_ms: u64,
    pub returned_hits: usize,
    /// The access path that produced the response: `scan` or `ann`. A request
    /// that planned ANN and fell back reports `scan` with the fallback reason,
    /// never an ANN success.
    pub execution: &'static str,
    /// Why that path was chosen (or why an ANN attempt aborted).
    pub plan_reason: String,
    /// The published generation a completed ANN ran on, or a valid zero-row
    /// generation proved coverage with; absent for plain scans.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub index_generation: Option<String>,
    /// The ANN pipeline's counters; present when the index plane was
    /// consulted (including aborted attempts).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ann: Option<AnnCountersResponse>,
    /// Source-plane object-store reads.
    pub io: ObjectReads,
    /// Index-plane object-store reads; zero unless the request used the
    /// published index.
    pub index_io: ObjectReads,
    pub counters: CountersResponse,
    pub hits: Vec<SearchHitResponse>,
}

/// The ANN pipeline's observability counters (search design §11).
#[derive(Debug, Serialize)]
pub struct AnnCountersResponse {
    pub probed_clusters: usize,
    pub empty_clusters: usize,
    pub segments_opened: usize,
    pub chunks_read: usize,
    pub rows_scored: usize,
    pub candidates_kept: usize,
    pub rerank_rows: usize,
    pub rerank_row_groups: usize,
    pub supplement_files: usize,
    /// The generation an aborted attempt ran under.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub attempted_generation: Option<String>,
}

#[derive(Debug, Serialize)]
pub struct CountersResponse {
    pub files_total: usize,
    pub files_scanned: usize,
    pub row_groups_total: usize,
    pub row_groups_scanned: usize,
    pub rows_scanned: usize,
    pub rows_selected: usize,
}

/// One hit: the id column's value (or the row locator), the metric's native
/// score, and the requested payload columns.
#[derive(Debug, Serialize)]
pub struct SearchHitResponse {
    pub id: String,
    pub score: f32,
    pub fields: std::collections::BTreeMap<String, serde_json::Value>,
}

impl SearchResponse {
    #[must_use]
    pub fn of(outcome: SearchOutcome) -> Self {
        let SearchOutcome {
            response,
            io,
            index_io,
        } = outcome;
        Self {
            took_ms: response.took_ms,
            returned_hits: response.returned_hits,
            execution: match response.execution {
                tarn_query::Execution::Scan => "scan",
                tarn_query::Execution::Ann => "ann",
            },
            plan_reason: response.plan_reason.to_string(),
            index_generation: response.index_generation,
            ann: response.ann.map(|ann| AnnCountersResponse {
                probed_clusters: ann.probed_clusters,
                empty_clusters: ann.empty_clusters,
                segments_opened: ann.segments_opened,
                chunks_read: ann.chunks_read,
                rows_scored: ann.rows_scored,
                candidates_kept: ann.candidates_kept,
                rerank_rows: ann.rerank_rows,
                rerank_row_groups: ann.rerank_row_groups,
                supplement_files: ann.supplement_files,
                attempted_generation: ann.attempted_generation,
            }),
            io,
            index_io,
            counters: CountersResponse {
                files_total: response.counters.files_total,
                files_scanned: response.counters.files_scanned,
                row_groups_total: response.counters.row_groups_total,
                row_groups_scanned: response.counters.row_groups_scanned,
                rows_scanned: response.counters.rows_scanned,
                rows_selected: response.counters.rows_selected,
            },
            hits: response
                .hits
                .into_iter()
                .map(|hit| SearchHitResponse {
                    id: hit.id,
                    score: hit.score,
                    fields: hit.fields,
                })
                .collect(),
        }
    }
}

fn render_data_type(data_type: &DataType) -> String {
    match data_type {
        DataType::Boolean => "boolean".into(),
        DataType::Int32 => "int32".into(),
        DataType::Int64 => "int64".into(),
        DataType::Float32 => "float32".into(),
        DataType::Float64 => "float64".into(),
        DataType::String => "string".into(),
        DataType::List { element } => format!("list[{}]", render_data_type(element)),
        DataType::FixedSizeList { size, element } => {
            format!("fixed_size_list[{size}, {}]", render_data_type(element))
        }
    }
}
