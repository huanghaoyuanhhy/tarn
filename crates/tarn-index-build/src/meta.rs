//! The published index-meta JSON (TIDX design §1.4, §9.4) and its
//! construction from validated build facts.
//!
//! One logical index owns one stable `index-meta.json` object key; one CAS
//! on that key switches the complete generation (index-build design §11).
//! The record here is the publication candidate: it is built only from
//! inputs the generation-wide validation already proved (the frozen plan,
//! training record, accepted manifest and output list), and it carries no
//! field that could differ between two constructions from the same facts —
//! no timestamps, no randomness — so a resumed build re-derives byte-identical
//! candidates and reconciliation can compare content, not just identities.
//!
//! Layout notes (TIDX design §1.4):
//!
//! - `meta_version` is the JSON schema version; consumers reject unknown
//!   versions instead of guessing.
//! - `u64` lengths/counts and the snapshot's `i64` are decimal strings, so
//!   JSON consumers limited to 53-bit integers cannot lose precision.
//! - A generation with no indexed vectors publishes the null contract:
//!   `segments = []`, `training = null`, `cluster_routing = null`. Files
//!   proven to hold no searchable rows may still appear in `indexed_files`
//!   with count zero; everything else the build could not encode stays in
//!   `scan_files` (§5).
//! - `object_identity` repeats the file's canonical URI for the first
//!   implementation: pinned Iceberg data files are immutable, so their
//!   metadata URI is their content identity — the same convention the
//!   segment `FileManifest` uses. A future content-hash scheme extends the
//!   opaque field without a format change.

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::map::MapRouting;
use crate::plan::{BuildPlanRecord, INDEXES_PREFIX, PublishCondition};

/// Index-meta JSON schema version. Changing the layout changes the version.
pub const META_SCHEMA_VERSION: u32 = 1;

/// The training-descriptor record version the meta embeds (TIDX design
/// §1.4): the descriptor's own vocabulary, not the artifact's.
pub const TRAINING_DESCRIPTOR_VERSION: u32 = 1;

/// The delete semantics every generation of the first implementation is
/// built under: position deletes applied, equality deletes refused at
/// capture. Queries must reject a generation whose policy they cannot
/// honor.
pub const DELETE_POLICY: &str = "position_deletes_applied";

/// Object key of one index's published meta — the CAS publication target.
/// Re-exported from [`crate::plan`] so the publication contract lives in
/// one place.
#[must_use]
pub fn index_meta_key(index_id: &str) -> String {
    format!("{INDEXES_PREFIX}{index_id}/index-meta.json")
}

/// The binding block: names, paths and revisions plus the deeper identities
/// a query compares against its own freshly pinned view (TIDX design §1.2,
/// §1.4).
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct MetaBinding {
    pub source_name: String,
    pub source_revision: String,
    pub mount_path: String,
    pub mount_revision: String,
    /// Identity of the resolved source storage: the source's canonical
    /// name in the first implementation. The four revision fields are the
    /// primary guard; this field keeps the record self-describing.
    pub source_identity: String,
    /// The table location inside the source (the mount's subpath).
    pub table_identity: String,
    /// The pinned snapshot; `null` when the table had never been written.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub snapshot: Option<MetaSnapshot>,
    /// Digest of the pinned schema (fields with stable ids and types), so a
    /// schema change that no revision field caught still mismatches.
    pub schema_identity: String,
    pub delete_policy: String,
}

/// One pinned snapshot identity.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct MetaSnapshot {
    pub format: String,
    /// The snapshot id as a decimal string (an Iceberg `i64`).
    pub id: String,
}

/// The logical query configuration the meta declares (TIDX design §1.4).
/// The first implementation indexes no scalar fields; the vocabulary stays
/// declared so consumers can distinguish "none configured" from "absent".
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct MetaQueryConfig {
    pub vector_field_id: i32,
    pub dimension: u32,
    pub metric: String,
    pub normalization: String,
    pub zero_vector_policy: String,
    pub scalar_field_ids: Vec<i32>,
}

/// The shared training artifact descriptor.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct MetaTraining {
    pub training_id: String,
    pub version: u32,
    pub object_key: String,
    /// Artifact length as a decimal string.
    pub file_len: String,
    /// CRC32C over the complete artifact bytes, eight hex digits.
    pub crc32c: String,
}

/// The inline cluster routing (TIDX design §8.4). No separate routing
/// artifact exists.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct MetaRouting {
    pub version: u16,
    pub strategy: String,
    pub num_clusters: u32,
    pub num_segments: u32,
    /// Ordinals with no output object, ascending.
    pub empty_segment_ordinals: Vec<u32>,
}

/// One indexed file's published coverage entry.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct MetaIndexedFile {
    pub uri: String,
    pub object_identity: String,
    /// Searchable rows actually encoded, as a decimal string.
    pub indexed_row_count: String,
}

/// One source-file identity record (TIDX design §1.4: `indexed_files`,
/// `scan_files`, and `referenced_files` share this shape).
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct MetaFileRef {
    pub uri: String,
    pub object_identity: String,
}

/// One published segment descriptor: the nonempty ordinal's immutable
/// object and the references its locators resolve through.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct MetaSegment {
    pub segment_ordinal: u32,
    pub segment_id: String,
    pub object_key: String,
    /// Object length as a decimal string.
    pub file_len: String,
    /// Footer offset as a decimal string — the tail-read hint.
    pub footer_offset: String,
    /// Footer length as a decimal string.
    pub footer_len: String,
    pub referenced_files: Vec<MetaFileRef>,
}

/// The complete published generation record (TIDX design §1.4).
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct IndexMeta {
    pub meta_version: u32,
    pub index_id: String,
    pub index_generation: String,
    pub binding: MetaBinding,
    pub query_config: MetaQueryConfig,
    /// `None` for a zero-indexed-vector generation (§5's null contract).
    pub training: Option<MetaTraining>,
    pub cluster_routing: Option<MetaRouting>,
    pub indexed_files: Vec<MetaIndexedFile>,
    /// Only nonempty partitions; their ordinals and the explicit empty
    /// ordinals partition `[0, S)` (§8.4).
    pub segments: Vec<MetaSegment>,
    pub scan_files: Vec<MetaFileRef>,
}

impl IndexMeta {
    /// Construct the publication candidate from validated build facts. The
    /// caller has proved every input: the plan passed its gate, the
    /// training record's artifact re-verified, the accepted manifest and
    /// output list re-derived, and the per-row audit passed. Construction
    /// itself still self-checks the partition invariants — a caller bug
    /// must not become a published lie.
    ///
    /// `zero_indexed_rows` is the generation's `N_indexed = 0` verdict; it
    /// selects the null training/routing contract (§5) even when the build
    /// trained and produced S explicit empty outputs — build artifacts may
    /// retain a training result the published generation omits.
    ///
    /// # Errors
    /// A description of the first violated invariant: a file covered twice,
    /// segment ordinals that do not partition the nonempty ordinals, or a
    /// referenced file outside the indexed set.
    #[allow(clippy::too_many_lines)] // one construction contract, spelled out
    pub fn build(
        plan: &BuildPlanRecord,
        training: Option<(String, String, u64, u32)>,
        routing: Option<MapRouting>,
        empty_ordinals: &[u32],
        segments: &[MetaSegmentInput],
        indexed_rows: &[(u32, u64)],
        scan_files: &[u32],
    ) -> Result<Self, String> {
        // File coverage: indexed ∪ scan = the pinned data files, disjoint.
        // A file with zero encoded rows stays indexed when the build
        // accepted it into the index set (its rows are provably absent —
        // fully deleted); a fallback file is scan-only.
        let mut indexed = Vec::with_capacity(indexed_rows.len());
        let mut seen_indexed = std::collections::BTreeSet::new();
        for (input_file_id, rows) in indexed_rows {
            if !seen_indexed.insert(*input_file_id) {
                return Err(format!(
                    "input file {input_file_id} is indexed more than once"
                ));
            }
            let file = plan
                .input_files
                .get(usize::try_from(*input_file_id).map_err(|_| "file id overflow")?)
                .ok_or_else(|| format!("input file {input_file_id} is not pinned by the plan"))?;
            indexed.push(MetaIndexedFile {
                uri: file.uri.clone(),
                object_identity: file.uri.clone(),
                indexed_row_count: rows.to_string(),
            });
        }
        let mut scan = Vec::with_capacity(scan_files.len());
        let mut seen_scan = std::collections::BTreeSet::new();
        for input_file_id in scan_files {
            if !seen_scan.insert(*input_file_id) {
                return Err(format!(
                    "input file {input_file_id} is scanned more than once"
                ));
            }
            if seen_indexed.contains(input_file_id) {
                return Err(format!(
                    "input file {input_file_id} is both indexed and scanned"
                ));
            }
            let file = plan
                .input_files
                .get(usize::try_from(*input_file_id).map_err(|_| "file id overflow")?)
                .ok_or_else(|| format!("input file {input_file_id} is not pinned by the plan"))?;
            scan.push(MetaFileRef {
                uri: file.uri.clone(),
                object_identity: file.uri.clone(),
            });
        }
        if seen_indexed.len() + seen_scan.len() != plan.input_files.len() {
            return Err(format!(
                "coverage covers {} files but the plan pins {}",
                seen_indexed.len() + seen_scan.len(),
                plan.input_files.len()
            ));
        }

        // Segments: one per nonempty ordinal, disjoint from the declared
        // empties; every referenced file belongs to the indexed set.
        let mut segment_records = Vec::with_capacity(segments.len());
        let mut seen_ordinals = std::collections::BTreeSet::new();
        for segment in segments {
            if !seen_ordinals.insert(segment.ordinal) {
                return Err(format!(
                    "ordinal {} has more than one segment",
                    segment.ordinal
                ));
            }
            if empty_ordinals.contains(&segment.ordinal) {
                return Err(format!(
                    "ordinal {} is both a segment and a declared empty",
                    segment.ordinal
                ));
            }
            let mut referenced = Vec::with_capacity(segment.referenced_files.len());
            for input_file_id in &segment.referenced_files {
                let file = plan
                    .input_files
                    .get(usize::try_from(*input_file_id).map_err(|_| "file id overflow")?)
                    .ok_or_else(|| {
                        format!(
                            "segment {} references unpinned file {input_file_id}",
                            segment.ordinal
                        )
                    })?;
                if !seen_indexed.contains(input_file_id) {
                    return Err(format!(
                        "segment {} references file {} which the generation does not index",
                        segment.ordinal, input_file_id
                    ));
                }
                referenced.push(MetaFileRef {
                    uri: file.uri.clone(),
                    object_identity: file.uri.clone(),
                });
            }
            segment_records.push(MetaSegment {
                segment_ordinal: segment.ordinal,
                segment_id: segment.segment_id.clone(),
                object_key: segment.object_key.clone(),
                file_len: segment.length.to_string(),
                footer_offset: segment.footer_offset.to_string(),
                footer_len: segment.footer_len.to_string(),
                referenced_files: referenced,
            });
        }

        // The zero-row contract: any generation with no indexed vectors —
        // scan-only training, or a trained build whose every ordinal came
        // out empty — publishes without training, routing or segments (§5).
        let total_indexed: u64 = indexed_rows.iter().map(|(_, rows)| rows).sum();
        let (training_record, cluster_routing) = if total_indexed == 0 {
            (None, None)
        } else {
            let Some((training_id, object_key, file_len, crc32c)) = training else {
                return Err("an indexed generation must name its training artifact".to_owned());
            };
            let routing = routing.ok_or("an indexed generation must inline its routing")?;
            if empty_ordinals.len() + segment_records.len()
                != usize::try_from(routing.num_segments).map_err(|_| "segment count overflow")?
            {
                return Err(format!(
                    "{} segments plus {} empties do not partition [0, {})",
                    segment_records.len(),
                    empty_ordinals.len(),
                    routing.num_segments
                ));
            }
            (
                Some(MetaTraining {
                    training_id,
                    version: TRAINING_DESCRIPTOR_VERSION,
                    object_key,
                    file_len: file_len.to_string(),
                    crc32c: format!("{crc32c:08x}"),
                }),
                Some(MetaRouting {
                    version: routing_version(plan.routing.version)?,
                    strategy: plan.routing.strategy.clone(),
                    num_clusters: routing.num_clusters,
                    num_segments: routing.num_segments,
                    empty_segment_ordinals: empty_ordinals.to_vec(),
                }),
            )
        };

        let metric = plan.metric;
        Ok(Self {
            meta_version: META_SCHEMA_VERSION,
            index_id: plan.index_id.clone(),
            index_generation: plan.index_generation.clone(),
            binding: MetaBinding {
                source_name: plan.binding.source_name.clone(),
                source_revision: plan.binding.source_revision.clone(),
                mount_path: plan.binding.mount_path.clone(),
                mount_revision: plan.binding.mount_revision.clone(),
                source_identity: plan.binding.source_name.clone(),
                table_identity: plan.table_root.clone(),
                snapshot: plan.snapshot_id.map(|id| MetaSnapshot {
                    format: "iceberg".to_owned(),
                    id: id.to_string(),
                }),
                schema_identity: schema_identity(&plan.schema),
                delete_policy: DELETE_POLICY.to_owned(),
            },
            query_config: MetaQueryConfig {
                vector_field_id: plan.vector_field_id.0,
                dimension: plan.dimension,
                metric: metric_name(metric),
                normalization: normalization_name(metric),
                zero_vector_policy: "raw_scan_fallback".to_owned(),
                scalar_field_ids: Vec::new(),
            },
            training: training_record,
            cluster_routing,
            indexed_files: indexed,
            segments: segment_records,
            scan_files: scan,
        })
    }

    /// Structural validation of a loaded meta against the plan it claims
    /// (the query-side mirror of [`Self::build`]). Identity and binding
    /// fields must equal the plan's; the ordinal partition and file
    /// coverage must be exact. `actual_routing` is the frozen K/S the
    /// build actually trained with — the plan pins the planned values and
    /// §4.2 sample reduction may lower them, so the published routing is
    /// compared against the training facts, never the planned ones. Deep
    /// payload checks remain the TIDX reader's contract (§8.3); this
    /// validates the generation-wide record.
    ///
    /// # Errors
    /// A description of the first violated invariant.
    #[allow(clippy::too_many_lines)] // one invariant table, walked once
    pub fn validate(
        &self,
        plan: &BuildPlanRecord,
        actual_routing: Option<(u32, u32)>,
    ) -> Result<(), String> {
        if self.meta_version != META_SCHEMA_VERSION {
            return Err(format!(
                "meta version {} is not supported",
                self.meta_version
            ));
        }
        for (field, stored, expected) in [
            ("index_id", &self.index_id, &plan.index_id),
            (
                "index_generation",
                &self.index_generation,
                &plan.index_generation,
            ),
            (
                "binding.source_name",
                &self.binding.source_name,
                &plan.binding.source_name,
            ),
            (
                "binding.source_revision",
                &self.binding.source_revision,
                &plan.binding.source_revision,
            ),
            (
                "binding.mount_path",
                &self.binding.mount_path,
                &plan.binding.mount_path,
            ),
            (
                "binding.mount_revision",
                &self.binding.mount_revision,
                &plan.binding.mount_revision,
            ),
            (
                "binding.table_identity",
                &self.binding.table_identity,
                &plan.table_root,
            ),
        ] {
            if stored != expected {
                return Err(format!(
                    "meta claims {field} `{stored}` but the plan pins `{expected}`"
                ));
            }
        }
        if self.binding.delete_policy != DELETE_POLICY {
            return Err(format!(
                "meta delete policy `{}` is not `{DELETE_POLICY}`",
                self.binding.delete_policy
            ));
        }
        match (&self.binding.snapshot, plan.snapshot_id) {
            (Some(snapshot), Some(id)) => {
                if snapshot.format != "iceberg" || snapshot.id != id.to_string() {
                    return Err("meta snapshot binding disagrees with the plan".to_owned());
                }
            }
            (None, None) => {}
            _ => return Err("meta snapshot presence disagrees with the plan".to_owned()),
        }
        if self.binding.schema_identity != schema_identity(&plan.schema) {
            return Err("meta schema identity does not match the pinned schema".to_owned());
        }
        if self.query_config.vector_field_id != plan.vector_field_id.0
            || self.query_config.dimension != plan.dimension
            || self.query_config.metric != metric_name(plan.metric)
        {
            return Err("meta query configuration disagrees with the plan".to_owned());
        }
        // Coverage: exact disjoint partition of the pinned files.
        let mut indexed_ids = std::collections::BTreeSet::new();
        for file in &self.indexed_files {
            let Some((id, plan_file)) = plan
                .input_files
                .iter()
                .enumerate()
                .find(|(_, f)| f.uri == file.uri)
            else {
                return Err(format!(
                    "indexed file `{}` is not pinned by the plan",
                    file.uri
                ));
            };
            let id = u32::try_from(id).map_err(|_| "file id overflow")?;
            if !indexed_ids.insert(id) {
                return Err(format!("file `{}` is indexed more than once", file.uri));
            }
            if file.object_identity != file.uri {
                return Err(format!(
                    "indexed file `{}` carries a foreign identity",
                    file.uri
                ));
            }
            if file.indexed_row_count.parse::<u64>().is_err() {
                return Err(format!(
                    "indexed file `{}` count is not a decimal u64",
                    file.uri
                ));
            }
            let _ = plan_file;
        }
        let mut scan_ids = std::collections::BTreeSet::new();
        for file in &self.scan_files {
            let Some((id, _)) = plan
                .input_files
                .iter()
                .enumerate()
                .find(|(_, f)| f.uri == file.uri)
            else {
                return Err(format!(
                    "scan file `{}` is not pinned by the plan",
                    file.uri
                ));
            };
            let id = u32::try_from(id).map_err(|_| "file id overflow")?;
            if !scan_ids.insert(id) {
                return Err(format!("file `{}` is scanned more than once", file.uri));
            }
            if file.object_identity != file.uri {
                return Err(format!(
                    "scan file `{}` carries a foreign identity",
                    file.uri
                ));
            }
        }
        if indexed_ids.intersection(&scan_ids).next().is_some() {
            return Err("a file is both indexed and scanned".to_owned());
        }
        if indexed_ids.len() + scan_ids.len() != plan.input_files.len() {
            return Err(format!(
                "meta covers {} files but the plan pins {}",
                indexed_ids.len() + scan_ids.len(),
                plan.input_files.len()
            ));
        }

        // Ordinals and routing.
        let mut segment_ordinals = std::collections::BTreeSet::new();
        for segment in &self.segments {
            if !segment_ordinals.insert(segment.segment_ordinal) {
                return Err(format!("ordinal {} appears twice", segment.segment_ordinal));
            }
            if segment.file_len.parse::<u64>().is_err()
                || segment.footer_offset.parse::<u64>().is_err()
                || segment.footer_len.parse::<u64>().is_err()
            {
                return Err(format!(
                    "segment {} carries a non-decimal length or footer range",
                    segment.segment_ordinal
                ));
            }
            if uuid::Uuid::parse_str(&segment.segment_id).is_err() {
                return Err(format!(
                    "segment {} id is not a UUID",
                    segment.segment_ordinal
                ));
            }
            let derived = crate::reduce::segment_object_key(
                &plan.index_id,
                &plan.index_generation,
                &segment.segment_id,
            );
            if derived != segment.object_key {
                return Err(format!(
                    "segment {} key `{}` does not match the derived `{derived}`",
                    segment.segment_ordinal, segment.object_key
                ));
            }
            for file in &segment.referenced_files {
                let Some((id, _)) = plan
                    .input_files
                    .iter()
                    .enumerate()
                    .find(|(_, f)| f.uri == file.uri)
                else {
                    return Err(format!(
                        "segment {} references unpinned file `{}`",
                        segment.segment_ordinal, file.uri
                    ));
                };
                let id = u32::try_from(id).map_err(|_| "file id overflow")?;
                if !indexed_ids.contains(&id) {
                    return Err(format!(
                        "segment {} references file `{}` outside the indexed set",
                        segment.segment_ordinal, file.uri
                    ));
                }
            }
        }
        match (&self.cluster_routing, &self.training) {
            (Some(routing), Some(training)) => {
                if routing.version != plan.routing.version
                    || routing.strategy != plan.routing.strategy
                {
                    return Err("meta routing vocabulary disagrees with the plan".to_owned());
                }
                let Some((actual_k, actual_s)) = actual_routing else {
                    return Err(
                        "the caller pins no actual routing but the meta inlines one".to_owned()
                    );
                };
                if routing.num_clusters != actual_k || routing.num_segments != actual_s {
                    return Err(format!(
                        "meta routing K={} S={} disagrees with the frozen routing \
                         K={actual_k} S={actual_s}",
                        routing.num_clusters, routing.num_segments
                    ));
                }
                let mut empties = std::collections::BTreeSet::new();
                for ordinal in &routing.empty_segment_ordinals {
                    if *ordinal >= routing.num_segments {
                        return Err(format!("empty ordinal {ordinal} is outside [0, S)"));
                    }
                    if !empties.insert(*ordinal) {
                        return Err(format!("empty ordinal {ordinal} appears twice"));
                    }
                    if segment_ordinals.contains(ordinal) {
                        return Err(format!("ordinal {ordinal} is both a segment and empty"));
                    }
                }
                if empties.len() + segment_ordinals.len()
                    != usize::try_from(routing.num_segments)
                        .map_err(|_| "segment count overflow")?
                {
                    return Err("segments and empty ordinals do not partition [0, S)".to_owned());
                }
                if uuid::Uuid::parse_str(&training.training_id).is_err() {
                    return Err("training id is not a UUID".to_owned());
                }
                let derived = crate::stage::training_artifact_key(
                    &plan.index_id,
                    &plan.index_generation,
                    &training.training_id,
                );
                if derived != training.object_key {
                    return Err(format!(
                        "training key `{}` does not match the derived `{derived}`",
                        training.object_key
                    ));
                }
                if training.version != TRAINING_DESCRIPTOR_VERSION
                    || training.file_len.parse::<u64>().is_err()
                    || training.crc32c.len() != 8
                    || u32::from_str_radix(&training.crc32c, 16).is_err()
                {
                    return Err("training descriptor shape is invalid".to_owned());
                }
            }
            (None, None) => {
                // The zero-row contract: no routing, no training, no
                // segments — but the file coverage above stays explicit.
                if !self.segments.is_empty() {
                    return Err("a zero-indexed generation must publish no segments".to_owned());
                }
            }
            _ => return Err("routing and training must be present or absent together".to_owned()),
        }
        Ok(())
    }
}

/// One segment's construction input: everything the validation stage
/// proved, before the meta turns it into published strings.
#[derive(Clone, Debug)]
pub struct MetaSegmentInput {
    pub ordinal: u32,
    pub segment_id: String,
    pub object_key: String,
    pub length: u64,
    pub footer_offset: u64,
    pub footer_len: u64,
    /// The contributing plan files' `input_file_id`s, ascending.
    pub referenced_files: Vec<u32>,
}

/// The schema identity digest: SHA-256 over the schema's canonical JSON
/// (fields with stable ids and types). A digest, not a content address:
/// the four revision fields and snapshot binding are the primary guards;
/// this catches a schema that changed under an unchanged revision pair.
#[must_use]
pub fn schema_identity(schema: &tarn_core::schema::Schema) -> String {
    let bytes = serde_json::to_vec(schema).unwrap_or_default();
    let digest = Sha256::digest(&bytes);
    let mut hex = String::with_capacity(64);
    for byte in digest {
        use std::fmt::Write as _;
        let _ = write!(hex, "{byte:02x}");
    }
    hex
}

/// The published metric name (`snake_case`, as `DistanceMetric` serializes).
fn metric_name(metric: tarn_core::mount::DistanceMetric) -> String {
    match metric {
        tarn_core::mount::DistanceMetric::Cosine => "cosine".to_owned(),
        tarn_core::mount::DistanceMetric::L2 => "l2".to_owned(),
        tarn_core::mount::DistanceMetric::Ip => "ip".to_owned(),
    }
}

/// The preprocessing the metric implies (TIDX design §6.1): cosine
/// unit-normalizes; plain L2/IP store vectors unchanged.
fn normalization_name(metric: tarn_core::mount::DistanceMetric) -> String {
    match metric {
        tarn_core::mount::DistanceMetric::Cosine => "unit_l2".to_owned(),
        _ => "none".to_owned(),
    }
}

/// The routing vocabulary version the plan froze, as the meta embeds it.
fn routing_version(version: u16) -> Result<u16, String> {
    if version == tarn_index::routing::ROUTING_VERSION {
        Ok(version)
    } else {
        Err(format!("routing version {version} is not supported"))
    }
}

/// The publish intent record (index-build design §11, §12): the durable
/// "publication was attempted with exactly this candidate and this
/// original condition" marker, persisted before the CAS so a crash,
/// timeout or lost response leaves enough evidence to reconcile.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct PublishIntent {
    pub schema_version: u32,
    pub index_id: String,
    pub plan_id: String,
    pub index_generation: String,
    /// The exact candidate bytes' length and CRC32C: reconciliation
    /// compares content, not just the generation id.
    pub candidate_len: u64,
    pub candidate_crc32c: u32,
    /// The original publication condition captured at plan time, verbatim.
    /// Never refreshed, never re-derived from current state (§11).
    pub condition: PublishCondition,
    pub created_at_unix: u64,
}

impl PublishIntent {
    /// Structural validation against the plan the intent claims.
    ///
    /// # Errors
    /// A description of the first violated invariant.
    pub fn validate(&self, plan: &BuildPlanRecord) -> Result<(), String> {
        if self.schema_version != PUBLISH_INTENT_SCHEMA_VERSION {
            return Err(format!(
                "publish intent schema version {} is not supported",
                self.schema_version
            ));
        }
        for (field, stored, expected) in [
            ("index_id", &self.index_id, &plan.index_id),
            ("plan_id", &self.plan_id, &plan.plan_id),
            (
                "index_generation",
                &self.index_generation,
                &plan.index_generation,
            ),
        ] {
            if stored != expected {
                return Err(format!(
                    "publish intent claims {field} `{stored}` but the plan pins `{expected}`"
                ));
            }
        }
        if self.candidate_len == 0 {
            return Err("a publish intent must bind a candidate".to_owned());
        }
        match &self.condition {
            PublishCondition::CreateNew => {}
            PublishCondition::Replace { token } => {
                if token.is_empty() {
                    return Err("a replace condition must carry its original token".to_owned());
                }
            }
        }
        Ok(())
    }
}

/// Publish-intent record schema version.
pub const PUBLISH_INTENT_SCHEMA_VERSION: u32 = 1;

/// The persisted publication result (§11): written once the CAS
/// definitively succeeded or the current meta proved the publication
/// landed. Its absence is never evidence of failure — reconciliation
/// handles the crash window (§12's result-unknown row).
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct PublishResult {
    pub schema_version: u32,
    pub index_id: String,
    pub plan_id: String,
    pub index_generation: String,
    /// The candidate this result confirms: same content the intent bound.
    pub candidate_len: u64,
    pub candidate_crc32c: u32,
    /// The condition the successful CAS used (the intent's, verbatim).
    pub condition: PublishCondition,
    pub published_at_unix: u64,
}

impl PublishResult {
    /// Structural validation against the plan and the intent it confirms.
    ///
    /// # Errors
    /// A description of the first violated invariant.
    pub fn validate(&self, plan: &BuildPlanRecord, intent: &PublishIntent) -> Result<(), String> {
        if self.schema_version != PUBLISH_RESULT_SCHEMA_VERSION {
            return Err(format!(
                "publish result schema version {} is not supported",
                self.schema_version
            ));
        }
        for (field, stored, expected) in [
            ("index_id", &self.index_id, &plan.index_id),
            ("plan_id", &self.plan_id, &plan.plan_id),
            (
                "index_generation",
                &self.index_generation,
                &plan.index_generation,
            ),
        ] {
            if stored != expected {
                return Err(format!(
                    "publish result claims {field} `{stored}` but the plan pins `{expected}`"
                ));
            }
        }
        if self.candidate_len != intent.candidate_len
            || self.candidate_crc32c != intent.candidate_crc32c
        {
            return Err(
                "publish result confirms a different candidate than the intent bound".to_owned(),
            );
        }
        if self.condition != intent.condition {
            return Err("publish result condition differs from the intent".to_owned());
        }
        Ok(())
    }
}

/// Publish-result record schema version.
pub const PUBLISH_RESULT_SCHEMA_VERSION: u32 = 1;

/// Object key of one build's publish intent.
#[must_use]
pub fn publish_intent_key(index_id: &str, plan_id: &str) -> String {
    format!("{INDEXES_PREFIX}{index_id}/builds/{plan_id}/publish-intent.json")
}

/// Object key of one build's publish result.
#[must_use]
pub fn publish_result_key(index_id: &str, plan_id: &str) -> String {
    format!("{INDEXES_PREFIX}{index_id}/builds/{plan_id}/publish-result.json")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::map::MapRouting;
    use crate::plan::{PlanBinding, PublishCondition};

    fn plan_fixture() -> BuildPlanRecord {
        let plan = BuildPlanRecord {
            schema_version: crate::plan::PLAN_SCHEMA_VERSION,
            plan_id: uuid::Uuid::new_v4().to_string(),
            index_generation: uuid::Uuid::new_v4().to_string(),
            index_id: "idx".to_owned(),
            binding: PlanBinding {
                mount_path: "/x".to_owned(),
                mount_revision: "m1".to_owned(),
                source_name: "lake".to_owned(),
                source_revision: "s1".to_owned(),
            },
            table_root: "table".to_owned(),
            metadata_location: "table/metadata/v1.metadata.json".to_owned(),
            snapshot_id: Some(42),
            schema: tarn_core::schema::Schema {
                fields: vec![tarn_core::schema::Field {
                    id: tarn_core::schema::FieldId(3),
                    name: "embedding".to_owned(),
                    data_type: tarn_core::schema::DataType::List {
                        element: Box::new(tarn_core::schema::DataType::Float32),
                    },
                    nullable: true,
                }],
            },
            vector_column: "embedding".to_owned(),
            vector_field_id: tarn_core::schema::FieldId(3),
            dimension: 3,
            metric: tarn_core::mount::DistanceMetric::Cosine,
            bits_per_dim: 1,
            routing: crate::plan::PlanRouting {
                version: tarn_index::routing::ROUTING_VERSION,
                strategy: tarn_index::routing::RANGE_UNIFORM.to_owned(),
                num_clusters: 4,
                num_segments: 2,
            },
            config: crate::plan::IndexBuildConfig {
                num_clusters: 4,
                num_segments: 2,
                training_seed: 0,
                segment_target_bytes: 1,
                max_segments: 64,
                chunk_payload_target_bytes: 1,
            },
            n_plan: 2,
            input_files: vec![
                crate::plan::PlanInputFile {
                    input_file_id: 0,
                    uri: "s3://bucket/table/data/a.parquet".to_owned(),
                    path: "table/data/a.parquet".to_owned(),
                    file_size_in_bytes: 10,
                    record_count: 2,
                    sequence_number: 0,
                },
                crate::plan::PlanInputFile {
                    input_file_id: 1,
                    uri: "s3://bucket/table/data/b.parquet".to_owned(),
                    path: "table/data/b.parquet".to_owned(),
                    file_size_in_bytes: 10,
                    record_count: 0,
                    sequence_number: 0,
                },
            ],
            position_deletes: Vec::new(),
            publish_condition: PublishCondition::CreateNew,
        };
        plan.validate().expect("fixture plan validates");
        plan
    }

    /// The trained facts the meta builder consumes: the descriptor and
    /// routing use the plan's real identities so the derived keys agree.
    /// The training descriptor triple the meta builder consumes.
    type TrainedDescriptor = (String, String, u64, u32);

    #[allow(clippy::type_complexity)]
    fn trained_facts(plan: &BuildPlanRecord) -> (Option<TrainedDescriptor>, Option<MapRouting>) {
        let training_id = uuid::Uuid::new_v4().to_string();
        let key = crate::stage::training_artifact_key(
            &plan.index_id,
            &plan.index_generation,
            &training_id,
        );
        (
            Some((training_id, key, 512, 0x1234_5678)),
            Some(MapRouting {
                num_clusters: 4,
                num_segments: 2,
            }),
        )
    }

    fn segment_input(plan: &BuildPlanRecord, ordinal: u32, id: &str) -> MetaSegmentInput {
        MetaSegmentInput {
            ordinal,
            segment_id: id.to_owned(),
            object_key: crate::reduce::segment_object_key(
                &plan.index_id,
                &plan.index_generation,
                id,
            ),
            length: 4096,
            footer_offset: 100,
            footer_len: 128,
            referenced_files: vec![0],
        }
    }

    #[test]
    fn the_built_meta_has_a_fixed_key_set() {
        let plan = plan_fixture();
        let (training, routing) = trained_facts(&plan);
        let segment = segment_input(&plan, 0, "01927441-8ea5-7f47-a2b5-6f42a2f79c1f");
        let meta = IndexMeta::build(
            &plan,
            training,
            routing,
            &[1],
            &[segment],
            &[(0, 2), (1, 0)],
            &[],
        )
        .expect("the meta builds");
        meta.validate(
            &plan,
            Some((
                routing.expect("routing").num_clusters,
                routing.expect("routing").num_segments,
            )),
        )
        .expect("the built meta validates");

        let value: serde_json::Value = serde_json::to_value(&meta).unwrap();
        let keys: Vec<&str> = value
            .as_object()
            .unwrap()
            .keys()
            .map(String::as_str)
            .collect();
        assert_eq!(
            keys,
            vec![
                "binding",
                "cluster_routing",
                "index_generation",
                "index_id",
                "indexed_files",
                "meta_version",
                "query_config",
                "scan_files",
                "segments",
                "training",
            ]
        );
        let binding: Vec<&str> = value["binding"]
            .as_object()
            .unwrap()
            .keys()
            .map(String::as_str)
            .collect();
        assert_eq!(
            binding,
            vec![
                "delete_policy",
                "mount_path",
                "mount_revision",
                "schema_identity",
                "snapshot",
                "source_identity",
                "source_name",
                "source_revision",
                "table_identity",
            ]
        );
        // u64/i64 values are decimal strings; the crc is eight hex digits.
        assert_eq!(value["indexed_files"][0]["indexed_row_count"], "2");
        assert_eq!(value["segments"][0]["file_len"], "4096");
        assert_eq!(value["segments"][0]["footer_offset"], "100");
        assert_eq!(value["binding"]["snapshot"]["id"], "42");
        assert_eq!(value["training"]["crc32c"], "12345678");
    }

    #[test]
    fn the_zero_row_contract_omits_training_routing_and_segments() {
        let mut plan = plan_fixture();
        plan.input_files.clear();
        plan.n_plan = 0;
        let meta = IndexMeta::build(&plan, None, None, &[], &[], &[], &[])
            .expect("the scan-only meta builds");
        assert!(meta.training.is_none());
        assert!(meta.cluster_routing.is_none());
        assert_eq!(meta.segments.len(), 0);
        meta.validate(&plan, None).expect("the null meta validates");

        // A trained build with zero indexed rows omits the trained facts
        // too — build artifacts may retain them, the generation does not.
        let full_plan = plan_fixture();
        let (training, routing) = trained_facts(&full_plan);
        let meta = IndexMeta::build(&full_plan, training, routing, &[0, 1], &[], &[(0, 0)], &[1])
            .expect("the zero-row meta builds");
        assert!(meta.training.is_none());
        assert!(meta.cluster_routing.is_none());
        meta.validate(&full_plan, None)
            .expect("the zero-row meta validates");
    }

    #[test]
    fn coverage_violations_are_refused_at_construction() {
        let plan = plan_fixture();
        let (training, routing) = trained_facts(&plan);
        let segment = segment_input(&plan, 0, "01927441-8ea5-7f47-a2b5-6f42a2f79c1f");

        // A file both indexed and scanned.
        let err = IndexMeta::build(
            &plan,
            training.clone(),
            routing,
            &[1],
            std::slice::from_ref(&segment),
            &[(0, 2), (1, 0)],
            &[0],
        )
        .unwrap_err();
        assert!(err.contains("both indexed and scanned"), "{err}");

        // Coverage missing a pinned file.
        let err = IndexMeta::build(
            &plan,
            training.clone(),
            routing,
            &[],
            std::slice::from_ref(&segment),
            &[(0, 2)],
            &[],
        )
        .unwrap_err();
        assert!(
            err.contains("coverage covers") || err.contains("do not partition"),
            "{err}"
        );

        // The same ordinal twice.
        let err = IndexMeta::build(
            &plan,
            training.clone(),
            routing,
            &[1],
            &[
                segment.clone(),
                segment_input(&plan, 0, "01927441-8ea5-7f47-a2b5-6f42a2f79c2e"),
            ],
            &[(0, 2), (1, 0)],
            &[],
        )
        .unwrap_err();
        assert!(err.contains("more than one segment"), "{err}");

        // A segment and an explicit empty claiming the same ordinal.
        let err = IndexMeta::build(
            &plan,
            training.clone(),
            routing,
            &[0, 1],
            std::slice::from_ref(&segment),
            &[(0, 2), (1, 0)],
            &[],
        )
        .unwrap_err();
        assert!(err.contains("both a segment and a declared empty"), "{err}");

        // An indexed generation without a training descriptor.
        let err =
            IndexMeta::build(&plan, None, routing, &[1], &[], &[(0, 2), (1, 0)], &[]).unwrap_err();
        assert!(err.contains("must name its training artifact"), "{err}");
    }

    /// A loaded meta must agree with the plan it claims: a tampered
    /// binding, coverage or routing field fails validation.
    #[test]
    fn a_tampered_meta_fails_validation() {
        let plan = plan_fixture();
        let (training, routing) = trained_facts(&plan);
        let segment = segment_input(&plan, 0, "01927441-8ea5-7f47-a2b5-6f42a2f79c1f");
        let meta = IndexMeta::build(
            &plan,
            training,
            routing,
            &[1],
            &[segment],
            &[(0, 2), (1, 0)],
            &[],
        )
        .expect("the meta builds");

        let mut wrong_revision = meta.clone();
        wrong_revision.binding.source_revision = "other".to_owned();
        assert!(
            wrong_revision
                .validate(&plan, Some((4, 2)))
                .unwrap_err()
                .contains("source_revision"),
        );

        let mut wrong_snapshot = meta.clone();
        wrong_snapshot
            .binding
            .snapshot
            .as_mut()
            .expect("snapshot")
            .id = "7".to_owned();
        assert!(
            wrong_snapshot
                .validate(&plan, Some((4, 2)))
                .unwrap_err()
                .contains("snapshot"),
        );

        let mut wrong_routing = meta.clone();
        if let Some(route) = wrong_routing.cluster_routing.as_mut() {
            route.num_segments = 8;
        }
        assert!(
            wrong_routing
                .validate(&plan, Some((4, 2)))
                .unwrap_err()
                .contains("routing"),
        );

        let mut overlapping = meta.clone();
        if let Some(route) = overlapping.cluster_routing.as_mut() {
            route.empty_segment_ordinals.push(0);
        }
        assert!(
            overlapping
                .validate(&plan, Some((4, 2)))
                .unwrap_err()
                .contains("both a segment and empty"),
        );

        let mut foreign_key = meta;
        if let Some(training) = foreign_key.training.as_mut() {
            training.object_key = "somewhere/else".to_owned();
        }
        assert!(
            foreign_key
                .validate(&plan, Some((4, 2)))
                .unwrap_err()
                .contains("training key"),
        );
    }
}
