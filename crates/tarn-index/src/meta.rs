//! The published index-meta JSON (TIDX design §1.4, §9.4): the vocabulary
//! the build publishes and the query validates.
//!
//! One logical index owns one stable `index-meta.json` object key; one CAS
//! on that key switches the complete generation (index-build design §11).
//! The record carries no field that could differ between two constructions
//! from the same facts — no timestamps, no randomness — so a resumed build
//! re-derives a byte-identical candidate and reconciliation can compare
//! content, not just identities.
//!
//! Construction from build facts stays in `tarn-index-build`; this module
//! owns the types, the schema-identity digest and the validation a consumer
//! can run against a binding view of its own (search design §14.1). Keeping
//! both here is what lets the query read and check a generation without
//! depending on the build driver.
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
//!   `scan_files`.
//! - `object_identity` repeats the file's canonical URI for the first
//!   implementation: pinned Iceberg data files are immutable, so their
//!   metadata URI is their content identity — the same convention the
//!   segment `FileManifest` uses. A future content-hash scheme extends the
//!   opaque field without a format change.

use std::collections::BTreeSet;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use tarn_core::tenant::{TenantId, tenant_root};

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

/// Prefix of one tenant's index plane: every published meta chain, training
/// artifact and segment object lives under it. Published data only — the
/// build workspace sits beside it under [`staging_root`].
#[must_use]
pub fn indexes_prefix(tenant: &TenantId) -> String {
    format!("{}indexes/", tenant_root(tenant))
}

/// Prefix of one tenant's build workspace: every intermediate artifact of
/// every build lives under it, keyed by index and plan. Nothing here is
/// referenced by a published meta chain, so the whole prefix is safe to
/// sweep by age.
#[must_use]
pub fn staging_root(tenant: &TenantId) -> String {
    format!("{}staging/", tenant_root(tenant))
}

/// Prefix of one index's meta version chain: one immutable `IndexMeta`
/// snapshot per published generation, committed by atomically creating the
/// next version (the same protocol the catalog plane runs per tenant).
#[must_use]
pub fn index_meta_versions_prefix(tenant: &TenantId, index_id: &str) -> String {
    format!("{}{index_id}/meta/versions/", indexes_prefix(tenant))
}

/// Object key of one published meta version. Versions start at 1; the name
/// is the version subtracted from `u64::MAX` (Lance V2 naming), so the
/// lexicographically first key of an ascending listing is the newest.
///
/// Returns `None` for version 0, which no chain ever contains.
#[must_use]
pub fn index_meta_version_key(tenant: &TenantId, index_id: &str, version: u64) -> Option<String> {
    tarn_core::chain::version_object_key(&index_meta_versions_prefix(tenant, index_id), version)
}

/// The newest published meta version of an index from a listing under its
/// chain prefix, or `None` when nothing was published yet.
#[must_use]
pub fn index_meta_head_from_keys(
    tenant: &TenantId,
    index_id: &str,
    keys: &[String],
) -> Option<u64> {
    tarn_core::chain::head_from_keys(&index_meta_versions_prefix(tenant, index_id), keys)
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
    /// `None` for a zero-indexed-vector generation (the null contract).
    pub training: Option<MetaTraining>,
    pub cluster_routing: Option<MetaRouting>,
    pub indexed_files: Vec<MetaIndexedFile>,
    /// Only nonempty partitions; their ordinals and the explicit empty
    /// ordinals partition `[0, S)` (TIDX design §8.4).
    pub segments: Vec<MetaSegment>,
    pub scan_files: Vec<MetaFileRef>,
}

/// The binding a consumer holds on its side of the comparison (search
/// design §14.1): the identities of the resolved source, mount, table and
/// schema, the pinned snapshot, the query configuration it will execute,
/// and the pinned data files. A build fills it from its plan; a query fills
/// it from its request-scoped view.
#[derive(Clone, Copy, Debug)]
pub struct BindingView<'a> {
    pub index_id: &'a str,
    pub index_generation: &'a str,
    pub source_name: &'a str,
    pub source_revision: &'a str,
    pub mount_path: &'a str,
    pub mount_revision: &'a str,
    pub table_identity: &'a str,
    /// The pinned snapshot as `(format, id)`; `None` for a never-written
    /// table.
    pub snapshot: Option<(&'a str, &'a str)>,
    pub schema_identity: &'a str,
    pub vector_field_id: i32,
    pub dimension: u32,
    pub metric: &'a str,
    pub normalization: &'a str,
    /// Every pinned data file's URI, in the snapshot's own order.
    pub files: &'a [&'a str],
}

impl IndexMeta {
    /// Validation that needs nothing but the record itself: the version,
    /// the null contract, the decimal/UUID shapes, every URI restated by
    /// its identity, and the ordinal partition. Deep payload checks remain
    /// the TIDX reader's contract (TIDX design §8.3); this validates the
    /// generation-wide record.
    ///
    /// # Errors
    /// A description of the first violated invariant.
    #[allow(clippy::too_many_lines)] // one invariant table, walked once
    pub fn validate_structure(&self) -> Result<(), String> {
        if self.meta_version != META_SCHEMA_VERSION {
            return Err(format!(
                "meta version {} is not supported",
                self.meta_version
            ));
        }
        if self.binding.delete_policy != DELETE_POLICY {
            return Err(format!(
                "meta delete policy `{}` is not `{DELETE_POLICY}`",
                self.binding.delete_policy
            ));
        }

        // Coverage entries: the identity repeats the URI in the first
        // implementation, and every encoded count is a decimal u64.
        let mut indexed = BTreeSet::new();
        for file in &self.indexed_files {
            if !indexed.insert(file.uri.as_str()) {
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
        }
        let mut scanned = BTreeSet::new();
        for file in &self.scan_files {
            if !scanned.insert(file.uri.as_str()) {
                return Err(format!("file `{}` is scanned more than once", file.uri));
            }
            if file.object_identity != file.uri {
                return Err(format!(
                    "scan file `{}` carries a foreign identity",
                    file.uri
                ));
            }
        }
        if indexed.intersection(&scanned).next().is_some() {
            return Err("a file is both indexed and scanned".to_owned());
        }

        // Ordinals: unique, shaped, disjoint from the declared empties, and
        // every referenced file belongs to the indexed set.
        let mut ordinals = BTreeSet::new();
        for segment in &self.segments {
            if !ordinals.insert(segment.segment_ordinal) {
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
            for file in &segment.referenced_files {
                if !indexed.contains(file.uri.as_str()) {
                    return Err(format!(
                        "segment {} references file `{}` outside the indexed set",
                        segment.segment_ordinal, file.uri
                    ));
                }
            }
        }

        match (&self.cluster_routing, &self.training) {
            (Some(routing), Some(training)) => {
                if routing.version != crate::routing::ROUTING_VERSION {
                    return Err(format!(
                        "meta routing version {} is not supported",
                        routing.version
                    ));
                }
                let mut empties = BTreeSet::new();
                for ordinal in &routing.empty_segment_ordinals {
                    if *ordinal >= routing.num_segments {
                        return Err(format!("empty ordinal {ordinal} is outside [0, S)"));
                    }
                    if !empties.insert(*ordinal) {
                        return Err(format!("empty ordinal {ordinal} appears twice"));
                    }
                    if ordinals.contains(ordinal) {
                        return Err(format!("ordinal {ordinal} is both a segment and empty"));
                    }
                }
                if empties.len() + ordinals.len()
                    != usize::try_from(routing.num_segments)
                        .map_err(|_| "segment count overflow")?
                {
                    return Err(format!(
                        "meta routing: {} segments plus {} empties do not partition [0, {})",
                        ordinals.len(),
                        empties.len(),
                        routing.num_segments
                    ));
                }
                if uuid::Uuid::parse_str(&training.training_id).is_err() {
                    return Err("training id is not a UUID".to_owned());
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

    /// Validation against a consumer's binding view: every identity, the
    /// snapshot, the schema digest, the query configuration and the exact
    /// disjoint coverage of the pinned files. This is the query-side mirror
    /// of the build's own gate; the derived object keys stay the builder's
    /// concern.
    ///
    /// # Errors
    /// A description of the first violated invariant.
    pub fn validate_binding(&self, view: &BindingView<'_>) -> Result<(), String> {
        for (field, stored, expected) in [
            ("index_id", &self.index_id, view.index_id),
            (
                "index_generation",
                &self.index_generation,
                view.index_generation,
            ),
            (
                "binding.source_name",
                &self.binding.source_name,
                view.source_name,
            ),
            (
                "binding.source_revision",
                &self.binding.source_revision,
                view.source_revision,
            ),
            (
                "binding.mount_path",
                &self.binding.mount_path,
                view.mount_path,
            ),
            (
                "binding.mount_revision",
                &self.binding.mount_revision,
                view.mount_revision,
            ),
            (
                "binding.table_identity",
                &self.binding.table_identity,
                view.table_identity,
            ),
            (
                "binding.schema_identity",
                &self.binding.schema_identity,
                view.schema_identity,
            ),
            (
                "query_config.metric",
                &self.query_config.metric,
                view.metric,
            ),
            (
                "query_config.normalization",
                &self.query_config.normalization,
                view.normalization,
            ),
        ] {
            if stored != expected {
                return Err(format!(
                    "meta claims {field} `{stored}` but the binding pins `{expected}`"
                ));
            }
        }
        match (&self.binding.snapshot, view.snapshot) {
            (Some(snapshot), Some((format, id))) => {
                if snapshot.format != format || snapshot.id != id {
                    return Err("meta snapshot disagrees with the binding".to_owned());
                }
            }
            (None, None) => {}
            _ => return Err("meta snapshot presence disagrees with the binding".to_owned()),
        }
        if self.query_config.vector_field_id != view.vector_field_id
            || self.query_config.dimension != view.dimension
        {
            return Err("meta query configuration disagrees with the binding".to_owned());
        }

        // Coverage: exact disjoint partition of the pinned files.
        if self.indexed_files.len() + self.scan_files.len() != view.files.len() {
            return Err(format!(
                "meta covers {} files but the binding pins {}",
                self.indexed_files.len() + self.scan_files.len(),
                view.files.len()
            ));
        }
        let pinned: BTreeSet<&str> = view.files.iter().copied().collect();
        for uri in self
            .indexed_files
            .iter()
            .map(|file| file.uri.as_str())
            .chain(self.scan_files.iter().map(|file| file.uri.as_str()))
        {
            if !pinned.contains(uri) {
                return Err(format!("meta file `{uri}` is not pinned by the binding"));
            }
        }
        Ok(())
    }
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
#[must_use]
pub fn metric_name(metric: tarn_core::mount::DistanceMetric) -> String {
    match metric {
        tarn_core::mount::DistanceMetric::Cosine => "cosine".to_owned(),
        tarn_core::mount::DistanceMetric::L2 => "l2".to_owned(),
        tarn_core::mount::DistanceMetric::Ip => "ip".to_owned(),
    }
}

/// The preprocessing the metric implies (TIDX design §6.1): cosine
/// unit-normalizes; plain L2/IP store vectors unchanged.
#[must_use]
pub fn normalization_name(metric: tarn_core::mount::DistanceMetric) -> String {
    match metric {
        tarn_core::mount::DistanceMetric::Cosine => "unit_l2".to_owned(),
        _ => "none".to_owned(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const FILE_A: &str = "s3://bucket/table/data/a.parquet";
    const FILE_B: &str = "s3://bucket/table/data/b.parquet";

    fn file_ref(uri: &str) -> MetaFileRef {
        MetaFileRef {
            uri: uri.to_owned(),
            object_identity: uri.to_owned(),
        }
    }

    /// One trained generation over two files; K=4/S=2 with ordinal 1 empty.
    fn meta_fixture() -> IndexMeta {
        IndexMeta {
            meta_version: META_SCHEMA_VERSION,
            index_id: "idx".to_owned(),
            index_generation: "gen".to_owned(),
            binding: MetaBinding {
                source_name: "lake".to_owned(),
                source_revision: "s1".to_owned(),
                mount_path: "/x".to_owned(),
                mount_revision: "m1".to_owned(),
                source_identity: "lake".to_owned(),
                table_identity: "table".to_owned(),
                snapshot: Some(MetaSnapshot {
                    format: "iceberg".to_owned(),
                    id: "42".to_owned(),
                }),
                schema_identity: "abc123".to_owned(),
                delete_policy: DELETE_POLICY.to_owned(),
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
                version: crate::routing::ROUTING_VERSION,
                strategy: crate::routing::RANGE_UNIFORM.to_owned(),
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
                referenced_files: vec![file_ref(FILE_A)],
            }],
            scan_files: vec![file_ref(FILE_B)],
        }
    }

    fn binding_view<'a>(meta: &'a IndexMeta, files: &'a [&'a str]) -> BindingView<'a> {
        BindingView {
            index_id: &meta.index_id,
            index_generation: &meta.index_generation,
            source_name: &meta.binding.source_name,
            source_revision: &meta.binding.source_revision,
            mount_path: &meta.binding.mount_path,
            mount_revision: &meta.binding.mount_revision,
            table_identity: &meta.binding.table_identity,
            snapshot: Some(("iceberg", "42")),
            schema_identity: &meta.binding.schema_identity,
            vector_field_id: meta.query_config.vector_field_id,
            dimension: meta.query_config.dimension,
            metric: &meta.query_config.metric,
            normalization: &meta.query_config.normalization,
            files,
        }
    }

    /// The fixture is well formed and agrees with its own binding — the
    /// positive control for every tamper below.
    #[test]
    fn a_well_formed_generation_validates() {
        let meta = meta_fixture();
        meta.validate_structure().expect("structure");
        meta.validate_binding(&binding_view(&meta, &[FILE_A, FILE_B]))
            .expect("binding");
    }

    #[test]
    fn meta_version_key_follows_the_documented_layout() {
        let tenant = TenantId::new("team-1").unwrap();
        assert_eq!(
            index_meta_version_key(&tenant, "idx-1", 1).as_deref(),
            Some("_tarn/v1/tenants/team-1/indexes/idx-1/meta/versions/18446744073709551614.json")
        );
    }

    /// Each identity is load-bearing: changing one field must name it, so a
    /// query cannot silently accept a generation built against another
    /// revision, snapshot, schema or metric.
    #[test]
    fn binding_drift_names_the_field_that_moved() {
        let files = [FILE_A, FILE_B];
        // The view comes from a pristine record: tampering the meta below
        // must not also move the view it is compared against.
        let pristine = meta_fixture();
        let view = binding_view(&pristine, &files);

        let mut wrong_revision = meta_fixture();
        wrong_revision.binding.source_revision = "s2".to_owned();
        let err = wrong_revision.validate_binding(&view).unwrap_err();
        assert!(err.contains("source_revision"), "{err}");

        let mut wrong_schema = meta_fixture();
        wrong_schema.binding.schema_identity = "other".to_owned();
        let err = wrong_schema.validate_binding(&view).unwrap_err();
        assert!(err.contains("schema_identity"), "{err}");

        let mut wrong_metric = meta_fixture();
        wrong_metric.query_config.metric = "l2".to_owned();
        let err = wrong_metric.validate_binding(&view).unwrap_err();
        assert!(err.contains("metric"), "{err}");

        // The view pins a different snapshot: presence and content are both
        // checked, not just the id.
        let meta = meta_fixture();
        let mut drifted = binding_view(&pristine, &files);
        drifted.snapshot = Some(("iceberg", "43"));
        assert!(
            meta.validate_binding(&drifted)
                .unwrap_err()
                .contains("snapshot")
        );
        drifted.snapshot = None;
        assert!(
            meta.validate_binding(&drifted)
                .unwrap_err()
                .contains("snapshot")
        );
    }

    /// Coverage must be an exact partition of the pinned files: a drop, an
    /// extra file, or an unpinned URI all fail.
    #[test]
    fn coverage_must_partition_the_pinned_files() {
        let meta = meta_fixture();
        assert!(
            meta.validate_binding(&binding_view(&meta, &[FILE_A]))
                .unwrap_err()
                .contains("meta covers")
        );
        assert!(
            meta.validate_binding(&binding_view(&meta, &[FILE_A, FILE_B, "s3://other/c"]))
                .unwrap_err()
                .contains("meta covers")
        );

        // A scan file the view does not pin survives the structure check
        // (its identity still repeats the URI) and fails the binding one.
        let mut foreign = meta.clone();
        foreign.scan_files = vec![file_ref("s3://elsewhere/c.parquet")];
        foreign.validate_structure().expect("structure still holds");
        assert!(
            foreign
                .validate_binding(&binding_view(&foreign, &[FILE_A, FILE_B]))
                .unwrap_err()
                .contains("not pinned by the binding")
        );
    }

    /// The structural half needs no view: the null contract, the ordinal
    /// partition, the identity restatement and the descriptor shapes all
    /// fail on their own.
    #[test]
    fn structure_refuses_a_broken_generation() {
        let mut missing_segment = meta_fixture();
        missing_segment.segments.clear();
        assert!(
            missing_segment
                .validate_structure()
                .unwrap_err()
                .contains("partition")
        );

        let mut foreign_identity = meta_fixture();
        foreign_identity.indexed_files[0].object_identity = "s3://elsewhere".to_owned();
        assert!(
            foreign_identity
                .validate_structure()
                .unwrap_err()
                .contains("foreign identity")
        );

        let mut bad_crc = meta_fixture();
        if let Some(training) = bad_crc.training.as_mut() {
            training.crc32c = "zzzzzzzz".to_owned();
        }
        assert!(
            bad_crc
                .validate_structure()
                .unwrap_err()
                .contains("training descriptor")
        );

        // The zero-row contract: no training may still carry segments.
        let mut null_contract = meta_fixture();
        null_contract.training = None;
        null_contract.cluster_routing = None;
        assert!(
            null_contract
                .validate_structure()
                .unwrap_err()
                .contains("no segments")
        );
    }
}
