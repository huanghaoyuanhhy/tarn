//! Adapts mount resolution to the index-build crate.
//!
//! Catalog credentials and provider configuration stay in this composition
//! layer. Durable plans, revision checks and recovery live in
//! `tarn-index-build`, reusable by later build drivers without depending on
//! the server binary.

use tarn_core::mount::MountPath;
use tarn_index_build::{BuildResolveError, BuildResolver, ResolvedBuild};

use crate::service::{MountError, MountService};

impl BuildResolver for MountService {
    async fn resolve_build(&self, path: &MountPath) -> Result<ResolvedBuild, BuildResolveError> {
        let resolved = MountService::resolve_build(self, path)
            .await
            .map_err(|err| match err {
                MountError::NotFound => BuildResolveError::MountMissing,
                MountError::SourceMissing(name) => BuildResolveError::SourceMissing(name),
                MountError::InvalidMount(detail) => BuildResolveError::InvalidMount(detail),
                MountError::TableNotFound(root) => BuildResolveError::TableNotFound(root),
                MountError::Corrupt(detail) => BuildResolveError::CorruptTable(detail),
                MountError::Unsupported(detail) => BuildResolveError::Unsupported(detail),
                MountError::DimensionMismatch { .. } => BuildResolveError::InvalidMount(
                    "dimension mismatch cannot occur without a query".to_owned(),
                ),
                MountError::Store(err) => BuildResolveError::Store(err),
                MountError::Repo(err) => BuildResolveError::Repo(err),
            })?;
        Ok(resolved)
    }
}

#[cfg(test)]
mod tests {
    use tarn_catalog::repository::Catalog;
    use tarn_core::mount::{
        CachePolicy, DistanceMetric, MountPath, MountSpec, TableFormat, VectorSchema,
    };
    use tarn_core::source::{SourceName, SourceSpec};
    use tarn_core::vault::Vault;
    use tarn_format_iceberg::fixtures::sample_table;
    use tarn_index_build::{IndexBuildConfig, IndexBuildService, PublishCondition};
    use tarn_storage::opendal::ObjectStore;

    use super::*;

    #[tokio::test]
    async fn mount_service_drives_plan_capture_through_the_build_library() {
        let catalog = Catalog::new(
            ObjectStore::from_source_spec(&SourceSpec::Ram).unwrap(),
            Vault::Noop,
        );
        let mounts = MountService::new(catalog.clone());
        sample_table()
            .await
            .seed(&mounts.test_store(&SourceSpec::Ram).unwrap())
            .await;
        catalog
            .sources()
            .put(&SourceName::new("lake").unwrap(), SourceSpec::Ram, 1)
            .await
            .unwrap();
        catalog
            .mounts()
            .put(
                &MountPath::new("/finance/reports").unwrap(),
                MountSpec {
                    source: SourceName::new("lake").unwrap(),
                    subpath: "table".into(),
                    format: TableFormat::Iceberg,
                    vector_schema: VectorSchema {
                        column: "embedding".into(),
                        metric: DistanceMetric::Cosine,
                        dimension: 3,
                    },
                    id_column: None,
                    cache_policy: CachePolicy {
                        metadata_ttl_seconds: 300,
                    },
                },
                1,
            )
            .await
            .unwrap();

        let captured = IndexBuildService::new(catalog, mounts)
            .capture_plan(
                &MountPath::new("/finance/reports").unwrap(),
                IndexBuildConfig {
                    num_clusters: 8,
                    num_segments: 2,
                    training_seed: 42,
                    segment_target_bytes: 256 * 1024 * 1024,
                    max_segments: 64,
                    chunk_payload_target_bytes: 2 * 1024 * 1024,
                },
            )
            .await
            .unwrap();
        assert_eq!(captured.record.snapshot_id, Some(1));
        assert_eq!(captured.record.n_plan, 3);
        assert_eq!(
            captured.record.publish_condition,
            PublishCondition::CreateNew
        );
    }
}
