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
    use tarn_index_build::{IndexBuildConfig, IndexBuildService, PublishCondition, Recovery};
    use tarn_storage::data_plane::DataPlane;
    use tarn_storage::opendal::ObjectStore;

    use super::*;

    fn ram_catalog() -> (Catalog, DataPlane) {
        (
            Catalog::new(
                ObjectStore::from_source_spec(&SourceSpec::Ram).unwrap(),
                Vault::Noop,
            ),
            DataPlane::new(),
        )
    }

    fn build_config() -> IndexBuildConfig {
        IndexBuildConfig {
            num_clusters: 8,
            num_segments: 2,
            training_seed: 42,
            segment_target_bytes: 256 * 1024 * 1024,
            max_segments: 64,
            chunk_payload_target_bytes: 2 * 1024 * 1024,
        }
    }

    /// Register the `lake` Source and the `/finance/reports` mount over the
    /// sample Iceberg table, seeded through the mount service's own store.
    async fn seeded_mount(catalog: &Catalog, mounts: &MountService) -> MountPath {
        sample_table()
            .await
            .seed(&mounts.test_store(&SourceSpec::Ram).unwrap())
            .await;
        catalog
            .sources()
            .put(&SourceName::new("lake").unwrap(), SourceSpec::Ram, 1)
            .await
            .unwrap();
        let path = MountPath::new("/finance/reports").unwrap();
        catalog
            .mounts()
            .put(
                &path,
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
        path
    }

    #[tokio::test]
    async fn mount_service_drives_plan_capture_through_the_build_library() {
        let (catalog, data_plane) = ram_catalog();
        let mounts = MountService::new(catalog.clone(), data_plane.clone());
        let path = seeded_mount(&catalog, &mounts).await;

        let captured = IndexBuildService::new(catalog, mounts, data_plane)
            .capture_plan(&path, build_config())
            .await
            .unwrap();
        assert_eq!(captured.record.snapshot_id, Some(1));
        assert_eq!(captured.record.n_plan, 3);
        assert_eq!(
            captured.record.publish_condition,
            PublishCondition::CreateNew
        );
    }

    /// Recovery must re-acquire Source access through the data plane the
    /// capture resolved against. A service holding its own plane recovers a
    /// `ram` Source into an empty store: it still reports `Ready`, but every
    /// pinned input looks absent.
    #[tokio::test]
    async fn recovery_reads_the_pinned_inputs_through_the_shared_data_plane() {
        let (catalog, data_plane) = ram_catalog();
        let mounts = MountService::new(catalog.clone(), data_plane.clone());
        let path = seeded_mount(&catalog, &mounts).await;
        // The metadata-only fixture seeds no data bytes; write the object a
        // real table would carry at the pinned data path.
        mounts
            .test_store(&SourceSpec::Ram)
            .unwrap()
            .create_new("table/data/part-a.parquet", b"pinned-data")
            .await
            .unwrap();

        let build = IndexBuildService::new(catalog, mounts, data_plane);
        let captured = build.capture_plan(&path, build_config()).await.unwrap();
        let pinned = captured.record.input_files[0].path.clone();
        assert_eq!(pinned, "table/data/part-a.parquet");

        let Recovery::Ready(recovered) = build
            .recover(&captured.record.index_id, &captured.record.plan_id)
            .await
            .unwrap()
        else {
            panic!("a fresh plan must recover");
        };
        assert_eq!(recovered.plan, captured.record);
        // Both the pinned metadata document and the pinned data file read
        // back through the recovered store: it is the capture's store.
        assert!(
            recovered
                .store
                .read_plain(&captured.record.metadata_location)
                .await
                .unwrap()
                .is_some()
        );
        let bytes = recovered
            .store
            .read_plain(&pinned)
            .await
            .unwrap()
            .expect("the recovered store reads the pinned data file");
        assert_eq!(bytes, b"pinned-data");
    }
}
