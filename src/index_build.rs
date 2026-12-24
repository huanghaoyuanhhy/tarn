//! Adapts mount resolution to the index-build crate and hosts the
//! command-line build entry points.
//!
//! Catalog credentials and provider configuration stay in this composition
//! layer. Durable plans, revision checks and recovery live in
//! `tarn-index-build`, reusable by later build drivers without depending on
//! the server binary.

use tarn_core::mount::MountPath;
use tarn_index_build::{
    BuildDriver, BuildOutcome, BuildResolveError, BuildResolver, BuildState, DriverConfig,
    IndexBuildConfig, IndexBuildService, ResolvedBuild,
};

use crate::config::Config;
use crate::service::MountService;

impl BuildResolver for MountService {
    async fn resolve_build(&self, path: &MountPath) -> Result<ResolvedBuild, BuildResolveError> {
        MountService::resolve_build(self, path).await
    }
}

/// Command-line overrides for `tarn index-build`.
#[derive(Clone, Copy, Debug)]
pub struct CliBuildOptions {
    pub clusters: u32,
    pub segments: u32,
    pub sample_rows: Option<usize>,
    pub concurrency: usize,
}

/// The build configuration the CLI freezes into every plan it captures:
/// sample-based training reduces `K`/`S` when the accepted sample cannot
/// support them (§4.2).
fn cli_build_config(options: CliBuildOptions) -> IndexBuildConfig {
    IndexBuildConfig {
        num_clusters: options.clusters,
        num_segments: options.segments,
        training_seed: 0,
        segment_target_bytes: 256 * 1024 * 1024,
        max_segments: 64,
        chunk_payload_target_bytes: 2 * 1024 * 1024,
    }
}

/// Compose the catalog, shared store cache and build driver over the startup
/// configuration — the same seams `serve` uses.
fn compose(
    config: &Config,
    driver_config: DriverConfig,
) -> Result<BuildDriver<MountService>, Box<dyn std::error::Error>> {
    let store = tarn_storage::opendal::ObjectStore::from_source_spec(&config.storage)?;
    let vault = config.vault.build()?;
    let catalog = tarn_catalog::repository::Catalog::new(store, vault);
    // One store cache per process: the resolver and the driver must read
    // Source data through the same cache (a `ram` Source is process-local).
    let store_cache = tarn_storage::store_cache::ObjectStoreCache::new();
    let mounts = MountService::new(catalog.clone(), store_cache.clone());
    let service = IndexBuildService::new(catalog.clone(), mounts, store_cache);
    Ok(BuildDriver::new(catalog, service, driver_config))
}

/// Run the `build` command: capture a plan and drive it through the
/// implemented chain. Returns whether the build completed; terminal
/// outcomes print their reasons and report `false`.
///
/// # Errors
/// Configuration, resolution and store faults — request-level failures,
/// not observed build states.
pub async fn run_build(
    config: &Config,
    mount: &str,
    options: CliBuildOptions,
) -> Result<bool, Box<dyn std::error::Error>> {
    let path = MountPath::new(mount.to_owned())
        .map_err(|err| format!("invalid mount path `{mount}`: {err}"))?;
    let mut driver_config = DriverConfig {
        max_stage_concurrency: options.concurrency,
        ..DriverConfig::default()
    };
    if let Some(max_sample_rows) = options.sample_rows {
        driver_config.sample_budget.max_sample_rows = max_sample_rows;
    }
    let driver = compose(config, driver_config)?;
    let outcome = driver.run(&path, cli_build_config(options)).await?;
    Ok(report_outcome(&outcome))
}

/// Run the `resume` command for one build's plan identity.
///
/// # Errors
/// Configuration, plan-load and store faults; observed build states are
/// reported outcomes.
pub async fn run_resume(
    config: &Config,
    tenant: &str,
    index_id: &str,
    plan_id: &str,
    concurrency: usize,
) -> Result<bool, Box<dyn std::error::Error>> {
    let driver_config = DriverConfig {
        max_stage_concurrency: concurrency,
        ..DriverConfig::default()
    };
    let driver = compose(config, driver_config)?;
    let outcome = driver.resume(tenant, index_id, plan_id).await?;
    Ok(report_outcome(&outcome))
}

/// Print the durable outcome and return whether the build completed.
#[allow(clippy::too_many_lines)] // one report per terminal state
fn report_outcome(outcome: &BuildOutcome) -> bool {
    println!(
        "index={} plan={} generation={}",
        outcome.index_id, outcome.plan_id, outcome.index_generation
    );
    // ReduceComplete and Published carry the same facts; only the header
    // line and the `created` flag differ.
    let facts = match &outcome.state {
        BuildState::ReduceComplete {
            manifest_id,
            training_id,
            actual_routing,
            indexed_files,
            indexed_rows,
            scan_files,
            segments,
            empty_ordinals,
            sample,
        } => Some((
            manifest_id,
            training_id,
            actual_routing,
            *indexed_files,
            *indexed_rows,
            *scan_files,
            segments,
            empty_ordinals,
            sample,
            None,
        )),
        BuildState::Published {
            manifest_id,
            training_id,
            actual_routing,
            indexed_files,
            indexed_rows,
            scan_files,
            segments,
            empty_ordinals,
            sample,
            created,
        } => Some((
            manifest_id,
            training_id,
            actual_routing,
            *indexed_files,
            *indexed_rows,
            *scan_files,
            segments,
            empty_ordinals,
            sample,
            Some(*created),
        )),
        _ => None,
    };
    if let Some((
        manifest_id,
        training_id,
        actual_routing,
        indexed_files,
        indexed_rows,
        scan_files,
        segments,
        empty_ordinals,
        sample,
        published,
    )) = facts
    {
        match published {
            Some(created) => println!(
                "published: generation {} is the current index meta ({})",
                outcome.index_generation,
                if created {
                    "first publication, created"
                } else {
                    "replaced the previous generation"
                }
            ),
            None => println!(
                "completed: outputs frozen over accepted manifest {manifest_id} \
                 ({} segments, {} empty ordinals)",
                segments.len(),
                empty_ordinals.len()
            ),
        }
        match training_id.as_deref() {
            Some(id) => println!("training_id={id}"),
            None => println!("training_id=<scan-only: no artifact>"),
        }
        if let Some((k, s)) = actual_routing {
            println!("frozen routing: K={k} S={s}");
        }
        println!(
            "accepted: indexed_files={indexed_files} indexed_rows={indexed_rows} scan_files={scan_files}"
        );
        for segment in segments {
            println!(
                "segment ordinal={} id={} vectors={} length={}",
                segment.ordinal, segment.segment_id, segment.total_vectors, segment.length
            );
        }
        for ordinal in empty_ordinals {
            println!("empty ordinal={ordinal}");
        }
        if let Some(sample) = sample {
            println!(
                "sample: {} usable of {} physical rows ({} deleted, {} NULL, {} unencodable), {} row groups, {} bytes read",
                sample.rows_sampled,
                sample.rows_total,
                sample.rows_deleted,
                sample.rows_null,
                sample.rows_unencodable,
                sample.row_groups_selected,
                sample.read_bytes
            );
        }
        println!(
            "resume with: tarn --config <path> index-resume --index {} --plan {}",
            outcome.index_id, outcome.plan_id
        );
        return true;
    }
    match &outcome.state {
        BuildState::ReduceComplete { .. } | BuildState::Published { .. } => {
            unreachable!("the fact-extracting match above covered these states")
        }
        BuildState::PublishConflict => {
            eprintln!("publish conflict: another generation won the index-meta CAS");
            eprintln!(
                "the winning generation is preserved; this build's original condition was \
                 never refreshed and it will not overwrite"
            );
            false
        }
        BuildState::PublishUnknown { detail } => {
            eprintln!("publish result unknown: {detail}");
            eprintln!(
                "resume with the same index/plan identities to reconcile against the current \
                 index meta; nothing was overwritten to resolve the uncertainty"
            );
            false
        }
        BuildState::Invalidated { stage, reason } => {
            eprintln!("invalidated at stage {stage}: {reason}");
            eprintln!("a new build requires a new plan; rerun `tarn index-build`");
            false
        }
        BuildState::Cancelled { stage, attempts } => {
            eprintln!("cancelled at stage {stage} after {attempts} attempts");
            eprintln!("resume with the same index/plan identities to continue");
            false
        }
        BuildState::Failed {
            stage,
            attempts,
            reason,
        } => {
            eprintln!("failed at stage {stage} after {attempts} attempts: {reason}");
            eprintln!("resume with the same index/plan identities to retry with fresh attempts");
            false
        }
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
    use tarn_storage::opendal::ObjectStore;
    use tarn_storage::store_cache::ObjectStoreCache;

    use super::*;

    fn ram_catalog() -> (Catalog, ObjectStoreCache) {
        (
            Catalog::new(
                ObjectStore::from_source_spec(&SourceSpec::Ram).unwrap(),
                Vault::Noop,
            ),
            ObjectStoreCache::new(),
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
        catalog.init("epoch-test").await.unwrap();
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
        let (catalog, store_cache) = ram_catalog();
        let mounts = MountService::new(catalog.clone(), store_cache.clone());
        let path = seeded_mount(&catalog, &mounts).await;

        let captured = IndexBuildService::new(catalog, mounts, store_cache)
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

    /// Recovery must re-acquire Source access through the store cache the
    /// capture resolved against. A service holding its own cache recovers a
    /// `ram` Source into an empty store: it still reports `Ready`, but every
    /// pinned input looks absent.
    #[tokio::test]
    async fn recovery_reads_the_pinned_inputs_through_the_shared_store_cache() {
        let (catalog, store_cache) = ram_catalog();
        let mounts = MountService::new(catalog.clone(), store_cache.clone());
        let path = seeded_mount(&catalog, &mounts).await;
        // The metadata-only fixture seeds no data bytes; write the object a
        // real table would carry at the pinned data path.
        mounts
            .test_store(&SourceSpec::Ram)
            .unwrap()
            .create_new("table/data/part-a.parquet", b"pinned-data".as_slice())
            .await
            .unwrap();

        let build = IndexBuildService::new(catalog, mounts, store_cache);
        let captured = build.capture_plan(&path, build_config()).await.unwrap();
        let pinned = captured.record.input_files[0].path.clone();
        assert_eq!(pinned, "table/data/part-a.parquet");

        let Recovery::Ready(recovered) = build
            .recover(
                &captured.record.tenant,
                &captured.record.index_id,
                &captured.record.plan_id,
            )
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
        assert_eq!(bytes.as_ref(), b"pinned-data");
    }
}
