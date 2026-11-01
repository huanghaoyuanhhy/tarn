//! Mount resolution: the composition shared by the Mount API and, later,
//! search. Resolving a mount reads its catalog record, the Source record it
//! names, and — for table formats with a reader — the table's current
//! snapshot. The transport layer maps `MountError` onto HTTP statuses; this
//! module moves into the planned namespace crate when routing lands.

use tarn_catalog::repository::{Catalog, MountEntity, RepoError};
use tarn_core::mount::{MountPath, MountSpec, TableFormat};
use tarn_core::schema::DataType;
use tarn_core::source::SourceName;
use tarn_format_iceberg::{IcebergReader, PathResolver, ReaderError, TableSnapshot};
use tarn_storage::data_plane::DataPlane;
use tarn_storage::opendal::StoreError;

/// A resolved mount: the published record plus, for formats with a reader,
/// the table's current snapshot.
#[derive(Clone, Debug)]
pub struct MountView {
    pub entity: MountEntity,
    /// `None` for formats without a reader (and for `auto` mounts whose
    /// subpath holds no Iceberg metadata).
    pub snapshot: Option<TableSnapshot>,
}

#[derive(Debug, thiserror::Error)]
pub enum MountError {
    #[error("mount not found")]
    NotFound,
    #[error("source {0} is not registered; the mount cannot be resolved")]
    SourceMissing(SourceName),
    #[error("no table metadata found under `{0}`")]
    TableNotFound(String),
    #[error("invalid mount: {0}")]
    InvalidMount(String),
    #[error("corrupt table metadata: {0}")]
    Corrupt(String),
    #[error("{0}")]
    Unsupported(String),
    #[error(transparent)]
    Store(#[from] StoreError),
    #[error(transparent)]
    Repo(#[from] RepoError),
}

/// Resolves logical mount paths against the catalog and the table-format
/// readers. Cheaply cloneable; data-plane operators are reused inside.
#[derive(Clone)]
pub struct MountService {
    catalog: Catalog,
    data_plane: DataPlane,
}

impl MountService {
    #[must_use]
    pub fn new(catalog: Catalog) -> Self {
        Self {
            catalog,
            data_plane: DataPlane::new(),
        }
    }

    /// Resolve a mount path into its record and current snapshot view.
    ///
    /// # Errors
    /// `NotFound` for missing mounts, `SourceMissing` when the referenced
    /// Source is gone, `TableNotFound` for an Iceberg mount whose subpath has
    /// no metadata, `InvalidMount` when the vector column does not match the
    /// table schema, `Corrupt`/`Unsupported` for unreadable metadata, and
    /// `Store`/`Repo` for storage failures.
    pub async fn view(&self, path: &MountPath) -> Result<MountView, MountError> {
        let entity = self
            .catalog
            .mounts()
            .get(path)
            .await
            .map_err(|err| match err {
                RepoError::NotFound => MountError::NotFound,
                other => MountError::Repo(other),
            })?;

        let snapshot = match entity.spec.format {
            TableFormat::Iceberg => Some(self.current_snapshot(&entity).await?),
            TableFormat::Auto => match self.current_snapshot(&entity).await {
                Ok(snapshot) => Some(snapshot),
                // `auto` means "detect": a subpath without Iceberg metadata is
                // simply not an Iceberg table, not a broken mount.
                Err(MountError::TableNotFound(_)) => None,
                Err(err) => return Err(err),
            },
            TableFormat::Parquet | TableFormat::MilvusBackup => None,
        };
        if let Some(snapshot) = &snapshot {
            validate_vector_column(&entity.spec, snapshot)?;
        }
        Ok(MountView { entity, snapshot })
    }

    /// The object store backing a Source configuration; exposed for tests to
    /// seed data through the same operator the service reads with.
    #[cfg(test)]
    pub fn test_store(
        &self,
        spec: &tarn_core::source::SourceSpec,
    ) -> Result<tarn_storage::opendal::ObjectStore, MountError> {
        Ok(self.data_plane.store(spec)?)
    }

    async fn current_snapshot(&self, entity: &MountEntity) -> Result<TableSnapshot, MountError> {
        let source = self
            .catalog
            .sources()
            .get(&entity.spec.source)
            .await
            .map_err(|err| match err {
                RepoError::NotFound => MountError::SourceMissing(entity.spec.source.clone()),
                other => MountError::Repo(other),
            })?;
        let store = self.data_plane.store(&source.spec)?;
        let resolver =
            PathResolver::from_source_spec(&source.spec).map_err(map_reader_error)?;
        let reader = IcebergReader::new(store, resolver);
        reader
            .current_snapshot(&entity.spec.subpath)
            .await
            .map_err(map_reader_error)
    }
}

fn map_reader_error(err: ReaderError) -> MountError {
    match err {
        ReaderError::TableNotFound(root) => MountError::TableNotFound(root),
        ReaderError::ObjectNotFound(key) => {
            MountError::Corrupt(format!("table references missing object `{key}`"))
        }
        ReaderError::Corrupt(detail) => MountError::Corrupt(detail),
        ReaderError::Unsupported(detail) => MountError::Unsupported(detail),
        ReaderError::Store(store_err) => MountError::Store(store_err),
    }
}

/// The declared vector column must be a `list<float>` field of the table
/// schema, or the mount cannot serve searches.
fn validate_vector_column(spec: &MountSpec, snapshot: &TableSnapshot) -> Result<(), MountError> {
    let field = snapshot
        .schema
        .fields
        .iter()
        .find(|field| field.name == spec.vector_schema.column);
    let is_float_list = field.map(|field| &field.data_type).is_some_and(|data_type| {
        matches!(data_type, DataType::List { element } if **element == DataType::Float32)
    });
    if !is_float_list {
        return Err(MountError::InvalidMount(format!(
            "vector column `{}` must be a list<float32> field of the table schema",
            spec.vector_schema.column
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use tarn_core::mount::{CachePolicy, DistanceMetric, VectorSchema};
    use tarn_core::source::SourceSpec;
    use tarn_format_iceberg::fixtures::sample_table;
    use tarn_storage::opendal::ObjectStore;

    fn ram_service() -> MountService {
        MountService::new(Catalog::new(
            ObjectStore::from_source_spec(&SourceSpec::Ram).unwrap(),
        ))
    }

    async fn register_iceberg_mount(service: &MountService, column: &str) -> MountPath {
        let source = service
            .catalog
            .sources()
            .put(
                &SourceName::new("lake").unwrap(),
                SourceSpec::Ram,
                unix_now(),
            )
            .await
            .unwrap();
        assert!(source.created);
        let spec = MountSpec {
            source: SourceName::new("lake").unwrap(),
            subpath: "table".into(),
            format: TableFormat::Iceberg,
            vector_schema: VectorSchema {
                column: column.into(),
                metric: DistanceMetric::Cosine,
            },
            cache_policy: CachePolicy {
                metadata_ttl_seconds: 300,
            },
        };
        service
            .catalog
            .mounts()
            .put(&MountPath::new("/finance/reports").unwrap(), spec, unix_now())
            .await
            .unwrap();
        MountPath::new("/finance/reports").unwrap()
    }

    fn unix_now() -> u64 {
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|duration| duration.as_secs())
            .unwrap_or_default()
    }

    #[tokio::test]
    async fn resolves_snapshot_schema_and_statistics() {
        let service = ram_service();
        let store = service.test_store(&SourceSpec::Ram).unwrap();
        sample_table().await.seed(&store).await;
        let path = register_iceberg_mount(&service, "embedding").await;

        let view = service.view(&path).await.unwrap();
        assert_eq!(view.snapshot.as_ref().unwrap().snapshot_id, Some(1));
        assert_eq!(view.snapshot.as_ref().unwrap().total_records(), 3);
    }

    #[tokio::test]
    async fn rejects_vector_columns_that_are_not_float_lists() {
        let service = ram_service();
        let store = service.test_store(&SourceSpec::Ram).unwrap();
        sample_table().await.seed(&store).await;
        let path = register_iceberg_mount(&service, "id").await;

        let error = service.view(&path).await.unwrap_err();
        assert!(matches!(error, MountError::InvalidMount(_)), "{error}");
    }

    #[tokio::test]
    async fn missing_table_and_missing_source_map_to_distinct_errors() {
        let service = ram_service();
        // The mount references a table that was never seeded.
        let path = register_iceberg_mount(&service, "embedding").await;
        let error = service.view(&path).await.unwrap_err();
        assert!(matches!(error, MountError::TableNotFound(_)), "{error}");

        // Deleting the Source breaks the mount at resolution time.
        service
            .catalog
            .sources()
            .delete(&SourceName::new("lake").unwrap(), unix_now())
            .await
            .unwrap();
        let error = service.view(&path).await.unwrap_err();
        assert!(matches!(error, MountError::SourceMissing(_)), "{error}");
    }

    #[tokio::test]
    async fn unknown_mounts_are_not_found() {
        let service = ram_service();
        let error = service
            .view(&MountPath::new("/nowhere").unwrap())
            .await
            .unwrap_err();
        assert!(matches!(error, MountError::NotFound), "{error}");
    }
}
