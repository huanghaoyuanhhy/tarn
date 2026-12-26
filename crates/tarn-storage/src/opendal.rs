//! `OpenDAL` adapter carrying the write semantics the version-chain
//! protocol requires (see `design/catalog.md`).
//!
//! Every catalog and index-plane commit is an atomic create
//! ([`ObjectStore::create_new`]); the seam is deliberately narrow: reads
//! ([`ObjectStore::read_plain`], ranged, suffix), `create_new`, an unconditional
//! `put` for advisory bookkeeping, `delete` for compaction, and `list`.
//! There is no overwrite CAS anywhere.
//!
//! Two kinds of backends exist:
//!
//! - `Native` (S3-compatible stores and Google Cloud Storage): the create
//!   condition runs server-side (`If-None-Match: *` on S3;
//!   `ifGenerationMatch=0` on GCS). Whether a concrete S3-compatible vendor
//!   honors it must be verified per backend; see `design/catalog.md` §7.
//! - `Guarded` (`ram`, `fs`): the create condition is honored natively on
//!   `ram` and in-process on `fs` under one in-process [`tokio::sync::Mutex`].
//!   The contract is one writer process per store: two tarn processes against
//!   one `fs` root silently lose commits, which is why `fs` is a local
//!   testing and experience backend — production requires an S3-compatible
//!   or GCS store with atomic and conditional writes.

use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as BASE64_STANDARD;
use bytes::Bytes;
use opendal::BytesRange;
use opendal::options::{ListOptions, ReadOptions, WriteOptions};
use opendal::services::{Fs, Gcs, Memory, S3};
use opendal::{Error, ErrorKind, Operator, Writer};
use tarn_core::io::ObjectReads;
use tarn_core::source::{Credentials, GcsCredentials, GcsProviderConfig, SourceSpec};
use tokio::sync::Mutex;

#[derive(Debug, thiserror::Error)]
pub enum StoreError {
    #[error("another writer changed the object first (condition not match)")]
    ConditionNotMatch,
    #[error("object store backend error: {0}")]
    Backend(#[from] Error),
    #[error("storage worker task failed: {0}")]
    Task(String),
}

impl StoreError {
    /// Whether the object does not exist. Range readers classify this as a
    /// vanished data file rather than an outage: a resolved snapshot promised
    /// the file, and external snapshot expiration deleted it mid-read
    /// (search design §4.1).
    #[must_use]
    pub fn is_not_found(&self) -> bool {
        matches!(
            self,
            Self::Backend(err) if err.kind() == ErrorKind::NotFound
        )
    }
}

/// Build the `OpenDAL` operator for any supported provider. Fails fast on
/// structurally invalid provider configuration; never touches the network.
///
/// # Errors
/// Returns the `OpenDAL` builder error when the provider config is rejected.
pub fn build_operator(spec: &SourceSpec) -> Result<Operator, Error> {
    match spec {
        SourceSpec::S3(config) => {
            let mut builder = S3::default().bucket(&config.bucket);
            if !config.base_path.is_empty() {
                builder = builder.root(&config.base_path);
            }
            if let Some(region) = &config.region {
                builder = builder.region(region);
            }
            if let Some(endpoint) = &config.endpoint {
                builder = builder.endpoint(endpoint);
            }
            // `force_path_style` mirrors the AWS SDK flag: false means
            // virtual-hosted addressing, true keeps the path-style default.
            if !config.force_path_style {
                builder = builder.enable_virtual_host_style();
            }
            match &config.cred {
                Credentials::Static {
                    access_key_id,
                    secret_access_key,
                    session_token,
                } => {
                    builder = builder
                        .access_key_id(access_key_id)
                        .secret_access_key(secret_access_key);
                    if let Some(token) = session_token {
                        builder = builder.session_token(token);
                    }
                }
                Credentials::Anonymous => builder = builder.skip_signature(),
                // No static keys: OpenDAL falls back to its default
                // credential chain (env, profile, IMDS).
                Credentials::Iam => {}
            }
            Operator::new(builder)
        }
        SourceSpec::Gcs(config) => build_gcs_operator(config),
        SourceSpec::Fs(config) => {
            if config.root.trim().is_empty() {
                return Err(Error::new(ErrorKind::ConfigInvalid, "empty fs root"));
            }
            // Atomic write staging turns every completed write into a rename
            // and enables aborting streamed writes: readers never see torn
            // objects, and an aborted stream leaves no partial file behind.
            // OpenDAL resolves `atomic_write_dir` relative to the process
            // working directory rather than `root`, so anchor it under `root`
            // explicitly to keep renames on one filesystem and avoid
            // polluting the working directory. Its dot-name keeps it out of
            // every prefixed listing the catalog and build stages issue.
            let atomic_tmp = Path::new(&config.root).join(".tarn-atomic-tmp");
            let Some(atomic_tmp) = atomic_tmp.to_str() else {
                let msg = "fs atomic_write_dir path is not valid UTF-8";
                return Err(Error::new(ErrorKind::ConfigInvalid, msg));
            };
            let builder = Fs::default().root(&config.root);
            Operator::new(builder.atomic_write_dir(atomic_tmp))
        }
        SourceSpec::Ram => Operator::new(Memory::default()),
    }
}

fn build_gcs_operator(config: &GcsProviderConfig) -> Result<Operator, Error> {
    if config.bucket.trim().is_empty() || config.bucket.contains('/') {
        return Err(Error::new(ErrorKind::ConfigInvalid, "invalid gcs bucket"));
    }
    let mut builder = Gcs::default().bucket(&config.bucket);
    if !config.base_path.is_empty() {
        builder = builder.root(&config.base_path);
    }
    if let Some(endpoint) = &config.endpoint {
        if endpoint.trim().is_empty() {
            return Err(Error::new(ErrorKind::ConfigInvalid, "empty gcs endpoint"));
        }
        builder = builder.endpoint(endpoint);
    }
    if let Some(scope) = &config.scope {
        if scope.trim().is_empty() {
            return Err(Error::new(ErrorKind::ConfigInvalid, "empty gcs scope"));
        }
        builder = builder.scope(scope);
    }
    match &config.cred {
        GcsCredentials::Adc { service_account } => {
            if let Some(sa) = service_account {
                if sa.trim().is_empty() {
                    return Err(Error::new(
                        ErrorKind::ConfigInvalid,
                        "empty gcs adc service_account",
                    ));
                }
                builder = builder.service_account(sa);
            }
        }
        GcsCredentials::ServiceAccount { key, key_path } => {
            // Explicit service-account credentials must not silently fall back
            // to ambient host/VM credentials on error.
            builder = builder.disable_config_load().disable_vm_metadata();
            match (key, key_path) {
                (Some(json), None) if !json.trim().is_empty() => {
                    let encoded = BASE64_STANDARD.encode(json.as_bytes());
                    builder = builder.credential(&encoded);
                }
                (None, Some(path)) if !path.trim().is_empty() => {
                    builder = builder.credential_path(path);
                }
                _ => {
                    return Err(Error::new(
                        ErrorKind::ConfigInvalid,
                        "gcs service_account credentials require exactly one of non-empty key or key_path",
                    ));
                }
            }
        }
        GcsCredentials::Anonymous => {
            builder = builder
                .skip_signature()
                .disable_config_load()
                .disable_vm_metadata();
        }
    }
    Operator::new(builder)
}

/// Counts one request's object-store read traffic at this crate's boundary —
/// the loss signal a future cost-based optimizer consumes (search design
/// §11). Attach one meter per request via [`ObjectStore::with_meter`]; every
/// read through that handle counts into it, while other handles sharing the
/// same backend stay uncounted.
///
/// Request counters cover issued requests whether or not they succeeded (a
/// missing object still costs a round trip); bytes accumulate only for
/// returned data.
#[derive(Debug, Default)]
pub struct ReadMeter {
    object_gets: AtomicUsize,
    range_gets: AtomicUsize,
    bytes_read: AtomicU64,
}

impl ReadMeter {
    /// The totals counted so far.
    #[must_use]
    pub fn snapshot(&self) -> ObjectReads {
        ObjectReads {
            object_gets: self.object_gets.load(Ordering::Relaxed),
            range_gets: self.range_gets.load(Ordering::Relaxed),
            bytes_read: self.bytes_read.load(Ordering::Relaxed),
        }
    }

    fn bump_get(&self) {
        self.object_gets.fetch_add(1, Ordering::Relaxed);
    }

    fn bump_range_get(&self) {
        self.range_gets.fetch_add(1, Ordering::Relaxed);
    }

    fn add_bytes(&self, bytes: usize) {
        self.bytes_read
            .fetch_add(u64::try_from(bytes).unwrap_or(u64::MAX), Ordering::Relaxed);
    }
}

static NEXT_STORE_ID: AtomicU64 = AtomicU64::new(1);

/// Object storage for catalog metadata with conditional-write semantics.
///
/// Cheaply cloneable: clones share one backend and one write guard, so a
/// single backend can back several repositories (Source, Mount) while their
/// guarded writers stay serialized with each other.
#[derive(Clone)]
pub struct ObjectStore {
    inner: Arc<StoreInner>,
    meter: Option<Arc<ReadMeter>>,
}

struct StoreInner {
    id: u64,
    backend: StoreBackend,
}

enum StoreBackend {
    Native(Operator),
    Guarded(GuardedStore),
}

/// A backend whose conditional writes are serialized by one in-process lock
/// instead of server-side conditions.
pub struct GuardedStore {
    operator: Operator,
    lock: Mutex<()>,
}

impl ObjectStore {
    /// Build the catalog's object store from its provider configuration.
    ///
    /// # Errors
    /// Returns the `OpenDAL` builder error for structurally invalid config.
    pub fn from_source_spec(spec: &SourceSpec) -> Result<Self, Error> {
        let backend = match spec {
            SourceSpec::S3(_) | SourceSpec::Gcs(_) => StoreBackend::Native(build_operator(spec)?),
            SourceSpec::Fs(_) | SourceSpec::Ram => StoreBackend::Guarded(GuardedStore {
                operator: build_operator(spec)?,
                lock: Mutex::new(()),
            }),
        };
        Ok(Self {
            inner: Arc::new(StoreInner {
                id: NEXT_STORE_ID.fetch_add(1, Ordering::Relaxed),
                backend,
            }),
            meter: None,
        })
    }

    /// Process-local identity of the underlying store backend. Clones and
    /// metered handles share one id, while independently built stores
    /// (distinct `SourceSpec`s or separate `ram` instances) receive distinct
    /// ids so metadata caches keyed by `(store.id(), key)` never collide
    /// across sources or tests.
    #[must_use]
    pub fn id(&self) -> u64 {
        self.inner.id
    }

    /// A handle sharing this store's backend whose reads count into `meter`.
    /// The meter is per handle, so one request attaches its own and reads
    /// through other handles of the same backend stay uncounted.
    #[must_use]
    pub fn with_meter(&self, meter: Arc<ReadMeter>) -> Self {
        Self {
            inner: Arc::clone(&self.inner),
            meter: Some(meter),
        }
    }

    fn meter(&self) -> Option<&ReadMeter> {
        self.meter.as_deref()
    }

    fn operator(&self) -> &Operator {
        match &self.inner.backend {
            StoreBackend::Native(operator)
            | StoreBackend::Guarded(GuardedStore { operator, .. }) => operator,
        }
    }

    /// Read an object's bytes as a single plain GET: entity GETs, listings,
    /// and table-format metadata chains. A plain GET is atomic — the backend
    /// serves exactly one committed version — so the returned bytes are
    /// consistent on their own; which committed version a read lands on under
    /// a concurrent writer is the eventual consistency these paths already
    /// accept. Native backends issue a single GET without a preceding `stat`
    /// or conditional check, since this seam has no conditional overwrite.
    ///
    /// # Errors
    /// Returns `StoreError` on backend failures; a missing object is `Ok(None)`.
    pub async fn read_plain(&self, key: &str) -> Result<Option<Bytes>, StoreError> {
        if let Some(meter) = self.meter() {
            meter.bump_get();
        }
        let read = self.operator().read(key).await;
        match read {
            Ok(buffer) => {
                let bytes = buffer.to_bytes();
                if let Some(meter) = self.meter() {
                    meter.add_bytes(bytes.len());
                }
                Ok(Some(bytes))
            }
            Err(err) if err.kind() == ErrorKind::NotFound => Ok(None),
            Err(err) => Err(err.into()),
        }
    }

    /// Read a byte range of an object. The data plane's range-read primitive:
    /// Parquet footers and column chunks are fetched as `read_range` GETs
    /// instead of whole-object reads.
    ///
    /// `start` is inclusive and `end` exclusive; a range whose `end` reaches
    /// past the object length is rejected, not clamped (callers that want the
    /// tail regardless of length use `read_suffix`). A missing object is a
    /// backend `NotFound` error, since range reads target data files that a
    /// resolved snapshot already promises to exist.
    ///
    /// # Errors
    /// Returns `StoreError` on backend failures.
    pub async fn read_range(&self, key: &str, start: u64, end: u64) -> Result<Bytes, StoreError> {
        let options = ReadOptions {
            range: (start..end).into(),
            ..ReadOptions::default()
        };
        if let Some(meter) = self.meter() {
            meter.bump_range_get();
        }
        let bytes = self.operator().read_options(key, options).await?.to_bytes();
        if let Some(meter) = self.meter() {
            meter.add_bytes(bytes.len());
        }
        Ok(bytes)
    }

    /// Read the last `len` bytes of an object — a suffix range GET, issued as
    /// one request; a shorter object simply returns all of its bytes. The
    /// data plane's footer probe fetches a file's tail this way, so locating
    /// the tail needs no length and no preceding stat.
    ///
    /// A missing object is a backend `NotFound` error, since range reads
    /// target data files that a resolved snapshot already promises to exist.
    ///
    /// # Errors
    /// Returns `StoreError` on backend failures.
    pub async fn read_suffix(&self, key: &str, len: u64) -> Result<Bytes, StoreError> {
        let options = ReadOptions {
            range: BytesRange::suffix(len),
            ..ReadOptions::default()
        };
        if let Some(meter) = self.meter() {
            meter.bump_range_get();
        }
        let bytes = self.operator().read_options(key, options).await?.to_bytes();
        if let Some(meter) = self.meter() {
            meter.add_bytes(bytes.len());
        }
        Ok(bytes)
    }

    /// List every object key under `prefix`, recursively. Used by catalog
    /// enumeration; normal entity reads never list.
    ///
    /// # Errors
    /// Returns `StoreError` on backend failures; an absent prefix is `Ok(vec![])`.
    pub async fn list(&self, prefix: &str) -> Result<Vec<String>, StoreError> {
        let options = ListOptions {
            recursive: true,
            ..ListOptions::default()
        };
        let entries = self.operator().list_options(prefix, options).await?;
        Ok(entries
            .iter()
            .map(|entry| entry.path().to_owned())
            .collect())
    }

    /// Delete an object. Unconditional — the caller owns the decision: chain
    /// compaction removes immutable version objects that retention no longer
    /// covers, and nothing else deletes.
    ///
    /// Deleting an absent object succeeds; backends treat delete as
    /// idempotent.
    ///
    /// # Errors
    /// Returns `StoreError` on backend failures.
    pub async fn delete(&self, key: &str) -> Result<(), StoreError> {
        self.operator().delete(key).await?;
        Ok(())
    }

    /// Overwrite `key` unconditionally (last writer wins). The advisory
    /// bookkeeping primitive — a status document whose lost race only means
    /// a newer status arrived first. Anything that needs a condition must
    /// use [`Self::create_new`] instead: there is deliberately no
    /// conditional overwrite on this seam.
    ///
    /// # Errors
    /// Returns `StoreError` on backend failures.
    pub async fn put(&self, key: &str, bytes: impl Into<Bytes>) -> Result<(), StoreError> {
        self.operator().write(key, bytes.into()).await?;
        Ok(())
    }

    /// Create `key` atomically only if it does not exist yet
    /// (`If-None-Match: *`).
    ///
    /// # Errors
    /// Returns `StoreError::ConditionNotMatch` when the object already exists.
    pub async fn create_new(&self, key: &str, bytes: impl Into<Bytes>) -> Result<(), StoreError> {
        // On guarded backends the in-process lock serializes the condition with
        // every other guarded write; the condition itself stays with the
        // backend, which honors it atomically on `ram` and on `fs` within the
        // one-writer-process contract (module docs).
        let _guard = match &self.inner.backend {
            StoreBackend::Native(_) => None,
            StoreBackend::Guarded(GuardedStore { lock, .. }) => Some(lock.lock().await),
        };
        let options = WriteOptions {
            if_not_exists: true,
            ..WriteOptions::default()
        };
        map_write_result(
            self.operator()
                .write_options(key, bytes.into(), options)
                .await,
        )?;
        Ok(())
    }

    /// Open a bounded streaming writer that atomically creates `key` only
    /// if it does not exist — the streaming counterpart of
    /// [`Self::create_new`](Self::create_new) for objects too large to
    /// hold in one byte array.
    ///
    /// Chunks handed to [`ObjectStreamWriter::write`] go to the backend
    /// incrementally. On native backends `OpenDAL` buffers `chunk_bytes`
    /// per part and uploads up to `concurrent` parts in parallel, with the
    /// `if_not_exists` condition applying to the final put or multipart
    /// complete. On guarded backends the in-process lock is held for the
    /// upload's duration so the create condition cannot interleave with
    /// another guarded write; the memory backend never exposes partial
    /// bytes and the `fs` backend never shows a torn object (staged writes
    /// rename into place), with the one-writer-process contract from the
    /// module docs.
    ///
    /// # Errors
    /// Backend failures; [`StoreError::ConditionNotMatch`] when the object
    /// already exists.
    pub async fn create_new_streaming<'a>(
        &'a self,
        key: &str,
        chunk_bytes: usize,
        concurrent: usize,
    ) -> Result<ObjectStreamWriter<'a>, StoreError> {
        match &self.inner.backend {
            StoreBackend::Native(operator) => {
                let writer = operator
                    .writer_with(key)
                    .if_not_exists(true)
                    .chunk(chunk_bytes.max(1))
                    .concurrent(concurrent.max(1))
                    .await
                    .map_err(map_write_error)?;
                Ok(ObjectStreamWriter {
                    writer,
                    finished: false,
                    _guard: None,
                })
            }
            StoreBackend::Guarded(GuardedStore { operator, lock }) => {
                let guard = lock.lock().await;
                // The memory backend defers the create condition to `close`,
                // so pre-check existence to fail the call eagerly. Only an
                // explicit NotFound authorizes the write; every other stat
                // error is a backend failure, not a vacuous "absent".
                match operator.stat(key).await {
                    Err(err) if err.kind() == ErrorKind::NotFound => {}
                    Err(err) => return Err(err.into()),
                    Ok(_) => return Err(StoreError::ConditionNotMatch),
                }
                let writer = operator
                    .writer_with(key)
                    .if_not_exists(true)
                    .await
                    .map_err(map_write_error)?;
                Ok(ObjectStreamWriter {
                    writer,
                    finished: false,
                    _guard: Some(guard),
                })
            }
        }
    }
}

/// Map an `OpenDAL` write failure onto the catalog's conflict category.
///
/// S3 (`If-None-Match: *`) and GCS (`ifGenerationMatch=0`) report a failed
/// create precondition as 412 (`ConditionNotMatch` in `OpenDAL`) or a
/// conflicting concurrent operation as 409 (`Conflict`). Both mean the
/// create lost its race.
fn map_write_result<T>(result: Result<T, Error>) -> Result<(), StoreError> {
    match result {
        Ok(_) => Ok(()),
        Err(err)
            if matches!(
                err.kind(),
                ErrorKind::ConditionNotMatch | ErrorKind::Conflict
            ) =>
        {
            Err(StoreError::ConditionNotMatch)
        }
        Err(err) => Err(err.into()),
    }
}

/// The same condition-kind mapping for writers that return the error
/// directly instead of a result to discard.
fn map_write_error(err: Error) -> StoreError {
    if matches!(
        err.kind(),
        ErrorKind::ConditionNotMatch | ErrorKind::Conflict
    ) {
        StoreError::ConditionNotMatch
    } else {
        err.into()
    }
}

/// A bounded streaming writer for one immutable object, returned by
/// [`ObjectStore::create_new_streaming`]. The object becomes visible
/// atomically at [`close`](Self::close) — or never, after
/// [`abort`](Self::abort).
///
/// `OpenDAL`'s writer does not abort on drop, so dropping without `close`
/// or `abort` leaves the object invisible but may leak an unterminated
/// multipart upload on native backends. Every error path must call one of
/// the two explicitly; `Drop` only logs.
pub struct ObjectStreamWriter<'a> {
    writer: Writer,
    finished: bool,
    /// The in-process lock held for the upload's duration on guarded
    /// backends.
    _guard: Option<tokio::sync::MutexGuard<'a, ()>>,
}

impl ObjectStreamWriter<'_> {
    /// Hand one chunk to the backend. Memory stays bounded by the chunk
    /// size plus the backend's own buffering, never by the object size.
    ///
    /// # Errors
    /// Backend failures, including the create condition losing its race on
    /// non-multipart native puts. After a failed write the stream is
    /// unusable; call [`abort`](Self::abort) to discard it.
    pub async fn write(&mut self, chunk: impl Into<Bytes>) -> Result<(), StoreError> {
        map_write_result(self.writer.write(chunk.into()).await)
    }

    /// Finish and commit: the object becomes visible atomically.
    ///
    /// # Errors
    /// Backend failures; [`StoreError::ConditionNotMatch`] when the create
    /// condition lost its race (the object already existed).
    pub async fn close(mut self) -> Result<(), StoreError> {
        self.finished = true;
        map_write_result(self.writer.close().await.map(|_| ()))
    }

    /// Discard the upload: no object becomes visible.
    ///
    /// # Errors
    /// Backend failures; the object stays invisible either way.
    pub async fn abort(mut self) -> Result<(), StoreError> {
        self.finished = true;
        map_write_result(self.writer.abort().await)
    }
}

impl std::fmt::Debug for ObjectStreamWriter<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ObjectStreamWriter")
            .field("finished", &self.finished)
            .finish()
    }
}

impl Drop for ObjectStreamWriter<'_> {
    fn drop(&mut self) {
        if !self.finished {
            tracing::warn!(
                "streaming object write dropped without close or abort; the object stays \
                 invisible and a native backend may retain an unterminated multipart upload \
                 until its lifecycle policy reclaims it"
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tarn_core::source::FsProviderConfig;

    #[test]
    fn create_condition_failures_map_to_the_retryable_conflict_category() {
        let precondition = Error::new(ErrorKind::ConditionNotMatch, "412");
        assert!(matches!(
            map_write_result::<()>(Err(precondition)),
            Err(StoreError::ConditionNotMatch)
        ));

        // S3 may return 409 ConditionalRequestConflict for a conflicting
        // conditional write; OpenDAL reports it as ErrorKind::Conflict.
        let conflicting = Error::new(ErrorKind::Conflict, "409");
        assert!(matches!(
            map_write_result::<()>(Err(conflicting)),
            Err(StoreError::ConditionNotMatch)
        ));
    }

    #[test]
    fn unrelated_write_failures_remain_backend_errors() {
        let missing = Error::new(ErrorKind::NotFound, "404");
        assert!(matches!(
            map_write_result::<()>(Err(missing)),
            Err(StoreError::Backend(_))
        ));

        let denied = Error::new(ErrorKind::PermissionDenied, "403");
        assert!(matches!(
            map_write_result::<()>(Err(denied)),
            Err(StoreError::Backend(_))
        ));
    }

    #[tokio::test]
    async fn read_range_returns_exact_slices() {
        let store = ObjectStore::from_source_spec(&SourceSpec::Ram).unwrap();
        store
            .create_new("data/blob", (0u8..=255).collect::<Vec<u8>>())
            .await
            .unwrap();

        assert_eq!(
            store.read_range("data/blob", 0, 4).await.unwrap().as_ref(),
            &[0, 1, 2, 3]
        );
        assert_eq!(
            store
                .read_range("data/blob", 254, 256)
                .await
                .unwrap()
                .as_ref(),
            &[254, 255]
        );
        // An end beyond the object length is rejected, not clamped; callers
        // that want the tail regardless of length use `read_suffix`.
        assert!(store.read_range("data/blob", 250, 1000).await.is_err());
    }

    #[tokio::test]
    async fn read_suffix_returns_the_tail_clamped_to_the_length() {
        let store = ObjectStore::from_source_spec(&SourceSpec::Ram).unwrap();
        store
            .create_new("data/blob", (0u8..=255).collect::<Vec<u8>>())
            .await
            .unwrap();

        assert_eq!(
            store.read_suffix("data/blob", 4).await.unwrap().as_ref(),
            &[252, 253, 254, 255]
        );
        // A suffix beyond the object length returns the whole object, the
        // clamping the footer probe relies on for small files.
        assert_eq!(
            store.read_suffix("data/blob", 1000).await.unwrap().len(),
            256
        );

        let err = store.read_suffix("nope", 16).await.unwrap_err();
        assert!(err.is_not_found(), "{err}");
    }

    #[tokio::test]
    async fn read_range_works_on_fs_backends() {
        // A unique directory per run: objects must not collide with a
        // previous run's leftovers.
        let root = std::env::temp_dir().join(format!(
            "tarn-read-range-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|duration| duration.as_nanos())
                .unwrap_or_default()
        ));
        let store = ObjectStore::from_source_spec(&SourceSpec::Fs(FsProviderConfig {
            root: root.to_string_lossy().into_owned(),
        }))
        .unwrap();
        store
            .create_new("data/blob", Bytes::from_static(b"hello parquet world"))
            .await
            .unwrap();
        assert_eq!(
            store.read_range("data/blob", 6, 13).await.unwrap(),
            b"parquet".to_vec()
        );
        assert_eq!(
            store.read_suffix("data/blob", 5).await.unwrap().as_ref(),
            b"world"
        );
        std::fs::remove_dir_all(&root).ok();
    }

    #[tokio::test]
    async fn a_streaming_write_completes_atomically_and_rejects_duplicates() {
        for spec in [SourceSpec::Ram, fs_spec("tarn-stream-ram")] {
            let store = ObjectStore::from_source_spec(&spec).unwrap();
            let expected: Vec<u8> = (0..100_000u32).map(|i| (i % 251) as u8).collect();
            let mut writer = store
                .create_new_streaming("data/segment.tidx", 1024, 2)
                .await
                .unwrap();
            for chunk in expected.chunks(7_531) {
                writer.write(chunk.to_vec()).await.unwrap();
            }
            writer.close().await.unwrap();
            let stored = store
                .read_plain("data/segment.tidx")
                .await
                .unwrap()
                .unwrap();
            assert_eq!(stored.len(), expected.len());
            assert_eq!(stored, expected);

            // The object is immutable: a second streaming create loses.
            let err = store
                .create_new_streaming("data/segment.tidx", 1024, 2)
                .await
                .unwrap_err();
            assert!(matches!(err, StoreError::ConditionNotMatch), "{err}");

            // An aborted stream leaves no object behind.
            let mut writer = store
                .create_new_streaming("data/aborted.tidx", 1024, 2)
                .await
                .unwrap();
            writer.write(Bytes::from_static(b"partial")).await.unwrap();
            writer.abort().await.unwrap();
            assert!(
                store
                    .read_plain("data/aborted.tidx")
                    .await
                    .unwrap()
                    .is_none()
            );
        }
    }

    fn fs_spec(name: &str) -> SourceSpec {
        // A unique directory per run so parallel test runs never share a
        // store: guarded writes assume one writer per root.
        let root = std::env::temp_dir().join(format!(
            "{name}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|duration| duration.as_nanos())
                .unwrap_or_default()
        ));
        SourceSpec::Fs(FsProviderConfig {
            root: root.to_string_lossy().into_owned(),
        })
    }

    #[tokio::test]
    async fn concurrent_guarded_writers_admit_exactly_one_winner() {
        // The guarded conditional writes are serialized by one in-process
        // lock, so of N racing creates exactly one commits and the rest
        // lose with `ConditionNotMatch`. Cloned handles share the lock —
        // two independently built stores would not (each `Operator` owns
        // its own backend state).
        for spec in [SourceSpec::Ram, fs_spec("tarn-guard-race")] {
            let store = ObjectStore::from_source_spec(&spec).unwrap();
            let mut tasks = tokio::task::JoinSet::new();
            for writer in 0..8u8 {
                let store = store.clone();
                tasks.spawn(
                    async move { store.create_new("data/contested", vec![writer; 32]).await },
                );
            }
            let mut winners = 0;
            let mut conflicts = 0;
            while let Some(joined) = tasks.join_next().await {
                match joined.unwrap() {
                    Ok(()) => winners += 1,
                    Err(StoreError::ConditionNotMatch) => conflicts += 1,
                    Err(err) => panic!("unexpected error: {err}"),
                }
            }
            assert_eq!(winners, 1, "exactly one create_new may win");
            assert_eq!(conflicts, 7);

            let stored = store
                .read_plain("data/contested")
                .await
                .unwrap()
                .expect("the winner's object");
            assert!(stored[0] < 8, "content comes from one of the writers");
        }
    }

    #[tokio::test]
    async fn read_range_on_a_missing_object_fails() {
        let store = ObjectStore::from_source_spec(&SourceSpec::Ram).unwrap();
        let err = store.read_range("nope", 0, 10).await.unwrap_err();
        assert!(matches!(err, StoreError::Backend(_)), "{err}");
    }

    #[tokio::test]
    async fn meter_counts_issued_reads_and_returned_bytes() {
        let store = ObjectStore::from_source_spec(&SourceSpec::Ram).unwrap();
        let meter = Arc::new(ReadMeter::default());
        let metered = store.with_meter(Arc::clone(&meter));
        metered
            .create_new("data/blob", vec![0u8; 128])
            .await
            .unwrap();

        metered.read_plain("data/blob").await.unwrap().unwrap();
        metered.read_plain("data/blob").await.unwrap().unwrap();
        metered.read_range("data/blob", 0, 16).await.unwrap();
        metered.read_suffix("data/blob", 16).await.unwrap();
        // A read of a missing object still issues its request.
        metered.read_plain("nope").await.unwrap();
        assert!(metered.read_plain("nope").await.unwrap().is_none());

        let reads = meter.snapshot();
        assert_eq!(reads.object_gets, 4);
        assert_eq!(reads.range_gets, 2);
        assert_eq!(reads.bytes_read, 128 + 128 + 16 + 16);
    }

    #[tokio::test]
    async fn meters_are_per_handle() {
        let store = ObjectStore::from_source_spec(&SourceSpec::Ram).unwrap();
        let first = Arc::new(ReadMeter::default());
        let second = Arc::new(ReadMeter::default());
        let metered = store.with_meter(Arc::clone(&first));
        let other = store.with_meter(Arc::clone(&second));

        metered.read_plain("nothing").await.unwrap();
        other.read_plain("nothing").await.unwrap();

        assert_eq!(first.snapshot().object_gets, 1);
        assert_eq!(second.snapshot().object_gets, 1);
        // The plain handle shares the backend but counts nowhere.
        store.read_plain("nothing").await.unwrap();
        assert_eq!(first.snapshot().object_gets, 1);
        assert_eq!(second.snapshot().object_gets, 1);
    }

    struct TempDirGuard(std::path::PathBuf);

    impl Drop for TempDirGuard {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn empty_fs_root_is_rejected() {
        let spec = SourceSpec::Fs(FsProviderConfig {
            root: "   ".to_owned(),
        });
        let Err(err) = build_operator(&spec) else {
            panic!("expected empty fs root to fail");
        };
        assert_eq!(err.kind(), ErrorKind::ConfigInvalid);
    }

    #[test]
    fn gcs_operators_build_as_native_stores_and_reject_invalid_configs() {
        use tarn_core::source::GcsProviderConfig;

        for cred in [
            GcsCredentials::Adc {
                service_account: None,
            },
            GcsCredentials::Adc {
                service_account: Some("bench@proj.iam.gserviceaccount.com".into()),
            },
            GcsCredentials::ServiceAccount {
                key: Some(r#"{"type":"service_account","client_email":"sa@proj.iam"}"#.into()),
                key_path: None,
            },
            GcsCredentials::ServiceAccount {
                key: None,
                key_path: Some("/tmp/does-not-exist-yet.json".into()),
            },
            GcsCredentials::Anonymous,
        ] {
            let spec = SourceSpec::Gcs(GcsProviderConfig {
                bucket: "tarn-bench".into(),
                base_path: "warehouse".into(),
                endpoint: Some("http://127.0.0.1:4443".into()),
                scope: Some("https://www.googleapis.com/auth/devstorage.read_write".into()),
                cred,
            });
            let store = ObjectStore::from_source_spec(&spec).expect("valid gcs spec builds");
            assert!(matches!(store.inner.backend, StoreBackend::Native(_)));
        }

        let invalid_cases = [
            GcsProviderConfig {
                bucket: "   ".into(),
                base_path: String::new(),
                endpoint: None,
                scope: None,
                cred: GcsCredentials::Anonymous,
            },
            GcsProviderConfig {
                bucket: "tarn-bench".into(),
                base_path: String::new(),
                endpoint: Some("  ".into()),
                scope: None,
                cred: GcsCredentials::Anonymous,
            },
            GcsProviderConfig {
                bucket: "tarn-bench".into(),
                base_path: String::new(),
                endpoint: None,
                scope: Some(String::new()),
                cred: GcsCredentials::Anonymous,
            },
            GcsProviderConfig {
                bucket: "tarn-bench".into(),
                base_path: String::new(),
                endpoint: None,
                scope: None,
                cred: GcsCredentials::ServiceAccount {
                    key: None,
                    key_path: None,
                },
            },
        ];
        for config in invalid_cases {
            let Err(err) = build_operator(&SourceSpec::Gcs(config)) else {
                panic!("expected invalid gcs config to fail");
            };
            assert_eq!(err.kind(), ErrorKind::ConfigInvalid);
        }
    }

    #[tokio::test]
    async fn fs_atomic_write_dir_lives_inside_root_not_cwd() {
        let root = std::env::temp_dir().join(format!(
            "tarn-atomic-dir-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|duration| duration.as_nanos())
                .unwrap_or_default()
        ));
        let _cleanup = TempDirGuard(root.clone());

        let cwd_staging = std::env::current_dir().unwrap().join(".tarn-atomic-tmp");
        let cwd_staging_existed = cwd_staging.exists();

        let store = ObjectStore::from_source_spec(&SourceSpec::Fs(FsProviderConfig {
            root: root.to_string_lossy().into_owned(),
        }))
        .unwrap();
        store
            .create_new("data/blob", Bytes::from_static(b"atomic payload"))
            .await
            .unwrap();

        assert!(
            root.join(".tarn-atomic-tmp").is_dir(),
            "atomic_write_dir must live inside config.root"
        );
        if !cwd_staging_existed {
            assert!(
                !cwd_staging.exists(),
                "fs writes must not create .tarn-atomic-tmp in the current working directory"
            );
        }
        assert_eq!(
            store.read_plain("data/blob").await.unwrap().as_deref(),
            Some(b"atomic payload".as_slice())
        );
    }

    #[test]
    fn store_ids_persist_across_clones_and_meters_and_differ_across_stores() {
        let first = ObjectStore::from_source_spec(&SourceSpec::Ram).unwrap();
        let second = ObjectStore::from_source_spec(&SourceSpec::Ram).unwrap();

        assert_eq!(first.id(), first.clone().id());
        assert_eq!(
            first.id(),
            first.with_meter(Arc::new(ReadMeter::default())).id()
        );
        assert_ne!(first.id(), second.id());
    }
}
