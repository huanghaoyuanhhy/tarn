//! `OpenDAL` adapter carrying the conditional-write semantics the catalog
//! record protocol requires ([Catalog design](../../design/catalog.md)).
//!
//! Two kinds of backends exist:
//!
//! - `Native` (S3 and compatible stores): create and replace objects with
//!   server-side conditions (`if_not_exists` / `if_match` on the `ETag`).
//!   Whether a concrete S3-compatible vendor honors these conditions must be
//!   verified per backend; see design/catalog.md §8.
//! - `Guarded` (`ram`, `fs`): `OpenDAL` offers atomic create but no `ETag` CAS,
//!   so conditional writes are serialized by one in-process [`Mutex`] and the
//!   token is a content hash. The contract is one writer process per store:
//!   two tarn processes against one `fs` root silently lose commits, which is
//!   why `fs` is a local testing and experience backend — production requires
//!   an S3-compatible store with atomic and conditional writes.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

use opendal::BytesRange;
use opendal::options::{ListOptions, ReadOptions, WriteOptions};
use opendal::services::{Fs, Memory, S3};
use opendal::{Error, ErrorKind, Operator, Writer};
use sha2::{Digest, Sha256};
use tarn_core::io::ObjectReads;
use tarn_core::source::{Credentials, SourceSpec};
use tokio::sync::Mutex;

const READ_RACE_ATTEMPTS: usize = 4;

/// Opaque commit token captured when an object is read and replayed when the
/// object is conditionally replaced. Either a real `ETag` (native backends) or a
/// content hash (guarded backends).
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct StoreToken(String);

impl StoreToken {
    fn from_content(bytes: &[u8]) -> Self {
        let digest = Sha256::digest(bytes);
        let hex = digest
            .iter()
            .fold(String::with_capacity(64), |mut hex, byte| {
                use std::fmt::Write as _;
                let _ = write!(hex, "{byte:02x}");
                hex
            });
        Self(hex)
    }

    fn from_etag(etag: String) -> Self {
        Self(etag)
    }

    /// Rebuild a token that was captured earlier as an opaque string — the
    /// plan's publication precondition (TIDX design §9.4): the CAS replay
    /// of a condition taken before any build work started.
    #[must_use]
    pub fn from_captured(token: String) -> Self {
        Self(token)
    }

    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

/// An object read from the store together with the token needed to replace it.
#[derive(Clone, Debug)]
pub struct StoredObject {
    pub bytes: Vec<u8>,
    pub token: StoreToken,
}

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
                // Sealed blobs are the catalog's storage-internal form; they
                // must have been unsealed before an operator is built.
                Credentials::Sealed { .. } => {
                    return Err(Error::new(
                        ErrorKind::ConfigInvalid,
                        "sealed credentials are a catalog-internal storage form \
                         and cannot build an operator",
                    ));
                }
            }
            Operator::new(builder)
        }
        SourceSpec::Fs(config) => Operator::new(
            // Atomic write staging turns every completed write into a rename
            // and enables aborting streamed writes: readers never see torn
            // objects, and an aborted stream leaves no partial file behind.
            // The staging directory sits inside the root so the rename stays
            // on one filesystem; its dot-name keeps it out of every prefixed
            // listing the catalog and the build stages issue.
            Fs::default()
                .root(&config.root)
                .atomic_write_dir(".tarn-atomic-tmp"),
        ),
        SourceSpec::Ram => Operator::new(Memory::default()),
    }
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

enum StoreInner {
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
        let inner = match spec {
            SourceSpec::S3(_) => StoreInner::Native(build_operator(spec)?),
            SourceSpec::Fs(_) | SourceSpec::Ram => StoreInner::Guarded(GuardedStore {
                operator: build_operator(spec)?,
                lock: Mutex::new(()),
            }),
        };
        Ok(Self {
            inner: Arc::new(inner),
            meter: None,
        })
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

    /// Read an object with a token that is guaranteed to match `bytes` — the
    /// read-modify-write primitive, whose token replays in
    /// [`Self::compare_and_swap`]. Pure-read paths use [`Self::read_plain`]
    /// instead: nothing follows them with a conditional write, so pinning an
    /// `ETag` would only add a round trip.
    ///
    /// # Errors
    /// Returns `StoreError` on backend failures; a missing object is `Ok(None)`.
    pub async fn read(&self, key: &str) -> Result<Option<StoredObject>, StoreError> {
        match &*self.inner {
            StoreInner::Native(operator) => {
                // The token must belong to the exact bytes we return, or a
                // later `If-Match` could publish a version built from stale
                // state. Pin the read to the stat'ed ETag and retry when a
                // concurrent commit slips in between the two calls.
                for _ in 0..READ_RACE_ATTEMPTS {
                    let metadata = match operator.stat(key).await {
                        Ok(metadata) => metadata,
                        Err(err) if err.kind() == ErrorKind::NotFound => return Ok(None),
                        Err(err) => return Err(err.into()),
                    };
                    let Some(etag) = metadata.etag().map(str::to_owned) else {
                        return Err(StoreError::Backend(Error::new(
                            ErrorKind::Unexpected,
                            "backend returned no ETag; conditional writes are unsafe",
                        )));
                    };
                    let options = ReadOptions {
                        if_match: Some(etag.clone()),
                        ..ReadOptions::default()
                    };
                    if let Some(meter) = self.meter() {
                        meter.bump_get();
                    }
                    match operator.read_options(key, options).await {
                        Ok(buffer) => {
                            if let Some(meter) = self.meter() {
                                meter.add_bytes(buffer.len());
                            }
                            return Ok(Some(StoredObject {
                                bytes: buffer.to_vec(),
                                token: StoreToken::from_etag(etag),
                            }));
                        }
                        Err(err) if err.kind() == ErrorKind::ConditionNotMatch => {}
                        // The object was deleted between `stat` and `read`.
                        Err(err) if err.kind() == ErrorKind::NotFound => return Ok(None),
                        Err(err) => return Err(err.into()),
                    }
                }
                Err(StoreError::Backend(Error::new(
                    ErrorKind::Unexpected,
                    "object kept changing while reading; giving up after retries",
                )))
            }
            StoreInner::Guarded(GuardedStore { operator, .. }) => {
                if let Some(meter) = self.meter() {
                    meter.bump_get();
                }
                let bytes = match operator.read(key).await {
                    Ok(buffer) => {
                        if let Some(meter) = self.meter() {
                            meter.add_bytes(buffer.len());
                        }
                        buffer.to_vec()
                    }
                    Err(err) if err.kind() == ErrorKind::NotFound => return Ok(None),
                    Err(err) => return Err(err.into()),
                };
                Ok(Some(StoredObject {
                    token: StoreToken::from_content(&bytes),
                    bytes,
                }))
            }
        }
    }

    /// Read an object's bytes when nothing follows with a conditional write:
    /// entity GETs, listings and table-format metadata chains. A plain GET is
    /// atomic — the backend serves exactly one committed version — so the
    /// returned bytes are consistent on their own; which committed version a
    /// read lands on under a concurrent writer is the eventual consistency
    /// these paths already accept. Native backends issue one GET instead of
    /// the stat-plus-conditional-GET pair [`Self::read`] needs to bind a
    /// replayable token.
    ///
    /// # Errors
    /// Returns `StoreError` on backend failures; a missing object is `Ok(None)`.
    pub async fn read_plain(&self, key: &str) -> Result<Option<Vec<u8>>, StoreError> {
        if let Some(meter) = self.meter() {
            meter.bump_get();
        }
        let read = match &*self.inner {
            StoreInner::Native(operator) | StoreInner::Guarded(GuardedStore { operator, .. }) => {
                operator.read(key).await
            }
        };
        match read {
            Ok(buffer) => {
                let bytes = buffer.to_vec();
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
    /// `start` is inclusive and `end` exclusive, clamped to the object length;
    /// a missing object is a backend `NotFound` error, since range reads target
    /// data files that a resolved snapshot already promises to exist.
    ///
    /// # Errors
    /// Returns `StoreError` on backend failures.
    pub async fn read_range(&self, key: &str, start: u64, end: u64) -> Result<Vec<u8>, StoreError> {
        let options = ReadOptions {
            range: (start..end).into(),
            ..ReadOptions::default()
        };
        if let Some(meter) = self.meter() {
            meter.bump_range_get();
        }
        let bytes = match &*self.inner {
            StoreInner::Native(operator) => operator.read_options(key, options).await?.to_vec(),
            StoreInner::Guarded(GuardedStore { operator, .. }) => {
                operator.read_options(key, options).await?.to_vec()
            }
        };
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
    pub async fn read_suffix(&self, key: &str, len: u64) -> Result<Vec<u8>, StoreError> {
        let options = ReadOptions {
            range: BytesRange::suffix(len),
            ..ReadOptions::default()
        };
        if let Some(meter) = self.meter() {
            meter.bump_range_get();
        }
        let bytes = match &*self.inner {
            StoreInner::Native(operator) => operator.read_options(key, options).await?.to_vec(),
            StoreInner::Guarded(GuardedStore { operator, .. }) => {
                operator.read_options(key, options).await?.to_vec()
            }
        };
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
        let entries = match &*self.inner {
            StoreInner::Native(operator) => operator.list_options(prefix, options).await?,
            StoreInner::Guarded(GuardedStore { operator, .. }) => {
                operator.list_options(prefix, options).await?
            }
        };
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
        match &*self.inner {
            StoreInner::Native(operator) | StoreInner::Guarded(GuardedStore { operator, .. }) => {
                operator.delete(key).await?;
            }
        }
        Ok(())
    }

    /// Create `key` atomically only if it does not exist yet
    /// (`If-None-Match: *`).
    ///
    /// # Errors
    /// Returns `StoreError::ConditionNotMatch` when the object already exists.
    pub async fn create_new(&self, key: &str, bytes: &[u8]) -> Result<(), StoreError> {
        match &*self.inner {
            StoreInner::Native(operator) => {
                let options = WriteOptions {
                    if_not_exists: true,
                    ..WriteOptions::default()
                };
                map_write_result(
                    operator.write_options(key, bytes.to_vec(), options).await,
                    false,
                )?;
            }
            StoreInner::Guarded(GuardedStore { operator, lock }) => {
                // The in-process lock serializes the condition with every
                // other guarded write; the condition itself stays with the
                // backend, which honors it atomically on `ram` and on `fs`
                // within the one-writer-process contract (module docs).
                let _guard = lock.lock().await;
                let options = WriteOptions {
                    if_not_exists: true,
                    ..WriteOptions::default()
                };
                map_write_result(
                    operator.write_options(key, bytes.to_vec(), options).await,
                    false,
                )?;
            }
        }
        Ok(())
    }

    /// Replace `key` atomically only if its current token still equals
    /// `token` (`If-Match`).
    ///
    /// # Errors
    /// Returns `StoreError::ConditionNotMatch` when another writer won the
    /// race; the caller must re-read and revalidate.
    pub async fn compare_and_swap(
        &self,
        key: &str,
        token: &StoreToken,
        bytes: &[u8],
    ) -> Result<(), StoreError> {
        match &*self.inner {
            StoreInner::Native(operator) => {
                let options = WriteOptions {
                    if_match: Some(token.as_str().to_owned()),
                    ..WriteOptions::default()
                };
                map_write_result(
                    operator.write_options(key, bytes.to_vec(), options).await,
                    true,
                )?;
            }
            StoreInner::Guarded(GuardedStore { operator, lock }) => {
                let _guard = lock.lock().await;
                let current = match operator.read(key).await {
                    Ok(buffer) => buffer.to_vec(),
                    // Concurrent delete removes the object we based our write
                    // on; that is exactly a lost condition race.
                    Err(err) if err.kind() == ErrorKind::NotFound => {
                        return Err(StoreError::ConditionNotMatch);
                    }
                    Err(err) => return Err(err.into()),
                };
                if StoreToken::from_content(&current) != *token {
                    return Err(StoreError::ConditionNotMatch);
                }
                operator.write(key, bytes.to_vec()).await?;
            }
        }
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
        match &*self.inner {
            StoreInner::Native(operator) => {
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
            StoreInner::Guarded(GuardedStore { operator, lock }) => {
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
/// S3 reports a failed `If-Match` / `If-None-Match` as 412 (`ConditionNotMatch`
/// in `OpenDAL`), a conflicting concurrent operation as 409 (`Conflict`), and a
/// conditional overwrite whose object was deleted as 404. All three mean the
/// read-modify-write lost its race. `missing_is_conflict` controls whether 404
/// is a lost race (conditional replace) or a real error (create).
fn map_write_result<T>(
    result: Result<T, Error>,
    missing_is_conflict: bool,
) -> Result<(), StoreError> {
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
        Err(err) if missing_is_conflict && err.kind() == ErrorKind::NotFound => {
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
    pub async fn write(&mut self, chunk: Vec<u8>) -> Result<(), StoreError> {
        map_write_result(self.writer.write(chunk).await, false)
    }

    /// Finish and commit: the object becomes visible atomically.
    ///
    /// # Errors
    /// Backend failures; [`StoreError::ConditionNotMatch`] when the create
    /// condition lost its race (the object already existed).
    pub async fn close(mut self) -> Result<(), StoreError> {
        self.finished = true;
        map_write_result(self.writer.close().await.map(|_| ()), false)
    }

    /// Discard the upload: no object becomes visible.
    ///
    /// # Errors
    /// Backend failures; the object stays invisible either way.
    pub async fn abort(mut self) -> Result<(), StoreError> {
        self.finished = true;
        map_write_result(self.writer.abort().await, false)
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
    fn conditional_write_failures_map_to_the_retryable_conflict_category() {
        let precondition = Error::new(ErrorKind::ConditionNotMatch, "412");
        assert!(matches!(
            map_write_result::<()>(Err(precondition), false),
            Err(StoreError::ConditionNotMatch)
        ));

        // S3 may return 409 ConditionalRequestConflict for a conflicting
        // conditional write; OpenDAL reports it as ErrorKind::Conflict.
        let conflicting = Error::new(ErrorKind::Conflict, "409");
        assert!(matches!(
            map_write_result::<()>(Err(conflicting), false),
            Err(StoreError::ConditionNotMatch)
        ));

        // A conditional replace loses its race if the object was deleted.
        let deleted = Error::new(ErrorKind::NotFound, "404");
        assert!(matches!(
            map_write_result::<()>(Err(deleted), true),
            Err(StoreError::ConditionNotMatch)
        ));
    }

    #[test]
    fn unrelated_write_failures_remain_backend_errors() {
        let missing = Error::new(ErrorKind::NotFound, "404");
        assert!(matches!(
            map_write_result::<()>(Err(missing), false),
            Err(StoreError::Backend(_))
        ));

        let denied = Error::new(ErrorKind::PermissionDenied, "403");
        assert!(matches!(
            map_write_result::<()>(Err(denied), false),
            Err(StoreError::Backend(_))
        ));
    }

    #[tokio::test]
    async fn read_range_returns_exact_slices() {
        let store = ObjectStore::from_source_spec(&SourceSpec::Ram).unwrap();
        store
            .create_new("data/blob", &(0u8..=255).collect::<Vec<u8>>())
            .await
            .unwrap();

        assert_eq!(
            store.read_range("data/blob", 0, 4).await.unwrap(),
            [0, 1, 2, 3]
        );
        assert_eq!(
            store.read_range("data/blob", 254, 256).await.unwrap(),
            [254, 255]
        );
        // An end beyond the object length is rejected, not clamped; callers
        // that want the tail regardless of length use `read_suffix`.
        assert!(store.read_range("data/blob", 250, 1000).await.is_err());
    }

    #[tokio::test]
    async fn read_suffix_returns_the_tail_clamped_to_the_length() {
        let store = ObjectStore::from_source_spec(&SourceSpec::Ram).unwrap();
        store
            .create_new("data/blob", &(0u8..=255).collect::<Vec<u8>>())
            .await
            .unwrap();

        assert_eq!(
            store.read_suffix("data/blob", 4).await.unwrap(),
            [252, 253, 254, 255]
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
            .create_new("data/blob", b"hello parquet world")
            .await
            .unwrap();
        assert_eq!(
            store.read_range("data/blob", 6, 13).await.unwrap(),
            b"parquet".to_vec()
        );
        assert_eq!(store.read_suffix("data/blob", 5).await.unwrap(), b"world");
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
            writer.write(b"partial".to_vec()).await.unwrap();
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
                tasks.spawn(async move { store.create_new("data/contested", &[writer; 32]).await });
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
        metered.create_new("data/blob", &[0u8; 128]).await.unwrap();

        metered.read("data/blob").await.unwrap().unwrap();
        metered.read_plain("data/blob").await.unwrap().unwrap();
        metered.read_range("data/blob", 0, 16).await.unwrap();
        metered.read_suffix("data/blob", 16).await.unwrap();
        // A read of a missing object still issues its request.
        metered.read("nope").await.unwrap();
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

        metered.read("nothing").await.unwrap();
        other.read("nothing").await.unwrap();

        assert_eq!(first.snapshot().object_gets, 1);
        assert_eq!(second.snapshot().object_gets, 1);
        // The plain handle shares the backend but counts nowhere.
        store.read("nothing").await.unwrap();
        assert_eq!(first.snapshot().object_gets, 1);
        assert_eq!(second.snapshot().object_gets, 1);
    }
}
