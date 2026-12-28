//! Catalog handle and version-chain submit loop.
//!
//! Every read resolves the tenant's current snapshot via a 1-RTT `LIST` probe
//! and every write is a submit loop: apply the intent to the head snapshot and
//! atomically create the next version object. The create is the only
//! serialization point — a losing writer never overwrites anything, it
//! re-reads the head, replays its intent onto the winner's snapshot and
//! retries. After a successful create, the head winner compacts the chain
//! oldest-first (retaining a bounded window of recent versions), while a
//! writer whose committed version was already superseded by a fast follower
//! leaves the chain intact and returns without replaying its intent.
//!
//! Snapshot bodies are sealed through the credentials vault
//! ([`tarn_core::vault`]) when a version object is encoded and opened when it
//! is decoded, with the version object's own storage key bound into the
//! associated data. [`Vault::Noop`] writes the same envelope with the body in
//! plain JSON.
//!
//! History and audit are deliberately not part of the chain. An append-only
//! event stream, if required, is a separate system that never sits on the
//! read path.

use std::collections::HashMap;
use std::sync::{Arc, PoisonError, RwLock};
use std::time::{Duration, Instant};

use tarn_core::mount::{MountPath, MountSpec};
use tarn_core::query::ReadConsistency;
use tarn_core::source::{SourceName, SourceSpec};
use tarn_core::tenant::TenantId;
use tarn_core::vault::Vault;
use tarn_storage::opendal::{ObjectStore, StoreError};

use crate::error::RepoError;
use crate::head;
use crate::layout::{version_key, versions_prefix};
use crate::snapshot::{
    CatalogSnapshot, MountEntity, MountEntry, MountSystem, SourceEntity, SourceEntry,
};

/// Default freshness window for eventual-consistency catalog reads.
pub const DEFAULT_CATALOG_CACHE_TTL: Duration = Duration::from_secs(5);

/// Re-read/re-submit attempts before giving up with [`RepoError::Conflict`].
const MAX_SUBMIT_ATTEMPTS: usize = 32;

/// Chain versions a successful commit retains. Older versions are deleted
/// oldest-first by the committing writer so `LIST` stays bounded to a handful
/// of keys.
const RETAINED_VERSIONS: usize = 8;

/// The tenant every request resolves to until multi-tenancy lands. The
/// submit and resolve paths take a tenant from day one; the [`Catalog`]
/// entry points pin the default until the HTTP layer learns tenants.
fn request_tenant() -> TenantId {
    TenantId::default_tenant()
}

/// Result of an upsert: the published entity plus whether this call created
/// (or recreated) the incarnation.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PutOutcome<E> {
    pub entity: E,
    pub created: bool,
}

/// A change to apply to the head snapshot. Intents are replayable: the
/// submit loop applies the same intent onto whichever snapshot is the head
/// when its turn comes.
#[derive(Clone, Debug)]
enum Intent {
    UpsertSource {
        name: String,
        spec: SourceSpec,
        now: u64,
    },
    DeleteSource {
        name: String,
    },
    UpsertMount {
        path: String,
        spec: MountSpec,
        now: u64,
    },
    DeleteMount {
        path: String,
    },
}

/// What applying one intent produced.
struct Applied {
    /// The snapshot to commit — or the unchanged head for a no-op.
    snapshot: Arc<CatalogSnapshot>,
    /// Whether a new version must be created.
    changed: bool,
    /// For upserts: whether the entity came into existence with this apply.
    created: bool,
}

/// Validate an intent and check whether applying it would change `head`,
/// before cloning the snapshot.
fn intent_changes_snapshot(head: &CatalogSnapshot, intent: &Intent) -> Result<bool, RepoError> {
    match intent {
        Intent::UpsertSource { name, spec, .. } => {
            spec.validate()
                .map_err(|err| RepoError::InvalidSpec(err.to_string()))?;
            Ok(!head
                .sources
                .get(name.as_str())
                .is_some_and(|entry| entry.spec == *spec))
        }
        Intent::UpsertMount { path, spec, .. } => {
            spec.validate()
                .map_err(|err| RepoError::InvalidSpec(err.to_string()))?;
            Ok(!head
                .mounts
                .get(path.as_str())
                .is_some_and(|entry| entry.spec == *spec))
        }
        Intent::DeleteSource { name } => {
            if head.sources.contains_key(name.as_str()) {
                Ok(true)
            } else {
                Err(RepoError::NotFound)
            }
        }
        Intent::DeleteMount { path } => {
            if head.mounts.contains_key(path.as_str()) {
                Ok(true)
            } else {
                Err(RepoError::NotFound)
            }
        }
    }
}

/// Apply one intent onto a snapshot. Validation, no-op detection, and
/// missing-entity checks run before cloning the snapshot; validation and
/// existence errors are terminal so the submit loop never retries them.
///
/// A changed snapshot commits as the next version, so its `version` field is
/// advanced here, keeping the body consistent with the key it will be stored
/// under.
fn apply_intent(head: &Arc<CatalogSnapshot>, intent: &Intent) -> Result<Applied, RepoError> {
    let next_version = head
        .version
        .checked_add(1)
        .ok_or_else(|| RepoError::Corrupt {
            key: String::new(),
            detail: "version chain is exhausted".into(),
        })?;
    if !intent_changes_snapshot(head, intent)? {
        return Ok(Applied {
            snapshot: Arc::clone(head),
            changed: false,
            created: false,
        });
    }

    let mut snapshot = (**head).clone();
    let created = match intent {
        Intent::UpsertSource { name, spec, now } => {
            let created_at = snapshot
                .sources
                .get(name.as_str())
                .map(|entry| entry.created_at);
            let created = created_at.is_none();
            snapshot.sources.insert(
                name.clone(),
                SourceEntry {
                    revision: new_revision(),
                    created_at: created_at.unwrap_or(*now),
                    updated_at: *now,
                    spec: spec.clone(),
                },
            );
            created
        }
        Intent::UpsertMount { path, spec, now } => {
            // The system binding is write-once by construction: minted on
            // create, preserved verbatim on updates, and freshly minted on
            // delete-and-recreate.
            let incumbent = snapshot
                .mounts
                .get(path.as_str())
                .map(|entry| (entry.created_at, entry.system.clone()));
            let created = incumbent.is_none();
            let (created_at, system) = incumbent.unwrap_or_else(|| {
                (
                    *now,
                    MountSystem {
                        index_id: new_index_id(),
                    },
                )
            });
            snapshot.mounts.insert(
                path.clone(),
                MountEntry {
                    revision: new_revision(),
                    created_at,
                    updated_at: *now,
                    spec: spec.clone(),
                    system,
                },
            );
            created
        }
        Intent::DeleteSource { name } => {
            snapshot.sources.remove(name.as_str());
            false
        }
        Intent::DeleteMount { path } => {
            snapshot.mounts.remove(path.as_str());
            false
        }
    };
    snapshot.version = next_version;
    Ok(Applied {
        snapshot: Arc::new(snapshot),
        changed: true,
        created,
    })
}

/// Classification of the chain listing immediately after `create_new(v)`
/// succeeds.
#[derive(Debug, Eq, PartialEq)]
enum PostCreateVerdict {
    /// Our version is the highest surviving version: compact and admit cache.
    Head,
    /// A concurrent writer already built on top of our committed version: keep
    /// the object intact, do not replay the intent, and invalidate any older
    /// local cache entry.
    Superseded { head_version: u64 },
    /// Under oldest-first stop-on-error compaction, `v` surviving while `v+1`
    /// is absent below a higher head proves `create_new` landed in a compacted
    /// slot: delete the invisible zombie object and rebase.
    BelowHeadZombie,
}

fn classify_post_create(next_version: u64, versions: &[u64]) -> PostCreateVerdict {
    let Some(max_version) = versions.iter().copied().max() else {
        return PostCreateVerdict::BelowHeadZombie;
    };
    if max_version == next_version {
        return PostCreateVerdict::Head;
    }
    let has_self = versions.contains(&next_version);
    let has_successor = next_version
        .checked_add(1)
        .is_some_and(|succ| versions.contains(&succ));
    if has_self && !has_successor {
        PostCreateVerdict::BelowHeadZombie
    } else {
        PostCreateVerdict::Superseded {
            head_version: max_version,
        }
    }
}

/// One cached catalog snapshot and the monotonic timestamp at which it was
/// last proven to be the head.
#[derive(Clone)]
struct CachedSnapshot {
    version: u64,
    refreshed_at: Instant,
    snapshot: Arc<CatalogSnapshot>,
}

/// Shared state of one catalog: the store, the vault and the freshest
/// snapshot this process has resolved per tenant.
struct CatalogState {
    store: ObjectStore,
    vault: Vault,
    /// Freshness window for eventual reads; `Duration::ZERO` always probes.
    cache_ttl: Duration,
    /// Per-tenant newest resolved head plus its last verification timestamp.
    cache: RwLock<HashMap<TenantId, CachedSnapshot>>,
}

impl CatalogState {
    /// Resolve the tenant's current snapshot through a 1-RTT `LIST` probe,
    /// refreshing the cache timestamp and snapshot.
    async fn current(&self, tenant: &TenantId) -> Result<Arc<CatalogSnapshot>, RepoError> {
        let cached = self
            .cache
            .read()
            .unwrap_or_else(PoisonError::into_inner)
            .get(tenant)
            .map(|entry| (entry.version, Arc::clone(&entry.snapshot)));
        let snapshot = head::resolve(&self.store, tenant, &self.vault, cached).await?;
        self.cache_admit(
            tenant,
            snapshot.version,
            Arc::clone(&snapshot),
            Instant::now(),
        );
        Ok(snapshot)
    }

    /// Resolve the tenant's snapshot under eventual consistency: reuse the
    /// cached snapshot with zero storage I/O while `cache_ttl` has not
    /// elapsed, otherwise refresh via a 1-RTT `LIST` probe.
    async fn current_eventual(&self, tenant: &TenantId) -> Result<Arc<CatalogSnapshot>, RepoError> {
        if !self.cache_ttl.is_zero()
            && let Some(snapshot) = self
                .cache
                .read()
                .unwrap_or_else(PoisonError::into_inner)
                .get(tenant)
                .filter(|entry| entry.refreshed_at.elapsed() < self.cache_ttl)
                .map(|entry| Arc::clone(&entry.snapshot))
        {
            return Ok(snapshot);
        }
        self.current(tenant).await
    }

    /// Admit a resolved snapshot unless the cache already holds a newer one
    /// (a slower writer must not un-commit a faster one's visibility). When
    /// the cached version matches, advance `refreshed_at` so a `LIST` probe
    /// that confirmed no change extends the eventual-consistency window.
    fn cache_admit(
        &self,
        tenant: &TenantId,
        version: u64,
        snapshot: Arc<CatalogSnapshot>,
        refreshed_at: Instant,
    ) {
        let mut guard = self.cache.write().unwrap_or_else(PoisonError::into_inner);
        match guard.get_mut(tenant) {
            Some(entry) if entry.version > version => {}
            Some(entry) if entry.version == version => {
                if refreshed_at > entry.refreshed_at {
                    entry.refreshed_at = refreshed_at;
                }
            }
            _ => {
                guard.insert(
                    tenant.clone(),
                    CachedSnapshot {
                        version,
                        refreshed_at,
                        snapshot,
                    },
                );
            }
        }
    }

    /// Drop a cached entry that is strictly older than `min_version` so the
    /// next eventual read refreshes instead of serving a snapshot we already
    /// know was superseded.
    fn cache_invalidate_older_than(&self, tenant: &TenantId, min_version: u64) {
        let mut guard = self.cache.write().unwrap_or_else(PoisonError::into_inner);
        if guard
            .get(tenant)
            .is_some_and(|entry| entry.version < min_version)
        {
            guard.remove(tenant);
        }
    }

    /// Submit one intent: apply it onto the head and atomically create the
    /// next version, rebasing on every lost race until the create wins.
    async fn submit(&self, tenant: &TenantId, intent: Intent) -> Result<Applied, RepoError> {
        let prefix = versions_prefix(tenant);
        for _ in 0..MAX_SUBMIT_ATTEMPTS {
            let head_snapshot = self.current(tenant).await?;
            let applied = apply_intent(&head_snapshot, &intent)?;
            if !applied.changed {
                return Ok(applied);
            }
            let next_version = applied.snapshot.version;
            let Some(key) = version_key(tenant, next_version) else {
                return Err(RepoError::Corrupt {
                    key: prefix,
                    detail: "version chain is exhausted".into(),
                });
            };
            let bytes = applied.snapshot.encode(&self.vault, tenant)?;
            match self.store.create_new(&key, bytes).await {
                Ok(()) => {
                    // Head assertion and compaction scan in one listing.
                    let keys = self.store.list(&prefix).await?;
                    let versions: Vec<u64> = keys
                        .iter()
                        .filter_map(|key| tarn_core::chain::parse_version_object(&prefix, key))
                        .collect();
                    match classify_post_create(next_version, &versions) {
                        PostCreateVerdict::Head => {
                            self.compact(tenant, versions).await;
                            self.cache_admit(
                                tenant,
                                next_version,
                                Arc::clone(&applied.snapshot),
                                Instant::now(),
                            );
                            return Ok(applied);
                        }
                        PostCreateVerdict::BelowHeadZombie => {
                            self.store.delete(&key).await?;
                        }
                        PostCreateVerdict::Superseded { head_version } => {
                            self.cache_invalidate_older_than(tenant, head_version);
                            return Ok(applied);
                        }
                    }
                }
                Err(StoreError::ConditionNotMatch) => {}
                Err(err) => return Err(err.into()),
            }
            // Give a competing writer a chance instead of starving it in a
            // tight resolve/create loop.
            tokio::task::yield_now().await;
        }
        Err(RepoError::Conflict {
            attempts: MAX_SUBMIT_ATTEMPTS,
        })
    }

    /// Delete the versions beyond the retention window, oldest-first, stopping
    /// on the first delete error so compaction never punches a hole beneath a
    /// surviving older version. Never touches the head (the caller just
    /// committed it); a failed delete only leaves a longer chain for the next
    /// commit to trim.
    async fn compact(&self, tenant: &TenantId, mut versions: Vec<u64>) {
        if versions.len() <= RETAINED_VERSIONS {
            return;
        }
        versions.sort_unstable();
        let expired = versions.len() - RETAINED_VERSIONS;
        for version in versions.into_iter().take(expired) {
            let Some(key) = version_key(tenant, version) else {
                continue;
            };
            if let Err(err) = self.store.delete(&key).await {
                tracing::warn!(
                    tenant = %tenant,
                    version,
                    %err,
                    "chain compaction delete failed; stopping to preserve contiguity"
                );
                break;
            }
        }
    }
}

/// Mint the next entity revision. The value is opaque — compared for
/// equality and never parsed — but it uses the canonical hyphenated UUID form
/// so catalog records, build plans and index identities share one spelling.
fn new_revision() -> String {
    uuid::Uuid::new_v4().to_string()
}

/// Mint an index id for a mount's first incarnation. `UUIDv7` so the index
/// plane's object-store listings sort by creation time — unlike the opaque
/// entity revisions, which stay `UUIDv4`.
fn new_index_id() -> String {
    uuid::Uuid::now_v7().to_string()
}

/// A catalog over one object store: version-chain persistence, per-tenant
/// snapshot caching, and Source/Mount CRUD.
///
/// Cheaply cloneable: every handle shares one state, so writes from all
/// clones serialize through the same chain and reads share one cache.
#[derive(Clone)]
pub struct Catalog {
    state: Arc<CatalogState>,
}

impl Catalog {
    /// Build a catalog over one object store with the default eventual-read
    /// cache TTL ([`DEFAULT_CATALOG_CACHE_TTL`]). The vault seals snapshot
    /// bodies at rest; [`Vault::Noop`] stores them as plain JSON in the same
    /// envelope.
    #[must_use]
    pub fn new(store: ObjectStore, vault: Vault) -> Self {
        Self::with_cache_ttl(store, vault, DEFAULT_CATALOG_CACHE_TTL)
    }

    /// Build a catalog with an explicit eventual-consistency cache TTL.
    /// `Duration::ZERO` disables eventual reuse and probes on every read.
    #[must_use]
    pub fn with_cache_ttl(store: ObjectStore, vault: Vault, cache_ttl: Duration) -> Self {
        Self {
            state: Arc::new(CatalogState {
                store,
                vault,
                cache_ttl,
                cache: RwLock::new(HashMap::new()),
            }),
        }
    }

    /// The shared Tarn-owned object store this catalog lives in. The index
    /// plane keeps its build plans and index meta beside the catalog under
    /// `_tarn/v1/tenants/<tenant>/` (design/arch.md); they share this store so
    /// conditional writes serialize through the same backend.
    #[must_use]
    pub fn store(&self) -> &ObjectStore {
        &self.state.store
    }

    /// The tenant every request resolves to today. Consumers that build
    /// index-plane keys from published entities carry the tenant from here
    /// instead of re-deriving it.
    #[must_use]
    pub fn tenant(&self) -> TenantId {
        request_tenant()
    }

    /// Resolve the current snapshot strongly via a 1-RTT `LIST` probe: every
    /// entity a resolution needs is read from this one snapshot, and an
    /// unchanged cached snapshot is reused without re-fetching or decoding.
    ///
    /// # Errors
    /// Returns [`RepoError::NotInitialized`] before `init`, and store, vault,
    /// or decode failures otherwise.
    pub async fn snapshot(&self) -> Result<Arc<CatalogSnapshot>, RepoError> {
        self.state.current(&request_tenant()).await
    }

    /// Resolve the current snapshot under the requested [`ReadConsistency`].
    ///
    /// `Eventual` serves from the in-memory cache with zero storage calls
    /// while within `cache_ttl` and refreshes via a 1-RTT `LIST` probe when
    /// cold or expired; `Strong` always triggers a 1-RTT `LIST` probe.
    ///
    /// # Errors
    /// Returns [`RepoError::NotInitialized`] before `init`, and store, vault,
    /// or decode failures otherwise.
    pub async fn snapshot_with(
        &self,
        consistency: ReadConsistency,
    ) -> Result<Arc<CatalogSnapshot>, RepoError> {
        let tenant = request_tenant();
        match consistency {
            ReadConsistency::Eventual => self.state.current_eventual(&tenant).await,
            ReadConsistency::Strong => self.state.current(&tenant).await,
        }
    }

    /// Initialize the default tenant's chain: if any version already exists
    /// (even after compaction has deleted version 1), resolve and validate
    /// the current head and return its epoch; otherwise atomically create the
    /// genesis snapshot at version 1.
    ///
    /// Returns the epoch actually in effect — the caller's value for a fresh
    /// catalog, the stored one otherwise.
    ///
    /// # Errors
    /// Returns [`RepoError::Encode`] when `epoch` is empty, vault or decode
    /// errors if an existing chain cannot be opened, and store errors.
    ///
    /// # Panics
    /// Never: the genesis version is the constant 1, which [`version_key`]
    /// always accepts.
    pub async fn init(&self, epoch: &str) -> Result<String, RepoError> {
        if epoch.is_empty() {
            return Err(RepoError::Encode("snapshot epoch is empty".into()));
        }
        let tenant = request_tenant();
        let prefix = versions_prefix(&tenant);
        if head::head(&self.state.store, &tenant).await?.is_some() {
            let existing = self.state.current(&tenant).await?;
            return Ok(existing.epoch.clone());
        }
        let snapshot = CatalogSnapshot::genesis(1, epoch);
        let bytes = snapshot.encode(&self.state.vault, &tenant)?;
        let key = version_key(&tenant, 1).expect("the genesis version is 1");
        match self.state.store.create_new(&key, bytes).await {
            Ok(()) => {
                // Guard against a stalled cold init resurrecting version 1
                // after another initializer already advanced and compacted
                // the chain past it.
                let keys = self.state.store.list(&prefix).await?;
                let versions: Vec<u64> = keys
                    .iter()
                    .filter_map(|k| tarn_core::chain::parse_version_object(&prefix, k))
                    .collect();
                if versions.iter().copied().max() == Some(1) {
                    self.state
                        .cache_admit(&tenant, 1, Arc::new(snapshot), Instant::now());
                    return Ok(epoch.to_owned());
                }
                if !versions.contains(&2) {
                    let _ = self.state.store.delete(&key).await;
                }
                let existing = self.state.current(&tenant).await?;
                Ok(existing.epoch.clone())
            }
            Err(StoreError::ConditionNotMatch) => {
                // An existing catalog wins; validate it, warm the cache, and
                // report its epoch.
                let existing = self.state.current(&tenant).await?;
                Ok(existing.epoch.clone())
            }
            Err(err) => Err(err.into()),
        }
    }

    /// Read the published state of a Source.
    ///
    /// # Errors
    /// Returns [`RepoError::NotFound`] when the Source is absent from the
    /// current snapshot.
    pub async fn get_source(&self, name: &SourceName) -> Result<SourceEntity, RepoError> {
        let snapshot = self.snapshot().await?;
        snapshot.source(name).ok_or(RepoError::NotFound)
    }

    /// List all active Sources, ordered by name.
    ///
    /// # Errors
    /// Returns [`RepoError`] on store, vault, or decode failures.
    pub async fn list_sources(&self) -> Result<Vec<SourceEntity>, RepoError> {
        let snapshot = self.snapshot().await?;
        snapshot.list_sources()
    }

    /// Register or update a Source (`PUT` semantics): create when absent,
    /// replace when present with a different spec. Re-publishing the
    /// identical spec is a no-op that commits nothing.
    ///
    /// # Errors
    /// Returns [`RepoError::InvalidSpec`] before any write when the spec is
    /// invalid, and [`RepoError::Conflict`] when concurrent writers keep
    /// winning the race.
    pub async fn put_source(
        &self,
        name: &SourceName,
        spec: SourceSpec,
        now: u64,
    ) -> Result<PutOutcome<SourceEntity>, RepoError> {
        let applied = self
            .state
            .submit(
                &request_tenant(),
                Intent::UpsertSource {
                    name: name.to_string(),
                    spec,
                    now,
                },
            )
            .await?;
        let entity = applied
            .snapshot
            .source(name)
            .ok_or_else(|| RepoError::Corrupt {
                key: name.to_string(),
                detail: "applied snapshot is missing the entity it just wrote".into(),
            })?;
        Ok(PutOutcome {
            entity,
            created: applied.created,
        })
    }

    /// Delete a Source so it disappears from the next snapshot.
    ///
    /// # Errors
    /// Returns [`RepoError::NotFound`] when the Source is absent, and
    /// [`RepoError::Conflict`] when the race cannot be won.
    pub async fn delete_source(&self, name: &SourceName) -> Result<(), RepoError> {
        self.state
            .submit(
                &request_tenant(),
                Intent::DeleteSource {
                    name: name.to_string(),
                },
            )
            .await
            .map(|_| ())
    }

    /// Read the published state of a Mount.
    ///
    /// # Errors
    /// Returns [`RepoError::NotFound`] when the Mount is absent from the
    /// current snapshot.
    pub async fn get_mount(&self, path: &MountPath) -> Result<MountEntity, RepoError> {
        let tenant = request_tenant();
        let snapshot = self.state.current(&tenant).await?;
        snapshot.mount(&tenant, path).ok_or(RepoError::NotFound)
    }

    /// List all active Mounts, ordered by logical path.
    ///
    /// # Errors
    /// Returns [`RepoError`] on store, vault, or decode failures.
    pub async fn list_mounts(&self) -> Result<Vec<MountEntity>, RepoError> {
        let tenant = request_tenant();
        let snapshot = self.state.current(&tenant).await?;
        snapshot.list_mounts(&tenant)
    }

    /// Mount or update a path (`PUT` semantics): create when absent, replace
    /// when present with a different spec. Re-publishing the identical spec
    /// is a no-op that commits nothing.
    ///
    /// # Errors
    /// Returns [`RepoError::InvalidSpec`] before any write when the spec is
    /// invalid, and [`RepoError::Conflict`] when concurrent writers keep
    /// winning the race.
    pub async fn put_mount(
        &self,
        path: &MountPath,
        spec: MountSpec,
        now: u64,
    ) -> Result<PutOutcome<MountEntity>, RepoError> {
        let tenant = request_tenant();
        let applied = self
            .state
            .submit(
                &tenant,
                Intent::UpsertMount {
                    path: path.to_string(),
                    spec,
                    now,
                },
            )
            .await?;
        let entity = applied
            .snapshot
            .mount(&tenant, path)
            .ok_or_else(|| RepoError::Corrupt {
                key: path.to_string(),
                detail: "applied snapshot is missing the entity it just wrote".into(),
            })?;
        Ok(PutOutcome {
            entity,
            created: applied.created,
        })
    }

    /// Unmount a path so it disappears from the next snapshot.
    ///
    /// # Errors
    /// Returns [`RepoError::NotFound`] when the Mount is absent, and
    /// [`RepoError::Conflict`] when the race cannot be won.
    pub async fn delete_mount(&self, path: &MountPath) -> Result<(), RepoError> {
        self.state
            .submit(
                &request_tenant(),
                Intent::DeleteMount {
                    path: path.to_string(),
                },
            )
            .await
            .map(|_| ())
    }

    /// Backdate the cached snapshot's refresh timestamp by `age` so TTL
    /// expiration tests run deterministically without wall-clock sleeps.
    #[cfg(test)]
    fn backdate_cache(&self, age: Duration) {
        let mut guard = self
            .state
            .cache
            .write()
            .unwrap_or_else(PoisonError::into_inner);
        if let Some(entry) = guard.get_mut(&request_tenant()) {
            entry.refreshed_at = entry
                .refreshed_at
                .checked_sub(age)
                .expect("monotonic clock exceeds test age");
        }
    }
}

#[cfg(test)]
mod tests;
