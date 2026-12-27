//! Entity repository over one tenant's version chain.
//!
//! Every read resolves the tenant's current snapshot ([`crate::head`]) and
//! every write is a submit loop: apply the intent to the head snapshot and
//! atomically create the next version object. The create is the only
//! serialization point — a losing writer never overwrites anything, it
//! re-reads the head, replays its intent onto the winner's snapshot and
//! retries. After a successful create the writer asserts it landed on the
//! head (a slot can re-open under compaction) and compacts the chain,
//! retaining a bounded window of recent versions.
//!
//! There are no tombstones: a delete removes the entity from the next
//! snapshot, and the delete/recreate race of the per-entity record model is
//! gone — both operations are ordered by the version chain.
//!
//! Snapshot bodies are sealed through the credentials vault
//! ([`tarn_core::vault`]) when a version object is encoded and opened when it
//! is decoded: the whole body is the unit of protection, and the version
//! object's own key is bound into the associated data, so the store never
//! holds plaintext catalog content and an object cannot be replayed across
//! tenants or versions. [`Vault::Noop`] writes the same envelope with the
//! body in plain JSON.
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
use tarn_core::vault::{Vault, VaultError};
use tarn_storage::opendal::{ObjectStore, StoreError};

use crate::head;
use crate::layout::{TenantId, version_key, versions_prefix};
use crate::snapshot::{CatalogSnapshot, EntityEntry, MountEntry, MountSystem};

/// Default freshness window for eventual-consistency catalog reads.
pub const DEFAULT_CATALOG_CACHE_TTL: Duration = Duration::from_secs(5);

/// Re-read/re-submit attempts before giving up with [`RepoError::Conflict`].
const MAX_SUBMIT_ATTEMPTS: usize = 32;

/// Chain versions a successful commit retains. Older versions are deleted
/// oldest-first by the committing writer so `LIST` stays bounded to a handful
/// of keys.
const RETAINED_VERSIONS: usize = 8;

/// The tenant every request resolves to until multi-tenancy lands. The
/// submit and resolve paths take a tenant from day one; the facades below
/// pin the default until the HTTP layer learns tenants.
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

/// The published state of a Source, as returned by reads and writes.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SourceEntity {
    pub name: SourceName,
    pub spec: SourceSpec,
    pub revision: String,
    pub created_at: u64,
    pub updated_at: u64,
}

/// The published state of a Mount, as returned by reads and writes.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct MountEntity {
    /// The tenant the entity belongs to, carried so the index plane can
    /// scope its keys without re-deriving it.
    pub tenant: String,
    pub path: MountPath,
    pub spec: MountSpec,
    pub revision: String,
    pub created_at: u64,
    pub updated_at: u64,
    /// The engine-minted index-plane identity, frozen at the mount's first
    /// creation and never changed by updates.
    pub index_id: String,
}

#[derive(Debug, thiserror::Error)]
pub enum RepoError {
    #[error("entity not found")]
    NotFound,
    #[error("catalog has not been initialized")]
    NotInitialized,
    #[error("catalog state kept changing; gave up after {attempts} attempts")]
    Conflict { attempts: usize },
    #[error("catalog record at {key} is corrupt: {detail}")]
    Corrupt { key: String, detail: String },
    #[error("catalog record could not be encoded: {0}")]
    Encode(String),
    #[error("credentials vault: {0}")]
    Vault(#[from] VaultError),
    #[error("entity spec is invalid: {0}")]
    InvalidSpec(String),
    #[error("catalog schema version {0} is not supported")]
    UnsupportedSchema(u32),
    #[error(transparent)]
    Store(#[from] StoreError),
}

/// A change to apply to the head snapshot. Intents are replayable: the
/// submit loop applies the same intent onto whichever snapshot is the head
/// when its turn comes.
#[derive(Clone, Debug)]
enum Intent {
    UpsertSource { name: String, spec: SourceSpec },
    DeleteSource { name: String },
    UpsertMount { path: String, spec: MountSpec },
    DeleteMount { path: String },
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

/// Insert or replace one entity in a snapshot map (`PUT` semantics):
/// identical spec is a no-op, an update keeps the entity's birthday, a
/// create starts one. Returns `(changed, created)`.
fn upsert_entry<S: PartialEq>(
    map: &mut std::collections::BTreeMap<String, EntityEntry<S>>,
    key: &str,
    spec: S,
    now: u64,
    validate: impl Fn(&S) -> Result<(), String>,
) -> Result<(bool, bool), RepoError> {
    validate(&spec).map_err(RepoError::InvalidSpec)?;
    match map.get(key) {
        Some(entry) if entry.spec == spec => Ok((false, false)),
        Some(entry) => {
            let created_at = entry.created_at;
            map.insert(
                key.to_owned(),
                EntityEntry {
                    revision: new_revision(),
                    created_at,
                    updated_at: now,
                    spec,
                },
            );
            Ok((true, false))
        }
        None => {
            map.insert(
                key.to_owned(),
                EntityEntry {
                    revision: new_revision(),
                    created_at: now,
                    updated_at: now,
                    spec,
                },
            );
            Ok((true, true))
        }
    }
}

/// Insert or replace one mount in a snapshot (`PUT` semantics): identical
/// spec is a no-op, an update keeps the entity's birthday and carries the
/// system binding forward, a create starts one. Returns `(changed, created)`.
///
/// The system binding is write-once by construction: it only enters at
/// creation, minted here, and no intent or API input can carry one. An
/// update never rewrites it, so an incarnation keeps its index id across
/// spec changes, while delete-and-recreate mints a fresh one.
fn upsert_mount(
    map: &mut std::collections::BTreeMap<String, MountEntry>,
    key: &str,
    spec: MountSpec,
    now: u64,
) -> Result<(bool, bool), RepoError> {
    spec.validate()
        .map_err(|err| RepoError::InvalidSpec(err.to_string()))?;
    match map.get(key) {
        Some(entry) if entry.spec == spec => Ok((false, false)),
        Some(entry) => {
            let created_at = entry.created_at;
            let system = entry.system.clone();
            map.insert(
                key.to_owned(),
                MountEntry {
                    revision: new_revision(),
                    created_at,
                    updated_at: now,
                    spec,
                    system,
                },
            );
            Ok((true, false))
        }
        None => {
            map.insert(
                key.to_owned(),
                MountEntry {
                    revision: new_revision(),
                    created_at: now,
                    updated_at: now,
                    spec,
                    system: MountSystem {
                        index_id: new_index_id(),
                    },
                },
            );
            Ok((true, true))
        }
    }
}

/// Apply one intent onto a snapshot. Validation and existence errors are
/// terminal — the submit loop must not retry them, because rebasing can only
/// change them by racing reality. A changed snapshot commits as the next
/// version, so its `version` field is advanced here, keeping the body
/// consistent with the key it will be stored under.
fn apply_intent(head: &CatalogSnapshot, intent: &Intent, now: u64) -> Result<Applied, RepoError> {
    let next_version = head
        .version
        .checked_add(1)
        .ok_or_else(|| RepoError::Corrupt {
            key: String::new(),
            detail: "version chain is exhausted".into(),
        })?;
    let mut snapshot = head.clone();
    let (changed, created) = match intent {
        Intent::UpsertSource { name, spec } => {
            upsert_entry(&mut snapshot.sources, name, spec.clone(), now, |spec| {
                spec.validate().map_err(|err| err.to_string())
            })?
        }
        Intent::UpsertMount { path, spec } => {
            upsert_mount(&mut snapshot.mounts, path, spec.clone(), now)?
        }
        Intent::DeleteSource { name } => {
            if snapshot.sources.remove(name.as_str()).is_none() {
                return Err(RepoError::NotFound);
            }
            (true, false)
        }
        Intent::DeleteMount { path } => {
            if snapshot.mounts.remove(path.as_str()).is_none() {
                return Err(RepoError::NotFound);
            }
            (true, false)
        }
    };
    if !changed {
        return Ok(Applied {
            snapshot: Arc::new(head.clone()),
            changed: false,
            created: false,
        });
    }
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
    async fn submit(
        &self,
        tenant: &TenantId,
        intent: Intent,
        now: u64,
    ) -> Result<Applied, RepoError> {
        let prefix = versions_prefix(tenant);
        for _ in 0..MAX_SUBMIT_ATTEMPTS {
            let head_snapshot = self.current(tenant).await?;
            let applied = apply_intent(&head_snapshot, &intent, now)?;
            if !applied.changed {
                return Ok(applied);
            }
            let Some(next_version) = head_snapshot.version.checked_add(1) else {
                return Err(RepoError::Corrupt {
                    key: prefix,
                    detail: "version chain is exhausted".into(),
                });
            };
            let Some(key) = version_key(tenant, next_version) else {
                return Err(RepoError::Corrupt {
                    key: prefix,
                    detail: "version chain is exhausted".into(),
                });
            };
            let bytes = applied.snapshot.encode(&self.vault, tenant, next_version)?;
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

/// Read/commit access to Source metadata over an [`ObjectStore`].
#[derive(Clone)]
pub struct SourceRepository {
    state: Arc<CatalogState>,
}

impl SourceRepository {
    /// Read the published state of a Source.
    ///
    /// # Errors
    /// Returns `RepoError::NotFound` for a Source absent from the current
    /// snapshot.
    pub async fn get(&self, name: &SourceName) -> Result<SourceEntity, RepoError> {
        let snapshot = self.state.current(&request_tenant()).await?;
        let entry = snapshot
            .sources
            .get(name.as_str())
            .ok_or(RepoError::NotFound)?;
        Ok(source_entity(name, entry))
    }

    /// List all active Sources, ordered by name (the snapshot's map is
    /// ordered). Read-only: unlike [`Self::get`], no backend connectivity
    /// probe runs.
    ///
    /// # Errors
    /// Returns `RepoError` on store failures or when the snapshot fails to
    /// decode.
    pub async fn list(&self) -> Result<Vec<SourceEntity>, RepoError> {
        let snapshot = self.state.current(&request_tenant()).await?;
        snapshot
            .sources
            .iter()
            .map(|(name, entry)| {
                let name = SourceName::new(name).map_err(|_| RepoError::Corrupt {
                    key: name.clone(),
                    detail: "snapshot source key is not a valid source name".into(),
                })?;
                Ok(source_entity(&name, entry))
            })
            .collect()
    }

    /// Register or update a Source (`PUT` semantics): create when absent
    /// from the snapshot, replace when present with a different spec.
    /// Re-publishing the identical spec is a no-op that commits nothing.
    ///
    /// # Errors
    /// Returns `RepoError::InvalidSpec` before any write when the spec is
    /// invalid, and `RepoError::Conflict` when concurrent writers keep
    /// winning the race.
    pub async fn put(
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
                },
                now,
            )
            .await?;
        let entry = snapshot_entry(applied.snapshot.sources.get(name.as_str()), name.as_str())?;
        Ok(PutOutcome {
            entity: source_entity(name, entry),
            created: applied.created,
        })
    }

    /// Delete a Source: it disappears from the next snapshot.
    ///
    /// # Errors
    /// Returns `RepoError::NotFound` when the Source is absent,
    /// `RepoError::Conflict` when the race cannot be won.
    pub async fn delete(&self, name: &SourceName, now: u64) -> Result<(), RepoError> {
        self.state
            .submit(
                &request_tenant(),
                Intent::DeleteSource {
                    name: name.to_string(),
                },
                now,
            )
            .await
            .map(|_| ())
    }
}

/// Read/commit access to Mount metadata over an [`ObjectStore`].
#[derive(Clone)]
pub struct MountRepository {
    state: Arc<CatalogState>,
}

impl MountRepository {
    /// Read the published state of a Mount.
    ///
    /// # Errors
    /// Returns `RepoError::NotFound` for a Mount absent from the current
    /// snapshot.
    pub async fn get(&self, path: &MountPath) -> Result<MountEntity, RepoError> {
        let snapshot = self.state.current(&request_tenant()).await?;
        let entry = snapshot
            .mounts
            .get(path.as_str())
            .ok_or(RepoError::NotFound)?;
        Ok(mount_entity(&request_tenant(), path, entry))
    }

    /// List all active Mounts, ordered by logical path.
    ///
    /// # Errors
    /// Returns `RepoError` on store failures or when the snapshot fails to
    /// decode.
    pub async fn list(&self) -> Result<Vec<MountEntity>, RepoError> {
        let snapshot = self.state.current(&request_tenant()).await?;
        snapshot
            .mounts
            .iter()
            .map(|(path, entry)| {
                let path = MountPath::new(path).map_err(|_| RepoError::Corrupt {
                    key: path.clone(),
                    detail: "snapshot mount key is not a valid mount path".into(),
                })?;
                Ok(mount_entity(&request_tenant(), &path, entry))
            })
            .collect()
    }

    /// Mount or update a path (`PUT` semantics): create when absent from the
    /// snapshot, replace when present with a different spec. Re-publishing
    /// the identical spec is a no-op that commits nothing.
    ///
    /// # Errors
    /// Returns `RepoError::InvalidSpec` before any write when the spec is
    /// invalid, and `RepoError::Conflict` when concurrent writers keep
    /// winning the race.
    pub async fn put(
        &self,
        path: &MountPath,
        spec: MountSpec,
        now: u64,
    ) -> Result<PutOutcome<MountEntity>, RepoError> {
        let applied = self
            .state
            .submit(
                &request_tenant(),
                Intent::UpsertMount {
                    path: path.to_string(),
                    spec,
                },
                now,
            )
            .await?;
        let entry = snapshot_entry(applied.snapshot.mounts.get(path.as_str()), path.as_str())?;
        Ok(PutOutcome {
            entity: mount_entity(&request_tenant(), path, entry),
            created: applied.created,
        })
    }

    /// Unmount a path: it disappears from the next snapshot.
    ///
    /// # Errors
    /// Returns `RepoError::NotFound` when the Mount is absent,
    /// `RepoError::Conflict` when the race cannot be won.
    pub async fn delete(&self, path: &MountPath, now: u64) -> Result<(), RepoError> {
        self.state
            .submit(
                &request_tenant(),
                Intent::DeleteMount {
                    path: path.to_string(),
                },
                now,
            )
            .await
            .map(|_| ())
    }
}

fn snapshot_entry<'a, E>(entry: Option<&'a E>, key: &str) -> Result<&'a E, RepoError> {
    entry.ok_or_else(|| RepoError::Corrupt {
        key: key.to_owned(),
        detail: "applied snapshot is missing the entity it just wrote".into(),
    })
}

fn source_entity(name: &SourceName, entry: &EntityEntry<SourceSpec>) -> SourceEntity {
    SourceEntity {
        name: name.clone(),
        spec: entry.spec.clone(),
        revision: entry.revision.clone(),
        created_at: entry.created_at,
        updated_at: entry.updated_at,
    }
}

fn mount_entity(tenant: &TenantId, path: &MountPath, entry: &MountEntry) -> MountEntity {
    MountEntity {
        tenant: tenant.to_string(),
        path: path.clone(),
        spec: entry.spec.clone(),
        revision: entry.revision.clone(),
        created_at: entry.created_at,
        updated_at: entry.updated_at,
        index_id: entry.system.index_id.clone(),
    }
}

/// Rebuild a Source view from an entry of a resolved snapshot — the
/// request path reads mount and Source from one snapshot instead of paying
/// one freshness probe per repository read.
#[must_use]
pub fn source_from_snapshot(name: &SourceName, entry: &EntityEntry<SourceSpec>) -> SourceEntity {
    source_entity(name, entry)
}

/// Rebuild a Mount view from an entry of a resolved snapshot. The tenant is
/// the one the snapshot was resolved under — pass [`Catalog::tenant`].
#[must_use]
pub fn mount_from_snapshot(tenant: &TenantId, path: &MountPath, entry: &MountEntry) -> MountEntity {
    mount_entity(tenant, path, entry)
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

/// A catalog over one object store: one tenant's version chain, a shared
/// freshness cache, and the two entity facades.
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

    #[must_use]
    pub fn sources(&self) -> SourceRepository {
        SourceRepository {
            state: Arc::clone(&self.state),
        }
    }

    #[must_use]
    pub fn mounts(&self) -> MountRepository {
        MountRepository {
            state: Arc::clone(&self.state),
        }
    }

    /// The shared Tarn-owned object store this catalog lives in. The index
    /// plane keeps its build plans and index meta beside the catalog under
    /// `_tarn/v1/` (design/arch.md); they share this store so conditional
    /// writes serialize through the same backend.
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
    /// [`Self::sources`] and [`Self::mounts`] remain for single-entity CRUD;
    /// combine them only when the entities do not need to agree.
    ///
    /// # Errors
    /// Returns [`RepoError::NotInitialized`] before `init`, and store or
    /// decode failures otherwise.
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
    /// Returns [`RepoError::NotInitialized`] before `init`, and store or
    /// decode failures otherwise.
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
        let bytes = snapshot.encode(&self.state.vault, &tenant, 1)?;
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
}

#[cfg(test)]
mod tests;
