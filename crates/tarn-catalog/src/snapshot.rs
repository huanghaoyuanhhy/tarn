//! The catalog snapshot: one commit of one tenant's version chain.
//!
//! Every chain object is a complete snapshot of the tenant's entities,
//! wrapped in the vault's JSON envelope ([`tarn_core::vault::SealedObject`]):
//! under an encrypting vault the whole body is AES-256-GCM ciphertext bound
//! to the object's own storage key, and under [`Vault::Noop`] the body is
//! nested verbatim — either way the envelope is the only stored shape.
//! Deleted entities are simply absent from newer snapshots. A body whose
//! embedded `version` disagrees with the key it is read under is rejected,
//! and the same key binds the envelope's associated data so an object cannot
//! be replayed under another tenant or another chain version.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use tarn_core::mount::{MountPath, MountSpec};
use tarn_core::source::{SourceName, SourceSpec};
use tarn_core::vault::{SealedObject, Vault, VaultError};

use crate::error::RepoError;
use crate::layout::TenantId;

/// Snapshot envelope schema version. An unknown value must fail closed.
pub const SNAPSHOT_SCHEMA_VERSION: u32 = 2;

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

/// One Source's stored state inside a snapshot.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct SourceEntry {
    pub revision: String,
    pub created_at: u64,
    pub updated_at: u64,
    pub spec: SourceSpec,
}

/// The engine-maintained binding of a mount to its index-plane identity. The
/// id is minted once at the mount's first creation and is write-once: no
/// input path can supply one, updates carry the incumbent forward, and a
/// re-created path starts a fresh incarnation with a freshly minted id.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct MountSystem {
    pub index_id: String,
}

/// One Mount's stored state inside a snapshot: the Source entry fields plus
/// the write-once [`MountSystem`] binding.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct MountEntry {
    pub revision: String,
    pub created_at: u64,
    pub updated_at: u64,
    pub spec: MountSpec,
    pub system: MountSystem,
}

/// The complete current state of one tenant's catalog, as committed in one
/// version object. Map keys are canonical entity names and mount paths.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct CatalogSnapshot {
    pub schema_version: u32,
    /// The chain version this snapshot commits as. Must equal the version
    /// parsed from the object key it is read under.
    pub version: u64,
    /// Changes only when the entire catalog is deliberately reinitialized.
    pub epoch: String,
    pub sources: BTreeMap<String, SourceEntry>,
    pub mounts: BTreeMap<String, MountEntry>,
}

impl CatalogSnapshot {
    /// The first version of a tenant's chain: an empty catalog.
    #[must_use]
    pub fn genesis(version: u64, epoch: impl Into<String>) -> Self {
        Self {
            schema_version: SNAPSHOT_SCHEMA_VERSION,
            version,
            epoch: epoch.into(),
            sources: BTreeMap::new(),
            mounts: BTreeMap::new(),
        }
    }

    /// Look up one Source in this snapshot.
    #[must_use]
    pub fn source(&self, name: &SourceName) -> Option<SourceEntity> {
        self.sources
            .get(name.as_str())
            .map(|entry| source_entity(name, entry))
    }

    /// Look up one Mount in this snapshot under `tenant`.
    #[must_use]
    pub fn mount(&self, tenant: &TenantId, path: &MountPath) -> Option<MountEntity> {
        self.mounts
            .get(path.as_str())
            .map(|entry| mount_entity(tenant, path, entry))
    }

    /// All active Sources in this snapshot, ordered by name.
    ///
    /// # Errors
    /// Returns [`RepoError::Corrupt`] if a map key is not a valid source name.
    pub fn list_sources(&self) -> Result<Vec<SourceEntity>, RepoError> {
        self.sources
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

    /// All active Mounts in this snapshot under `tenant`, ordered by path.
    ///
    /// # Errors
    /// Returns [`RepoError::Corrupt`] if a map key is not a valid mount path.
    pub fn list_mounts(&self, tenant: &TenantId) -> Result<Vec<MountEntity>, RepoError> {
        self.mounts
            .iter()
            .map(|(path, entry)| {
                let path = MountPath::new(path).map_err(|_| RepoError::Corrupt {
                    key: path.clone(),
                    detail: "snapshot mount key is not a valid mount path".into(),
                })?;
                Ok(mount_entity(tenant, &path, entry))
            })
            .collect()
    }

    /// Encode the snapshot for storage: serialize the body and hand it to
    /// the vault's object envelope, which seals it — or nests it verbatim
    /// under [`Vault::Noop`] — with the version object's own key bound as
    /// associated data.
    ///
    /// # Errors
    /// Returns [`RepoError::Encode`] when the snapshot cannot be serialized,
    /// its version is 0, or its epoch is empty, and [`RepoError::Vault`] when
    /// sealing fails.
    pub fn encode(&self, vault: &Vault, tenant: &TenantId) -> Result<Vec<u8>, RepoError> {
        if self.epoch.is_empty() {
            return Err(RepoError::Encode("snapshot epoch is empty".into()));
        }
        let aad = object_aad(tenant, self.version)?;
        let body = serde_json::to_value(self)
            .map_err(|err| RepoError::Encode(format!("version {}: {err}", self.version)))?;
        let envelope = vault.seal_object(body, &aad)?;
        serde_json::to_vec(&envelope)
            .map_err(|err| RepoError::Encode(format!("version {}: {err}", self.version)))
    }

    /// Decode and fully validate one stored snapshot: envelope shape and
    /// checksum first, then unsealing, then structure, then the
    /// key-version binding, then entity keys and specs. Every failure is a
    /// loud [`RepoError::Corrupt`] — a commit that does not parse must never
    /// be silently skipped.
    ///
    /// # Errors
    /// Returns [`RepoError::Vault`] when the configured vault provider or key
    /// id does not match the stored envelope, and [`RepoError::Corrupt`] for
    /// any envelope, authentication, version, or validation problem.
    pub fn decode(
        bytes: &[u8],
        vault: &Vault,
        tenant: &TenantId,
        key_version: u64,
    ) -> Result<Self, RepoError> {
        let corrupt = |detail: String| RepoError::Corrupt {
            key: version_key_name(tenant, key_version),
            detail,
        };
        let aad = object_aad(tenant, key_version).map_err(|err| corrupt(err.to_string()))?;
        let envelope: SealedObject = serde_json::from_slice(bytes)
            .map_err(|err| corrupt(format!("snapshot envelope does not parse: {err}")))?;
        let body = vault
            .unseal_object(&envelope, &aad)
            .map_err(|err| match err {
                VaultError::ProviderMismatch(_) | VaultError::KeyMismatch { .. } => {
                    RepoError::Vault(err)
                }
                other => corrupt(format!("snapshot envelope does not open: {other}")),
            })?;
        let snapshot: Self = serde_json::from_value(body)
            .map_err(|err| corrupt(format!("snapshot body does not parse: {err}")))?;
        if snapshot.schema_version != SNAPSHOT_SCHEMA_VERSION {
            return Err(corrupt(format!(
                "snapshot schema version {} is not {SNAPSHOT_SCHEMA_VERSION}",
                snapshot.schema_version
            )));
        }
        if snapshot.version != key_version {
            return Err(corrupt(format!(
                "snapshot body says version {} but its key is version {key_version}",
                snapshot.version
            )));
        }
        if snapshot.epoch.is_empty() {
            return Err(corrupt("snapshot epoch is empty".into()));
        }
        for (name, entry) in &snapshot.sources {
            if entry.revision.is_empty() {
                return Err(corrupt(format!("source {name:?} has an empty revision")));
            }
            SourceName::new(name)
                .map_err(|_| corrupt(format!("source key {name:?} is not a valid source name")))?;
            entry
                .spec
                .validate()
                .map_err(|err| corrupt(format!("stored source {name:?} is invalid: {err}")))?;
        }
        for (path, entry) in &snapshot.mounts {
            if entry.revision.is_empty() {
                return Err(corrupt(format!("mount {path:?} has an empty revision")));
            }
            MountPath::new(path)
                .map_err(|_| corrupt(format!("mount key {path:?} is not a valid mount path")))?;
            entry
                .spec
                .validate()
                .map_err(|err| corrupt(format!("stored mount {path:?} is invalid: {err}")))?;
            if !is_canonical_uuid(&entry.system.index_id) {
                return Err(corrupt(format!(
                    "mount {path:?} carries a non-canonical index id {:?}",
                    entry.system.index_id
                )));
            }
        }
        Ok(snapshot)
    }
}

fn source_entity(name: &SourceName, entry: &SourceEntry) -> SourceEntity {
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

/// Associated data binding a sealed snapshot to its own object key, so an
/// object cannot be replayed under another tenant or another chain version.
fn object_aad(tenant: &TenantId, version: u64) -> Result<String, RepoError> {
    crate::layout::version_key(tenant, version)
        .ok_or_else(|| RepoError::Encode(format!("version {version} is not a chain version")))
}

/// Rebuild the version object key from the tenant and version — for error
/// messages; `layout::version_key` is the authoritative builder.
fn version_key_name(tenant: &TenantId, version: u64) -> String {
    crate::layout::version_key(tenant, version).unwrap_or_else(|| {
        format!(
            "{}<invalid:{version}>",
            crate::layout::versions_prefix(tenant)
        )
    })
}

/// Whether the value is a canonical hyphenated lowercase UUID — the one
/// spelling index-plane keys and records share with entity revisions.
fn is_canonical_uuid(value: &str) -> bool {
    uuid::Uuid::parse_str(value).is_ok_and(|parsed| parsed.to_string() == value)
}

#[cfg(test)]
mod tests {
    use super::*;
    use sha2::{Digest, Sha256};
    use tarn_core::mount::{CachePolicy, DistanceMetric, TableFormat, VectorSchema};
    use tarn_core::source::{Credentials, S3ProviderConfig};
    use tarn_core::vault::StaticKey;

    fn tenant() -> TenantId {
        TenantId::new("default").unwrap()
    }

    fn s3_spec(access_key: &str) -> SourceSpec {
        SourceSpec::S3(S3ProviderConfig {
            bucket: "lake".into(),
            base_path: String::new(),
            region: Some("us-east-1".into()),
            endpoint: None,
            force_path_style: false,
            cred: Credentials::Static {
                access_key_id: access_key.into(),
                secret_access_key: "secret".into(),
                session_token: None,
            },
        })
    }

    #[test]
    fn a_none_envelope_is_exactly_this_json() {
        // Hand-derived golden. Two shapes are pinned: the typed snapshot
        // serializes with schema_version first (schema drift changes those
        // bytes), and the stored envelope nests the body — re-canonicalized
        // with sorted keys — under its checksum, nothing else around it.
        let snapshot = CatalogSnapshot::genesis(1, "epoch-1");
        assert_eq!(
            serde_json::to_string(&snapshot).unwrap(),
            r#"{"schema_version":2,"version":1,"epoch":"epoch-1","sources":{},"mounts":{}}"#
        );
        let bytes = snapshot.encode(&Vault::Noop, &tenant()).unwrap();
        let body_text =
            r#"{"epoch":"epoch-1","mounts":{},"schema_version":2,"sources":{},"version":1}"#;
        let digest = Sha256::digest(body_text.as_bytes());
        let mut checksum = String::with_capacity(64);
        for byte in digest {
            use std::fmt::Write as _;
            let _ = write!(checksum, "{byte:02x}");
        }
        let expected = format!(
            r#"{{"provider":"none","enc_version":1,"checksum":"{checksum}","body":{body_text}}}"#
        );
        assert_eq!(String::from_utf8(bytes).unwrap(), expected);
    }

    fn mount_fixture() -> MountSpec {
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
        }
    }

    #[test]
    fn a_mount_entry_serializes_with_the_system_binding() {
        // Hand-derived envelope: the Source's field order, then the spec,
        // then the closed write-once binding last. Any schema drift changes
        // these bytes. (The spec's own nested shape is pinned by the HTTP
        // tests; `to_value` sorts keys, so the order is asserted on bytes.)
        let entry = MountEntry {
            revision: "rev-1".into(),
            created_at: 10,
            updated_at: 20,
            spec: mount_fixture(),
            system: MountSystem {
                index_id: "01927441-8ea5-7f47-a2b5-6f42a2f79c1f".into(),
            },
        };
        let json = serde_json::to_string(&entry).unwrap();
        assert!(
            json.starts_with(r#"{"revision":"rev-1","created_at":10,"updated_at":20,"spec":"#),
            "envelope field order drifted: {json}"
        );
        assert!(
            json.ends_with(r#","system":{"index_id":"01927441-8ea5-7f47-a2b5-6f42a2f79c1f"}}"#,),
            "the binding must come last and stay closed: {json}"
        );

        // The entry survives the envelope's encode/decode round trip.
        let mut snapshot = CatalogSnapshot::genesis(1, "epoch-1");
        snapshot.mounts.insert("/finance/reports".into(), entry);
        let bytes = snapshot.encode(&Vault::Noop, &tenant()).unwrap();
        let decoded = CatalogSnapshot::decode(&bytes, &Vault::Noop, &tenant(), 1).unwrap();
        assert_eq!(
            decoded.mounts["/finance/reports"].system.index_id,
            "01927441-8ea5-7f47-a2b5-6f42a2f79c1f"
        );
    }

    #[test]
    fn a_non_canonical_index_id_fails_decode() {
        let tenant = tenant();
        for bad in [
            "",
            "not-a-uuid",
            // Parses, but uppercase and unhyphenated spellings are not the
            // canonical form the index plane keys share.
            "01927441-8EA5-7F47-A2B5-6F42A2F79C1F",
            "019274418ea57f47a2b56f42a2f79c1f",
        ] {
            let mut snapshot = CatalogSnapshot::genesis(1, "epoch-1");
            snapshot.mounts.insert(
                "/finance/reports".into(),
                MountEntry {
                    revision: "rev-1".into(),
                    created_at: 10,
                    updated_at: 10,
                    spec: mount_fixture(),
                    system: MountSystem {
                        index_id: bad.into(),
                    },
                },
            );
            let bytes = snapshot.encode(&Vault::Noop, &tenant).unwrap();
            let err = CatalogSnapshot::decode(&bytes, &Vault::Noop, &tenant, 1).unwrap_err();
            let RepoError::Corrupt { detail, .. } = err else {
                panic!("expected corruption for {bad:?}");
            };
            assert!(detail.contains("index id"), "{bad:?}: {detail}");
        }
    }

    #[test]
    fn decode_rejects_tampered_bodies() {
        let tenant = tenant();
        let good = CatalogSnapshot::genesis(1, "epoch-1")
            .encode(&Vault::Noop, &tenant)
            .unwrap();

        // A flipped byte inside a string value stays valid JSON but fails
        // the envelope checksum.
        let mut tampered = good.clone();
        let mark = b"epoch-1";
        let at = tampered
            .windows(mark.len())
            .position(|window| window == mark)
            .unwrap();
        tampered[at] ^= 0x01;
        let err = CatalogSnapshot::decode(&tampered, &Vault::Noop, &tenant, 1).unwrap_err();
        let RepoError::Corrupt { detail, .. } = err else {
            panic!("expected corruption");
        };
        assert!(
            detail.contains("checksum") || detail.contains("parse"),
            "{detail}"
        );

        // A truncated envelope does not parse.
        assert!(CatalogSnapshot::decode(&good[..40], &Vault::Noop, &tenant, 1).is_err());

        // A correctly checksummed envelope around a body with an unknown
        // field still fails: the snapshot schema is closed.
        let mut foreign = CatalogSnapshot::genesis(2, "epoch-1");
        foreign.version = 2;
        let mut hacked = serde_json::to_value(&foreign).unwrap();
        hacked["surprise"] = serde_json::Value::Bool(true);
        let bytes = Vault::Noop
            .seal_object(hacked, &object_aad(&tenant, 2).unwrap())
            .unwrap();
        let bytes = serde_json::to_vec(&bytes).unwrap();
        let err = CatalogSnapshot::decode(&bytes, &Vault::Noop, &tenant, 2).unwrap_err();
        assert!(
            matches!(err, RepoError::Corrupt { .. }),
            "unknown fields must be rejected: {err}"
        );
    }

    #[test]
    fn the_body_must_agree_with_its_key_version() {
        let tenant = tenant();
        let bytes = CatalogSnapshot::genesis(4, "epoch-1")
            .encode(&Vault::Noop, &tenant)
            .unwrap();
        let err = CatalogSnapshot::decode(&bytes, &Vault::Noop, &tenant, 5).unwrap_err();
        let RepoError::Corrupt { detail, .. } = err else {
            panic!("expected corruption: {err}");
        };
        assert!(detail.contains("version 4"), "{detail}");
    }

    #[test]
    fn encoding_version_zero_is_rejected() {
        let err = CatalogSnapshot::genesis(0, "epoch-1")
            .encode(&Vault::Noop, &tenant())
            .unwrap_err();
        assert!(matches!(err, RepoError::Encode(_)), "{err}");
    }

    #[test]
    fn a_newer_schema_version_fails_closed() {
        let tenant = tenant();
        let mut hacked = serde_json::from_str::<serde_json::Value>(
            r#"{"schema_version":1,"version":1,"epoch":"e","sources":{},"mounts":{}}"#,
        )
        .unwrap();
        hacked["schema_version"] = serde_json::Value::from(99);
        let bytes = Vault::Noop
            .seal_object(hacked, &object_aad(&tenant, 1).unwrap())
            .unwrap();
        let bytes = serde_json::to_vec(&bytes).unwrap();
        let err = CatalogSnapshot::decode(&bytes, &Vault::Noop, &tenant, 1).unwrap_err();
        assert!(matches!(err, RepoError::Corrupt { .. }), "{err}");
    }

    #[test]
    fn the_whole_body_never_reaches_storage_plaintext() {
        let tenant = tenant();
        let vault = Vault::Static(StaticKey::new("test-key", &[0x2Au8; 32]).unwrap());
        let mut snapshot = CatalogSnapshot::genesis(1, "epoch-1");
        snapshot.sources.insert(
            "s3-prod".into(),
            SourceEntry {
                revision: "rev-1".into(),
                created_at: 10,
                updated_at: 20,
                spec: s3_spec("AKIA_EXAMPLE"),
            },
        );

        let bytes = snapshot.encode(&vault, &tenant).unwrap();
        // Credentials and metadata alike: the envelope's only plaintexts are
        // its own carrier fields.
        assert!(
            !window_contains(&bytes, b"AKIA_EXAMPLE"),
            "stored bytes leak the access key"
        );
        assert!(
            !window_contains(&bytes, b"secret"),
            "stored bytes leak the secret key"
        );
        assert!(
            !window_contains(&bytes, b"epoch-1"),
            "stored bytes leak snapshot metadata"
        );

        let decoded = CatalogSnapshot::decode(&bytes, &vault, &tenant, 1).unwrap();
        let cred = match &decoded.sources["s3-prod"].spec {
            SourceSpec::S3(config) => &config.cred,
            other => panic!("expected S3: {other:?}"),
        };
        assert_eq!(
            cred,
            &Credentials::Static {
                access_key_id: "AKIA_EXAMPLE".into(),
                secret_access_key: "secret".into(),
                session_token: None,
            }
        );
    }

    #[test]
    fn a_sealed_object_is_bound_to_its_tenant_and_version() {
        let vault = Vault::Static(StaticKey::new("test-key", &[0x2Au8; 32]).unwrap());
        let mut snapshot = CatalogSnapshot::genesis(1, "epoch-1");
        snapshot.sources.insert(
            "s3-prod".into(),
            SourceEntry {
                revision: "rev-1".into(),
                created_at: 10,
                updated_at: 20,
                spec: s3_spec("AKIA_EXAMPLE"),
            },
        );
        let bytes = snapshot
            .encode(&vault, &TenantId::new("acme").unwrap())
            .unwrap();

        // Replaying the object under another tenant's same version must not
        // open.
        let err = CatalogSnapshot::decode(&bytes, &vault, &TenantId::new("default").unwrap(), 1)
            .unwrap_err();
        assert!(
            matches!(err, RepoError::Corrupt { .. }),
            "cross-tenant replay must fail: {err}"
        );

        // Nor under the same tenant's other version.
        let err = CatalogSnapshot::decode(&bytes, &vault, &TenantId::new("acme").unwrap(), 2)
            .unwrap_err();
        assert!(
            matches!(err, RepoError::Corrupt { .. }),
            "cross-version replay must fail: {err}"
        );
    }

    fn window_contains(haystack: &[u8], needle: &[u8]) -> bool {
        haystack
            .windows(needle.len())
            .any(|window| window == needle)
    }
}
