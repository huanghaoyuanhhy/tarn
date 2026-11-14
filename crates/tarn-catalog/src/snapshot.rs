//! The catalog snapshot: one commit of one tenant's version chain.
//!
//! Every chain object is a complete snapshot of the tenant's entities. There
//! are no tombstones — a deleted entity is simply absent from newer
//! snapshots — and no per-entity objects. Each file is a checksum envelope:
//! the SHA-256 of the JSON body in hex, a newline, the JSON body. Any torn or
//! tampered file fails the checksum before decoding, loudly, and a body whose
//! embedded `version` disagrees with the key it was read under is rejected.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use tarn_core::mount::{MountPath, MountSpec};
use tarn_core::source::{Credentials, SourceName, SourceSpec};
use tarn_core::vault::Vault;

use crate::layout::TenantId;
use crate::repository::RepoError;

/// Snapshot envelope schema version. An unknown value must fail closed.
pub const SNAPSHOT_SCHEMA_VERSION: u32 = 2;

/// One entity's state inside a snapshot. Always active: deletion removes the
/// entry instead of marking it.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct EntityEntry<S> {
    pub revision: String,
    pub created_at: u64,
    pub updated_at: u64,
    pub spec: S,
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

/// One mount's state inside a snapshot: the same envelope as a Source plus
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
/// version object. Map keys are the raw entity names and mount paths — the
/// percent-encoding of the per-entity object keys has no reason to exist
/// inside a JSON document.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct CatalogSnapshot {
    pub schema_version: u32,
    /// The chain version this snapshot commits as. Must equal the version
    /// parsed from the object key it is read under.
    pub version: u64,
    /// Changes only when the entire catalog is deliberately reinitialized.
    pub epoch: String,
    pub sources: BTreeMap<String, EntityEntry<SourceSpec>>,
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

    /// Encode the snapshot for storage: seal Source static credentials, then
    /// prepend the body's SHA-256 to the JSON body.
    ///
    /// # Errors
    /// Returns [`RepoError::Encode`] when the snapshot cannot be serialized
    /// or a credential cannot be sealed.
    pub fn encode(&self, vault: &Vault, tenant: &TenantId) -> Result<Vec<u8>, RepoError> {
        let mut sealed = self.clone();
        for (name, entry) in &mut sealed.sources {
            let spec =
                seal_source_credentials(vault, &credentials_aad(tenant, name), entry.spec.clone())?;
            entry.spec = spec;
        }
        let json = serde_json::to_vec(&sealed)
            .map_err(|err| RepoError::Encode(format!("version {}: {err}", self.version)))?;
        let mut bytes = checksum_hex(&json).into_bytes();
        bytes.push(b'\n');
        bytes.extend_from_slice(&json);
        Ok(bytes)
    }

    /// Decode and fully validate one stored snapshot: checksum first, then
    /// structure, then the key-version binding, then entity keys, specs and
    /// credential unsealing. Every failure is a loud
    /// [`RepoError::Corrupt`] — a commit that does not parse must never be
    /// silently skipped.
    ///
    /// # Errors
    /// Returns [`RepoError::Corrupt`] for any checksum, shape, version or
    /// credential problem.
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
        let Some(split) = bytes.iter().position(|byte| *byte == b'\n') else {
            return Err(corrupt(
                "snapshot envelope is missing its checksum line".into(),
            ));
        };
        let (checksum, json) = (&bytes[..split], &bytes[split + 1..]);
        if checksum_hex(json).as_bytes() != checksum {
            return Err(corrupt("snapshot body does not match its checksum".into()));
        }
        let mut snapshot: Self = serde_json::from_slice(json)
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
        for (name, entry) in &mut snapshot.sources {
            if entry.revision.is_empty() {
                return Err(corrupt(format!("source {name:?} has an empty revision")));
            }
            SourceName::new(name)
                .map_err(|_| corrupt(format!("source key {name:?} is not a valid source name")))?;
            entry
                .spec
                .validate()
                .map_err(|err| corrupt(format!("stored source {name:?} is invalid: {err}")))?;
            let spec = unseal_source_credentials(
                vault,
                &credentials_aad(tenant, name),
                entry.spec.clone(),
            )
            .map_err(|err| match err {
                // Unsealing failures are corruption of this object, not of
                // the vault.
                RepoError::Corrupt { detail, .. } => corrupt(detail),
                other => other,
            })?;
            entry.spec = spec;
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

/// Whether the value is a canonical hyphenated lowercase UUID — the one
/// spelling index-plane keys and records share with entity revisions.
fn is_canonical_uuid(value: &str) -> bool {
    uuid::Uuid::parse_str(value).is_ok_and(|parsed| parsed.to_string() == value)
}

/// Rebuild the version object key from the tenant and version — for error
/// messages; `layout::version_key` is the authoritative builder.
fn version_key_name(tenant: &TenantId, version: u64) -> String {
    crate::layout::version_key(tenant, version)
        .unwrap_or_else(|| format!("tenants/{}/versions/<invalid:{version}>", tenant.as_str()))
}

/// Associated data binding a sealed credential blob to one tenant's one
/// Source, so a blob cannot be replayed under another tenant's same-named
/// Source — or anywhere else.
fn credentials_aad(tenant: &TenantId, name: &str) -> String {
    format!("tenant/{tenant}/source/{name}/cred")
}

fn checksum_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    let mut hex = String::with_capacity(64);
    for byte in digest {
        use std::fmt::Write as _;
        let _ = write!(hex, "{byte:02x}");
    }
    hex
}

fn seal_source_credentials(
    vault: &Vault,
    aad: &str,
    spec: SourceSpec,
) -> Result<SourceSpec, RepoError> {
    let SourceSpec::S3(mut config) = spec else {
        return Ok(spec);
    };
    let cred = std::mem::replace(&mut config.cred, Credentials::Anonymous);
    config.cred = match cred {
        cred @ Credentials::Static { .. } if vault.is_encrypting() => {
            let plaintext =
                serde_json::to_vec(&cred).map_err(|err| RepoError::Encode(format!("{err}")))?;
            let blob = vault.seal(&plaintext, aad)?;
            Credentials::Sealed { blob }
        }
        cred => cred,
    };
    Ok(SourceSpec::S3(config))
}

fn unseal_source_credentials(
    vault: &Vault,
    aad: &str,
    spec: SourceSpec,
) -> Result<SourceSpec, RepoError> {
    let SourceSpec::S3(mut config) = spec else {
        return Ok(spec);
    };
    let cred = std::mem::replace(&mut config.cred, Credentials::Anonymous);
    config.cred = match cred {
        Credentials::Sealed { blob } => {
            let plaintext = vault.unseal(&blob, aad).map_err(|err| RepoError::Corrupt {
                key: String::new(),
                detail: format!("sealed credentials do not unseal: {err}"),
            })?;
            serde_json::from_slice(&plaintext).map_err(|err| RepoError::Corrupt {
                key: String::new(),
                detail: format!("sealed credentials do not decode: {err}"),
            })?
        }
        cred => cred,
    };
    Ok(SourceSpec::S3(config))
}

#[cfg(test)]
mod tests {
    use super::*;
    use tarn_core::mount::{CachePolicy, DistanceMetric, TableFormat, VectorSchema};
    use tarn_core::source::S3ProviderConfig;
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
    fn the_genesis_body_is_exactly_this_json() {
        // Hand-derived golden: field order, map shapes, nothing else. Any
        // schema drift changes these bytes and must change this test.
        let bytes = CatalogSnapshot::genesis(1, "epoch-1")
            .encode(&Vault::Noop, &tenant())
            .unwrap();
        let (checksum, body) = bytes.split_at(65);
        assert_eq!(checksum[64], b'\n');
        assert_eq!(
            std::str::from_utf8(body).unwrap(),
            r#"{"schema_version":2,"version":1,"epoch":"epoch-1","sources":{},"mounts":{}}"#
        );
        assert_eq!(checksum.len(), 65);
        // The checksum line is 64 lowercase hex characters.
        assert!(checksum[..64].iter().all(u8::is_ascii_hexdigit));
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

        // A flipped byte in the body fails the checksum.
        let mut tampered = good.clone();
        let last = tampered.len() - 1;
        tampered[last] ^= 0x01;
        assert!(CatalogSnapshot::decode(&tampered, &Vault::Noop, &tenant, 1).is_err());

        // A truncated envelope has no complete checksum line.
        assert!(CatalogSnapshot::decode(&good[..40], &Vault::Noop, &tenant, 1).is_err());

        // A valid checksum around a body with an unknown field still fails:
        // the schema is closed.
        let mut foreign: CatalogSnapshot = CatalogSnapshot::genesis(1, "epoch-1");
        foreign.version = 2;
        let json = serde_json::to_vec(&foreign).unwrap();
        let mut hacked = serde_json::from_slice::<serde_json::Value>(&json).unwrap();
        hacked["surprise"] = serde_json::Value::Bool(true);
        let body = serde_json::to_vec(&hacked).unwrap();
        let mut envelope = checksum_hex(&body).into_bytes();
        envelope.push(b'\n');
        envelope.extend_from_slice(&body);
        let err = CatalogSnapshot::decode(&envelope, &Vault::Noop, &tenant, 2).unwrap_err();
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
    fn a_newer_schema_version_fails_closed() {
        let tenant = tenant();
        let mut hacked = serde_json::from_str::<serde_json::Value>(
            r#"{"schema_version":1,"version":1,"epoch":"e","sources":{},"mounts":{}}"#,
        )
        .unwrap();
        hacked["schema_version"] = serde_json::Value::from(99);
        let body = serde_json::to_vec(&hacked).unwrap();
        let mut envelope = checksum_hex(&body).into_bytes();
        envelope.push(b'\n');
        envelope.extend_from_slice(&body);
        let err = CatalogSnapshot::decode(&envelope, &Vault::Noop, &tenant, 1).unwrap_err();
        assert!(matches!(err, RepoError::Corrupt { .. }), "{err}");
    }

    #[test]
    fn sealed_credentials_never_touch_the_stored_bytes() {
        let tenant = tenant();
        let vault = Vault::Static(StaticKey::new("test-key", &[0x2Au8; 32]).unwrap());
        let mut snapshot = CatalogSnapshot::genesis(1, "epoch-1");
        snapshot.sources.insert(
            "s3-prod".into(),
            EntityEntry {
                revision: "rev-1".into(),
                created_at: 10,
                updated_at: 20,
                spec: s3_spec("AKIA_EXAMPLE"),
            },
        );

        let bytes = snapshot.encode(&vault, &tenant).unwrap();
        assert!(
            !window_contains(&bytes, b"AKIA_EXAMPLE"),
            "stored bytes leak the access key"
        );
        assert!(
            !window_contains(&bytes, b"secret"),
            "stored bytes leak the secret key"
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
    fn a_sealed_blob_is_bound_to_its_tenant_and_source() {
        let vault = Vault::Static(StaticKey::new("test-key", &[0x2Au8; 32]).unwrap());
        let mut snapshot = CatalogSnapshot::genesis(1, "epoch-1");
        snapshot.sources.insert(
            "s3-prod".into(),
            EntityEntry {
                revision: "rev-1".into(),
                created_at: 10,
                updated_at: 20,
                spec: s3_spec("AKIA_EXAMPLE"),
            },
        );
        let bytes = snapshot
            .encode(&vault, &TenantId::new("acme").unwrap())
            .unwrap();

        // Replaying the blob under another tenant's same-named source must
        // not unseal.
        let err = CatalogSnapshot::decode(&bytes, &vault, &TenantId::new("default").unwrap(), 1)
            .unwrap_err();
        assert!(
            matches!(err, RepoError::Corrupt { .. }),
            "cross-tenant replay must fail: {err}"
        );
    }

    fn window_contains(haystack: &[u8], needle: &[u8]) -> bool {
        haystack
            .windows(needle.len())
            .any(|window| window == needle)
    }
}
