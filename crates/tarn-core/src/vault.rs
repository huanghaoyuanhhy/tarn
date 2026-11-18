//! Envelope encryption for catalog snapshot objects.
//!
//! The unit of protection is the whole snapshot body, not individual fields:
//! the catalog serializes a snapshot to JSON and hands the value to the
//! vault, which wraps it in a versioned JSON envelope. A leaked bucket, a
//! backup or a support dump therefore exposes no catalog content at all —
//! metadata and credentials alike — and every future field is covered
//! without a per-field sealing step.
//!
//! The envelope is plain JSON, [`SealedObject`]: a `provider` tag (`none`
//! for plaintext, `static` for a locally configured AES-256-GCM key), an
//! envelope version, a key id slot (a future KMS provider hangs its
//! wrapped-DEK metadata off the same shape) and a SHA-256 checksum of the
//! payload, so a torn write is detected without needing the key. Sealed
//! payloads additionally bind the snapshot's own object key — tenant and
//! chain version — as AES-GCM associated data, so an object cannot be
//! replayed under another tenant or another version.
//!
//! Providers are a small closed set known at compile time, so this is a
//! plain enum rather than a trait object. Both current providers are
//! synchronous; when a KMS provider lands (network I/O), the two methods
//! become `async` — a mechanical change confined to the catalog repository.

use aes_gcm::aead::{Aead, AeadCore, OsRng, Payload};
use aes_gcm::{Aes256Gcm, KeyInit, Nonce};
use base64::Engine as _;
use base64::engine::general_purpose::{STANDARD as BASE64_STANDARD, URL_SAFE_NO_PAD};
use serde::{Deserialize, Serialize};
use serde_json::Value as Json;
use sha2::{Digest, Sha256};
use std::fmt::Write as _;

/// Schema version of the stored [`SealedObject`] envelope. An unknown value
/// must fail closed.
pub const ENVELOPE_VERSION: u32 = 1;

const CIPHER_AES_256_GCM: &str = "aes-256-gcm";
const KEY_LEN: usize = 32;
const NONCE_LEN: usize = 12;

#[derive(Clone, Debug, Eq, thiserror::Error, PartialEq)]
pub enum VaultError {
    #[error("snapshot body does not serialize: {0}")]
    Encode(String),
    #[error("sealed object is malformed: {0}")]
    Malformed(String),
    #[error("sealed object was produced by the `{0}` provider, which is not the configured vault")]
    ProviderMismatch(String),
    #[error(
        "sealed object uses key `{found}` but the configured key is `{expected}`; \
         key rotation is not supported yet"
    )]
    KeyMismatch { expected: String, found: String },
    #[error("vault key material must be {KEY_LEN} bytes, got {0}")]
    KeyLength(usize),
    #[error("invalid vault key id `{0}`: use 1-64 ASCII letters, digits, '.', '_' or '-'")]
    KeyId(String),
    #[error(
        "sealed object failed authentication: wrong key, wrong associated data or tampered ciphertext"
    )]
    Crypto,
}

/// A 256-bit key under which snapshot bodies are sealed locally. The key
/// material never leaves the process; only [`StaticKey::key_id`] is ever
/// logged or embedded in envelopes.
#[derive(Clone, Eq, PartialEq)]
pub struct StaticKey {
    key_id: String,
    key: [u8; KEY_LEN],
}

impl StaticKey {
    /// Build a key from raw material.
    ///
    /// # Errors
    /// Returns [`VaultError`] for an invalid key id or a material that is not
    /// exactly 32 bytes.
    pub fn new(key_id: impl Into<String>, material: &[u8]) -> Result<Self, VaultError> {
        let key_id = key_id.into();
        validate_key_id(&key_id)?;
        let key: [u8; KEY_LEN] = material
            .try_into()
            .map_err(|_| VaultError::KeyLength(material.len()))?;
        Ok(Self { key_id, key })
    }

    /// Build a key from base64 material; standard (padded) and URL-safe
    /// (unpadded) alphabets are both accepted.
    ///
    /// # Errors
    /// Returns [`VaultError`] for an invalid key id or undecodable material.
    pub fn from_base64(key_id: impl Into<String>, material: &str) -> Result<Self, VaultError> {
        let decoded = BASE64_STANDARD
            .decode(material)
            .or_else(|_| URL_SAFE_NO_PAD.decode(material))
            .map_err(|_| VaultError::Malformed("key material is not valid base64".into()))?;
        Self::new(key_id, &decoded)
    }

    #[must_use]
    pub fn key_id(&self) -> &str {
        &self.key_id
    }

    fn cipher(&self) -> Aes256Gcm {
        Aes256Gcm::new_from_slice(&self.key).expect("key length is enforced at construction")
    }
}

impl std::fmt::Debug for StaticKey {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("StaticKey")
            .field("key_id", &self.key_id)
            .finish_non_exhaustive()
    }
}

/// The stored form of one snapshot body: a versioned JSON envelope whose
/// `provider` tag selects the carrier. Both carriers carry the same SHA-256
/// checksum over the exact payload bytes, so corruption is detected before
/// any key is involved.
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(tag = "provider", rename_all = "snake_case", deny_unknown_fields)]
pub enum SealedObject {
    /// [`Vault::Noop`] carrier: the snapshot JSON nested verbatim, still
    /// human-readable and `jq`-inspectable.
    None {
        enc_version: u32,
        checksum: String,
        body: Json,
    },
    /// [`Vault::Static`] carrier: AES-256-GCM over the serialized body, the
    /// authentication tag included in `body`; `nonce` and `body` are base64
    /// (URL-safe, unpadded), `checksum` is hex over the raw ciphertext.
    Static {
        enc_version: u32,
        key_id: String,
        cipher: String,
        nonce: String,
        checksum: String,
        body: String,
    },
}

/// Credentials vault: seals catalog snapshot bodies before they reach the
/// store and opens them again on read.
#[derive(Clone, Debug)]
pub enum Vault {
    /// Store snapshot bodies as plain JSON under the `none` provider. The
    /// development default.
    Noop,
    /// Seal snapshot bodies locally under a fixed 256-bit key (`static`
    /// provider).
    Static(StaticKey),
}

impl Vault {
    /// Whether this provider encrypts anything.
    #[must_use]
    pub fn is_encrypting(&self) -> bool {
        matches!(self, Self::Static(_))
    }

    /// Wrap a snapshot body in the object envelope. `aad` binds a sealed
    /// payload to the object it belongs to — the snapshot's own storage key;
    /// under [`Vault::Noop`] it is unused.
    ///
    /// # Errors
    /// Returns [`VaultError::Encode`] when the body cannot be serialized and
    /// [`VaultError::Crypto`] on cipher failure.
    pub fn seal_object(&self, body: Json, aad: &str) -> Result<SealedObject, VaultError> {
        match self {
            Self::Noop => {
                let payload = serialize_body(&body)?;
                let checksum = checksum_hex(&payload);
                Ok(SealedObject::None {
                    enc_version: ENVELOPE_VERSION,
                    checksum,
                    body,
                })
            }
            Self::Static(key) => {
                let payload = serialize_body(&body)?;
                let nonce = Aes256Gcm::generate_nonce(&mut OsRng);
                let ciphertext = key
                    .cipher()
                    .encrypt(
                        &nonce,
                        Payload {
                            msg: &payload,
                            aad: aad.as_bytes(),
                        },
                    )
                    .map_err(|_| VaultError::Crypto)?;
                // The checksum always covers the stored `body` bytes — the
                // ciphertext here — so corruption is detected without any
                // key, symmetrically with the `none` carrier.
                let checksum = checksum_hex(&ciphertext);
                Ok(SealedObject::Static {
                    enc_version: ENVELOPE_VERSION,
                    key_id: key.key_id().to_owned(),
                    cipher: CIPHER_AES_256_GCM.into(),
                    nonce: URL_SAFE_NO_PAD.encode(nonce),
                    checksum,
                    body: URL_SAFE_NO_PAD.encode(ciphertext),
                })
            }
        }
    }

    /// Reverse of [`Vault::seal_object`]: verify the envelope's shape,
    /// checksum and provider against this vault, then return the body.
    ///
    /// # Errors
    /// Returns [`VaultError::Malformed`] for an unknown envelope version,
    /// unsupported cipher or bad encoding/checksum, [`VaultError::ProviderMismatch`]
    /// when the object was written by another provider,
    /// [`VaultError::KeyMismatch`] when it was written under another key id,
    /// and [`VaultError::Crypto`] when authentication fails.
    pub fn unseal_object(&self, sealed: &SealedObject, aad: &str) -> Result<Json, VaultError> {
        let payload = match sealed {
            SealedObject::None {
                enc_version,
                checksum,
                body,
            } => {
                expect_enc_version(*enc_version)?;
                if !matches!(self, Self::Noop) {
                    return Err(VaultError::ProviderMismatch("none".into()));
                }
                let payload = serialize_body(body)?;
                expect_checksum(checksum, &payload)?;
                payload
            }
            SealedObject::Static {
                enc_version,
                key_id,
                cipher,
                nonce,
                checksum,
                body,
            } => {
                expect_enc_version(*enc_version)?;
                let Self::Static(key) = self else {
                    return Err(VaultError::ProviderMismatch("static".into()));
                };
                if cipher != CIPHER_AES_256_GCM {
                    return Err(VaultError::Malformed(format!(
                        "unsupported cipher {cipher}"
                    )));
                }
                let ciphertext = URL_SAFE_NO_PAD
                    .decode(body)
                    .map_err(|_| VaultError::Malformed("body is not valid base64".into()))?;
                expect_checksum(checksum, &ciphertext)?;
                let nonce_bytes = URL_SAFE_NO_PAD
                    .decode(nonce)
                    .map_err(|_| VaultError::Malformed("nonce is not valid base64".into()))?;
                let nonce_bytes: [u8; NONCE_LEN] =
                    nonce_bytes.try_into().map_err(|bytes: Vec<u8>| {
                        VaultError::Malformed(format!(
                            "nonce is {} bytes, expected {NONCE_LEN}",
                            bytes.len()
                        ))
                    })?;
                if key.key_id() != key_id {
                    return Err(VaultError::KeyMismatch {
                        expected: key.key_id().to_owned(),
                        found: key_id.clone(),
                    });
                }
                key.cipher()
                    .decrypt(
                        Nonce::from_slice(&nonce_bytes),
                        Payload {
                            msg: &ciphertext,
                            aad: aad.as_bytes(),
                        },
                    )
                    .map_err(|_| VaultError::Crypto)?
            }
        };
        serde_json::from_slice(&payload)
            .map_err(|err| VaultError::Malformed(format!("unsealed body is not valid JSON: {err}")))
    }
}

fn expect_enc_version(found: u32) -> Result<(), VaultError> {
    if found == ENVELOPE_VERSION {
        Ok(())
    } else {
        Err(VaultError::Malformed(format!(
            "unsupported envelope version {found}"
        )))
    }
}

fn expect_checksum(checksum: &str, payload: &[u8]) -> Result<(), VaultError> {
    if checksum == checksum_hex(payload) {
        Ok(())
    } else {
        Err(VaultError::Malformed(
            "payload does not match its checksum".into(),
        ))
    }
}

fn serialize_body(body: &Json) -> Result<Vec<u8>, VaultError> {
    serde_json::to_vec(body).map_err(|err| VaultError::Encode(err.to_string()))
}

fn checksum_hex(payload: &[u8]) -> String {
    let digest = Sha256::digest(payload);
    let mut hex = String::with_capacity(64);
    for byte in digest {
        let _ = write!(hex, "{byte:02x}");
    }
    hex
}

fn validate_key_id(key_id: &str) -> Result<(), VaultError> {
    let ok = !key_id.is_empty()
        && key_id.len() <= 64
        && key_id
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'.' | b'_' | b'-'));
    if ok {
        Ok(())
    } else {
        Err(VaultError::KeyId(key_id.into()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn static_vault() -> Vault {
        Vault::Static(StaticKey::new("k1", &[7u8; KEY_LEN]).unwrap())
    }

    fn snapshot_body() -> Json {
        serde_json::json!({"epoch": "epoch-1", "sources": {}})
    }

    #[test]
    fn a_none_envelope_is_exactly_this_json() {
        // Hand-derived golden: provider tag, envelope fields in order, the
        // body nested verbatim, nothing else. Any shape drift changes these
        // bytes and must change this test.
        let envelope = Vault::Noop
            .seal_object(snapshot_body(), "tenant/acme")
            .unwrap();
        let body_text = serde_json::to_string(&snapshot_body()).unwrap();
        let digest = Sha256::digest(body_text.as_bytes());
        let mut checksum = String::with_capacity(64);
        for byte in digest {
            let _ = write!(checksum, "{byte:02x}");
        }
        let expected = format!(
            r#"{{"provider":"none","enc_version":1,"checksum":"{checksum}","body":{body_text}}}"#
        );
        assert_eq!(serde_json::to_string(&envelope).unwrap(), expected);
    }

    #[test]
    fn a_static_envelope_hides_the_body_and_round_trips() {
        let vault = static_vault();
        let body = serde_json::json!({"epoch": "s3cret-epoch"});
        let envelope = vault.seal_object(body.clone(), "tenant/acme").unwrap();
        let text = serde_json::to_string(&envelope).unwrap();
        assert!(!text.contains("s3cret-epoch"), "{text}");
        let SealedObject::Static {
            key_id,
            cipher,
            nonce,
            checksum,
            ..
        } = &envelope
        else {
            panic!("expected the static carrier: {envelope:?}");
        };
        assert_eq!(key_id, "k1");
        assert_eq!(cipher, "aes-256-gcm");
        assert_eq!(checksum.len(), 64);
        assert_eq!(
            URL_SAFE_NO_PAD.decode(nonce).unwrap().len(),
            NONCE_LEN,
            "{text}"
        );
        assert_eq!(vault.unseal_object(&envelope, "tenant/acme").unwrap(), body);
    }

    #[test]
    fn aad_and_key_material_bind_the_envelope() {
        let vault = static_vault();
        let envelope = vault.seal_object(snapshot_body(), "tenant/acme").unwrap();
        assert_eq!(
            vault.unseal_object(&envelope, "tenant/other"),
            Err(VaultError::Crypto)
        );
        let other_material = Vault::Static(StaticKey::new("k1", &[8u8; KEY_LEN]).unwrap());
        assert_eq!(
            other_material.unseal_object(&envelope, "tenant/acme"),
            Err(VaultError::Crypto)
        );
        let other_id = Vault::Static(StaticKey::new("k2", &[7u8; KEY_LEN]).unwrap());
        assert_eq!(
            other_id.unseal_object(&envelope, "tenant/acme"),
            Err(VaultError::KeyMismatch {
                expected: "k2".into(),
                found: "k1".into(),
            })
        );
    }

    #[test]
    fn tampering_is_rejected_at_each_layer() {
        let vault = static_vault();
        let envelope = vault.seal_object(snapshot_body(), "aad").unwrap();
        let SealedObject::Static {
            nonce,
            checksum,
            body,
            ..
        } = envelope
        else {
            unreachable!()
        };
        let rebuild = |nonce: &str, checksum: String, body: String| SealedObject::Static {
            enc_version: ENVELOPE_VERSION,
            key_id: "k1".into(),
            cipher: CIPHER_AES_256_GCM.into(),
            nonce: nonce.to_owned(),
            checksum,
            body,
        };

        // A flipped ciphertext byte trips the checksum first: corruption is
        // detected without involving any key.
        let mut flipped = URL_SAFE_NO_PAD.decode(&body).unwrap();
        let last = flipped.len() - 1;
        flipped[last] ^= 0x01;
        let flipped_body = URL_SAFE_NO_PAD.encode(&flipped);
        let stale_over_flipped = rebuild(&nonce, checksum.clone(), flipped_body.clone());
        assert!(matches!(
            vault.unseal_object(&stale_over_flipped, "aad"),
            Err(VaultError::Malformed(detail)) if detail.contains("checksum"),
        ));

        // The same flip with a corrected checksum reaches the AEAD tag.
        let forged = rebuild(&nonce, checksum_hex(&flipped), flipped_body);
        assert_eq!(vault.unseal_object(&forged, "aad"), Err(VaultError::Crypto));

        // A stale checksum alone is malformed.
        let stale_checksum = SealedObject::None {
            enc_version: ENVELOPE_VERSION,
            checksum: "00".repeat(64),
            body: snapshot_body(),
        };
        assert!(matches!(
            Vault::Noop.unseal_object(&stale_checksum, "aad"),
            Err(VaultError::Malformed(detail)) if detail.contains("checksum"),
        ));

        // Bad envelope versions fail closed.
        let newer = SealedObject::None {
            enc_version: ENVELOPE_VERSION + 1,
            checksum: checksum_hex(&serde_json::to_vec(&snapshot_body()).unwrap()),
            body: snapshot_body(),
        };
        assert!(matches!(
            Vault::Noop.unseal_object(&newer, "aad"),
            Err(VaultError::Malformed(detail)) if detail.contains("envelope version"),
        ));

        // Unsupported ciphers and broken base64 are malformed, not crypto.
        let carrier =
            |nonce: &str, cipher: &str, checksum: String, body: String| SealedObject::Static {
                enc_version: ENVELOPE_VERSION,
                key_id: "k1".into(),
                cipher: cipher.to_owned(),
                nonce: nonce.to_owned(),
                checksum,
                body,
            };
        let bad_cipher = carrier(&nonce, "aes-128-gcm", checksum.clone(), body.clone());
        assert!(matches!(
            vault.unseal_object(&bad_cipher, "aad"),
            Err(VaultError::Malformed(detail)) if detail.contains("cipher"),
        ));
        let short_nonce = carrier(
            &URL_SAFE_NO_PAD.encode([0u8; NONCE_LEN - 1]),
            CIPHER_AES_256_GCM,
            checksum.clone(),
            body.clone(),
        );
        assert!(matches!(
            vault.unseal_object(&short_nonce, "aad"),
            Err(VaultError::Malformed(detail)) if detail.contains("nonce"),
        ));
        let bad_body = carrier(&nonce, CIPHER_AES_256_GCM, checksum, "!!!".into());
        assert!(matches!(
            vault.unseal_object(&bad_body, "aad"),
            Err(VaultError::Malformed(detail)) if detail.contains("base64"),
        ));
    }

    #[test]
    fn the_envelope_schema_is_closed() {
        // Unknown fields and unknown providers must fail the parse, not leak
        // through as ignored data.
        assert!(
            serde_json::from_str::<SealedObject>(
                r#"{"provider":"none","enc_version":1,"checksum":"c","body":{},"extra":1}"#
            )
            .is_err()
        );
        assert!(
            serde_json::from_str::<SealedObject>(
                r#"{"provider":"kms","enc_version":1,"wrapped_dek":"x","body":"x"}"#
            )
            .is_err()
        );
    }

    #[test]
    fn the_provider_must_match_the_configured_vault() {
        let none = Vault::Noop.seal_object(snapshot_body(), "aad").unwrap();
        assert_eq!(
            static_vault().unseal_object(&none, "aad"),
            Err(VaultError::ProviderMismatch("none".into()))
        );
        let sealed = static_vault().seal_object(snapshot_body(), "aad").unwrap();
        assert_eq!(
            Vault::Noop.unseal_object(&sealed, "aad"),
            Err(VaultError::ProviderMismatch("static".into()))
        );
    }

    #[test]
    fn none_envelopes_are_deterministic_and_static_ones_are_not() {
        let none_a = Vault::Noop.seal_object(snapshot_body(), "aad").unwrap();
        let none_b = Vault::Noop.seal_object(snapshot_body(), "aad").unwrap();
        assert_eq!(none_a, none_b);
        let sealed_a = static_vault().seal_object(snapshot_body(), "aad").unwrap();
        let sealed_b = static_vault().seal_object(snapshot_body(), "aad").unwrap();
        assert_ne!(sealed_a, sealed_b);
    }

    #[test]
    fn noop_vault_round_trips_verbatim() {
        let body = snapshot_body();
        let envelope = Vault::Noop.seal_object(body.clone(), "aad").unwrap();
        assert_eq!(
            envelope,
            SealedObject::None {
                enc_version: ENVELOPE_VERSION,
                checksum: checksum_hex(&serde_json::to_vec(&body).unwrap()),
                body: body.clone(),
            }
        );
        assert_eq!(Vault::Noop.unseal_object(&envelope, "aad").unwrap(), body);
    }

    #[test]
    fn key_construction_is_validated() {
        assert!(StaticKey::new("k-1._", &[0u8; KEY_LEN]).is_ok());
        assert_eq!(
            StaticKey::new("k:1", &[0u8; KEY_LEN]),
            Err(VaultError::KeyId("k:1".into()))
        );
        // The id length boundary: 64 ASCII bytes pass, 65 do not, and the
        // empty id is rejected like any other invalid shape.
        let boundary = "a".repeat(64);
        assert!(StaticKey::new(&boundary, &[0u8; KEY_LEN]).is_ok());
        let over = "a".repeat(65);
        assert_eq!(
            StaticKey::new(&over, &[0u8; KEY_LEN]),
            Err(VaultError::KeyId(over))
        );
        assert_eq!(
            StaticKey::new("", &[0u8; KEY_LEN]),
            Err(VaultError::KeyId(String::new()))
        );
        assert_eq!(
            StaticKey::new("k1", &[0u8; 31]),
            Err(VaultError::KeyLength(31))
        );
        assert!(StaticKey::from_base64("k1", &BASE64_STANDARD.encode([9u8; KEY_LEN])).is_ok());
        assert!(matches!(
            StaticKey::from_base64("k1", "!!!"),
            Err(VaultError::Malformed(_))
        ));
    }

    #[test]
    fn debug_output_hides_key_material() {
        let material = BASE64_STANDARD.encode([7u8; KEY_LEN]);
        let debug = format!("{:?}", static_vault());
        assert!(debug.contains("k1"), "{debug}");
        assert!(!debug.contains(&material), "{debug}");
        // A derived Debug over the raw bytes would leak the material in its
        // decimal ([7, 7, ...]) or hex (0707...) renderings; neither may
        // appear even when the base64 form does not.
        assert!(!debug.contains("7, 7"), "{debug}");
        assert!(!debug.contains("[7"), "{debug}");
        assert!(!debug.contains("070707"), "{debug}");
    }
}
