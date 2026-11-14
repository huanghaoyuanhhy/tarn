//! Application-layer encryption for the secrets a Source carries.
//!
//! The vault seals a Source's static credentials before its record is written
//! to the catalog store and unseals them after decoding, so the metadata
//! storage alone — a leaked bucket, a backup, a support dump — never exposes
//! a secret. The ciphertext is self-describing,
//! `tarnenc:v1:<provider>:<key_id>:<blob>`, so further providers (KMS) slot in
//! without a storage migration, and every blob binds its Source identity as
//! AES-GCM associated data so it cannot be replayed under another record.
//!
//! Providers are a small closed set known at compile time, so this is a plain
//! enum rather than a trait object. Both current providers are synchronous;
//! when a KMS provider lands (network I/O), the two methods become `async` —
//! a mechanical change confined to the catalog repository.

use aes_gcm::aead::{Aead, AeadCore, OsRng, Payload};
use aes_gcm::{Aes256Gcm, KeyInit, Nonce};
use base64::Engine as _;
use base64::engine::general_purpose::{STANDARD as BASE64_STANDARD, URL_SAFE_NO_PAD};

/// Prefix of every sealed blob: `tarnenc:v1:<provider>:<key_id>:<blob>`.
pub const SEALED_PREFIX: &str = "tarnenc:";

const FORMAT_VERSION: &str = "v1";
const PROVIDER_STATIC: &str = "static";
const KEY_LEN: usize = 32;
const NONCE_LEN: usize = 12;
const TAG_LEN: usize = 16;

#[derive(Clone, Debug, Eq, thiserror::Error, PartialEq)]
pub enum VaultError {
    #[error("sealed credentials need a vault provider; none is configured")]
    NotConfigured,
    #[error("sealed blob is malformed: {0}")]
    Malformed(String),
    #[error("sealed blob was produced by the `{0}` provider, which is not configured")]
    ProviderMismatch(String),
    #[error(
        "sealed blob uses key `{found}` but the configured key is `{expected}`; \
         key rotation is not supported yet"
    )]
    KeyMismatch { expected: String, found: String },
    #[error("vault key material must be {KEY_LEN} bytes, got {0}")]
    KeyLength(usize),
    #[error("invalid vault key id `{0}`: use 1-64 ASCII letters, digits, '.', '_' or '-'")]
    KeyId(String),
    #[error("sealed blob failed authentication: wrong key or tampered ciphertext")]
    Crypto,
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

/// A 256-bit key under which static credentials are sealed locally. The key
/// material never leaves the process; only [`StaticKey::key_id`] is ever
/// logged or embedded in blobs.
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

    fn seal(&self, plaintext: &[u8], aad: &str) -> Result<String, VaultError> {
        let nonce = Aes256Gcm::generate_nonce(&mut OsRng);
        let ciphertext = self
            .cipher()
            .encrypt(
                &nonce,
                Payload {
                    msg: plaintext,
                    aad: aad.as_bytes(),
                },
            )
            .map_err(|_| VaultError::Crypto)?;
        let mut blob = Vec::with_capacity(NONCE_LEN + ciphertext.len());
        blob.extend_from_slice(nonce.as_slice());
        blob.extend_from_slice(&ciphertext);
        let key_id = &self.key_id;
        let encoded = URL_SAFE_NO_PAD.encode(blob);
        Ok(format!(
            "{SEALED_PREFIX}{FORMAT_VERSION}:{PROVIDER_STATIC}:{key_id}:{encoded}"
        ))
    }

    fn unseal(&self, sealed: &str, aad: &str) -> Result<Vec<u8>, VaultError> {
        let parts: Vec<&str> = sealed.splitn(5, ':').collect();
        if parts.len() != 5 {
            return Err(VaultError::Malformed(
                "expected tarnenc:v1:<provider>:<key_id>:<blob>".into(),
            ));
        }
        if parts[0].trim_end_matches(':') != SEALED_PREFIX.trim_end_matches(':') {
            return Err(VaultError::Malformed("missing tarnenc prefix".into()));
        }
        if parts[1] != FORMAT_VERSION {
            return Err(VaultError::Malformed(format!(
                "unsupported format version {}",
                parts[1]
            )));
        }
        if parts[2] != PROVIDER_STATIC {
            return Err(VaultError::ProviderMismatch(parts[2].into()));
        }
        if parts[3] != self.key_id {
            return Err(VaultError::KeyMismatch {
                expected: self.key_id.clone(),
                found: parts[3].into(),
            });
        }
        let blob = URL_SAFE_NO_PAD
            .decode(parts[4])
            .map_err(|_| VaultError::Malformed("blob is not valid base64".into()))?;
        if blob.len() < NONCE_LEN + TAG_LEN {
            return Err(VaultError::Malformed(
                "blob is too short for a nonce and tag".into(),
            ));
        }
        let (nonce, ciphertext) = blob.split_at(NONCE_LEN);
        self.cipher()
            .decrypt(
                Nonce::from_slice(nonce),
                Payload {
                    msg: ciphertext,
                    aad: aad.as_bytes(),
                },
            )
            .map_err(|_| VaultError::Crypto)
    }
}

impl std::fmt::Debug for StaticKey {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("StaticKey")
            .field("key_id", &self.key_id)
            .finish_non_exhaustive()
    }
}

/// Credentials vault: seals Source secrets before they reach the catalog
/// store and unseals them on read.
#[derive(Clone, Debug)]
pub enum Vault {
    /// Store credentials as plain JSON. The development default; records
    /// written this way stay readable when a vault is configured later.
    Noop,
    /// Seal static credentials locally under a fixed 256-bit key.
    Static(StaticKey),
}

impl Vault {
    /// Whether this provider encrypts anything. Only an encrypting vault
    /// replaces static credentials with sealed blobs.
    #[must_use]
    pub fn is_encrypting(&self) -> bool {
        matches!(self, Self::Static(_))
    }

    /// Seal `plaintext` into a self-describing blob; `aad` binds the blob to
    /// the record it belongs to.
    ///
    /// # Errors
    /// Returns [`VaultError::NotConfigured`] on [`Vault::Noop`] (sealing is
    /// never attempted without an encrypting provider) and
    /// [`VaultError::Crypto`] on cipher failure.
    pub fn seal(&self, plaintext: &[u8], aad: &str) -> Result<String, VaultError> {
        match self {
            Self::Noop => Err(VaultError::NotConfigured),
            Self::Static(key) => key.seal(plaintext, aad),
        }
    }

    /// Reverse of [`Vault::seal`].
    ///
    /// # Errors
    /// Returns [`VaultError::NotConfigured`] when the blob was sealed but no
    /// vault provider is configured, plus `Malformed`, `ProviderMismatch`,
    /// `KeyMismatch` and `Crypto` as the blob dictates.
    pub fn unseal(&self, sealed: &str, aad: &str) -> Result<Vec<u8>, VaultError> {
        match self {
            Self::Noop => Err(VaultError::NotConfigured),
            Self::Static(key) => key.unseal(sealed, aad),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn static_vault() -> Vault {
        Vault::Static(StaticKey::new("k1", &[7u8; KEY_LEN]).unwrap())
    }

    #[test]
    fn seal_round_trips_with_bound_aad() {
        let vault = static_vault();
        let blob = vault.seal(b"super secret", "source/prod/cred").unwrap();
        assert!(blob.starts_with("tarnenc:v1:static:k1:"), "{blob}");
        assert!(!blob.contains("secret"), "{blob}");
        assert_eq!(
            vault.unseal(&blob, "source/prod/cred").unwrap(),
            b"super secret"
        );
    }

    #[test]
    fn aad_and_key_material_bind_the_blob() {
        let vault = static_vault();
        let blob = vault.seal(b"super secret", "source/prod/cred").unwrap();
        assert_eq!(
            vault.unseal(&blob, "source/other/cred"),
            Err(VaultError::Crypto)
        );
        let other_material = Vault::Static(StaticKey::new("k1", &[8u8; KEY_LEN]).unwrap());
        assert_eq!(
            other_material.unseal(&blob, "source/prod/cred"),
            Err(VaultError::Crypto)
        );
        let other_id = Vault::Static(StaticKey::new("k2", &[7u8; KEY_LEN]).unwrap());
        assert_eq!(
            other_id.unseal(&blob, "source/prod/cred"),
            Err(VaultError::KeyMismatch {
                expected: "k2".into(),
                found: "k1".into(),
            })
        );
    }

    #[test]
    fn tampered_ciphertexts_fail_authentication() {
        let vault = static_vault();
        let blob = vault.seal(b"super secret", "aad").unwrap();
        let (prefix, encoded) = blob.rsplit_once(':').unwrap();
        let mut decoded = URL_SAFE_NO_PAD.decode(encoded).unwrap();
        let last = decoded.len() - 1;
        decoded[last] ^= 0x01;
        let tampered = format!("{prefix}:{}", URL_SAFE_NO_PAD.encode(decoded));
        assert_eq!(vault.unseal(&tampered, "aad"), Err(VaultError::Crypto));
    }

    #[test]
    fn blobs_from_other_providers_or_versions_are_rejected() {
        let vault = static_vault();
        assert_eq!(
            vault.unseal("tarnenc:v1:kms:arn:aws:kms:blob", "aad"),
            Err(VaultError::ProviderMismatch("kms".into()))
        );
        assert!(matches!(
            vault.unseal("tarnenc:v2:static:k1:blob", "aad"),
            Err(VaultError::Malformed(_))
        ));
        assert!(matches!(
            vault.unseal("plaintext", "aad"),
            Err(VaultError::Malformed(_))
        ));
    }

    #[test]
    fn noop_vault_refuses_both_directions() {
        assert_eq!(
            Vault::Noop.seal(b"x", "aad"),
            Err(VaultError::NotConfigured)
        );
        assert_eq!(
            Vault::Noop.unseal("tarnenc:v1:static:k1:blob", "aad"),
            Err(VaultError::NotConfigured)
        );
    }

    #[test]
    fn nonces_are_random_so_identical_plaintexts_seal_differently() {
        let vault = static_vault();
        assert_ne!(
            vault.seal(b"x", "aad").unwrap(),
            vault.seal(b"x", "aad").unwrap()
        );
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
