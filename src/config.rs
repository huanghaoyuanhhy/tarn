//! Startup configuration.
//!
//! The `storage` section describes Tarn's own object storage, shared by both
//! planes: every tenant's subtree under `_tarn/v1/tenants/<tenant>/` holds
//! the catalog's version chain (`catalog/versions/`), the index plane's
//! published objects (`indexes/`) and the build workspace (`staging/`). Its
//! shape mirrors the Source API request body (`PUT /v1/sources/{source_name}`)
//! from the design document, so the same storage can later be registered as a
//! Source verbatim. The `vault` section uses the same provider-tagged shape
//! and controls how catalog snapshot bodies are sealed at rest.

use std::path::{Path, PathBuf};

use tokio::fs;

use serde::Deserialize;
use tarn_catalog::repository::DEFAULT_CATALOG_CACHE_TTL;
use tarn_core::source::SourceSpec;
use tarn_core::vault::{StaticKey, Vault};
use tarn_storage::cache::{CacheEngine, CacheLayout, IndexCacheConfig};

/// Top-level startup configuration.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Config {
    /// HTTP listener settings.
    #[serde(default)]
    pub server: ServerConfig,
    /// Tarn's own object storage, shared by both planes: every tenant's
    /// subtree under `_tarn/v1/tenants/<tenant>/`.
    pub storage: SourceSpec,
    /// Control-plane catalog read caching settings.
    #[serde(default)]
    pub catalog: CatalogConfig,
    /// Credentials vault sealing catalog snapshot bodies at rest. Defaults
    /// to [`VaultConfig::Noop`] — the same envelope with the body in plain
    /// JSON — when the section is absent.
    #[serde(default)]
    pub vault: VaultConfig,
    /// Index-plane settings; currently only the read-through cache.
    #[serde(default)]
    pub index: IndexConfig,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ServerConfig {
    /// Socket address the HTTP service binds to.
    #[serde(default = "default_bind")]
    pub bind: String,
}

impl Default for ServerConfig {
    fn default() -> Self {
        Self {
            bind: default_bind(),
        }
    }
}

fn default_bind() -> String {
    "127.0.0.1:8080".into()
}

/// Control-plane catalog read caching settings.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CatalogConfig {
    /// How long eventual-consistency reads (the default for search) reuse
    /// the in-memory catalog snapshot before refreshing via a 1-RTT `LIST`
    /// probe. `0` probes on every request. Defaults to 5 seconds.
    #[serde(default = "default_catalog_cache_ttl_seconds")]
    pub cache_ttl_seconds: u64,
}

impl Default for CatalogConfig {
    fn default() -> Self {
        Self {
            cache_ttl_seconds: default_catalog_cache_ttl_seconds(),
        }
    }
}

const fn default_catalog_cache_ttl_seconds() -> u64 {
    DEFAULT_CATALOG_CACHE_TTL.as_secs()
}

/// Index-plane settings.
#[derive(Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct IndexConfig {
    /// Read-through cache for the published index artifacts. Disabled
    /// unless `[index.cache]` sets a `layout`.
    #[serde(default)]
    pub cache: IndexCacheSection,
}

/// The `[index.cache]` section (TIDX design §9): a read-through cache over
/// the immutable published artifacts. Metadata (the training artifact's
/// centroids, the routing sections) rides the memory tier, chunk extents
/// the data tier — `hybrid` keeps the centroids resident and the SQ8
/// extents on the local SSD.
#[derive(Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct IndexCacheSection {
    /// Cache layout: `mem`, `hybrid` or `disk_all`. Absent disables the
    /// cache.
    #[serde(default)]
    pub layout: Option<CacheLayout>,
    /// Disk engine behind the hybrid layouts.
    #[serde(default)]
    pub engine: CacheEngine,
    /// Open the cache devices with `O_DIRECT` (Linux only): warm reads become
    /// real device reads instead of page-cache hits.
    #[serde(default)]
    pub direct: bool,
    /// Cache root directory; each hybrid tier gets a subdirectory. Required
    /// whenever the cache is enabled.
    pub dir: Option<PathBuf>,
    /// The metadata tier's memory budget.
    #[serde(default = "default_cache_meta_memory_bytes")]
    pub meta_memory_bytes: usize,
    /// The data tier's memory budget.
    #[serde(default = "default_cache_data_memory_bytes")]
    pub data_memory_bytes: usize,
    /// Each hybrid tier's device capacity.
    #[serde(default = "default_cache_disk_bytes")]
    pub disk_bytes: usize,
}

impl IndexCacheSection {
    /// Map the section onto the storage crate's cache config; `None` when
    /// the cache is disabled.
    ///
    /// # Errors
    /// `ConfigError::Invalid` when a layout is set without a `dir`.
    pub fn build(&self) -> Result<Option<IndexCacheConfig>, ConfigError> {
        let Some(layout) = self.layout else {
            return Ok(None);
        };
        let dir = self.dir.clone().ok_or_else(|| {
            ConfigError::Invalid("index.cache requires `dir` when a layout is set".into())
        })?;
        Ok(Some(IndexCacheConfig {
            layout,
            engine: self.engine,
            direct: self.direct,
            dir,
            meta_memory_bytes: self.meta_memory_bytes,
            data_memory_bytes: self.data_memory_bytes,
            disk_bytes: self.disk_bytes,
        }))
    }
}

fn default_cache_meta_memory_bytes() -> usize {
    256 * 1024 * 1024
}

fn default_cache_data_memory_bytes() -> usize {
    64 * 1024 * 1024
}

fn default_cache_disk_bytes() -> usize {
    4 * 1024 * 1024 * 1024
}

/// Credentials vault provider, shaped like the `[storage]` section:
/// `provider = "<kind>"` plus a `[vault.provider_config]` table where the
/// provider needs one.
#[derive(Debug, Default, Deserialize)]
#[serde(
    tag = "provider",
    content = "provider_config",
    rename_all = "snake_case"
)]
pub enum VaultConfig {
    /// Store snapshot bodies as plain JSON inside the catalog envelope. The
    /// development default.
    #[default]
    Noop,
    /// Seal snapshot bodies locally with AES-256-GCM under a fixed key.
    Static(StaticVaultConfig),
    /// Reserved for a KMS-backed provider; not implemented yet.
    Kms,
}

impl VaultConfig {
    #[must_use]
    pub fn provider_name(&self) -> &'static str {
        match self {
            Self::Noop => "noop",
            Self::Static(_) => "static",
            Self::Kms => "kms",
        }
    }

    /// Build the runtime vault, validating key material at startup.
    ///
    /// # Errors
    /// Returns `ConfigError::Invalid` for a misconfigured provider.
    pub fn build(&self) -> Result<Vault, ConfigError> {
        match self {
            Self::Noop => Ok(Vault::Noop),
            Self::Kms => Err(ConfigError::Invalid(
                "vault provider \"kms\" is reserved but not implemented yet".into(),
            )),
            Self::Static(config) => {
                let material = match (&config.key, &config.key_env) {
                    (Some(_), Some(_)) => {
                        return Err(ConfigError::Invalid(
                            "vault provider \"static\" accepts either `key` or `key_env`, not both"
                                .into(),
                        ));
                    }
                    (Some(key), None) => key.clone(),
                    (None, Some(name)) => std::env::var(name).map_err(|_| {
                        ConfigError::Invalid(format!(
                            "vault key environment variable {name} is not set"
                        ))
                    })?,
                    (None, None) => {
                        return Err(ConfigError::Invalid(
                            "vault provider \"static\" requires `key` (inline base64) or `key_env`"
                                .into(),
                        ));
                    }
                };
                StaticKey::from_base64(&config.key_id, &material)
                    .map(Vault::Static)
                    .map_err(|err| ConfigError::Invalid(format!("invalid vault key: {err}")))
            }
        }
    }
}

/// Provider config for the static vault: one 256-bit key, either inline
/// base64 (`key`) or read from an environment variable (`key_env`).
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StaticVaultConfig {
    /// Identifier embedded in every sealed object; change it together with
    /// the material when rotating.
    #[serde(default = "default_key_id")]
    pub key_id: String,
    /// Inline base64 of the 32 key bytes. Convenient for tests; prefer
    /// `key_env` so the key never sits in a file next to the catalog it
    /// protects.
    pub key: Option<String>,
    /// Name of the environment variable holding the base64 key material.
    pub key_env: Option<String>,
}

fn default_key_id() -> String {
    "default".into()
}

#[derive(Debug, thiserror::Error)]
pub enum ConfigError {
    #[error("failed to read config file {path}: {source}")]
    Read {
        path: PathBuf,
        source: std::io::Error,
    },
    #[error("failed to parse config file {path}: {source}")]
    Parse {
        path: PathBuf,
        source: toml::de::Error,
    },
    #[error("invalid storage config: {0}")]
    Invalid(String),
}

impl Config {
    /// Read the config from `path`; fails fast on parse or validation errors.
    ///
    /// # Errors
    /// Returns `ConfigError` for unreadable, unparsable or invalid config.
    pub async fn load(path: &Path) -> Result<Self, ConfigError> {
        let text = fs::read_to_string(path)
            .await
            .map_err(|source| ConfigError::Read {
                path: path.to_path_buf(),
                source,
            })?;
        let config: Config = toml::from_str(&text).map_err(|source| ConfigError::Parse {
            path: path.to_path_buf(),
            source,
        })?;
        config.validate()?;
        Ok(config)
    }

    /// Parse and validate TOML text; shared by tests. Production goes through [`Config::load`].
    #[cfg(test)]
    fn parse(text: &str) -> Result<Self, ConfigError> {
        let config: Config = toml::from_str(text).map_err(|source| ConfigError::Parse {
            path: PathBuf::new(),
            source,
        })?;
        config.validate()?;
        Ok(config)
    }

    /// Fail fast at startup: semantic requirements of the storage provider
    /// and the index cache.
    fn validate(&self) -> Result<(), ConfigError> {
        self.storage
            .validate()
            .map_err(|err| ConfigError::Invalid(err.to_string()))?;
        self.index.cache.build()?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tarn_core::source::{Credentials, GcsCredentials};

    #[test]
    fn parses_minimal_iam_config() {
        let config = Config::parse(
            r#"
            [storage]
            provider = "s3"

            [storage.provider_config]
            bucket = "corp-lakehouse"
            region = "us-west-2"

            [storage.provider_config.cred]
            type = "iam"
            "#,
        )
        .unwrap();

        let SourceSpec::S3(pc) = &config.storage else {
            panic!("expected s3 provider");
        };
        assert_eq!(pc.bucket, "corp-lakehouse");
        assert_eq!(pc.base_path, "");
        assert_eq!(pc.region.as_deref(), Some("us-west-2"));
        assert_eq!(pc.endpoint, None);
        assert!(!pc.force_path_style);
        assert!(matches!(pc.cred, Credentials::Iam));
        // Defaults apply without a [server] section.
        assert_eq!(config.server.bind, "127.0.0.1:8080");
    }

    #[test]
    fn parses_static_credentials() {
        let config = Config::parse(
            r#"
            [storage]
            provider = "s3"

            [storage.provider_config]
            bucket = "corp-lakehouse"
            base_path = "warehouse"

            [storage.provider_config.cred]
            type = "static"
            access_key_id = "AKIAIOSFODNN7EXAMPLE"
            secret_access_key = "wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY"
            session_token = "TOKEN"
            "#,
        )
        .unwrap();

        let SourceSpec::S3(pc) = &config.storage else {
            panic!("expected s3 provider");
        };
        assert_eq!(pc.base_path, "warehouse");
        match &pc.cred {
            Credentials::Static {
                access_key_id,
                secret_access_key,
                session_token,
            } => {
                assert_eq!(access_key_id, "AKIAIOSFODNN7EXAMPLE");
                assert_eq!(
                    secret_access_key,
                    "wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY"
                );
                assert_eq!(session_token.as_deref(), Some("TOKEN"));
            }
            other => panic!("expected static credentials, got {other:?}"),
        }
    }

    #[test]
    fn parses_anonymous_config_without_session_token() {
        let config = Config::parse(
            r#"
            [storage]
            provider = "s3"

            [storage.provider_config]
            bucket = "public-datasets"

            [storage.provider_config.cred]
            type = "anonymous"
            "#,
        )
        .unwrap();

        let SourceSpec::S3(pc) = &config.storage else {
            panic!("expected s3 provider");
        };
        assert!(matches!(pc.cred, Credentials::Anonymous));
    }

    #[test]
    fn parses_s3_compatible_endpoint() {
        let config = Config::parse(
            r#"
            [server]
            bind = "127.0.0.1:9100"

            [storage]
            provider = "s3"

            [storage.provider_config]
            bucket = "tarn"
            endpoint = "http://127.0.0.1:9000"
            force_path_style = true

            [storage.provider_config.cred]
            type = "static"
            access_key_id = "minioadmin"
            secret_access_key = "minioadmin"
            "#,
        )
        .unwrap();

        let SourceSpec::S3(pc) = &config.storage else {
            panic!("expected s3 provider");
        };
        assert_eq!(pc.endpoint.as_deref(), Some("http://127.0.0.1:9000"));
        assert!(pc.force_path_style);
        assert_eq!(pc.region, None);
        assert_eq!(pc.cred.kind(), "static");
        assert_eq!(config.server.bind, "127.0.0.1:9100");
    }

    #[test]
    fn parses_ram_and_fs_providers() {
        let config = Config::parse(
            r#"
            [storage]
            provider = "ram"
            "#,
        )
        .unwrap();
        assert_eq!(config.storage.provider_name(), "ram");

        let config = Config::parse(
            r#"
            [storage]
            provider = "fs"

            [storage.provider_config]
            root = "/tmp/tarn-data"
            "#,
        )
        .unwrap();
        let SourceSpec::Fs(fs) = &config.storage else {
            panic!("expected fs provider");
        };
        assert_eq!(fs.root, "/tmp/tarn-data");
    }

    #[test]
    fn rejects_unknown_fields() {
        // Note: `cred` is an internally tagged enum and serde cannot reject
        // unknown fields for it, so typos inside the cred table are silently
        // ignored. All other levels are strictly validated.
        let err = Config::parse(
            r#"
            [storage]
            provider = "s3"
            [storage.provider_config]
            bucket = "corp-lakehouse"
            typo_field = 1
            [storage.provider_config.cred]
            type = "iam"
            "#,
        )
        .unwrap_err();
        assert!(matches!(err, ConfigError::Parse { .. }));
    }

    #[test]
    fn rejects_missing_storage_section() {
        let err = Config::parse("").unwrap_err();
        assert!(matches!(err, ConfigError::Parse { .. }));
    }

    #[test]
    fn rejects_unknown_provider() {
        let err = Config::parse(
            r#"
            [storage]
            provider = "azblob"
            [storage.provider_config]
            bucket = "corp-lakehouse"
            [storage.provider_config.cred]
            type = "iam"
            "#,
        )
        .unwrap_err();
        assert!(matches!(err, ConfigError::Parse { .. }));
    }

    #[test]
    fn parses_gcs_configs() {
        let adc = Config::parse(
            r#"
            [storage]
            provider = "gcs"

            [storage.provider_config]
            bucket = "corp-lakehouse-gcs"
            base_path = "warehouse"

            [storage.provider_config.cred]
            type = "adc"
            service_account = "tarn@proj.iam.gserviceaccount.com"
            "#,
        )
        .unwrap();
        let SourceSpec::Gcs(pc) = &adc.storage else {
            panic!("expected gcs provider");
        };
        assert_eq!(pc.bucket, "corp-lakehouse-gcs");
        assert_eq!(pc.base_path, "warehouse");
        assert_eq!(pc.endpoint, None);
        assert_eq!(pc.scope, None);
        assert_eq!(
            pc.cred,
            GcsCredentials::Adc {
                service_account: Some("tarn@proj.iam.gserviceaccount.com".into()),
            }
        );

        let sa = Config::parse(
            r#"
            [storage]
            provider = "gcs"

            [storage.provider_config]
            bucket = "corp-lakehouse-gcs"
            endpoint = "http://127.0.0.1:4443"
            scope = "https://www.googleapis.com/auth/devstorage.read_only"

            [storage.provider_config.cred]
            type = "service_account"
            key_path = "/etc/tarn/gcs-sa.json"
            "#,
        )
        .unwrap();
        let SourceSpec::Gcs(pc) = &sa.storage else {
            panic!("expected gcs provider");
        };
        assert_eq!(pc.endpoint.as_deref(), Some("http://127.0.0.1:4443"));
        assert_eq!(
            pc.scope.as_deref(),
            Some("https://www.googleapis.com/auth/devstorage.read_only")
        );
        assert_eq!(
            pc.cred,
            GcsCredentials::ServiceAccount {
                key: None,
                key_path: Some("/etc/tarn/gcs-sa.json".into()),
            }
        );

        let anon = Config::parse(
            r#"
            [storage]
            provider = "gcs"

            [storage.provider_config]
            bucket = "public-gcs-datasets"

            [storage.provider_config.cred]
            type = "anonymous"
            "#,
        )
        .unwrap();
        let SourceSpec::Gcs(pc) = &anon.storage else {
            panic!("expected gcs provider");
        };
        assert_eq!(pc.cred, GcsCredentials::Anonymous);
    }

    #[test]
    fn rejects_invalid_gcs_credentials() {
        for toml_text in [
            r#"
            [storage]
            provider = "gcs"
            [storage.provider_config]
            bucket = "corp-lakehouse-gcs"
            [storage.provider_config.cred]
            type = "service_account"
            "#,
            r#"
            [storage]
            provider = "gcs"
            [storage.provider_config]
            bucket = "corp-lakehouse-gcs"
            [storage.provider_config.cred]
            type = "service_account"
            key = "not-json"
            "#,
            r#"
            [storage]
            provider = "gcs"
            [storage.provider_config]
            bucket = "corp-lakehouse-gcs"
            [storage.provider_config.cred]
            type = "adc"
            service_account = "  "
            "#,
        ] {
            let err = Config::parse(toml_text).unwrap_err();
            assert!(matches!(err, ConfigError::Invalid(_)), "{err}");
        }
    }

    #[test]
    fn rejects_missing_credentials() {
        let err = Config::parse(
            r#"
            [storage]
            provider = "s3"
            [storage.provider_config]
            bucket = "corp-lakehouse"
            "#,
        )
        .unwrap_err();
        assert!(matches!(err, ConfigError::Parse { .. }));
    }

    #[test]
    fn rejects_empty_bucket() {
        let err = Config::parse(
            r#"
            [storage]
            provider = "s3"
            [storage.provider_config]
            bucket = ""
            [storage.provider_config.cred]
            type = "iam"
            "#,
        )
        .unwrap_err();
        assert!(matches!(err, ConfigError::Invalid(_)));
    }

    #[test]
    fn rejects_empty_fs_root() {
        let err = Config::parse(
            r#"
            [storage]
            provider = "fs"
            [storage.provider_config]
            root = "  "
            "#,
        )
        .unwrap_err();
        assert!(matches!(err, ConfigError::Invalid(_)));
    }

    #[test]
    fn rejects_blank_static_credentials() {
        let err = Config::parse(
            r#"
            [storage]
            provider = "s3"
            [storage.provider_config]
            bucket = "corp-lakehouse"
            [storage.provider_config.cred]
            type = "static"
            access_key_id = "  "
            secret_access_key = ""
            "#,
        )
        .unwrap_err();
        assert!(matches!(err, ConfigError::Invalid(_)));
    }

    #[test]
    fn example_template_stays_valid() {
        Config::parse(include_str!("../tarn.example.toml")).unwrap();
    }

    #[test]
    fn index_cache_section_parses_and_maps() {
        let config = Config::parse(
            r#"
            [storage]
            provider = "ram"

            [index.cache]
            layout = "hybrid"
            engine = "uring"
            dir = "/var/cache/tarn"
            "#,
        )
        .unwrap();
        let built = config.index.cache.build().unwrap().expect("cache enabled");
        assert_eq!(built.layout, tarn_storage::cache::CacheLayout::Hybrid);
        assert_eq!(built.engine, tarn_storage::cache::CacheEngine::Uring);
        assert_eq!(built.dir, PathBuf::from("/var/cache/tarn"));
        // The byte budgets keep their documented defaults.
        assert_eq!(built.meta_memory_bytes, 256 * 1024 * 1024);
        assert_eq!(built.data_memory_bytes, 64 * 1024 * 1024);
        assert_eq!(built.disk_bytes, 4 * 1024 * 1024 * 1024);
    }

    #[test]
    fn index_cache_defaults_to_disabled() {
        let config = Config::parse("[storage]\nprovider = \"ram\"\n").unwrap();
        assert!(config.index.cache.build().unwrap().is_none());
    }

    #[test]
    fn rejects_enabled_cache_without_dir() {
        let err = Config::parse(
            r#"
            [storage]
            provider = "ram"

            [index.cache]
            layout = "mem"
            "#,
        )
        .unwrap_err();
        assert!(matches!(err, ConfigError::Invalid(_)));
    }

    #[test]
    fn rejects_unknown_index_cache_fields() {
        let err = Config::parse(
            r#"
            [storage]
            provider = "ram"

            [index.cache]
            layout = "mem"
            dir = "/tmp/cache"
            typo_field = 1
            "#,
        )
        .unwrap_err();
        assert!(matches!(err, ConfigError::Parse { .. }));
    }

    #[test]
    fn vault_defaults_to_noop_when_absent() {
        let config = Config::parse(
            r#"
            [storage]
            provider = "ram"
            "#,
        )
        .unwrap();
        assert_eq!(config.vault.provider_name(), "noop");
        assert!(!config.vault.build().unwrap().is_encrypting());
    }

    #[test]
    fn parses_static_vault_with_inline_key() {
        let config = Config::parse(
            r#"
            [storage]
            provider = "ram"

            [vault]
            provider = "static"

            [vault.provider_config]
            key_id = "k1"
            key = "MDEyMzQ1Njc4OWFiY2RlZjAxMjM0NTY3ODlhYmNkZWY"
            "#,
        )
        .unwrap();

        assert_eq!(config.vault.provider_name(), "static");
        let vault = config.vault.build().unwrap();
        assert!(vault.is_encrypting());
        let sealed = vault
            .seal_object(serde_json::json!({"epoch": "secret-epoch"}), "aad")
            .unwrap();
        let tarn_core::vault::SealedObject::Static {
            ref key_id,
            ref cipher,
            ..
        } = sealed
        else {
            panic!("expected the static carrier: {sealed:?}");
        };
        assert_eq!(key_id, "k1");
        assert_eq!(cipher, "aes-256-gcm");
    }

    #[test]
    fn parses_static_vault_key_from_environment() {
        let config = Config::parse(
            r#"
            [storage]
            provider = "ram"

            [vault]
            provider = "static"

            [vault.provider_config]
            key_env = "TARN_TEST_VAULT_KEY_NEVER_SET"
            "#,
        )
        .unwrap();
        // The variable is read at startup; a missing one fails fast.
        let err = config.vault.build().unwrap_err();
        assert!(
            err.to_string()
                .contains("TARN_TEST_VAULT_KEY_NEVER_SET is not set"),
            "{err}"
        );
    }

    #[test]
    fn rejects_broken_vault_configs() {
        let cases = [
            // Exactly one key source is required.
            r#"
            [storage]
            provider = "ram"

            [vault]
            provider = "static"

            [vault.provider_config]
            key = "MDEyMzQ1Njc4OWFiY2RlZjAxMjM0NTY3ODlhYmNkZWY"
            key_env = "TARN_TEST_VAULT_KEY"
            "#,
            r#"
            [storage]
            provider = "ram"

            [vault]
            provider = "static"

            [vault.provider_config]
            "#,
            // The environment variable must exist at startup.
            r#"
            [storage]
            provider = "ram"

            [vault]
            provider = "static"

            [vault.provider_config]
            key_env = "TARN_TEST_VAULT_KEY_NEVER_SET"
            "#,
            // The material must decode.
            r#"
            [storage]
            provider = "ram"

            [vault]
            provider = "static"

            [vault.provider_config]
            key = "!!!"
            "#,
            // The material must be 32 bytes.
            r#"
            [storage]
            provider = "ram"

            [vault]
            provider = "static"

            [vault.provider_config]
            key = "c2hvcnQ"
            "#,
        ];
        for toml_text in cases {
            let config = Config::parse(toml_text).unwrap();
            let err = config.vault.build().unwrap_err();
            assert!(matches!(err, ConfigError::Invalid(_)), "{err}");
        }

        // The reserved provider name parses but clearly refuses to start.
        let config = Config::parse(
            r#"
            [storage]
            provider = "ram"

            [vault]
            provider = "kms"
            "#,
        )
        .unwrap();
        let err = config.vault.build().unwrap_err();
        assert!(
            err.to_string().contains("not implemented yet"),
            "kms must fail with a clear message: {err}"
        );
    }

    #[test]
    fn rejects_sealed_storage_credentials() {
        // `sealed` was once a catalog-internal credential form; the schema is
        // closed, so it now fails the parse itself, not a later validation.
        let err = Config::parse(
            r#"
            [storage]
            provider = "s3"

            [storage.provider_config]
            bucket = "corp-lakehouse"

            [storage.provider_config.cred]
            type = "sealed"
            blob = "tarnenc:v1:static:k1:AAAA"
            "#,
        )
        .unwrap_err();
        assert!(matches!(err, ConfigError::Parse { .. }), "{err}");
    }

    /// The storage section parses to a `SourceSpec`, serializes back to TOML,
    /// and re-parses to an equal spec: what the config file promises is what
    /// the build's object access carries.
    #[test]
    fn s3_provider_config_round_trips_through_toml() {
        let config = Config::parse(
            r#"
            [storage]
            provider = "s3"

            [storage.provider_config]
            bucket = "corp-lakehouse"
            region = "us-west-2"

            [storage.provider_config.cred]
            type = "iam"
            "#,
        )
        .unwrap();

        let mut root = toml::map::Map::new();
        root.insert(
            "storage".into(),
            toml::Value::try_from(&config.storage).expect("storage spec serializes"),
        );
        let document = toml::to_string(&root).unwrap();
        let reparsed = Config::parse(&document).unwrap();
        assert_eq!(reparsed.storage, config.storage);
    }

    #[test]
    fn gcs_provider_config_round_trips_through_toml() {
        let config = Config::parse(
            r#"
            [storage]
            provider = "gcs"

            [storage.provider_config]
            bucket = "corp-lakehouse-gcs"
            base_path = "warehouse"

            [storage.provider_config.cred]
            type = "adc"
            "#,
        )
        .unwrap();

        let mut root = toml::map::Map::new();
        root.insert(
            "storage".into(),
            toml::Value::try_from(&config.storage).expect("storage spec serializes"),
        );
        let document = toml::to_string(&root).unwrap();
        let reparsed = Config::parse(&document).unwrap();
        assert_eq!(reparsed.storage, config.storage);
    }

    /// A static vault section without a key id uses the documented default.
    #[test]
    fn the_static_vault_key_id_defaults() {
        let config = Config::parse(
            r#"
            [storage]
            provider = "ram"

            [vault]
            provider = "static"

            [vault.provider_config]
            key = "AAECAwQFBgcICQ=="
            "#,
        )
        .unwrap();
        let VaultConfig::Static(static_config) = &config.vault else {
            panic!("expected the static vault, found {:?}", config.vault);
        };
        assert_eq!(static_config.key_id, "default");
    }

    #[test]
    fn catalog_section_defaults_and_parses_ttl() {
        let defaults = Config::parse(
            r#"
            [storage]
            provider = "ram"
            "#,
        )
        .unwrap();
        assert_eq!(defaults.catalog.cache_ttl_seconds, 5);

        let custom = Config::parse(
            r#"
            [storage]
            provider = "ram"

            [catalog]
            cache_ttl_seconds = 0
            "#,
        )
        .unwrap();
        assert_eq!(custom.catalog.cache_ttl_seconds, 0);

        let err = Config::parse(
            r#"
            [storage]
            provider = "ram"

            [catalog]
            bogus = 1
            "#,
        )
        .unwrap_err();
        assert!(matches!(err, ConfigError::Parse { .. }), "{err}");
    }
}
