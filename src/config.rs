//! Startup configuration.
//!
//! The `catalog` section describes the object storage that holds Tarn's own
//! control-plane metadata. Its fields mirror the Source API request body
//! (`PUT /v1/sources/{source_name}`) from the design document, so the same
//! storage can later be registered as a Source verbatim.

use std::path::{Path, PathBuf};

use tokio::fs;

use serde::Deserialize;

/// Top-level startup configuration.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Config {
    /// Object storage that holds the catalog metadata.
    pub catalog: CatalogConfig,
}

/// The catalog's object storage configuration, mirroring the Source API request body.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CatalogConfig {
    pub provider: Provider,
    pub provider_config: ProviderConfig,
}

/// Storage provider; currently only S3 and S3-compatible stores (MinIO, OSS, R2, ...).
#[derive(Debug, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Provider {
    S3,
}

impl Provider {
    /// Name matching the API's `provider` field.
    pub fn as_str(&self) -> &'static str {
        match self {
            Provider::S3 => "s3",
        }
    }
}

/// Bucket, base path, region, endpoint, and credentials.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProviderConfig {
    pub bucket: String,
    /// Prefix inside the bucket; defaults to `""`.
    #[serde(default)]
    pub base_path: String,
    pub region: Option<String>,
    /// Custom S3-compatible endpoint (e.g. MinIO); treated as AWS S3 when unset.
    pub endpoint: Option<String>,
    /// Use path-style addressing (`endpoint/bucket/key`); usually required by MinIO and friends.
    #[serde(default)]
    pub force_path_style: bool,
    pub cred: Credentials,
}

/// Credentials, matching `cred.type` in the Source API.
#[derive(Debug, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum Credentials {
    /// Instance metadata credentials (IRSA, Task Role, or EC2 IMDS).
    Iam,
    /// Static access keys.
    Static {
        access_key_id: String,
        secret_access_key: String,
        // Parsed and kept for later; consumed once the object-store client is built.
        #[serde(default)]
        #[allow(dead_code)]
        session_token: Option<String>,
    },
    /// Public read-only datasets.
    Anonymous,
}

impl Credentials {
    /// Credential type name matching the `cred.type` values; for logging without leaking keys.
    pub fn kind(&self) -> &'static str {
        match self {
            Credentials::Iam => "iam",
            Credentials::Static { .. } => "static",
            Credentials::Anonymous => "anonymous",
        }
    }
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
    #[error("invalid catalog config: {0}")]
    Invalid(String),
}

impl Config {
    /// Read the config from `path`; fails fast on parse or validation errors.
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

    /// Fail fast at startup: required fields non-empty, static credentials complete.
    fn validate(&self) -> Result<(), ConfigError> {
        let pc = &self.catalog.provider_config;
        if pc.bucket.trim().is_empty() {
            return Err(ConfigError::Invalid(
                "provider_config.bucket must not be empty".into(),
            ));
        }
        if let Credentials::Static {
            access_key_id,
            secret_access_key,
            ..
        } = &pc.cred
        {
            if access_key_id.trim().is_empty() || secret_access_key.trim().is_empty() {
                return Err(ConfigError::Invalid(
                    "cred.type = static requires non-empty access_key_id and secret_access_key"
                        .into(),
                ));
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_minimal_iam_config() {
        let config = Config::parse(
            r#"
            [catalog]
            provider = "s3"

            [catalog.provider_config]
            bucket = "corp-lakehouse"
            region = "us-west-2"

            [catalog.provider_config.cred]
            type = "iam"
            "#,
        )
        .unwrap();

        assert_eq!(config.catalog.provider.as_str(), "s3");
        assert_eq!(config.catalog.provider_config.bucket, "corp-lakehouse");
        assert_eq!(config.catalog.provider_config.base_path, "");
        assert_eq!(
            config.catalog.provider_config.region.as_deref(),
            Some("us-west-2")
        );
        assert_eq!(config.catalog.provider_config.endpoint, None);
        assert!(!config.catalog.provider_config.force_path_style);
        assert!(matches!(
            config.catalog.provider_config.cred,
            Credentials::Iam
        ));
    }

    #[test]
    fn parses_static_credentials() {
        let config = Config::parse(
            r#"
            [catalog]
            provider = "s3"

            [catalog.provider_config]
            bucket = "corp-lakehouse"
            base_path = "warehouse"

            [catalog.provider_config.cred]
            type = "static"
            access_key_id = "AKIAIOSFODNN7EXAMPLE"
            secret_access_key = "wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY"
            session_token = "TOKEN"
            "#,
        )
        .unwrap();

        let pc = &config.catalog.provider_config;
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
            [catalog]
            provider = "s3"

            [catalog.provider_config]
            bucket = "public-datasets"

            [catalog.provider_config.cred]
            type = "anonymous"
            "#,
        )
        .unwrap();

        assert!(matches!(
            config.catalog.provider_config.cred,
            Credentials::Anonymous
        ));
    }

    #[test]
    fn parses_s3_compatible_endpoint() {
        let config = Config::parse(
            r#"
            [catalog]
            provider = "s3"

            [catalog.provider_config]
            bucket = "tarn"
            endpoint = "http://127.0.0.1:9000"
            force_path_style = true

            [catalog.provider_config.cred]
            type = "static"
            access_key_id = "minioadmin"
            secret_access_key = "minioadmin"
            "#,
        )
        .unwrap();

        let pc = &config.catalog.provider_config;
        assert_eq!(pc.endpoint.as_deref(), Some("http://127.0.0.1:9000"));
        assert!(pc.force_path_style);
        assert_eq!(pc.region, None);
        assert_eq!(pc.cred.kind(), "static");
    }

    #[test]
    fn rejects_unknown_fields() {
        // Note: `cred` is an internally tagged enum and serde cannot reject
        // unknown fields for it, so typos inside the cred table are silently
        // ignored. All other levels are strictly validated.
        let err = Config::parse(
            r#"
            [catalog]
            provider = "s3"
            [catalog.provider_config]
            bucket = "corp-lakehouse"
            typo_field = 1
            [catalog.provider_config.cred]
            type = "iam"
            "#,
        )
        .unwrap_err();
        assert!(matches!(err, ConfigError::Parse { .. }));
    }

    #[test]
    fn rejects_missing_catalog_section() {
        let err = Config::parse("").unwrap_err();
        assert!(matches!(err, ConfigError::Parse { .. }));
    }

    #[test]
    fn rejects_unknown_provider() {
        let err = Config::parse(
            r#"
            [catalog]
            provider = "gcs"
            [catalog.provider_config]
            bucket = "corp-lakehouse"
            [catalog.provider_config.cred]
            type = "iam"
            "#,
        )
        .unwrap_err();
        assert!(matches!(err, ConfigError::Parse { .. }));
    }

    #[test]
    fn rejects_missing_credentials() {
        let err = Config::parse(
            r#"
            [catalog]
            provider = "s3"
            [catalog.provider_config]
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
            [catalog]
            provider = "s3"
            [catalog.provider_config]
            bucket = ""
            [catalog.provider_config.cred]
            type = "iam"
            "#,
        )
        .unwrap_err();
        assert!(matches!(err, ConfigError::Invalid(_)));
    }

    #[test]
    fn rejects_blank_static_credentials() {
        let err = Config::parse(
            r#"
            [catalog]
            provider = "s3"
            [catalog.provider_config]
            bucket = "corp-lakehouse"
            [catalog.provider_config.cred]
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
}
