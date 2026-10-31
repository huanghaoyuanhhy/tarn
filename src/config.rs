//! Startup configuration.
//!
//! The `catalog` section describes the object storage that holds Tarn's own
//! control-plane metadata. Its shape mirrors the Source API request body
//! (`PUT /v1/sources/{source_name}`) from the design document, so the same
//! storage can later be registered as a Source verbatim.

use std::path::{Path, PathBuf};

use tokio::fs;

use serde::Deserialize;
use tarn_core::source::SourceSpec;

/// Top-level startup configuration.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Config {
    /// HTTP listener settings.
    #[serde(default)]
    pub server: ServerConfig,
    /// Object storage that holds the catalog metadata.
    pub catalog: SourceSpec,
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

    /// Fail fast at startup: semantic requirements of the catalog provider.
    fn validate(&self) -> Result<(), ConfigError> {
        self.catalog
            .validate()
            .map_err(|err| ConfigError::Invalid(err.to_string()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tarn_core::source::{Credentials, S3ProviderConfig};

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

        let SourceSpec::S3(pc) = &config.catalog else {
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

        let SourceSpec::S3(pc) = &config.catalog else {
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
            [catalog]
            provider = "s3"

            [catalog.provider_config]
            bucket = "public-datasets"

            [catalog.provider_config.cred]
            type = "anonymous"
            "#,
        )
        .unwrap();

        let SourceSpec::S3(pc) = &config.catalog else {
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

        let SourceSpec::S3(pc) = &config.catalog else {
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
            [catalog]
            provider = "ram"
            "#,
        )
        .unwrap();
        assert_eq!(config.catalog.provider_name(), "ram");

        let config = Config::parse(
            r#"
            [catalog]
            provider = "fs"

            [catalog.provider_config]
            root = "/tmp/tarn-data"
            "#,
        )
        .unwrap();
        let SourceSpec::Fs(fs) = &config.catalog else {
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
    fn rejects_empty_fs_root() {
        let err = Config::parse(
            r#"
            [catalog]
            provider = "fs"
            [catalog.provider_config]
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

    #[test]
    fn s3_provider_config_round_trips_through_validation() {
        let spec = SourceSpec::S3(S3ProviderConfig {
            bucket: "corp-lakehouse".into(),
            base_path: String::new(),
            region: None,
            endpoint: None,
            force_path_style: false,
            cred: Credentials::Iam,
        });
        assert!(spec.validate().is_ok());
    }
}
