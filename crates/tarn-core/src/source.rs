use std::fmt;
use std::str::FromStr;

use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Deserialize, Eq, Hash, PartialEq, Serialize)]
#[serde(
    tag = "provider",
    content = "provider_config",
    rename_all = "snake_case"
)]
pub enum SourceSpec {
    /// S3 and S3-compatible object storage (AWS S3, `MinIO`, OSS, R2, ...).
    S3(S3ProviderConfig),
    /// Google Cloud Storage via the native GCS JSON/XML APIs (`ifGenerationMatch=0`
    /// for atomic conditional creates).
    Gcs(GcsProviderConfig),
    /// A local filesystem directory for local testing and development.
    /// Conditional writes are serialized by an in-process lock only — there is
    /// no cross-process file lock, so at most one writer process may target a
    /// given `fs` root at a time.
    Fs(FsProviderConfig),
    /// A process-local in-memory store for tests and development. Nothing
    /// outlives the process, and every operator starts with empty memory, so
    /// a second operator — in this process or the next — cannot see objects
    /// the first one wrote. Cross-process recovery of anything pinned against
    /// a `ram` Source is therefore unsupported.
    Ram,
}

impl SourceSpec {
    #[must_use]
    pub const fn provider_name(&self) -> &'static str {
        match self {
            Self::S3(_) => "s3",
            Self::Gcs(_) => "gcs",
            Self::Fs(_) => "fs",
            Self::Ram => "ram",
        }
    }

    /// Validate semantic requirements that serde cannot express, so invalid
    /// configurations fail before any storage is touched.
    ///
    /// # Errors
    /// Returns an error for an empty bucket/root or invalid credentials.
    pub fn validate(&self) -> Result<(), InvalidSpec> {
        match self {
            Self::S3(config) => {
                if config.bucket.trim().is_empty() || config.bucket.contains('/') {
                    return Err(InvalidSpec::Bucket);
                }
                match &config.cred {
                    Credentials::Static {
                        access_key_id,
                        secret_access_key,
                        ..
                    } => {
                        if access_key_id.trim().is_empty() || secret_access_key.trim().is_empty() {
                            return Err(InvalidSpec::StaticCredential);
                        }
                    }
                    Credentials::Iam | Credentials::Anonymous => {}
                }
                Ok(())
            }
            Self::Gcs(config) => {
                if config.bucket.trim().is_empty() || config.bucket.contains('/') {
                    return Err(InvalidSpec::Bucket);
                }
                match &config.cred {
                    GcsCredentials::Adc { service_account } => {
                        if service_account
                            .as_deref()
                            .is_some_and(|sa| sa.trim().is_empty())
                        {
                            return Err(InvalidSpec::GcsAdcServiceAccount);
                        }
                    }
                    GcsCredentials::ServiceAccount { key, key_path } => match (key, key_path) {
                        (Some(json), None) => {
                            let valid_object = !json.trim().is_empty()
                                && serde_json::from_str::<serde_json::Value>(json)
                                    .is_ok_and(|value| value.is_object());
                            if !valid_object {
                                return Err(InvalidSpec::GcsServiceAccount);
                            }
                        }
                        (None, Some(path)) => {
                            if path.trim().is_empty() {
                                return Err(InvalidSpec::GcsServiceAccount);
                            }
                        }
                        (Some(_), Some(_)) | (None, None) => {
                            return Err(InvalidSpec::GcsServiceAccount);
                        }
                    },
                    GcsCredentials::Anonymous => {}
                }
                Ok(())
            }
            Self::Fs(config) => {
                if config.root.trim().is_empty() {
                    return Err(InvalidSpec::Root);
                }
                Ok(())
            }
            Self::Ram => Ok(()),
        }
    }
}

#[derive(Clone, Debug, Deserialize, Eq, Hash, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct S3ProviderConfig {
    pub bucket: String,
    #[serde(default)]
    pub base_path: String,
    pub region: Option<String>,
    pub endpoint: Option<String>,
    #[serde(default)]
    pub force_path_style: bool,
    pub cred: Credentials,
}

#[derive(Clone, Debug, Deserialize, Eq, Hash, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct GcsProviderConfig {
    pub bucket: String,
    #[serde(default)]
    pub base_path: String,
    /// Optional custom GCS endpoint (defaults to `https://storage.googleapis.com`).
    pub endpoint: Option<String>,
    /// Optional `OAuth2` scope (defaults to `https://www.googleapis.com/auth/devstorage.read_write`).
    pub scope: Option<String>,
    pub cred: GcsCredentials,
}

#[derive(Clone, Deserialize, Eq, Hash, PartialEq, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum GcsCredentials {
    /// Application Default Credentials (`GOOGLE_APPLICATION_CREDENTIALS`,
    /// well-known `gcloud` ADC, or GCE/GKE VM metadata server).
    Adc {
        /// Optional GCE VM metadata service account email or alias
        /// (defaults to the VM's `default` service account).
        #[serde(default)]
        service_account: Option<String>,
    },
    /// Explicit Google Cloud credentials JSON (service account key,
    /// authorized user, or external account), either inline as a JSON string
    /// (`key`) or loaded from a local file (`key_path`).
    ServiceAccount {
        #[serde(default)]
        key: Option<String>,
        #[serde(default)]
        key_path: Option<String>,
    },
    /// Unauthenticated requests for public buckets or local GCS emulators.
    Anonymous,
}

impl GcsCredentials {
    #[must_use]
    pub const fn kind(&self) -> &'static str {
        match self {
            Self::Adc { .. } => "adc",
            Self::ServiceAccount { .. } => "service_account",
            Self::Anonymous => "anonymous",
        }
    }
}

impl fmt::Debug for GcsCredentials {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("GcsCredentials").field(&self.kind()).finish()
    }
}

#[derive(Clone, Debug, Deserialize, Eq, Hash, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct FsProviderConfig {
    /// Local directory that holds the objects, created on demand.
    pub root: String,
}

#[derive(Clone, Deserialize, Eq, Hash, PartialEq, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum Credentials {
    Iam,
    Static {
        access_key_id: String,
        secret_access_key: String,
        #[serde(default)]
        session_token: Option<String>,
    },
    Anonymous,
}

impl Credentials {
    #[must_use]
    pub const fn kind(&self) -> &'static str {
        match self {
            Self::Iam => "iam",
            Self::Static { .. } => "static",
            Self::Anonymous => "anonymous",
        }
    }
}

impl fmt::Debug for Credentials {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("Credentials").field(&self.kind()).finish()
    }
}

#[derive(Clone, Debug, Deserialize, Eq, Hash, Ord, PartialEq, PartialOrd, Serialize)]
#[serde(try_from = "String", into = "String")]
pub struct SourceName(String);

impl SourceName {
    /// Construct a validated Source identifier.
    ///
    /// # Errors
    /// Returns `InvalidName::Source` when the name contains unsupported
    /// characters or exceeds the length limit.
    pub fn new(name: impl Into<String>) -> Result<Self, InvalidName> {
        let name = name.into();
        if name.is_empty() || name.len() > 128 || !name.is_ascii() {
            return Err(InvalidName::Source);
        }
        if !name
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_' | b'.'))
            || name == "."
            || name == ".."
        {
            return Err(InvalidName::Source);
        }
        Ok(Self(name))
    }

    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}
impl fmt::Display for SourceName {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for SourceName {
    type Err = InvalidName;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::new(s)
    }
}

impl TryFrom<String> for SourceName {
    type Error = InvalidName;

    fn try_from(value: String) -> Result<Self, Self::Error> {
        Self::new(value)
    }
}

impl From<SourceName> for String {
    fn from(value: SourceName) -> Self {
        value.0
    }
}

#[derive(Clone, Copy, Debug, Eq, thiserror::Error, PartialEq)]
pub enum InvalidName {
    #[error("source names require 1-128 ASCII letters, digits, '.', '_' or '-'")]
    Source,
    #[error("mount paths require a leading slash and non-empty canonical segments")]
    Mount,
}

#[derive(Clone, Copy, Debug, Eq, thiserror::Error, PartialEq)]
pub enum InvalidSpec {
    #[error("provider_config.bucket must be non-empty and must not contain '/'")]
    Bucket,
    #[error("provider_config.root must be a non-empty path")]
    Root,
    #[error("cred.type = static requires non-empty access_key_id and secret_access_key")]
    StaticCredential,
    #[error(
        "cred.type = service_account requires exactly one of non-empty JSON `key` or non-empty `key_path`"
    )]
    GcsServiceAccount,
    #[error("cred.service_account must be non-empty when provided")]
    GcsAdcServiceAccount,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn source_names_are_bounded_and_cannot_escape_their_prefix() {
        assert!(SourceName::new("s3-prod_01.backup").is_ok());
        assert!(SourceName::new("").is_err());
        assert!(SourceName::new("../secrets").is_err());
        assert!(SourceName::new("a/b").is_err());
        assert!(SourceName::new("财务").is_err());
        // Dot-only names are path segments with no content: rejecting them
        // keeps every name a distinct, non-relative path component.
        assert!(SourceName::new(".").is_err());
        assert!(SourceName::new("..").is_err());
        // The 128-byte boundary: exactly 128 passes, 129 does not.
        let full = "a".repeat(128);
        assert!(SourceName::new(&full).is_ok());
        let over = "a".repeat(129);
        assert!(SourceName::new(&over).is_err());
    }

    fn s3_spec() -> SourceSpec {
        SourceSpec::S3(S3ProviderConfig {
            bucket: "corp-lakehouse".into(),
            base_path: "warehouse".into(),
            region: Some("us-west-2".into()),
            endpoint: None,
            force_path_style: false,
            cred: Credentials::Iam,
        })
    }

    fn gcs_spec() -> SourceSpec {
        SourceSpec::Gcs(GcsProviderConfig {
            bucket: "corp-lakehouse-gcs".into(),
            base_path: "warehouse".into(),
            endpoint: None,
            scope: None,
            cred: GcsCredentials::Adc {
                service_account: None,
            },
        })
    }

    #[test]
    fn spec_round_trips_through_the_documented_request_body() {
        let s3 = s3_spec();
        let json = serde_json::to_value(&s3).unwrap();
        assert_eq!(json["provider"], "s3");
        assert_eq!(json["provider_config"]["bucket"], "corp-lakehouse");
        assert_eq!(json["provider_config"]["cred"]["type"], "iam");
        assert_eq!(serde_json::from_value::<SourceSpec>(json).unwrap(), s3);

        let gcs = gcs_spec();
        let json = serde_json::to_value(&gcs).unwrap();
        assert_eq!(json["provider"], "gcs");
        assert_eq!(json["provider_config"]["bucket"], "corp-lakehouse-gcs");
        assert_eq!(json["provider_config"]["cred"]["type"], "adc");
        assert_eq!(serde_json::from_value::<SourceSpec>(json).unwrap(), gcs);

        let fs = SourceSpec::Fs(FsProviderConfig {
            root: "/tmp/tarn-data".into(),
        });
        let json = serde_json::to_value(&fs).unwrap();
        assert_eq!(json["provider"], "fs");
        assert_eq!(json["provider_config"]["root"], "/tmp/tarn-data");
        assert_eq!(serde_json::from_value::<SourceSpec>(json).unwrap(), fs);

        let json = serde_json::to_value(&SourceSpec::Ram).unwrap();
        assert_eq!(json, serde_json::json!({"provider": "ram"}));
        assert_eq!(
            serde_json::from_value::<SourceSpec>(json).unwrap(),
            SourceSpec::Ram
        );
    }

    #[test]
    fn spec_validation_rejects_empty_required_fields() {
        assert_eq!(s3_spec().validate(), Ok(()));

        let empty_bucket = SourceSpec::S3(S3ProviderConfig {
            bucket: "  ".into(),
            base_path: String::new(),
            region: None,
            endpoint: None,
            force_path_style: false,
            cred: Credentials::Iam,
        });
        assert_eq!(empty_bucket.validate(), Err(InvalidSpec::Bucket));

        let blank_keys = SourceSpec::S3(S3ProviderConfig {
            bucket: "corp-lakehouse".into(),
            base_path: String::new(),
            region: None,
            endpoint: None,
            force_path_style: false,
            cred: Credentials::Static {
                access_key_id: "  ".into(),
                secret_access_key: String::new(),
                session_token: None,
            },
        });
        assert_eq!(blank_keys.validate(), Err(InvalidSpec::StaticCredential));

        let empty_root = SourceSpec::Fs(FsProviderConfig {
            root: String::new(),
        });
        assert_eq!(empty_root.validate(), Err(InvalidSpec::Root));
        assert_eq!(SourceSpec::Ram.validate(), Ok(()));
    }

    #[test]
    fn gcs_spec_validation_rejects_invalid_fields() {
        assert_eq!(gcs_spec().validate(), Ok(()));

        let empty_gcs_bucket = SourceSpec::Gcs(GcsProviderConfig {
            bucket: "a/b".into(),
            base_path: String::new(),
            endpoint: None,
            scope: None,
            cred: GcsCredentials::Anonymous,
        });
        assert_eq!(empty_gcs_bucket.validate(), Err(InvalidSpec::Bucket));

        let blank_adc_sa = SourceSpec::Gcs(GcsProviderConfig {
            bucket: "corp-lakehouse-gcs".into(),
            base_path: String::new(),
            endpoint: None,
            scope: None,
            cred: GcsCredentials::Adc {
                service_account: Some("   ".into()),
            },
        });
        assert_eq!(
            blank_adc_sa.validate(),
            Err(InvalidSpec::GcsAdcServiceAccount)
        );

        let bad_gcs_sa_cases = [
            GcsCredentials::ServiceAccount {
                key: None,
                key_path: None,
            },
            GcsCredentials::ServiceAccount {
                key: Some(r#"{"type":"service_account"}"#.into()),
                key_path: Some("/tmp/sa.json".into()),
            },
            GcsCredentials::ServiceAccount {
                key: Some("not-json".into()),
                key_path: None,
            },
            GcsCredentials::ServiceAccount {
                key: Some("[1,2,3]".into()),
                key_path: None,
            },
            GcsCredentials::ServiceAccount {
                key: None,
                key_path: Some("   ".into()),
            },
        ];
        for cred in bad_gcs_sa_cases {
            let spec = SourceSpec::Gcs(GcsProviderConfig {
                bucket: "corp-lakehouse-gcs".into(),
                base_path: String::new(),
                endpoint: None,
                scope: None,
                cred,
            });
            assert_eq!(spec.validate(), Err(InvalidSpec::GcsServiceAccount));
        }

        let valid_gcs_key = SourceSpec::Gcs(GcsProviderConfig {
            bucket: "corp-lakehouse-gcs".into(),
            base_path: String::new(),
            endpoint: None,
            scope: None,
            cred: GcsCredentials::ServiceAccount {
                key: Some(r#"{"type":"service_account","client_email":"sa@proj.iam"}"#.into()),
                key_path: None,
            },
        });
        assert_eq!(valid_gcs_key.validate(), Ok(()));

        let valid_gcs_path = SourceSpec::Gcs(GcsProviderConfig {
            bucket: "corp-lakehouse-gcs".into(),
            base_path: String::new(),
            endpoint: None,
            scope: None,
            cred: GcsCredentials::ServiceAccount {
                key: None,
                key_path: Some("/etc/tarn/gcs-sa.json".into()),
            },
        });
        assert_eq!(valid_gcs_path.validate(), Ok(()));
    }

    #[test]
    fn spec_debug_output_does_not_contain_secrets() {
        let spec = SourceSpec::S3(S3ProviderConfig {
            bucket: "corp-lakehouse".into(),
            base_path: String::new(),
            region: None,
            endpoint: None,
            force_path_style: false,
            cred: Credentials::Static {
                access_key_id: "access-secret".into(),
                secret_access_key: "key-secret".into(),
                session_token: Some("token-secret".into()),
            },
        });
        let debug = format!("{spec:?}");
        assert!(!debug.contains("access-secret"));
        assert!(!debug.contains("key-secret"));
        assert!(!debug.contains("token-secret"));
        assert!(debug.contains("static"));

        let gcs_spec = SourceSpec::Gcs(GcsProviderConfig {
            bucket: "corp-lakehouse-gcs".into(),
            base_path: String::new(),
            endpoint: None,
            scope: None,
            cred: GcsCredentials::ServiceAccount {
                key: Some(r#"{"private_key":"super-secret-pem-key"}"#.into()),
                key_path: None,
            },
        });
        let gcs_debug = format!("{gcs_spec:?}");
        assert!(!gcs_debug.contains("super-secret-pem-key"));
        assert!(gcs_debug.contains("service_account"));
    }

    #[test]
    fn unknown_credential_types_are_rejected() {
        // `sealed` used to be a catalog-internal storage form; the schema is
        // closed, so no client type outside the documented variants exists.
        let json = serde_json::json!({"type": "sealed", "blob": "tarnenc:v1:static:k1:AAAA"});
        assert!(serde_json::from_value::<Credentials>(json.clone()).is_err());
        assert!(serde_json::from_value::<GcsCredentials>(json).is_err());
        assert!(serde_json::from_value::<Credentials>(serde_json::json!({"type": "iam"})).is_ok());
        assert!(
            serde_json::from_value::<GcsCredentials>(serde_json::json!({"type": "adc"})).is_ok()
        );
    }
}
