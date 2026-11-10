use std::fmt;
use std::str::FromStr;

use percent_encoding::{AsciiSet, NON_ALPHANUMERIC, percent_decode_str, utf8_percent_encode};
use serde::{Deserialize, Serialize};

/// Bytes escaped in control-plane object-key components.
///
/// Escaping every non-alphanumeric byte makes keys deterministic and prevents a
/// Source name or Mount path from introducing extra object-key segments.
const KEY_COMPONENT: &AsciiSet = &NON_ALPHANUMERIC
    .remove(b'-')
    .remove(b'_')
    .remove(b'.')
    .remove(b'~');

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(
    tag = "provider",
    content = "provider_config",
    rename_all = "snake_case"
)]
pub enum SourceSpec {
    /// S3 and S3-compatible object storage (AWS S3, `MinIO`, OSS, R2, ...).
    S3(S3ProviderConfig),
    /// A local filesystem directory. Catalog writers are serialized with a
    /// host-wide file lock; sharing the root across hosts is not supported.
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
            Self::Fs(_) => "fs",
            Self::Ram => "ram",
        }
    }

    /// Validate semantic requirements that serde cannot express, so invalid
    /// configurations fail before any storage is touched.
    ///
    /// Accepts `Credentials::Sealed`: it is the stored form of static
    /// credentials and records are validated after decoding. Rejecting it at
    /// the API and configuration boundaries is those boundaries' job (the
    /// operator builder and config validation).
    ///
    /// # Errors
    /// Returns an error for an empty bucket/root, blank static credentials or
    /// a sealed blob missing its payload.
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
                    Credentials::Sealed { blob } => {
                        if blob.trim().is_empty() {
                            return Err(InvalidSpec::Sealed);
                        }
                    }
                    Credentials::Iam | Credentials::Anonymous => {}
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

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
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

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct FsProviderConfig {
    /// Local directory that holds the objects, created on demand.
    pub root: String,
}

#[derive(Clone, Deserialize, Eq, PartialEq, Serialize)]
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
    /// Opaque blob produced by the credentials vault
    /// ([`tarn_core::vault`](crate::vault)): the catalog's storage-internal
    /// form of static credentials. Never accepted as API or config input.
    Sealed {
        blob: String,
    },
}

impl Credentials {
    #[must_use]
    pub const fn kind(&self) -> &'static str {
        match self {
            Self::Iam => "iam",
            Self::Static { .. } => "static",
            Self::Anonymous => "anonymous",
            Self::Sealed { .. } => "sealed",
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

    #[must_use]
    pub fn key_component(&self) -> String {
        utf8_percent_encode(self.as_str(), KEY_COMPONENT).to_string()
    }

    /// Rebuild a validated name from its percent-encoded key component, the
    /// inverse of [`SourceName::key_component`].
    ///
    /// # Errors
    /// Returns `InvalidName::Source` when the component is not valid UTF-8 or
    /// does not decode to a valid Source name.
    pub fn from_key_component(component: &str) -> Result<Self, InvalidName> {
        let decoded = percent_decode_str(component)
            .decode_utf8()
            .map_err(|_| InvalidName::Source)?;
        Self::new(decoded.into_owned())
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
    #[error("cred.type = sealed must carry a non-empty blob")]
    Sealed,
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
    }

    #[test]
    fn key_components_round_trip_through_encoding() {
        for name in ["s3-prod", "s3-prod_01.backup"] {
            let name = SourceName::new(name).unwrap();
            assert_eq!(
                SourceName::from_key_component(&name.key_component()).as_ref(),
                Ok(&name)
            );
        }
        // A component that decodes to an invalid name is rejected.
        assert_eq!(
            SourceName::from_key_component("%E8%B4%A2%E5%8A%A1"),
            Err(InvalidName::Source)
        );
        assert_eq!(
            SourceName::from_key_component("a%2Fb"),
            Err(InvalidName::Source)
        );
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

    #[test]
    fn spec_round_trips_through_the_documented_request_body() {
        let s3 = s3_spec();
        let json = serde_json::to_value(&s3).unwrap();
        assert_eq!(json["provider"], "s3");
        assert_eq!(json["provider_config"]["bucket"], "corp-lakehouse");
        assert_eq!(json["provider_config"]["cred"]["type"], "iam");
        assert_eq!(serde_json::from_value::<SourceSpec>(json).unwrap(), s3);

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
    }

    #[test]
    fn sealed_credentials_round_trip_and_stay_opaque() {
        let blob = "tarnenc:v1:static:k1:AAAA";
        let cred = Credentials::Sealed { blob: blob.into() };
        let json = serde_json::to_value(&cred).unwrap();
        assert_eq!(json["type"], "sealed");
        assert_eq!(json["blob"], blob);
        assert_eq!(serde_json::from_value::<Credentials>(json).unwrap(), cred);

        // The Debug impl reports the kind only, never the blob.
        let spec = SourceSpec::S3(S3ProviderConfig {
            bucket: "corp-lakehouse".into(),
            base_path: String::new(),
            region: None,
            endpoint: None,
            force_path_style: false,
            cred: cred.clone(),
        });
        assert!(!format!("{spec:?}").contains(blob));

        // Validation accepts the stored form but not an emptied blob.
        assert_eq!(spec.validate(), Ok(()));
        let emptied = SourceSpec::S3(S3ProviderConfig {
            cred: Credentials::Sealed { blob: "  ".into() },
            ..S3ProviderConfig {
                bucket: "corp-lakehouse".into(),
                base_path: String::new(),
                region: None,
                endpoint: None,
                force_path_style: false,
                cred,
            }
        });
        assert_eq!(emptied.validate(), Err(InvalidSpec::Sealed));
    }
}
