use std::fmt;
use std::str::FromStr;

use percent_encoding::{AsciiSet, NON_ALPHANUMERIC, utf8_percent_encode};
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

#[derive(Clone, Debug, Deserialize, Eq, Hash, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Provider {
    S3,
}

impl Provider {
    #[must_use]
    pub const fn as_str(&self) -> &'static str {
        match self {
            Self::S3 => "s3",
        }
    }
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct SourceSpec {
    pub provider: Provider,
    pub provider_config: ProviderConfig,
}

#[derive(Clone, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ProviderConfig {
    pub bucket: String,
    #[serde(default)]
    pub base_path: String,
    pub region: Option<String>,
    pub endpoint: Option<String>,
    #[serde(default)]
    pub force_path_style: bool,
    pub cred: Credentials,
}

impl fmt::Debug for ProviderConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ProviderConfig")
            .field("bucket", &self.bucket)
            .field("base_path", &self.base_path)
            .field("region", &self.region)
            .field("endpoint", &self.endpoint)
            .field("force_path_style", &self.force_path_style)
            .field("cred", &self.cred.kind())
            .finish_non_exhaustive()
    }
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

    #[must_use]
    pub fn key_component(&self) -> String {
        utf8_percent_encode(self.as_str(), KEY_COMPONENT).to_string()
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
    fn credential_debug_output_does_not_contain_secrets() {
        let credentials = Credentials::Static {
            access_key_id: "access-secret".into(),
            secret_access_key: "key-secret".into(),
            session_token: Some("token-secret".into()),
        };
        let debug = format!("{credentials:?}");
        assert_eq!(debug, "Credentials(\"static\")");
        assert!(!debug.contains("secret"));
    }
}
