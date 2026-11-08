//! The frozen logical-configuration vocabulary shared by the training
//! artifact and the TIDX `VectorConfig` section (TIDX design §6.4).
//!
//! Every enum carries its on-disk code explicitly; decoding never
//! transmutes but matches codes so unknown values are rejected as
//! unsupported instead of reinterpreted.

/// Unknown enum codes in persisted components.
#[derive(Clone, Copy, Debug, Eq, PartialEq, thiserror::Error)]
#[error("unknown code {code} for {field}")]
pub struct UnknownCode {
    pub field: &'static str,
    pub code: u64,
}

/// Distance/similarity metric of the index.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(u8)]
pub enum Metric {
    /// Squared Euclidean distance; smaller is better. No normalization.
    SquaredL2 = 0,
    /// Inner product; larger is better. Cosine is encoded as inner product
    /// over unit-normalized vectors (`Normalization::UnitL2`).
    InnerProduct = 1,
}

impl Metric {
    pub const FIELD: &'static str = "metric";

    /// Decode the on-disk code.
    ///
    /// # Errors
    /// [`UnknownCode`] for values this version does not define.
    pub fn from_code(code: u8) -> Result<Self, UnknownCode> {
        match code {
            0 => Ok(Self::SquaredL2),
            1 => Ok(Self::InnerProduct),
            other => Err(UnknownCode {
                field: Self::FIELD,
                code: u64::from(other),
            }),
        }
    }

    #[must_use]
    pub const fn code(self) -> u8 {
        self as u8
    }
}

impl From<Metric> for crate::rabitq::Metric {
    fn from(metric: Metric) -> Self {
        match metric {
            Metric::SquaredL2 => Self::SquaredL2,
            Metric::InnerProduct => Self::InnerProduct,
        }
    }
}

/// Preprocessing applied before the rotation.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(u8)]
pub enum Normalization {
    /// Store and query vectors unchanged (plain L2 / IP).
    None = 0,
    /// Divide every nonzero vector and query by its L2 norm (cosine).
    UnitL2 = 1,
}

impl Normalization {
    pub const FIELD: &'static str = "normalization";

    /// Decode the on-disk code.
    ///
    /// # Errors
    /// [`UnknownCode`] for values this version does not define.
    pub fn from_code(code: u8) -> Result<Self, UnknownCode> {
        match code {
            0 => Ok(Self::None),
            1 => Ok(Self::UnitL2),
            other => Err(UnknownCode {
                field: Self::FIELD,
                code: u64::from(other),
            }),
        }
    }

    #[must_use]
    pub const fn code(self) -> u8 {
        self as u8
    }
}

/// What happens to vectors the metric's quantization path cannot encode.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(u8)]
pub enum ZeroVectorPolicy {
    /// Files containing unencodable vectors fall back to whole-file scan
    /// under TIDX coverage; zero-norm queries fall back to scan.
    RawScanFallback = 0,
}

impl ZeroVectorPolicy {
    pub const FIELD: &'static str = "zero_vector_policy";

    /// Decode the on-disk code.
    ///
    /// # Errors
    /// [`UnknownCode`] for values this version does not define.
    pub fn from_code(code: u8) -> Result<Self, UnknownCode> {
        match code {
            0 => Ok(Self::RawScanFallback),
            other => Err(UnknownCode {
                field: Self::FIELD,
                code: u64::from(other),
            }),
        }
    }

    #[must_use]
    pub const fn code(self) -> u8 {
        self as u8
    }
}

/// How rows are assigned to clusters; the value also freezes the
/// deterministic tie-break.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(u8)]
pub enum AssignmentRule {
    /// Minimize the metric's objective; exact ties go to the lowest
    /// global cluster id.
    LowestClusterId = 0,
}

impl AssignmentRule {
    pub const FIELD: &'static str = "assignment_rule";

    /// Decode the on-disk code.
    ///
    /// # Errors
    /// [`UnknownCode`] for values this version does not define.
    pub fn from_code(code: u8) -> Result<Self, UnknownCode> {
        match code {
            0 => Ok(Self::LowestClusterId),
            other => Err(UnknownCode {
                field: Self::FIELD,
                code: u64::from(other),
            }),
        }
    }

    #[must_use]
    pub const fn code(self) -> u8 {
        self as u8
    }
}

/// How queries pick probe clusters.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(u16)]
pub enum SelectionRule {
    /// L2 minimizes `||q-c||²` (equivalently maximizes `2*dot(q,c) -
    /// ||c||²`); IP/cosine maximize `dot(q,c)` over their declared
    /// training conventions.
    MetricSpecificV1 = 1,
}

impl SelectionRule {
    pub const FIELD: &'static str = "selection_rule";

    /// Decode the on-disk code.
    ///
    /// # Errors
    /// [`UnknownCode`] for values this version does not define.
    pub fn from_code(code: u16) -> Result<Self, UnknownCode> {
        match code {
            1 => Ok(Self::MetricSpecificV1),
            other => Err(UnknownCode {
                field: Self::FIELD,
                code: u64::from(other),
            }),
        }
    }

    #[must_use]
    pub const fn code(self) -> u16 {
        self as u16
    }
}

/// Quantization algorithm.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(u8)]
pub enum QuantizerKind {
    /// One-bit `RaBitQ` with unquantized queries.
    RaBitQ1 = 0,
}

impl QuantizerKind {
    pub const FIELD: &'static str = "quantizer_kind";

    /// Decode the on-disk code.
    ///
    /// # Errors
    /// [`UnknownCode`] for values this version does not define.
    pub fn from_code(code: u8) -> Result<Self, UnknownCode> {
        match code {
            0 => Ok(Self::RaBitQ1),
            other => Err(UnknownCode {
                field: Self::FIELD,
                code: u64::from(other),
            }),
        }
    }

    #[must_use]
    pub const fn code(self) -> u8 {
        self as u8
    }
}

/// Code byte layout inside chunks.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(u8)]
pub enum CodeLayout {
    /// Row-major packed signs, least significant bit first, tail bits zero.
    RowMajorLsb = 0,
}

impl CodeLayout {
    pub const FIELD: &'static str = "code_layout";

    /// Decode the on-disk code.
    ///
    /// # Errors
    /// [`UnknownCode`] for values this version does not define.
    pub fn from_code(code: u8) -> Result<Self, UnknownCode> {
        match code {
            0 => Ok(Self::RowMajorLsb),
            other => Err(UnknownCode {
                field: Self::FIELD,
                code: u64::from(other),
            }),
        }
    }

    #[must_use]
    pub const fn code(self) -> u8 {
        self as u8
    }
}

/// Per-vector factor encoding.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(u16)]
pub enum FactorCodec {
    /// Two little-endian `f32` values per row: `[bias, multiplier]`.
    F32BiasMultiplierSoa = 0,
}

impl FactorCodec {
    pub const FIELD: &'static str = "factor_codec";

    /// Decode the on-disk code.
    ///
    /// # Errors
    /// [`UnknownCode`] for values this version does not define.
    pub fn from_code(code: u16) -> Result<Self, UnknownCode> {
        match code {
            0 => Ok(Self::F32BiasMultiplierSoa),
            other => Err(UnknownCode {
                field: Self::FIELD,
                code: u64::from(other),
            }),
        }
    }

    #[must_use]
    pub const fn code(self) -> u16 {
        self as u16
    }
}

/// Locator payload encoding.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(u16)]
pub enum LocatorCodec {
    /// Two little-endian `u32` per row: source file id (segment-local) and
    /// physical row offset. Source files above `2^32` physical rows fall
    /// back to scan rather than truncating.
    FileU32RowU32 = 0,
}

impl LocatorCodec {
    pub const FIELD: &'static str = "locator_codec";

    /// Decode the on-disk code.
    ///
    /// # Errors
    /// [`UnknownCode`] for values this version does not define.
    pub fn from_code(code: u16) -> Result<Self, UnknownCode> {
        match code {
            0 => Ok(Self::FileU32RowU32),
            other => Err(UnknownCode {
                field: Self::FIELD,
                code: u64::from(other),
            }),
        }
    }

    #[must_use]
    pub const fn code(self) -> u16 {
        self as u16
    }
}

/// How the stored rotation matrix was produced. The stored matrix is
/// authoritative either way; the kind only declares provenance, and the
/// reader verifies an `Identity` matrix is exactly the identity.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(u8)]
pub enum TransformKind {
    /// The identity transform; the stored matrix must equal the exact
    /// identity. Used by tests and rotation-free reference builds.
    Identity = 0,
    /// A dense row-major orthogonal `f32` matrix applied as
    /// `y[i] = sum_j R[i][j] * v[j]` after metric preprocessing.
    DenseF32RowMajor = 1,
}

impl TransformKind {
    pub const FIELD: &'static str = "transform_kind";

    /// Decode the on-disk code.
    ///
    /// # Errors
    /// [`UnknownCode`] for values this version does not define.
    pub fn from_code(code: u8) -> Result<Self, UnknownCode> {
        match code {
            0 => Ok(Self::Identity),
            1 => Ok(Self::DenseF32RowMajor),
            other => Err(UnknownCode {
                field: Self::FIELD,
                code: u64::from(other),
            }),
        }
    }

    #[must_use]
    pub const fn code(self) -> u8 {
        self as u8
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn codes_round_trip() {
        for metric in [Metric::SquaredL2, Metric::InnerProduct] {
            assert_eq!(Metric::from_code(metric.code()).unwrap(), metric);
        }
        assert!(Metric::from_code(2).is_err());
        assert!(Normalization::from_code(2).is_err());
        assert!(ZeroVectorPolicy::from_code(1).is_err());
        assert!(AssignmentRule::from_code(1).is_err());
        assert!(SelectionRule::from_code(2).is_err());
        assert!(QuantizerKind::from_code(1).is_err());
        assert!(CodeLayout::from_code(1).is_err());
        assert!(FactorCodec::from_code(1).is_err());
        assert!(LocatorCodec::from_code(1).is_err());
        assert!(TransformKind::from_code(2).is_err());
    }

    #[test]
    fn metric_maps_to_the_quantizer_vocabulary() {
        let converted: crate::rabitq::Metric = Metric::InnerProduct.into();
        assert_eq!(converted, crate::rabitq::Metric::InnerProduct);
    }
}
