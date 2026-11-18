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

/// Generate one configuration vocabulary enum with its on-disk code: the
/// enum itself, the wire-field name, `from_code` (unknown codes refused,
/// never defaulted) and `code`. The codes are hand-pinned literals in the
/// invocation, so the numbering is frozen at the definition site.
macro_rules! coded_enum {
    (
        $(#[$doc:meta])*
        $name:ident, $wire:ident, $field:literal, {
            $($(#[$vdoc:meta])* $variant:ident = $code:literal),* $(,)?
        }
    ) => {
        $(#[$doc])*
        #[derive(Clone, Copy, Debug, Eq, PartialEq)]
        #[repr($wire)]
        pub enum $name {
            $($(#[$vdoc])* $variant = $code,)*
        }

        impl $name {
            pub const FIELD: &'static str = $field;

            /// Decode the on-disk code.
            ///
            /// # Errors
            /// [`UnknownCode`] for values this version does not define.
            pub fn from_code(code: $wire) -> Result<Self, UnknownCode> {
                match code {
                    $($code => Ok(Self::$variant),)*
                    other => Err(UnknownCode {
                        field: Self::FIELD,
                        code: u64::from(other),
                    }),
                }
            }

            #[must_use]
            pub const fn code(self) -> $wire {
                self as $wire
            }
        }
    };
}

coded_enum!(
/// Distance/similarity metric of the index.
Metric, u8, "metric", {
/// Squared Euclidean distance; smaller is better. No normalization.
SquaredL2 = 0,
/// Inner product; larger is better. Cosine is encoded as inner product
/// over unit-normalized vectors (`Normalization::UnitL2`).
InnerProduct = 1,
});

impl From<Metric> for crate::rabitq::Metric {
    fn from(metric: Metric) -> Self {
        match metric {
            Metric::SquaredL2 => Self::SquaredL2,
            Metric::InnerProduct => Self::InnerProduct,
        }
    }
}

coded_enum!(
/// Preprocessing applied before the rotation.
Normalization, u8, "normalization", {
/// Store and query vectors unchanged (plain L2 / IP).
None = 0,
/// Divide every nonzero vector and query by its L2 norm (cosine).
UnitL2 = 1,
});

coded_enum!(
/// What happens to vectors the metric's quantization path cannot encode.
ZeroVectorPolicy, u8, "zero_vector_policy", {
/// Files containing unencodable vectors fall back to whole-file scan
/// under TIDX coverage; zero-norm queries fall back to scan.
RawScanFallback = 0,
});

coded_enum!(
/// How rows are assigned to clusters; the value also freezes the
/// deterministic tie-break.
AssignmentRule, u8, "assignment_rule", {
/// Minimize the metric's objective; exact ties go to the lowest
/// global cluster id.
LowestClusterId = 0,
});

coded_enum!(
/// How queries pick probe clusters.
SelectionRule, u16, "selection_rule", {
/// L2 minimizes `||q-c||²` (equivalently maximizes `2*dot(q,c) -
/// ||c||²`); IP/cosine maximize `dot(q,c)` over their declared
/// training conventions.
MetricSpecificV1 = 1,
});

coded_enum!(
/// Quantization algorithm.
QuantizerKind, u8, "quantizer_kind", {
/// One-bit `RaBitQ` with unquantized queries.
RaBitQ1 = 0,
});

coded_enum!(
/// The per-chunk refine (refine) block's encoding, declared by
/// `VectorConfig`'s `refine_encoding` byte. The coarse stage's
/// [`QuantizerKind`] stays one-bit; this describes only the second
/// extent that re-scores retained candidates (search design §14.5).
RefineEncoding, u8, "refine_encoding", {
/// Signed 8-bit scalar quantization of the rotated residual with a
/// per-vector scale: one signed byte per dimension plus one `f32`
/// scale per row in the refine block (`crates/tarn-index/src/rabitq.rs`).
Sq8ResidualScale = 1,
});

coded_enum!(
/// Code byte layout inside chunks.
CodeLayout, u8, "code_layout", {
/// Row-major packed signs, least significant bit first, tail bits zero.
RowMajorLsb = 0,
});

coded_enum!(
/// Per-vector factor encoding.
FactorCodec, u16, "factor_codec", {
/// Two little-endian `f32` values per row: `[bias, multiplier]`.
F32BiasMultiplierSoa = 0,
});

coded_enum!(
/// Locator payload encoding.
LocatorCodec, u16, "locator_codec", {
/// Two little-endian `u32` per row: source file id (segment-local) and
/// physical row offset. Source files above `2^32` physical rows fall
/// back to scan rather than truncating.
FileU32RowU32 = 0,
});

coded_enum!(
/// How the stored rotation matrix was produced. The stored matrix is
/// authoritative either way; the kind only declares provenance, and the
/// reader verifies an `Identity` matrix is exactly the identity.
TransformKind, u8, "transform_kind", {
/// The identity transform; the stored matrix must equal the exact
/// identity. Used by tests and rotation-free reference builds.
Identity = 0,
/// A dense row-major orthogonal `f32` matrix applied as
/// `y[i] = sum_j R[i][j] * v[j]` after metric preprocessing.
DenseF32RowMajor = 1,
});

#[cfg(test)]
mod tests {
    use super::*;

    /// Unknown wire codes must be rejected, never defaulted: every codec
    /// reads these values from untrusted object bytes. The numbering itself
    /// is pinned by the frozen format fixtures.
    #[test]
    fn unknown_codes_are_rejected() {
        assert!(Metric::from_code(2).is_err());
        assert!(Normalization::from_code(2).is_err());
        assert!(ZeroVectorPolicy::from_code(1).is_err());
        assert!(AssignmentRule::from_code(1).is_err());
        assert!(SelectionRule::from_code(2).is_err());
        assert!(QuantizerKind::from_code(1).is_err());
        assert!(QuantizerKind::from_code(2).is_err());
        assert!(RefineEncoding::from_code(0).is_err());
        assert!(RefineEncoding::from_code(2).is_err());
        assert!(CodeLayout::from_code(1).is_err());
        assert!(FactorCodec::from_code(1).is_err());
        assert!(LocatorCodec::from_code(1).is_err());
        assert!(TransformKind::from_code(2).is_err());
    }

    /// Every enum's code<->variant mapping is frozen wire format: the
    /// numbers are hand-pinned literals, so a consistent 0<->1 swap in the
    /// match arms (which the derive-style discriminants would hide) goes
    /// red instead of silently relabeling every written artifact.
    #[test]
    fn code_tables_are_frozen() {
        let metric = [(Metric::SquaredL2, 0_u8), (Metric::InnerProduct, 1)];
        for (variant, code) in metric {
            assert_eq!(variant.code(), code, "{variant:?}");
            assert_eq!(Metric::from_code(code), Ok(variant));
        }

        let normalization = [(Normalization::None, 0_u8), (Normalization::UnitL2, 1)];
        for (variant, code) in normalization {
            assert_eq!(variant.code(), code, "{variant:?}");
            assert_eq!(Normalization::from_code(code), Ok(variant));
        }

        assert_eq!(ZeroVectorPolicy::RawScanFallback.code(), 0_u8);
        assert_eq!(
            ZeroVectorPolicy::from_code(0),
            Ok(ZeroVectorPolicy::RawScanFallback)
        );

        assert_eq!(AssignmentRule::LowestClusterId.code(), 0_u8);
        assert_eq!(
            AssignmentRule::from_code(0),
            Ok(AssignmentRule::LowestClusterId)
        );

        // The only defined rule carries code 1, and 0 is not a valid code:
        // pinning both directions freezes the u16 numbering as written.
        assert_eq!(SelectionRule::MetricSpecificV1.code(), 1_u16);
        assert_eq!(
            SelectionRule::from_code(1),
            Ok(SelectionRule::MetricSpecificV1)
        );
        assert!(SelectionRule::from_code(0).is_err());

        assert_eq!(QuantizerKind::RaBitQ1.code(), 0_u8);
        assert_eq!(QuantizerKind::from_code(0), Ok(QuantizerKind::RaBitQ1));

        // Like SelectionRule, the only defined refine encoding carries code
        // 1, and 0 is not a valid code: pinning both directions freezes the
        // u8 numbering as written.
        assert_eq!(RefineEncoding::Sq8ResidualScale.code(), 1_u8);
        assert_eq!(
            RefineEncoding::from_code(1),
            Ok(RefineEncoding::Sq8ResidualScale)
        );

        assert_eq!(CodeLayout::RowMajorLsb.code(), 0_u8);
        assert_eq!(CodeLayout::from_code(0), Ok(CodeLayout::RowMajorLsb));

        assert_eq!(FactorCodec::F32BiasMultiplierSoa.code(), 0_u16);
        assert_eq!(
            FactorCodec::from_code(0),
            Ok(FactorCodec::F32BiasMultiplierSoa)
        );

        assert_eq!(LocatorCodec::FileU32RowU32.code(), 0_u16);
        assert_eq!(LocatorCodec::from_code(0), Ok(LocatorCodec::FileU32RowU32));

        let transform = [
            (TransformKind::Identity, 0_u8),
            (TransformKind::DenseF32RowMajor, 1),
        ];
        for (variant, code) in transform {
            assert_eq!(variant.code(), code, "{variant:?}");
            assert_eq!(TransformKind::from_code(code), Ok(variant));
        }
    }
}
