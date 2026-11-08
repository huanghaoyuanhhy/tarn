//! Static `RANGE_UNIFORM` cluster routing (index build design §8.4).
//!
//! Clusters are assigned to logical segment partitions by arithmetic that
//! is frozen before Map encoding starts:
//!
//! ```text
//! segment_ordinal(c) = floor(c*S/K), 0 <= c < K
//! start(j) = ceil(j*K/S)
//! end(j)   = ceil((j+1)*K/S)
//! ```
//!
//! Partition `j` owns exactly the cluster interval `[start(j), end(j))`.
//! Routing balances *centroid counts*, never row counts or bytes: a skewed
//! huge cluster still coexists with its partition's other clusters and
//! streams out as multiple bounded chunks. The ordinal is a routing
//! coordinate only — the immutable object for a non-empty ordinal is
//! identified by its own UUID ([`crate::identity::SegmentId`]).

use std::collections::BTreeSet;

/// Version of the routing arithmetic and of the inline `cluster_routing`
/// structure the index meta publishes.
pub const ROUTING_VERSION: u16 = 1;

/// The only routing strategy of the first implementation.
pub const RANGE_UNIFORM: &str = "RANGE_UNIFORM";

/// Invalid routing parameters, ordinal declarations or partition splits.
#[derive(Clone, Copy, Debug, Eq, PartialEq, thiserror::Error)]
pub enum RoutingError {
    #[error("routing requires 1 <= S <= K, got K={k}, S={s}")]
    InvalidShape { k: u32, s: u32 },
    #[error("ordinal {ordinal} is outside [0, {num_segments})")]
    OrdinalOutOfRange { ordinal: u32, num_segments: u32 },
    #[error("ordinal {ordinal} appears more than once")]
    DuplicateOrdinal { ordinal: u32 },
    #[error(
        "ordinals {missing_start}..{missing_end} are neither declared empty nor covered by a segment"
    )]
    UncoveredOrdinals {
        missing_start: u32,
        missing_end: u32,
    },
    #[error("ordinal {ordinal} is declared empty but a segment claims it")]
    EmptyOrdinalWithSegment { ordinal: u32 },
}

/// The frozen `K -> S` routing table. Copyable because it is just the two
/// frozen parameters; every query is computed arithmetically.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ClusterRouting {
    num_clusters: u32,
    num_segments: u32,
}

impl ClusterRouting {
    /// Freeze routing for `K` global clusters and `S` logical partitions.
    ///
    /// # Errors
    /// [`RoutingError::InvalidShape`] unless `1 <= S <= K`.
    pub fn new(num_clusters: u32, num_segments: u32) -> Result<Self, RoutingError> {
        if num_clusters == 0 || num_segments == 0 || num_segments > num_clusters {
            return Err(RoutingError::InvalidShape {
                k: num_clusters,
                s: num_segments,
            });
        }
        Ok(Self {
            num_clusters,
            num_segments,
        })
    }

    /// Frozen global cluster count `K`.
    #[must_use]
    pub const fn num_clusters(&self) -> u32 {
        self.num_clusters
    }

    /// Frozen logical partition count `S`.
    #[must_use]
    pub const fn num_segments(&self) -> u32 {
        self.num_segments
    }

    /// The owning partition of global cluster `c`: `floor(c*S/K)`.
    ///
    /// # Panics
    /// Panics only for `c >= K`, which every producer must guarantee; the
    /// conversion-free `u64` arithmetic itself cannot overflow because
    /// `K, S <= u32::MAX`.
    #[must_use]
    pub fn ordinal(&self, cluster: u32) -> u32 {
        assert!(
            cluster < self.num_clusters,
            "cluster {cluster} out of range"
        );
        let quotient =
            u64::from(cluster) * u64::from(self.num_segments) / u64::from(self.num_clusters);
        // cluster < K implies quotient < S <= u32::MAX.
        u32::try_from(quotient).expect("quotient below S fits u32")
    }

    /// `start(j) = ceil(j*K/S)`: the first global cluster of partition `j`.
    #[must_use]
    pub fn interval_start(&self, ordinal: u32) -> u32 {
        Self::ceil_mul_div(ordinal, self.num_clusters, self.num_segments)
    }

    /// `end(j) = ceil((j+1)*K/S)`: one past the last global cluster of
    /// partition `j`.
    #[must_use]
    pub fn interval_end(&self, ordinal: u32) -> u32 {
        Self::ceil_mul_div(ordinal + 1, self.num_clusters, self.num_segments)
    }

    /// How many global clusters partition `j` owns (including empty ones).
    #[must_use]
    pub fn interval_len(&self, ordinal: u32) -> u32 {
        self.interval_end(ordinal) - self.interval_start(ordinal)
    }

    /// Map a cluster inside partition `j` back to its global id.
    ///
    /// # Errors
    /// [`RoutingError::OrdinalOutOfRange`] when `local` exceeds the
    /// partition's interval length.
    pub fn local_to_global(&self, ordinal: u32, local: u32) -> Result<u32, RoutingError> {
        if local >= self.interval_len(ordinal) {
            return Err(RoutingError::OrdinalOutOfRange {
                ordinal: local,
                num_segments: self.interval_len(ordinal),
            });
        }
        Ok(self.interval_start(ordinal) + local)
    }

    /// Map a global cluster to its local id inside its owning partition.
    ///
    /// # Errors
    /// [`RoutingError::OrdinalOutOfRange`] when `cluster >= K`.
    pub fn global_to_local(&self, cluster: u32) -> Result<u32, RoutingError> {
        if cluster >= self.num_clusters {
            return Err(RoutingError::OrdinalOutOfRange {
                ordinal: cluster,
                num_segments: self.num_clusters,
            });
        }
        Ok(cluster - self.interval_start(self.ordinal(cluster)))
    }

    /// Checked `(a * k + s - 1) / s` in `u64`: `a, k <= u32::MAX` keeps the
    /// product below `2^64`, so no widening beyond `u64` is needed.
    fn ceil_mul_div(a: u32, k: u32, s: u32) -> u32 {
        let numerator = u64::from(a) * u64::from(k) + u64::from(s) - 1;
        let quotient = numerator / u64::from(s);
        // ceil(a*k/s) <= k <= u32::MAX.
        u32::try_from(quotient).expect("ceil quotient within K fits u32")
    }
}

/// Which logical partitions of one generation hold no vectors. Together
/// with the published non-empty `segments[]` list this must exactly
/// partition `[0, S)`; a missing ordinal is corruption, not implicit
/// emptiness (index build design §8.4).
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SegmentAssignment {
    routing: ClusterRouting,
    empty: BTreeSet<u32>,
}

impl SegmentAssignment {
    /// Declare the empty ordinals of a generation. Empty partitions
    /// produce no TIDX object and are listed explicitly in the meta.
    ///
    /// # Errors
    /// Out-of-range or duplicated ordinals.
    pub fn new(
        routing: ClusterRouting,
        empty_ordinals: impl IntoIterator<Item = u32>,
    ) -> Result<Self, RoutingError> {
        let mut empty = BTreeSet::new();
        for ordinal in empty_ordinals {
            if ordinal >= routing.num_segments() {
                return Err(RoutingError::OrdinalOutOfRange {
                    ordinal,
                    num_segments: routing.num_segments(),
                });
            }
            if !empty.insert(ordinal) {
                return Err(RoutingError::DuplicateOrdinal { ordinal });
            }
        }
        Ok(Self { routing, empty })
    }

    /// The frozen routing.
    #[must_use]
    pub const fn routing(&self) -> &ClusterRouting {
        &self.routing
    }

    /// Whether the partition holds no vectors and must not open a TIDX.
    #[must_use]
    pub fn is_empty(&self, ordinal: u32) -> bool {
        self.empty.contains(&ordinal)
    }

    /// The declared empty ordinals, ascending.
    pub fn empty_ordinals(&self) -> impl Iterator<Item = u32> + '_ {
        self.empty.iter().copied()
    }

    /// Validate that a candidate set of non-empty ordinals (the `segments[]`
    /// entries of a published meta) is disjoint from the empty declaration
    /// and that both together cover `[0, S)` exactly.
    ///
    /// # Errors
    /// Duplicated or empty-claimed ordinals among `non_empty`, or gaps
    /// neither side covers.
    pub fn validate_partition(
        &self,
        non_empty: impl IntoIterator<Item = u32>,
    ) -> Result<(), RoutingError> {
        let mut covered = self.empty.clone();
        for ordinal in non_empty {
            if ordinal >= self.routing.num_segments() {
                return Err(RoutingError::OrdinalOutOfRange {
                    ordinal,
                    num_segments: self.routing.num_segments(),
                });
            }
            if self.empty.contains(&ordinal) {
                return Err(RoutingError::EmptyOrdinalWithSegment { ordinal });
            }
            if !covered.insert(ordinal) {
                return Err(RoutingError::DuplicateOrdinal { ordinal });
            }
        }
        // The covered set is a subset of [0, S); any gap is a missing entry.
        let mut expected = 0;
        for &ordinal in &covered {
            if ordinal != expected {
                return Err(RoutingError::UncoveredOrdinals {
                    missing_start: expected,
                    missing_end: ordinal,
                });
            }
            expected = ordinal + 1;
        }
        if expected != self.routing.num_segments() {
            return Err(RoutingError::UncoveredOrdinals {
                missing_start: expected,
                missing_end: self.routing.num_segments(),
            });
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Ordinal and interval views must agree for every cluster: the
    /// directory of a segment is built from the interval, and every row's
    /// ordinal comes from `floor(c*S/K)`.
    fn check_consistency(routing: ClusterRouting) {
        let k = routing.num_clusters();
        let mut start = 0;
        for j in 0..routing.num_segments() {
            assert_eq!(routing.interval_start(j), start);
            let end = routing.interval_end(j);
            assert!(
                end > start,
                "partition {j} empty for K={k} S={}",
                routing.num_segments()
            );
            for c in start..end {
                assert_eq!(routing.ordinal(c), j, "cluster {c} misrouted");
                assert_eq!(routing.global_to_local(c).unwrap(), c - start);
                assert_eq!(routing.local_to_global(j, c - start).unwrap(), c);
            }
            start = end;
        }
        assert_eq!(start, k, "intervals must partition [0, K)");
        // Local ids beyond the interval are rejected.
        assert!(
            routing
                .local_to_global(
                    routing.num_segments() - 1,
                    routing.interval_len(routing.num_segments() - 1)
                )
                .is_err()
        );
    }

    /// Boundary consistency for shapes too large to enumerate: sampled
    /// partitions route their sampled clusters correctly, adjacent
    /// intervals touch, and the whole range still spans `[0, K)`.
    fn check_consistency_sampled(routing: ClusterRouting, sampled_partitions: u32) {
        let s = routing.num_segments();
        let k = routing.num_clusters();
        let indices: Vec<u32> = if s <= sampled_partitions {
            (0..s).collect()
        } else {
            (0..sampled_partitions)
                .map(|i| {
                    let index = u64::from(i) * u64::from(s - 1) / u64::from(sampled_partitions - 1);
                    u32::try_from(index).expect("sampled index below S")
                })
                .collect()
        };
        for &j in &indices {
            let start = routing.interval_start(j);
            let end = routing.interval_end(j);
            assert!(start < end, "partition {j} empty");
            assert!(end <= k);
            if j + 1 < s {
                assert_eq!(end, routing.interval_start(j + 1));
            }
            for step in [0, (end - start) / 2, end - start - 1] {
                let c = start + step;
                assert_eq!(routing.ordinal(c), j, "cluster {c} misrouted");
                assert_eq!(routing.global_to_local(c).unwrap(), c - start);
                assert_eq!(routing.local_to_global(j, c - start).unwrap(), c);
            }
        }
        assert_eq!(routing.interval_end(s - 1), k);
        assert_eq!(routing.ordinal(k - 1), s - 1);
    }

    #[test]
    fn routing_is_consistent_for_small_shapes() {
        for k in 1..=64u32 {
            for s in 1..=k {
                check_consistency(ClusterRouting::new(k, s).unwrap());
            }
        }
    }

    #[test]
    fn routing_is_consistent_for_large_shapes() {
        // Power-of-two default sizes and non-divisible explicit choices.
        check_consistency(ClusterRouting::new(16_384, 5).unwrap());
        check_consistency(ClusterRouting::new(4_096, 8).unwrap());
        check_consistency(ClusterRouting::new(1_000, 3).unwrap());
        // Huge shapes are spot-checked instead of enumerated.
        check_consistency_sampled(ClusterRouting::new(u32::MAX, 3).unwrap(), 1000);
        check_consistency_sampled(ClusterRouting::new(u32::MAX, u32::MAX).unwrap(), 1000);
        check_consistency_sampled(ClusterRouting::new(2_000_000_000, 7).unwrap(), 10_000);
    }

    #[test]
    fn invalid_shapes_are_rejected() {
        assert_eq!(
            ClusterRouting::new(0, 0).unwrap_err(),
            RoutingError::InvalidShape { k: 0, s: 0 }
        );
        assert_eq!(
            ClusterRouting::new(4, 5).unwrap_err(),
            RoutingError::InvalidShape { k: 4, s: 5 }
        );
    }

    #[test]
    fn single_partition_owns_everything() {
        let routing = ClusterRouting::new(10, 1).unwrap();
        assert_eq!(routing.interval_start(0), 0);
        assert_eq!(routing.interval_end(0), 10);
        for c in 0..10 {
            assert_eq!(routing.ordinal(c), 0);
        }
    }

    #[test]
    fn skewed_clusters_stay_in_their_partition() {
        // 4 clusters, 2 partitions: each partition owns 2 clusters even if
        // every row lands in one of them.
        let routing = ClusterRouting::new(4, 2).unwrap();
        assert_eq!(routing.ordinal(0), 0);
        assert_eq!(routing.ordinal(1), 0);
        assert_eq!(routing.ordinal(2), 1);
        assert_eq!(routing.ordinal(3), 1);
    }

    fn assignment(k: u32, s: u32, empty: &[u32]) -> Result<SegmentAssignment, RoutingError> {
        SegmentAssignment::new(ClusterRouting::new(k, s).unwrap(), empty.iter().copied())
    }

    #[test]
    fn partition_validation_accepts_exact_covers() {
        let a = assignment(4, 4, &[1, 2]).unwrap();
        assert!(a.validate_partition([0, 3]).is_ok());
        assert!(a.is_empty(1));
        assert!(!a.is_empty(0));
        assert_eq!(a.empty_ordinals().collect::<Vec<_>>(), vec![1, 2]);
    }

    #[test]
    fn partition_validation_rejects_gaps_and_overlaps() {
        let a = assignment(4, 4, &[1]).unwrap();
        // Missing ordinal 3.
        assert_eq!(
            a.validate_partition([0, 2]).unwrap_err(),
            RoutingError::UncoveredOrdinals {
                missing_start: 3,
                missing_end: 4
            }
        );
        // Segment claims a declared-empty ordinal.
        assert_eq!(
            a.validate_partition([0, 1, 2, 3]).unwrap_err(),
            RoutingError::EmptyOrdinalWithSegment { ordinal: 1 }
        );
        // Duplicate segment ordinal.
        assert_eq!(
            a.validate_partition([0, 0, 2, 3]).unwrap_err(),
            RoutingError::DuplicateOrdinal { ordinal: 0 }
        );
    }

    #[test]
    fn empty_declarations_are_range_checked() {
        assert_eq!(
            assignment(4, 2, &[2]).unwrap_err(),
            RoutingError::OrdinalOutOfRange {
                ordinal: 2,
                num_segments: 2
            }
        );
        assert_eq!(
            assignment(4, 2, &[1, 1]).unwrap_err(),
            RoutingError::DuplicateOrdinal { ordinal: 1 }
        );
    }

    #[test]
    fn empty_partition_per_ordinal_is_representable() {
        // Every partition empty is legal at the routing layer; the build
        // then publishes the zero-indexed-generation contract instead of
        // per-segment files.
        let a = assignment(4, 2, &[0, 1]).unwrap();
        assert!(a.validate_partition([]).is_ok());
    }
}
