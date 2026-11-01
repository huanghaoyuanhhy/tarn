//! The bounded Top-K collector (search design §8). Each per-file task keeps a
//! min-heap of capacity `top_k`: a full heap's worst entry is the local
//! threshold — candidates below it never enter. Ties break deterministically
//! by `(file_idx, row_idx)` so identical queries return stable results.

use std::cmp::Reverse;
use std::collections::BinaryHeap;

/// A candidate hit before projection: its score and its locator.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Candidate {
    /// Internal score, higher-is-better (search design §7).
    pub score: f32,
    pub file_idx: u32,
    pub row_group: u32,
    pub row: u64,
}

/// Higher score ranks "better"; equal scores prefer the smaller locator, so
/// eviction from the min-heap (the "worst" first) is deterministic.
impl Ord for Candidate {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.score
            .total_cmp(&other.score)
            .then_with(|| other.locator().cmp(&self.locator()))
    }
}

impl Eq for Candidate {}

impl PartialOrd for Candidate {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Candidate {
    fn locator(&self) -> (u32, u32, u64) {
        (self.file_idx, self.row_group, self.row)
    }
}

/// A bounded min-heap of the best candidates seen so far: `BinaryHeap` is a
/// max-heap, so `Reverse` puts the *worst* admitted candidate on top.
#[derive(Debug)]
pub struct TopK {
    heap: BinaryHeap<Reverse<Candidate>>,
    capacity: usize,
}

impl TopK {
    /// A collector holding the best `capacity` candidates.
    #[must_use]
    pub fn new(capacity: usize) -> Self {
        Self {
            heap: BinaryHeap::with_capacity(capacity.min(1024) + 1),
            capacity,
        }
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.heap.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.heap.is_empty()
    }

    /// Offer a candidate; a full heap admits only candidates strictly better
    /// than its worst entry, so churn stays bounded.
    pub fn offer(&mut self, candidate: Candidate) {
        if self.capacity == 0 {
            return;
        }
        if self.heap.len() < self.capacity {
            self.heap.push(Reverse(candidate));
        } else if let Some(Reverse(worst)) = self.heap.peek()
            && candidate > *worst
        {
            self.heap.pop();
            self.heap.push(Reverse(candidate));
        }
    }

    /// The local threshold: candidates scoring at or below it cannot enter a
    /// full collector. `None` while the collector is not full.
    #[must_use]
    pub fn threshold(&self) -> Option<f32> {
        if self.heap.len() < self.capacity {
            return None;
        }
        self.heap.peek().map(|Reverse(worst)| worst.score)
    }

    /// Merge another collector's candidates into this one.
    pub fn merge(&mut self, other: &TopK) {
        for Reverse(candidate) in &other.heap {
            self.offer(*candidate);
        }
    }

    /// All candidates, best first; equal scores in ascending locator order
    /// (the deterministic tie-break).
    #[must_use]
    pub fn into_sorted(self) -> Vec<Candidate> {
        let mut candidates: Vec<Candidate> =
            self.heap.into_iter().map(|Reverse(candidate)| candidate).collect();
        candidates.sort_by(|a, b| b.cmp(a));
        candidates
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn candidate(score: f32, file_idx: u32, row: u64) -> Candidate {
        Candidate {
            score,
            file_idx,
            row_group: 0,
            row,
        }
    }

    #[test]
    fn keeps_the_best_k_with_deterministic_ties() {
        let mut top = TopK::new(3);
        for (score, file, row) in [
            (5.0, 0, 1),
            (7.0, 0, 2),
            (7.0, 0, 3),
            (7.0, 0, 4),
            (6.0, 0, 5),
            (9.0, 1, 0),
        ] {
            top.offer(candidate(score, file, row));
        }
        let best = top.into_sorted();
        let ids: Vec<(f32, u32, u64)> = best
            .iter()
            .map(|c| (c.score, c.file_idx, c.row))
            .collect();
        // Top 3; the 7.0 tie keeps the two smallest locators, in order.
        assert_eq!(
            ids,
            vec![(9.0, 1, 0), (7.0, 0, 2), (7.0, 0, 3)]
        );
    }

    #[test]
    fn threshold_reflects_the_worst_admitted_entry() {
        let mut top = TopK::new(2);
        assert_eq!(top.threshold(), None);
        top.offer(candidate(1.0, 0, 0));
        assert_eq!(top.threshold(), None);
        top.offer(candidate(3.0, 0, 0));
        assert_eq!(top.threshold(), Some(1.0));
        top.offer(candidate(0.5, 0, 0));
        assert_eq!(top.len(), 2);
        top.offer(candidate(2.0, 0, 0));
        assert_eq!(top.threshold(), Some(2.0));
    }

    #[test]
    fn merge_combines_collectors() {
        let mut a = TopK::new(2);
        a.offer(candidate(1.0, 0, 0));
        a.offer(candidate(3.0, 0, 0));
        let mut b = TopK::new(2);
        b.offer(candidate(2.0, 1, 0));
        b.offer(candidate(4.0, 1, 0));
        a.merge(&b);
        let best = a.into_sorted();
        assert_eq!(
            best.iter().map(|c| c.score).collect::<Vec<_>>(),
            vec![4.0, 3.0]
        );
    }
}
