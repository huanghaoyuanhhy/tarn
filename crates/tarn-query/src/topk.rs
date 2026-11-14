//! The bounded Top-K collector (search design §8). Each per-file task keeps a
//! min-heap of capacity `top_k`: a full heap's worst entry is the local
//! threshold — candidates below it never enter. Ties break deterministically
//! by `(file_idx, row_idx)` so identical queries return stable results.

use std::cmp::Reverse;
use std::collections::{BTreeSet, BinaryHeap};

/// A candidate hit before projection: its score and its locator. Indices are
/// memory indices: the plan's file list and the scanner's batch vocabulary are
/// both addressable in-process, so no fixed-width locator encoding is needed.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Candidate {
    /// Internal score, higher-is-better (search design §7).
    pub score: f32,
    pub file_idx: usize,
    pub row_group: usize,
    pub row: usize,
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
    fn locator(&self) -> (usize, usize, usize) {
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

    /// The distinct files the admitted candidates name. A candidate the heap
    /// rejected never re-enters — later merges only offer better ones — so
    /// these are the only files that can still reach the final hits, and a
    /// caller may release per-file scan state for every other file.
    #[must_use]
    pub fn file_indices(&self) -> BTreeSet<usize> {
        self.heap
            .iter()
            .map(|Reverse(candidate)| candidate.file_idx)
            .collect()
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
        let mut candidates: Vec<Candidate> = self
            .heap
            .into_iter()
            .map(|Reverse(candidate)| candidate)
            .collect();
        candidates.sort_by(|a, b| b.cmp(a));
        candidates
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn candidate(score: f32, file_idx: usize, row: usize) -> Candidate {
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
        let ids: Vec<(f32, usize, usize)> =
            best.iter().map(|c| (c.score, c.file_idx, c.row)).collect();
        // Top 3; the 7.0 tie keeps the two smallest locators, in order.
        assert_eq!(ids, vec![(9.0, 1, 0), (7.0, 0, 2), (7.0, 0, 3)]);
    }

    #[test]
    fn full_heap_admits_only_better_candidates() {
        let mut top = TopK::new(2);
        top.offer(candidate(1.0, 0, 0));
        top.offer(candidate(3.0, 0, 0));
        assert_eq!(top.len(), 2);
        // Worse than the current worst (1.0): rejected.
        top.offer(candidate(0.5, 0, 0));
        assert_eq!(top.len(), 2);
        // Better than the current worst: evicts it.
        top.offer(candidate(2.0, 0, 0));
        let best = top.into_sorted();
        assert_eq!(
            best.iter().map(|c| c.score).collect::<Vec<_>>(),
            vec![3.0, 2.0]
        );
    }

    /// A full heap admits only candidates strictly better than its worst
    /// entry: an equal score must not evict (the `>` in `offer`, not `>=`),
    /// otherwise ties churn the heap on every equal candidate.
    #[test]
    fn an_equal_score_at_full_capacity_changes_nothing() {
        let mut top = TopK::new(2);
        top.offer(candidate(1.0, 0, 0));
        top.offer(candidate(3.0, 0, 0));
        // Equal to the current worst (1.0): rejected outright.
        top.offer(candidate(1.0, 5, 9));
        assert_eq!(top.len(), 2);
        let best = top.into_sorted();
        assert_eq!(
            best.iter()
                .map(|c| (c.score, c.file_idx, c.row))
                .collect::<Vec<_>>(),
            vec![(3.0, 0, 0), (1.0, 0, 0)]
        );
    }

    #[test]
    fn file_indices_name_only_the_admitted_files() {
        let mut top = TopK::new(1);
        top.offer(candidate(1.0, 3, 0));
        // A better candidate evicts file 3; only file 4 remains reachable.
        top.offer(candidate(2.0, 4, 0));
        assert_eq!(top.file_indices(), BTreeSet::from([4]));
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
