//! Budgeted training-sample reads over the plan's pinned files (index
//! build design §5).
//!
//! Sampling selects whole row groups — the reader cannot read below Parquet
//! page granularity, so §5's fallback applies: an *explicitly budgeted
//! row-group policy* (`ROW_GROUP_PRIORITY_V1`), never a silent first full
//! scan. Row groups get seeded priorities; the highest-priority groups are
//! taken greedily while they fit the read/row/decoded-byte budgets, and the
//! last group taken may be trimmed to a seeded random subset of its rows.
//! Physical read accounting stays honest regardless: a trimmed group still
//! reads (and charges) its whole vector-column chunk, because column chunks
//! are the reader's fetch unit.
//!
//! Visibility semantics are the scan path's, not a fork: position deletes
//! match by the data file's metadata URI and apply only from a higher
//! sequence number (Iceberg v2), and NULL/empty vectors are non-searchable
//! exactly as `VectorColumn::validity` declares them. Deleted rows and NULL
//! rows never reach the trainer; valid vectors with wrong dimensions fail
//! the stage explicitly; valid vectors with non-finite coordinates are
//! excluded as unencodable (their files need whole-file fallback once Map
//! lands) and counted.

use std::collections::BTreeMap;
use std::sync::Arc;

use tarn_core::data::{DataFileInfo, DeleteFileInfo, FileStatistics, PositionDelete};
use tarn_core::schema::FieldId;
use tarn_format_parquet::{ParquetScannerFactory, SampleGroupInfo, vector_sample_layout};
use tarn_query::batch::ScanColumns;
use tarn_query::error::ScanError;
use tarn_query::scan::{ByteLimiter, FileScanner, FileScannerFactory};
use tarn_storage::opendal::ObjectStore;

use crate::rng::{SplitMix64, mix, seeded_subset};
use crate::stage::{SampleSummary, StageCheckpoint, StageStop};

/// The selection algorithm this module implements, recorded in every
/// sample's provenance diagnostics.
pub const SELECTION_ALGORITHM: &str = "ROW_GROUP_PRIORITY_V1";

/// Sampling budgets (design §5: limit read volume, sample rows and decoded
/// memory at the same time). These are driver-level runtime knobs, not part
/// of the immutable plan: the plan pins *inputs*; budgets bound the
/// resources one run spends reading them, and a resumed run may legitimately
/// run with different budgets.
#[derive(Clone, Debug)]
pub struct SampleBudget {
    /// Retained sample rows cap (`rows_sampled <= max_sample_rows`).
    pub max_sample_rows: usize,
    /// Retained decoded sample bytes cap; selection budgets the upper bound
    /// `rows * dimension * 4`, so a group dense with NULLs may retain less.
    pub max_sample_bytes: usize,
    /// Physical bytes cap: the compressed byte size of every selected
    /// vector-column chunk, summed.
    pub max_read_bytes: u64,
    /// In-flight decoded chunk bytes (the scanner's byte limiter capacity).
    pub max_inflight_bytes: usize,
    /// One authoritative revision check per this many selected row groups,
    /// plus a cheap cancellation probe per group.
    pub check_every_row_groups: u32,
}

impl Default for SampleBudget {
    fn default() -> Self {
        Self {
            max_sample_rows: 262_144,
            max_sample_bytes: 512 * 1024 * 1024,
            max_read_bytes: 256 * 1024 * 1024,
            max_inflight_bytes: 64 * 1024 * 1024,
            check_every_row_groups: 4,
        }
    }
}

impl SampleBudget {
    /// Validate the budgets against the plan's dimension before any I/O.
    ///
    /// # Errors
    /// A description of the invalid parameter.
    pub fn validate(&self, dimension: u32) -> Result<(), String> {
        if self.max_sample_rows == 0 {
            return Err("max_sample_rows must be positive".to_owned());
        }
        let row_bytes = usize::try_from(u64::from(dimension) * 4)
            .map_err(|_| "dimension too large for the platform".to_owned())?;
        if self.max_sample_bytes < row_bytes {
            return Err(format!(
                "max_sample_bytes ({}) cannot hold one {dimension}-dimensional vector",
                self.max_sample_bytes
            ));
        }
        if self.max_read_bytes == 0 || self.max_inflight_bytes == 0 {
            return Err("read and in-flight byte budgets must be positive".to_owned());
        }
        if self.check_every_row_groups == 0 {
            return Err("check_every_row_groups must be positive".to_owned());
        }
        Ok(())
    }
}

/// Sampling failures. `Stop` carries the stage's cancellation/invalidation
/// verdict; everything else is a retryable attempt failure.
#[derive(Debug, thiserror::Error)]
pub enum SampleError {
    #[error("sampling budget is invalid: {0}")]
    InvalidBudget(String),
    #[error("sampling budget exhausted before any row group fit: {0}")]
    BudgetExhausted(String),
    #[error("pinned data file `{key}` cannot be sampled: {detail}")]
    Unusable { key: String, detail: String },
    #[error(transparent)]
    Scan(#[from] ScanError),
    #[error(transparent)]
    Stop(#[from] StageStop),
}

/// One completed sample: the usable vectors (plan dimension each, in
/// deterministic order) plus the counts and provenance the completion
/// record freezes.
#[derive(Clone, Debug)]
pub struct SampleOutcome {
    pub vectors: Vec<Vec<f32>>,
    pub summary: SampleSummary,
    /// JSON provenance: selection algorithm, seed and the exact selected
    /// (`input_file_id`, `row_group`) list (design §5 reproducibility
    /// contract).
    pub provenance: String,
}

/// Read a budgeted sample of the plan's pinned files. Deterministic given
/// the plan's `training_seed` and budgets: the same inputs select the same
/// row groups in the same order and keep the same rows.
///
/// # Errors
/// Budget violations, unusable pinned files, scan failures, and the
/// checkpoint's stop verdicts.
pub async fn sample_vectors<C: StageCheckpoint>(
    plan: &crate::plan::BuildPlanRecord,
    store: &ObjectStore,
    budget: &SampleBudget,
    checkpoint: &Arc<C>,
) -> Result<SampleOutcome, SampleError> {
    budget
        .validate(plan.dimension)
        .map_err(SampleError::InvalidBudget)?;
    let seed = plan.config.training_seed;

    // ---- selection: footer-only, no data reads -------------------------
    let (layouts, selected) = select_row_groups(plan, store, budget, seed).await?;

    // ---- position deletes: read once, group by target URI --------------
    let factory = ParquetScannerFactory::new(
        store.clone(),
        ByteLimiter::new(budget.max_inflight_bytes),
        plan.schema
            .field_by_name(&plan.vector_column)
            .cloned()
            .expect("plan validation pins the vector column into the schema"),
    );
    let mut deleted_by_uri: BTreeMap<String, Vec<(i64, usize)>> = BTreeMap::new();
    for delete in &plan.position_deletes {
        let entries = read_delete_file(&factory, delete).await?;
        for PositionDelete { target_uri, pos } in entries {
            deleted_by_uri
                .entry(target_uri)
                .or_default()
                .push((delete.sequence_number, pos));
        }
    }

    // ---- reads: per selected group, with visibility semantics ----------
    let mut summary = SampleSummary {
        row_groups_total: total_row_groups(&layouts),
        ..SampleSummary::default()
    };
    let mut vectors: Vec<Vec<f32>> = Vec::new();
    let mut provenance_groups: Vec<String> = Vec::new();
    let mut sampled_files: std::collections::BTreeSet<u32> = std::collections::BTreeSet::new();
    for candidate in &selected {
        // One cheap probe per group; the authoritative revision read runs
        // only every `check_every_row_groups` groups (bounded cadence).
        if checkpoint.cancelled() {
            return Err(StageStop::Cancelled.into());
        }
        checkpoint.checkpoint().await.map_err(SampleError::from)?;
        let group = read_selected_group(
            plan,
            &factory,
            &layouts,
            candidate,
            &mut deleted_by_uri,
            seed,
        )
        .await?;
        vectors.extend(group.vectors.iter().cloned());
        summary.rows_total += group.rows_total;
        summary.rows_deleted += group.rows_deleted;
        summary.rows_null += group.rows_null;
        summary.rows_unencodable += group.rows_unencodable;
        summary.rows_sampled += u64::try_from(group.vectors.len())
            .map_err(|_| SampleError::InvalidBudget("sample rows exceed u64".to_owned()))?;
        summary.read_bytes += candidate.chunk_bytes;
        summary.row_groups_selected += 1;
        sampled_files.insert(candidate.file_id);
        provenance_groups.push(format!(
            r#"{{"input_file_id":{},"row_group":{},"rows":{},"chunk_bytes":{}}}"#,
            candidate.file_id, candidate.row_group, candidate.rows, candidate.chunk_bytes
        ));
    }
    summary.files_sampled = u32::try_from(sampled_files.len())
        .map_err(|_| SampleError::InvalidBudget("file count overflows u32".to_owned()))?;

    let provenance = format!(
        r#"{{"algorithm":"{SELECTION_ALGORITHM}","seed":{seed},"dimension":{},"selected":[{}],"row_groups_total":{}}}"#,
        plan.dimension,
        provenance_groups.join(","),
        summary.row_groups_total
    );
    Ok(SampleOutcome {
        vectors,
        summary,
        provenance,
    })
}

/// Footer-only selection: layout every pinned file, assign seeded
/// priorities and greedily take the row groups that fit the budgets.
/// Returns the per-file layouts (for the read pass) and the selected
/// candidates in execution (file, row-group) order.
///
/// # Errors
/// Footer/scan failures of the pinned files and the explicit nothing-fits
/// budget failure.
async fn select_row_groups(
    plan: &crate::plan::BuildPlanRecord,
    store: &ObjectStore,
    budget: &SampleBudget,
    seed: u64,
) -> Result<(BTreeMap<u32, Vec<SampleGroupInfo>>, Vec<Candidate>), SampleError> {
    let row_bytes = plan.dimension as usize * 4;
    let mut candidates: Vec<Candidate> = Vec::new();
    let mut layouts: BTreeMap<u32, Vec<SampleGroupInfo>> = BTreeMap::new();
    for file in &plan.input_files {
        let layout =
            vector_sample_layout(store, &file.path, FieldId(plan.vector_field_id.0)).await?;
        for (row_group, group) in layout.iter().enumerate() {
            candidates.push(Candidate {
                file_id: file.input_file_id,
                row_group,
                rows: group.num_rows,
                chunk_bytes: group.vector_chunk_bytes,
                priority: mix(seed, u64::from(file.input_file_id), row_group as u64),
            });
        }
        layouts.insert(file.input_file_id, layout);
    }
    candidates.sort_by(|a, b| {
        a.priority
            .cmp(&b.priority)
            .then(a.file_id.cmp(&b.file_id))
            .then(a.row_group.cmp(&b.row_group))
    });

    let mut selected: Vec<Candidate> = Vec::new();
    let mut read_remaining = budget.max_read_bytes;
    let mut rows_remaining = budget.max_sample_rows;
    let mut bytes_remaining = budget.max_sample_bytes;
    for candidate in candidates.iter().filter(|candidate| candidate.rows > 0) {
        // The chunk is the physical read unit even for a trimmed take: a
        // group whose chunk exceeds the remaining read budget is skipped,
        // and a later smaller group may still fit.
        if candidate.chunk_bytes > read_remaining {
            continue;
        }
        // A zero dimension cannot happen for a validated plan; the checked
        // division keeps the selection total anyway.
        let by_bytes = bytes_remaining.checked_div(row_bytes).unwrap_or(0);
        let rows = candidate.rows.min(rows_remaining).min(by_bytes);
        if rows == 0 {
            break;
        }
        read_remaining -= candidate.chunk_bytes;
        rows_remaining -= rows;
        bytes_remaining -= rows * row_bytes;
        selected.push(Candidate { rows, ..*candidate });
    }
    if selected.is_empty()
        && candidates.iter().any(|candidate| candidate.rows > 0)
        && !plan.input_files.is_empty()
    {
        return Err(SampleError::BudgetExhausted(format!(
            "no row group fits the budgets (max_read_bytes {}, max_sample_rows {}, max_sample_bytes {}); \
             every pinned row group exceeds at least one of them",
            budget.max_read_bytes, budget.max_sample_rows, budget.max_sample_bytes
        )));
    }
    // Execution order follows the files, not the priorities, so each file's
    // selected groups are read sequentially.
    selected.sort_by_key(|candidate| (candidate.file_id, candidate.row_group));
    Ok((layouts, selected))
}

/// The per-group counters one selected group contributes.
struct GroupRead {
    rows_total: u64,
    rows_deleted: u64,
    rows_null: u64,
    rows_unencodable: u64,
    vectors: Vec<Vec<f32>>,
}

/// Read one selected row group and keep its usable vectors: position
/// deletes drop out first, then NULL vectors, then dimension checks, then
/// non-finite values. A trimmed take keeps a seeded random subset of the
/// group's rows; a full take keeps them all. Either way the chunk read
/// (and the charged bytes) covers the whole group.
///
/// # Errors
/// Scan failures, unusable vectors (wrong dimension) and the checkpoint's
/// stop verdicts.
async fn read_selected_group(
    plan: &crate::plan::BuildPlanRecord,
    factory: &ParquetScannerFactory,
    layouts: &BTreeMap<u32, Vec<SampleGroupInfo>>,
    candidate: &Candidate,
    deleted_by_uri: &mut BTreeMap<String, Vec<(i64, usize)>>,
    seed: u64,
) -> Result<GroupRead, SampleError> {
    let dimension = plan.dimension as usize;
    let file = &plan.input_files[candidate.file_id as usize];
    let layout = &layouts[&candidate.file_id];
    let group_start = layout[..candidate.row_group]
        .iter()
        .map(|group| group.num_rows)
        .sum();
    let group_rows = layout[candidate.row_group].num_rows;
    let data_file = DataFileInfo {
        path: file.path.clone(),
        uri: file.uri.clone(),
        file_size_in_bytes: file.file_size_in_bytes,
        record_count: file.record_count,
        sequence_number: file.sequence_number,
        statistics: FileStatistics::default(),
    };
    let mut scanner = factory.open(&data_file)?;
    let batch = scanner
        .scan_batch(
            candidate.row_group,
            group_start..group_start + group_rows,
            &ScanColumns {
                vector: true,
                scalars: Vec::new(),
            },
        )
        .await?;
    // A trimmed take keeps a seeded random subset of the group's rows; a
    // full take keeps them all. Either way the chunk read (and the charged
    // bytes) covers the whole group.
    let positions = if candidate.rows == group_rows {
        (0..group_rows).collect::<Vec<_>>()
    } else {
        let mut rng = SplitMix64::new(mix(
            seed ^ 0x5A55,
            u64::from(candidate.file_id),
            candidate.row_group as u64,
        ));
        seeded_subset(&mut rng, group_rows, candidate.rows)
    };
    let deleted = deleted_rows_for(deleted_by_uri, file);
    let mut read = GroupRead {
        rows_total: 0,
        rows_deleted: 0,
        rows_null: 0,
        rows_unencodable: 0,
        vectors: Vec::new(),
    };
    for row in positions {
        read.rows_total += 1;
        // Position deletes are file-local; the batch row is group-local, so
        // the comparison goes through the group's file-local start.
        let physical = group_start + row;
        let is_deleted = deleted
            .as_ref()
            .is_some_and(|rows| rows.binary_search(&physical).is_ok());
        if is_deleted {
            read.rows_deleted += 1;
            continue;
        }
        if !batch.vector.is_usable(row) {
            read.rows_null += 1;
            continue;
        }
        let vector = batch.vector.slice(row);
        if vector.len() != dimension {
            return Err(SampleError::Unusable {
                key: file.path.clone(),
                detail: format!(
                    "row {row} of row group {} carries a {}-dimensional vector; the plan pins {dimension}",
                    candidate.row_group,
                    vector.len()
                ),
            });
        }
        if vector.iter().any(|value| !value.is_finite()) {
            read.rows_unencodable += 1;
            continue;
        }
        read.vectors.push(vector.to_vec());
    }
    Ok(read)
}

/// Sum of row groups across every file layout, saturated at `u32::MAX` (the
/// summary field's width).
fn total_row_groups(layouts: &BTreeMap<u32, Vec<SampleGroupInfo>>) -> u32 {
    let total: u64 = layouts.values().map(|layout| layout.len() as u64).sum();
    u32::try_from(total).unwrap_or(u32::MAX)
}

/// Read one position-delete file through the scanner factory, mapping the
/// plan's pinned delete descriptor onto the delete-file vocabulary.
///
/// # Errors
/// Scan failures of the delete file.
async fn read_delete_file(
    factory: &ParquetScannerFactory,
    delete: &crate::plan::PlanDeleteFile,
) -> Result<Vec<PositionDelete>, ScanError> {
    factory
        .read_position_deletes(&DeleteFileInfo {
            path: delete.path.clone(),
            file_size_in_bytes: delete.file_size_in_bytes,
            record_count: delete.record_count,
            sequence_number: delete.sequence_number,
        })
        .await
}

/// The search path's delete rule, verbatim (design §5: no second
/// interpretation): the entries recorded for the file's metadata URI,
/// gated to delete files written at a higher sequence number, ascending and
/// deduped. `None` when nothing applies — the URI is consumed so a later
/// call cannot pay for it twice. Shared verbatim with the Map stage, which
/// applies the same visibility semantics.
pub(crate) fn deleted_rows_for(
    deleted_by_uri: &mut BTreeMap<String, Vec<(i64, usize)>>,
    file: &crate::plan::PlanInputFile,
) -> Option<Vec<usize>> {
    let deletes = deleted_by_uri.remove(file.uri.as_str())?;
    let mut rows: Vec<usize> = deletes
        .into_iter()
        .filter(|(sequence, _)| *sequence > file.sequence_number)
        .map(|(_, pos)| pos)
        .collect();
    rows.sort_unstable();
    rows.dedup();
    Some(rows)
}

/// One row-group selection candidate: file-local identity, physical size
/// and the seeded priority that orders the greedy take.
struct Candidate {
    file_id: u32,
    row_group: usize,
    rows: usize,
    chunk_bytes: u64,
    priority: u64,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn budget_validation_rejects_impossible_knobs() {
        let budget = SampleBudget::default();
        assert_eq!(budget.validate(3).map_err(|_| ()), Ok(()));
        let budget = SampleBudget {
            max_sample_rows: 0,
            ..SampleBudget::default()
        };
        assert_eq!(
            budget.validate(3).unwrap_err(),
            "max_sample_rows must be positive"
        );
        let budget = SampleBudget {
            max_sample_bytes: 4,
            ..SampleBudget::default()
        };
        assert_eq!(
            budget.validate(2).unwrap_err(),
            "max_sample_bytes (4) cannot hold one 2-dimensional vector"
        );
        let budget = SampleBudget {
            check_every_row_groups: 0,
            ..SampleBudget::default()
        };
        assert_eq!(
            budget.validate(3).unwrap_err(),
            "check_every_row_groups must be positive"
        );
        // Zero read or in-flight budgets strand the scanner before a byte
        // moves; both must be refused by name.
        let budget = SampleBudget {
            max_read_bytes: 0,
            ..SampleBudget::default()
        };
        assert_eq!(
            budget.validate(3).unwrap_err(),
            "read and in-flight byte budgets must be positive"
        );
        let budget = SampleBudget {
            max_inflight_bytes: 0,
            ..SampleBudget::default()
        };
        assert_eq!(
            budget.validate(3).unwrap_err(),
            "read and in-flight byte budgets must be positive"
        );
    }

    #[test]
    fn delete_rule_matches_the_search_path() {
        let file = crate::plan::PlanInputFile {
            input_file_id: 0,
            uri: "s3://bucket/table/data/part.parquet".to_owned(),
            path: "table/data/part.parquet".to_owned(),
            file_size_in_bytes: 1,
            record_count: 10,
            sequence_number: 2,
        };
        let mut deleted: BTreeMap<String, Vec<(i64, usize)>> = BTreeMap::from([
            // Higher sequence than the file's: applies.
            (
                file.uri.clone(),
                vec![(3, 5), (3, 1), (4, 1), (3, 5), (1, 9)],
            ),
            // A different URI never applies.
            (
                "s3://bucket/table/data/other.parquet".to_owned(),
                vec![(9, 2)],
            ),
        ]);
        let rows = deleted_rows_for(&mut deleted, &file).unwrap();
        assert_eq!(rows, vec![1, 5]);
        // The URI was consumed; a second lookup misses.
        assert!(deleted_rows_for(&mut deleted, &file).is_none());

        // A delete recorded at exactly the file's sequence number is part
        // of that file's snapshot content, not a later deletion: the strict
        // `>` excludes it.
        let mut deleted: BTreeMap<String, Vec<(i64, usize)>> =
            BTreeMap::from([(file.uri.clone(), vec![(2, 3), (2, 7), (3, 1)])]);
        let rows = deleted_rows_for(&mut deleted, &file).unwrap();
        assert_eq!(rows, vec![1], "sequence 2 entries are the file's own rows");
    }
}
