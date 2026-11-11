//! The CAS publication of one generation's index meta (index-build design
//! §11, TIDX design §9.4).
//!
//! The publication protocol has four durable milestones, in this order:
//!
//! 1. **Candidate** — the complete `index-meta.json` bytes, constructed
//!    only from validated build facts. The bytes are deterministic (no
//!    timestamps), so a resumed build re-derives identical candidates.
//! 2. **Intent** — persisted (`create_new`, immutable) *before* the CAS:
//!    the candidate's length and CRC32C plus the build's original
//!    publication condition, verbatim. A crash, timeout or lost response
//!    after the CAS leaves this record as the evidence of exactly what was
//!    attempted and under which condition.
//! 3. **CAS** — one conditional write with the original condition:
//!    `create_new` for a first publication, `compare_and_swap` with the
//!    captured token for a replacement. The condition is never refreshed:
//!    a conflict ends the attempt and preserves whatever generation won
//!    (§11: do not copy the catalog's read/retry/upsert loop).
//! 4. **Result** — persisted once the CAS definitively succeeded, or the
//!    current meta provably holds this candidate. Its absence is never
//!    evidence of failure: reconciliation against the current meta and the
//!    intent decides.
//!
//! Source, Mount, and index meta are separate objects. The revision gate
//! the driver runs immediately before the CAS cannot make that check and
//! the write one atomic transaction — a configuration change between them
//! may still let this meta land late; the published binding is what lets a
//! later query reject it (TIDX design §9.4).

use tarn_index::crc32c::crc32c;
use tarn_storage::opendal::{ObjectStore, StoreError, StoreToken};

use crate::meta::{PublishIntent, PublishResult, index_meta_key};
use crate::plan::BuildPlanRecord;
use crate::stage::{StageStop, unix_now};

/// The publication attempt's verdict, as the driver reports it.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum PublicationOutcome {
    /// The candidate is the current index meta: the CAS succeeded, or the
    /// current meta already carries exactly these bytes (a previous
    /// attempt's success whose result record never landed).
    Published {
        /// `true` when the successful write was a create-on-absent — the
        /// shape of the original condition, not a fresh decision.
        created: bool,
    },
    /// Another writer won the conditional write. The current generation is
    /// retained; this attempt never refreshes its token or overwrites.
    Conflict,
    /// Neither success nor failure is provable from the durable evidence.
    /// A resume reconciles again; nothing is overwritten to resolve it.
    Unknown { detail: String },
}

/// Attempt the publication of one validated candidate: persist the intent
/// (idempotently — an existing intent is verified, never replaced), honor
/// any prior result record, confirm a prior success by content, run one
/// original-condition CAS, and reconcile every ambiguous ending against
/// the current meta. Returns the verdict plus the intent the attempt ran
/// under.
///
/// # Errors
/// A stop reason: a missing or invalid intent/result/candidate binding is
/// a `Failed` (the build cannot publish safely); cancellation and
/// invalidation pass through. Backend faults inside the CAS are
/// reconciled, not propagated — they are publication-verdict questions.
#[allow(clippy::too_many_lines)] // one publication protocol, spelled out
#[allow(clippy::single_match_else)] // the intent's two origins read best as arms
pub async fn attempt_publication(
    state: &ObjectStore,
    plan: &BuildPlanRecord,
    candidate: &[u8],
) -> Result<(PublicationOutcome, PublishIntent), StageStop> {
    let candidate_len = candidate.len() as u64;
    let candidate_crc32c = crc32c(candidate);
    let key = index_meta_key(&plan.index_id);

    // Milestone 2: the intent. An existing one is verified against this
    // plan and this candidate and reused verbatim — its condition is the
    // original, never re-derived from current state. Freshness matters for
    // the CAS verdicts: an intent minted inside this call has no crash
    // window before the CAS, so the conditional write's verdict is
    // authoritative for this build's publication history.
    let mut intent_was_fresh = false;
    let intent = match load_intent(state, plan).await? {
        Some(existing) => {
            existing.validate(plan).map_err(|err| {
                StageStop::Failed(format!("the persisted publish intent is invalid: {err}"))
            })?;
            if existing.candidate_len != candidate_len
                || existing.candidate_crc32c != candidate_crc32c
            {
                return Err(StageStop::Failed(format!(
                    "the persisted publish intent binds candidate {} bytes / crc {:#010x} but \
                     this build derives {candidate_len} bytes / {candidate_crc32c:#010x}",
                    existing.candidate_len, existing.candidate_crc32c
                )));
            }
            existing
        }
        None => {
            let intent = PublishIntent {
                schema_version: crate::meta::PUBLISH_INTENT_SCHEMA_VERSION,
                index_id: plan.index_id.clone(),
                plan_id: plan.plan_id.clone(),
                index_generation: plan.index_generation.clone(),
                candidate_len,
                candidate_crc32c,
                condition: plan.publish_condition.clone(),
                created_at_unix: unix_now(),
            };
            let bytes = serde_json::to_vec_pretty(&intent)
                .map_err(|err| StageStop::Failed(format!("intent encoding failed: {err}")))?;
            let intent_key = crate::meta::publish_intent_key(&plan.index_id, &plan.plan_id);
            match state.create_new(&intent_key, &bytes).await {
                Ok(()) => {
                    intent_was_fresh = true;
                    intent
                }
                // A concurrent driver of the same build persisted its intent
                // first: verify it binds the same candidate and condition,
                // then adopt it. The condition is still the original one.
                Err(StoreError::ConditionNotMatch) => {
                    let Some(existing) = load_intent(state, plan).await? else {
                        return Err(StageStop::Failed(
                            "a publish intent appeared but cannot be read back".to_owned(),
                        ));
                    };
                    existing.validate(plan).map_err(|err| {
                        StageStop::Failed(format!("the persisted publish intent is invalid: {err}"))
                    })?;
                    if existing.candidate_len != candidate_len
                        || existing.candidate_crc32c != candidate_crc32c
                    {
                        return Err(StageStop::Failed(
                            "a concurrent publish intent binds a different candidate".to_owned(),
                        ));
                    }
                    existing
                }
                Err(err) => {
                    return Err(StageStop::Failed(format!(
                        "publish intent persistence failed: {err}"
                    )));
                }
            }
        }
    };

    // Milestone 4 (early): a result record proves this build's publication
    // already succeeded. It survives later supersession — the result is
    // this build's own history, not a claim about the current meta.
    if let Some(result) = load_result(state, plan).await? {
        result.validate(plan, &intent).map_err(|err| {
            StageStop::Failed(format!("the persisted publish result is invalid: {err}"))
        })?;
        return Ok((
            PublicationOutcome::Published {
                created: matches!(intent.condition, crate::plan::PublishCondition::CreateNew),
            },
            intent,
        ));
    }

    // Confirm-before-CAS: a previous attempt may have won the CAS but died
    // before its result record. The current meta holding exactly this
    // candidate is proof of success — re-running the CAS would be a
    // pointless overwrite of our own bytes with our own bytes.
    match read_meta(state, &key).await? {
        Some(current) if current == candidate => {
            persist_result(state, plan, &intent, candidate_len, candidate_crc32c).await;
            return Ok((
                PublicationOutcome::Published {
                    created: matches!(intent.condition, crate::plan::PublishCondition::CreateNew),
                },
                intent,
            ));
        }
        _ => {}
    }

    // Milestone 3: one CAS under the original condition. `ConditionNotMatch`
    // is a verdict, never a reason to refresh anything. An ambiguous backend
    // fault is reconciled against the current meta (and, for a create
    // condition, retried once — create-on-absent can never overwrite).
    let created = matches!(intent.condition, crate::plan::PublishCondition::CreateNew);
    let cas = match &intent.condition {
        crate::plan::PublishCondition::CreateNew => state.create_new(&key, candidate).await,
        crate::plan::PublishCondition::Replace { token } => {
            state
                .compare_and_swap(&key, &StoreToken::from_captured(token.clone()), candidate)
                .await
        }
    };
    match cas {
        Ok(()) => {
            // Definitive success. The result record is best-effort
            // bookkeeping: a failure here does not un-publish, and the
            // next resume confirms through the current meta.
            persist_result(state, plan, &intent, candidate_len, candidate_crc32c).await;
            Ok((PublicationOutcome::Published { created }, intent))
        }
        Err(StoreError::ConditionNotMatch) if intent_was_fresh => {
            // No crash window separates the intent from the CAS: the
            // verdict is authoritative for this build's publication
            // attempt. Another writer won; the winner is preserved.
            Ok((PublicationOutcome::Conflict, intent))
        }
        Err(StoreError::ConditionNotMatch) => {
            // A resume re-attempting under a pre-existing intent: a crash
            // window may separate the original CAS from this one, and the
            // current generation being another build's cannot prove whether
            // the original attempt published before being superseded (§11).
            // The re-attempt provably did not land; the history is
            // unprovable — report unknown and preserve the winner.
            Ok((
                PublicationOutcome::Unknown {
                    detail: "the re-attempt's condition no longer matches and the current \
                             index meta is another generation; whether this build's \
                             original attempt published before being superseded cannot be \
                             proven"
                        .to_owned(),
                },
                intent,
            ))
        }
        Err(err) => {
            // Ambiguous: the fault may have applied or not. For a create
            // condition, absence would prove non-application, so one
            // immediate retry is safe and often resolves the ambiguity;
            // a conflict on the retry is a real verdict (someone created
            // the meta between the fault and the retry).
            if created {
                match state.create_new(&key, candidate).await {
                    Ok(()) => {
                        persist_result(state, plan, &intent, candidate_len, candidate_crc32c).await;
                        Ok((PublicationOutcome::Published { created }, intent))
                    }
                    Err(StoreError::ConditionNotMatch) => {
                        Ok((PublicationOutcome::Conflict, intent))
                    }
                    Err(retry_err) => Ok((
                        reconcile_after_fault(
                            state,
                            plan,
                            &key,
                            &intent,
                            candidate,
                            candidate_len,
                            candidate_crc32c,
                            &retry_err,
                        )
                        .await?,
                        intent,
                    )),
                }
            } else {
                Ok((
                    reconcile_after_fault(
                        state,
                        plan,
                        &key,
                        &intent,
                        candidate,
                        candidate_len,
                        candidate_crc32c,
                        &err,
                    )
                    .await?,
                    intent,
                ))
            }
        }
    }
}

/// Reconcile an ambiguous CAS fault against the current index meta (§11:
/// "For an ambiguous response, reconcile against the published generation
/// and durable completion records"). The verdicts:
///
/// - the current meta carries exactly this candidate → published (the
///   fault hit after the write committed);
/// - the current meta is another generation → unknown: this attempt's
///   write did not land now, but whether an earlier attempt published
///   before being superseded cannot be proven from the current state;
/// - the meta is absent → the publication provably did not land (a
///   successful write would have left the object). For a create condition
///   that is a retryable failure — the original condition is still
///   meaningful; for a replace condition the token names a vanished
///   object, so the attempt is dead: a conflict that preserves the
///   (empty) published state;
/// - the reconciliation read fails → unknown: no verdict without
///   evidence.
///
/// Nothing here refreshes a token, overwrites another generation, or
/// deletes the current meta to resolve uncertainty.
///
/// # Errors
/// A retryable [`StageStop::Failed`] when the create condition provably
/// did not land; the uncertainty verdicts are outcomes, not errors.
#[allow(clippy::too_many_arguments)] // one reconcile contract, explicit inputs
async fn reconcile_after_fault(
    state: &ObjectStore,
    plan: &BuildPlanRecord,
    key: &str,
    intent: &PublishIntent,
    candidate: &[u8],
    candidate_len: u64,
    candidate_crc32c: u32,
    cas_error: &StoreError,
) -> Result<PublicationOutcome, StageStop> {
    let created = matches!(intent.condition, crate::plan::PublishCondition::CreateNew);
    // The reconciliation read uses the publication's own uncertainty
    // verdict: a read that cannot answer after an ambiguous CAS leaves the
    // outcome unprovable — `unknown`, not a stage failure the operator
    // would read as "not published".
    let current = match state.read_plain(key).await {
        Ok(current) => current,
        Err(read_err) => {
            return Ok(PublicationOutcome::Unknown {
                detail: format!(
                    "the CAS failed ({cas_error}) and the reconciliation read failed too \
                     ({read_err}); the outcome is unprovable"
                ),
            });
        }
    };
    match current {
        Some(current) if current == candidate => {
            persist_result(state, plan, intent, candidate_len, candidate_crc32c).await;
            Ok(PublicationOutcome::Published { created })
        }
        Some(_) => Ok(PublicationOutcome::Unknown {
            detail: format!(
                "the CAS failed ({cas_error}) and the current index meta is another \
                 generation; whether an earlier attempt of this build published before \
                 being superseded cannot be proven"
            ),
        }),
        None => match intent.condition {
            crate::plan::PublishCondition::CreateNew => Err(StageStop::Failed(format!(
                "the CAS failed ({cas_error}) and the index meta is absent: the \
                 publication provably did not land; resume retries with the original \
                 condition"
            ))),
            crate::plan::PublishCondition::Replace { .. } => Ok(PublicationOutcome::Conflict),
        },
    }
}

/// Read the current index meta bytes, if any.
///
/// # Errors
/// A stop reason on store faults: a read that cannot answer is an
/// uncertainty, never evidence.
async fn read_meta(state: &ObjectStore, key: &str) -> Result<Option<Vec<u8>>, StageStop> {
    state.read_plain(key).await.map_err(|err| {
        StageStop::Failed(format!("the current index meta could not be read: {err}"))
    })
}

/// Load the build's publish intent, if one exists. An undecodable intent
/// is a `Failed`, not a fresh start: overwriting it could mint a second
/// condition.
///
/// # Errors
/// A stop reason.
async fn load_intent(
    state: &ObjectStore,
    plan: &BuildPlanRecord,
) -> Result<Option<PublishIntent>, StageStop> {
    let key = crate::meta::publish_intent_key(&plan.index_id, &plan.plan_id);
    let Some(bytes) = state
        .read_plain(&key)
        .await
        .map_err(|err| StageStop::Failed(format!("the publish intent could not be read: {err}")))?
    else {
        return Ok(None);
    };
    serde_json::from_slice(&bytes).map_or_else(
        |err| {
            Err(StageStop::Failed(format!(
                "the publish intent at `{key}` is corrupt: {err}"
            )))
        },
        Ok,
    )
}

/// Load the build's publish result, if one exists.
///
/// # Errors
/// A stop reason.
async fn load_result(
    state: &ObjectStore,
    plan: &BuildPlanRecord,
) -> Result<Option<PublishResult>, StageStop> {
    let key = crate::meta::publish_result_key(&plan.index_id, &plan.plan_id);
    let Some(bytes) = state
        .read_plain(&key)
        .await
        .map_err(|err| StageStop::Failed(format!("the publish result could not be read: {err}")))?
    else {
        return Ok(None);
    };
    serde_json::from_slice(&bytes).map_or_else(
        |err| {
            Err(StageStop::Failed(format!(
                "the publish result at `{key}` is corrupt: {err}"
            )))
        },
        Ok,
    )
}

/// Persist the result record. Failures are logged and never fatal: the CAS
/// is the visibility boundary, and the next resume confirms through the
/// current meta.
async fn persist_result(
    state: &ObjectStore,
    plan: &BuildPlanRecord,
    intent: &PublishIntent,
    candidate_len: u64,
    candidate_crc32c: u32,
) {
    let result = PublishResult {
        schema_version: crate::meta::PUBLISH_RESULT_SCHEMA_VERSION,
        index_id: plan.index_id.clone(),
        plan_id: plan.plan_id.clone(),
        index_generation: plan.index_generation.clone(),
        candidate_len,
        candidate_crc32c,
        condition: intent.condition.clone(),
        published_at_unix: unix_now(),
    };
    let Ok(bytes) = serde_json::to_vec_pretty(&result) else {
        tracing::warn!("publish result encoding failed; the result record is absent");
        return;
    };
    let key = crate::meta::publish_result_key(&plan.index_id, &plan.plan_id);
    if let Err(err) = state.create_new(&key, &bytes).await {
        tracing::warn!(
            key = %key,
            error = %err,
            "publish result persistence failed; the next resume confirms through the current meta"
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::meta::{
        PUBLISH_INTENT_SCHEMA_VERSION, index_meta_key, publish_intent_key, publish_result_key,
    };
    use crate::plan::{PlanBinding, PublishCondition};
    use tarn_core::source::{Credentials, S3ProviderConfig, SourceSpec};
    use tarn_storage::opendal::ObjectStore;

    /// A minimal valid plan record: the publication mechanics only read
    /// its identity triple and its captured condition.
    fn plan_fixture(condition: PublishCondition) -> BuildPlanRecord {
        let plan = BuildPlanRecord {
            schema_version: crate::plan::PLAN_SCHEMA_VERSION,
            plan_id: uuid::Uuid::new_v4().to_string(),
            index_generation: uuid::Uuid::new_v4().to_string(),
            index_id: "idx".to_owned(),
            binding: PlanBinding {
                mount_path: "/x".to_owned(),
                mount_revision: "m".to_owned(),
                source_name: "s".to_owned(),
                source_revision: "r".to_owned(),
            },
            table_root: "table".to_owned(),
            metadata_location: "table/metadata/v1.metadata.json".to_owned(),
            snapshot_id: None,
            schema: tarn_core::schema::Schema {
                fields: vec![tarn_core::schema::Field {
                    id: tarn_core::schema::FieldId(3),
                    name: "embedding".to_owned(),
                    data_type: tarn_core::schema::DataType::List {
                        element: Box::new(tarn_core::schema::DataType::Float32),
                    },
                    nullable: true,
                }],
            },
            vector_column: "embedding".to_owned(),
            vector_field_id: tarn_core::schema::FieldId(3),
            dimension: 3,
            metric: tarn_core::mount::DistanceMetric::Cosine,
            bits_per_dim: 1,
            routing: crate::plan::PlanRouting {
                version: tarn_index::routing::ROUTING_VERSION,
                strategy: tarn_index::routing::RANGE_UNIFORM.to_owned(),
                num_clusters: 4,
                num_segments: 2,
            },
            config: crate::plan::IndexBuildConfig {
                num_clusters: 4,
                num_segments: 2,
                training_seed: 0,
                segment_target_bytes: 1,
                max_segments: 64,
                chunk_payload_target_bytes: 1,
            },
            n_plan: 0,
            input_files: Vec::new(),
            position_deletes: Vec::new(),
            publish_condition: condition,
        };
        plan.validate().expect("fixture plan validates");
        plan
    }

    fn intent_for(plan: &BuildPlanRecord, candidate: &[u8]) -> PublishIntent {
        PublishIntent {
            schema_version: PUBLISH_INTENT_SCHEMA_VERSION,
            index_id: plan.index_id.clone(),
            plan_id: plan.plan_id.clone(),
            index_generation: plan.index_generation.clone(),
            candidate_len: candidate.len() as u64,
            candidate_crc32c: crc32c(candidate),
            condition: plan.publish_condition.clone(),
            created_at_unix: 1,
        }
    }

    fn ram_store() -> ObjectStore {
        ObjectStore::from_source_spec(&SourceSpec::Ram).unwrap()
    }

    /// A store whose every read and write fails: an S3 endpoint on a
    /// closed port. Construction is offline; only the operations fail.
    fn broken_store() -> ObjectStore {
        ObjectStore::from_source_spec(&SourceSpec::S3(S3ProviderConfig {
            bucket: "unreachable".to_owned(),
            base_path: String::new(),
            region: Some("us-east-1".to_owned()),
            endpoint: Some("http://127.0.0.1:1".to_owned()),
            force_path_style: true,
            cred: Credentials::Anonymous,
        }))
        .unwrap()
    }

    async fn seed(store: &ObjectStore, key: &str, bytes: &[u8]) {
        store.create_new(key, bytes).await.unwrap();
    }

    #[tokio::test]
    async fn a_first_publication_creates_and_records_the_result() {
        let store = ram_store();
        let plan = plan_fixture(PublishCondition::CreateNew);
        let candidate = b"{\"meta\":1}".to_vec();

        let (verdict, _intent) = attempt_publication(&store, &plan, &candidate)
            .await
            .unwrap();
        assert_eq!(verdict, PublicationOutcome::Published { created: true });
        assert_eq!(
            store
                .read_plain(&index_meta_key(&plan.index_id))
                .await
                .unwrap(),
            Some(candidate)
        );
        let intent: PublishIntent = serde_json::from_slice(
            &store
                .read_plain(&publish_intent_key(&plan.index_id, &plan.plan_id))
                .await
                .unwrap()
                .expect("intent"),
        )
        .unwrap();
        assert_eq!(intent.condition, PublishCondition::CreateNew);
        let result: PublishResult = serde_json::from_slice(
            &store
                .read_plain(&publish_result_key(&plan.index_id, &plan.plan_id))
                .await
                .unwrap()
                .expect("result"),
        )
        .unwrap();
        assert_eq!(result.condition, PublishCondition::CreateNew);
    }

    #[tokio::test]
    async fn a_replacement_publishes_through_the_captured_token() {
        let store = ram_store();
        let seeded = b"{\"old\":1}".to_vec();
        seed(&store, &index_meta_key("idx"), &seeded).await;
        let token = store
            .read(&index_meta_key("idx"))
            .await
            .unwrap()
            .expect("seeded")
            .token;
        let plan = plan_fixture(PublishCondition::Replace {
            token: token.as_str().to_owned(),
        });
        let candidate = b"{\"meta\":2}".to_vec();

        let (verdict, _intent) = attempt_publication(&store, &plan, &candidate)
            .await
            .unwrap();
        assert_eq!(verdict, PublicationOutcome::Published { created: false });
        assert_eq!(
            store.read_plain(&index_meta_key("idx")).await.unwrap(),
            Some(candidate)
        );
    }

    #[tokio::test]
    async fn a_stale_token_conflicts_and_preserves_the_winner() {
        let store = ram_store();
        let seeded = b"{\"old\":1}".to_vec();
        seed(&store, &index_meta_key("idx"), &seeded).await;
        let token = store
            .read(&index_meta_key("idx"))
            .await
            .unwrap()
            .expect("seeded")
            .token;
        // Another writer wins between the capture and this build's CAS.
        let winner = b"{\"winner\":1}".to_vec();
        let stored = store
            .read(&index_meta_key("idx"))
            .await
            .unwrap()
            .expect("seeded");
        store
            .compare_and_swap(&index_meta_key("idx"), &stored.token, &winner)
            .await
            .unwrap();

        let plan = plan_fixture(PublishCondition::Replace {
            token: token.as_str().to_owned(),
        });
        let candidate = b"{\"meta\":3}".to_vec();
        let (verdict, intent) = attempt_publication(&store, &plan, &candidate)
            .await
            .unwrap();
        assert_eq!(verdict, PublicationOutcome::Conflict);
        // The winner is preserved and the condition never refreshed.
        assert_eq!(
            store.read_plain(&index_meta_key("idx")).await.unwrap(),
            Some(winner)
        );
        assert_eq!(
            intent.condition,
            PublishCondition::Replace {
                token: token.as_str().to_owned(),
            }
        );
    }

    #[tokio::test]
    async fn a_create_condition_conflicts_with_an_existing_meta() {
        let store = ram_store();
        let existing = b"{\"existing\":1}".to_vec();
        seed(&store, &index_meta_key("idx"), &existing).await;
        let plan = plan_fixture(PublishCondition::CreateNew);
        let candidate = b"{\"meta\":4}".to_vec();
        let (verdict, _intent) = attempt_publication(&store, &plan, &candidate)
            .await
            .unwrap();
        assert_eq!(verdict, PublicationOutcome::Conflict);
        assert_eq!(
            store.read_plain(&index_meta_key("idx")).await.unwrap(),
            Some(existing)
        );
    }

    /// A resume whose intent predates the call cannot turn a lost
    /// conditional write into a verdict about its history: the current
    /// generation being another build's leaves the outcome unprovable.
    #[tokio::test]
    async fn a_resume_conflict_over_a_foreign_generation_is_unknown() {
        let store = ram_store();
        let plan = plan_fixture(PublishCondition::CreateNew);
        let candidate = b"{\"meta\":5}".to_vec();
        // The crash window: intent persisted, no result, and another
        // generation holds the meta.
        seed(
            &store,
            &publish_intent_key(&plan.index_id, &plan.plan_id),
            &serde_json::to_vec(&intent_for(&plan, &candidate)).unwrap(),
        )
        .await;
        let foreign = b"{\"foreign\":1}".to_vec();
        seed(&store, &index_meta_key(&plan.index_id), &foreign).await;

        let (verdict, _intent) = attempt_publication(&store, &plan, &candidate)
            .await
            .unwrap();
        assert!(
            matches!(verdict, PublicationOutcome::Unknown { .. }),
            "the history is unprovable: {verdict:?}"
        );
        // The foreign generation is preserved.
        assert_eq!(
            store
                .read_plain(&index_meta_key(&plan.index_id))
                .await
                .unwrap(),
            Some(foreign)
        );
    }

    #[tokio::test]
    async fn a_current_meta_matching_the_candidate_confirms_the_publication() {
        let store = ram_store();
        let plan = plan_fixture(PublishCondition::CreateNew);
        let candidate = b"{\"meta\":6}".to_vec();
        // The crash window with the write applied: intent persisted, no
        // result, and the current meta already holds the candidate bytes.
        seed(
            &store,
            &publish_intent_key(&plan.index_id, &plan.plan_id),
            &serde_json::to_vec(&intent_for(&plan, &candidate)).unwrap(),
        )
        .await;
        seed(&store, &index_meta_key(&plan.index_id), &candidate).await;

        let (verdict, _intent) = attempt_publication(&store, &plan, &candidate)
            .await
            .unwrap();
        assert_eq!(verdict, PublicationOutcome::Published { created: true });
        // The result record is (re-)persisted by the confirmation.
        assert!(
            store
                .read_plain(&publish_result_key(&plan.index_id, &plan.plan_id))
                .await
                .unwrap()
                .is_some()
        );
    }

    #[tokio::test]
    async fn a_result_record_proves_the_history_even_after_supersession() {
        let store = ram_store();
        let plan = plan_fixture(PublishCondition::CreateNew);
        let candidate = b"{\"meta\":7}".to_vec();
        let (verdict, _intent) = attempt_publication(&store, &plan, &candidate)
            .await
            .unwrap();
        assert_eq!(verdict, PublicationOutcome::Published { created: true });
        // Another generation replaces it; this build's resume still
        // reports its own published history and preserves the winner.
        let successor = b"{\"successor\":1}".to_vec();
        let stored = store
            .read(&index_meta_key(&plan.index_id))
            .await
            .unwrap()
            .expect("meta");
        store
            .compare_and_swap(&index_meta_key(&plan.index_id), &stored.token, &successor)
            .await
            .unwrap();
        let (verdict, _intent) = attempt_publication(&store, &plan, &candidate)
            .await
            .unwrap();
        assert_eq!(verdict, PublicationOutcome::Published { created: true });
        assert_eq!(
            store
                .read_plain(&index_meta_key(&plan.index_id))
                .await
                .unwrap(),
            Some(successor)
        );
    }

    #[tokio::test]
    async fn reconcile_verdicts_cover_every_current_state() {
        let plan = plan_fixture(PublishCondition::CreateNew);
        let candidate = b"{\"meta\":8}".to_vec();
        let key = index_meta_key(&plan.index_id);
        let intent = intent_for(&plan, &candidate);
        let fault = StoreError::Task("simulated fault".to_owned());

        // Current meta == candidate: the fault hit after the commit.
        let store = ram_store();
        seed(&store, &key, &candidate).await;
        let verdict = reconcile_after_fault(
            &store,
            &plan,
            &key,
            &intent,
            &candidate,
            candidate.len() as u64,
            crc32c(&candidate),
            &fault,
        )
        .await
        .unwrap();
        assert_eq!(verdict, PublicationOutcome::Published { created: true });

        // Current meta is another generation: history unprovable.
        let store = ram_store();
        let foreign = b"{\"foreign\":8}".to_vec();
        seed(&store, &key, &foreign).await;
        let verdict = reconcile_after_fault(
            &store,
            &plan,
            &key,
            &intent,
            &candidate,
            candidate.len() as u64,
            crc32c(&candidate),
            &fault,
        )
        .await
        .unwrap();
        assert!(matches!(verdict, PublicationOutcome::Unknown { .. }));
        assert_eq!(store.read_plain(&key).await.unwrap(), Some(foreign));

        // Meta absent under a create condition: provably not landed — a
        // retryable failure, never a fake success.
        let store = ram_store();
        let err = reconcile_after_fault(
            &store,
            &plan,
            &key,
            &intent,
            &candidate,
            candidate.len() as u64,
            crc32c(&candidate),
            &fault,
        )
        .await
        .unwrap_err();
        assert!(err.to_string().contains("provably did not land"), "{err}");
        assert!(
            store.read_plain(&key).await.unwrap().is_none(),
            "nothing was written by reconciliation"
        );

        // Meta absent under a replace condition: the token is dead, the
        // attempt is a conflict that preserves the (empty) state.
        let plan = plan_fixture(PublishCondition::Replace {
            token: "gone".to_owned(),
        });
        let intent = intent_for(&plan, &candidate);
        let key = index_meta_key(&plan.index_id);
        let store = ram_store();
        let verdict = reconcile_after_fault(
            &store,
            &plan,
            &key,
            &intent,
            &candidate,
            candidate.len() as u64,
            crc32c(&candidate),
            &fault,
        )
        .await
        .unwrap();
        assert_eq!(verdict, PublicationOutcome::Conflict);
        assert!(store.read_plain(&key).await.unwrap().is_none());

        // A reconciliation read that cannot answer: unknown, not a
        // fabricated verdict.
        let broken = broken_store();
        let verdict = reconcile_after_fault(
            &broken,
            &plan,
            &key,
            &intent,
            &candidate,
            candidate.len() as u64,
            crc32c(&candidate),
            &fault,
        )
        .await
        .unwrap();
        assert!(matches!(verdict, PublicationOutcome::Unknown { .. }));
    }

    #[tokio::test]
    async fn an_intent_for_a_different_candidate_is_refused() {
        let store = ram_store();
        let plan = plan_fixture(PublishCondition::CreateNew);
        let candidate = b"{\"meta\":9}".to_vec();
        // An intent binding different bytes: refuse instead of publishing
        // under a stale contract.
        let mut intent = intent_for(&plan, &candidate);
        intent.candidate_crc32c ^= 1;
        seed(
            &store,
            &publish_intent_key(&plan.index_id, &plan.plan_id),
            &serde_json::to_vec(&intent).unwrap(),
        )
        .await;
        let err = attempt_publication(&store, &plan, &candidate)
            .await
            .unwrap_err();
        // The refusal surfaces as a stage failure naming the binding.
        assert!(format!("{err}").contains("binds candidate"), "{err}");
        assert!(
            store
                .read_plain(&index_meta_key(&plan.index_id))
                .await
                .unwrap()
                .is_none(),
            "nothing was published"
        );
    }
}
