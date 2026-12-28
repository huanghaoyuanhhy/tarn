//! The publication of one generation's index meta as a version-chain commit
//! (index-build design §11, TIDX design §9.4).
//!
//! The publication protocol has four durable milestones, in this order:
//!
//! 1. **Candidate** — the complete index meta bytes, constructed only from
//!    validated build facts. The bytes are deterministic (no timestamps),
//!    so a resumed build re-derives identical candidates.
//! 2. **Intent** — persisted (`create_new`, immutable) *before* the commit:
//!    the candidate's length and CRC32C plus the build's original
//!    publication condition, verbatim. A crash, timeout or lost response
//!    after the commit leaves this record as the evidence of exactly what
//!    was attempted and under which condition.
//! 3. **Commit** — one atomic create at the captured head's next version:
//!    `create_new(versions/{base+1})`, the same primitive the catalog's
//!    submit loop uses. The condition is never refreshed: a conflict ends
//!    the attempt and preserves whatever generation won (§11: do not copy
//!    the catalog's read/retry/upsert loop — a build cannot rebase).
//! 4. **Result** — persisted once the commit definitively succeeded, or the
//!    chain head provably holds this candidate. Its absence is never
//!    evidence of failure: reconciliation against the chain head and the
//!    intent decides.
//!
//! Source, Mount, and index meta are separate objects. The revision gate
//! the driver runs immediately before the commit cannot make that check and
//! the write one atomic transaction — a configuration change between them
//! may still let this meta land late; the published binding is what lets a
//! later query reject it (TIDX design §9.4).

use tarn_core::tenant::TenantId;
use tarn_index::crc32c::crc32c;
use tarn_index::meta::{
    index_meta_head_from_keys, index_meta_version_key, index_meta_versions_prefix,
};
use tarn_storage::Bytes;
use tarn_storage::opendal::{ObjectStore, StoreError};

use crate::meta::{PublishIntent, PublishResult};
use crate::plan::{BuildPlanRecord, PublishCondition};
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
    candidate: impl Into<Bytes>,
) -> Result<(PublicationOutcome, PublishIntent), StageStop> {
    let candidate = candidate.into();
    let candidate_len = candidate.len() as u64;
    let candidate_crc32c = crc32c(&candidate);
    let versions_prefix = index_meta_versions_prefix(&plan.tenant, &plan.index_id);

    // Milestone 2: the intent. An existing one is verified against this
    // plan and this candidate and reused verbatim — its condition is the
    // original, never re-derived from current state. Freshness matters for
    // the commit verdicts: an intent minted inside this call has no crash
    // window before the commit, so the create's verdict is authoritative
    // for this build's publication history.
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
            let intent_key =
                crate::meta::publish_intent_key(&plan.tenant, &plan.index_id, &plan.plan_id);
            match state.create_new(&intent_key, bytes).await {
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

    // Confirm-before-commit: a previous attempt may have won the create but
    // died before its result record. The chain head holding exactly this
    // candidate is proof of success — re-running the create would be a
    // pointless write of our own bytes into a lower slot.
    match read_head(state, &versions_prefix, &plan.tenant, &plan.index_id).await? {
        Some((_, current)) if current == candidate => {
            persist_result(state, plan, &intent, candidate_len, candidate_crc32c).await;
            return Ok((
                PublicationOutcome::Published {
                    created: matches!(intent.condition, PublishCondition::CreateNew),
                },
                intent,
            ));
        }
        _ => {}
    }

    // The publication target follows the intent's condition: the slot after
    // the captured head.
    let target_version = match intent.condition {
        PublishCondition::CreateNew => 1,
        PublishCondition::Replace { base_version } => {
            base_version.checked_add(1).ok_or_else(|| {
                StageStop::Failed("the captured meta chain head is exhausted".to_owned())
            })?
        }
    };
    let key =
        index_meta_version_key(&plan.tenant, &plan.index_id, target_version).ok_or_else(|| {
            StageStop::Failed("the publication target is not a chain version".to_owned())
        })?;

    // Milestone 3: one atomic create at the captured head's next slot.
    // `ConditionNotMatch` is a verdict, never a reason to refresh anything.
    // An ambiguous backend fault is reconciled against the chain head (and,
    // for a create condition, retried once — create-on-absent can never
    // overwrite).
    let created = matches!(intent.condition, PublishCondition::CreateNew);
    match state.create_new(&key, candidate.clone()).await {
        Ok(()) => {
            // Head assertion: our slot must be the chain's maximum. A
            // crashed writer's abandoned landing can leave debris inside the
            // captured window, and a create into such a slot lands below the
            // head — invisible to every reader. Delete it and report the
            // verdict the head implies.
            let keys = state.list(&versions_prefix).await.map_err(|err| {
                StageStop::Failed(format!(
                    "the meta chain could not be listed after the create: {err}"
                ))
            })?;
            if index_meta_head_from_keys(&plan.tenant, &plan.index_id, &keys)
                == Some(target_version)
            {
                // Definitive success. The result record is best-effort
                // bookkeeping: a failure here does not un-publish, and the
                // next resume confirms through the chain head.
                persist_result(state, plan, &intent, candidate_len, candidate_crc32c).await;
                Ok((PublicationOutcome::Published { created }, intent))
            } else {
                let _ = state.delete(&key).await;
                if intent_was_fresh {
                    Ok((PublicationOutcome::Conflict, intent))
                } else {
                    Ok((
                        PublicationOutcome::Unknown {
                            detail: "the create landed below the chain head, which is another \
                                     generation; whether this build's original attempt \
                                     published before being superseded cannot be proven"
                                .to_owned(),
                        },
                        intent,
                    ))
                }
            }
        }
        Err(StoreError::ConditionNotMatch) if intent_was_fresh => {
            // No crash window separates the intent from the create: the
            // verdict is authoritative for this build's publication
            // attempt. Another writer won; the winner is preserved.
            Ok((PublicationOutcome::Conflict, intent))
        }
        Err(StoreError::ConditionNotMatch) => {
            // A resume re-attempting under a pre-existing intent: a crash
            // window may separate the original create from this one, and
            // the head being another build's cannot prove whether the
            // original attempt published before being superseded (§11).
            // The re-attempt provably did not land; the history is
            // unprovable — report unknown and preserve the winner.
            Ok((
                PublicationOutcome::Unknown {
                    detail: "the re-attempt's slot is occupied and the chain head is another \
                             generation; whether this build's original attempt published \
                             before being superseded cannot be proven"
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
                match state.create_new(&key, candidate.clone()).await {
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
                            &intent,
                            &candidate,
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
                        &intent,
                        &candidate,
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
///   meaningful; for a replace condition the captured head has vanished
///   from the chain, so the attempt is dead: a conflict that preserves the
///   (empty) published state;
/// - the reconciliation read fails → unknown: no verdict without
///   evidence.
///
/// Nothing here refreshes a condition, overwrites another generation, or
/// deletes the current meta to resolve uncertainty.
///
/// # Errors
/// A retryable [`StageStop::Failed`] when the create condition provably
/// did not land; the uncertainty verdicts are outcomes, not errors.
#[allow(clippy::too_many_arguments)] // one reconcile contract, explicit inputs
async fn reconcile_after_fault(
    state: &ObjectStore,
    plan: &BuildPlanRecord,
    intent: &PublishIntent,
    candidate: &[u8],
    candidate_len: u64,
    candidate_crc32c: u32,
    cas_error: &StoreError,
) -> Result<PublicationOutcome, StageStop> {
    let created = matches!(intent.condition, PublishCondition::CreateNew);
    // The reconciliation read uses the publication's own uncertainty
    // verdict: a read that cannot answer after an ambiguous commit leaves
    // the outcome unprovable — `unknown`, not a stage failure the operator
    // would read as "not published".
    let versions_prefix = index_meta_versions_prefix(&plan.tenant, &plan.index_id);
    let current = match read_head(state, &versions_prefix, &plan.tenant, &plan.index_id).await {
        Ok(current) => current,
        Err(read_err) => {
            return Ok(PublicationOutcome::Unknown {
                detail: format!(
                    "the commit failed ({cas_error}) and the reconciliation read failed too \
                     ({read_err}); the outcome is unprovable"
                ),
            });
        }
    };
    match current {
        Some((_, current)) if current == candidate => {
            persist_result(state, plan, intent, candidate_len, candidate_crc32c).await;
            Ok(PublicationOutcome::Published { created })
        }
        Some(_) => Ok(PublicationOutcome::Unknown {
            detail: format!(
                "the commit failed ({cas_error}) and the chain head is another \
                 generation; whether an earlier attempt of this build published before \
                 being superseded cannot be proven"
            ),
        }),
        None => match intent.condition {
            PublishCondition::CreateNew => Err(StageStop::Failed(format!(
                "the commit failed ({cas_error}) and the meta chain is empty: the \
                 publication provably did not land; resume retries with the original \
                 condition"
            ))),
            PublishCondition::Replace { .. } => Ok(PublicationOutcome::Conflict),
        },
    }
}

/// Read the chain head's version and bytes, if anything was published.
///
/// # Errors
/// A stop reason on store faults: a read that cannot answer is an
/// uncertainty, never evidence.
async fn read_head(
    state: &ObjectStore,
    versions_prefix: &str,
    tenant: &TenantId,
    index_id: &str,
) -> Result<Option<(u64, tarn_storage::Bytes)>, StageStop> {
    let keys = state.list(versions_prefix).await.map_err(|err| {
        StageStop::Failed(format!("the index meta chain could not be listed: {err}"))
    })?;
    let Some(head) = index_meta_head_from_keys(tenant, index_id, &keys) else {
        return Ok(None);
    };
    let key = index_meta_version_key(tenant, index_id, head).expect("the head is a chain version");
    let bytes = state.read_plain(&key).await.map_err(|err| {
        StageStop::Failed(format!("the current index meta could not be read: {err}"))
    })?;
    Ok(bytes.map(|bytes| (head, bytes)))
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
    let key = crate::meta::publish_intent_key(&plan.tenant, &plan.index_id, &plan.plan_id);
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
    let key = crate::meta::publish_result_key(&plan.tenant, &plan.index_id, &plan.plan_id);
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
    let key = crate::meta::publish_result_key(&plan.tenant, &plan.index_id, &plan.plan_id);
    if let Err(err) = state.create_new(&key, bytes).await {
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
    use crate::meta::{PUBLISH_INTENT_SCHEMA_VERSION, publish_intent_key, publish_result_key};
    use crate::plan::{PlanBinding, PublishCondition};
    use tarn_core::source::{Credentials, S3ProviderConfig, SourceSpec};
    use tarn_storage::opendal::ObjectStore;

    /// The head of an index's meta chain, if anything was published.
    async fn meta_bytes(store: &ObjectStore, plan: &BuildPlanRecord) -> Option<Vec<u8>> {
        read_head(
            store,
            &index_meta_versions_prefix(&plan.tenant, &plan.index_id),
            &plan.tenant,
            &plan.index_id,
        )
        .await
        .unwrap()
        .map(|(_, bytes)| bytes.to_vec())
    }

    /// Seed one meta version into the chain.
    async fn seed_meta(
        store: &ObjectStore,
        tenant: &TenantId,
        index_id: &str,
        version: u64,
        bytes: impl Into<Bytes>,
    ) {
        store
            .create_new(
                &index_meta_version_key(tenant, index_id, version).unwrap(),
                bytes,
            )
            .await
            .unwrap();
    }

    /// A minimal valid plan record: the publication mechanics only read
    /// its identity triple and its captured condition.
    fn plan_fixture(condition: PublishCondition) -> BuildPlanRecord {
        let plan = BuildPlanRecord {
            schema_version: crate::plan::PLAN_SCHEMA_VERSION,
            tenant: TenantId::default_tenant(),
            plan_id: uuid::Uuid::new_v4().to_string(),
            index_generation: uuid::Uuid::new_v4().to_string(),
            index_id: "01927441-8ea5-7f47-a2b5-6f42a2f79c1f".to_owned(),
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

    async fn seed(store: &ObjectStore, key: &str, bytes: impl Into<Bytes>) {
        store.create_new(key, bytes).await.unwrap();
    }

    #[tokio::test]
    async fn a_first_publication_creates_and_records_the_result() {
        let store = ram_store();
        let plan = plan_fixture(PublishCondition::CreateNew);
        let candidate = Bytes::from_static(b"{\"meta\":1}");

        let (verdict, _intent) = attempt_publication(&store, &plan, candidate.clone())
            .await
            .unwrap();
        assert_eq!(verdict, PublicationOutcome::Published { created: true });
        assert_eq!(meta_bytes(&store, &plan).await, Some(candidate.to_vec()));
        let intent: PublishIntent = serde_json::from_slice(
            &store
                .read_plain(&publish_intent_key(
                    &plan.tenant,
                    &plan.index_id,
                    &plan.plan_id,
                ))
                .await
                .unwrap()
                .expect("intent"),
        )
        .unwrap();
        assert_eq!(intent.condition, PublishCondition::CreateNew);
        let result: PublishResult = serde_json::from_slice(
            &store
                .read_plain(&publish_result_key(
                    &plan.tenant,
                    &plan.index_id,
                    &plan.plan_id,
                ))
                .await
                .unwrap()
                .expect("result"),
        )
        .unwrap();
        assert_eq!(result.condition, PublishCondition::CreateNew);
    }

    #[tokio::test]
    async fn a_replacement_publishes_through_the_captured_head() {
        let store = ram_store();
        seed_meta(
            &store,
            &TenantId::default_tenant(),
            "01927441-8ea5-7f47-a2b5-6f42a2f79c1f",
            1,
            Bytes::from_static(b"{\"old\":1}"),
        )
        .await;
        let plan = plan_fixture(PublishCondition::Replace { base_version: 1 });
        let candidate = Bytes::from_static(b"{\"meta\":2}");

        let (verdict, _intent) = attempt_publication(&store, &plan, candidate.clone())
            .await
            .unwrap();
        assert_eq!(verdict, PublicationOutcome::Published { created: false });
        assert_eq!(meta_bytes(&store, &plan).await, Some(candidate.to_vec()));
    }

    #[tokio::test]
    async fn a_stale_head_conflicts_and_preserves_the_winner() {
        let store = ram_store();
        seed_meta(
            &store,
            &TenantId::default_tenant(),
            "01927441-8ea5-7f47-a2b5-6f42a2f79c1f",
            1,
            Bytes::from_static(b"{\"old\":1}"),
        )
        .await;
        // Another writer wins between the capture and this build's commit.
        let winner = Bytes::from_static(b"{\"winner\":1}");
        seed_meta(
            &store,
            &TenantId::default_tenant(),
            "01927441-8ea5-7f47-a2b5-6f42a2f79c1f",
            2,
            winner.clone(),
        )
        .await;

        let plan = plan_fixture(PublishCondition::Replace { base_version: 1 });
        let candidate = Bytes::from_static(b"{\"meta\":3}");
        let (verdict, intent) = attempt_publication(&store, &plan, candidate).await.unwrap();
        assert_eq!(verdict, PublicationOutcome::Conflict);
        // The winner is preserved and the condition never refreshed.
        assert_eq!(meta_bytes(&store, &plan).await, Some(winner.to_vec()));
        assert_eq!(
            intent.condition,
            PublishCondition::Replace { base_version: 1 }
        );
    }

    #[tokio::test]
    async fn a_create_condition_conflicts_with_an_existing_meta() {
        let store = ram_store();
        let existing = Bytes::from_static(b"{\"existing\":1}");
        seed_meta(
            &store,
            &TenantId::default_tenant(),
            "01927441-8ea5-7f47-a2b5-6f42a2f79c1f",
            1,
            existing.clone(),
        )
        .await;
        let plan = plan_fixture(PublishCondition::CreateNew);
        let candidate = Bytes::from_static(b"{\"meta\":4}");
        let (verdict, _intent) = attempt_publication(&store, &plan, candidate).await.unwrap();
        assert_eq!(verdict, PublicationOutcome::Conflict);
        assert_eq!(meta_bytes(&store, &plan).await, Some(existing.to_vec()));
    }

    /// A resume whose intent predates the call cannot turn a lost
    /// conditional write into a verdict about its history: the current
    /// generation being another build's leaves the outcome unprovable.
    #[tokio::test]
    async fn a_resume_conflict_over_a_foreign_generation_is_unknown() {
        let store = ram_store();
        let plan = plan_fixture(PublishCondition::CreateNew);
        let candidate = Bytes::from_static(b"{\"meta\":5}");
        // The crash window: intent persisted, no result, and another
        // generation holds the meta.
        seed(
            &store,
            &publish_intent_key(&plan.tenant, &plan.index_id, &plan.plan_id),
            serde_json::to_vec(&intent_for(&plan, &candidate)).unwrap(),
        )
        .await;
        let foreign = Bytes::from_static(b"{\"foreign\":1}");
        seed_meta(&store, &plan.tenant, &plan.index_id, 1, foreign.clone()).await;

        let (verdict, _intent) = attempt_publication(&store, &plan, candidate).await.unwrap();
        assert!(
            matches!(verdict, PublicationOutcome::Unknown { .. }),
            "the history is unprovable: {verdict:?}"
        );
        // The foreign generation is preserved.
        assert_eq!(meta_bytes(&store, &plan).await, Some(foreign.to_vec()));
    }

    #[tokio::test]
    async fn a_current_meta_matching_the_candidate_confirms_the_publication() {
        let store = ram_store();
        let plan = plan_fixture(PublishCondition::CreateNew);
        let candidate = Bytes::from_static(b"{\"meta\":6}");
        // The crash window with the write applied: intent persisted, no
        // result, and the current meta already holds the candidate bytes.
        seed(
            &store,
            &publish_intent_key(&plan.tenant, &plan.index_id, &plan.plan_id),
            serde_json::to_vec(&intent_for(&plan, &candidate)).unwrap(),
        )
        .await;
        seed_meta(&store, &plan.tenant, &plan.index_id, 1, candidate.clone()).await;

        let (verdict, _intent) = attempt_publication(&store, &plan, candidate).await.unwrap();
        assert_eq!(verdict, PublicationOutcome::Published { created: true });
        // The result record is (re-)persisted by the confirmation.
        assert!(
            store
                .read_plain(&publish_result_key(
                    &plan.tenant,
                    &plan.index_id,
                    &plan.plan_id
                ))
                .await
                .unwrap()
                .is_some()
        );
    }

    #[tokio::test]
    async fn reconcile_verdicts_cover_every_current_state() {
        let plan = plan_fixture(PublishCondition::CreateNew);
        let candidate = b"{\"meta\":8}".to_vec();
        let intent = intent_for(&plan, &candidate);
        let fault = StoreError::Task("simulated fault".to_owned());

        // Chain empty under a create condition: provably not landed — a
        // retryable failure, never a fake success.
        let store = ram_store();
        let err = reconcile_after_fault(
            &store,
            &plan,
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
            meta_bytes(&store, &plan).await.is_none(),
            "nothing was written by reconciliation"
        );

        // Chain empty under a replace condition: the captured head has
        // vanished, the attempt is a conflict that preserves the (empty)
        // state.
        let plan = plan_fixture(PublishCondition::Replace { base_version: 7 });
        let intent = intent_for(&plan, &candidate);
        let store = ram_store();
        let verdict = reconcile_after_fault(
            &store,
            &plan,
            &intent,
            &candidate,
            candidate.len() as u64,
            crc32c(&candidate),
            &fault,
        )
        .await
        .unwrap();
        assert_eq!(verdict, PublicationOutcome::Conflict);
        assert!(meta_bytes(&store, &plan).await.is_none());

        // A reconciliation read that cannot answer: unknown, not a
        // fabricated verdict.
        let broken = broken_store();
        let verdict = reconcile_after_fault(
            &broken,
            &plan,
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
            &publish_intent_key(&plan.tenant, &plan.index_id, &plan.plan_id),
            serde_json::to_vec(&intent).unwrap(),
        )
        .await;
        let err = attempt_publication(&store, &plan, candidate)
            .await
            .unwrap_err();
        // The refusal surfaces as a stage failure naming the binding.
        assert!(format!("{err}").contains("binds candidate"), "{err}");
        assert!(
            meta_bytes(&store, &plan).await.is_none(),
            "nothing was published"
        );
    }
}
