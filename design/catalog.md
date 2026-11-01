# Tarn Catalog Design

[简体中文](catalog.zh-CN.md)

This document defines how Tarn persists and commits control-plane metadata on object storage. See [Code Architecture](arch.md) for crate boundaries and the [MVP design](en.md) for the Source/Mount API.

## 1. Scope and guarantees

The Catalog is the sole authoritative store for Source and Mount metadata. Object storage is the only persistence layer; routes, caches and handles are derived, rebuildable state.

The MVP targets:

- **Atomic commits per Source or Mount**: readers see a complete old or new version, never a partial update.
- **Optimistic concurrency**: a writer using stale state cannot overwrite a newer committed state.
- **Delete/recreate isolation**: a new incarnation has a new generation, so an old writer cannot revive the deleted entity.
- **Recoverable commit outcomes**: an operation ID allows a timeout recovery path to determine whether publication succeeded.
- **Reads without directory listing**: normal reads resolve current to the exact immutable version object; the one listing-based read is explicit entity enumeration (§6).

The MVP **does not provide multi-entity transactions across Sources, across Mounts, or between Sources and Mounts**. A global lock or global current must not be used to imply otherwise.

The current implementation provides object layout, persistence envelopes, pure state transitions, the OpenDAL object store (in `tarn-storage`), the Source repository and the Source HTTP API. On S3 the conditional writes run server-side (`If-None-Match: *` / `If-Match`); `ram` and `fs` use lock-serialized writes with content-hash tokens, scoped to one process and one host respectively. Per-vendor conditional-write behavior of concrete S3-compatible services still requires verification against each declared backend.

## 2. Why current is needed

Immutable version objects hold complete records but do not identify the published version. `current.json` is the single commit point for each Source/Mount:

1. Write the complete new version to an immutable object.
2. Conditionally switch current.
3. Only a successful current switch publishes the new version.

Overwriting a business record may be a single-object atomic write, but it does not provide stale-write protection, deletion generations, history or recovery semantics. Uploaded but unpublished version objects are invisible to readers.

## 3. Object layout

```text
_tarn/v1/
├── catalog.json
├── sources/
│   └── <encoded-source-name>/
│       ├── current.json
│       └── generations/
│           └── <020-digit-generation>/
│               └── versions/
│                   ├── <020-digit-version>.json
│                   └── ...
└── mounts/
    └── <encoded-mount-path>/
        ├── current.json
        └── generations/
            └── <020-digit-generation>/
                └── versions/
                    ├── <020-digit-version>.json
                    └── ...
```

For example, version 2 of generation 1 of Source `s3-prod`:

```text
_tarn/v1/sources/s3-prod/generations/00000000000000000001/versions/00000000000000000002.json
```

The current pointer for Mount `/finance/reports`:

```text
_tarn/v1/mounts/%2Ffinance%2Freports/current.json
```

Names and logical paths are percent-encoded into one key component, preventing collisions and extra path segments. Fixed-width decimal numbers make version keys sortable, but normal reads **must not list objects or infer current from the largest version**.

Generation belongs in the version path. Reusing `version 1` after deletion would overwrite immutable history and could let asynchronous GC delete a new incarnation's records.

## 4. The root descriptor is not a transaction pointer

`catalog.json` describes the control-plane format and the identity of a Catalog initialization:

```json
{
  "schema_version": 1,
  "epoch": "01JYCATALOG..."
}
```

- `schema_version` governs persistence-format evolution.
- `epoch` changes only when the whole Catalog is deliberately reinitialized.
- It is not involved in every Source/Mount commit.
- It is neither a global lock nor a multi-entity transaction mechanism.

Initialization must use `If-None-Match: *` or an equivalent mechanism to avoid overwriting a concurrently initialized descriptor. Existing descriptors must be validated before any write; unsupported formats must not be modified.

## 5. Current and version records

An active current example:

```json
{
  "schema_version": 1,
  "entity": "_tarn/v1/mounts/%2Ffinance%2Freports",
  "state": "active",
  "generation": 3,
  "version": 42,
  "record_key": "_tarn/v1/mounts/%2Ffinance%2Freports/generations/00000000000000000003/versions/00000000000000000042.json",
  "operation_id": "01JYOPERATION...",
  "committed_at": 1793404800
}
```

`record_key` references an immutable record belonging to exactly this entity, generation and version. Readers validate that ownership before following it. `committed_at` is a Unix timestamp in seconds for audit/debugging, not a concurrency token.

A version object should hold a complete business state rather than require an undefined chain of diffs. A future Mount record envelope should look like:

```json
{
  "schema_version": 1,
  "entity": "mount",
  "generation": 3,
  "version": 42,
  "spec": {
    "source": "s3-prod",
    "subpath": "finance/quarterly_reports",
    "format": "iceberg",
    "vector_schema": { "column": "embedding", "metric": "cosine" },
    "cache_policy": { "metadata_ttl_seconds": 300 }
  }
}
```

The business version envelope is a subsequent repository contract; current and state transitions are the code implemented here. Persistence models remain separate from HTTP DTOs, and static credentials must never appear in API responses.

## 6. Read protocol

To read a Source/Mount:

1. Read its exact `current.json` key.
2. Validate schema version, entity, generation, version and record key.
3. For a tombstone, return Not Found to normal callers while retaining the tombstone for write coordination.
4. For active state, read the exact record key.
5. Validate the version record's identity and integrity before constructing the domain object.

A reader observes one committed view. A concurrent commit may publish a newer current while the reader still uses its complete immutable old version. Current and its version object are not a cross-object transaction, so GC must respect active-reader retention or reference protection.

### Listing

`GET /v1/sources` and `GET /v1/mounts` enumerate entities; this is the only read path allowed to list:

1. List the `sources/` or `mounts/` prefix recursively for `current.json` objects; version objects and foreign keys are ignored.
2. Re-read each found pointer and validate it exactly like a single-entity read.
3. Skip tombstoned entities: deleted entities do not appear.

Listing is eventually consistent per entity: each listed entity reflects one committed state at some point during the call, and entities committed or deleted concurrently may appear or disappear relative to each other. There is no cross-entity snapshot.

## 7. Create, update and delete

### Create

1. Observe that current is absent.
2. Build an immutable generation 1, version 1 record.
3. Upload the complete version object.
4. Create current with `If-None-Match: *`.
5. Return Created only after conditional publication succeeds.

If current exists, creation is not an ordinary update. A tombstone requires the recreate protocol.

### Update

1. Read current and retain its storage ETag or object-version token.
2. Validate business requirements and the expected generation/version.
3. Generate an operation ID and a complete next version.
4. Write the new immutable version object.
5. Replace current with `If-Match` for the previous storage token.
6. Success is the commit; ConditionNotMatch is a conflict.

After a conflict, reload current and revalidate all business requirements. Never blindly repeat the same CAS or overwrite the newer current. An unpublished version object may be reused, but has no effect until current references it.

**State checks and ETag conditional writes have different jobs:**

- Generation/version checks validate business state and incarnation identity.
- The ETag/object-version token enforces the storage-side publication precondition.
- Computing a next version locally does not publish it atomically.

In particular, two nodes can independently construct the same next version from the same old current. Only backend conditional publication decides which one wins; a local state-machine test cannot simulate that mutual exclusion.

### Delete

1. Read active current and retain its storage token.
2. Build a tombstone current with the same generation/version as its precondition.
3. Replace current using `If-Match`.
4. Normal readers no longer see the entity after successful publication.
5. Reclaim history asynchronously; never erase current and history in the commit path.

Tombstone example:

```json
{
  "schema_version": 1,
  "entity": "_tarn/v1/sources/s3-prod",
  "state": "tombstone",
  "generation": 3,
  "operation_id": "01JYDELETE...",
  "committed_at": 1793404900
}
```

### Recreate under the same name

Only a tombstone can be recreated. Read the tombstone, build a version 1 object under generation + 1, and conditionally switch current using the tombstone's storage token.

Writers from the old incarnation cannot pass the new generation check. Immutable old records remain separate from the new incarnation.

## 8. Conditional writes are not a portable assumption

S3, S3-compatible services and OpenDAL backends do not all provide identical conditional-write guarantees. Every supported backend needs verification of:

- Whether `If-None-Match: *` provides mutually exclusive creation.
- Whether `If-Match` compares the object's current ETag.
- Whether competing writes produce a recognizable condition conflict.
- Whether its ETag is a safe CAS token.
- When a successful current write becomes visible to other clients.
- Which failures leave the outcome unknown.

If a backend lacks safe conditional writes, the honest options are:

1. Declare it unsupported for multi-writer deployments and enforce a single-writer topology.
2. Introduce an external coordination service with real CAS/transaction capabilities.

Plain overwrites, local locks, process mutexes and read-then-write are not atomic multi-node commits. Passing single-process tests does not establish the protocol. An external coordinator would also require revisiting the object-storage-only persistence constraint.

## 9. Unknown outcomes, retries and idempotency

A response can be lost after current was switched. Every write needs a stable operation ID:

- Store it in the candidate current for create/update/delete/recreate.
- After a timeout, reread current first.
- If its operation ID matches and the state is the expected result, the operation already succeeded.
- Otherwise reload the latest state and revalidate its requirements.
- If the result cannot be established, report an unknown outcome rather than claiming failure.

Retries of one logical operation reuse its operation ID. Distinct logical operations use distinct IDs. The current pointer retains only the latest operation ID; it is not a complete idempotency-result history.

## 10. Referential integrity and multi-entity transactions

Reading an existing Source while creating a Mount does not prevent another node from deleting that Source before Mount publication. A Mount-only CAS cannot lock the Source.

The MVP therefore chooses explicit limits:

- A Mount holds the Source's logical name.
- Resolve the Source again when using the Mount.
- Report a clear invalid-reference error if it is absent or unavailable.
- Do not claim foreign-key transactional guarantees between Source and Mount lifecycles.
- Rejecting deletion of referenced Sources would require reference tracking, deletion states and recovery, or a genuinely transactional Catalog.

Atomically switching multiple Mounts would require a separate transaction record and batch-publication protocol. A global current would serialize unrelated writes and introduce namespace-wide copying, read-consistency, recovery and GC concerns; it is not the MVP default.

## 11. Caches, routes and in-flight operations

Routes and Source/Mount handles are derived caches of published current state:

- Locate published versions only through current, never by scanning versions.
- Cache-update failure does not change authoritative metadata.
- Unmount publishes a tombstone and invalidates the route cache.
- A query holding an old handle can finish on its immutable version, or be cancelled under a separate explicit policy.
- Source updates have their own connection and in-flight-query lifecycle; a Mount pointer swap does not solve that problem.

## 12. Garbage collection and recovery

Because version objects are written before current, a crash can leave unreachable objects. GC is asynchronous maintenance:

- Never delete the object referenced by current.
- Never delete candidates within the commit-retention window that an in-flight commit may publish.
- Never delete old versions still available to active readers.
- Retain tombstones as long as deletion coordination requires them.
- Old versions become candidates only after a newer current is published.
- GC failure does not affect read correctness.

Retention is a correctness and operational parameter; an old-looking key alone is not safe to delete. Before implementing GC, define maximum commit duration, reader snapshot retention, clock-skew assumptions and recovery scan rules.

## 13. Implementation order and tests

1. Keep current/version serialization, identity validation and state transitions covered by pure Rust tests.
2. Implement the OpenDAL repository, separating immutable record writes from conditional current publication.
3. Run concurrent create, update, delete/recreate and unknown-outcome tests on every backend claimed as supported.
4. Add route-cache and reader-retention rules before implementing GC.
5. Claim only consistency capabilities proven against real backends in code and API documentation.

The decisive tests are not JSON round trips: two writers using the same ETag must have exactly one winner; an old generation must not overwrite a new incarnation; a timeout retry must not publish twice; and GC must not remove the version referenced by current too early.
