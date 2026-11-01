# Tarn Catalog Design

[简体中文](catalog.zh-CN.md)

This document defines how Tarn persists and commits Source and Mount metadata on
object storage. See [Code Architecture](arch.md) for crate boundaries and the
[MVP design](en.md) for the Source/Mount API.

## 1. Scope and guarantees

The Catalog is the sole authoritative store for Source and Mount metadata. Object
storage is the only persistence layer; routes, caches and handles are derived,
rebuildable state.

Tarn stores **one object per entity**. The complete current record lives in that
object, and the commit is a single conditional PUT. The MVP targets:

- **Atomic publication**: a reader sees the complete old record or the complete
  new record, never a partial update.
- **Optimistic concurrency**: a writer that read a stale object loses the
  compare-and-swap, re-reads the published record and retries (or receives 409).
- **Delete/recreate isolation**: every write carries a fresh random `revision`,
  so the bytes and storage token change even when the spec does not. A token
  captured before a delete/recreate can never match the new incarnation, which
  defeats ABA on backends whose token is a content hash.
- **Credential removal on delete**: a tombstone replaces the spec with `null`, so
  deleting a Source also removes its static credentials from the live record.
- **Recoverable outcomes without operation IDs**: a `PUT` is idempotent by value
  and a `GET` resolves an unknown outcome; a `DELETE` of an already deleted
  entity returns `404`. There is no operation-ID history to reconcile.
- **Reads without listing**: a single entity read is one `GET`; listing is the
  only listing path and exists only for entity enumeration.

The MVP **does not** provide:

- history, audit or time travel inside the entity object;
- multi-entity transactions across Sources, Mounts, or between them;
- referential integrity between a Mount and its Source;
- automatic tombstone garbage collection;
- safe conditional writes on a backend that has not been verified (see §7).

## 2. One object per entity

```text
_tarn/v1/
├── catalog.json                      # format descriptor
├── sources/
│   └── <encoded-source-name>.json
├── mounts/
│   └── <encoded-mount-path>.json
└── .writer.lock                      # fs backend only
```

A Source name or Mount path is percent-encoded into one key component;
`/finance/reports` becomes `%2Ffinance%2Freports`. The encoding prevents a name
or path from adding key segments.

Why one object instead of a pointer plus immutable version records:

- a Source/Mount record is small; a single `PUT` publishes it atomically;
- there is no window between writing a record and publishing a pointer, so a
  pointer can never reference a record written by another operation;
- a normal read is one `GET`, not pointer-plus-record;
- listing reads one object per entity, not a pointer plus a record.

The previous nested layout (`<entity>/current.json` plus
`generations/<g>/versions/<v>.json`) is not read. There is no production data;
an old test bucket should be wiped or use a fresh base path.

## 3. Record schema

An active record:

```json
{
  "schema_version": 1,
  "entity": "source",
  "revision": "8f14e45fceea167a5a36dedd4bea2543",
  "created_at": 1793404800,
  "updated_at": 1793404900,
  "deleted_at": null,
  "spec": {
    "provider": "s3",
    "provider_config": {
      "bucket": "corp-lakehouse",
      "base_path": "warehouse",
      "region": "us-west-2",
      "cred": { "type": "iam" }
    }
  }
}
```

A tombstone:

```json
{
  "schema_version": 1,
  "entity": "source",
  "revision": "b6d767d2f8ed5d21a44b0e5886680cb9",
  "created_at": 1793404800,
  "updated_at": 1793405200,
  "deleted_at": 1793405200,
  "spec": null
}
```

Fields:

- `schema_version` — record format version. Unsupported versions are refused, not
  overwritten.
- `entity` — `"source"` or `"mount"`. A Mount record is stored as `"mount"` even
  though its key lives under `mounts/`.
- `revision` — a fresh UUID on every write. It is the write token used for
  ABA protection and for a future client-facing `If-Match`; it is **not** a
  history chain. Only the latest revision is stored.
- `created_at` — when the current incarnation was first created. It is carried
  forward across updates and reset on recreate.
- `updated_at` — when this record was last written (including a delete).
- `deleted_at` — `null` for an active record; the deletion timestamp for a
  tombstone.
- `spec` — the complete `SourceSpec` or `MountSpec`; `null` for a tombstone.

Invariants validated on write and on read:

- the schema and entity tag match;
- `revision` is non-empty;
- active (`spec` present, `deleted_at` absent) or tombstone (`spec` absent,
  `deleted_at` present), never a mix;
- an active spec passes `SourceSpec::validate` or `MountSpec::validate`.

## 4. The descriptor

`_tarn/v1/catalog.json` describes the control-plane format:

```json
{
  "schema_version": 1,
  "epoch": "01JYCATALOG..."
}
```

`epoch` changes only when the whole catalog is deliberately reinitialized. The
descriptor is **not** a transaction pointer and is not involved in entity
commits. Initialization uses `If-None-Match: *` to avoid overwriting a
concurrently created descriptor; an existing descriptor is validated and
returned, so a process logs the actual epoch rather than a locally generated
one.

## 5. Read protocol

To read a Source/Mount:

1. `GET` the exact key.
2. Parse the record and validate its schema, entity tag and identity.
3. Reject a tombstone as `NotFound`.
4. Validate the active spec.
5. Return the spec together with `revision`, `created_at` and `updated_at`.

There is no pointer to follow and no record key to validate. A concurrent write
may replace the object after the read; the reader already has a complete,
self-contained value.

### Listing

`GET /v1/sources` and `GET /v1/mounts` enumerate active entities. Listing is the
only operation that lists:

1. List the `sources/` or `mounts/` prefix recursively.
2. Keep only direct `<encoded>.json` keys; the descriptor, the writer lock and
   any nested key are not entities.
3. Read each object, validate it, and skip tombstones.
4. Sort by name or logical path.

Listing is eventually consistent per entity: each entry reflects one committed
state at some point during the call, and entries committed or deleted
concurrently may appear or disappear relative to each other. There is no
cross-entity snapshot.

## 6. Create, update, delete and recreate

All mutations use the same sequence: read the current object (if any), build a
complete record with a fresh `revision`, and publish it with one conditional
write.

### Create

1. Read the exact key; it must be absent.
2. Build an active record with `created_at = updated_at = now`.
3. `PUT` with `If-None-Match: *`.
4. Return Created only after that write succeeds.

### Update

1. Read the current active record and retain its storage token.
2. If the spec is identical, return the current record unchanged (no write, no
   new revision).
3. Build the next active record, carrying `created_at` and setting
   `updated_at = now` and a new `revision`.
4. `PUT` with `If-Match` on the token from step 1.
5. Success is the commit; a condition failure is a lost race.

If the entity is tombstoned, `PUT` recreates it (see below).

### Delete

1. Read the active record and retain its storage token.
2. Build a tombstone: `deleted_at = updated_at = now`, `spec = null`, a new
   `revision`; carry `created_at`.
3. `PUT` with `If-Match`.
4. Normal reads no longer see the entity. The tombstone is retained.
5. Deleting an absent or already deleted entity returns `NotFound`.

### Recreate

A `PUT` on a tombstone builds a fresh active record with
`created_at = updated_at = now`, a new `revision` and the supplied spec, then
replaces the tombstone with `If-Match` on its token. The old incarnation's
writers cannot win: their token belongs to an object whose bytes no longer
exist, and the new record's revision makes the bytes unique.

### Lost races

A condition failure means another writer published first. The repository
re-reads the current record and retries with a bounded attempt count (32). A
yield between attempts prevents one writer from starving another in a tight
read/CAS loop. When the attempts are exhausted, the API returns `409 Conflict`.

`PUT` is an upsert: if the entity is deleted concurrently, the retry recreates
it. Re-publishing an identical active spec is a no-op. `created`/`201` is
returned for create and recreate; `200` for update and no-op.

## 7. Conditional writes by backend

S3 and S3-compatible services:

- create uses `If-None-Match: *` (`If-None-Match` on `PUT`);
- update, delete and recreate use `If-Match` on the ETag captured by the read.

OpenDAL reports a failed condition as `ConditionNotMatch` (412). S3 can also
return 409 `ConditionalRequestConflict` for a conflicting concurrent operation,
and 404 for an `If-Match` overwrite whose object was deleted concurrently;
OpenDAL reports these as `Conflict` and `NotFound`. `tarn-storage` maps all
three to `StoreError::ConditionNotMatch`, so the repository re-reads and
retries instead of surfacing a transient error. `If-None-Match` requires
`s3:PutObject`; `If-Match` additionally requires `s3:GetObject`. Conditional
writes require Signature Version 4, which the SDK path uses.

The guarantees above apply to S3 general purpose buckets. Directory buckets and
S3 on Outposts have different feature and consistency support and are not a
target. With versioning enabled, `If-None-Match` evaluates the current version
and a delete marker counts as absent; Tarn does not require versioning, but
enabled versioning retains old object versions (including old credentials)
until lifecycle rules remove them.

The S3 path is exercised by `crates/tarn-catalog/tests/s3_live.rs` against
RustFS; MinIO and AWS S3 require the same verification before they are claimed
as supported.

`fs`:

- create and conditional replace are emulated under an exclusive `flock` on
  `_tarn/v1/.writer.lock`; reads take a shared lock, so a reader never observes
  a torn file;
- the token is a SHA-256 of the object bytes;
- `flock` is host-wide, so sharing the catalog root across hosts is not
  supported.

`ram`:

- a process-wide mutex serializes writers; the backend exists only in one
  process, so metadata never survives a restart.

A backend that lacks safe conditional writes has only two honest options:
declare it unsupported for multi-writer deployments, or introduce an external
coordinator with real CAS semantics. Plain overwrites and local read-then-write
are not commits.

## 8. Unknown outcomes and retries

There is no operation ID in the record. The outcome of a lost response is
resolved from the published state:

- `PUT` is idempotent by value: retry the same body; if a `GET` already shows
  the same spec, the operation is complete. Re-publishing an identical active
  spec is a no-op.
- `DELETE` of an absent or already deleted entity returns `404`; a retry can
  treat that as success when the intent was deletion. The API contract must be
  read before doing so.
- A `GET` is always authoritative for the current state; there is no history to
  reconstruct.

The HTTP API does not expose a client-facing precondition in this iteration.
Concurrent `PUT`s are serialized by the server's CAS loop, but the later writer
wins; the API is last-writer-wins at the value level. If callers need to detect
a lost update, a future API can accept `If-Match` against the `revision`
returned by reads (not the backend ETag).

## 9. Referential integrity and multi-entity operations

A Mount stores the Source's logical name, not a reference count or a pinned
Incarnation. There is no cross-entity transaction:

- Creating a Mount performs a best-effort check that the Source exists. A
  concurrent Source delete can still leave a dangling Mount; the check is
  advisory, not a foreign key.
- A query resolves the Source again when it uses the Mount. If the Source is
  absent or its backend is unreachable, the query fails explicitly.
- Deleting a Source does not transactionally delete or reject its Mounts. A
  running query that already resolved the Source may finish with its
  in-memory spec; a new resolution gets `404`.

This is the lazy-deletion contract. Enforcing “no Source delete while Mounts
reference it” would require reference tracking or a genuinely transactional
catalog and is explicitly out of scope.

## 10. Tombstones, credentials and garbage collection

A delete publishes a tombstone; it does not remove the object, and **tombstones
are retained**. For a control plane this is deliberate: tombstones are a few
hundred bytes, listing skips them, and they carry no credentials because
`spec` is `null`.

There is no automatic GC. A naive “delete old tombstones” job is unsafe on S3
because S3's conditional delete is not ETag-based (and OpenDAL does not expose
one): a GC that decides to delete a tombstone can race with a recreate that
publishes a new active object, and the unconditional delete then removes the
new entity. A grace period only narrows the window; it does not make the delete
conditional.

If tombstone removal ever becomes a requirement, the safe options are:

1. S3 versioning, deleting the specific old `versionId` (never the current
   version);
2. per-incarnation keys, so an old tombstone and the new entity are different
   objects and GC of the old key cannot touch the new one;
3. an explicit maintenance window or an offline purge, never a hot-path GC.

Deleting a Source is not a secure erase: S3 bucket versioning, lifecycle rules
or backups may retain old bytes. Credential removal applies to the live record
(the tombstone has `spec: null`), not necessarily to every historical copy.

## 11. History and audit are separate

The entity object stores only current state. History and audit are deliberately
not mixed into it:

- **Audit** is a separate append-only event stream (not implemented yet). An
  event carries `event_id`, the entity key, the operation, `before_revision`,
  `after_revision`, actor, request id, time, outcome and a redacted summary. It
  never contains credentials, is never read on the query path, and has its own
  access control and retention. Its delivery guarantee (best-effort after
  commit, or an intent/outbox with reconciliation) must be stated explicitly
  before it is claimed as an audit trail. Without authentication there is no
  actor; authentication is a prerequisite.
- **History / time travel** is a third concern: it needs the full old spec,
  including credentials, under strict access control and encryption. It is not
  the audit stream and not the entity object.

The two systems can be added later without changing the read path or the
entity-record schema.

## 12. The data plane is a different contract

The catalog gives a reader a complete Mount/Source configuration. The table
format's own commit metadata provides the snapshot reference. The catalog does
not guarantee that the data files still exist. Queries must:

- resolve the Mount, Source and table snapshot once, then pin them for the
  duration of the query;
- treat a missing, corrupt or unauthorized data file as an explicit error, not
  as an empty file;
- default to strict results; if partial results are ever offered, mark them
  explicitly and list the failures;
- treat unreadable statistics as “do not prune, read more”, never as “skip the
  file”;
- enforce a deadline on the whole query.

Catalog conditional writes do not substitute for that contract. They only make
the configuration and snapshot reference atomic.

## 13. Testing

Unit tests cover the guarded backends (`ram`, `fs`):

- create/update/no-op/delete/recreate lifecycle and timestamps;
- tombstone `spec` clearing and credentials removal;
- revision changes and ABA rejection after delete/recreate;
- one winner for two writers holding the same token;
- validation on write and on read, corrupt-record rejection;
- listing order, tombstone skipping and key isolation between Sources and
  Mounts.

The live suite (`crates/tarn-catalog/tests/s3_live.rs`) runs the same invariants
and the raw `If-None-Match`/`If-Match` behavior against a real S3-compatible
endpoint. It is ignored by default; run it with:

```bash
TARN_TEST_S3_ENDPOINT=http://127.0.0.1:9000 \
TARN_TEST_S3_BUCKET=tarn-test \
TARN_TEST_S3_ACCESS_KEY=... \
TARN_TEST_S3_SECRET_KEY=... \
cargo test -p tarn-catalog --test s3_live -- --ignored --test-threads=1
```

The tests were run against RustFS 1.0.4. Serial execution avoids interference
between separate test runtimes and the shared HTTP client. The decisive
invariants are: two writers with the same token admit exactly one commit; a
token captured before a delete/recreate cannot overwrite the new record; a
tombstone has no spec; and the record returned by `get` is the object on
storage.

## 14. Compatibility and evolution

The object layout stays under `_tarn/v1`; the old nested keys from the previous
implementation (`<entity>/current.json`, `generations/`, `versions/`) are not
parsed and are ignored. There is no production data, so a fresh base path or a
wipe is the intended migration.

The record carries `schema_version`; unknown versions are refused rather than
overwritten. The request body and the persisted spec are currently the same
type (`SourceSpec`/`MountSpec`). Additive changes to that type therefore need a
schema bump and a compatibility policy; separating the wire DTO from the
persistence model is the planned follow-up before the catalog is frozen.
