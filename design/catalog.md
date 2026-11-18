# Tarn Catalog Design

[简体中文](catalog.zh-CN.md)

This document defines how Tarn persists and commits Source and Mount metadata
on object storage. See [Code Architecture](arch.md) for crate boundaries and
the [MVP design](en.md) for the Source/Mount API.

## 1. Scope and guarantees

The Catalog is the sole authoritative store for Source and Mount metadata.
Object storage is the only persistence layer; routes, caches and handles are
derived, rebuildable state.

Tarn persists the catalog as a **per-tenant version chain**: one immutable
JSON snapshot per version, committed by atomically creating the next version
object. There is no overwrite CAS anywhere in the write path. The MVP
targets:

- **Atomic publication**: a reader sees one complete committed snapshot — an
  entity combination — never a partial update, and never one entity from
  version *n* beside another from version *n+1*.
- **Total order without a pointer**: version numbers are monotone and each
  version object is created exactly once (`If-None-Match: *` on S3-compatible
  storage, an atomic map insert on `ram`), so concurrent writers serialize on
  the version slot itself. A losing writer never overwrites anything; it
  re-reads the head, replays its intent onto the winner's snapshot and
  retries.
- **Deletion is absence**: there are no tombstones. A delete removes the
  entity from the next snapshot, which removes the delete/recreate race of
  the earlier per-entity record model along with its un-GC-able residue.
- **Cross-entity atomicity**: Source and Mount changes commit together. A
  Mount and its Source can be created in one commit, and a resolution reads
  both from one snapshot so they can never disagree mid-request.
- **Recoverable outcomes without operation IDs**: a `PUT` is idempotent by
  value, a `GET` resolves an unknown outcome, and a `DELETE` of an absent
  entity returns `404`.

The MVP **does not** provide:

- history or time travel as an API (the chain retains a bounded window, see
  §10 — that is a GC decision, not a contract);
- client-facing preconditions (`If-Match`); see §8;
- referential integrity between a Mount and its Source; see §9;
- multi-tenancy beyond the default tenant; the chain-per-tenant shape and the
  catalog API take a tenant from day one, the HTTP layer does not yet.

## 2. One chain per tenant

```text
_tarn/v1/
└── catalog/
    └── tenants/
        └── default/                 # one chain per tenant
            └── versions/
                ├── 18446744073709551614.json   # version 1 (genesis)
                ├── 18446744073709551613.json   # version 2
                └── ...                         # {u64::MAX - version:020}
```

The object name is the version number subtracted from `u64::MAX` and
zero-padded to 20 digits (Lance V2's naming): lexicographic order is version
order reversed, so the first key of an ascending listing is the newest
version. Versions start at 1; version 0 does not exist.

A tenant is a namespace, not a registry entry. There is no tenant list file:
the tenant set is one listing of `tenants/`, and creating a tenant is writing
its first version. `TenantId` is a plain path segment with a strict charset
(`[a-z0-9][a-z0-9-]{0,62}`) and is **never** percent-encoded — an escaped id
could spell a traversal (`%2E%2E` decodes to `..`) and would defeat
prefix-level IAM scoping. The server currently pins the default tenant; the
catalog API takes a tenant so adding multi-tenancy later only swaps the
resolver.

Entity names and mount paths live **inside** the snapshot as JSON map keys in
their raw form. The percent-encoding of the earlier per-entity object keys
has no reason to exist inside a JSON document, and the key space leaks no
internal structure: every object under `versions/` is a version.

## 3. Snapshot schema

Each version object is a checksum envelope followed by the JSON body:

```text
<sha256 of body, 64 hex chars>\n<body JSON>
```

A body that does not match its checksum fails loudly (`Corrupt`) before
decoding — a torn or tampered commit is never silently skipped.

```json
{
  "schema_version": 1,
  "version": 42,
  "epoch": "<genesis uuid>",
  "sources": {
    "s3-prod": {
      "revision": "<uuid>",
      "created_at": 1700000000,
      "updated_at": 1700000500,
      "spec": { "...": "..." }
    }
  },
  "mounts": { "/finance/reports": { "...": "..." } }
}
```

- `schema_version` must match, or the catalog fails closed at startup.
- `version` must equal the version parsed from the object key; a mismatch is
  corruption. This binds body and key so a snapshot can never be mistaken
  for a different generation.
- `epoch` changes only when the whole catalog is deliberately reinitialized.
- An entity entry carries `revision`, `created_at`, `updated_at` and its
  `spec`. Revision is a fresh UUID per write — opaque, compared for equality
  — so a delete/recreate always produces a new incarnation. Absence of the
  entry is deletion; there is no `deleted_at`.

The snapshot body is the vault's unit of protection: at encode time the whole
serialized body goes into a versioned JSON envelope — AES-256-GCM ciphertext
under an encrypting vault, nested plain JSON under `Vault::Noop` — and at
decode time the envelope is opened before the body parses. The version
object's own key (`tenants/<tenant>/catalog/versions/<v>.json`) is bound as
associated data, so an envelope cannot be replayed under another tenant or
another chain version, and a checksum over the stored payload bytes detects
torn writes without involving any key. No per-field decision ever decides
what is protected: every future entity field is covered by construction.

## 4. Head discovery and the freshness probe

Discovery lists the chain and takes the highest version. The chain is
bounded by compaction (§10), so a listing is a handful of keys, and the
result is order-independent.

A reader with a cached snapshot proves it is still the head with at most two
1-byte GETs:

```text
cached version v:
    GET v+1 (1-byte)  exists   → stale: list + read the head
    GET v+1  absent            → GET v (1-byte) to prove v survives:
        v present  → v is the head; serve the cached snapshot
        v absent   → compaction trimmed the window; rediscover
```

The proof rests on two invariants: chain versions are contiguous, and
compaction only trims the old end. If `v+1` is absent, it was either never
written (`v` is the head) or trimmed by compaction — and trimming `v+1`
implies the head is at least `v+9`, which trims `v` too, sending the reader
back to discovery. Steady state is two 1-byte GETs; a cold reader pays one
listing plus one full GET.

A cached snapshot that is served is the exact `Arc` already in memory — no
re-decode. Decode happens only when the version actually changes; at ~380
bytes per mount a 1k-mount catalog decodes in about a millisecond, cheaper
than one same-region GET.

## 5. The submit loop

Every write is an intent applied to the head:

```text
loop:
    head = resolve current snapshot (§4)
    applied = apply intent to head          # validation, same-spec no-op
    if unchanged: return head               # no version committed
    create_new(versions/{head.version + 1}, applied)
        on ConditionNotMatch → rebase: retry with the new head
        on success:
            list the chain
            if our version is the max → commit; compact; return
            else → below-head landing: delete our object, rebase, retry
```

- The create is the only serialization point. Backends decide it natively:
  `if_not_exists` on S3-compatible storage, an atomic map insert on `ram`.
  There is no read-modify-write on an existing object and no writer lock.
- Intents are replayable: `Upsert(spec)` (create-or-replace, identical spec
  is a no-op) and `Delete(name)`. Validation and existence failures are
  terminal — rebasing cannot heal them, it can only re-observe them.
- **Below-head landing**: a writer that resolved a very stale head can find
  its slot re-opened by compaction while the chain moved past it. Its
  create succeeds, but discovery takes the max, so the object is invisible
  to every reader; the writer's own post-create listing detects it, deletes
  its object and rebases. Residual window: between the create and the
  assertion, a reader whose cached version equals the landing slot can
  momentarily serve that stale snapshot. That requires a reader at least
  `2 × retention` versions behind racing the commit, and the outcome is one
  consistent-but-stale read — bounded staleness, never inconsistency.
- After a successful commit the writer admits its snapshot into the
  process-local cache: read-your-writes is exact within the process.

`init` bootstraps a tenant: it creates the genesis version 1. A racing or
repeated init resolves the existing head and reports its epoch, so every
caller converges on the same catalog.

## 6. Deletes are absence

A delete removes the entity from the next snapshot. Consequences:

- There is no tombstone object, no `deleted_at`, and no GC problem: the
  delete itself is an ordinary commit, and compaction (§10) is the only
  deleter of version objects — objects that are immutable and never
  referenced by identity.
- The delete/recreate race of the per-entity model (a GC deleting a
  tombstone while a recreate republishes it) does not exist: both operations
  are ordered by the version chain.
- A `DELETE` of an absent entity is `404`, and a recreate is an ordinary
  create with a fresh birthday and revision.
- Deleting a Source is not a secure erase: bucket versioning, lifecycle
  rules or backups may retain old bytes. Credential removal applies to the
  live snapshots produced after the delete — and compaction removes the
  credentials-bearing old versions on its normal schedule.

## 7. Backends and the storage contract

The protocol relies on exactly two storage capabilities, and states them as
a production contract:

1. **Atomic write**: an object becomes visible completely or not at all.
2. **Conditional create**: creating an object that already exists fails
   (`If-None-Match: *`).

| backend | atomic write | conditional create | role |
|---|---|---|---|
| S3 / OSS compatible | yes (object visibility) | `If-None-Match: *` | **production** |
| `ram` | whole-value swap under a mutex | atomic map insert | tests (native, in-process) |
| `fs` | staged write + rename | in-process only | local experience and testing |

`fs` is a **testing and experience backend**. Its conditional create is a
pre-check followed by an unconditional rename (`OpenDAL` RFC 7818 documents
that no portable no-replace primitive exists), so two tarn processes against
one root can silently fork or lose commits. The server warns at startup
when it is configured with `fs`. Production requires an S3-compatible store;
whether a concrete vendor honors the conditions must be verified per backend
(the live suite exists for exactly that, §13). Conditional writes were
verified against RustFS 1.0.4; MinIO and AWS S3 are not yet verified.

Guarded backends (`fs`, `ram`) serialize their conditional writes with one
in-process lock; the contract is one writer process per store. Reads take no
lock: staged writes rename complete objects into place, so readers never
see torn content.

## 8. Unknown outcomes and retries

There is no operation ID. The outcome of a lost response is resolved from
the published state:

- `PUT` is idempotent by value: retry the same body; if a `GET` already
  shows the same spec, the operation is complete (and committed no version).
- `DELETE` of an absent entity returns `404`; a retry may treat that as
  success when the intent was deletion.
- A `GET` resolves the current head; within the process, the caller's own
  writes are immediately visible (the writer admits its snapshot into the
  cache).

The HTTP API does not expose a client-facing precondition in this
iteration. Concurrent `PUT`s are totally ordered by the chain, but the
effective semantics stay last-writer-wins at the value level. If callers
need to detect a lost update, a future API can accept `If-Match` against
the entity `revision` returned by reads: the check belongs inside the
intent (fail the intent when the snapshot's revision differs), which costs
one intent field and no protocol change.

## 9. Referential integrity and multi-entity operations

A Mount stores the Source's logical name. There is still no foreign key:

- Creating a Mount performs a best-effort check that the Source exists; a
  concurrent Source delete can still leave a dangling Mount.
- Unlike the per-entity model, the check and the write can share one
  snapshot — a Mount and its Source can be committed atomically — but the
  HTTP API does not expose a multi-entity request yet.
- Deleting a Source does not transactionally delete its Mounts. A request
  that already resolved one snapshot sees both records consistently; a
  resolution after the delete observes the absence explicitly
  (`SourceMissing`).

This is the lazy-deletion contract; enforcing "no Source delete while
Mounts reference it" stays out of scope.

## 10. Compaction and garbage collection

The only deleter of version objects is the committing writer's compaction
scan: retain the newest `RETAINED_VERSIONS = 8` versions, delete the rest.
The head is never a candidate. A failed compaction delete only leaves a
longer chain for the next commit to trim.

Retention must exceed the freshest reader's probe window (§4): a reader
whose whole window was trimmed falls back to discovery and pays a listing —
correctness never depends on the window, only latency does. The window
bounds objects-per-tenant to `8 + 1` regardless of write volume, and every
retained version is a complete snapshot, so there is no merge or replay on
compaction.

Two residual properties are accepted and bounded:

- **Below-head debris**: an abandoned landing slot is deleted by its writer
  immediately; a crash before that leaves one object that discovery ignores
  and the next commit's compaction reaps.
- **Version 0 / foreign objects** under `versions/` are not chain versions
  (`parse_version` is strict) and are left alone; they indicate external
  tampering and are someone's job to investigate, not the catalog's to
  serve.

If entities ever grow the snapshot beyond comfortable sizes (thousands per
tenant), the valve is a delta journal plus fold-to-snapshot — the etcd
compaction/defrag shape — not a schema change.

## 11. History and audit are separate

The chain retains recent versions for GC reasons, not as an API: there is no
read path to an old version, and retention is not a contract.

- **Audit** is a separate append-only event stream (not implemented yet). An
  event carries `event_id`, the entity, the operation, `before_revision`,
  `after_revision`, actor, request id, time, outcome and a redacted summary.
  It never contains credentials, is never read on the query path, and has
  its own access control and retention. Without authentication there is no
  actor; authentication is a prerequisite.
- **History / time travel** is a third concern: it needs old specs including
  credentials under strict access control. It is neither the audit stream
  nor the version chain.

## 12. The data plane is a different contract

A resolution reads one catalog snapshot — the mount and Source records
agree by construction now — but the catalog does not guarantee that the
table format's data files still exist. Queries must:

- resolve once, then pin the records and the table snapshot for the duration
  of the query;
- treat a missing, corrupt or unauthorized data file as an explicit error,
  not as an empty file;
- default to strict results; if partial results are ever offered, mark them
  explicitly and list the failures;
- treat unreadable statistics as "do not prune, read more", never as "skip
  the file";
- enforce a deadline on the whole query.

### 12.1 Configuration revision invalidation for index builds

The [index build design](index-build.md) defines its build states and
publication protocol. The catalog stores current snapshots with per-entity
`revision`s; there is no historical-spec lookup.

A `BuildPlan` captures `mount_path`, `mount_revision`, `source_name` and
`source_revision` from the resolved snapshot. At stage boundaries, on
recovery and immediately before publication, the builder resolves the
current snapshot again and verifies that both records exist, their
revisions match the plan and the Mount still names the captured Source.
Both records come from one snapshot, so the check itself is atomic; it is
still not a cross-object transaction against the future.

- A changed revision, deletion or recreation makes the build terminally
  `invalidated`. A replacement build must capture a new plan.
- Every revision change counts, including credential rotation and
  `cache_policy` changes. A same-spec PUT is a no-op and invalidates
  nothing; a delete/recreate obtains new revisions even for an identical
  spec.
- A catalog read error is not `invalidated`; retry or fail, never skip the
  gate.
- The published `index-meta.json` binding is checked against the snapshot a
  request resolves. A mismatch makes the index ineligible; the query can
  use the scan path. Publication must retain its captured publication
  precondition; a conflict is not permission to rebase an old build over a
  newer publication.

## 13. Testing

Unit tests run on `ram`, where conditional creates are natively atomic and
races are decided by the store, not by lock timing:

- hand-derived fixtures for the version-key arithmetic (`u64::MAX`
  subtraction, 20-digit padding, malformed rejections), the typed genesis
  bytes and the exact envelope JSON;
- a tamper matrix over the vault envelope (flipped ciphertext byte, stale
  checksum, truncation, unknown field, wrong provider, wrong envelope
  version) and the body-vs-key version binding;
- lifecycle: create/update/no-op/delete/recreate, timestamps and revision
  freshness; a sealed body never touches stored bytes in plaintext;
  cross-tenant and cross-version replay of an envelope fails;
- race properties: N concurrent writers land contiguously with exactly one
  commit per version; identical puts collapse into one version; different
  specs race to a last-writer-wins state;
- compaction retains exactly the newest window while every entity stays
  readable;
- head probe behavior (fresh cache served
  without re-decode, stale cache refreshed, trimmed window rediscovered).

The live suite (`crates/tarn-catalog/tests/s3_live.rs`) runs the same
invariants and the raw `If-None-Match` exclusivity against a real
S3-compatible endpoint. It is ignored by default:

```bash
TARN_TEST_S3_ENDPOINT=http://127.0.0.1:9000 \
TARN_TEST_S3_BUCKET=tarn-test \
TARN_TEST_S3_ACCESS_KEY=... \
TARN_TEST_S3_SECRET_KEY=... \
cargo test -p tarn-catalog --test s3_live -- --ignored --test-threads=1
```

The tests were run against RustFS 1.0.4. The decisive invariants: two
writers creating the same key admit exactly one commit; the chain stays
contiguous under concurrency; a recreated entity carries a fresh revision;
and `get` returns the state of one committed snapshot.
