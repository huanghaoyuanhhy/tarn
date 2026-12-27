---------------------------- MODULE CatalogChain ----------------------------
\* Formal model of Tarn's per-tenant catalog version chain protocol:
\*   - Writer submit loop & compaction: crates/tarn-catalog/src/repository/mod.rs
\*   - Reader freshness probe & head discovery: crates/tarn-catalog/src/head.rs
\*   - Design specification: design/catalog.md (§4, §5, §10)
\*
\* The model isolates each object-storage I/O call (conditional create_new,
\* listing, per-key delete, and each 1-byte freshness probe GET) as its own
\* atomic step so TLC explores every concurrent interleaving between writers
\* and readers.
\*
\* Core safety property checked: `LinearizableRead` — every read that starts
\* when the ground-truth highest committed version is `rStartCommitted[r]`
\* and finishes when it is `committed` must return a version in
\* `[rStartCommitted[r], committed]`.

EXTENDS Integers, Sequences, FiniteSets

CONSTANTS
    MaxVersion,             \* Upper bound on chain versions for finite TLC checking
    Retained,               \* RETAINED_VERSIONS (8 in Rust; 2 in small TLC models)
    Writers,                \* Set of concurrent writer IDs
    Readers,                \* Set of concurrent reader IDs
    CompactOrder,           \* "desc" (current compact()) or "asc" (oldest-first)
    AllowDeleteFail,        \* TRUE to model transient compaction delete failures
    AllowParallelProbe,     \* TRUE to allow probing v before v+1 (unsafe parallel probe)
    AllowBelowHeadLanding,  \* TRUE to model create_new succeeding in a compacted slot
    DeleteWhenNotMax,       \* TRUE = current submit() deleting v whenever max != v
    UseListRead             \* TRUE = 1-RTT LIST reader; FALSE = 2-probe head::resolve

VARIABLES
    store,                  \* Subset of 1..MaxVersion currently present in object store
    committed,              \* Ground-truth highest committed version H (monotonic)
    wState,                 \* Writer phase: "idle" | "have_head" | "created" | "compacting"
    wTarget,                \* Version next_version the writer is attempting to create
    wIsZombie,              \* TRUE if create_new landed in an already-compacted slot (< H)
    wCompactList,           \* Ordered sequence of old versions the writer will delete
    rState,                 \* Reader phase: "idle" | "started" | "probed_next" | "probed_own" | "done"
    rCache,                 \* Reader's cached version (models CatalogState::cache)
    rStartCommitted,        \* Ground-truth `committed` at the moment the read started
    rReturned               \* Version returned by the completed read

vars == <<store, committed, wState, wTarget, wIsZombie, wCompactList,
          rState, rCache, rStartCommitted, rReturned>>

MaxSet(S) == CHOOSE x \in S : \A y \in S : x >= y

RECURSIVE SortAsc(_)
SortAsc(S) ==
    IF S = {} THEN <<>>
    ELSE LET m == CHOOSE x \in S : \A y \in S : x <= y
         IN <<m>> \o SortAsc(S \ {m})

RECURSIVE SortDesc(_)
SortDesc(S) ==
    IF S = {} THEN <<>>
    ELSE LET m == CHOOSE x \in S : \A y \in S : x >= y
         IN <<m>> \o SortDesc(S \ {m})

\* Versions beyond the newest `Retained` elements of `S`.
\* Mirrors `repository/mod.rs::compact()` (`.skip(RETAINED_VERSIONS)`).
ExpiredVersions(S) ==
    LET desc == SortDesc(S)
    IN IF Len(desc) <= Retained THEN <<>>
       ELSE LET tailSeq == SubSeq(desc, Retained + 1, Len(desc))
                tailSet == { tailSeq[i] : i \in 1..Len(tailSeq) }
            IN IF CompactOrder = "desc" THEN tailSeq ELSE SortAsc(tailSet)

TypeOK ==
    /\ store \subseteq (1..MaxVersion)
    /\ committed \in 1..MaxVersion
    /\ committed \in store
    /\ \A w \in Writers : wState[w] \in {"idle", "have_head", "created", "compacting"}
    /\ \A r \in Readers : rState[r] \in {"idle", "started", "probed_next", "probed_own", "done"}

Init ==
    /\ store = {1}
    /\ committed = 1
    /\ wState = [w \in Writers |-> "idle"]
    /\ wTarget = [w \in Writers |-> 0]
    /\ wIsZombie = [w \in Writers |-> FALSE]
    /\ wCompactList = [w \in Writers |-> <<>>]
    /\ rState = [r \in Readers |-> "idle"]
    /\ rCache = [r \in Readers |-> 1]
    /\ rStartCommitted = [r \in Readers |-> 1]
    /\ rReturned = [r \in Readers |-> 0]

\* ---------------- Writer actions (repository/mod.rs::submit) ----------------

\* Writer resolves the current head and prepares next_version = head + 1.
WriterStart(w) ==
    /\ wState[w] = "idle"
    /\ committed < MaxVersion
    /\ wState' = [wState EXCEPT ![w] = "have_head"]
    /\ wTarget' = [wTarget EXCEPT ![w] = committed + 1]
    /\ wIsZombie' = [wIsZombie EXCEPT ![w] = FALSE]
    /\ UNCHANGED <<store, committed, wCompactList, rState, rCache, rStartCommitted, rReturned>>

\* Writer runs atomic create_new(wTarget[w]) (If-None-Match: * / ifGenerationMatch=0).
WriterCreate(w) ==
    /\ wState[w] = "have_head"
    /\ LET v == wTarget[w]
       IN IF v \in store THEN
              \* ConditionNotMatch -> rebase and retry from idle
              /\ wState' = [wState EXCEPT ![w] = "idle"]
              /\ wTarget' = [wTarget EXCEPT ![w] = 0]
              /\ wIsZombie' = [wIsZombie EXCEPT ![w] = FALSE]
              /\ UNCHANGED <<store, committed, wCompactList, rState, rCache, rStartCommitted, rReturned>>
          ELSE
              /\ (AllowBelowHeadLanding \/ v = committed + 1)
              /\ store' = store \cup {v}
              /\ committed' = IF v > committed THEN v ELSE committed
              /\ wIsZombie' = [wIsZombie EXCEPT ![w] = (v <= committed)]
              /\ wState' = [wState EXCEPT ![w] = "created"]
              /\ UNCHANGED <<wTarget, wCompactList, rState, rCache, rStartCommitted, rReturned>>

\* Writer lists versions/ after create_new to assert head or clean up below-head landing.
WriterCheckHead(w) ==
    /\ wState[w] = "created"
    /\ LET v == wTarget[w]
           maxV == MaxSet(store)
           shouldDelete == IF DeleteWhenNotMax THEN (v # maxV) ELSE wIsZombie[w]
       IN IF shouldDelete THEN
              \* Under DeleteWhenNotMax = TRUE (current code), if another writer
              \* already built v+1 on top of our committed v, this deletes our
              \* committed version v from the middle of the chain.
              /\ store' = store \ {v}
              /\ wState' = [wState EXCEPT ![w] = "idle"]
              /\ wTarget' = [wTarget EXCEPT ![w] = 0]
              /\ wIsZombie' = [wIsZombie EXCEPT ![w] = FALSE]
              /\ UNCHANGED <<committed, wCompactList, rState, rCache, rStartCommitted, rReturned>>
          ELSE IF v = maxV THEN
              LET toDelete == ExpiredVersions(store)
              IN IF Len(toDelete) = 0 THEN
                     /\ wState' = [wState EXCEPT ![w] = "idle"]
                     /\ wTarget' = [wTarget EXCEPT ![w] = 0]
                     /\ wIsZombie' = [wIsZombie EXCEPT ![w] = FALSE]
                     /\ UNCHANGED <<store, committed, wCompactList, rState, rCache, rStartCommitted, rReturned>>
                 ELSE
                     /\ wState' = [wState EXCEPT ![w] = "compacting"]
                     /\ wCompactList' = [wCompactList EXCEPT ![w] = toDelete]
                     /\ UNCHANGED <<store, committed, wTarget, wIsZombie, rState, rCache, rStartCommitted, rReturned>>
          ELSE
              \* Legitimate commit, another writer already advanced past us; keep v intact.
              /\ wState' = [wState EXCEPT ![w] = "idle"]
              /\ wTarget' = [wTarget EXCEPT ![w] = 0]
              /\ wIsZombie' = [wIsZombie EXCEPT ![w] = FALSE]
              /\ UNCHANGED <<store, committed, wCompactList, rState, rCache, rStartCommitted, rReturned>>

\* Writer deletes one expired version during compact().
WriterCompactDeleteOk(w) ==
    /\ wState[w] = "compacting"
    /\ Len(wCompactList[w]) > 0
    /\ LET v == Head(wCompactList[w])
           rest == Tail(wCompactList[w])
       IN /\ store' = store \ {v}
          /\ wCompactList' = [wCompactList EXCEPT ![w] = rest]
          /\ wState' = [wState EXCEPT ![w] = IF Len(rest) = 0 THEN "idle" ELSE "compacting"]
          /\ wTarget' = [wTarget EXCEPT ![w] = IF Len(rest) = 0 THEN 0 ELSE wTarget[w]]
          /\ wIsZombie' = [wIsZombie EXCEPT ![w] = FALSE]
          /\ UNCHANGED <<committed, rState, rCache, rStartCommitted, rReturned>>

\* Transient compaction delete failure.
\* - "desc" (current code): logs warn and continues deleting remaining versions.
\* - "asc"  (fixed oldest-first): stops immediately so no hole can form.
WriterCompactDeleteFail(w) ==
    /\ AllowDeleteFail
    /\ wState[w] = "compacting"
    /\ Len(wCompactList[w]) > 0
    /\ IF CompactOrder = "desc" THEN
           LET rest == Tail(wCompactList[w])
           IN /\ wCompactList' = [wCompactList EXCEPT ![w] = rest]
              /\ wState' = [wState EXCEPT ![w] = IF Len(rest) = 0 THEN "idle" ELSE "compacting"]
              /\ wTarget' = [wTarget EXCEPT ![w] = IF Len(rest) = 0 THEN 0 ELSE wTarget[w]]
              /\ UNCHANGED <<store, committed, wIsZombie, rState, rCache, rStartCommitted, rReturned>>
       ELSE
           /\ wCompactList' = [wCompactList EXCEPT ![w] = <<>>]
           /\ wState' = [wState EXCEPT ![w] = "idle"]
           /\ wTarget' = [wTarget EXCEPT ![w] = 0]
           /\ UNCHANGED <<store, committed, wIsZombie, rState, rCache, rStartCommitted, rReturned>>

\* ---------------- Reader actions (head.rs::resolve) ----------------

ReaderStart(r) ==
    /\ rState[r] = "idle"
    /\ rState' = [rState EXCEPT ![r] = "started"]
    /\ rStartCommitted' = [rStartCommitted EXCEPT ![r] = committed]
    /\ rReturned' = [rReturned EXCEPT ![r] = 0]
    /\ UNCHANGED <<store, committed, wState, wTarget, wIsZombie, wCompactList, rCache>>

\* Alternative 1-RTT LIST reader: lists surviving versions and takes the max.
ReaderListRead(r) ==
    /\ UseListRead
    /\ rState[r] = "started"
    /\ LET h == MaxSet(store)
       IN /\ rCache' = [rCache EXCEPT ![r] = h]
          /\ rReturned' = [rReturned EXCEPT ![r] = h]
          /\ rState' = [rState EXCEPT ![r] = "done"]
          /\ UNCHANGED <<store, committed, wState, wTarget, wIsZombie, wCompactList, rStartCommitted>>

\* Probe v+1 FIRST (serial order in head.rs::resolve).
ReaderProbeNextFirst(r) ==
    /\ ~UseListRead
    /\ rState[r] = "started"
    /\ LET nextV == rCache[r] + 1
       IN IF nextV \in store THEN
              LET h == MaxSet(store)
              IN /\ rCache' = [rCache EXCEPT ![r] = h]
                 /\ rReturned' = [rReturned EXCEPT ![r] = h]
                 /\ rState' = [rState EXCEPT ![r] = "done"]
                 /\ UNCHANGED <<store, committed, wState, wTarget, wIsZombie, wCompactList, rStartCommitted>>
          ELSE
              /\ rState' = [rState EXCEPT ![r] = "probed_next"]
              /\ UNCHANGED <<store, committed, wState, wTarget, wIsZombie, wCompactList, rCache, rStartCommitted, rReturned>>

\* Probe v SECOND (only after v+1 returned 404).
ReaderProbeOwnSecond(r) ==
    /\ ~UseListRead
    /\ rState[r] = "probed_next"
    /\ IF rCache[r] \in store THEN
           /\ rReturned' = [rReturned EXCEPT ![r] = rCache[r]]
           /\ rState' = [rState EXCEPT ![r] = "done"]
           /\ UNCHANGED <<store, committed, wState, wTarget, wIsZombie, wCompactList, rCache, rStartCommitted>>
       ELSE
           LET h == MaxSet(store)
           IN /\ rCache' = [rCache EXCEPT ![r] = h]
              /\ rReturned' = [rReturned EXCEPT ![r] = h]
              /\ rState' = [rState EXCEPT ![r] = "done"]
              /\ UNCHANGED <<store, committed, wState, wTarget, wIsZombie, wCompactList, rStartCommitted>>

\* Optional parallel-probe interleaving: probe v FIRST, then v+1 SECOND.
ReaderProbeOwnFirst(r) ==
    /\ ~UseListRead
    /\ AllowParallelProbe
    /\ rState[r] = "started"
    /\ IF rCache[r] \in store THEN
           /\ rState' = [rState EXCEPT ![r] = "probed_own"]
           /\ UNCHANGED <<store, committed, wState, wTarget, wIsZombie, wCompactList, rCache, rStartCommitted, rReturned>>
       ELSE
           LET h == MaxSet(store)
           IN /\ rCache' = [rCache EXCEPT ![r] = h]
              /\ rReturned' = [rReturned EXCEPT ![r] = h]
              /\ rState' = [rState EXCEPT ![r] = "done"]
              /\ UNCHANGED <<store, committed, wState, wTarget, wIsZombie, wCompactList, rStartCommitted>>

ReaderProbeNextSecond(r) ==
    /\ ~UseListRead
    /\ AllowParallelProbe
    /\ rState[r] = "probed_own"
    /\ LET nextV == rCache[r] + 1
       IN IF nextV \in store THEN
              LET h == MaxSet(store)
              IN /\ rCache' = [rCache EXCEPT ![r] = h]
                 /\ rReturned' = [rReturned EXCEPT ![r] = h]
                 /\ rState' = [rState EXCEPT ![r] = "done"]
                 /\ UNCHANGED <<store, committed, wState, wTarget, wIsZombie, wCompactList, rStartCommitted>>
          ELSE
              /\ rReturned' = [rReturned EXCEPT ![r] = rCache[r]]
              /\ rState' = [rState EXCEPT ![r] = "done"]
              /\ UNCHANGED <<store, committed, wState, wTarget, wIsZombie, wCompactList, rCache, rStartCommitted>>

ReaderReset(r) ==
    /\ rState[r] = "done"
    /\ rState' = [rState EXCEPT ![r] = "idle"]
    /\ UNCHANGED <<store, committed, wState, wTarget, wIsZombie, wCompactList, rCache, rStartCommitted, rReturned>>

Next ==
    \/ \E w \in Writers :
           \/ WriterStart(w)
           \/ WriterCreate(w)
           \/ WriterCheckHead(w)
           \/ WriterCompactDeleteOk(w)
           \/ WriterCompactDeleteFail(w)
    \/ \E r \in Readers :
           \/ ReaderStart(r)
           \/ ReaderListRead(r)
           \/ ReaderProbeNextFirst(r)
           \/ ReaderProbeOwnSecond(r)
           \/ ReaderProbeOwnFirst(r)
           \/ ReaderProbeNextSecond(r)
           \/ ReaderReset(r)

Spec == Init /\ [][Next]_vars

\* Linearizability of catalog reads: a completed read must return a version
\* that was the true committed head at some instant during [start, end].
LinearizableRead ==
    \A r \in Readers :
        rState[r] = "done" =>
            (rStartCommitted[r] <= rReturned[r] /\ rReturned[r] <= committed)

=============================================================================
