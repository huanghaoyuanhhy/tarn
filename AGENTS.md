# AGENTS.md

Guidance for AI agents working in this repository. The project is a Rust
workspace (crates under `crates/`, server binary in `src/`); check your work
with `cargo fmt --all --check`, `cargo clippy --workspace --all-targets` and
`cargo test --workspace`.

## Commit style

The reference point is the PingCAP family (TiDB, TiKV): every commit is a
self-contained squash merge whose subject names the component it changes.
The whole history was rewritten into this style on 2026-11-03; there is no
prefix-less legacy period, and new commits must keep it.

### Subject

- `component: summary`, the prefix naming where the change lands, not what
  kind of change it is. Components, dropping the `tarn-` prefix: `core`,
  `catalog`, `storage`, `query`, `parquet`, `iceberg`, `server` (root
  binary: config, transport, service seams), `docs`, `examples`, `e2e`.
  Use `*` when a change spans everything (dependencies, startup config,
  repo-wide fmt sweeps), or a comma list when it lands in a few crates:
  `catalog, storage: ...`.
- Imperative mood, present tense: "Add X", "Skip Y", "Rename Z" — never
  "Added", "Fixes", "Adding".
- One line, ≤ 72 characters including the prefix, no trailing period.
- No conventional-commit type prefixes (`feat:`, `fix:`): TiDB and TiKV
  don't use them — those come from dependency bots only.

### Body

- Separate from the subject with one blank line; omit the body when the
  subject is self-evident.
- Describe why, and at a high level how: the motivation, the behavior
  change, and the invariants or trade-offs a reviewer cannot see from the
  diff. Wrap at 72–76 columns.
- End with verification evidence, e.g. `Verified: 178 unit tests, fmt and
  clippy clean.` — state what was actually run and what it produced.
- Reference issues or commits when they matter: `Fixes #123`, `Ref #123`,
  `Follows 1f23e74`.

For the expected shape of a full body, read any recent message in
`git log` (e.g. `886c753`): subject, motivation paragraph, design of the
change, closing note on verification and migration fallout.

### Examples

Subjects from this history:

    query: reuse the scan scanner for late projection
    iceberg: add the metadata reader over the storage layer
    server: publish observed failures under status, not transport errors
    *: rename the catalog config to [storage] and scope catalog keys
    *: skip the ETag-pinning stat on pure read paths

## Commit mechanics

- Commit directly to the current branch; do not push unless asked.
- Pass the message with `git commit -F <file>` — inline messages and
  heredocs get mangled by the WSL shell this repo is driven from.
