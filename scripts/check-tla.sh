#!/usr/bin/env bash
# Run TLC model checking against Tarn's TLA+ protocol specifications under
# design/tla/.
#
# Requirements: java (>= 11), and curl (only if tla2tools.jar is not cached).
#
# Overridable environment:
#   TLA2TOOLS_JAR   path to an existing tla2tools.jar (skips download)
#   TLA_JAR_URL     download URL for tla2tools.jar
#                   (default: latest official GitHub release)
#
# Usage:
#   ./scripts/check-tla.sh
#       Run all catalog configs and verify each matches its expected outcome
#       (PASS for fixed/list configs; expected LinearizableRead violation for
#       bug/negative configs).
#   ./scripts/check-tla.sh <path/to/config.cfg>
#       Run a single config and print the full TLC output (including any
#       counterexample trace).
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
SPEC_DIR="$ROOT/design/tla/catalog"
SPEC="$SPEC_DIR/CatalogChain.tla"
JAR=${TLA2TOOLS_JAR:-"$ROOT/target/tla/tla2tools.jar"}
JAR_URL=${TLA_JAR_URL:-"https://github.com/tlaplus/tlaplus/releases/latest/download/tla2tools.jar"}
STATE_ROOT="$ROOT/target/tla-states"

if ! command -v java >/dev/null 2>&1; then
    echo "error: java is required to run TLC" >&2
    exit 1
fi

if [ ! -f "$JAR" ]; then
    mkdir -p "$(dirname "$JAR")"
    echo "downloading tla2tools.jar to $JAR ..."
    curl -fsSL -L -o "$JAR" "$JAR_URL"
fi

cleanup_traces() {
    rm -f "$SPEC_DIR"/*_TTrace_*.tla "$SPEC_DIR"/*_TTrace_*.bin
}
trap cleanup_traces EXIT

run_tlc() {
    local cfg=$1
    local name
    name=$(basename "$cfg" .cfg)
    local meta="$STATE_ROOT/$name"
    rm -rf "$meta"
    mkdir -p "$meta"
    java -XX:+UseParallelGC \
        -cp "$JAR" tlc2.TLC \
        -deadlock -workers auto -cleanup \
        -metadir "$meta" \
        -config "$cfg" \
        "$SPEC"
}

if [ "$#" -gt 1 ]; then
    echo "usage: $0 [path/to/config.cfg]" >&2
    exit 2
fi

if [ "$#" -eq 1 ]; then
    CFG=$1
    if [ ! -f "$CFG" ]; then
        echo "error: config not found: $CFG" >&2
        exit 2
    fi
    # TLC resolves relative -config paths against the .tla file's directory,
    # not the caller's cwd, so normalize to an absolute path.
    CFG=$(cd "$(dirname "$CFG")" && pwd)/$(basename "$CFG")
    run_tlc "$CFG"
    exit $?
fi

PASS_CONFIGS=(
    "$SPEC_DIR/CatalogChain_probes_fixed.cfg"
    "$SPEC_DIR/CatalogChain_list_read.cfg"
)

EXPECTED_FAIL_CONFIGS=(
    "$SPEC_DIR/CatalogChain_current.cfg"
    "$SPEC_DIR/bug_check_head.cfg"
    "$SPEC_DIR/bug_compact_desc.cfg"
    "$SPEC_DIR/bug_zombie_revival.cfg"
    "$SPEC_DIR/neg_parallel_probe.cfg"
)

OUT=$(mktemp)
trap 'rm -f "$OUT"; cleanup_traces' EXIT

FAILED=0

for cfg in "${PASS_CONFIGS[@]}"; do
    name=$(basename "$cfg")
    if run_tlc "$cfg" > "$OUT" 2>&1; then
        summary=$(grep -E "states generated|Finished in" "$OUT" | tr '\n' ' ')
        echo "[PASS] $name — $summary"
    else
        echo "[FAIL] $name unexpectedly violated an invariant:" >&2
        cat "$OUT" >&2
        FAILED=1
    fi
done

for cfg in "${EXPECTED_FAIL_CONFIGS[@]}"; do
    name=$(basename "$cfg")
    set +e
    run_tlc "$cfg" > "$OUT" 2>&1
    status=$?
    set -e
    if [ "$status" -ne 0 ] && grep -q "Error: Invariant LinearizableRead is violated." "$OUT"; then
        steps=$(grep -c "^State [0-9]\+:" "$OUT" || true)
        summary=$(grep -E "states generated" "$OUT" | tail -n 1)
        echo "[EXPECTED-VIOLATION] $name — ${steps}-step LinearizableRead counterexample ($summary)"
    else
        echo "[FAIL] $name did not produce the expected LinearizableRead violation (exit=$status):" >&2
        cat "$OUT" >&2
        FAILED=1
    fi
done

exit "$FAILED"
