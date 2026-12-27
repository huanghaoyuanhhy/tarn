#!/usr/bin/env bash
# Start a throwaway RustFS and run the catalog's live S3 integration tests.
#
# Requirements: curl with --aws-sigv4 (curl >= 7.75; use --version to check),
# python3 (for the zip) or unzip, and a Rust toolchain.
#
# Overridable environment:
#   RUSTFS_BIN            existing rustfs binary (skips the download)
#   RUSTFS_VERSION        release to download (default: 1.0.4)
#   RUSTFS_PORT           S3 API port (default: 19000)
#   RUSTFS_CONSOLE_PORT   console port (default: 19001)
#   RUSTFS_ACCESS_KEY     access key (default: tarn-test-access)
#   RUSTFS_SECRET_KEY     secret key (default: tarn-test-secret-123)
#   TARN_TEST_S3_BUCKET   bucket to create (default: tarn-test)
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
PORT=${RUSTFS_PORT:-19000}
CONSOLE_PORT=${RUSTFS_CONSOLE_PORT:-19001}
ACCESS=${RUSTFS_ACCESS_KEY:-tarn-test-access}
SECRET=${RUSTFS_SECRET_KEY:-tarn-test-secret-123}
BUCKET=${TARN_TEST_S3_BUCKET:-tarn-test}
VERSION=${RUSTFS_VERSION:-1.0.4}
ENDPOINT="http://127.0.0.1:$PORT"
WORK=$(mktemp -d)
DATA="$WORK/data"
LOG="$WORK/rustfs.log"
PID=""

cleanup() {
    if [ -n "$PID" ]; then
        kill "$PID" 2>/dev/null || true
        wait "$PID" 2>/dev/null || true
    fi
    rm -rf "$WORK"
}
trap cleanup EXIT

if ! curl --help all 2>/dev/null | grep -q -- '--aws-sigv4'; then
    echo "error: curl with --aws-sigv4 is required (curl >= 7.75)" >&2
    exit 1
fi

BIN=${RUSTFS_BIN:-}
if [ -z "$BIN" ]; then
    BIN="$WORK/rustfs"
    ZIP="$WORK/rustfs.zip"
    URL="https://github.com/rustfs/rustfs/releases/download/$VERSION/rustfs-linux-x86_64-musl-latest.zip"
    echo "downloading rustfs $VERSION ..."
    curl -sSL -o "$ZIP" "$URL"
    if command -v unzip >/dev/null 2>&1; then
        unzip -q "$ZIP" -d "$WORK"
    else
        python3 -m zipfile -e "$ZIP" "$WORK"
    fi
    chmod +x "$BIN"
fi

mkdir -p "$DATA"
"$BIN" server "$DATA" \
    --address "127.0.0.1:$PORT" \
    --console-enable \
    --console-address "127.0.0.1:$CONSOLE_PORT" \
    --access-key "$ACCESS" \
    --secret-key "$SECRET" \
    --region us-east-1 \
    > "$LOG" 2>&1 &
PID=$!

for _ in $(seq 1 60); do
    CODE=$(curl -s -o /dev/null -w '%{http_code}' "$ENDPOINT/" || true)
    if [ "$CODE" != "000" ]; then
        break
    fi
    if ! kill -0 "$PID" 2>/dev/null; then
        echo "rustfs exited during startup:" >&2
        cat "$LOG" >&2
        exit 1
    fi
    sleep 0.5
done

CODE=$(curl -s -o "$WORK/bucket.out" -w '%{http_code}' \
    --aws-sigv4 "aws:amz:us-east-1:s3" \
    --user "$ACCESS:$SECRET" \
    -X PUT "$ENDPOINT/$BUCKET" || true)
if [ "$CODE" != "200" ] && [ "$CODE" != "409" ]; then
    echo "bucket creation failed (HTTP $CODE):" >&2
    cat "$WORK/bucket.out" >&2
    cat "$LOG" >&2
    exit 1
fi

export PATH="$HOME/.cargo/bin:$PATH"
export TARN_TEST_S3_ENDPOINT="$ENDPOINT"
export TARN_TEST_S3_BUCKET="$BUCKET"
export TARN_TEST_S3_ACCESS_KEY="$ACCESS"
export TARN_TEST_S3_SECRET_KEY="$SECRET"
export TARN_TEST_S3_REGION=us-east-1

cd "$ROOT"
set +e
cargo test -p tarn-storage --test s3_live -- --ignored --test-threads=1 && \
    cargo test -p tarn-catalog --test s3_live -- --ignored --test-threads=1
STATUS=$?
set -e

if [ "$STATUS" -ne 0 ]; then
    echo "=== rustfs log (tail) ===" >&2
    tail -80 "$LOG" >&2
fi
exit "$STATUS"
