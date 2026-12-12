#!/bin/sh
# Builds the app. sherpa-rs-sys copies its shared libraries into target/<profile>/deps, which
# Cargo's newer build-directory layout no longer creates, so create it first.
# Arguments go to cargo, e.g. `./build.sh test -- --ignored`; the default is a release build.
set -e
cd "$(dirname "$0")"
target="${CARGO_TARGET_DIR:-target}"
mkdir -p "$target/release/deps" "$target/debug/deps"
if [ $# -eq 0 ]; then
    set -- build
fi
cmd=$1
shift
exec cargo "$cmd" --release "$@"
