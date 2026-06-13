#!/usr/bin/env bash
# Build & run every test in tests/. No submodules, no CMake, no deps.
#
#   ./build.sh            # compile + run YOUR implementation (quadsim/)
#   ./build.sh solution   # compile + run the REFERENCE solution
#
# Optional: pass a test name substring to run just one, e.g.
#   ./build.sh           nn       # only tests/test_nn.cpp (your code)
#   ./build.sh solution  nn       # only tests/test_nn.cpp (reference)
#
set -e
cd "$(dirname "$0")"

CXX="${CXX:-g++}"
FLAGS="-std=c++17 -O2 -Wall -Wextra -I."

MODE="your implementation (quadsim/)"
DEFINE=""
FILTER=""
for arg in "$@"; do
    if [ "$arg" = "solution" ]; then
        MODE="REFERENCE solution"; DEFINE="-DQUADSIM_USE_SOLUTION"
    else
        FILTER="$arg"
    fi
done

echo "== building $MODE =="
status=0
for src in tests/*.cpp; do
    name="$(basename "$src" .cpp)"
    if [ -n "$FILTER" ] && [[ "$name" != *"$FILTER"* ]]; then continue; fi
    bin="/tmp/quadsim_${name}"
    echo
    echo "── $src ──"
    $CXX $FLAGS $DEFINE "$src" -o "$bin"
    "$bin" || status=$?
done
exit $status
