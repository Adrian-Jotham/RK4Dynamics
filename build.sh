#!/usr/bin/env bash
# Build & run the quadrotor sanity tests. No submodules, no CMake, no deps.
#
#   ./build.sh            # compile + run YOUR implementation (quadsim/)
#   ./build.sh solution   # compile + run the REFERENCE solution
#
set -e
cd "$(dirname "$0")"

CXX="${CXX:-g++}"
FLAGS="-std=c++17 -O2 -Wall -Wextra -I."

if [ "$1" = "solution" ]; then
    echo "== building REFERENCE solution =="
    $CXX $FLAGS -DQUADSIM_USE_SOLUTION tests/test_quadrotor.cpp -o /tmp/quadsim_ref
    /tmp/quadsim_ref
else
    echo "== building YOUR implementation (quadsim/) =="
    $CXX $FLAGS tests/test_quadrotor.cpp -o /tmp/quadsim_test
    /tmp/quadsim_test
fi
