#!/usr/bin/env bash
# Compile & run the live visualization server.
#
#   ./serve.sh                      # actor.txt, port 8000, 9 drones
#   ./serve.sh actor.txt 8000 9     # [actor] [port] [drones]
#   ./serve.sh solution ...         # build with the reference TD3 (for the controller)
#
# Then open http://localhost:8000
set -e
cd "$(dirname "$0")"

CXX="${CXX:-g++}"
FLAGS="-std=c++17 -O2 -I. -pthread"

DEFINE=""
ARGS=()
for arg in "$@"; do
    if [ "$arg" = "solution" ]; then DEFINE="-DQUADSIM_USE_SOLUTION"; else ARGS+=("$arg"); fi
done

echo "== building serve =="
$CXX $FLAGS $DEFINE serve.cpp -o /tmp/quadsim_serve
/tmp/quadsim_serve "${ARGS[@]}"
