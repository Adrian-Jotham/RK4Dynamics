#!/usr/bin/env bash
# Compile & run the hover trainer (the Lesson 3 capstone). Minutes, not seconds.
#
#   ./train.sh                         # YOUR TD3 (quadsim/) — finish Lesson 3 first
#   ./train.sh solution                # the reference TD3
#   ./train.sh solution 60000 actor.txt   # [steps] [output path]
#
set -e
cd "$(dirname "$0")"

CXX="${CXX:-g++}"
FLAGS="-std=c++17 -O3 -march=native -I."

DEFINE=""
ARGS=()
for arg in "$@"; do
    if [ "$arg" = "solution" ]; then DEFINE="-DQUADSIM_USE_SOLUTION"; else ARGS+=("$arg"); fi
done

echo "== building train_hover ($([ -n "$DEFINE" ] && echo reference || echo your code)) =="
$CXX $FLAGS $DEFINE train_hover.cpp -o /tmp/quadsim_train
/tmp/quadsim_train "${ARGS[@]}"
