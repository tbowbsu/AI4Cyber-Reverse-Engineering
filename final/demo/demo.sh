#!/usr/bin/env bash
# Live demo: compile a program the model has never seen, strip it, and find its functions.
# Run from the project root:  bash demo/demo.sh [O0|O1|O2|O3]
set -e
OPT=${1:-O2}
mkdir -p demo/out
gcc -$OPT -fcf-protection=none -o demo/out/inventory demo/inventory.c
cp demo/out/inventory demo/out/inventory.stripped && strip demo/out/inventory.stripped

echo "== 1. The stripped binary has no function names:"
nm demo/out/inventory.stripped 2>&1 | head -2 || true

echo; echo "== 2. Model predictions on the stripped binary:"
python3 predict.py demo/out/inventory.stripped --show 25

echo; echo "== 3. Same binary with symbols, so we can score the predictions:"
python3 predict.py demo/out/inventory --show 25
