#!/usr/bin/env bash
# The test of (b), run once (DESIGN_STUDY.md, section 4.3), as the ruling of section 10 of
# REVIEW_COORDINATOR_2026-11-24.md releases it: only when results/rule2_se/planning.json shows a zero loss passing rule 2
# with probability at least 0.8 on both designs ("runs": true).
#   bash code/run_test_b.sh
# Each step runs in its own capped scope (MemoryMax 7600M, no swap), at 4 threads and nice 19. Before each unit the
# test checks the author's heavy window (code/machine.py) and stops while it is open. A stopped step is resumed by
# starting this script again: units already written are skipped, so a resumed run is the same single run.
# One line per step goes to results/test_b/run.log.
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
PY=/home/zeyufu/Desktop/labs/active/scrl2-paper/env/matrix/bin/python
RULING=results/test_b/ruling_section10.json
LOG=results/test_b/run.log
mkdir -p results/test_b
if ! "$PY" -I -B -c "import json, sys; sys.exit(0 if json.load(open('results/rule2_se/planning.json')).get('runs') else 1)"
then
  echo "$(date '+%F %T')  not started: results/rule2_se/planning.json does not release the run" | tee -a "$LOG"
  exit 2
fi
step() {                                   # step <label> <test_b.py arguments...>
  local label="$1"; shift
  echo "=== $(date '+%F %T')  $label" >> "$LOG"
  systemd-run --user --scope -q -p MemoryMax=7600M -p MemorySwapMax=0 \
    env OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 NUMBA_NUM_THREADS=4 MATRIX_THREADS=4 \
    nice -n 19 "$PY" -I -B code/test_b.py "$@" --ruling "$RULING" >> "$LOG" 2>&1
  local rc=$?
  echo "=== $(date '+%F %T')  $label: exit $rc" >> "$LOG"
  return $rc
}
step "culture: design B's second precondition, on every scored set" larry precondition || exit
step "culture: units" larry run || exit
step "CellTag: units" celltag run || exit
step "simulations: units" sims run || exit
step "culture: analysis" larry analyse || exit
step "CellTag: analysis" celltag analyse || exit
step "simulations: analysis" sims analyse || exit
echo "=== $(date '+%F %T')  every step done" >> "$LOG"
