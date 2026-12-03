#!/usr/bin/env bash
# Section 4.6, point 5, before the protocol for confirmation data is fixed: the synthetic check of recovery in
# expectation (code/protocol_synthetic.py) and the planning run (code/protocol_planning_run.py). Discovery and
# simulated data only. Released by section 12 of REVIEW_COORDINATOR_2026-11-24.md.
#   bash code/run_protocol_point5.sh             runs, and resumes from the saved units when started again
#   bash code/run_protocol_point5.sh selftest    sleeps 20 s and exits (lets the window's opening check find it)
# Two lines of work go side by side (at most two runs of this study at a time); each step runs in its own capped scope
# (MemoryMax 7600M, no swap), at 4 threads and nice 19. Before each unit a step checks the author's heavy window
# (code/machine.py: a shell running benchmark/stagec/window.sh, or a run_capped.sh with BENCH_WINDOW=1) and stops while
# it is open; this script then exits, and the window's opening, which waits for a shell running a script of this
# folder, sees it leave. Start it again after results/benchmark/stagec/window.log says "window closed".
# One line per step goes to results/protocol/point5.log.
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
[ "${1:-}" = selftest ] && { sleep 20; exit 0; }
PY=/home/zeyufu/Desktop/labs/active/scrl2-paper/env/matrix/bin/python
LOG=results/protocol/point5.log
mkdir -p results/protocol
step() {                                    # step <label> <script> <arguments...>
  local label="$1"; shift
  echo "=== $(date '+%F %T')  $label" >> "$LOG"
  systemd-run --user --scope -q -p MemoryMax=7600M -p MemorySwapMax=0 \
    env OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 NUMBA_NUM_THREADS=4 MATRIX_THREADS=4 \
    nice -n 19 "$PY" -I -B "$@" >> "$LOG" 2>&1
  local rc=$?
  echo "=== $(date '+%F %T')  $label: exit $rc" >> "$LOG"
  return $rc
}
( step "synthetic check: units" code/protocol_synthetic.py run &&
  step "planning run: CellTag units" code/protocol_planning_run.py run celltag ) &
first=$!
( step "planning run: the culture's units" code/protocol_planning_run.py run larry ) &
second=$!
wait "$first"; a=$?
wait "$second"; b=$?
if [ "$a" -ne 0 ] || [ "$b" -ne 0 ]; then
  echo "=== $(date '+%F %T')  stopped (exits $a and $b); start again to resume from the saved units" >> "$LOG"
  exit 3
fi
step "synthetic check: analysis" code/protocol_synthetic.py analyse || exit
step "planning run: analysis" code/protocol_planning_run.py analyse || exit
echo "=== $(date '+%F %T')  every step done" >> "$LOG"
