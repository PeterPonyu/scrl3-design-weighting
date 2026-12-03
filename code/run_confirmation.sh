#!/usr/bin/env bash
# The scRL 3 confirmation (DESIGN_STUDY.md, section 4.6) on the six tier-1 datasets and Rodriguez-Fraticelli et al.:
# the pin, then two lines side by side (each at 4 threads, nice 19, on its own four cores), then the analysis.
# Each `run` resumes at its first unit not yet written. Start it as its own systemd user unit (systemd-oomd).
set -u
cd /home/zeyufu/Desktop/labs/active/scrl3-design || exit 1
PY=/home/zeyufu/Desktop/labs/active/scrl2-paper/env/matrix/bin/python
OUT=results/protocol/confirmation
mkdir -p "$OUT"
LOG="$OUT/run.log"
export OMP_NUM_THREADS=4 MATRIX_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 NUMBA_NUM_THREADS=4
say() { echo "$(date '+%F %T') $*" >> "$LOG"; }

say "start (unit ${INVOCATION_ID:-none})"
"$PY" -I -B code/run_confirmation.py pin >> "$LOG" 2>&1 || { say "pin failed: nothing runs"; exit 1; }

line() {
  local cores=$1; shift
  for ds in "$@"; do
    say "run $ds: start (cores $cores)"
    nice -n 19 taskset -c "$cores" "$PY" -I -B code/run_confirmation.py run "$ds" >> "$OUT/run_$ds.log" 2>&1
    local rc=$?
    say "run $ds: exit $rc"
    [ "$rc" = 0 ] || return "$rc"
  done
}

line 0-3 invivo cytokine cordblood & p1=$!
line 4-7 crest ctm_lsk ctm_iep rodriguez & p2=$!
wait "$p1"; r1=$?
wait "$p2"; r2=$?
if [ "$r1" = 0 ] && [ "$r2" = 0 ]; then
  say "analyse: start"
  nice -n 19 taskset -c 0-3 "$PY" -I -B code/run_confirmation.py analyse > "$OUT/analyse.log" 2>&1
  say "analyse: exit $?"
else
  say "not analysed: a line failed (exits $r1 and $r2); each run resumes at its first unit not yet written"
fi
say "done"
