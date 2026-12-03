"""The scRL 3 confirmation's runner (DESIGN_STUDY.md, section 4.6), around the fixed code/protocol_confirm.py, with the
deviations of results/protocol/DEVIATIONS.md and nothing else:

- D1: design B on Rodriguez-Fraticelli et al. (beside, deciding nothing) is left out of the plan. The harness's prepared
  per-cell fields hold no library (HSC or Kit), as section 4.6, point 7.4 foresaw ("design B on Rodriguez-Fraticelli
  et al. (beside) may not be possible from these inputs"); the fixed runner's plan still lists it, and
  protocol_confirm.analyse() would stop on it before writing anything. Every other dataset and design runs as fixed.
- D3: the confirmation truth's code is not among the harness functions FIXED.md checks (benchmark/confirm/score.py did
  not exist at the fixed harness commit). `pin` records, before the first unit, the benchmark repository's commit and
  the SHA-256 of the harness files the truth and the adapter read, of the adapter, and of each dataset's prepared
  inputs; `run` and `analyse` refuse if any of them has changed since.

Usage (from the study's folder; the harness's Python):
  OMP_NUM_THREADS=4 MATRIX_THREADS=4 <scrl2-paper>/env/matrix/bin/python -I -B code/run_confirmation.py pin
  ... code/run_confirmation.py run <dataset>
  ... code/run_confirmation.py analyse
"""
import hashlib
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import protocol_confirm as PC  # noqa: E402

HARNESS = '/home/zeyufu/Desktop/labs/active/scrl2-paper'
HARNESS_FILES = ('benchmark/confirm/score.py', 'benchmark/confirm/meta.py', 'benchmark/confirm/snapshot.py',
                 'benchmark/scores.py', 'benchmark/truth.py', 'benchmark/stats.py', 'benchmark/decide.py')
INPUT_FILES = ('manifest.json', 'obs.csv', 'X_hvg_log1p.npz', 'X_hvg_stored.npz', 'genes_hvg.txt')
IDS = dict(invivo='C1', cytokine='C2', ctm_lsk='C3', ctm_iep='C4', crest='C5', cordblood='C8', rodriguez='B1')
PIN = os.path.join(PC.OUT, 'harness_pin.json')

PC.DESIGN_B = {k: v for k, v in PC.DESIGN_B.items() if k != 'rodriguez'}       # D1


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        for block in iter(lambda: fh.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def current():
    files = {rel: sha256(os.path.join(HARNESS, rel)) for rel in HARNESS_FILES}
    for ds, i in IDS.items():
        for f in INPUT_FILES:
            rel = f'results/benchmark/confirm/inputs/{i}_12000/{f}'
            files[rel] = sha256(os.path.join(HARNESS, rel))
    files['code/protocol_adapter.py'] = sha256(os.path.join(HERE, 'protocol_adapter.py'))
    files['code/run_confirmation.py'] = sha256(os.path.abspath(__file__))
    return files


def pin():
    """Writes the pin once; afterwards checks it."""
    files = current()
    if os.path.exists(PIN):
        return check(files)
    head = subprocess.run(['git', '-C', HARNESS, 'rev-parse', 'HEAD'], capture_output=True, text=True,
                          check=True).stdout.strip()
    os.makedirs(PC.OUT, exist_ok=True)
    with open(PIN, 'w') as fh:
        json.dump(dict(pinned=time.strftime('%Y-%m-%d %H:%M:%S'), harness_head=head, files=files), fh, indent=1)
    print(f'pinned: harness {head[:8]}, {len(files)} files', flush=True)
    return 0


def check(files=None):
    if not os.path.exists(PIN):
        raise SystemExit('no pin: run `code/run_confirmation.py pin` first')
    with open(PIN) as fh:
        old = json.load(fh)['files']
    files = files or current()
    changed = sorted(k for k in set(old) | set(files) if old.get(k) != files.get(k))
    if changed:
        raise SystemExit(f'the harness or the inputs changed since the pin: {changed}')
    return 0


if __name__ == '__main__':
    act = sys.argv[1] if len(sys.argv) > 1 else ''
    if act == 'pin':
        sys.exit(pin())
    check()
    if act == 'run':
        sys.exit(PC.run(sys.argv[2]))
    sys.exit(PC.analyse() if act == 'analyse' else 2)
