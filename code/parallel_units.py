"""Parallel runner for scRL 3's units, for runs after the confirmation (DESIGN_STUDY.md, section 4.6 code).

code/protocol_b.run_units makes a dataset's units one after another. This makes the same units with N single-thread
worker processes at once. Each unit is written exactly as run_units writes it: the same name, seed and arrays, the same
partial file, then the same rename. So a folder made in parallel holds what one made in series holds.

Why processes and not threads: measured on 2026-11-30 (the cytokine experiment, design A, every estimator), a unit takes
27.2 s at 1 thread, 27.0 s at 2, 26.6 s at 4 and 28.2 s at 8. Its time does not fall with threads, so throughput comes
from running more units at once.

The numbers depend on the number of threads a unit gets, measured the same day (in vivo, Neu, draw 0):
- At 4 threads on 4 cores (the confirmation's setting), the unit equals the confirmation's file bit for bit, twice.
- At 1 thread it is repeatable, but differs from the 4-thread result: GA by 0.0011, GA-w by 0.042, and up to 0.25 on
  other units.
- 4 threads pinned to one or two cores give the 1-thread or another answer. The count of cores the threads really get
  decides.
The cause is OpenBLAS's partition of the work (it uses the Haswell kernels here) feeding the approximate neighbour
search, which turns rounding into different neighbours.

Hence a setting, fixed per output folder and recorded in <out>/setting.json:
- every worker runs at --threads T on exactly T cores of its own;
- OPENBLAS_CORETYPE=Haswell, NUMBA_CPU_NAME=haswell and numpy's AVX-512 paths off (NPY_DISABLE_CPU_FEATURES), so that
  another machine uses this laptop's BLAS kernels, compiled code and numpy paths. On this laptop each leaves the
  confirmation's numbers unchanged (checked).
T = 4 reproduces the confirmation's units exactly. T = 1 is four times the throughput per core: use it for a new
experiment, all of whose units are then made at T = 1. A later run on the same folder with another setting is refused.

  prepare --out <dir> <dataset>...        bundles (cached, with SHA-256), the unit list, each dataset's full.npz
  run --out <dir> --cores 0-19 --threads T <dataset>...   one worker per T cores, each at T threads; waits for all
  manifest --out <dir>                    the SHA-256 of every unit file (for a copy made elsewhere)
  worker ...                              started by run

The plan is section 4.6's: protocol_confirm.plan with FIXED.md's R_A and R_B, and design B on Rodriguez-Fraticelli et al.
left out as results/protocol/DEVIATIONS.md D1 has it. --which narrows the estimators, for a lighter run written to its
own folder.

Before each unit a worker checks the benchmark's heavy window (code/machine.py). It claims a unit by creating
'<unit>.npz.lock' exclusively, and skips a unit whose two files exist. run holds the folder's own lock, so no other run
works on that folder, and it clears stale unit locks before it starts its workers. A unit whose name holds a '/' is
written into the folder that name implies, created first (DEVIATIONS.md D4).
"""
import argparse
import fcntl
import glob
import hashlib
import json
import os
import pickle
import socket
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
FOLDER = os.path.dirname(HERE)
THREAD_VARS = ('OMP_NUM_THREADS', 'MATRIX_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMBA_NUM_THREADS')
# The same kernels on any machine: OpenBLAS's Haswell kernels and numba's Haswell target, as this laptop uses, and numpy's
# AVX-512 code paths off (this laptop has none; an AVX-512 box would otherwise take other paths). Each leaves the
# confirmation's units unchanged here (checked 2026-11-30).
# NUMBA_CPU_FEATURES='' makes numba compile with the Haswell target's own features: NUMBA_CPU_NAME alone keeps the
# host's features (AVX-512 on such a box), which changes the bits (the rehearsal of 2026-12-01: without FMA, DN, CR-CK
# and the twin's GA differ; with SSE only, GA by 1.1e-3). With it the laptop's units stay bit-identical at 4 and 1 threads.
CONTRACT = dict(OPENBLAS_CORETYPE='Haswell', NUMBA_CPU_NAME='haswell', NUMBA_CPU_FEATURES='',
                NPY_DISABLE_CPU_FEATURES='AVX512F AVX512CD AVX512_SKX AVX512_CLX AVX512_CNL AVX512_ICL AVX512_SPR')


def contract_env(threads):
    return dict(os.environ, **{k: str(threads) for k in THREAD_VARS}, **CONTRACT)


def setting_of(threads):
    """The setting a folder's units are made at (recorded once; a later run must match it)."""
    import platform
    cpu = ''
    try:
        with open('/proc/cpuinfo') as fh:
            cpu = next((ln.split(':', 1)[1].strip() for ln in fh if ln.startswith('model name')), '')
    except OSError:
        pass
    return dict(threads=int(threads), cores_per_worker=int(threads), **CONTRACT, python=platform.python_version(),
                first_host=socket.gethostname(), first_cpu=cpu)


def check_setting(out, threads):
    path = os.path.join(out, 'setting.json')
    want = setting_of(threads)
    if not os.path.exists(path):
        with open(path, 'w') as fh:
            json.dump(want, fh, indent=1)
        return None
    with open(path) as fh:
        have = json.load(fh)
    keys = ('threads', 'cores_per_worker', 'OPENBLAS_CORETYPE', 'NUMBA_CPU_NAME', 'NUMBA_CPU_FEATURES',
            'NPY_DISABLE_CPU_FEATURES', 'python')
    diff = {k: (have.get(k), want[k]) for k in keys if have.get(k) != want[k]}
    return diff or None


def say(path, text):
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {text}"
    with open(path, 'a') as fh:
        fh.write(line + '\n')
    print(line, flush=True)


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        for block in iter(lambda: fh.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def cores_of(spec):
    out = []
    for part in spec.split(','):
        a, _, b = part.partition('-')
        out += list(range(int(a), int(b or a) + 1))
    return out


def unit_paths(out, u):
    import protocol_b as P
    d = os.path.join(out, u['ds'], 'units')
    uu = {k: u[k] for k in ('design', 'group', 'f', 'draw')}
    return uu, os.path.join(d, P.unit_name(uu) + '.npz'), os.path.join(d, P.unit_name(uu, twin=True) + '.npz')


# ------------------------------------------------------------------------------------------------------------ prepare
def prepare(out, datasets, which=None):
    """Bundles through the adapter (cached as <out>/bundles/<ds>.pkl, with its SHA-256), the plan's units in
    <out>/units.json, and each dataset's full.npz (one process, as run_units makes it before its units)."""
    sys.path.insert(0, HERE)
    import numpy as np
    import protocol_b as P
    import protocol_confirm as PC
    import protocol_adapter as AD
    PC.DESIGN_B = {k: v for k, v in PC.DESIGN_B.items() if k != 'rodriguez'}          # D1
    rec = PC.fixed_record()
    os.makedirs(os.path.join(out, 'bundles'), exist_ok=True)
    log = os.path.join(out, 'parallel.log')
    units, sums = [], {}
    for ds in datasets:
        path = os.path.join(out, 'bundles', f'{ds}.pkl')
        if not os.path.exists(path):
            t0 = time.time()
            B = AD.bundle(ds)
            with open(path + '.partial', 'wb') as fh:
                pickle.dump(B, fh, protocol=pickle.HIGHEST_PROTOCOL)
            os.replace(path + '.partial', path)
            say(log, f'prepare {ds}: bundle written ({os.path.getsize(path)} bytes, {time.time() - t0:.0f} s)')
        with open(path, 'rb') as fh:
            B = pickle.load(fh)
        sums[ds] = sha256(path)
        plan = PC.plan(ds, rec)
        for design, R in plan:
            w = list(PC.BESIDE if design == 'A' else ('GA', 'GA-w'))
            if which:
                w = [e for e in w if e in which]
            units += [dict(ds=ds, which=w, **u) for u in P.units_of(B, design, R)]
        full_dir = os.path.join(out, ds, 'units')
        os.makedirs(full_dir, exist_ok=True)
        full = os.path.join(full_dir, 'full.npz')
        if not os.path.exists(full):
            w0 = list(PC.BESIDE if plan[0][0] == 'A' else ('GA', 'GA-w'))
            if which:
                w0 = [e for e in w0 if e in which]
            t0 = time.time()
            np.savez_compressed(full + '.partial.npz', **P.run_full(B, w0))
            os.replace(full + '.partial.npz', full)
            say(log, f'prepare {ds}: full.npz ({time.time() - t0:.0f} s)')
    with open(os.path.join(out, 'units.json'), 'w') as fh:
        json.dump(dict(units=units, bundles=sums, which=which, fixed_R=dict(R_A=rec['R_A'], R_B=rec['R_B'])), fh,
                  indent=0)
    say(log, f'prepare: {len(units)} units on {", ".join(datasets)}')
    return 0


# ------------------------------------------------------------------------------------------------------------- worker
def worker(out, me, n, datasets):
    sys.path.insert(0, HERE)
    import numpy as np
    import protocol_b as P
    from machine import heavy_window
    with open(os.path.join(out, 'units.json')) as fh:
        units = [u for u in json.load(fh)['units'] if u['ds'] in datasets]
    order = units[me::n] + [u for i, u in enumerate(units) if i % n != me]       # its share first, then the rest
    log = os.path.join(out, 'logs', f'worker_{me:02d}.log')
    cache, done = {}, 0
    for u in order:
        uu, path, tpath = unit_paths(out, u)
        if os.path.exists(path) and os.path.exists(tpath):
            continue
        for p in (path, tpath):                                                   # D4: a name holding '/'
            os.makedirs(os.path.dirname(p), exist_ok=True)
        try:
            fd = os.open(path + '.lock', os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            continue
        try:
            if os.path.exists(path) and os.path.exists(tpath):
                continue
            alive = heavy_window()
            if alive:
                say(log, f'stopped before {u["ds"]} {P.unit_name(uu)}: the heavy window is open')
                return 3
            if u['ds'] not in cache:
                with open(os.path.join(out, 'bundles', f"{u['ds']}.pkl"), 'rb') as fh:
                    cache[u['ds']] = pickle.load(fh)
            t0 = time.time()
            unit, twin = P.run_unit(cache[u['ds']], uu, tuple(u['which']))
            np.savez_compressed(path + '.partial.npz', **unit)
            np.savez_compressed(tpath + '.partial.npz', **twin)
            os.replace(path + '.partial.npz', path)
            os.replace(tpath + '.partial.npz', tpath)
            done += 1
            say(log, f"{u['ds']} {P.unit_name(uu)}: {int(unit['keep'].sum())} cells, {time.time() - t0:.1f} s")
        finally:
            os.close(fd)
            os.remove(path + '.lock')
    say(log, f'worker {me}: done, {done} units')
    return 0


# ---------------------------------------------------------------------------------------------------------------- run
def run(out, datasets, cores, threads):
    os.makedirs(os.path.join(out, 'logs'), exist_ok=True)
    log = os.path.join(out, 'parallel.log')
    held = open(os.path.join(out, '.parallel.lock'), 'w')
    try:
        fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        say(log, 'another run holds this folder: not started')
        return 1
    diff = check_setting(out, threads)
    if diff:
        say(log, f'not started: this folder was made at another setting {diff}')
        return 1
    groups = [cores[i:i + threads] for i in range(0, len(cores) - threads + 1, threads)]
    if not groups:
        say(log, f'not started: {len(cores)} cores hold no group of {threads}')
        return 1
    stale = glob.glob(os.path.join(out, '**', '*.npz.lock'), recursive=True)
    for p in stale:
        os.remove(p)
    with open(os.path.join(out, 'units.json')) as fh:
        units = [u for u in json.load(fh)['units'] if u['ds'] in datasets]
    todo = [u for u in units if not all(os.path.exists(p) for p in unit_paths(out, u)[1:])]
    env = contract_env(threads)
    say(log, f'run: {len(todo)} of {len(units)} units to make on {", ".join(datasets)}, {len(groups)} workers of '
             f'{threads} thread(s) on cores {cores[0]}-{cores[-1]} ({CONTRACT}); {len(stale)} stale locks cleared; '
             f'host {socket.gethostname()}')
    t0 = time.time()
    procs = [subprocess.Popen(['taskset', '-c', ','.join(map(str, g)), sys.executable, '-I', '-B',
                               os.path.abspath(__file__), 'worker', '--out', out, '--me', str(i), '--n',
                               str(len(groups)), *datasets],
                              env=env, stdout=subprocess.DEVNULL, stderr=open(os.path.join(out, 'logs',
                                                                                         f'worker_{i:02d}.err'), 'a'))
             for i, g in enumerate(groups)]
    rcs = [p.wait() for p in procs]
    left = [u for u in units if not all(os.path.exists(p) for p in unit_paths(out, u)[1:])]
    say(log, f'run: workers ended (exits {sorted(set(rcs))}) after {time.time() - t0:.0f} s; {len(left)} units not made')
    return 0 if not left and not any(rcs) else 1


def manifest(out):
    files = sorted(glob.glob(os.path.join(out, '*', 'units', '**', '*.npz'), recursive=True))
    files = [f for f in files if not f.endswith('.partial.npz')]
    rec = {os.path.relpath(f, out): sha256(f) for f in files}
    with open(os.path.join(out, 'MANIFEST.json'), 'w') as fh:
        json.dump(dict(host=socket.gethostname(), made=time.strftime('%Y-%m-%d %H:%M:%S'), files=rec), fh, indent=0)
    print(f'{len(rec)} files', flush=True)
    return 0


def main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument('act', choices=('prepare', 'run', 'worker', 'manifest'))
    ap.add_argument('datasets', nargs='*')
    ap.add_argument('--out', required=True)
    ap.add_argument('--cores', default='0-19')
    ap.add_argument('--threads', type=int, default=4)
    ap.add_argument('--which', default='')
    ap.add_argument('--me', type=int, default=0)
    ap.add_argument('--n', type=int, default=1)
    a = ap.parse_args(argv)
    out = os.path.abspath(a.out)
    os.makedirs(out, exist_ok=True)
    sys.path.insert(0, HERE)
    if a.act == 'prepare':
        if os.environ.get('PARALLEL_UNITS_CHILD') != '1':        # full.npz is made at the folder's setting too
            diff = check_setting(out, a.threads)
            if diff:
                print(f'not started: this folder was made at another setting {diff}', flush=True)
                return 1
            first = cores_of(a.cores)[:a.threads]
            return subprocess.run(['taskset', '-c', ','.join(map(str, first)), sys.executable, '-I', '-B',
                                   os.path.abspath(__file__), *argv],
                                  env=dict(contract_env(a.threads), PARALLEL_UNITS_CHILD='1')).returncode
        return prepare(out, a.datasets, [x for x in a.which.split(',') if x] or None)
    if a.act == 'run':
        return run(out, a.datasets, cores_of(a.cores), a.threads)
    if a.act == 'worker':
        return worker(out, a.me, a.n, a.datasets)
    return manifest(out)


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
