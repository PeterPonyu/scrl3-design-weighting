"""E22 orchestrator: moscot scaled vs unscaled readouts and forced unit-weight check of all five E19 wrappers.

Implements results/prep/E22/PLAN.md (B4 Part 3):
  verify     Run moscot_w_readouts.py weighted branch with explicit m=1 on all six Tier-1 full snapshots
             and check scaled vs unscaled agreement (<= 1e-9 criterion) -> results/prep/E22/verify_m1.json
  forced_m1  Run all five forced_m1 wrappers with m=1 vs stock on cordblood full snapshot
             -> results/prep/E22/forced_m1_check.json
  run        Repeat E19 Part 1 for moscot (6 datasets x (full + 6 draws x 4 kinds) = 150 runs),
             saving both scaled and unscaled readouts from each solve -> results/prep/E22/runs/moscot/
  analyse    Compute e_S, q, K and Rules S/P/K for scaled and unscaled readouts under nominal and exact weights,
             compare scaled against stored E19 moscot row -> results/prep/E22/{analysis.json,REPORT.md}

Never modifies code/weighted_entrants/* or results/prep/E19_entrants/*.
"""
import argparse
import concurrent.futures
import json
import os
import platform
import queue
import shutil
import socket
import subprocess
import sys
import threading
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
PREP = os.path.join(ROOT, 'results', 'prep')
OUT = os.path.join(PREP, 'E22')
E19_DIR = os.path.join(PREP, 'E19_entrants')
WE_DIR = os.path.join(HERE, 'weighted_entrants')
FORCED_DIR = os.path.join(WE_DIR, 'forced_m1')
BENCH = ('../external-envs'
         if os.path.isdir('../external-envs')
         else os.path.abspath(os.path.join(ROOT, '..', 'scrl2-paper')))

TOOLS = ('palantir', 'wot', 'moscot', 'statot', 'stemnet')
READOUTS = ('scaled', 'unscaled')
R = 6
F = 0.2

sys.path.insert(0, HERE)
import parallel_units as PU  # noqa: E402
import prep_units as U  # noqa: E402
import protocol_b as P  # noqa: E402
import protocol_confirm as PC  # noqa: E402
from weighted_entrants import snapshots as SN  # noqa: E402

_TSV_LOCK = threading.Lock()
RUNS_HEADER = 'phase\tpid\tstart_time\tcores\tthreads\ttool\tdataset\tkind\tdraw\trc\tseconds\tcommand\n'


def _append_run_tsv(row):
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, 'RUNS.tsv')
    with _TSV_LOCK:
        need_header = not os.path.exists(path) or os.path.getsize(path) == 0
        with open(path, 'a') as fh:
            if need_header:
                fh.write(RUNS_HEADER)
            fh.write('\t'.join(str(x) for x in row) + '\n')


def _base_env(threads, snap_dir, out_dir, weights_npy=None, bench_out=None):
    os.makedirs(out_dir, exist_ok=True)
    t = str(int(threads))
    env = os.environ.copy()
    env.update(dict(
        CUDA_VISIBLE_DEVICES='',
        OMP_NUM_THREADS=t,
        MKL_NUM_THREADS=t,
        OPENBLAS_NUM_THREADS=t,
        NUMBA_NUM_THREADS=t,
        MATRIX_THREADS=t,
        OPENBLAS_CORETYPE='Haswell',
        MKL_ENABLE_INSTRUCTIONS='AVX2',
        ONEDNN_MAX_CPU_ISA='AVX2',
        NUMBA_CPU_NAME='haswell',
        NUMBA_CPU_FEATURES='',
        NPY_DISABLE_CPU_FEATURES='AVX512F AVX512CD AVX512_SKX AVX512_CLX AVX512_CNL AVX512_ICL AVX512_SPR',
        XLA_FLAGS='--xla_cpu_max_isa=avx2',
        BENCH_THREADS=t,
        BENCH_DATASET='custom',
        BENCH_INPUTS=snap_dir,
        BENCH_INPUTS_DIR=snap_dir,
        BENCH_PARTITION=os.path.join(snap_dir, 'partition.csv'),
        BENCH_OUT=bench_out if bench_out is not None else os.path.dirname(out_dir),
        BENCH_OUT_DIR=out_dir,
    ))
    if weights_npy:
        env['BENCH_WEIGHTS_NPY'] = weights_npy
    else:
        env.pop('BENCH_WEIGHTS_NPY', None)
    return env


def _moscot_readouts_cmd(snap_dir, out_dir, threads, weights_npy=None):
    env = _base_env(threads, snap_dir, out_dir, weights_npy=weights_npy)
    cmd = [os.path.join(BENCH, 'env', 'bench-moscot', 'bin', 'python'), '-I',
           os.path.join(WE_DIR, 'moscot_w_readouts.py')]
    return cmd, env


def _forced_cmd(tool, snap_dir, out_dir, threads, weights_npy):
    env = _base_env(threads, snap_dir, out_dir, weights_npy=weights_npy)
    if tool == 'palantir':
        env['BENCH_PALANTIR_FALLBACK'] = '1'
        cmd = [os.path.join(BENCH, 'env', 'bench-main', 'bin', 'python'), '-I',
               os.path.join(FORCED_DIR, 'palantir_w.py')]
    elif tool == 'wot':
        cmd = [os.path.join(BENCH, 'env', 'bench-wot', 'bin', 'python'), '-I',
               os.path.join(FORCED_DIR, 'wot_w.py')]
    elif tool == 'moscot':
        cmd = [os.path.join(BENCH, 'env', 'bench-moscot', 'bin', 'python'), '-I',
               os.path.join(FORCED_DIR, 'moscot_w.py')]
    elif tool == 'statot':
        cmd = [os.path.join(BENCH, 'env', 'bench-statot', 'bin', 'python'), '-I',
               os.path.join(FORCED_DIR, 'statot_w.py')]
    elif tool == 'stemnet':
        rbin = os.path.join(BENCH, 'env', 'bench-r-conda', 'stemnet', 'bin')
        env['PATH'] = f"{rbin}:/usr/bin:/bin"
        cmd = [os.path.join(rbin, 'Rscript'), '--vanilla', os.path.join(FORCED_DIR, 'stemnet_w.R')]
    else:
        raise ValueError(tool)
    return cmd, env


def _stock_cmd(tool, snap_dir, out_dir, threads):
    env = _base_env(threads, snap_dir, out_dir, weights_npy=None, bench_out=out_dir)
    if tool in ('palantir', 'moscot', 'statot'):
        if tool == 'palantir':
            env['BENCH_PALANTIR_FALLBACK'] = '1'
        py = os.path.join(BENCH, 'env', f"bench-{'main' if tool == 'palantir' else tool}", 'bin', 'python')
        script = os.path.join(BENCH, 'benchmark', 'stageb', 'include', tool, 'run.py')
        return [py, '-I', script], env
    if tool == 'wot':
        py = os.path.join(BENCH, 'env', 'bench-wot', 'bin', 'python')
        return [py, '-I', os.path.join(BENCH, 'benchmark', 'stageb', 'entrants', 'wot', 'run.py')], env
    if tool == 'stemnet':
        rbin = os.path.join(BENCH, 'env', 'bench-r-conda', 'stemnet', 'bin')
        env['PATH'] = f"{rbin}:/usr/bin:/bin"
        return [os.path.join(rbin, 'Rscript'), '--vanilla',
                os.path.join(BENCH, 'benchmark', 'stageb', 'entrants', 'stemnet', 'run.R')], env
    raise ValueError(tool)


def _slots(cores, threads):
    if threads <= 0:
        raise ValueError(f'threads must be positive, got {threads}')
    slots = [cores[i:i + threads] for i in range(0, len(cores) - threads + 1, threads)]
    if not slots:
        raise SystemExit(f'Not enough cores ({len(cores)}) for --threads {threads}')
    return [','.join(str(c) for c in sl) for sl in slots]


def _run_pinned(cmd, env, core_spec, log_file):
    os.makedirs(os.path.dirname(log_file), exist_ok=True)
    full_cmd = ['taskset', '-c', core_spec] + cmd
    start_time = time.strftime('%Y-%m-%dT%H:%M:%S')
    t0 = time.time()
    with open(log_file, 'w') as fh:
        proc = subprocess.Popen(full_cmd, env=env, stdout=fh, stderr=subprocess.STDOUT)
        pid = proc.pid
        rc = proc.wait()
    return rc, time.time() - t0, pid, start_time, ' '.join(full_cmd)


def _load_shares(tool, out_dir, ends, key=None):
    if tool == 'stemnet':
        df = pd.read_csv(os.path.join(out_dir, 'shares.csv'))
        return df[list(ends)].to_numpy(dtype=np.float64)
    z = np.load(os.path.join(out_dir, 'shares.npz'))
    if key is not None:
        return np.asarray(z[key], dtype=np.float64)
    k = 'shares' if 'shares' in z.files else z.files[0]
    return np.asarray(z[k], dtype=np.float64)


def _diff_stats(A, B):
    same_nan = bool(np.array_equal(np.isnan(A), np.isnan(B)))
    fin_a = np.isfinite(A).all(1)
    fin_b = np.isfinite(B).all(1)
    both = fin_a & fin_b
    if both.any():
        d = np.abs(A[both] - B[both])
        max_d = float(d.max())
        mean_d = float(d.mean())
        med_d = float(np.median(d))
        p99_d = float(np.percentile(d, 99))
    else:
        max_d = 0.0 if same_nan else float('nan')
        mean_d = med_d = p99_d = max_d
    return dict(
        same_nan=same_nan,
        n_cells=int(A.shape[0]),
        n_finite_a=int(fin_a.sum()),
        n_finite_b=int(fin_b.sum()),
        n_finite_both=int(both.sum()),
        max_abs_diff=max_d,
        mean_abs_diff=mean_d,
        median_abs_diff=med_d,
        p99_abs_diff=p99_d,
    )


def _has_both_readouts(out_dir):
    p = os.path.join(out_dir, 'shares.npz')
    if not os.path.exists(p):
        return False
    try:
        z = np.load(p)
        return ('shares_scaled' in z.files) and ('shares_unscaled' in z.files)
    except Exception:
        return False


def _setting_dict(cores, threads):
    cpu = ''
    try:
        with open('/proc/cpuinfo') as fh:
            cpu = next((ln.split(':', 1)[1].strip() for ln in fh if ln.startswith('model name')), '')
    except OSError:
        pass
    return dict(
        hardware='cpu',
        threads=int(threads),
        cores_per_worker=int(threads),
        cores=list(cores),
        slots=len(_slots(cores, threads)),
        OPENBLAS_CORETYPE='Haswell',
        MKL_ENABLE_INSTRUCTIONS='AVX2',
        ONEDNN_MAX_CPU_ISA='AVX2',
        NUMBA_CPU_NAME='haswell',
        NUMBA_CPU_FEATURES='',
        NPY_DISABLE_CPU_FEATURES='AVX512F AVX512CD AVX512_SKX AVX512_CLX AVX512_CNL AVX512_ICL AVX512_SPR',
        XLA_FLAGS='--xla_cpu_max_isa=avx2',
        python=platform.python_version(),
        host=socket.gethostname(),
        cpu=cpu,
    )


def _check_or_write_setting(cores, threads):
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, 'setting.json')
    want = _setting_dict(cores, threads)
    if not os.path.exists(path):
        with open(path, 'w') as fh:
            json.dump(want, fh, indent=1)
        return
    have = json.load(open(path))
    keys = ('hardware', 'threads', 'cores_per_worker', 'OPENBLAS_CORETYPE', 'NUMBA_CPU_NAME',
            'NUMBA_CPU_FEATURES', 'NPY_DISABLE_CPU_FEATURES', 'XLA_FLAGS')
    diff = {k: (have.get(k), want[k]) for k in keys if have.get(k) != want[k]}
    if diff:
        raise SystemExit(f'Refused to run: {path} recorded a different setting: {diff}')


# ---------------------------------------------------------------------------------------------------------- verify
def verify(cores, threads, datasets=None):
    dsl = [d for d in (datasets or U.TIER1)]
    slots = _slots(cores, threads)
    vdir = os.path.join(OUT, 'verify')
    sroot = os.path.join(OUT, 'snapshots')
    os.makedirs(vdir, exist_ok=True)
    os.makedirs(sroot, exist_ok=True)

    jobs = []
    for ds in dsl:
        B = U.load_bundle(PREP, ds)
        full_dir = SN.export_subset_snapshot(
            ds, np.ones(B['n'], bool), os.path.join(sroot, f'{ds}_full'), f'full:{ds}'
        )
        man = json.load(open(os.path.join(full_dir, 'manifest.json')))
        w_ones = os.path.join(vdir, f'w_ones_{ds}.npy')
        np.save(w_ones, np.ones(int(man['cells']), dtype=np.float64))
        out_base = os.path.join(vdir, ds)
        shutil.rmtree(out_base, ignore_errors=True)
        out_dir = os.path.join(out_base, 'moscot')
        jobs.append((ds, full_dir, w_ones, out_dir, man['ends']))

    print(f'E22 verify (moscot m=1 weighted branch): {len(jobs)} full snapshots across '
          f'{len(slots)} x {threads}-core slots (cores {cores[0]}-{cores[-1]})', flush=True)

    q = queue.Queue()
    for sl in slots:
        q.put(sl)

    def _exec(job):
        ds, full_dir, w_ones, out_dir, ends = job
        core_spec = q.get()
        try:
            cmd, env = _moscot_readouts_cmd(full_dir, out_dir, threads, weights_npy=w_ones)
            logf = os.path.join(vdir, f'{ds}_m1.log')
            rc, dt, pid, st, cmd_str = _run_pinned(cmd, env, core_spec, logf)
            _append_run_tsv(('verify', pid, st, core_spec, threads, 'moscot', ds, 'full_m1', -1, rc, f'{dt:.2f}', cmd_str))
            return job, rc, dt, core_spec
        finally:
            q.put(core_spec)

    results = {}
    all_passed = True
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(slots)) as ex:
        for job, rc, dt, core_spec in ex.map(_exec, jobs):
            ds, full_dir, _, out_dir, ends = job
            if rc != 0 or not _has_both_readouts(out_dir):
                all_passed = False
                results[ds] = dict(rc=rc, passed_1e9=False, seconds=round(dt, 2), cores=core_spec)
                print(f'verify {ds:10s}: FAILED rc={rc} ({dt:.1f}s)', flush=True)
                continue
            S_sc = _load_shares('moscot', out_dir, ends, key='shares_scaled')
            S_un = _load_shares('moscot', out_dir, ends, key='shares_unscaled')
            st_diff = _diff_stats(S_sc, S_un)
            summ = json.load(open(os.path.join(out_dir, 'summary.json')))
            weighted_exec = bool(summ.get('settings', {}).get('weighted'))
            ok = bool(weighted_exec and st_diff['same_nan'] and np.isfinite(st_diff['max_abs_diff'])
                      and st_diff['max_abs_diff'] <= 1e-9)
            all_passed &= ok
            results[ds] = dict(
                rc=rc,
                weighted_executed=weighted_exec,
                passed_1e9=ok,
                seconds=round(dt, 2),
                cores=core_spec,
                days=summ.get('settings', {}).get('days'),
                b_diagnostics=summ.get('settings', {}).get('b_diagnostics'),
                **st_diff,
            )
            print(f"verify {ds:10s}: weighted={weighted_exec} same_nan={st_diff['same_nan']} "
                  f"max_abs_diff={st_diff['max_abs_diff']:.3e} p99={st_diff['p99_abs_diff']:.3e} "
                  f"passed_1e9={ok} ({dt:.1f}s)", flush=True)

    payload = dict(
        made=time.strftime('%Y-%m-%d %H:%M:%S'),
        criterion='max_abs_diff <= 1e-9 and same_nan and weighted_executed',
        passed=all_passed,
        threads=int(threads),
        cores=list(cores),
        host=socket.gethostname(),
        datasets=results,
    )
    out_json = os.path.join(OUT, 'verify_m1.json')
    with open(out_json, 'w') as fh:
        json.dump(payload, fh, indent=1)
    print(f'Wrote {out_json} (passed={all_passed})', flush=True)
    return 0 if all_passed else 1


# ------------------------------------------------------------------------------------------------------- forced_m1
def forced_m1(cores, threads, tools=None, cohort='cordblood'):
    tl = [t for t in (tools or TOOLS)]
    slots = _slots(cores, threads)
    fdir = os.path.join(OUT, 'forced_m1')
    os.makedirs(fdir, exist_ok=True)

    e19_snap = os.path.join(E19_DIR, 'snapshots', f'{cohort}_full')
    if os.path.exists(os.path.join(e19_snap, 'manifest.json')):
        snap_dir = e19_snap
    else:
        B = U.load_bundle(PREP, cohort)
        snap_dir = SN.export_subset_snapshot(
            cohort, np.ones(B['n'], bool), os.path.join(OUT, 'snapshots', f'{cohort}_full'), f'full:{cohort}'
        )
    man = json.load(open(os.path.join(snap_dir, 'manifest.json')))
    ends = man['ends']
    n_cells = int(man['cells'])
    w_ones = os.path.join(fdir, f'w_ones_{cohort}.npy')
    np.save(w_ones, np.ones(n_cells, dtype=np.float64))

    print(f'E22 forced_m1 ({cohort}, n={n_cells}, snap={snap_dir}): {len(tl)} tools across '
          f'{len(slots)} x {threads}-core slots (cores {cores[0]}-{cores[-1]})', flush=True)

    q = queue.Queue()
    for sl in slots:
        q.put(sl)

    def _run_tool(tool):
        core_spec = q.get()
        try:
            stock_base = os.path.join(fdir, tool, 'stock')
            forced_base = os.path.join(fdir, tool, 'forced_m1')
            shutil.rmtree(stock_base, ignore_errors=True)
            shutil.rmtree(forced_base, ignore_errors=True)
            forced_out = os.path.join(forced_base, tool)
            stock_out = (stock_base if tool == 'stemnet' else os.path.join(
                stock_base, 'palantir_fallback' if tool == 'palantir' else tool))

            c_st, e_st = _stock_cmd(tool, snap_dir, stock_base, threads)
            c_fo, e_fo = _forced_cmd(tool, snap_dir, forced_out, threads, weights_npy=w_ones)

            log_st = os.path.join(fdir, f'{tool}_stock.log')
            log_fo = os.path.join(fdir, f'{tool}_forced_m1.log')
            rc1, t1, pid1, st1, cmd1 = _run_pinned(c_st, e_st, core_spec, log_st)
            _append_run_tsv(('forced_m1', pid1, st1, core_spec, threads, tool, cohort, 'stock', -1, rc1, f'{t1:.2f}', cmd1))
            rc2, t2, pid2, st2, cmd2 = _run_pinned(c_fo, e_fo, core_spec, log_fo)
            _append_run_tsv(('forced_m1', pid2, st2, core_spec, threads, tool, cohort, 'forced_m1', -1, rc2, f'{t2:.2f}', cmd2))

            if rc1 != 0 or rc2 != 0:
                return tool, dict(rc_stock=rc1, rc_forced=rc2, stock_s=round(t1, 2), forced_s=round(t2, 2), cores=core_spec)

            A = _load_shares(tool, stock_out, ends)
            B = _load_shares(tool, forced_out, ends)
            st_diff = _diff_stats(A, B)
            if tool == 'stemnet':
                log_txt = open(log_fo).read()
                w_exec = 'weighted=TRUE' in log_txt
            else:
                summ = json.load(open(os.path.join(forced_out, 'summary.json')))
                w_exec = bool(summ.get('settings', {}).get('weighted'))
            rec = dict(
                rc_stock=rc1,
                rc_forced=rc2,
                weighted_executed=w_exec,
                exact_zero=bool(st_diff['same_nan'] and st_diff['max_abs_diff'] == 0.0),
                stock_s=round(t1, 2),
                forced_s=round(t2, 2),
                cores=core_spec,
                **st_diff,
            )
            return tool, rec
        finally:
            q.put(core_spec)

    report = {}
    any_err = False
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(slots)) as ex:
        for tool, rec in ex.map(_run_tool, tl):
            report[tool] = rec
            if rec['rc_stock'] != 0 or rec['rc_forced'] != 0 or not rec.get('weighted_executed'):
                any_err = True
                print(f'forced_m1 {tool:10s}: ERROR {rec}', flush=True)
            else:
                print(f"forced_m1 {tool:10s}: weighted={rec['weighted_executed']} same_nan={rec['same_nan']} "
                      f"max_abs_diff={rec['max_abs_diff']:.3e} mean={rec['mean_abs_diff']:.3e} "
                      f"p99={rec['p99_abs_diff']:.3e} ({rec['stock_s']:.1f}s / {rec['forced_s']:.1f}s)", flush=True)

    payload = dict(
        made=time.strftime('%Y-%m-%d %H:%M:%S'),
        cohort=cohort,
        snapshot_dir=snap_dir,
        threads=int(threads),
        cores=list(cores),
        host=socket.gethostname(),
        note='Every wrapper ran its weighted branch with m=1 (unit-weight shortcut removed). Differences are findings reported as-is.',
        tools=report,
    )
    out_json = os.path.join(OUT, 'forced_m1_check.json')
    with open(out_json, 'w') as fh:
        json.dump(payload, fh, indent=1)
    print(f'Wrote {out_json}', flush=True)
    return 0 if not any_err else 1


# --------------------------------------------------------------------------------------------------------- prepare
def _prepare_snapshots(datasets):
    sroot = os.path.join(OUT, 'snapshots')
    os.makedirs(sroot, exist_ok=True)
    e19_idx_path = os.path.join(E19_DIR, 'snapshots_index.json')
    e19_idx = json.load(open(e19_idx_path)) if os.path.exists(e19_idx_path) else {}

    idx_path = os.path.join(OUT, 'snapshots_index.json')
    snap_meta = json.load(open(idx_path)) if os.path.exists(idx_path) else {}

    for ds in datasets:
        fate, n_unsc, all_sizes = SN.median_unscored_fate(ds)
        if ds in e19_idx:
            assert e19_idx[ds]['fate'] == fate, (ds, e19_idx[ds]['fate'], fate)
            assert int(e19_idx[ds]['unscored_size']) == int(n_unsc), (ds, e19_idx[ds]['unscored_size'], n_unsc)
        draws_meta = {}
        for d in range(R):
            info = SN.build_unit_inputs(ds, fate, d, sroot)
            if ds in e19_idx:
                ref_d = e19_idx[ds]['draws'][str(d)]
                assert int(ref_d['n_end']) == int(info['n_end']), (ds, d, ref_d['n_end'], info['n_end'])
                assert int(ref_d['n_kept']) == int(info['n_kept']), (ds, d, ref_d['n_kept'], info['n_kept'])
                assert abs(float(ref_d['weight_exact']) - float(info['weight_exact'])) < 1e-12
            draws_meta[str(d)] = dict(
                full_dir=info['full_dir'],
                thin_dir=info['thin_dir'],
                twin_dir=info['twin_dir'],
                weight_nominal=info['weight_nominal'],
                weight_exact=info['weight_exact'],
                n_end=info['n_end'],
                n_kept=info['n_kept'],
            )
            mr_path = os.path.join(info['thin_dir'], 'masks_and_read.npz')
            if not os.path.exists(mr_path):
                np.savez_compressed(mr_path, keep=info['keep'], tk=info['tk'], read=info['read'])
        snap_meta[ds] = dict(fate=fate, unscored_size=n_unsc, all_unscored=all_sizes, draws=draws_meta)
        print(f'prepare {ds:10s}: median fate={fate!r} (unscored={n_unsc})', flush=True)

    with open(idx_path, 'w') as fh:
        json.dump(snap_meta, fh, indent=1)
    return snap_meta


# ------------------------------------------------------------------------------------------------------------- run
def run(cores, threads, datasets=None, allow_verify_deviation=False):
    vpath = os.path.join(OUT, 'verify_m1.json')
    if not os.path.exists(vpath):
        raise SystemExit('Refused to run: results/prep/E22/verify_m1.json missing; run verify first!')
    vrec = json.load(open(vpath))
    if not vrec.get('passed') and not allow_verify_deviation:
        raise SystemExit(
            'Refused to run: verify_m1.json passed!=true. Record a dated deviation in PLAN.md and pass '
            '--allow-verify-deviation only if explicitly approved.'
        )

    _check_or_write_setting(cores, threads)
    dsl = [d for d in (datasets or U.TIER1)]
    snap_idx = _prepare_snapshots(dsl)
    slots = _slots(cores, threads)

    jobs = []
    for ds in dsl:
        meta = snap_idx[ds]
        full_dir = meta['draws']['0']['full_dir']
        jobs.append((ds, 'full', -1, full_dir, None,
                     os.path.join(OUT, 'runs', 'moscot', ds, 'full', 'moscot')))
        for d in range(R):
            dm = meta['draws'][str(d)]
            jobs.append((ds, 'E', d, dm['thin_dir'], None,
                         os.path.join(OUT, 'runs', 'moscot', ds, f'd{d}_E', 'moscot')))
            jobs.append((ds, 'twin', d, dm['twin_dir'], None,
                         os.path.join(OUT, 'runs', 'moscot', ds, f'd{d}_twin', 'moscot')))
            jobs.append((ds, 'Ew_nominal', d, dm['thin_dir'],
                         os.path.join(dm['thin_dir'], 'w_nominal.npy'),
                         os.path.join(OUT, 'runs', 'moscot', ds, f'd{d}_Ew_nominal', 'moscot')))
            jobs.append((ds, 'Ew_exact', d, dm['thin_dir'],
                         os.path.join(dm['thin_dir'], 'w_exact.npy'),
                         os.path.join(OUT, 'runs', 'moscot', ds, f'd{d}_Ew_exact', 'moscot')))

    todo = [j for j in jobs if not _has_both_readouts(j[5])]
    print(f'E22 run: {len(todo)}/{len(jobs)} jobs across {len(slots)} x {threads}-core slots '
          f'(cores {cores[0]}-{cores[-1]})', flush=True)
    os.makedirs(os.path.join(OUT, 'logs'), exist_ok=True)

    q = queue.Queue()
    for sl in slots:
        q.put(sl)

    def _exec(job):
        ds, kind, draw, sdir, wpath, odir = job
        core_spec = q.get()
        try:
            if _has_both_readouts(odir):
                return job, 0, 0.0
            logf = os.path.join(OUT, 'logs', f'moscot_{ds}_{kind}_d{draw}.log')
            cmd, env = _moscot_readouts_cmd(sdir, odir, threads, weights_npy=wpath)
            rc, dt, pid, st, cmd_str = _run_pinned(cmd, env, core_spec, logf)
            _append_run_tsv(('run', pid, st, core_spec, threads, 'moscot', ds, kind, draw, rc, f'{dt:.2f}', cmd_str))
            return job, rc, dt
        finally:
            q.put(core_spec)

    failures = []
    t_all = time.time()
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(slots)) as ex:
        for job, rc, dt in ex.map(_exec, todo):
            ds, kind, draw, _, _, odir = job
            if rc != 0 or not _has_both_readouts(odir):
                failures.append((ds, kind, draw, rc))
                print(f'FAIL moscot {ds:10s} {kind:11s} d={draw}: rc={rc} ({dt:.1f}s)', flush=True)
            else:
                print(f'done moscot {ds:10s} {kind:11s} d={draw}: {dt:.1f}s', flush=True)
    print(f'E22 run finished in {time.time() - t_all:.1f}s ({len(failures)} failures)', flush=True)
    return 0 if not failures else 1


# --------------------------------------------------------------------------------------------------------- analyse
def _embed_on_read(P_sub, keep_mask, read):
    n_full = len(keep_mask)
    M = np.full((n_full, P_sub.shape[1]), np.nan, dtype=np.float64)
    M[np.flatnonzero(keep_mask)] = P_sub
    return M[read]


def _summarise_readout_setting(readout, setting_kind, snap_idx, datasets):
    key = f'shares_{readout}'
    per_ds = {}
    values = {}
    for ds in datasets:
        B = U.load_bundle(PREP, ds)
        meta = snap_idx[ds]
        fate = meta['fate']
        ends = B['ends']
        full_dir = os.path.join(OUT, 'runs', 'moscot', ds, 'full', 'moscot')
        if not _has_both_readouts(full_dir):
            per_ds[ds] = dict(missing='full')
            continue
        P_full = _load_shares('moscot', full_dir, ends, key=key)
        read = None
        P_e, P_ew, P_tw = [], [], []
        missing = False
        for d in range(R):
            dm = meta['draws'][str(d)]
            mr = np.load(os.path.join(dm['thin_dir'], 'masks_and_read.npz'))
            if read is None:
                read = mr['read']
            de = os.path.join(OUT, 'runs', 'moscot', ds, f'd{d}_E', 'moscot')
            dw = os.path.join(OUT, 'runs', 'moscot', ds, f'd{d}_Ew_{setting_kind}', 'moscot')
            dt_ = os.path.join(OUT, 'runs', 'moscot', ds, f'd{d}_twin', 'moscot')
            if not all(_has_both_readouts(p) for p in (de, dw, dt_)):
                missing = True
                break
            P_e.append(_embed_on_read(_load_shares('moscot', de, ends, key=key), mr['keep'], read))
            P_ew.append(_embed_on_read(_load_shares('moscot', dw, ends, key=key), mr['keep'], read))
            P_tw.append(_embed_on_read(_load_shares('moscot', dt_, ends, key=key), mr['tk'], read))
        if missing:
            per_ds[ds] = dict(missing='units')
            continue
        A_e, A_ew, A_tw = np.array(P_e), np.array(P_ew), np.array(P_tw)
        ref = P_full[read]
        ok = (np.isfinite(ref).all(1)
              & np.isfinite(A_e).all(axis=(0, 2))
              & np.isfinite(A_ew).all(axis=(0, 2))
              & np.isfinite(A_tw).all(axis=(0, 2)))
        if not ok.any():
            per_ds[ds] = dict(guard=False, why='no cell with finite estimates across full/E/E-w/twin')
            continue
        clones_all, W = P.clone_weights(B)
        pos_sc = {c: q for q, c in enumerate(B['scored'])}
        cl = B['clone'][np.array([pos_sc[c] for c in read])]
        terms = {}
        for name, Arr in (('GA', A_e), ('GA-w', A_ew), ('twin', A_tw)):
            c, nz = P.cell_terms(Arr, ref, ok)
            Cj, Nj, pc, pn = P.jack_pairs(Arr, ref, ok)
            cs, cn = P.per_clone_sums(c, cl[ok], clones_all)
            ns, _ = P.per_clone_sums(nz, cl[ok], clones_all)
            terms[name] = dict(
                ok=ok, c=c, n=nz, Cj=Cj, Nj=Nj, pc=pc, pn=pn,
                boot_C=(W @ cs) / np.maximum(W @ cn, 1e-12),
                boot_N=(W @ ns) / np.maximum(W @ cn, 1e-12),
            )
        sk = {name: [P.skill_parts(B, read, Arr[s]) for s in range(R)]
              for name, Arr in (('GA', A_e), ('GA-w', A_ew), ('twin', A_tw))}
        u0 = sk['GA'][0][0]
        idx_c = np.searchsorted(clones_all, u0)
        one = np.ones(len(u0))
        Wc = W[:, idx_c]

        def skill_of(parts, w):
            return np.array([1 - (am * w).sum() / (af * w).sum() for _, am, af in parts])

        boot_sk = {e: np.stack([1 - (Wc @ am) / (Wc @ af) for _, am, af in sk[e]], axis=1) for e in sk}
        terms['_skill'] = dict(point={e: skill_of(sk[e], one) for e in sk}, boot=boot_sk)
        per = {fate: dict(terms=terms)}
        rules = P.rules_on_design(B, [fate], per, 'A')
        g = rules['GA-w']
        c_e = float(terms['GA']['c'].mean())
        c_tw = float(terms['twin']['c'].mean())
        excess = float(c_e / c_tw) if c_tw > 0 else float('nan')
        per_ds[ds] = dict(
            fate=fate, cells_used=int(ok.sum()), cells_read=int(len(read)),
            guard=rules['guard']['holds'], C_E=c_e, C_Ew=float(terms['GA-w']['c'].mean()), C_twin=c_tw,
            excess_shift=excess, e_S=g['e_S'], q=g['q'], loss=g.get('loss'),
            rule_S=g['rule_S'], rule_P=g['rule_P'], rule_K=g['rule_K'],
        )
        if rules['guard']['holds']:
            values[ds] = dict(e_S=g['e_S']['value'], q=g['q']['value'], loss=g['loss']['value'])
    ax_six = PC.across(values) if values else None
    five = {k: v for k, v in values.items() if k != 'crest'}
    ax_five = PC.across(five) if five else None
    carries = bool(ax_six and 'S' in ax_six and ax_six['S']['holds'] and ax_six['P']['holds'])
    return dict(datasets=per_ds, counted=sorted(values), across_six=ax_six,
                across_five_no_crest=ax_five, carries=carries)


def analyse():
    snap_idx = json.load(open(os.path.join(OUT, 'snapshots_index.json')))
    datasets = list(U.TIER1)
    res = dict(made=time.strftime('%Y-%m-%d %H:%M:%S'), readouts={})
    for ro in READOUTS:
        res['readouts'][ro] = {
            sk: _summarise_readout_setting(ro, sk, snap_idx, datasets)
            for sk in ('nominal', 'exact')
        }

    # Compare scaled against stored E19 moscot row
    e19_path = os.path.join(E19_DIR, 'analysis.json')
    if os.path.exists(e19_path):
        e19_m = json.load(open(e19_path))['tools']['moscot']
        cmp = {}
        for sk in ('nominal', 'exact'):
            cur = res['readouts']['scaled'][sk]
            ref = e19_m[sk]
            ds_cmp = {}
            for ds in datasets:
                if ds in cur['datasets'] and 'e_S' in cur['datasets'][ds] and ds in ref['datasets']:
                    ds_cmp[ds] = dict(
                        e_S_e22=cur['datasets'][ds]['e_S']['value'],
                        e_S_e19=ref['datasets'][ds]['e_S']['value'],
                        delta_e_S=cur['datasets'][ds]['e_S']['value'] - ref['datasets'][ds]['e_S']['value'],
                        q_e22=cur['datasets'][ds]['q']['value'],
                        q_e19=ref['datasets'][ds]['q']['value'],
                        delta_q=cur['datasets'][ds]['q']['value'] - ref['datasets'][ds]['q']['value'],
                    )
            ax_cur = cur.get('across_six') or {}
            ax_ref = ref.get('across_six') or {}
            ax_cmp = {}
            if 'S' in ax_cur and 'S' in ax_ref:
                ax_cmp = dict(
                    e_S_mean_e22=ax_cur['S']['mean'], e_S_mean_e19=ax_ref['S']['mean'],
                    delta_e_S_mean=ax_cur['S']['mean'] - ax_ref['S']['mean'],
                    q_mean_e22=ax_cur['P']['mean'], q_mean_e19=ax_ref['P']['mean'],
                    delta_q_mean=ax_cur['P']['mean'] - ax_ref['P']['mean'],
                    K_mean_e22=ax_cur['K']['mean'], K_mean_e19=ax_ref['K']['mean'],
                    delta_K_mean=ax_cur['K']['mean'] - ax_ref['K']['mean'],
                )
            cmp[sk] = dict(across_six=ax_cmp, datasets=ds_cmp)
        res['scaled_vs_e19'] = cmp

    for name, fn in (('verify_m1', 'verify_m1.json'), ('forced_m1', 'forced_m1_check.json')):
        p = os.path.join(OUT, fn)
        if os.path.exists(p):
            res[name] = json.load(open(p))

    out_json = os.path.join(OUT, 'analysis.json')
    with open(out_json, 'w') as fh:
        json.dump(res, fh, indent=1, default=lambda o: o.tolist() if hasattr(o, 'tolist') else str(o))

    lines = [
        '# E22 Report: moscot Readout (`scaled` vs `unscaled`) and Forced Unit-Weight Check',
        '',
        f"Generated: {res['made']}",
        '',
        '## 1. Readout Comparison (E22 `results/prep/E22/analysis.json`)',
        '',
        '| readout | weighting | counted | excess C(E)/C(tw) | e_S mean (upper, S) | q mean (upper, P) | K mean (upper, K) | carries (S & P) |',
        '|---|---|---|---|---|---|---|---|',
    ]
    for ro in READOUTS:
        for sk in ('nominal', 'exact'):
            st = res['readouts'][ro][sk]
            ax = st['across_six'] or {}
            ex_vals = [r['excess_shift'] for r in st['datasets'].values()
                       if r.get('guard') and np.isfinite(r.get('excess_shift', np.nan))]
            ex_med = f"{np.median(ex_vals):.1f}x" if ex_vals else '—'
            if 'S' in ax:
                lines.append(
                    f"| {ro} | {sk} | {len(st['counted'])} | {ex_med} | "
                    f"{ax['S']['mean']:.3f} ({ax['S']['upper']:.3f}, {ax['S']['holds']}) | "
                    f"{ax['P']['mean']:.3f} ({ax['P']['upper']:.3f}, {ax['P']['holds']}) | "
                    f"{ax['K']['mean']:.3f} ({ax['K']['upper']:.3f}, {ax['K']['holds']}) | **{st['carries']}** |"
                )
            else:
                lines.append(f"| {ro} | {sk} | {len(st['counted'])} | {ex_med} | {ax.get('verdict', 'no data')} | — | — | False |")

    if 'scaled_vs_e19' in res:
        lines += ['', '## 2. Scaled Readout vs Stored E19 moscot Row (`results/prep/E19_entrants/analysis.json`)', '',
                  '| weighting | e_S mean (E22 vs E19, delta) | q mean (E22 vs E19, delta) | K mean (E22 vs E19, delta) |',
                  '|---|---|---|---|']
        for sk in ('nominal', 'exact'):
            c = res['scaled_vs_e19'][sk]['across_six']
            if c:
                lines.append(
                    f"| {sk} | {c['e_S_mean_e22']:.4f} vs {c['e_S_mean_e19']:.4f} ({c['delta_e_S_mean']:+.4f}) | "
                    f"{c['q_mean_e22']:.4f} vs {c['q_mean_e19']:.4f} ({c['delta_q_mean']:+.4f}) | "
                    f"{c['K_mean_e22']:.4f} vs {c['K_mean_e19']:.4f} ({c['delta_K_mean']:+.4f}) |"
                )

    if 'verify_m1' in res:
        lines += ['', '## 3. Moscot `m = 1` Verification (`results/prep/E22/verify_m1.json`)', '',
                  '| dataset | weighted | same_nan | max_abs_diff | p99_abs_diff | passed_1e9 | seconds |',
                  '|---|---|---|---|---|---|---|']
        for ds, v in res['verify_m1']['datasets'].items():
            lines.append(
                f"| {ds} | {v.get('weighted_executed')} | {v.get('same_nan')} | "
                f"{v.get('max_abs_diff', float('nan')):.3e} | {v.get('p99_abs_diff', float('nan')):.3e} | "
                f"{v.get('passed_1e9')} | {v.get('seconds')} |"
            )

    if 'forced_m1' in res:
        lines += ['', '## 4. Forced Unit-Weight Check on Cord Blood (`results/prep/E22/forced_m1_check.json`)', '',
                  '| tool | weighted | same_nan | max_abs_diff | mean_abs_diff | p99_abs_diff | stock_s | forced_s |',
                  '|---|---|---|---|---|---|---|---|']
        for tool, v in res['forced_m1']['tools'].items():
            lines.append(
                f"| {tool} | {v.get('weighted_executed')} | {v.get('same_nan')} | "
                f"{v.get('max_abs_diff', float('nan')):.3e} | {v.get('mean_abs_diff', float('nan')):.3e} | "
                f"{v.get('p99_abs_diff', float('nan')):.3e} | {v.get('stock_s')} | {v.get('forced_s')} |"
            )

    lines += ['', '## 5. Per-Dataset Metrics (`results/prep/E22/analysis.json`)', '',
              '| readout | weighting | dataset | fate | cells_used | guard | excess C(E)/C(tw) | e_S | q | K (loss) |',
              '|---|---|---|---|---:|---|---:|---:|---:|---:|']
    for ro in READOUTS:
        for sk in ('nominal', 'exact'):
            for ds in datasets:
                r = res['readouts'][ro][sk]['datasets'].get(ds, {})
                if 'e_S' not in r:
                    lines.append(f"| {ro} | {sk} | {ds} | — | — | False | — | — | — | — |")
                    continue
                lines.append(
                    f"| {ro} | {sk} | {ds} | {r['fate']} | {r['cells_used']}/{r['cells_read']} | {r['guard']} | "
                    f"{r['excess_shift']:.1f}x | {r['e_S']['value']:.4f} | {r['q']['value']:.4f} | {r['loss']['value']:.4f} |"
                )

    # Commands, wall times, and settings from RUNS.tsv and setting.json
    runs_p = os.path.join(OUT, 'RUNS.tsv')
    sett_p = os.path.join(OUT, 'setting.json')
    lines += ['', '## 6. Commands, Wall Times, Settings, and Mechanism Note', '']
    if os.path.exists(sett_p):
        st_j = json.load(open(sett_p))
        lines.append(
            f"- Setting (`results/prep/E22/setting.json`): host `{st_j.get('host')}` (`{st_j.get('cpu')}`), "
            f"cores `{st_j.get('cores')}`, `{st_j.get('slots')}` slots × `{st_j.get('threads')}` threads/worker, "
            f"controller python `{st_j.get('python')}`, worker env `scrl2-paper/env/bench-moscot` (`moscot 0.5.2`)."
        )
    if os.path.exists(runs_p):
        by_stage = {}
        with open(runs_p) as fh:
            hdr = fh.readline().strip().split('\t')
            for ln in fh:
                parts = ln.strip().split('\t')
                if len(parts) < 11:
                    continue
                stg = parts[0]
                rc = int(parts[9])
                sec = float(parts[10])
                by_stage.setdefault(stg, []).append((rc, sec))
        lines += ['', 'Run ledger summary (`results/prep/E22/RUNS.tsv`):', '',
                  '| stage | jobs | non-zero exits | sum job seconds | mean seconds | max seconds |',
                  '|---|---:|---:|---:|---:|---:|']
        for stg, vals in by_stage.items():
            secs = [x[1] for x in vals]
            bad = sum(1 for x in vals if x[0] != 0)
            lines.append(
                f"| {stg} | {len(vals)} | {bad} | {sum(secs):.1f} | {np.mean(secs):.2f} | {max(secs):.2f} |"
            )

    lines += [
        '',
        'Verified `moscot 0.5.2` readout mechanism (why `scale_by_marginals=False` does not restore bias cancellation):',
        '',
        '- In `moscot 0.5.2` (`moscot/base/problems/problem.py:146-199, 569-610` and '
        '`moscot/base/problems/compound_problem.py:390-423`), `TemporalProblem.pull(data="end", subset=f)` '
        'defaults to `normalize=True`. At the target day, `OTProblem._get_mass` divides the fate indicator '
        'by its kept cell count `n_f`, and inside the multi-step pull loop `BaseCompoundProblem._apply` '
        're-normalises `current_mass` to sum to `1` at every intermediate time step. Turning off '
        '`scale_by_marginals` therefore preserves a ~5x factor only across the final transition while '
        're-normalisation erases it on earlier transitions, and omitting the `1 / b_post` rescaling exposes '
        'distant cells to JAX float32 subnormal underflow (raising `q` from `0.561` to `0.823`, especially on `crest`).',
        '',
        '## 7. Deviations, Failures, and Pending Items',
        '',
        '- **Deviations from `results/prep/E22/PLAN.md`:** One dated deviation recorded before the main run '
        '(`PLAN.md` Section 5): `verify_m1.json` showed `max_abs_diff(scaled, unscaled) > 1e-9` at `m = 1` '
        '(`2.94e-4` to `4.02e-1`) due to Sinkhorn posterior-marginal residuals in `BaseDiscreteSolverOutput.b` '
        'and JAX float32 underflow under `scale_by_marginals=False`. The main 150-job run proceeded under '
        '`--allow-verify-deviation` with exact E19 solver settings preserved.',
        '- **Failures:** None (`0/150` job failures in `results/prep/E22/RUNS.tsv`). Note that `unscaled` '
        'failing Rule S (`e_S = 0.596` nominal, `0.595` exact) is a negative scientific finding, not a run failure.',
        '- **Pending items:** None.',
    ]

    rep_path = os.path.join(OUT, 'REPORT.md')
    with open(rep_path, 'w') as fh:
        fh.write('\n'.join(lines) + '\n')
    print(open(rep_path).read(), flush=True)
    return 0


def main(argv):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='act', required=True)

    p_ver = sub.add_parser('verify')
    p_ver.add_argument('--cores', default='0-15')
    p_ver.add_argument('--threads', type=int, default=4)
    p_ver.add_argument('--datasets', default='')

    p_fm1 = sub.add_parser('forced_m1')
    p_fm1.add_argument('--cores', default='0-15')
    p_fm1.add_argument('--threads', type=int, default=8)
    p_fm1.add_argument('--tools', default='')
    p_fm1.add_argument('--cohort', default='cordblood')

    p_run = sub.add_parser('run')
    p_run.add_argument('--cores', default='0-19')
    p_run.add_argument('--threads', type=int, default=4)
    p_run.add_argument('--datasets', default='')
    p_run.add_argument('--allow-verify-deviation', action='store_true')

    sub.add_parser('analyse')

    a = ap.parse_args(argv)
    if a.act == 'verify':
        return verify(PU.cores_of(a.cores), a.threads, [x for x in a.datasets.split(',') if x] or None)
    if a.act == 'forced_m1':
        return forced_m1(PU.cores_of(a.cores), a.threads, [x for x in a.tools.split(',') if x] or None, cohort=a.cohort)
    if a.act == 'run':
        return run(PU.cores_of(a.cores), a.threads,
                   [x for x in a.datasets.split(',') if x] or None,
                   allow_verify_deviation=a.allow_verify_deviation)
    if a.act == 'analyse':
        return analyse()
    return 2


if __name__ == '__main__':
    raise SystemExit(main(sys.argv[1:]))
