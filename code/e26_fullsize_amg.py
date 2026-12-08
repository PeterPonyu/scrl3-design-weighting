"""E26: E24 with the absorption solved by AMG-preconditioned CG (code/jumplib_amg.py) instead of SuperLU.

Scoped copy of code/e24_fullsize_large.py implementing results/prep/E26/PLAN.md. The only changes: output root
results/prep/E26; the three absorption solves call jumplib_amg.solve; verify() accepts differences up to
VERIFY_TOL against prep_units.estimates instead of 0.0; E24's snapshots are searched read-only so they are not
rebuilt; the verify child flag is E26_VERIFY_CHILD. Everything else, the analysis included, is E24's.
"""
# ---- E24 docstring, kept for reference ----
"""E24 (B5 Part 2): Full-size snapshots for invivo (182,173 cells) and ctm_iep (226,614 cells).

Scoped copy of frozen code/e18_fullsize.py implementing results/prep/E24/PLAN.md:
  verify    Confirm timed GA estimator matches prep_units.estimates bit-for-bit on a 12k unit.
  prepare   Build/validate true-size snapshots via inputs.py, assemble bundles, extract full_pcs.npy,
            and compute 1-thread full.npz sequentially with RSS watchdog.
  time-nn   Time prep_units.neighbours_exact alone once at 12,000 cells and once at full size.
  probe     Measure 1-thread wall/nn/solve/pca seconds and VmHWM peak RSS on draw 0, first fate.
  run       Run F=0.2, R=6 units under separate nominal/ and exact/ settings with memory-aware W_d,
            recording nn_seconds, solve_seconds, pca_seconds, wall seconds, and peak RSS per unit.
  analyse   Evaluate common-fate projected+renormalised primary reading and all-fate secondary reading,
            and pool qualifying E24 datasets with E18's four datasets beside E18's four-dataset reading.
"""
import argparse
import fcntl
import gc
import glob
import json
import os
import resource
import signal
import socket
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..'))
PREP = os.path.join(ROOT, 'results', 'prep')
OUT = os.path.join(PREP, 'E26')
E24_SNAPSHOTS = os.path.join(PREP, 'E24', 'snapshots')    # read-only
VERIFY_TOL = 1e-9
E18_ANALYSIS = os.path.join(PREP, 'E18', 'analysis.json')
SETTINGS = ('nominal', 'exact')
LARGE_DATASETS = ('invivo', 'ctm_iep')
ID = {'invivo': 'C1', 'cytokine': 'C2', 'ctm_lsk': 'C3', 'ctm_iep': 'C4', 'crest': 'C5', 'cordblood': 'C8'}
R = 6
F = 0.2

# Allow sibling scrl2-paper (or SCRL2_HARNESS) to resolve benchmark modules without editing frozen files
_HARNESS_DEFAULT = os.environ.get('SCRL2_HARNESS', '') or os.path.abspath(os.path.join(ROOT, '..', 'scrl2-paper'))
if os.path.isdir(_HARNESS_DEFAULT):
    for _sub in ('benchmark', os.path.join('benchmark', 'stageb'), os.path.join('analysis', 'matrix')):
        _p = os.path.join(_HARNESS_DEFAULT, _sub)
        if os.path.isdir(_p) and _p not in sys.path:
            sys.path.append(_p)

sys.path.insert(0, HERE)
import e16_exact_weights as E16  # noqa: E402
import jumplib as J  # noqa: E402
import jumplib_amg as JA  # noqa: E402
import parallel_units as PU  # noqa: E402
import prep_units as U  # noqa: E402
import protocol_adapter as PA  # noqa: E402
import protocol_b as P  # noqa: E402
import protocol_confirm as PC  # noqa: E402
import test_b as TB  # noqa: E402

if os.path.isdir(_HARNESS_DEFAULT):
    PA.HARNESS = _HARNESS_DEFAULT


def say(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {text}"
    print(line, flush=True)
    with open(path, 'a') as fh:
        fh.write(line + '\n')


def _child_env():
    env = PU.contract_env(1)
    env['CUDA_VISIBLE_DEVICES'] = ''
    return env


def _add_bench_paths():
    for p in (os.path.join(PA.HARNESS, 'benchmark'),
              os.path.join(PA.HARNESS, 'benchmark', 'gate1b'),
              os.path.join(PA.HARNESS, 'benchmark', 'confirm'),
              os.path.join(PA.HARNESS, 'benchmark', 'stageb', 'data')):
        if os.path.isdir(p) and p not in sys.path:
            sys.path.insert(0, p)
    raw = os.environ.get('SCRL_RAW_DATA', '')
    if raw and os.path.isdir(raw):
        import structure_check as SCH  # noqa: E402
        import meta as META  # noqa: E402
        import inputs as INP  # noqa: E402
        SCH.DATA = raw
        META.DATA = raw
        INP.DATA = raw


def _peak_rss_gib(pid=None):
    path = f'/proc/{pid}/status' if pid is not None else '/proc/self/status'
    try:
        with open(path) as fh:
            for ln in fh:
                if ln.startswith('VmHWM:'):
                    kb = int(ln.split()[1])
                    return kb / (1024.0 * 1024.0)
    except OSError:
        pass
    if pid is None:
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0)
    return 0.0


def _current_rss_gib(pid):
    try:
        with open(f'/proc/{pid}/status') as fh:
            for ln in fh:
                if ln.startswith('VmRSS:'):
                    return int(ln.split()[1]) / (1024.0 * 1024.0)
    except OSError:
        pass
    return 0.0


def _run_with_rss_watchdog(cmd, env, max_gib, poll_s=1.0):
    """Run a single child subprocess while polling its VmRSS/VmHWM against max_gib.

    Returns (returncode, peak_rss_gib, exceeded_cap).
    """
    proc = subprocess.Popen(cmd, env=env)
    peak = 0.0
    exceeded = False
    while proc.poll() is None:
        cur = _current_rss_gib(proc.pid)
        hwm = _peak_rss_gib(proc.pid)
        peak = max(peak, cur, hwm)
        if max_gib and max(cur, hwm) > max_gib:
            exceeded = True
            try:
                os.kill(proc.pid, signal.SIGKILL)
            except OSError:
                pass
            break
        time.sleep(poll_s)
    rc = proc.wait()
    return rc, round(peak, 3), exceeded


def _find_or_build_snapshot(ds, allow_build=True):
    """Find an existing true-size snapshot or build it via inputs.py."""
    _add_bench_paths()
    import meta as META  # noqa: E402
    import inputs as INP  # noqa: E402

    code = ID[ds]
    try:
        m = META.READERS[ds]()
    except FileNotFoundError as exc:
        return None, f'PENDING: missing raw data ({exc})'
    n_full = int(m['cells'])
    search_roots = [
        os.path.join(PA.HARNESS, 'results', 'benchmark', 'beside', 'truesize', 'inputs'),
        os.path.join(PA.HARNESS, 'results', 'benchmark', 'confirm', 'inputs'),
        E24_SNAPSHOTS,
        os.path.join(OUT, 'snapshots'),
    ]
    candidates = []
    for root in search_roots:
        if os.path.isdir(root):
            candidates.extend(sorted(glob.glob(os.path.join(root, f'{code}_*'))))
    candidates.append(os.path.join(OUT, 'snapshots', f'{code}_{n_full}'))
    for cand in candidates:
        man_p = os.path.join(cand, 'manifest.json')
        obs_p = os.path.join(cand, 'obs.csv')
        pca_p = os.path.join(cand, 'pca50.npy')
        if os.path.exists(man_p) and os.path.exists(obs_p) and os.path.exists(pca_p):
            man = json.load(open(man_p))
            if (man.get('dataset') == ds and int(man.get('cells', -1)) == n_full
                    and int(man.get('limit', -1)) >= n_full):
                return cand, None
    if not allow_build:
        return None, f'PENDING: full-size snapshot for {ds} ({n_full} cells) not found'
    dest = os.path.join(OUT, 'snapshots', f'{code}_{n_full}')
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    INP.build(ds, n_full, dest)
    return dest, None


def _assemble_full_bundle(ds, snap_dir):
    """Assemble and validate full-size bundle via protocol_adapter, asserting reserved-clone exclusion."""
    _add_bench_paths()
    import score as SC  # noqa: E402

    inp = PA.read_inputs(snap_dir)
    man = inp['man']
    assert man.get('dataset') == ds and int(man['cells']) <= int(man['limit']), (ds, man.get('cells'), man.get('limit'))
    absent = [c for c in PA.OBS_COLUMNS if c not in inp['obs']]
    assert not absent, f'{snap_dir}: missing obs columns {absent}'
    obs = inp['obs']
    scored_b = obs['scored'].astype(str).isin(['True', 'true']).to_numpy()
    aside_b = obs['set_aside'].astype(str).isin(['True', 'true']).to_numpy()
    if (scored_b & aside_b).any():
        raise AssertionError(f'{ds}: RESERVED CLONE BREACH in {snap_dir}: scored & set_aside non-empty!')
    PA.check_expression(snap_dir, inp['X'], man)
    code = ID[ds]
    t = SC.truth(code, SC.PRIMARY, inputs=snap_dir)
    B = PA.assemble(ds, inp, t, population=PA.POPULATION.get(ds), b_groups=PA.B_GROUPS.get(ds),
                    c_groups=PA.C_GROUPS.get(ds))
    B['is_start'] = obs['is_start'].astype(str).str.lower().isin(('1', 'true')).to_numpy()
    B['day'] = obs['day'].astype(str).to_numpy() if 'day' in obs else np.full(B['n'], '')
    B['full_cell'] = obs['full_cell'].to_numpy().astype(np.int64)
    # Cross-check against 12,000-cell bundle on biological cell identity, clones, and common-fate truth counts
    B12 = U.load_bundle(PREP, ds)
    common = [e for e in B12['ends'] if e in B['ends']]
    if len(common) != len(B12['ends']):
        raise AssertionError(f'{ds}: 12k fates {B12["ends"]} not subset of full fates {B["ends"]}')
    if len(B['scored']) != len(B12['scored']) or not np.array_equal(B['clone'], B12['clone']):
        raise AssertionError(f'{ds}: full-size scored cells/clones differ from 12k bundle!')
    idx_f = [B['ends'].index(e) for e in common]
    if not np.array_equal(B['counts'][:, idx_f], B12['counts']):
        raise AssertionError(f'{ds}: common-fate truth counts differ from 12k bundle!')
    return B


def bundle_dir(ds):
    return os.path.join(OUT, 'bundles', ds)


def load_full_bundle(ds):
    """Load cached lightweight full-size bundle from E26/bundles/<ds>/bundle.pkl (preserving CSR X)."""
    import pickle
    with open(os.path.join(bundle_dir(ds), 'bundle.pkl'), 'rb') as fh:
        return pickle.load(fh)


def _save_full_bundle(ds, B, snap_dir):
    import pickle
    bd = bundle_dir(ds)
    os.makedirs(bd, exist_ok=True)
    p = os.path.join(bd, 'bundle.pkl')
    with open(p + '.partial', 'wb') as fh:
        pickle.dump(B, fh, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(p + '.partial', p)
    n_end = int((B['end_of'] >= 0).sum())
    meta = dict(
        name=B['name'], kind=B['kind'], n=int(B['n']), ends=list(B['ends']),
        n_end_cells=n_end, n_non_end_cells=int(B['n'] - n_end),
        snapshot=snap_dir, scored_cells=int(len(B['scored'])),
        scored_clones=int(len(np.unique(B['clone']))),
    )
    with open(os.path.join(bd, 'meta.json'), 'w') as fh:
        json.dump(meta, fh, indent=1)
    return meta


def _prep_full_child(ds):
    """Compute 1-thread full-size PCA (saved to full_pcs.npy first), exact k-NN, and GA solve."""
    t_all = time.perf_counter()
    B = load_full_bundle(ds)
    bd = bundle_dir(ds)
    pcs_path = os.path.join(bd, 'full_pcs.npy')
    full_path = os.path.join(bd, 'full.npz')

    t0 = time.perf_counter()
    pcs = P.pcs(B, np.arange(B['n']), np.ones(B['n'], int), 'fixed')
    pca_s = time.perf_counter() - t0
    np.save(pcs_path + '.partial.npy', pcs.astype(np.float32))
    os.replace(pcs_path + '.partial.npy', pcs_path)

    t0 = time.perf_counter()
    Dm, _ = U.neighbours_exact(pcs)
    nn_s = time.perf_counter() - t0

    W = J.sym_binary(Dm)
    del Dm
    gc.collect()

    t0 = time.perf_counter()
    sol = JA.solve(W, B['end_of'], len(B['ends']))
    n_transient = int(len(sol.idx))
    P_ga = sol.H
    del sol, W
    gc.collect()
    solve_s = time.perf_counter() - t0

    np.savez_compressed(full_path + '.partial.npz', pcs=pcs.astype(np.float32), GA=P_ga)
    os.replace(full_path + '.partial.npz', full_path)
    dt = time.perf_counter() - t_all
    rec = dict(
        ds=ds, n=int(B['n']), ends=list(B['ends']), n_transient=n_transient,
        pca_seconds=round(pca_s, 3), nn_seconds=round(nn_s, 3),
        solve_seconds=round(solve_s, 3), seconds=round(dt, 3),
        peak_rss_gib=round(_peak_rss_gib(), 3),
    )
    with open(os.path.join(bd, 'full_receipt.json'), 'w') as fh:
        json.dump(rec, fh, indent=1)
    print(json.dumps(rec, indent=1), flush=True)
    return 0


def _prep_snap_child(ds, out_json):
    t0 = time.perf_counter()
    snap_dir, err = _find_or_build_snapshot(ds, allow_build=True)
    if err:
        rec = dict(status='PENDING', reason=err)
    else:
        B = _assemble_full_bundle(ds, snap_dir)
        meta = _save_full_bundle(ds, B, snap_dir)
        rec = dict(
            status='READY', snapshot=snap_dir, cells=meta['n'], ends=meta['ends'],
            n_end_cells=meta['n_end_cells'], n_non_end_cells=meta['n_non_end_cells'],
            scored_cells=meta['scored_cells'], scored_clones=meta['scored_clones'],
            prepare_seconds=round(time.perf_counter() - t0, 2),
            peak_rss_gib=round(_peak_rss_gib(), 3),
        )
    with open(out_json, 'w') as fh:
        json.dump(rec, fh, indent=1)
    print(f'prep-snap {ds}: {rec.get("status")} ({rec.get("prepare_seconds", 0)}s, rss {rec.get("peak_rss_gib", 0)} GiB)', flush=True)
    return 0


def _time_nn_child(ds, scale, out_json):
    """Time prep_units.neighbours_exact alone in a clean 1-thread process."""
    if scale == '12k':
        pcs = np.load(os.path.join(PREP, ds, 'full.npz'))['pcs']
    elif scale == 'full':
        pcs_npy = os.path.join(bundle_dir(ds), 'full_pcs.npy')
        if os.path.exists(pcs_npy):
            pcs = np.load(pcs_npy)
        else:
            B = load_full_bundle(ds)
            pcs = P.pcs(B, np.arange(B['n']), np.ones(B['n'], int), 'fixed').astype(np.float32)
            np.save(pcs_npy + '.partial.npy', pcs)
            os.replace(pcs_npy + '.partial.npy', pcs_npy)
    else:
        raise ValueError(scale)
    n_cells, n_pcs = int(pcs.shape[0]), int(pcs.shape[1])
    t0 = time.perf_counter()
    Dm, _ = U.neighbours_exact(pcs)
    nn_s = time.perf_counter() - t0
    nnz = int(Dm.nnz)
    del Dm
    gc.collect()
    rec = dict(
        ds=ds, scale=scale, n_cells=n_cells, n_pcs=n_pcs, nnz=nnz,
        nn_seconds=round(nn_s, 3), peak_rss_gib=round(_peak_rss_gib(), 3),
        host=socket.gethostname(),
    )
    with open(out_json, 'w') as fh:
        json.dump(rec, fh, indent=1)
    print(f'time-nn {ds} ({scale}, N={n_cells}): {nn_s:.3f}s (rss {rec["peak_rss_gib"]:.3f} GiB)', flush=True)
    return 0


def time_nn(datasets, core):
    os.makedirs(os.path.join(OUT, 'logs', 'time_nn'), exist_ok=True)
    env = _child_env()
    out = {}
    for ds in datasets:
        per = {}
        for scale in ('12k', 'full'):
            oj = os.path.join(OUT, 'logs', 'time_nn', f'{ds}_{scale}.json')
            subprocess.run(
                ['taskset', '-c', str(core), sys.executable, '-I', '-B',
                 os.path.abspath(__file__), 'time-nn-child', ds, scale, oj],
                env=env, check=True)
            per[scale] = json.load(open(oj))
        ratio = per['full']['nn_seconds'] / max(per['12k']['nn_seconds'], 1e-9)
        per['full_over_12k_nn_ratio'] = round(ratio, 2)
        out[ds] = per
    with open(os.path.join(OUT, 'nn_timing.json'), 'w') as fh:
        json.dump(out, fh, indent=1)
    return 0


def prepare(datasets, cores, max_gib):
    os.makedirs(os.path.join(OUT, 'logs', 'prepare'), exist_ok=True)
    log = os.path.join(OUT, 'prepare.log')
    env = _child_env()

    # Build snapshots in parallel (1 core per dataset) under 1-thread contract
    snap_procs = []
    for i, ds in enumerate(datasets):
        oj = os.path.join(OUT, 'logs', 'prepare', f'snap_{ds}.json')
        c = cores[i % len(cores)]
        say(log, f'starting snapshot build/validate for {ds} on core {c}')
        p = subprocess.Popen(
            ['taskset', '-c', str(c), sys.executable, '-I', '-B',
             os.path.abspath(__file__), 'prep-snap-child', ds, oj],
            env=env)
        snap_procs.append((ds, oj, p))
    snap_map = {}
    ready_snap = []
    for ds, oj, p in snap_procs:
        rc = p.wait()
        if rc != 0:
            raise SystemExit(f'prep-snap-child failed for {ds} (rc={rc})')
        snap_map[ds] = json.load(open(oj))
        if snap_map[ds].get('status') == 'READY':
            ready_snap.append(ds)
        say(log, f"{ds}: {snap_map[ds].get('status')} cells={snap_map[ds].get('cells')} "
                 f"non_end={snap_map[ds].get('n_non_end_cells')} ({snap_map[ds].get('prepare_seconds', 0)}s)")

    # Compute 1-thread full.npz SEQUENTIALLY with RSS watchdog (to protect against huge splu fill-in)
    ready_full = []
    for ds in ready_snap:
        fp = os.path.join(bundle_dir(ds), 'full.npz')
        if os.path.exists(fp):
            ready_full.append(ds)
            continue
        say(log, f'running prep-full for {ds} on core {cores[0]} (cap {max_gib:.1f} GiB)')
        rc, peak, exceeded = _run_with_rss_watchdog(
            ['taskset', '-c', str(cores[0]), sys.executable, '-I', '-B',
             os.path.abspath(__file__), 'prep-full', ds],
            env=env, max_gib=max_gib, poll_s=1.0)
        if exceeded or rc != 0:
            reason = (f'PENDING: prep-full exceeded memory cap ({peak:.2f} GiB > {max_gib:.1f} GiB)'
                      if exceeded else f'PENDING: prep-full exited rc={rc} (peak {peak:.2f} GiB)')
            snap_map[ds]['status'] = 'PENDING'
            snap_map[ds]['reason'] = reason
            snap_map[ds]['full_peak_rss_gib'] = peak
            say(log, f'{ds}: {reason}')
            continue
        rec = json.load(open(os.path.join(bundle_dir(ds), 'full_receipt.json')))
        snap_map[ds]['full_receipt'] = rec
        ready_full.append(ds)
        say(log, f"{ds}: full.npz ready (pca={rec['pca_seconds']}s, nn={rec['nn_seconds']}s, "
                 f"solve={rec['solve_seconds']}s, peak_rss={rec['peak_rss_gib']} GiB, transient={rec['n_transient']})")

    with open(os.path.join(OUT, 'snapshots.json'), 'w') as fh:
        json.dump(snap_map, fh, indent=1)

    for s in SETTINGS:
        sd = os.path.join(OUT, s)
        os.makedirs(sd, exist_ok=True)
        diff = PU.check_setting(sd, 1)
        if diff:
            raise SystemExit(f'{s} setting mismatch: {diff}')
        for ds in ready_full:
            dst = os.path.join(sd, ds, 'units', 'full.npz')
            if not os.path.exists(dst):
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                ga = np.load(os.path.join(bundle_dir(ds), 'full.npz'))['GA']
                np.savez_compressed(dst, GA=ga)

    # Always time exact neighbour search alone at 12k vs full size for all datasets with snapshots
    if ready_snap:
        say(log, f'timing exact neighbour search alone (12k vs full) for {ready_snap} on core {cores[0]}')
        time_nn(ready_snap, cores[0])

    say(log, f'prepare done: ready_snap={ready_snap}, ready_full={ready_full}')
    return 0


# --------------------------------------------------------------------------------------------------------- units
def unit_paths(setting, ds, fate, draw):
    base = os.path.join(OUT, setting, ds, 'units')
    u = dict(design='A', group=fate, f=F, draw=draw)
    return (os.path.join(base, P.unit_name(u) + '.npz'),
            os.path.join(base, P.unit_name(u, twin=True) + '.npz'))


def _read_and_keep(B, full, fate, draw):
    return U.thin_gate(B, full, fate, draw, 'f0.2')


def _estimates_ga_timed(B, kidx, weighting=None):
    """Exact GA (and optional GA-w) identical bit-for-bit to prep_units.estimates(..., ('GA',), ...),
    returning (H_ga, H_gaw_or_None, timing_dict) and releasing intermediate sparse matrices between stages.
    """
    end_of = B['end_of'][kidx]
    K = len(B['ends'])

    t0 = time.perf_counter()
    pc0 = P.pcs(B, kidx, np.ones(len(kidx), int), 'fixed')
    ga_pca_s = time.perf_counter() - t0

    t0 = time.perf_counter()
    Dm, _ = U.neighbours_exact(pc0)
    ga_nn_s = time.perf_counter() - t0
    del pc0

    A0 = J.sym_binary(Dm)
    del Dm
    gc.collect()

    t0 = time.perf_counter()
    sol0 = JA.solve(A0, end_of, K)
    n_trans_ga = int(len(sol0.idx))
    H_ga = sol0.H
    del sol0, A0
    gc.collect()
    ga_solve_s = time.perf_counter() - t0

    H_gaw = None
    gaw_pca_s = gaw_nn_s = gaw_solve_s = 0.0
    n_trans_gaw = 0
    if weighting is not None:
        m, mode = weighting
        m = np.asarray(m, float)
        t0 = time.perf_counter()
        if mode == 'frac':
            pcw = U.pcs_frac(B, kidx, m)
        else:
            mi = np.rint(m).astype(int)
            assert np.allclose(m, mi), 'replication needs whole-number weights'
            pcw = P.pcs(B, kidx, mi, 'fixed')
        gaw_pca_s = time.perf_counter() - t0

        t0 = time.perf_counter()
        Dw, _ = U.neighbours_exact(pcw)
        gaw_nn_s = time.perf_counter() - t0
        del pcw

        W_w = TB.weighted_lists(Dw, m)
        del Dw
        gc.collect()

        t0 = time.perf_counter()
        solw = JA.solve(W_w, end_of, K)
        n_trans_gaw = int(len(solw.idx))
        H_gaw = solw.H
        del solw, W_w
        gc.collect()
        gaw_solve_s = time.perf_counter() - t0

    timing = dict(
        ga_pca_s=ga_pca_s, ga_nn_s=ga_nn_s, ga_solve_s=ga_solve_s, n_trans_ga=n_trans_ga,
        gaw_pca_s=gaw_pca_s, gaw_nn_s=gaw_nn_s, gaw_solve_s=gaw_solve_s, n_trans_gaw=n_trans_gaw,
    )
    return H_ga, H_gaw, timing


def compute_unit(B, full, setting, fate, draw):
    keep, kept, E, read = _read_and_keep(B, full, fate, draw)
    kidx = np.flatnonzero(keep)
    u = dict(design='A', group=fate, f=F, draw=draw)
    pos = np.full(B['n'], -1)
    pos[kidx] = np.arange(len(kidx))
    if setting == 'nominal':
        inE = np.isin(kept, E)
        m = np.ones(B['n'], float)
        m[kept[inE]] = 5.0
        H_ga, H_gaw, t_main = _estimates_ga_timed(B, kidx, (m[kidx], 'all'))
        wt, n_end, n_kept = 5.0, int(len(E)), int(inE.sum())
    else:
        n_end = int(len(E))
        n_kept, wt = E16.exact_weight(n_end)
        assert len(kept) == n_kept and np.isin(kept, E).all()
        m = np.ones(B['n'], float)
        m[kept] = wt
        H_ga, H_gaw, t_main = _estimates_ga_timed(B, kidx, (m[kidx], 'frac'))
    tk = P.twin_keep(B, u, int(keep.sum()), read)
    tidx = np.flatnonzero(tk)
    H_tw, _, t_tw = _estimates_ga_timed(B, tidx, None)
    tpos = np.full(B['n'], -1)
    tpos[tidx] = np.arange(len(tidx))
    unit = dict(keep=keep, read=read, GA=H_ga[pos[read]], **{'GA-w': H_gaw[pos[read]]},
                weight=np.float64(wt), n_end=np.int64(n_end), n_kept=np.int64(n_kept))
    twin = dict(keep=tk, read=read, GA=H_tw[tpos[read]])
    timings = dict(
        nn_seconds=t_main['ga_nn_s'] + t_main['gaw_nn_s'] + t_tw['ga_nn_s'],
        solve_seconds=t_main['ga_solve_s'] + t_main['gaw_solve_s'] + t_tw['ga_solve_s'],
        pca_seconds=t_main['ga_pca_s'] + t_main['gaw_pca_s'] + t_tw['ga_pca_s'],
        ga_nn_s=t_main['ga_nn_s'], ga_solve_s=t_main['ga_solve_s'], ga_pca_s=t_main['ga_pca_s'],
        gaw_nn_s=t_main['gaw_nn_s'], gaw_solve_s=t_main['gaw_solve_s'], gaw_pca_s=t_main['gaw_pca_s'],
        twin_nn_s=t_tw['ga_nn_s'], twin_solve_s=t_tw['ga_solve_s'], twin_pca_s=t_tw['ga_pca_s'],
        n_trans_ga=t_main['n_trans_ga'], n_trans_gaw=t_main['n_trans_gaw'], n_trans_twin=t_tw['n_trans_ga'],
    )
    return unit, twin, timings


def verify(core_id=None):
    """Verify _estimates_ga_timed matches prep_units.estimates bit-for-bit on 12k invivo (nominal + exact)."""
    if core_id is not None and os.environ.get('E26_VERIFY_CHILD') != '1':
        env = dict(_child_env(), E26_VERIFY_CHILD='1')
        return subprocess.run(
            ['taskset', '-c', str(core_id), sys.executable, '-I', '-B', os.path.abspath(__file__), 'verify'],
            env=env, check=False).returncode

    ds = 'invivo'
    B = U.load_bundle(PREP, ds)
    full = dict(np.load(os.path.join(PREP, ds, 'full.npz')))
    fate = B['ends'][0]
    draw = 0
    keep, kept, E, read = _read_and_keep(B, full, fate, draw)
    kidx = np.flatnonzero(keep)
    pos = np.full(B['n'], -1)
    pos[kidx] = np.arange(len(kidx))

    checks = {}
    for setting in SETTINGS:
        unit, twin, tm = compute_unit(B, full, setting, fate, draw)
        if setting == 'nominal':
            inE = np.isin(kept, E)
            m = np.ones(B['n'], float)
            m[kept[inE]] = 5.0
            est, west = U.estimates(B, kidx, {'E1': (m[kidx], 'all')}, ('GA',), B['is_start'])
            ref_gaw = west['E1']['GA'][pos[read]]
        else:
            _, wt = E16.exact_weight(len(E))
            m = np.ones(B['n'], float)
            m[kept] = wt
            est, west = U.estimates(B, kidx, {'exact': (m[kidx], 'frac')}, ('GA',), B['is_start'])
            ref_gaw = west['exact']['GA'][pos[read]]
        ref_ga = est['GA'][pos[read]]
        u = dict(design='A', group=fate, f=F, draw=draw)
        tk = P.twin_keep(B, u, int(keep.sum()), read)
        tidx = np.flatnonzero(tk)
        test, _ = U.estimates(B, tidx, {}, ('GA',), B['is_start'])
        tpos = np.full(B['n'], -1)
        tpos[tidx] = np.arange(len(tidx))
        ref_tw = test['GA'][tpos[read]]

        d_ga = E16.maxdiff(unit['GA'], ref_ga)
        d_gaw = E16.maxdiff(unit['GA-w'], ref_gaw)
        d_tw = E16.maxdiff(twin['GA'], ref_tw)
        assert max(d_ga, d_gaw, d_tw) <= VERIFY_TOL, (setting, d_ga, d_gaw, d_tw)
        checks[setting] = dict(
            maxdiff_GA=d_ga, maxdiff_GAw=d_gaw, maxdiff_twin=d_tw,
            nn_seconds=round(tm['nn_seconds'], 3), solve_seconds=round(tm['solve_seconds'], 3),
            pca_seconds=round(tm['pca_seconds'], 3),
        )
    rec = dict(made=time.strftime('%Y-%m-%d %H:%M:%S'), host=socket.gethostname(),
               ds_12k=ds, fate=fate, draw=draw, checks=checks)
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, 'verify.json'), 'w') as fh:
        json.dump(rec, fh, indent=1)
    print(json.dumps(rec, indent=1), flush=True)
    return 0


def _probe_child(setting, ds, fate, draw, out_json):
    t0 = time.perf_counter()
    B = load_full_bundle(ds)
    full = dict(np.load(os.path.join(bundle_dir(ds), 'full.npz')))
    unit, twin, tm = compute_unit(B, full, setting, fate, draw)
    dt = time.perf_counter() - t0
    rec = dict(
        setting=setting, ds=ds, n=int(B['n']), fate=fate, draw=draw,
        seconds=round(dt, 3),
        nn_seconds=round(tm['nn_seconds'], 3),
        solve_seconds=round(tm['solve_seconds'], 3),
        pca_seconds=round(tm['pca_seconds'], 3),
        stage_breakdown={k: round(v, 3) if isinstance(v, float) else int(v) for k, v in tm.items()},
        peak_rss_gib=round(_peak_rss_gib(), 3),
        kept_cells=int(unit['keep'].sum()), read_cells=int(len(unit['read'])),
        weight=float(unit['weight']),
    )
    with open(out_json, 'w') as fh:
        json.dump(rec, fh, indent=1)
    return 0


def probe(datasets, core, max_gib):
    os.makedirs(os.path.join(OUT, 'logs', 'probe'), exist_ok=True)
    snap_map = json.load(open(os.path.join(OUT, 'snapshots.json')))
    env = _child_env()
    out = {}
    for ds in datasets:
        if snap_map.get(ds, {}).get('status') != 'READY':
            out[ds] = dict(status='PENDING', reason=snap_map.get(ds, {}).get('reason', 'not prepared'),
                           peak_rss_gib=snap_map.get(ds, {}).get('full_peak_rss_gib'))
            continue
        B = load_full_bundle(ds)
        fate0 = B['ends'][0]
        per_s = {}
        failed_reason = None
        peak_seen = 0.0
        for s in SETTINGS:
            oj = os.path.join(OUT, 'logs', 'probe', f'{s}_{ds}.json')
            rc, pk, exceeded = _run_with_rss_watchdog(
                ['taskset', '-c', str(core), sys.executable, '-I', '-B',
                 os.path.abspath(__file__), 'probe-child', s, ds, fate0, '0', oj],
                env=env, max_gib=max_gib, poll_s=1.0)
            peak_seen = max(peak_seen, pk)
            if exceeded or rc != 0:
                failed_reason = (f'PENDING: probe ({s}) exceeded memory cap ({pk:.2f} GiB > {max_gib:.1f} GiB)'
                                 if exceeded else f'PENDING: probe ({s}) exited rc={rc} (peak {pk:.2f} GiB)')
                break
            per_s[s] = json.load(open(oj))
            peak_seen = max(peak_seen, float(per_s[s]['peak_rss_gib']))
        if failed_reason:
            out[ds] = dict(status='PENDING', reason=failed_reason, n=int(B['n']),
                           n_fates=len(B['ends']), peak_rss_gib=round(peak_seen, 3), by_setting=per_s)
            print(f"probe {ds} ({B['n']} cells): {failed_reason}", flush=True)
            continue
        out[ds] = dict(
            status='PROBED',
            n=int(B['n']),
            n_fates=len(B['ends']),
            total_units=2 * len(B['ends']) * R,
            peak_rss_gib=max(per_s[s]['peak_rss_gib'] for s in SETTINGS),
            max_unit_seconds=max(per_s[s]['seconds'] for s in SETTINGS),
            max_nn_seconds=max(per_s[s]['nn_seconds'] for s in SETTINGS),
            max_solve_seconds=max(per_s[s]['solve_seconds'] for s in SETTINGS),
            by_setting=per_s,
        )
        print(f"probe {ds} ({B['n']} cells): peak_rss={out[ds]['peak_rss_gib']:.2f} GiB, "
              f"unit_s={out[ds]['max_unit_seconds']:.1f}s (nn={out[ds]['max_nn_seconds']:.1f}s, "
              f"solve={out[ds]['max_solve_seconds']:.1f}s)", flush=True)
    with open(os.path.join(OUT, 'probe.json'), 'w') as fh:
        json.dump(out, fh, indent=1)
    return 0


def _worker(ds, tasks_json, me, n_w, core_id, out_tsv):
    from machine import heavy_window
    tasks = json.load(open(tasks_json))
    order = tasks[me::n_w] + [t for i, t in enumerate(tasks) if i % n_w != me]
    log = os.path.join(OUT, 'logs', f'worker_{ds}_{me:02d}.log')
    B = load_full_bundle(ds)
    full = dict(np.load(os.path.join(bundle_dir(ds), 'full.npz')))
    done = 0
    pid = os.getpid()
    for t in order:
        p, q = unit_paths(t['setting'], ds, t['fate'], t['draw'])
        if os.path.exists(p) and os.path.exists(q):
            continue
        lock = os.path.join(
            OUT, 'locks', f"{t['setting']}__{ds}__{t['fate'].replace('/', '_')}__{t['draw']}.lock")
        try:
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            continue
        try:
            if os.path.exists(p) and os.path.exists(q):
                continue
            if os.environ.get('SCRL3_ALLOW_CONCURRENT') != '1' and heavy_window():
                say(log, 'stopped: heavy window open')
                return 3
            t0_str = time.strftime('%Y-%m-%dT%H:%M:%S')
            t0 = time.perf_counter()
            unit, twin, tm = compute_unit(B, full, t['setting'], t['fate'], t['draw'])
            os.makedirs(os.path.dirname(p), exist_ok=True)
            os.makedirs(os.path.dirname(q), exist_ok=True)
            np.savez_compressed(p + '.partial.npz', **unit)
            np.savez_compressed(q + '.partial.npz', **twin)
            os.replace(p + '.partial.npz', p)
            os.replace(q + '.partial.npz', q)
            dt = time.perf_counter() - t0
            rss = _peak_rss_gib()
            done += 1
            with open(out_tsv, 'a') as tf:
                tf.write(
                    f"{t['setting']}\t{ds}\t{t['fate']}\t{t['draw']}\t{float(unit['weight']):.6f}\t"
                    f"{dt:.3f}\t{tm['nn_seconds']:.3f}\t{tm['solve_seconds']:.3f}\t{tm['pca_seconds']:.3f}\t"
                    f"{rss:.3f}\t{core_id}\t{pid}\t{t0_str}\n"
                )
            say(log, f"{t['setting']} {ds} {t['fate']} {t['draw']}: {dt:.1f}s "
                     f"(nn={tm['nn_seconds']:.1f}s solve={tm['solve_seconds']:.1f}s pca={tm['pca_seconds']:.1f}s "
                     f"rss={rss:.2f} GiB)")
        finally:
            os.close(fd)
            if os.path.exists(lock):
                os.remove(lock)
    say(log, f'worker {me}: done {done}')
    return 0


def run(datasets, cores, max_gib):
    from machine import heavy_window
    for d in ('logs', 'locks'):
        os.makedirs(os.path.join(OUT, d), exist_ok=True)
    log = os.path.join(OUT, 'run.log')
    held = open(os.path.join(OUT, '.run.lock'), 'w')
    try:
        fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        say(log, 'another run holds E26: not started')
        return 1
    for s in SETTINGS:
        diff = PU.check_setting(os.path.join(OUT, s), 1)
        if diff:
            say(log, f'setting mismatch in {s}: {diff}')
            return 1
    if os.environ.get('SCRL3_ALLOW_CONCURRENT') != '1' and heavy_window():
        say(log, 'not started: heavy window open')
        return 3
    probe_data = json.load(open(os.path.join(OUT, 'probe.json')))
    for p in glob.glob(os.path.join(OUT, 'locks', '*.lock')):
        os.remove(p)

    pending = {}
    env = _child_env()
    tsv_header = 'setting\tdataset\tfate\tdraw\tweight\tseconds\tnn_seconds\tsolve_seconds\tpca_seconds\tpeak_rss_gib\tcore\tpid\tstart_time\n'
    tsv_lines = [tsv_header]
    say(log, f'run pid={os.getpid()} cmd={" ".join(sys.argv)} cores={cores[0]}-{cores[-1]} max_gib={max_gib:.1f} host={socket.gethostname()}')
    for ds in datasets:
        pr = probe_data.get(ds, {})
        if pr.get('status') != 'PROBED':
            pending[ds] = pr.get('reason', 'not probed')
            say(log, f'{ds}: PENDING ({pending[ds]})')
            continue
        rss = float(pr['peak_rss_gib'])
        if rss * 1.15 > max_gib - 4.0:
            pending[ds] = f'estimated single-worker RSS {rss*1.15:.2f} GiB exceeds {max_gib - 4.0:.1f} GiB cap'
            say(log, f'{ds}: PENDING ({pending[ds]})')
            continue
        w_d = max(1, min(len(cores), int((max_gib - 4.0) / (1.25 * max(rss, 0.2)))))
        B = load_full_bundle(ds)
        tasks = [dict(setting=s, ds=ds, fate=f, draw=d) for s in SETTINGS for f in B['ends'] for d in range(R)]
        todo = [t for t in tasks if not (os.path.exists(unit_paths(t['setting'], ds, t['fate'], t['draw'])[0])
                                         and os.path.exists(unit_paths(t['setting'], ds, t['fate'], t['draw'])[1]))]
        say(log, f"{ds}: {len(todo)}/{len(tasks)} tasks, probe RSS {rss:.2f} GiB -> W_d={w_d} workers on {cores[:w_d]}")
        if todo:
            tj = os.path.join(OUT, 'logs', f'tasks_{ds}.json')
            json.dump(tasks, open(tj, 'w'))
            procs = []
            for i in range(w_d):
                tf = os.path.join(OUT, 'logs', f'runs_{ds}_{i:02d}.tsv')
                procs.append(subprocess.Popen(
                    ['taskset', '-c', str(cores[i]), sys.executable, '-I', '-B', os.path.abspath(__file__),
                     'worker', ds, tj, str(i), str(w_d), str(cores[i]), tf],
                    env=env, stdout=subprocess.DEVNULL,
                    stderr=open(os.path.join(OUT, 'logs', f'worker_{ds}_{i:02d}.err'), 'a')))
            rcs = [p.wait() for p in procs]
            if any(rcs):
                say(log, f'{ds}: worker failure exits={rcs}')
                return 1
        for tf in sorted(glob.glob(os.path.join(OUT, 'logs', f'runs_{ds}_*.tsv'))):
            tsv_lines.extend(open(tf).readlines())
    with open(os.path.join(OUT, 'RUNS.tsv'), 'w') as fh:
        fh.writelines(tsv_lines)
    with open(os.path.join(OUT, 'pending.json'), 'w') as fh:
        json.dump(pending, fh, indent=1)
    say(log, f'run finished cleanly; pending={pending}')
    return 0


# -------------------------------------------------------------------------------------------------------- analysis
def _project_shares(P_mat, idx_common):
    P_mat = np.asarray(P_mat, float)
    sub = P_mat[:, idx_common]
    added_idx = [j for j in range(P_mat.shape[1]) if j not in set(idx_common)]
    added_mass = np.nansum(P_mat[:, added_idx], axis=1) if added_idx else np.zeros(P_mat.shape[0])
    s = np.sum(sub, axis=1)
    ok = np.all(np.isfinite(sub), axis=1) & (s > 0)
    out = np.full_like(sub, np.nan)
    out[ok] = sub[ok] / s[ok, None]
    return out, added_mass[ok]


def _summarise_projected(B_full, B12, full_GA, d_units):
    """Primary reading (identical to E18): project shares onto common_ends and row-renormalise."""
    common = list(B12['ends'])
    idx_c = [B_full['ends'].index(e) for e in common]
    B_common = dict(B_full)
    B_common['ends'] = common
    remap = {old_i: new_i for new_i, old_i in enumerate(idx_c)}
    B_common['end_of'] = np.array([remap.get(int(v), -1) for v in B_full['end_of']], dtype=np.int64)
    B_common['counts'] = B_full['counts'][:, idx_c]
    B_common['end_cells'] = B_full['end_cells'][idx_c]
    B_common['strata'] = {k: v[:, idx_c] for k, v in B_full['strata'].items()}
    clones_all, W = P.clone_weights(B_common)
    pos_sc = {c: q for q, c in enumerate(B_common['scored'])}

    full_proj, full_added = _project_shares(full_GA, idx_c)
    groups = common
    per = {}
    added_masses = []
    for g in groups:
        read, P_all = P.load_group(B_full, d_units, 'A', g, R, ('GA', 'GA-w'), f=F)
        P_proj = {}
        for e in ('GA', 'GA-w', 'twin'):
            arr = []
            for s in range(R):
                pr, am = _project_shares(P_all[e][s], idx_c)
                arr.append(pr)
                if e == 'GA-w' and len(am):
                    added_masses.append(float(am.mean()))
            P_proj[e] = np.array(arr)
        refs = {e: full_proj[read] for e in ('GA', 'GA-w', 'twin')}
        ok = np.ones(len(read), bool)
        for e in ('GA', 'GA-w', 'twin'):
            ok &= np.isfinite(P_proj[e]).all(axis=(0, 2)) & np.isfinite(refs[e]).all(1)
        rec = dict(cells=int(len(read)), cells_without_estimate=int((~ok).sum()))
        terms = {}
        for e in ('GA', 'GA-w', 'twin'):
            c, nz = P.cell_terms(P_proj[e], refs[e], ok)
            Cj, Nj, pc, pn = P.jack_pairs(P_proj[e], refs[e], ok)
            terms[e] = dict(ok=ok, c=c, n=nz, Cj=Cj, Nj=Nj, pc=pc, pn=pn)
            rec[e] = dict(C=float(c.mean()), N=float(nz.mean()), cells_used=int(ok.sum()))
        cl = B_common['clone'][np.array([pos_sc[c] for c in read])]
        for e, t in terms.items():
            cs, cn = P.per_clone_sums(t['c'], cl[t['ok']], clones_all)
            ns, _ = P.per_clone_sums(t['n'], cl[t['ok']], clones_all)
            t['boot_C'] = (W @ cs) / np.maximum(W @ cn, 1e-12)
            t['boot_N'] = (W @ ns) / np.maximum(W @ cn, 1e-12)
        sk = {e: [P.skill_parts(B_common, read, P_proj[e][s]) for s in range(R)] for e in ('GA', 'GA-w', 'twin')}
        u0 = sk['GA'][0][0]
        idx_cl = np.searchsorted(clones_all, u0)
        one = np.ones(len(u0))
        Wc = W[:, idx_cl]

        def skill_of(parts, w):
            return np.array([1 - (am * w).sum() / (af * w).sum() for _, am, af in parts])

        rec['skill'] = {e: dict(per_draw=skill_of(sk[e], one).tolist(), mean=float(skill_of(sk[e], one).mean()))
                        for e in sk}
        boot_sk = {e: np.stack([1 - (Wc @ am) / (Wc @ af) for _, am, af in sk[e]], axis=1) for e in sk}
        terms['_skill'] = dict(point={e: skill_of(sk[e], one) for e in sk}, boot=boot_sk)
        per[g] = dict(rec=rec, terms=terms)
    rules = P.rules_on_design(B_common, groups, per, 'A')
    added = [e for e in B_full['ends'] if e not in common]
    extra = dict(common_ends=common, added_ends=added,
                 mean_added_mass_full=float(full_added.mean()) if added else 0.0,
                 mean_added_mass_units=float(np.mean(added_masses)) if added and added_masses else 0.0)
    return rules, extra


def _extract_rule_summary(rules):
    g = rules['GA-w']
    return dict(guard=rules['guard']['holds'], C_GA=rules['guard']['C_GA'], C_twin=rules['guard']['C_twin'],
                e_S=g['e_S'], q=g['q'], loss=g.get('loss'),
                rule_S=g['rule_S'], rule_P=g['rule_P'], rule_K=g.get('rule_K'), means=rules['means'])


def _summarise_runs_tsv():
    p = os.path.join(OUT, 'RUNS.tsv')
    if not os.path.exists(p):
        return {}
    by_key = {}
    with open(p) as fh:
        hdr = fh.readline().strip().split('\t')
        for ln in fh:
            parts = ln.strip().split('\t')
            if len(parts) < 10:
                continue
            row = dict(zip(hdr, parts))
            key = (row['setting'], row['dataset'])
            by_key.setdefault(key, []).append(row)
    out = {}
    for (s, ds), rows in sorted(by_key.items()):
        secs = np.array([float(r['seconds']) for r in rows])
        nns = np.array([float(r['nn_seconds']) for r in rows])
        slvs = np.array([float(r['solve_seconds']) for r in rows])
        pcas = np.array([float(r['pca_seconds']) for r in rows])
        rsss = np.array([float(r['peak_rss_gib']) for r in rows])
        out.setdefault(ds, {})[s] = dict(
            n_units=len(rows),
            seconds_median=round(float(np.median(secs)), 2),
            seconds_max=round(float(secs.max()), 2),
            nn_seconds_median=round(float(np.median(nns)), 2),
            nn_seconds_max=round(float(nns.max()), 2),
            solve_seconds_median=round(float(np.median(slvs)), 2),
            solve_seconds_max=round(float(slvs.max()), 2),
            pca_seconds_median=round(float(np.median(pcas)), 2),
            peak_rss_gib_max=round(float(rsss.max()), 3),
        )
    return out


def analyse(datasets):
    snap_map = json.load(open(os.path.join(OUT, 'snapshots.json')))
    e16_stored = json.load(open(os.path.join(PREP, 'E16', 'analysis.json')))
    e18_stored = json.load(open(E18_ANALYSIS))
    probe_data = json.load(open(os.path.join(OUT, 'probe.json'))) if os.path.exists(os.path.join(OUT, 'probe.json')) else {}
    pending = json.load(open(os.path.join(OUT, 'pending.json'))) if os.path.exists(os.path.join(OUT, 'pending.json')) else {}
    nn_timing = json.load(open(os.path.join(OUT, 'nn_timing.json'))) if os.path.exists(os.path.join(OUT, 'nn_timing.json')) else {}
    runs_summary = _summarise_runs_tsv()

    res = dict(
        made=time.strftime('%Y-%m-%d %H:%M:%S'),
        host=socket.gethostname(),
        settings={}, pending=pending, probe=probe_data,
        nn_timing=nn_timing, runs_summary=runs_summary,
    )
    for s in SETTINGS:
        ek_12k = 'E1' if s == 'nominal' else 'exact'
        stored_12k = e16_stored['variants'][ek_12k]['datasets']
        per_common, per_all, vals_common, vals_all = {}, {}, {}, {}
        for ds in datasets:
            if snap_map.get(ds, {}).get('status') != 'READY' or ds in pending:
                continue
            d_units = os.path.join(OUT, s, ds, 'units')
            B_full = load_full_bundle(ds)
            B12 = U.load_bundle(PREP, ds)
            need = [unit_paths(s, ds, f, d)[w] for f in B_full['ends'] for d in range(R) for w in (0, 1)]
            if not all(os.path.exists(p) for p in need):
                pending[ds] = f'incomplete units for {s}'
                continue
            full_GA = np.load(os.path.join(d_units, 'full.npz'))['GA']
            r_com, extra = _summarise_projected(B_full, B12, full_GA, d_units)
            sum_com = _extract_rule_summary(r_com)
            ref12 = stored_12k[ds]
            sum_com['vs_12k'] = {
                'e_S_diff': sum_com['e_S']['value'] - ref12['e_S']['value'],
                'q_diff': sum_com['q']['value'] - ref12['q']['value'],
                'loss_diff': sum_com['loss']['value'] - ref12['loss']['value'],
                '12k_e_S': ref12['e_S']['value'],
                '12k_q': ref12['q']['value'],
                '12k_loss': ref12['loss']['value'],
            }
            sum_com['alignment'] = extra
            per_common[ds] = sum_com
            if sum_com['guard']:
                vals_common[ds] = dict(e_S=sum_com['e_S']['value'], q=sum_com['q']['value'],
                                       loss=sum_com['loss']['value'])
            clones_all, W = P.clone_weights(B_full)
            groups, per_p, _ = P.summarise_design(B_full, d_units, 'A', R, ests=('GA', 'GA-w'), f=F,
                                                  W=W, clones_all=clones_all)
            r_all = P.rules_on_design(B_full, groups, per_p, 'A')
            sum_all = _extract_rule_summary(r_all)
            per_all[ds] = sum_all
            if sum_all['guard']:
                vals_all[ds] = dict(e_S=sum_all['e_S']['value'], q=sum_all['q']['value'],
                                    loss=sum_all['loss']['value'])

        # Pool qualifying E26 datasets with E18's stored four datasets
        e18_com = e18_stored['settings'][s]['common_fates']
        e18_all = e18_stored['settings'][s]['all_fates']
        pooled_vals_com = {
            ds_: dict(e_S=r_['e_S']['value'], q=r_['q']['value'], loss=r_['loss']['value'])
            for ds_, r_ in e18_com['datasets'].items() if r_['guard']
        }
        pooled_vals_com.update(vals_common)
        pooled_vals_all = {
            ds_: dict(e_S=r_['e_S']['value'], q=r_['q']['value'], loss=r_['loss']['value'])
            for ds_, r_ in e18_all['datasets'].items() if r_['guard']
        }
        pooled_vals_all.update(vals_all)

        res['settings'][s] = dict(
            common_fates=dict(
                datasets=per_common,
                counted=sorted(vals_common),
                across_e24=PC.across(vals_common) if vals_common else None,
                e18_four=dict(counted=e18_com['counted'], across=e18_com['across']),
                pooled_with_e18=dict(counted=sorted(pooled_vals_com),
                                     across=PC.across(pooled_vals_com) if pooled_vals_com else None),
            ),
            all_fates=dict(
                datasets=per_all,
                counted=sorted(vals_all),
                across_e24=PC.across(vals_all) if vals_all else None,
                e18_four=dict(counted=e18_all['counted'], across=e18_all['across']),
                pooled_with_e18=dict(counted=sorted(pooled_vals_all),
                                     across=PC.across(pooled_vals_all) if pooled_vals_all else None),
            ),
        )

    with open(os.path.join(OUT, 'analysis.json'), 'w') as fh:
        json.dump(res, fh, indent=1, default=lambda o: o.tolist() if hasattr(o, 'tolist') else str(o))

    def _fmt_across(label, ax):
        if not ax:
            return f'- **{label}:** none'
        if 'S' in ax:
            return (f"- **{label} ({len(ax['datasets'])} datasets: {', '.join(ax['datasets'])}):** "
                    f"S {ax['S']['mean']:.4f} (upper {ax['S']['upper']:.4f}, {ax['S']['holds']}), "
                    f"P {ax['P']['mean']:.4f} (upper {ax['P']['upper']:.4f}, {ax['P']['holds']}), "
                    f"K {ax['K']['mean']:.4f} (upper {ax['K']['upper']:.4f}, {ax['K']['holds']}).")
        return f"- **{label}:** {ax.get('verdict', ax)}"

    lines = [
        '# E26 Report: Full-Size `invivo` and `ctm_iep` Snapshots',
        '',
        f"Generated: {res['made']} | Host: `{res['host']}`",
        '',
    ]
    if pending:
        lines += ['## Pending / Skipped (`results/prep/E26/pending.json`)', ''] + \
                 [f'- `{k}`: {v}' for k, v in pending.items()] + ['']
    if nn_timing:
        lines += [
            '## Standalone Exact Neighbour-Search Timing (`results/prep/E26/nn_timing.json`)',
            '',
            '| dataset | 12k cells | 12k nn_s (peak RSS GiB) | full cells | full nn_s (peak RSS GiB) | full / 12k ratio |',
            '|---|---|---|---|---|---|',
        ]
        for ds, rec in nn_timing.items():
            r12, rf = rec['12k'], rec['full']
            lines.append(
                f"| {ds} ({ID[ds]}) | {r12['n_cells']} | {r12['nn_seconds']:.3f} s ({r12['peak_rss_gib']:.3f}) | "
                f"{rf['n_cells']} | {rf['nn_seconds']:.3f} s ({rf['peak_rss_gib']:.3f}) | "
                f"{rec['full_over_12k_nn_ratio']:.1f}x |"
            )
        lines.append('')
    if runs_summary:
        lines += [
            '## Per-Unit Compute Costs (`results/prep/E26/RUNS.tsv`)',
            '',
            '| dataset | setting | units | wall median (max) s | nn median (max) s | solve median (max) s | pca median s | peak RSS max GiB |',
            '|---|---|---|---|---|---|---|---|',
        ]
        for ds, by_s in runs_summary.items():
            for s, r in by_s.items():
                lines.append(
                    f"| {ds} ({ID[ds]}) | {s} | {r['n_units']} | "
                    f"{r['seconds_median']:.1f} ({r['seconds_max']:.1f}) | "
                    f"{r['nn_seconds_median']:.1f} ({r['nn_seconds_max']:.1f}) | "
                    f"{r['solve_seconds_median']:.1f} ({r['solve_seconds_max']:.1f}) | "
                    f"{r['pca_seconds_median']:.1f} | {r['peak_rss_gib_max']:.3f} |"
                )
        lines.append('')

    for s in SETTINGS:
        st = res['settings'][s]
        lines += [
            f"## Setting: `{s}` (`results/prep/E26/analysis.json`, E18 from `results/prep/E18/analysis.json`)",
            '',
            '### Primary (`common_fates`, projected & renormalised)',
            '',
            '| dataset | full cells | added fates (added mass) | e_S (12k -> full) | q (12k -> full) | K loss (12k -> full) | S/P/K |',
            '|---|---|---|---|---|---|---|',
        ]
        for ds, r in st['common_fates']['datasets'].items():
            al = r['alignment']
            df = r['vs_12k']
            n_cells = snap_map[ds]['cells']
            added_str = f"{', '.join(al['added_ends']) or 'none'} ({100*al['mean_added_mass_units']:.2f}%)"
            lines.append(
                f"| {ds} ({ID[ds]}) | {n_cells} | {added_str} | "
                f"{df['12k_e_S']:.4f} -> {r['e_S']['value']:.4f} | "
                f"{df['12k_q']:.4f} -> {r['q']['value']:.4f} | "
                f"{df['12k_loss']:.4f} -> {r['loss']['value']:.4f} | "
                f"{r['rule_S']}/{r['rule_P']}/{r['rule_K']} |"
            )
        lines += [
            '',
            _fmt_across('Pooled full-size (E18 + E26)', st['common_fates']['pooled_with_e18']['across']),
            _fmt_across('E18 four-dataset reference', st['common_fates']['e18_four']['across']),
            '',
            f"### Secondary (`all_fates` without renormalisation, `{s}`)",
            '',
            '| dataset | e_S | q | K loss | S/P/K |',
            '|---|---|---|---|---|',
        ]
        for ds, r in st['all_fates']['datasets'].items():
            lines.append(
                f"| {ds} ({ID[ds]}) | {r['e_S']['value']:.4f} | {r['q']['value']:.4f} | "
                f"{r['loss']['value']:.4f} | {r['rule_S']}/{r['rule_P']}/{r['rule_K']} |"
            )
        lines += [
            '',
            _fmt_across('Pooled full-size all_fates (E18 + E26)', st['all_fates']['pooled_with_e18']['across']),
            _fmt_across('E18 four-dataset all_fates reference', st['all_fates']['e18_four']['across']),
            '',
        ]

    with open(os.path.join(OUT, 'REPORT.md'), 'w') as fh:
        fh.write('\n'.join(lines) + '\n')
    print(open(os.path.join(OUT, 'REPORT.md')).read(), flush=True)
    return 0


def main(argv):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='act', required=True)
    pv = sub.add_parser('verify')
    pv.add_argument('--core', type=int, default=None)
    for name in ('prepare', 'time-nn', 'probe', 'run', 'analyse'):
        p = sub.add_parser(name)
        p.add_argument('--datasets', default=','.join(LARGE_DATASETS))
        p.add_argument('--cores', default='32-95')
        if name in ('prepare', 'probe', 'run'):
            p.add_argument('--max-gib', type=float, default=260.0)
    ps = sub.add_parser('prep-snap-child')
    ps.add_argument('ds')
    ps.add_argument('out_json')
    pf = sub.add_parser('prep-full')
    pf.add_argument('ds')
    pt = sub.add_parser('time-nn-child')
    pt.add_argument('ds')
    pt.add_argument('scale')
    pt.add_argument('out_json')
    pc = sub.add_parser('probe-child')
    pc.add_argument('setting')
    pc.add_argument('ds')
    pc.add_argument('fate')
    pc.add_argument('draw', type=int)
    pc.add_argument('out_json')
    pw = sub.add_parser('worker')
    pw.add_argument('ds')
    pw.add_argument('tasks_json')
    pw.add_argument('me', type=int)
    pw.add_argument('n_w', type=int)
    pw.add_argument('core_id', type=int)
    pw.add_argument('out_tsv')

    a = ap.parse_args(argv)
    if a.act == 'verify':
        return verify(a.core)
    if a.act == 'prep-snap-child':
        return _prep_snap_child(a.ds, a.out_json)
    if a.act == 'prep-full':
        return _prep_full_child(a.ds)
    if a.act == 'time-nn-child':
        return _time_nn_child(a.ds, a.scale, a.out_json)
    if a.act == 'probe-child':
        return _probe_child(a.setting, a.ds, a.fate, a.draw, a.out_json)
    if a.act == 'worker':
        return _worker(a.ds, a.tasks_json, a.me, a.n_w, a.core_id, a.out_tsv)
    ds_list = [x for x in a.datasets.split(',') if x]
    if a.act == 'prepare':
        return prepare(ds_list, PU.cores_of(a.cores), a.max_gib)
    if a.act == 'time-nn':
        return time_nn(ds_list, PU.cores_of(a.cores)[0])
    if a.act == 'probe':
        return probe(ds_list, PU.cores_of(a.cores)[0], a.max_gib)
    if a.act == 'run':
        return run(ds_list, PU.cores_of(a.cores), a.max_gib)
    if a.act == 'analyse':
        return analyse(ds_list)
    return 2


if __name__ == '__main__':
    raise SystemExit(main(sys.argv[1:]))
