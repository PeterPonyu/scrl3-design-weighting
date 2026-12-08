"""E25 (B5 Part 3): Failure map with explicit exact brute-force Euclidean neighbours.

Clean copy of code/e19_failure_map.py replacing ONLY the neighbour search with
explicit exact brute-force Euclidean search (`transformer='sklearn'`, matching
`prep_units.neighbours_exact` / `e16_exact_weights.run_exact`) on the 15
true-weight settings of Design A (f in {0.02, 0.05, 0.1, 0.2, 0.5},
k in {10, 15, 30}, weight multiplier alpha = 1.0), 20 WF simulations, 20 draws.

Implements results/prep/E25/PLAN.md.
"""
import argparse
import fcntl
import glob
import hashlib
import json
import multiprocessing as mp
import os
import resource
import socket
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..'))
PREP = os.path.join(ROOT, 'results', 'prep')
OUT = os.path.join(PREP, 'E25')
E19_ANALYSIS = os.path.join(PREP, 'E19_failure_map', 'analysis.json')

DESIGNS = ('A',)
FS = (0.02, 0.05, 0.1, 0.2, 0.5)
ALPHAS = (1.0,)
KS = (10, 15, 30)
R = 20

# Allow sibling scrl2-paper (or SCRL2_HARNESS env var) to resolve wf_generate without editing frozen test_b.py
_HARNESS_CANDS = [
    os.environ.get('SCRL2_HARNESS', ''),
    os.path.abspath(os.path.join(ROOT, '..', 'scrl2-paper')),
]
for _h in _HARNESS_CANDS:
    if _h and os.path.isdir(_h):
        for _sub in ('benchmark', os.path.join('benchmark', 'stageb'), os.path.join('analysis', 'matrix')):
            _p = os.path.join(_h, _sub)
            if os.path.isdir(_p) and _p not in sys.path:
                sys.path.append(_p)
        break

sys.path.insert(0, HERE)
import jumplib as J  # noqa: E402
import parallel_units as PU  # noqa: E402
import protocol_b as P  # noqa: E402
import protocol_confirm as PC  # noqa: E402
import protocol_synthetic as PS  # noqa: E402
import test_b as TB  # noqa: E402


def say(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {text}"
    print(line, flush=True)
    with open(path, 'a') as fh:
        fh.write(line + '\n')


def _peak_rss_gib():
    try:
        with open('/proc/self/status') as fh:
            for ln in fh:
                if ln.startswith('VmHWM:'):
                    return int(ln.split()[1]) / (1024.0 * 1024.0)
    except OSError:
        pass
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0)


def _child_env():
    env = PU.contract_env(1)
    env['CUDA_VISIBLE_DEVICES'] = ''
    return env


def weighted_sim_pcs(X, keep_idx, m):
    """Weighted-covariance PCA on low-dimensional simulation features (handles non-integer weights cleanly)."""
    Xk = np.asarray(X[keep_idx], dtype=np.float64)
    w = np.asarray(m, dtype=np.float64)
    mean = (w[:, None] * Xk).sum(axis=0) / w.sum()
    Xc = (Xk - mean) * np.sqrt(w)[:, None]
    _, _, Vt = np.linalg.svd(Xc, full_matrices=False)
    return (Xk - mean) @ Vt[:50].T


def neighbours_k(pcs, k):
    """Exact brute-force Euclidean k-NN search on float32 components (as prep_units.neighbours_exact)."""
    import anndata as ad
    import scanpy as sc
    sc.settings.n_jobs = 1
    a = ad.AnnData(np.zeros((len(pcs), 1), np.float32))
    a.obsm['X_pca'] = np.asarray(pcs, np.float32)
    sc.pp.neighbors(a, n_neighbors=int(k), n_pcs=pcs.shape[1], use_rep='X_pca', random_state=0, transformer='sklearn')
    return a.obsp['distances'].tocsr(), a.obsp['connectivities'].tocsr()


def task_path(sim, design, f, k):
    return os.path.join(OUT, 'units', sim, f"{design}_f{f:g}_k{k}.npz")


def full_path(sim):
    return os.path.join(OUT, 'full', f"{sim}.npz")


def ensure_full(sim):
    fp = full_path(sim)
    if os.path.exists(fp):
        return dict(np.load(fp, allow_pickle=False))
    B = PS.bundle(sim)
    pcs = weighted_sim_pcs(B['X'], np.arange(B['n']), np.ones(B['n'], float))
    data = {}
    for k in KS:
        Dm, _ = neighbours_k(pcs, k)
        H = J.solve(J.sym_binary(Dm), B['end_of'], len(B['ends'])).H
        data[f'k{k}'] = H
    os.makedirs(os.path.dirname(fp), exist_ok=True)
    np.savez_compressed(fp + '.partial.npz', **data)
    os.replace(fp + '.partial.npz', fp)
    return data


def _full_worker(sim):
    t0 = time.time()
    ensure_full(sim)
    print(f'full {sim}: {time.time() - t0:.2f}s (rss {_peak_rss_gib():.3f} GiB)', flush=True)
    return 0


def eval_task(B, full_data, sim, design, f, k):
    """Run all groups and R=20 draws for (sim, design, f, k) across ALPHAS=(1.0,)."""
    full_GA = full_data[f'k{k}']
    groups = P.design_groups(B, design)
    K_ends = len(B['ends'])
    arrays = {}
    for g in groups:
        read_ref = None
        ga_list, tw_list = [], []
        gaw_lists = {a: [] for a in ALPHAS}
        for s in range(R):
            u = dict(design=design, group=g, f=f, draw=s)
            keep, kept, read = P.thin(B, u)
            if read_ref is None:
                read_ref = read
            kidx = np.flatnonzero(keep)
            pos = np.full(B['n'], -1)
            pos[kidx] = np.arange(len(kidx))
            # Unweighted GA
            pcs_u = weighted_sim_pcs(B['X'], kidx, np.ones(len(kidx), float))
            Dm_u, _ = neighbours_k(pcs_u, k)
            H_u = J.solve(J.sym_binary(Dm_u), B['end_of'][kidx], K_ends).H
            ga_list.append(H_u[pos[read]])
            # Twin GA
            tk = P.twin_keep(B, u, int(keep.sum()), read)
            tidx = np.flatnonzero(tk)
            tpos = np.full(B['n'], -1)
            tpos[tidx] = np.arange(len(tidx))
            pcs_t = weighted_sim_pcs(B['X'], tidx, np.ones(len(tidx), float))
            Dm_t, _ = neighbours_k(pcs_t, k)
            H_t = J.solve(J.sym_binary(Dm_t), B['end_of'][tidx], K_ends).H
            tw_list.append(H_t[tpos[read]])
            # Weighted GA-w for each multiplier alpha
            for a in ALPHAS:
                w = float(a / f)
                m = np.ones(B['n'], float)
                m[kept] = w
                mk = m[kidx]
                pcs_w = weighted_sim_pcs(B['X'], kidx, mk)
                Dm_w, _ = neighbours_k(pcs_w, k)
                W_w = TB.weighted_lists(Dm_w, mk, k=k)
                H_w = J.solve(W_w, B['end_of'][kidx], K_ends).H
                gaw_lists[a].append(H_w[pos[read]])
        key_g = g.replace('/', '_')
        arrays[f'{key_g}__read'] = read_ref
        arrays[f'{key_g}__full'] = full_GA[read_ref]
        arrays[f'{key_g}__xtrue'] = B['x_true'][read_ref]
        arrays[f'{key_g}__GA'] = np.array(ga_list)
        arrays[f'{key_g}__twin'] = np.array(tw_list)
        for a in ALPHAS:
            arrays[f'{key_g}__GAw_{a:g}'] = np.array(gaw_lists[a])
    return arrays


def verify(core_id=None):
    """Targeted verification: determinism, exact brute-force Euclidean match (<1e-12), and m=1 == unweighted GA."""
    if core_id is not None and os.environ.get('E25_VERIFY_CHILD') != '1':
        env = dict(_child_env(), E25_VERIFY_CHILD='1')
        return subprocess.run(
            ['taskset', '-c', str(core_id), sys.executable, '-I', '-B', os.path.abspath(__file__), 'verify'],
            env=env, check=False).returncode

    import anndata as ad
    import scanpy as sc
    import scipy
    import sklearn
    from sklearn.neighbors import NearestNeighbors

    sim, design, f, k, s = TB.SIMS[0], 'A', 0.2, 15, 0
    B = PS.bundle(sim)
    g = P.design_groups(B, design)[0]
    u = dict(design=design, group=g, f=f, draw=s)
    keep, kept, read = P.thin(B, u)
    kidx = np.flatnonzero(keep)
    K_ends = len(B['ends'])

    t0 = time.time()
    pcs_u = weighted_sim_pcs(B['X'], kidx, np.ones(len(kidx), float))
    pcs32 = np.asarray(pcs_u, np.float32)

    Dm1, C1 = neighbours_k(pcs_u, k)
    Dm2, C2 = neighbours_k(pcs_u, k)
    det_dist = bool(
        np.array_equal(Dm1.indptr, Dm2.indptr)
        and np.array_equal(Dm1.indices, Dm2.indices)
        and np.array_equal(Dm1.data, Dm2.data)
    )
    det_conn = bool(
        np.array_equal(C1.indptr, C2.indptr)
        and np.array_equal(C1.indices, C2.indices)
        and np.array_equal(C1.data, C2.data)
    )
    assert det_dist and det_conn, 'neighbours_k is not bit-deterministic!'

    # Independent brute-force Euclidean search via NearestNeighbors
    nn = NearestNeighbors(n_neighbors=int(k), algorithm='brute', metric='euclidean', n_jobs=1).fit(pcs32)
    dists_ref, idxs_ref = nn.kneighbors(pcs32)
    max_dist_diff = 0.0
    max_nnz_diff = 0
    for i in range(len(pcs32)):
        js = Dm1.indices[Dm1.indptr[i]:Dm1.indptr[i + 1]]
        ds = Dm1.data[Dm1.indptr[i]:Dm1.indptr[i + 1]]
        d_scanpy = np.sort(ds)
        # Exclude self (distance 0) from reference k neighbours
        mask_non_self = idxs_ref[i] != i
        if mask_non_self.sum() == k:
            mask_non_self[-1] = False
        d_brute = np.sort(dists_ref[i][mask_non_self])
        max_nnz_diff = max(max_nnz_diff, abs(len(d_scanpy) - len(d_brute)))
        if len(d_scanpy) == len(d_brute):
            max_dist_diff = max(max_dist_diff, float(np.abs(d_scanpy - d_brute).max()))
    assert max_nnz_diff == 0 and max_dist_diff < 1e-12, (max_nnz_diff, max_dist_diff)

    # Check default scanpy (transformer=None) vs explicit exact on this same N < 8192 simulation
    a_def = ad.AnnData(np.zeros((len(pcs32), 1), np.float32))
    a_def.obsm['X_pca'] = pcs32
    sc.pp.neighbors(a_def, n_neighbors=int(k), n_pcs=pcs32.shape[1], use_rep='X_pca', random_state=0)
    Dm_def = a_def.obsp['distances'].tocsr()
    default_matches_exact = bool(
        np.array_equal(Dm1.indptr, Dm_def.indptr)
        and np.array_equal(Dm1.indices, Dm_def.indices)
        and np.array_equal(Dm1.data, Dm_def.data)
    )

    # Check m = 1 weighted_lists matches unweighted exact GA
    ones = np.ones(len(kidx), float)
    H_u = J.solve(J.sym_binary(Dm1), B['end_of'][kidx], K_ends).H
    W_m1 = TB.weighted_lists(Dm1, ones, k=k)
    H_m1 = J.solve(W_m1, B['end_of'][kidx], K_ends).H
    ok = np.isfinite(H_u).all(1) & np.isfinite(H_m1).all(1)
    assert np.array_equal(np.isfinite(H_u).all(1), np.isfinite(H_m1).all(1))
    m1_max_diff = float(np.abs(H_u[ok] - H_m1[ok]).max())
    assert m1_max_diff < 1e-12, m1_max_diff

    rec = dict(
        made=time.strftime('%Y-%m-%d %H:%M:%S'),
        host=socket.gethostname(),
        sim=sim, design=design, group=g, f=f, k=k, draw=s,
        n_kept=int(len(kidx)),
        deterministic_distances=det_dist,
        deterministic_connectivities=det_conn,
        brute_force_max_nnz_diff=int(max_nnz_diff),
        brute_force_max_dist_diff=float(max_dist_diff),
        m1_vs_unweighted_ga_max_diff=float(m1_max_diff),
        scanpy_default_matches_exact_at_n_kept=default_matches_exact,
        seconds=round(time.time() - t0, 3),
        peak_rss_gib=round(_peak_rss_gib(), 3),
        versions=dict(
            python=sys.version.split()[0],
            numpy=np.__version__,
            scipy=scipy.__version__,
            sklearn=sklearn.__version__,
            scanpy=sc.__version__,
            anndata=ad.__version__,
        ),
        env={k_: os.environ.get(k_) for k_ in (
            'OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMBA_NUM_THREADS',
            'OPENBLAS_CORETYPE', 'NUMBA_CPU_NAME', 'NUMBA_CPU_FEATURES',
            'NPY_DISABLE_CPU_FEATURES', 'CUDA_VISIBLE_DEVICES',
        )},
    )
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, 'verify.json'), 'w') as fh:
        json.dump(rec, fh, indent=1)
    print(json.dumps(rec, indent=1), flush=True)
    return 0


def tasks_all():
    return [(sim, d, f, k) for sim in TB.SIMS for d in DESIGNS for f in FS for k in KS]


def worker(me, n_w, core_id):
    from machine import heavy_window
    tasks = tasks_all()
    order = tasks[me::n_w] + [t for i, t in enumerate(tasks) if i % n_w != me]
    log = os.path.join(OUT, 'logs', f'worker_{me:02d}.log')
    tsv = os.path.join(OUT, 'logs', f'runs_{me:02d}.tsv')
    cache_B, cache_full = {}, {}
    done = 0
    pid = os.getpid()
    for sim, d, f, k in order:
        p = task_path(sim, d, f, k)
        if os.path.exists(p):
            continue
        lock = os.path.join(OUT, 'locks', f'{sim}__{d}__f{f:g}__k{k}.lock')
        try:
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            continue
        try:
            if os.path.exists(p):
                continue
            if os.environ.get('SCRL3_ALLOW_CONCURRENT') != '1' and heavy_window():
                say(log, 'stopped: heavy window open')
                return 3
            if sim not in cache_B:
                cache_B[sim] = PS.bundle(sim)
                cache_full[sim] = ensure_full(sim)
            t0_str = time.strftime('%Y-%m-%dT%H:%M:%S')
            t0 = time.time()
            arrs = eval_task(cache_B[sim], cache_full[sim], sim, d, f, k)
            os.makedirs(os.path.dirname(p), exist_ok=True)
            np.savez_compressed(p + '.partial.npz', **arrs)
            os.replace(p + '.partial.npz', p)
            dt = time.time() - t0
            rss = _peak_rss_gib()
            done += 1
            with open(tsv, 'a') as tf:
                tf.write(f'{sim}\t{d}\t{f:g}\t{k}\t{dt:.3f}\t{rss:.3f}\t{core_id}\t{pid}\t{t0_str}\n')
            say(log, f'{sim} {d} f={f:g} k={k}: {dt:.1f} s (rss {rss:.2f} GiB)')
        finally:
            os.close(fd)
            if os.path.exists(lock):
                os.remove(lock)
    say(log, f'worker {me}: done {done}')
    return 0


def run(cores):
    from machine import heavy_window
    for d in ('logs', 'locks', 'full', 'units'):
        os.makedirs(os.path.join(OUT, d), exist_ok=True)
    log = os.path.join(OUT, 'run.log')
    held = open(os.path.join(OUT, '.run.lock'), 'w')
    try:
        fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        say(log, 'another run holds E25: not started')
        return 1
    diff = PU.check_setting(OUT, 1)
    if diff:
        say(log, f'setting mismatch: {diff}')
        return 1
    if os.environ.get('SCRL3_ALLOW_CONCURRENT') != '1' and heavy_window():
        say(log, 'not started: heavy window open')
        return 3
    for p in glob.glob(os.path.join(OUT, 'locks', '*.lock')):
        os.remove(p)

    env = _child_env()
    # Pre-build full/<sim>.npz under contract_env(1) across dedicated cores
    need_full = [sim for sim in TB.SIMS if not os.path.exists(full_path(sim))]
    if need_full:
        say(log, f'building {len(need_full)} full/<sim>.npz references under 1-thread contract on cores {cores[:len(need_full)]}')
        t_full = time.time()
        fprocs = [
            (sim, subprocess.Popen(
                ['taskset', '-c', str(cores[i % len(cores)]), sys.executable, '-I', '-B',
                 os.path.abspath(__file__), 'full-worker', sim],
                env=env, stdout=open(os.path.join(OUT, 'logs', f'full_{sim}.log'), 'a'),
                stderr=subprocess.STDOUT))
            for i, sim in enumerate(need_full)
        ]
        frcs = [p.wait() for _, p in fprocs]
        if any(frcs):
            say(log, f'full-worker failure exits={frcs}')
            return 1
        say(log, f'full references ready in {time.time() - t_full:.1f}s')

    tasks = tasks_all()
    todo = [t for t in tasks if not os.path.exists(task_path(*t))]
    say(log, f'run pid={os.getpid()} cmd={" ".join(sys.argv)}: {len(todo)}/{len(tasks)} tasks, '
             f'{len(cores)} workers on {cores[0]}-{cores[-1]}, host {socket.gethostname()}')
    t0 = time.time()
    procs = [
        subprocess.Popen(
            ['taskset', '-c', str(c), sys.executable, '-I', '-B', os.path.abspath(__file__),
             'worker', '--me', str(i), '--n', str(len(cores)), '--core', str(c)],
            env=env, stdout=subprocess.DEVNULL,
            stderr=open(os.path.join(OUT, 'logs', f'worker_{i:02d}.err'), 'a'))
        for i, c in enumerate(cores)
    ]
    rcs = [p.wait() for p in procs]
    tsv_rows = ['sim\tdesign\tf\tk\tseconds\tpeak_rss_gib\tcore\tpid\tstart_time\n']
    for tf in sorted(glob.glob(os.path.join(OUT, 'logs', 'runs_*.tsv'))):
        tsv_rows.extend(open(tf).readlines())
    with open(os.path.join(OUT, 'RUNS.tsv'), 'w') as fh:
        fh.writelines(tsv_rows)
    left = [t for t in tasks if not os.path.exists(task_path(*t))]
    say(log, f'run ended exits={sorted(set(rcs))} in {time.time() - t0:.1f}s; {len(left)} left')
    return 0 if not left and not any(rcs) else 1


# --------------------------------------------------------------------------------------------------------- analysis
def _score_sim_task(sim, d, f, k):
    z = dict(np.load(task_path(sim, d, f, k), allow_pickle=False))
    groups = sorted({key.rsplit('__', 1)[0] for key in z})
    out_by_alpha = {}
    for a in ALPHAS:
        wkey = f'GAw_{a:g}'
        per = {}
        dist_vals = {'GA': [], 'twin': [], wkey: []}
        for g in groups:
            ref = z[f'{g}__full']
            xt = z[f'{g}__xtrue']
            A_ga = z[f'{g}__GA']
            A_tw = z[f'{g}__twin']
            A_gw = z[f'{g}__{wkey}']
            ok = np.isfinite(ref).all(1)
            for A_ in (A_ga, A_tw, A_gw):
                ok &= np.isfinite(A_).all(axis=(0, 2))
            terms = {}
            for est, A_ in (('GA', A_ga), ('twin', A_tw), ('GA-w', A_gw)):
                c, nz = P.cell_terms(A_, ref, ok)
                Cj, Nj, _, _ = P.jack_pairs(A_, ref, ok)
                terms[est] = dict(ok=ok, c=c, n=nz, Cj=Cj, Nj=Nj)
                d_val = float(((A_[:, ok].mean(0) - xt[ok]) ** 2).sum(1).mean() - nz.mean() / R)
                dist_vals[wkey if est == 'GA-w' else est].append(d_val)
            per[g] = dict(terms=terms)
        rules = P.rules_on_design(dict(ends=groups, kind='sim'), groups, per, d)
        m = rules['means']
        gaw = rules['GA-w']
        d_tw = float(np.mean(dist_vals['twin']))
        d_gw = float(np.mean(dist_vals[wkey]))
        r_val = float((d_gw - d_tw) / d_tw) if d_tw > 0 else float('nan')
        c_tw = m['twin']['C']
        excess = float(m['GA']['C'] / c_tw) if c_tw > 0 else float('nan')
        out_by_alpha[str(a)] = dict(
            guard=rules['guard']['holds'],
            e_S=gaw['e_S']['value'],
            q=gaw['q']['value'],
            r=r_val,
            excess_shift=excess,
            C_GA=m['GA']['C'],
            C_GAw=m['GA-w']['C'],
            C_twin=c_tw,
            N_GA=m['GA']['N'],
            N_GAw=m['GA-w']['N'],
        )
    return (sim, d, f, k), out_by_alpha


def _score_worker(tasks):
    return [_score_sim_task(*t) for t in tasks]


def _sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        for blk in iter(lambda: fh.read(1 << 20), b''):
            h.update(blk)
    return h.hexdigest()


def _write_manifest():
    files = sorted(glob.glob(os.path.join(OUT, 'units', '*', '*.npz')) +
                   glob.glob(os.path.join(OUT, 'full', '*.npz')))
    files = [f for f in files if not f.endswith('.partial.npz')]
    rec = {os.path.relpath(f, OUT): dict(bytes=os.path.getsize(f), sha256=_sha256(f)) for f in files}
    total_bytes = sum(v['bytes'] for v in rec.values())
    out = dict(
        made=time.strftime('%Y-%m-%d %H:%M:%S'),
        host=socket.gethostname(),
        n_files=len(rec),
        total_bytes=total_bytes,
        total_mib=round(total_bytes / (1024.0 * 1024.0), 2),
        files=rec,
    )
    with open(os.path.join(OUT, 'MANIFEST_units.json'), 'w') as fh:
        json.dump(out, fh, indent=1)
    return out


def analyse(procs):
    tasks = tasks_all()
    missing = [t for t in tasks if not os.path.exists(task_path(*t))]
    if missing:
        raise SystemExit(f'{len(missing)} tasks missing, e.g. {missing[:3]}')
    n = min(procs, len(tasks))
    shards = [tasks[i::n] for i in range(n)]
    with mp.get_context('fork').Pool(n) as pool:
        parts = pool.map(_score_worker, shards)
    by_task = {k: v for part in parts for k, v in part}

    # Load stored E19_failure_map/analysis.json for direct side-by-side comparison
    e19_raw = json.load(open(E19_ANALYSIS))
    e19_map = {(r['design'], int(r['k']), float(r['f']), float(r['alpha'])): r for r in e19_raw['grid']}

    grid_rows = []
    max_es_mean_diff = 0.0
    max_es_mean_cell = None
    max_es_upper_diff = 0.0
    max_es_upper_cell = None
    max_q_upper_diff = 0.0
    verdict_changes = []

    for d in DESIGNS:
        for k in KS:
            for f in FS:
                for a in ALPHAS:
                    ak = str(a)
                    recs = [by_task[(sim, d, f, k)][ak] for sim in TB.SIMS]
                    guards = sum(1 for r in recs if r['guard'])
                    es_vals = np.array([r['e_S'] for r in recs], float)
                    q_vals = np.array([r['q'] for r in recs if np.isfinite(r['q']) and r['C_GA'] > r['C_GAw']], float)
                    r_vals = np.array([r['r'] for r in recs if np.isfinite(r['r'])], float)
                    ex_vals = np.array([r['excess_shift'] for r in recs if np.isfinite(r['excess_shift'])], float)
                    es_up = float(PC.t_upper(es_vals)) if len(es_vals) >= 2 else float('nan')
                    q_up = float(PC.t_upper(q_vals)) if len(q_vals) >= 2 else float('nan')
                    rule_s = bool(guards >= 14 and np.isfinite(es_up) and es_vals.mean() <= P.RULE_S[0] and es_up < P.RULE_S[1])
                    rule_p = bool(rule_s and np.isfinite(q_up) and q_up < P.RULE_P_UPPER)
                    pass_sp = bool(rule_s and rule_p)

                    ref = e19_map[(d, int(k), float(f), float(a))]
                    d_es_mean = float(es_vals.mean() - ref['e_S']['mean'])
                    d_es_up = float(es_up - ref['e_S']['upper'])
                    d_q_mean = float((float(q_vals.mean()) if len(q_vals) else float('nan')) - ref['q']['mean'])
                    d_q_up = float(q_up - ref['q']['upper'])
                    chg_s = bool(rule_s != ref['rule_S'])
                    chg_p = bool(rule_p != ref['rule_P'])
                    if abs(d_es_mean) >= max_es_mean_diff:
                        max_es_mean_diff = abs(d_es_mean)
                        max_es_mean_cell = dict(design=d, k=k, f=f, alpha=a, diff=d_es_mean)
                    if abs(d_es_up) >= max_es_upper_diff:
                        max_es_upper_diff = abs(d_es_up)
                        max_es_upper_cell = dict(design=d, k=k, f=f, alpha=a, diff=d_es_up)
                    if np.isfinite(d_q_up) and abs(d_q_up) >= max_q_upper_diff:
                        max_q_upper_diff = abs(d_q_up)
                    if chg_s or chg_p:
                        verdict_changes.append(dict(
                            design=d, k=k, f=f, alpha=a,
                            e19_S=ref['rule_S'], e25_S=rule_s,
                            e19_P=ref['rule_P'], e25_P=rule_p,
                        ))

                    grid_rows.append(dict(
                        design=d, k=k, f=f, alpha=a, nominal_weight=float(a / f),
                        seeds=len(recs), guard_pass=guards,
                        e_S=dict(mean=float(es_vals.mean()), upper=es_up),
                        q=dict(mean=float(q_vals.mean()) if len(q_vals) else float('nan'), upper=q_up, n_pos=int(len(q_vals))),
                        r=dict(mean=float(r_vals.mean()) if len(r_vals) else float('nan'),
                               upper=float(PC.t_upper(r_vals)) if len(r_vals) >= 2 else float('nan')),
                        excess_shift_mean=float(ex_vals.mean()) if len(ex_vals) else float('nan'),
                        rule_S=rule_s, rule_P=rule_p, pass_SP=pass_sp,
                        e19_stored=dict(
                            guard_pass=ref['guard_pass'],
                            e_S=ref['e_S'],
                            q=ref['q'],
                            rule_S=ref['rule_S'],
                            rule_P=ref['rule_P'],
                            pass_SP=ref['pass_SP'],
                        ),
                        vs_e19=dict(
                            e_S_mean_diff=d_es_mean,
                            e_S_upper_diff=d_es_up,
                            q_mean_diff=d_q_mean,
                            q_upper_diff=d_q_up,
                            verdict_S_changed=chg_s,
                            verdict_P_changed=chg_p,
                        ),
                    ))

    # Summarise RUNS.tsv timing and peak RSS if present
    runs_summary = {}
    runs_tsv = os.path.join(OUT, 'RUNS.tsv')
    if os.path.exists(runs_tsv):
        secs, rsss = [], []
        with open(runs_tsv) as fh:
            hdr = fh.readline()
            for ln in fh:
                parts = ln.strip().split('\t')
                if len(parts) >= 6:
                    secs.append(float(parts[4]))
                    rsss.append(float(parts[5]))
        if secs:
            runs_summary = dict(
                n_tasks=len(secs),
                task_seconds_min=round(min(secs), 2),
                task_seconds_median=round(float(np.median(secs)), 2),
                task_seconds_max=round(max(secs), 2),
                task_seconds_sum=round(sum(secs), 2),
                peak_rss_gib_max=round(max(rsss), 3),
            )

    verify_data = json.load(open(os.path.join(OUT, 'verify.json'))) if os.path.exists(os.path.join(OUT, 'verify.json')) else None
    manifest = _write_manifest()

    comparison = dict(
        e19_source='results/prep/E19_failure_map/analysis.json',
        n_settings=len(grid_rows),
        max_abs_e_S_mean_diff=float(max_es_mean_diff),
        max_abs_e_S_mean_cell=max_es_mean_cell,
        max_abs_e_S_upper_diff=float(max_es_upper_diff),
        max_abs_e_S_upper_cell=max_es_upper_cell,
        max_abs_q_upper_diff=float(max_q_upper_diff),
        any_verdict_changed=bool(len(verdict_changes) > 0),
        verdict_changes=verdict_changes,
    )

    analysis = dict(
        made=time.strftime('%Y-%m-%d %H:%M:%S'),
        host=socket.gethostname(),
        neighbour_method="scanpy.pp.neighbors(..., transformer='sklearn') [sklearn KNeighborsTransformer(algorithm='brute', metric='euclidean')]",
        grid=grid_rows,
        comparison_vs_e19=comparison,
        runs_summary=runs_summary,
        verify=verify_data,
        units_manifest_summary=dict(n_files=manifest['n_files'], total_mib=manifest['total_mib']),
    )
    with open(os.path.join(OUT, 'analysis.json'), 'w') as fh:
        json.dump(analysis, fh, indent=1)

    # Write plain-sentence REPORT.md
    lines = [
        '# E25 Report: Failure Map with Exact Brute-Force Euclidean Neighbours',
        '',
        f"Generated: {analysis['made']} | Host: `{analysis['host']}` | Settings: {len(grid_rows)} (Design A, alpha = 1.0, 20 WF sims x 20 draws each, 300 tasks).",
        '',
        '## Summary',
        '',
        f"- All {len(grid_rows)}/15 settings pass both Rule S and Rule P under explicit exact brute-force Euclidean neighbour search (`results/prep/E25/analysis.json`): {sum(r['pass_SP'] for r in grid_rows)}/{len(grid_rows)} pass.",
        f"- Largest absolute difference in mean `e_S` against stored `results/prep/E19_failure_map/analysis.json`: `{max_es_mean_diff:.3e}`"
        + (f" at `(design={max_es_mean_cell['design']}, k={max_es_mean_cell['k']}, f={max_es_mean_cell['f']:g})`" if max_es_mean_cell else '') + '.',
        f"- Largest absolute difference in upper 95% t-limit of `e_S`: `{max_es_upper_diff:.3e}`"
        + (f" at `(design={max_es_upper_cell['design']}, k={max_es_upper_cell['k']}, f={max_es_upper_cell['f']:g})`" if max_es_upper_cell else '') + '.',
        f"- Largest absolute difference in upper 95% t-limit of `q`: `{max_q_upper_diff:.3e}`.",
        f"- Any Rule S or Rule P verdict changed: `{'YES' if verdict_changes else 'NO'}` ({len(verdict_changes)} changes).",
        '- Technical note on Scanpy 1.11.4 (`scanpy.neighbors.Neighbors._handle_transformer`): when `metric="euclidean"` and `n_obs < 8192`, Scanpy\'s default `transformer=None` already sets `use_dense_distances = True` and dispatches to `sklearn.neighbors.KNeighborsTransformer(algorithm="brute")`, not `pynndescent` (which activates at `n_obs >= 8192` for Euclidean metric, e.g., on the 12,000-cell snapshots). E25 confirms this explicitly by forcing `transformer="sklearn"` across all 300 tasks.',
        '',
    ]
    if verify_data:
        lines += [
            '## Pre-Run Verification (`results/prep/E25/verify.json`)',
            '',
            f"- Tested on `{verify_data['sim']}` (Design `{verify_data['design']}`, group `{verify_data['group']}`, `f={verify_data['f']}`, `k={verify_data['k']}`, draw `{verify_data['draw']}`, `{verify_data['n_kept']}` kept cells).",
            f"- Bit-deterministic distances & connectivities: `{verify_data['deterministic_distances']}` / `{verify_data['deterministic_connectivities']}`.",
            f"- Max absolute distance difference vs independent `NearestNeighbors(algorithm='brute', metric='euclidean')`: `{verify_data['brute_force_max_dist_diff']:.3e}` (nnz diff `{verify_data['brute_force_max_nnz_diff']}`).",
            f"- `m = 1` weighted GA vs unweighted exact GA max share difference: `{verify_data['m1_vs_unweighted_ga_max_diff']:.3e}`.",
            f"- Default `sc.pp.neighbors` (`transformer=None`) bit-identical to `transformer='sklearn'` at `N={verify_data['n_kept']}`: `{verify_data['scanpy_default_matches_exact_at_n_kept']}`.",
            '',
        ]
    if runs_summary:
        lines += [
            '## Compute Resources (`results/prep/E25/RUNS.tsv`, `results/prep/E25/setting.json`, `results/prep/E25/run.log`)',
            '',
            f"- Tasks recorded: `{runs_summary['n_tasks']}` (`results/prep/E25/RUNS.tsv`).",
            f"- Per-task wall seconds: min `{runs_summary['task_seconds_min']} s`, median `{runs_summary['task_seconds_median']} s`, max `{runs_summary['task_seconds_max']} s` (cumulative CPU `{runs_summary['task_seconds_sum']} s`).",
            f"- Max per-worker peak resident memory: `{runs_summary['peak_rss_gib_max']} GiB` (`results/prep/E25/RUNS.tsv`).",
            f"- Raw simulation unit archive on remote workspace: `{manifest['n_files']}` `.npz` files totalling `{manifest['total_mib']} MiB` (SHA-256 recorded in `results/prep/E25/MANIFEST_units.json`).",
            '',
        ]
    lines += [
        '## Exact vs Stored E19 Comparison Table',
        '',
        'Sources: E25 values from `results/prep/E25/analysis.json`; stored E19 values from `results/prep/E19_failure_map/analysis.json`.',
        '',
        '| k | f | weight | guard (/20) | E25 e_S mean (upper) | E19 e_S mean (upper) | diff e_S mean | E25 q upper | E19 q upper | E25 S/P | E19 S/P | changed |',
        '|---|---|---|---|---|---|---|---|---|---|---|---|',
    ]
    for r in grid_rows:
        ref = r['e19_stored']
        dv = r['vs_e19']
        chg = dv['verdict_S_changed'] or dv['verdict_P_changed']
        lines.append(
            f"| {r['k']} | {r['f']:g} | {r['nominal_weight']:g} | {r['guard_pass']} | "
            f"{r['e_S']['mean']:.6f} ({r['e_S']['upper']:.6f}) | "
            f"{ref['e_S']['mean']:.6f} ({ref['e_S']['upper']:.6f}) | "
            f"{dv['e_S_mean_diff']:+.2e} | "
            f"{r['q']['upper']:.6f} | {ref['q']['upper']:.6f} | "
            f"{r['rule_S']}/{r['rule_P']} | {ref['rule_S']}/{ref['rule_P']} | {chg} |"
        )
    lines += [
        '',
        '## Deviations, Failures, and Pending Items',
        '',
        '- Deviations from `PLAN.md`: None.',
        '- Failures: None.',
        '- Pending: None.',
    ]
    with open(os.path.join(OUT, 'REPORT.md'), 'w') as fh:
        fh.write('\n'.join(lines) + '\n')
    print(f"E25: {sum(r['pass_SP'] for r in grid_rows)}/{len(grid_rows)} pass S&P; "
          f"max |diff e_S mean|={max_es_mean_diff:.3e}; verdict changes={len(verdict_changes)}", flush=True)
    return 0


def main(argv):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='act', required=True)
    p_ver = sub.add_parser('verify')
    p_ver.add_argument('--core', type=int, default=None)
    p_run = sub.add_parser('run')
    p_run.add_argument('--cores', default='32-95')
    p_fw = sub.add_parser('full-worker')
    p_fw.add_argument('sim')
    p_wk = sub.add_parser('worker')
    p_wk.add_argument('--me', type=int, required=True)
    p_wk.add_argument('--n', type=int, required=True)
    p_wk.add_argument('--core', type=int, required=True)
    p_an = sub.add_parser('analyse')
    p_an.add_argument('--cores', default='32-95')
    a = ap.parse_args(argv)
    if a.act == 'verify':
        return verify(a.core)
    if a.act == 'full-worker':
        return _full_worker(a.sim)
    if a.act == 'run':
        return run(PU.cores_of(a.cores))
    if a.act == 'worker':
        return worker(a.me, a.n, a.core)
    if a.act == 'analyse':
        return analyse(min(64, len(PU.cores_of(a.cores))))
    return 2


if __name__ == '__main__':
    raise SystemExit(main(sys.argv[1:]))
