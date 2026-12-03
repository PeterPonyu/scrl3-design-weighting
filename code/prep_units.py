"""Analyses after the confirmation (PREP_PROTOCOL.md): exploratory units on the confirmation bundles.

  prepare [--out DIR] <ds>...          bundles (cached, with the start and day fields), each dataset's full snapshot with
                                       exact neighbours (GA, CR-CK, CR-PT and the 50 components) and the task list
  run --cores 0-19 [--threads 1] <ds>  one worker per core group under parallel_units.CONTRACT; waits for all
  worker ...                           started by run
  threads                              E0: six units at 1 and at 4 threads, compared (must agree to 1e-10)
  analyse                              section 4.6's rules per analysis, family and dataset, and across datasets
  e8                                   the in-vivo stated design, varied (a 9 x 9 table)

A task is one thinning (dataset, gate, fate, draw). It computes the unweighted estimate and the twin once, and the
weighted estimate for each weighting that shares the thinning. It then writes, for every analysis and estimator family
it feeds, a unit and a twin in protocol_b's layout:
<out>/<analysis>/<family>/<ds>/units/A_<fate>_<f>_<draw>.npz, keys keep, read, GA (the family's unweighted estimate)
and GA-w (its weighted one); the twin's file holds GA (the family's estimate on the twin). Each such folder's full.npz
holds the family's estimate on the full snapshot under GA, so protocol_b.summarise_design and rules_on_design apply
unchanged.

Everything is protocol_b's except:
- exact neighbours (scanpy with transformer='sklearn');
- the gates of E4 and E5;
- the weights of E2;
- the CellRank kernels of E6 (T'_ij proportional to T_ij m_j);
- E7 and E8.
Nothing under results/protocol/ is read for its outcomes or written.
"""
import argparse
import fcntl
import glob
import json
import os
import pickle
import socket
import subprocess
import sys
import time
import warnings

import numpy as np
import scipy.sparse as sp

warnings.filterwarnings('ignore')
HERE = os.path.dirname(os.path.abspath(__file__))
FOLDER = os.path.dirname(HERE)
sys.path.insert(0, HERE)
OUT = os.path.join(FOLDER, 'results', 'prep')
DATASETS = ('invivo', 'cytokine', 'ctm_lsk', 'ctm_iep', 'crest', 'cordblood', 'rodriguez')
TIER1 = ('invivo', 'cytokine', 'ctm_lsk', 'ctm_iep', 'crest', 'cordblood')
R = 6
W5 = 5
# gate -> thinning fraction, extra cells in the gate, and the analyses it feeds: analysis -> (weighting, weight)
GATES = {
    'f0.2': dict(f=0.2, extra=None, feeds={'E1': ('label', 5), 'E9_pca': ('label', 5, 'pca'),
                                           'E9_lists': ('label', 5, 'lists'), 'E9_walk': ('label', 5, 'walk')}),
    'f0.1': dict(f=0.1, extra=None, feeds={'E2_0.5': ('label', 5), 'E3_0.1': ('label', 10)}),
    'f0.15': dict(f=0.15, extra=None, feeds={'E2_0.75': ('label', 5)}),
    'f0.25': dict(f=0.25, extra=None, feeds={'E2_1.25': ('label', 5)}),
    'f0.3': dict(f=0.3, extra=None, feeds={'E2_1.5': ('label', 5)}),
    'f0.5': dict(f=0.5, extra=None, feeds={'E3_0.5': ('label', 2)}),
    'imp0.9': dict(f=0.2, extra=('impure', 0.9), feeds={'E4_0.9': ('label', 5)}),
    'imp0.8': dict(f=0.2, extra=('impure', 0.8), feeds={'E4_0.8': ('label', 5)}),
    'cross0.25': dict(f=0.2, extra=('cross', 0.25), feeds={'E5_0.25_label': ('label', 5), 'E5_0.25_gate': ('gate', 5)}),
    'cross0.5': dict(f=0.2, extra=('cross', 0.5), feeds={'E5_0.5_label': ('label', 5), 'E5_0.5_gate': ('gate', 5)}),
    # after the round-2 review (PREP_PROTOCOL.md): E1's thinnings again (the same seeds and masks)
    'f0.2x': dict(f=0.2, extra=None, feeds={
        'E12_walk_pca': ('label', 5, 'walk+pca'), 'E12_walk_lists': ('label', 5, 'walk+lists'),
        'E12_pca_lists': ('label', 5, 'pca+lists'),
        'E13_0.5': ('label', 2.5, 'frac'), 'E13_0.75': ('label', 3.75, 'frac'), 'E13_1.0': ('label', 5.0, 'frac'),
        'E13_1.25': ('label', 6.25, 'frac'), 'E13_1.5': ('label', 7.5, 'frac'),
        'E15': ('label', 5, 'tmd')}),
}
FAMILIES = {'E1': ('GA', 'CR-CK', 'CR-PT'), 'E15': ('TMD',)}          # every other analysis: GA only
E8_NM = (5, 10, 20)
E8_ERY = (1, 2, 3)


def families_of(analysis):
    return FAMILIES.get(analysis, ('GA',))


def say(path, text):
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {text}"
    with open(path, 'a') as fh:
        fh.write(line + '\n')
    print(line, flush=True)


# ------------------------------------------------------------------------------------------------------- estimators
def neighbours_exact(pcs):
    """protocol_b's neighbour graph (test_b.neighbours) with the exact search: same inputs (float32 components), same
    15 neighbours and UMAP connectivities."""
    import anndata as ad
    import scanpy as sc
    a = ad.AnnData(np.zeros((len(pcs), 1), np.float32))
    a.obsm['X_pca'] = np.asarray(pcs, np.float32)
    sc.pp.neighbors(a, n_neighbors=15, n_pcs=pcs.shape[1], use_rep='X_pca', random_state=0, transformer='sklearn')
    return a.obsp['distances'].tocsr(), a.obsp['connectivities'].tocsr()


def dpt_of(pcs, Dm, conn, start):
    """The harness's pseudotime (benchmark/confirm/inputs.py): 15 diffusion components, the root the start cell
    nearest the start cells' mean in the components, DPT; cells it does not reach take the largest value."""
    import anndata as ad
    import scanpy as sc
    a = ad.AnnData(np.zeros((len(pcs), 1), np.float32))
    a.obsm['X_pca'] = np.asarray(pcs, np.float32)
    a.obsp['distances'] = Dm
    a.obsp['connectivities'] = conn
    a.uns['neighbors'] = dict(connectivities_key='connectivities', distances_key='distances',
                              params=dict(n_neighbors=15, method='umap', use_rep='X_pca', n_pcs=pcs.shape[1]))
    sc.tl.diffmap(a, n_comps=15)
    st = np.flatnonzero(start)
    root = int(st[np.argmin(((pcs[st] - pcs[st].mean(0)) ** 2).sum(1))])
    a.uns['iroot'] = root
    sc.tl.dpt(a)
    d = a.obs['dpt_pseudotime'].to_numpy(float).copy()
    fin = np.isfinite(d)
    d[~fin] = d[fin].max()
    return d


def pt_transition(Dm, conn, pt):
    """CellRank's pseudotime kernel at its defaults, as the benchmark's CellRank entrant uses it."""
    import anndata as ad
    import cellrank as cr
    a = ad.AnnData(np.zeros((conn.shape[0], 1), np.float32))
    a.obs_names = [f'c{i}' for i in range(conn.shape[0])]
    a.obsp['connectivities'] = conn
    a.obsp['distances'] = Dm
    a.obs['dpt_pseudotime'] = pt
    k = cr.kernels.PseudotimeKernel(a, time_key='dpt_pseudotime').compute_transition_matrix()
    return sp.csr_matrix(k.transition_matrix)


def col_weighted(T, m):
    """T'_ij proportional to T_ij m_j (the solver normalises each row)."""
    return (sp.csr_matrix(T) @ sp.diags(np.asarray(m, float))).tocsr()


def lists_cut(Dm, m, k=15):
    """test_b.weighted_lists without its walk weights: each list cut where the summed weight reaches k - 1, the lists
    joined either way, every edge of weight 1 (the ablation's 'lists' part alone)."""
    Dm = Dm.tocsr()
    rows, cols = [], []
    for i in range(Dm.shape[0]):
        js = Dm.indices[Dm.indptr[i]:Dm.indptr[i + 1]]
        ds = Dm.data[Dm.indptr[i]:Dm.indptr[i + 1]]
        o = np.argsort(ds, kind='stable')
        js = js[o][ds[o] > 0]
        r = int(np.searchsorted(np.cumsum(m[js]), k - 1)) + 1
        rows.append(np.full(len(js[:r]), i))
        cols.append(js[:r])
    r, c = np.concatenate(rows), np.concatenate(cols)
    A = sp.csr_matrix((np.ones(len(r)), (r, c)), shape=Dm.shape)
    return ((A + A.T) > 0).astype(float).tocsr()


def pcs_frac(B, kidx, w):
    """50 components from the weighted covariance (E13): rows centred on the weighted mean and scaled by sqrt(w), the
    leading right singular vectors by ARPACK (seed 0), every kept cell read once. For whole-number weights this is what
    replication computes."""
    from scipy.sparse.linalg import svds, LinearOperator
    X = sp.csr_matrix(B['X'][kidx], dtype=np.float64)
    w = np.asarray(w, float)
    sw = np.sqrt(w)
    mu = np.asarray(X.multiply(w[:, None]).sum(0)).ravel() / w.sum()
    n, g = X.shape

    def mv(v):
        v = np.asarray(v, float).ravel()
        return sw * (X @ v - mu @ v)

    def rmv(u):
        y = sw * np.asarray(u, float).ravel()
        return X.T @ y - mu * y.sum()
    A = LinearOperator((n, g), matvec=mv, rmatvec=rmv, dtype=np.float64)
    v0 = np.random.default_rng(0).uniform(-1, 1, min(n, g))
    _, S, Vt = svds(A, k=50, solver='arpack', v0=v0)
    Vt = Vt[np.argsort(-S)]
    return np.asarray(X @ Vt.T, np.float64) - (mu @ Vt.T)[None, :]


def tmd_kernel(conn, m=None):
    """Target-measure diffusion on the graph's connectivities K (E15): moves by K_ij q_j^(-1/2), times m_j^(1/2) with
    design weights, q_j = sum_i K_ij the sampling density (the solver normalises each row)."""
    K = sp.csr_matrix(conn, dtype=float)
    q = np.asarray(K.sum(0)).ravel()
    s = np.where(q > 0, q, 1.0) ** -0.5
    if m is not None:
        s = s * np.sqrt(np.asarray(m, float))
    return (K @ sp.diags(s)).tocsr()


def estimates(B, kidx, weightings, families, start):
    """Unweighted estimates of each family on the kept cells kidx, and for each weighting (name -> (weight per kept
    cell, mode)) the weighted ones. Mode 'all' is GA-w (weights in the components, the lists and the walk); the
    ablation's 'pca', 'lists' and 'walk' put them in one part only (GA family only). Returns {family: H},
    {name: {family: H}}."""
    import protocol_b as P
    import test_b as TB
    import jumplib as J
    end_of = B['end_of'][kidx]
    K = len(B['ends'])
    pc0 = P.pcs(B, kidx, np.ones(len(kidx), int), 'fixed')
    Dm, conn = neighbours_exact(pc0)
    out = {'GA': J.solve(J.sym_binary(Dm), end_of, K).H}
    pt = None
    if 'CR-CK' in families:
        out['CR-CK'] = J.solve(TB.ck_transition(Dm, conn), end_of, K).H
    if 'CR-PT' in families:
        pt = dpt_of(pc0, Dm, conn, start[kidx])
        out['CR-PT'] = J.solve(pt_transition(Dm, conn, pt), end_of, K).H
    if 'TMD' in families:
        out['TMD'] = J.solve(tmd_kernel(conn), end_of, K).H
    wout = {}
    for name, (m, mode) in weightings.items():
        m = np.asarray(m, float)
        if mode == 'tmd':
            wout[name] = {'TMD': J.solve(tmd_kernel(conn, m), end_of, K).H}
            continue
        if mode == 'lists':
            wout[name] = {'GA': J.solve(lists_cut(Dm, m), end_of, K).H}
            continue
        if mode == 'walk':
            wout[name] = {'GA': J.solve(col_weighted(J.sym_binary(Dm), m), end_of, K).H}
            continue
        if mode == 'walk+lists':
            wout[name] = {'GA': J.solve(TB.weighted_lists(Dm, m), end_of, K).H}
            continue
        if mode == 'frac':
            pcw = pcs_frac(B, kidx, m)
        else:
            mi = np.rint(m).astype(int)
            assert np.allclose(m, mi), 'replication needs whole-number weights'
            pcw = P.pcs(B, kidx, mi, 'fixed')
        Dw, cw = neighbours_exact(pcw)
        if mode == 'pca':
            wout[name] = {'GA': J.solve(J.sym_binary(Dw), end_of, K).H}
            continue
        if mode == 'walk+pca':
            wout[name] = {'GA': J.solve(col_weighted(J.sym_binary(Dw), m), end_of, K).H}
            continue
        if mode == 'pca+lists':
            wout[name] = {'GA': J.solve(lists_cut(Dw, m), end_of, K).H}
            continue
        r = {'GA': J.solve(TB.weighted_lists(Dw, m), end_of, K).H}
        if mode == 'frac':
            wout[name] = r
            continue
        if 'CR-CK' in families:
            r['CR-CK'] = J.solve(col_weighted(TB.ck_transition(Dw, cw), m), end_of, K).H
        if 'CR-PT' in families:
            r['CR-PT'] = J.solve(col_weighted(pt_transition(Dw, cw, pt), m), end_of, K).H
        wout[name] = r
    return out, wout


# ------------------------------------------------------------------------------------------------------------ gates
def gate_cells(B, full, fate, extra):
    """The fate's end population E (scored cells never in it) and the gate's extra cells X."""
    import protocol_b as P
    n = B['n']
    scored = np.zeros(n, bool)
    scored[B['scored']] = True
    k = B['ends'].index(fate)
    E = np.flatnonzero((B['end_of'] == k) & ~scored)
    if extra is None:
        return E, np.array([], int)
    kind, level = extra
    if kind == 'impure':
        pool = np.flatnonzero((B['end_of'] != k) & ~scored)
        nx = int(round(len(E) * (1 - level) / level))
        rng = np.random.default_rng(P.seed_of(B['name'], 'impure', level, fate))
        return E, np.sort(rng.choice(pool, min(nx, len(pool)), replace=False))
    if kind == 'cross':
        from sklearn.neighbors import NearestNeighbors
        pool = np.flatnonzero((B['end_of'] == -1) & ~scored)
        nx = min(int(round(len(E) * level)), len(pool))
        d, _ = NearestNeighbors(n_neighbors=1).fit(full['pcs'][E]).kneighbors(full['pcs'][pool])
        order = np.lexsort((pool, d[:, 0]))
        return E, np.sort(pool[order[:nx]])
    raise ValueError(kind)


def thin_gate(B, full, fate, draw, gate):
    """Kept mask, kept cells of the gate, E and the read (scored) cells. With no extra cells this is protocol_b.thin
    for design A exactly (the same seed and permutation)."""
    import protocol_b as P
    spec = GATES[gate]
    E, X = gate_cells(B, full, fate, spec['extra'])
    G = E if spec['extra'] is None else np.sort(np.concatenate([E, X]))
    rng = np.random.default_rng(P.seed_of(B['name'], 'A', fate, draw))
    kept = rng.permutation(G)[:int(round(spec['f'] * len(G)))]
    keep = np.ones(B['n'], bool)
    keep[G] = False
    keep[kept] = True
    read = np.asarray(B['scored'])
    assert keep[read].all()
    return keep, kept, E, read


def run_task(B, full, t):
    """One thinning: {analysis: {family: (unit, twin)}}."""
    import protocol_b as P
    spec = GATES[t['gate']]
    keep, kept, E, read = thin_gate(B, full, t['fate'], t['draw'], t['gate'])
    kidx = np.flatnonzero(keep)
    fams = sorted({f for a in spec['feeds'] for f in families_of(a)})
    weightings = {}
    inE = np.isin(kept, E)
    for a, feed in spec['feeds'].items():
        how, w = feed[0], feed[1]
        m = np.ones(B['n'], float)
        m[kept[inE] if how == 'label' else kept] = w
        weightings[a] = (m[kidx], feed[2] if len(feed) > 2 else 'all')
    start = B['is_start']
    est, west = estimates(B, kidx, weightings, fams, start)
    pos = np.full(B['n'], -1)
    pos[kidx] = np.arange(len(kidx))
    u = dict(design='A', group=t['fate'], f=spec['f'], draw=t['draw'])
    tk = P.twin_keep(B, u, int(keep.sum()), read)
    tidx = np.flatnonzero(tk)
    test, _ = estimates(B, tidx, {}, fams, start)
    tpos = np.full(B['n'], -1)
    tpos[tidx] = np.arange(len(tidx))
    res = {}
    for a in spec['feeds']:
        res[a] = {}
        for fam in families_of(a):
            unit = dict(keep=keep, read=read, GA=est[fam][pos[read]], **{'GA-w': west[a][fam][pos[read]]})
            twin = dict(keep=tk, read=read, GA=test[fam][tpos[read]])
            res[a][fam] = (unit, twin)
    return res


def task_paths(out, t):
    import protocol_b as P
    spec = GATES[t['gate']]
    u = dict(design='A', group=t['fate'], f=spec['f'], draw=t['draw'])
    paths = []
    for a in spec['feeds']:
        for fam in families_of(a):
            d = os.path.join(out, a, fam, t['ds'], 'units')
            paths.append((a, fam, os.path.join(d, P.unit_name(u) + '.npz'),
                          os.path.join(d, P.unit_name(u, twin=True) + '.npz')))
    return paths


def task_done(out, t):
    return all(os.path.exists(p) and os.path.exists(q) for _, _, p, q in task_paths(out, t))


# ---------------------------------------------------------------------------------------------------------- prepare
def load_bundle(out, ds):
    with open(os.path.join(out, 'bundles', f'{ds}.pkl'), 'rb') as fh:
        return pickle.load(fh)


def prepare(out, datasets):
    import protocol_b as P
    import protocol_adapter as AD
    import parallel_units as PU
    os.makedirs(os.path.join(out, 'bundles'), exist_ok=True)
    log = os.path.join(out, 'prep.log')
    tasks = []
    for ds in datasets:
        path = os.path.join(out, 'bundles', f'{ds}.pkl')
        if not os.path.exists(path):
            t0 = time.time()
            B = AD.bundle(ds)
            import pandas as pd
            obs = pd.read_csv(os.path.join(AD.folder_of(ds), 'obs.csv'), dtype={'day': str, 'state': str})
            assert len(obs) == B['n']
            B['is_start'] = obs['is_start'].astype(str).str.lower().isin(('1', 'true')).to_numpy()
            B['day'] = obs['day'].astype(str).to_numpy()
            with open(path + '.partial', 'wb') as fh:
                pickle.dump(B, fh, protocol=pickle.HIGHEST_PROTOCOL)
            os.replace(path + '.partial', path)
            say(log, f'{ds}: bundle written ({time.time() - t0:.0f} s, sha256 {PU.sha256(path)[:16]})')
        B = load_bundle(out, ds)
        fpath = os.path.join(out, ds, 'full.npz')
        if not os.path.exists(fpath):
            t0 = time.time()
            os.makedirs(os.path.dirname(fpath), exist_ok=True)
            idx = np.arange(B['n'])
            pcs = P.pcs(B, idx, np.ones(B['n'], int), 'fixed')
            est, _ = estimates(B, idx, {}, ('GA', 'CR-CK', 'CR-PT'), B['is_start'])
            np.savez_compressed(fpath + '.partial.npz', pcs=pcs, **est)
            os.replace(fpath + '.partial.npz', fpath)
            say(log, f'{ds}: full snapshot ({time.time() - t0:.0f} s)')
        full = dict(np.load(fpath))
        if 'TMD' not in full:                                   # E15, added after the first runs: the same graph
            import jumplib as J
            _, conn = neighbours_exact(full['pcs'])
            full['TMD'] = J.solve(tmd_kernel(conn), B['end_of'], len(B['ends'])).H
            np.savez_compressed(fpath + '.partial.npz', **full)
            os.replace(fpath + '.partial.npz', fpath)
            say(log, f'{ds}: TMD added to the full snapshot')
        for gate, spec in GATES.items():
            for a in spec['feeds']:
                for fam in families_of(a):
                    d = os.path.join(out, a, fam, ds, 'units')
                    os.makedirs(d, exist_ok=True)
                    fp = os.path.join(d, 'full.npz')
                    if not os.path.exists(fp):
                        np.savez_compressed(fp, GA=full[fam])
        tasks += [dict(ds=ds, gate=g, fate=f, draw=s) for g in GATES for f in B['ends'] for s in range(R)]
    old = []
    tp = os.path.join(out, 'tasks.json')
    if os.path.exists(tp):
        with open(tp) as fh:
            old = json.load(fh)['tasks']
    keyset = {json.dumps(t, sort_keys=True) for t in old}
    tasks = old + [t for t in tasks if json.dumps(t, sort_keys=True) not in keyset]
    with open(tp, 'w') as fh:
        json.dump(dict(tasks=tasks, R=R, gates=GATES), fh, indent=0)
    say(log, f'prepare: {len(tasks)} tasks listed')
    return 0


# ----------------------------------------------------------------------------------------------------------- worker
def worker(out, me, n, datasets, gates):
    from machine import heavy_window
    with open(os.path.join(out, 'tasks.json')) as fh:
        tasks = [t for t in json.load(fh)['tasks'] if t['ds'] in datasets and (not gates or t['gate'] in gates)]
    order = tasks[me::n] + [t for i, t in enumerate(tasks) if i % n != me]
    log = os.path.join(out, 'logs', f'worker_{me:02d}.log')
    cache, done = {}, 0
    for t in order:
        if task_done(out, t):
            continue
        lock = os.path.join(out, 'locks', f"{t['ds']}__{t['gate']}__{t['fate'].replace('/', '_')}__{t['draw']}.lock")
        try:
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            continue
        try:
            if task_done(out, t):
                continue
            alive = heavy_window()
            if alive:
                say(log, f'stopped before {t}: the heavy window is open')
                return 3
            if t['ds'] not in cache:
                cache[t['ds']] = (load_bundle(out, t['ds']), dict(np.load(os.path.join(out, t['ds'], 'full.npz'))))
            B, full = cache[t['ds']]
            t0 = time.time()
            try:
                res = run_task(B, full, t)
            except Exception:                                                  # logged; the next task goes on
                import traceback
                say(log, f"FAILED {t['ds']} {t['gate']} {t['fate']} {t['draw']}: "
                         f"{traceback.format_exc().strip().splitlines()[-1]}")
                with open(os.path.join(out, 'logs', f'worker_{me:02d}.err'), 'a') as fh:
                    fh.write(traceback.format_exc())
                continue
            for a, fam, path, tpath in task_paths(out, t):
                os.makedirs(os.path.dirname(path), exist_ok=True)              # a fate name holding '/': the unit's
                os.makedirs(os.path.dirname(tpath), exist_ok=True)             # folder and the twin's (TA_...)
                unit, twin = res[a][fam]
                np.savez_compressed(path + '.partial.npz', **unit)
                np.savez_compressed(tpath + '.partial.npz', **twin)
                os.replace(path + '.partial.npz', path)
                os.replace(tpath + '.partial.npz', tpath)
            done += 1
            say(log, f"{t['ds']} {t['gate']} {t['fate']} {t['draw']}: {time.time() - t0:.1f} s")
        finally:
            os.close(fd)
            os.remove(lock)
    say(log, f'worker {me}: done, {done} tasks')
    return 0


def run(out, datasets, cores, threads, gates):
    import parallel_units as PU
    for d in ('logs', 'locks'):
        os.makedirs(os.path.join(out, d), exist_ok=True)
    log = os.path.join(out, 'prep.log')
    held = open(os.path.join(out, '.run.lock'), 'w')
    try:
        fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        say(log, 'another run holds this folder: not started')
        return 1
    diff = PU.check_setting(out, threads)
    if diff:
        say(log, f'not started: this folder was made at another setting {diff}')
        return 1
    for p in glob.glob(os.path.join(out, 'locks', '*.lock')):
        os.remove(p)
    groups = [cores[i:i + threads] for i in range(0, len(cores) - threads + 1, threads)]
    with open(os.path.join(out, 'tasks.json')) as fh:
        tasks = [t for t in json.load(fh)['tasks'] if t['ds'] in datasets and (not gates or t['gate'] in gates)]
    todo = [t for t in tasks if not task_done(out, t)]
    say(log, f'run: {len(todo)} of {len(tasks)} tasks on {", ".join(datasets)}, {len(groups)} workers of {threads} '
             f'thread(s), host {socket.gethostname()}')
    t0 = time.time()
    env = PU.contract_env(threads)
    procs = [subprocess.Popen(['taskset', '-c', ','.join(map(str, g)), sys.executable, '-I', '-B',
                               os.path.abspath(__file__), 'worker', '--out', out, '--me', str(i), '--n',
                               str(len(groups)), '--gates', ','.join(gates), *datasets],
                              env=env, stdout=subprocess.DEVNULL,
                              stderr=open(os.path.join(out, 'logs', f'worker_{i:02d}.err'), 'a'))
             for i, g in enumerate(groups)]
    rcs = [p.wait() for p in procs]
    left = [t for t in tasks if not task_done(out, t)]
    say(log, f'run: workers ended (exits {sorted(set(rcs))}) after {time.time() - t0:.0f} s; {len(left)} tasks left')
    return 0 if not left and not any(rcs) else 1


# ------------------------------------------------------------------------------------------------------------- E0
def threads_check(out):
    """E0: six tasks (gate f0.2, draw 0, the first three fates of invivo and cordblood) at 1 and 4 threads, in two
    separate folders, every array compared."""
    import parallel_units as PU
    pick = []
    for ds in ('invivo', 'cordblood'):
        B = load_bundle(out, ds)
        pick += [dict(ds=ds, gate='f0.2', fate=f, draw=0) for f in B['ends'][:3]]
    res = {}
    for T in (1, 4):
        d = os.path.join(out, 'e0', f't{T}')
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, 'tasks.json'), 'w') as fh:
            json.dump(dict(tasks=pick), fh)
        code = ('import sys, json, numpy as np, pickle; sys.path.insert(0, %r); import prep_units as U; '
                't = json.load(open(%r))["tasks"]; out = %r; d = %r\n'
                'for x in t:\n'
                '    B = U.load_bundle(out, x["ds"]); full = dict(np.load(out + "/" + x["ds"] + "/full.npz"))\n'
                '    r = U.run_task(B, full, x)\n'
                '    flat = {f"{a}|{fam}|{w}|{k}": v for a, fv in r.items() for fam, (un, tw) in fv.items() '
                'for w, dd in (("unit", un), ("twin", tw)) for k, v in dd.items()}\n'
                '    np.savez(d + "/" + x["ds"] + "_" + x["fate"].replace("/", "_") + ".npz", **flat)\n'
                'import os; sys.stdout.flush(); os._exit(0)\n'
                ) % (HERE, os.path.join(d, 'tasks.json'), out, d)
        t0 = time.time()
        subprocess.run(['taskset', '-c', ','.join(map(str, range(T))), sys.executable, '-I', '-B', '-c', code],
                       env=PU.contract_env(T), check=True)
        res[T] = time.time() - t0
    worst = 0.0
    for f in sorted(glob.glob(os.path.join(out, 'e0', 't1', '*.npz'))):
        a = dict(np.load(f))
        b = dict(np.load(f.replace('/t1/', '/t4/')))
        for k in a:
            x, y = np.asarray(a[k], float), np.asarray(b[k], float)
            same_nan = np.array_equal(np.isnan(x), np.isnan(y))
            dif = float(np.nanmax(np.abs(x - y))) if x.size else 0.0
            worst = max(worst, dif if same_nan else np.inf)
    rec = dict(tasks=pick, seconds={str(k): v for k, v in res.items()}, max_abs_difference=worst,
               passes=bool(worst <= 1e-10))
    with open(os.path.join(out, 'e0', 'E0.json'), 'w') as fh:
        json.dump(rec, fh, indent=1)
    print(json.dumps(rec, indent=1), flush=True)
    return 0 if rec['passes'] else 1


# ---------------------------------------------------------------------------------------------------------- analyse
ANALYSES = [a for g in GATES.values() for a in g['feeds']] + ['E11']


def f_of(analysis):
    if analysis == 'E11':
        return 0.2
    return next(g['f'] for g in GATES.values() if analysis in g['feeds'])


def analyse(out):
    import protocol_b as P
    import protocol_confirm as PC
    res = dict(made=time.strftime('%Y-%m-%d %H:%M:%S'), note='exploratory: the confirmation data are open',
               analyses={})
    bundles, clones = {}, {}
    for a in ANALYSES:
        for fam in families_of(a):
            per_ds, values = {}, {}
            for ds in DATASETS:
                d = os.path.join(out, a, fam, ds, 'units')
                if not os.path.isdir(d):
                    continue
                if ds not in bundles:
                    bundles[ds] = load_bundle(out, ds)
                    clones[ds] = P.clone_weights(bundles[ds])
                B = bundles[ds]
                need = [os.path.join(d, P.unit_name(dict(design='A', group=g, f=f_of(a), draw=s), twin=tw) + '.npz')
                        for g in B['ends'] for s in range(R) for tw in (False, True)]
                if not all(os.path.exists(p) for p in need):
                    per_ds[ds] = dict(missing=int(sum(not os.path.exists(p) for p in need)))
                    continue
                groups, per, _ = P.summarise_design(B, d, 'A', R, ests=('GA', 'GA-w'), f=f_of(a),
                                                    W=clones[ds][1], clones_all=clones[ds][0])
                rules = P.rules_on_design(B, groups, per, 'A')
                g = rules['GA-w']
                per_ds[ds] = dict(guard=rules['guard']['holds'], C_GA=rules['guard']['C_GA'],
                                  C_twin=rules['guard']['C_twin'], e_S=g['e_S'], q=g['q'], loss=g.get('loss'),
                                  rule_S=g['rule_S'], rule_P=g['rule_P'], rule_K=g.get('rule_K'),
                                  rule_L={k: v['against_twin']['verdict'] for k, v in rules.get('rule_L', {}).items()},
                                  rule_L_vs_GA={k: v['against_GA']['verdict'] for k, v in rules.get('rule_L', {}).items()},
                                  means=rules['means'])
                if ds in TIER1 and rules['guard']['holds']:
                    values[ds] = dict(e_S=g['e_S']['value'], q=g['q']['value'], loss=g['loss']['value'])
            res['analyses'][f'{a}|{fam}'] = dict(datasets=per_ds, across=PC.across(values) if values else None,
                                                 counted=sorted(values))
    with open(os.path.join(out, 'analysis.json'), 'w') as fh:
        json.dump(res, fh, indent=1, default=lambda o: o.tolist() if hasattr(o, 'tolist') else str(o))
    rows = ['| analysis | family | counted | S (mean, upper) | P (mean, upper) | K (mean, upper) |', '|---|---|---|---|---|---|']
    for key, v in res['analyses'].items():
        a, fam = key.split('|')
        x = v['across'] or {}
        if 'S' in x:
            cell = [f"{x[r]['mean']:.3f}, {x[r]['upper']:.3f} ({'holds' if x[r]['holds'] else 'no'})" for r in 'SPK']
        else:
            cell = [x.get('verdict', 'not run')] * 3
        rows.append(f"| {a} | {fam} | {len(v['counted'])} | " + ' | '.join(cell) + ' |')
    with open(os.path.join(out, 'SUMMARY.md'), 'w') as fh:
        fh.write('# Analyses after the confirmation: across the tier-1 datasets (exploratory)\n\n' + '\n'.join(rows) + '\n')
    print('\n'.join(rows), flush=True)
    return 0


# --------------------------------------------------------------------------------------------------------------- E8
def e8(out):
    """The in-vivo stated design, varied: GA-w with weights by label at the harvests, read against the composition
    reweighted by each set of factors (Brier difference with GA, by clone; clone bootstrap for the diagonal)."""
    import protocol_b as P
    import test_b as TB  # noqa: F401  (puts the harness's modules on the path)
    import jumplib as J
    import scores as S
    import truth as T
    B = load_bundle(out, 'invivo')
    full = dict(np.load(os.path.join(out, 'invivo', 'full.npz')))
    idx = np.arange(B['n'])
    harvest = np.isin(B['day'], ('9.0', '16.0'))
    sets = [dict(Neu=a, Mono=a, Ery=b) for a in E8_NM for b in E8_ERY]
    floor_row = B['end_cells'] / B['end_cells'].sum()

    def filled(Pm):
        return T.fill_missing(np.asarray(Pm, float), floor_row)[0]
    ga = filled(full['GA'][B['scored']])
    est = {}
    for s in sets:
        m = np.ones(B['n'], int)
        for lab, w in s.items():
            m[(B['labels'] == lab) & harvest] = w
        _, west = estimates(B, idx, {'w': (m, 'all')}, ('GA',), B['is_start'])
        est[json.dumps(s)] = filled(west['w']['GA'][B['scored']])
    clones_all, W = P.clone_weights(B)
    table = {}
    for s_t in sets:
        fw = np.array([s_t.get(e, 1) for e in B['ends']], float)
        cw = B['counts'] * fw[None, :]
        y = cw / cw.sum(1, keepdims=True)
        bg = S.brier(ga, y)
        u, am_ga = S.by_clone(bg, B['clone'])
        row = {}
        for s_e in sets:
            bw = S.brier(est[json.dumps(s_e)], y)
            _, am_w = S.by_clone(bw, B['clone'])
            diff = np.asarray(am_w, float) - np.asarray(am_ga, float)
            rec = dict(value=float(diff.mean()))
            if s_e == s_t:
                ix = np.searchsorted(clones_all, np.asarray(u))
                boot = (W[:, ix] @ diff) / W[:, ix].sum(1)
                rec['ci95'] = [float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))]
            row[json.dumps(s_e)] = rec
        table[json.dumps(s_t)] = row
    obs = {}
    y0 = B['counts'] / B['counts'].sum(1, keepdims=True)
    _, am_ga0 = S.by_clone(S.brier(ga, y0), B['clone'])
    for s_e in sets:
        _, am_w0 = S.by_clone(S.brier(est[json.dumps(s_e)], y0), B['clone'])
        obs[json.dumps(s_e)] = float((np.asarray(am_w0, float) - np.asarray(am_ga0, float)).mean())
    rec = dict(note='exploratory; rows: the truth reweighted by these factors; columns: GA-w with these factors; '
                    'values: mean over clones of Brier(GA-w) - Brier(GA), negative = GA-w closer',
               table=table, against_observed=obs,
               best_column_per_row={r: min(v, key=lambda c: v[c]['value']) for r, v in table.items()})
    with open(os.path.join(out, 'e8.json'), 'w') as fh:
        json.dump(rec, fh, indent=1)
    print(json.dumps(rec['best_column_per_row'], indent=1), flush=True)
    return 0


# --------------------------------------------------------------------------------------------------------------- E7
E7_F2 = 0.5
E7_R = 6


def e7_task(args):
    """The design applied again to the user's data (E1's draw 0): its kept cells of E thinned at E7_F2. The mirror's
    uncorrected estimate keeps the unit's weights (5), its corrected one restores them (5 / E7_F2)."""
    out, ds, fate, s2 = args
    import protocol_b as P
    B = load_bundle(out, ds)
    full = dict(np.load(os.path.join(out, ds, 'full.npz')))
    keep, kept, E, read = thin_gate(B, full, fate, 0, 'f0.2')
    keptE = kept[np.isin(kept, E)]
    rng = np.random.default_rng(P.seed_of(B['name'], 'rethin', fate, s2))
    again = rng.permutation(keptE)[:int(round(E7_F2 * len(keptE)))]
    keep2 = keep.copy()
    keep2[keptE] = False
    keep2[again] = True
    kidx = np.flatnonzero(keep2)
    m_u = np.ones(B['n'], int)
    m_u[again] = W5
    m_w = np.ones(B['n'], int)
    m_w[again] = int(round(W5 / E7_F2))
    _, west = estimates(B, kidx, {'u': (m_u[kidx], 'all'), 'w': (m_w[kidx], 'all')}, ('GA',), B['is_start'])
    pos = np.full(B['n'], -1)
    pos[kidx] = np.arange(len(kidx))
    return ds, fate, s2, west['u']['GA'][pos[read]], west['w']['GA'][pos[read]], int(len(again))


def e7(out, cores):
    import multiprocessing as mp
    d = os.path.join(out, 'E7')
    os.makedirs(d, exist_ok=True)
    jobs = []
    for ds in TIER1:
        B = load_bundle(out, ds)
        for fate in B['ends']:
            for s2 in range(E7_R):
                p = os.path.join(d, f"{ds}__{fate.replace('/', '_')}__{s2}.npz")
                if not os.path.exists(p):
                    jobs.append((out, ds, fate, s2))
    with mp.get_context('fork').Pool(cores) as pool:
        for ds, fate, s2, u, w, n2 in pool.imap_unordered(e7_task, jobs):
            p = os.path.join(d, f"{ds}__{fate.replace('/', '_')}__{s2}.npz")
            np.savez_compressed(p + '.partial.npz', u=u, w=w, n_again=n2)
            os.replace(p + '.partial.npz', p)
    return e7_analyse(out)


def e7_analyse(out):
    """q-hat per fate from the mirror against q per fate from E1 (its per-group C and N against the full snapshot)."""
    import protocol_b as P
    from scipy import stats
    d = os.path.join(out, 'E7')
    rows = []
    for ds in TIER1:
        B = load_bundle(out, ds)
        e1 = os.path.join(out, 'E1', 'GA', ds, 'units')
        groups, per, _ = P.summarise_design(B, e1, 'A', R, ests=('GA', 'GA-w'), f=0.2, with_skill=False)
        for fate in B['ends']:
            rec = per[fate]['rec']
            den = rec['GA']['C'] - rec['GA-w']['C']
            q = (rec['GA-w']['N'] - rec['GA']['N']) / den if den > 0 else np.nan
            u0 = dict(np.load(os.path.join(e1, P.unit_name(dict(design='A', group=fate, f=0.2, draw=0)) + '.npz')))
            ref = u0['GA-w']
            U, Wm = [], []
            for s2 in range(E7_R):
                z = dict(np.load(os.path.join(d, f"{ds}__{fate.replace('/', '_')}__{s2}.npz")))
                U.append(z['u'])
                Wm.append(z['w'])
            U, Wm = np.array(U), np.array(Wm)
            ok = np.isfinite(U).all(axis=(0, 2)) & np.isfinite(Wm).all(axis=(0, 2)) & np.isfinite(ref).all(1)
            cu, nu = P.cell_terms(U, ref, ok)
            cw, nw = P.cell_terms(Wm, ref, ok)
            dh = cu.mean() - cw.mean()
            qh = (nw.mean() - nu.mean()) / dh if dh > 0 else np.nan
            rows.append(dict(dataset=ds, fate=fate, q=float(q), q_hat=float(qh), shift_removed=float(den),
                             shift_removed_hat=float(dh)))
    good = [r for r in rows if np.isfinite(r['q']) and np.isfinite(r['q_hat'])]
    rho = stats.spearmanr([r['q'] for r in good], [r['q_hat'] for r in good])
    agree = float(np.mean([(r['q'] < 1) == (r['q_hat'] < 1) for r in good])) if good else np.nan
    import protocol_confirm as PC
    by_source = {}
    for r in good:
        by_source.setdefault(PC.SOURCES[r['dataset']], []).append((r['q'] < 1) == (r['q_hat'] < 1))
    res = dict(note='exploratory; q-hat uses the unit\'s data only', fates=rows, fates_with_both=len(good),
               spearman=dict(rho=float(rho.statistic), p=float(rho.pvalue)), agreement_q_below_1=agree,
               agreement_by_source={k: float(np.mean(v)) for k, v in by_source.items()},
               undefined=[(r['dataset'], r['fate']) for r in rows if r not in good])
    with open(os.path.join(out, 'e7.json'), 'w') as fh:
        json.dump(res, fh, indent=1)
    print(json.dumps({k: res[k] for k in ('fates_with_both', 'spearman', 'agreement_q_below_1',
                                          'agreement_by_source')}, indent=1), flush=True)
    return 0


# ------------------------------------------------------------------------------------------------------ E14, E7b, E13
def e14(out):
    """Absolute errors from E1's units (no new run): per dataset, the mean over fates of one draw's total variation and
    squared change from the full answer, for GA, GA-w and the twin; and the raw Brier score against the clones (no
    sampling correction), GA-w minus GA paired over the clones' bootstrap draws."""
    import protocol_b as P
    import test_b as TB  # noqa: F401
    import scores as S
    import truth as T
    import jumplib as J
    res = {}
    for ds in DATASETS:
        B = load_bundle(out, ds)
        d = os.path.join(out, 'E1', 'GA', ds, 'units')
        fullH = dict(np.load(os.path.join(d, 'full.npz')))['GA']
        clones_all, Wb = P.clone_weights(B)
        floor_row = B['end_cells'] / B['end_cells'].sum()
        pos = {c: i for i, c in enumerate(B['scored'])}
        tv, mse, brier, diffs = {}, {}, {}, []
        for g in B['ends']:
            read, Pd = P.load_group(B, d, 'A', g, R, ('GA', 'GA-w'), f=0.2)
            ref = fullH[read]
            q = np.array([pos[c] for c in read])
            y = B['counts'][q] / B['counts'][q].sum(1, keepdims=True)
            cl = B['clone'][q]
            idx = np.searchsorted(clones_all, cl)
            ncl = np.bincount(idx, minlength=len(clones_all)).astype(float)
            per_clone = {}
            for e in ('GA', 'GA-w', 'twin'):
                A = Pd[e]
                ok = np.isfinite(A).all(axis=(0, 2)) & np.isfinite(ref).all(1)
                tv.setdefault(e, []).append(float(np.mean([J.tv_rows(A[s][ok], ref[ok]).mean() for s in range(R)])))
                mse.setdefault(e, []).append(float(np.mean([((A[s][ok] - ref[ok]) ** 2).sum(1).mean() for s in range(R)])))
                b = np.mean([S.brier(T.fill_missing(np.asarray(A[s], float), floor_row)[0], y) for s in range(R)], axis=0)
                s_cl = np.bincount(idx, weights=b, minlength=len(clones_all))
                per_clone[e] = (s_cl, ncl)
                brier.setdefault(e, []).append(float((s_cl[ncl > 0] / ncl[ncl > 0]).mean()))
            diffs.append((per_clone['GA-w'][0] - per_clone['GA'][0], ncl))
        boot = np.mean([(Wb[:, n > 0] @ (dsum[n > 0] / n[n > 0])) / np.maximum(Wb[:, n > 0].sum(1), 1e-12)
                        for dsum, n in diffs], axis=0)                 # each clone once, as the point estimate
        point = float(np.mean([(dsum[n > 0] / n[n > 0]).mean() for dsum, n in diffs]))
        res[ds] = dict(tv_one_draw={e: float(np.mean(v)) for e, v in tv.items()},
                       sq_change_one_draw={e: float(np.mean(v)) for e, v in mse.items()},
                       raw_brier={e: float(np.mean(v)) for e, v in brier.items()},
                       raw_brier_GAw_minus_GA=dict(value=point, ci95=[float(np.quantile(boot, 0.025)),
                                                                     float(np.quantile(boot, 0.975))]))
        print(ds, {k: round(v, 4) for k, v in res[ds]['tv_one_draw'].items()}, 'raw Brier GA-w - GA %.4f [%.4f, %.4f]' % (
            point, *res[ds]['raw_brier_GAw_minus_GA']['ci95']), flush=True)
    with open(os.path.join(out, 'e14.json'), 'w') as fh:
        json.dump(dict(note='exploratory; E1 units; the mean over fates, each equally', datasets=res), fh, indent=1,
                  default=lambda o: o.item() if hasattr(o, 'item') else str(o))
    return 0


def e7b(out):
    """The warning with disjoint draws: q per fate from E1's draws 1-5 (draw 0 gave q-hat); agreement, abstentions,
    each source left out, and a bootstrap over datasets for the rank correlation."""
    import protocol_b as P
    import protocol_confirm as PC
    from scipy import stats
    with open(os.path.join(out, 'e7.json')) as fh:
        qhat = {(r['dataset'], r['fate']): r['q_hat'] for r in json.load(fh)['fates']}
    rows = []
    for ds in TIER1:
        B = load_bundle(out, ds)
        d = os.path.join(out, 'E1', 'GA', ds, 'units')
        fullH = dict(np.load(os.path.join(d, 'full.npz')))['GA']
        for g in B['ends']:
            read, Pd = P.load_group(B, d, 'A', g, R, ('GA', 'GA-w'), f=0.2)
            ref = fullH[read]
            A, Aw = Pd['GA'][1:], Pd['GA-w'][1:]
            ok = np.isfinite(A).all(axis=(0, 2)) & np.isfinite(Aw).all(axis=(0, 2)) & np.isfinite(ref).all(1)
            c, n = P.cell_terms(A, ref, ok)
            cw, nw = P.cell_terms(Aw, ref, ok)
            den = c.mean() - cw.mean()
            q = float((nw.mean() - n.mean()) / den) if den > 0 else float('nan')
            rows.append(dict(dataset=ds, fate=g, source=PC.SOURCES[ds], q_draws_1_5=q, q_hat=qhat.get((ds, g))))
    fin = lambda v: v is not None and np.isfinite(v)
    both = [r for r in rows if fin(r['q_draws_1_5']) and fin(r['q_hat'])]

    def summary(rs):
        if len(rs) < 3:
            return dict(n=len(rs))
        rho = stats.spearmanr([r['q_draws_1_5'] for r in rs], [r['q_hat'] for r in rs]).statistic
        agree = float(np.mean([(r['q_draws_1_5'] < 1) == (r['q_hat'] < 1) for r in rs]))
        base = float(np.mean([r['q_draws_1_5'] < 1 for r in rs]))
        return dict(n=len(rs), spearman=float(rho), agreement=agree, always_helps=max(base, 1 - base))
    adverse = [r for r in rows if fin(r['q_draws_1_5']) and r['q_draws_1_5'] >= 1]
    res = dict(note='exploratory; q from draws 1-5, q-hat from draw 0 (E7)', fates=rows, all=summary(both),
               adverse=dict(n=len(adverse), flagged=sum(fin(r['q_hat']) and r['q_hat'] >= 1 for r in adverse),
                            missed=sum(fin(r['q_hat']) and r['q_hat'] < 1 for r in adverse),
                            undefined=sum(not fin(r['q_hat']) for r in adverse)),
               alarms=dict(n=sum(fin(r['q_hat']) and r['q_hat'] >= 1 for r in rows),
                           false=sum(fin(r['q_hat']) and r['q_hat'] >= 1 and fin(r['q_draws_1_5']) and
                                     r['q_draws_1_5'] < 1 for r in rows)),
               leave_one_source_out={s: summary([r for r in both if r['source'] != s])
                                     for s in sorted({r['source'] for r in rows})})
    dss = sorted({r['dataset'] for r in both})
    rng = np.random.default_rng(0)
    boots = []
    for _ in range(2000):
        pick = rng.choice(dss, len(dss))
        rs = [r for d_ in pick for r in both if r['dataset'] == d_]
        if len({r['q_hat'] for r in rs}) > 2:
            boots.append(stats.spearmanr([r['q_draws_1_5'] for r in rs], [r['q_hat'] for r in rs]).statistic)
    res['spearman_bootstrap_over_datasets'] = [float(np.nanquantile(boots, 0.025)), float(np.nanquantile(boots, 0.975))]
    with open(os.path.join(out, 'e7b.json'), 'w') as fh:
        json.dump(res, fh, indent=1, default=lambda o: o.item() if hasattr(o, 'item') else str(o))
    print(json.dumps({k: res[k] for k in ('all', 'adverse', 'alarms', 'spearman_bootstrap_over_datasets')}, indent=1,
                     default=lambda o: o.item() if hasattr(o, 'item') else str(o)), flush=True)
    return 0


def e13_check(out):
    """E13 at weight 5 (weighted covariance) against E1 (replication) on the same thinnings: the largest difference in
    GA-w's shares per dataset."""
    import protocol_b as P
    res = {}
    for ds in DATASETS:
        B = load_bundle(out, ds)
        worst = 0.0
        for g in B['ends']:
            for s in range(R):
                u = P.unit_name(dict(design='A', group=g, f=0.2, draw=s)) + '.npz'
                a = dict(np.load(os.path.join(out, 'E1', 'GA', ds, 'units', u)))['GA-w']
                b = dict(np.load(os.path.join(out, 'E13_1.0', 'GA', ds, 'units', u)))['GA-w']
                ok = np.isfinite(a).all(1) & np.isfinite(b).all(1)
                worst = max(worst, float(np.abs(a[ok] - b[ok]).max()) if ok.any() else 0.0)
        res[ds] = worst
    with open(os.path.join(out, 'e13_check.json'), 'w') as fh:
        json.dump(dict(note='max |GA-w(E13 at 5) - GA-w(E1)| over read cells, fates and draws', datasets=res), fh,
                  indent=1)
    print(res, flush=True)
    return 0


# -------------------------------------------------------------------------------------------------------------- E11
def stored_expression(ds):
    """The harness's stored expression on every expressed gene, and whether its section 3.6 scales each cell to the
    median total first (the manifest says so) before log1p."""
    import protocol_adapter as AD
    folder = AD.folder_of(ds)
    with open(os.path.join(folder, 'manifest.json')) as fh:
        man = json.load(fh)
    return sp.load_npz(os.path.join(folder, 'X_expressed_stored.npz')).tocsr(), 'normalize_total' in str(
        man.get('expression', ''))


def pcs_reselect(Xs, needs_total, keep_idx, m):
    """Section 3.6 on the kept cells alone: scaled to their median total where the harness scales, each kept cell
    entering m times, log1p, 2,000 variable genes (seurat), 50 components (arpack, seed 0)."""
    import anndata as ad
    import scanpy as sc
    a0 = ad.AnnData(Xs[keep_idx].astype(np.float32))
    if needs_total:
        sc.pp.normalize_total(a0)
    rep = np.repeat(np.arange(len(keep_idx)), m)
    first = np.cumsum(m) - m
    a = ad.AnnData(a0.X[rep])
    sc.pp.log1p(a)
    sc.pp.highly_variable_genes(a, n_top_genes=2000, flavor='seurat')
    a = a[:, a.var['highly_variable'].to_numpy()].copy()
    sc.pp.pca(a, n_comps=50, svd_solver='arpack', random_state=0)
    return np.asarray(a.obsm['X_pca'], np.float64)[first]


_E11_CACHE = {}


def e11_task(args):
    """E1's thinning with genes selected on the unit's own kept cells (weighted by replication for GA-w), and its
    twin with genes selected on the twin's cells."""
    out, ds, fate, draw = args
    import protocol_b as P
    import test_b as TB
    import jumplib as J
    if ds not in _E11_CACHE:
        _E11_CACHE.clear()
        B = load_bundle(out, ds)
        _E11_CACHE[ds] = (B, dict(np.load(os.path.join(out, ds, 'full.npz'))), *stored_expression(ds))
    B, full, Xs, needs_total = _E11_CACHE[ds]
    keep, kept, E, read = thin_gate(B, full, fate, draw, 'f0.2')
    kidx = np.flatnonzero(keep)
    K = len(B['ends'])
    m = np.ones(B['n'], int)
    m[kept[np.isin(kept, E)]] = W5
    pc0 = pcs_reselect(Xs, needs_total, kidx, np.ones(len(kidx), int))
    Dm, _ = neighbours_exact(pc0)
    ga = J.solve(J.sym_binary(Dm), B['end_of'][kidx], K).H
    pcw = pcs_reselect(Xs, needs_total, kidx, m[kidx])
    Dw, _ = neighbours_exact(pcw)
    gaw = J.solve(TB.weighted_lists(Dw, m[kidx]), B['end_of'][kidx], K).H
    pos = np.full(B['n'], -1)
    pos[kidx] = np.arange(len(kidx))
    u = dict(design='A', group=fate, f=0.2, draw=draw)
    tk = P.twin_keep(B, u, int(keep.sum()), read)
    tidx = np.flatnonzero(tk)
    pct = pcs_reselect(Xs, needs_total, tidx, np.ones(len(tidx), int))
    Dt, _ = neighbours_exact(pct)
    gat = J.solve(J.sym_binary(Dt), B['end_of'][tidx], K).H
    tpos = np.full(B['n'], -1)
    tpos[tidx] = np.arange(len(tidx))
    unit = dict(keep=keep, read=read, GA=ga[pos[read]], **{'GA-w': gaw[pos[read]]})
    twin = dict(keep=tk, read=read, GA=gat[tpos[read]])
    return ds, fate, draw, unit, twin


def e11(out, cores):
    import multiprocessing as mp
    import protocol_b as P
    jobs = []
    for ds in DATASETS:
        B = load_bundle(out, ds)
        d = os.path.join(out, 'E11', 'GA', ds, 'units')
        os.makedirs(d, exist_ok=True)
        fp = os.path.join(d, 'full.npz')
        if not os.path.exists(fp):
            np.savez_compressed(fp, GA=dict(np.load(os.path.join(out, ds, 'full.npz')))['GA'])
        for fate in B['ends']:
            for s in range(R):
                u = dict(design='A', group=fate, f=0.2, draw=s)
                if not (os.path.exists(os.path.join(d, P.unit_name(u) + '.npz')) and
                        os.path.exists(os.path.join(d, P.unit_name(u, twin=True) + '.npz'))):
                    jobs.append((out, ds, fate, s))
    log = os.path.join(out, 'prep.log')
    say(log, f'E11: {len(jobs)} tasks on {cores} processes')
    with mp.get_context('fork').Pool(cores, maxtasksperchild=40) as pool:
        for ds, fate, s, unit, twin in pool.imap_unordered(e11_task, sorted(jobs, key=lambda j: (j[1], j[2], j[3]))):
            d = os.path.join(out, 'E11', 'GA', ds, 'units')
            u = dict(design='A', group=fate, f=0.2, draw=s)
            path = os.path.join(d, P.unit_name(u) + '.npz')
            tpath = os.path.join(d, P.unit_name(u, twin=True) + '.npz')
            os.makedirs(os.path.dirname(path), exist_ok=True)
            os.makedirs(os.path.dirname(tpath), exist_ok=True)
            np.savez_compressed(path + '.partial.npz', **unit)
            np.savez_compressed(tpath + '.partial.npz', **twin)
            os.replace(path + '.partial.npz', path)
            os.replace(tpath + '.partial.npz', tpath)
    say(log, 'E11: done')
    return 0


# -------------------------------------------------------------------------------------------------------------- E10
def e10(out):
    """Why skill moves (E1's units, no new run): for cord blood and iEP, per thinned fate, the mean over draws and clones
    of each fate component's Brier term for GA and GA-w, the floor's (the skill's denominator), and calibration in the
    large (mean predicted share against mean observed share, over clones)."""
    import protocol_b as P
    import test_b as TB  # noqa: F401
    import scores as S
    import truth as T
    res = {}
    for ds in ('cordblood', 'ctm_iep'):
        B = load_bundle(out, ds)
        e1 = os.path.join(out, 'E1', 'GA', ds, 'units')
        floor_row = B['end_cells'] / B['end_cells'].sum()
        plug_all = None
        dres = {}
        for g in B['ends']:
            read, Pd = P.load_group(B, e1, 'A', g, R, ('GA', 'GA-w'), f=0.2)
            pos = {c: q for q, c in enumerate(B['scored'])}
            q = np.array([pos[c] for c in read])
            y = B['counts'][q] / B['counts'][q].sum(1, keepdims=True)
            clone = B['clone'][q]
            uc, inv = np.unique(clone, return_inverse=True)
            nc = np.bincount(inv).astype(float)

            def by_clone(v):
                return np.bincount(inv, weights=v) / nc
            plug = S.correction_strata_plugin({k: v[q] for k, v in B['strata'].items()})
            comp = {}
            for e in ('GA', 'GA-w'):
                terms = []
                cal = []
                total = []
                for s in range(R):
                    Pf = T.fill_missing(np.asarray(Pd[e][s], float), floor_row)[0]
                    terms.append([by_clone((Pf[:, k] - y[:, k]) ** 2).mean() for k in range(len(B['ends']))])
                    cal.append([by_clone(Pf[:, k]).mean() - by_clone(y[:, k]).mean() for k in range(len(B['ends']))])
                    total.append(by_clone(S.brier(Pf, y) - plug).mean())
                comp[e] = dict(brier_by_fate=dict(zip(B['ends'], np.mean(terms, 0).tolist())),
                               bias_by_fate=dict(zip(B['ends'], np.mean(cal, 0).tolist())),
                               corrected_brier=float(np.mean(total)))
            fl = by_clone(S.brier(np.tile(floor_row, (len(q), 1)), y) - plug).mean()
            comp['floor_corrected_brier'] = float(fl)
            comp['skill'] = {e: 1 - comp[e]['corrected_brier'] / fl for e in ('GA', 'GA-w')}
            comp['observed_share_by_fate'] = dict(zip(B['ends'], [float(by_clone(y[:, k]).mean())
                                                                  for k in range(len(B['ends']))]))
            dres[g] = comp
        res[ds] = dres
    with open(os.path.join(out, 'e10.json'), 'w') as fh:
        json.dump(res, fh, indent=1)
    for ds, v in res.items():
        for g, c in v.items():
            print(ds, g, 'skill GA %.3f GA-w %.3f floor %.4f' % (c['skill']['GA'], c['skill']['GA-w'],
                                                              c['floor_corrected_brier']), flush=True)
    return 0


def main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument('act', choices=('prepare', 'run', 'worker', 'threads', 'analyse', 'e8', 'e7', 'e7_analyse', 'e10',
                                    'e11', 'e14', 'e7b', 'e13_check'))
    ap.add_argument('datasets', nargs='*')
    ap.add_argument('--out', default=OUT)
    ap.add_argument('--cores', default='0-19')
    ap.add_argument('--threads', type=int, default=1)
    ap.add_argument('--gates', default='')
    ap.add_argument('--me', type=int, default=0)
    ap.add_argument('--n', type=int, default=1)
    a = ap.parse_args(argv)
    out = os.path.abspath(a.out)
    os.makedirs(out, exist_ok=True)
    ds = a.datasets or list(DATASETS)
    gates = [g for g in a.gates.split(',') if g]
    if a.act == 'prepare':
        return prepare(out, ds)
    if a.act == 'run':
        import parallel_units as PU
        return run(out, ds, PU.cores_of(a.cores), a.threads, gates)
    if a.act == 'worker':
        return worker(out, a.me, a.n, ds, gates)
    if a.act == 'threads':
        return threads_check(out)
    if a.act == 'analyse':
        return analyse(out)
    if a.act == 'e7':
        import parallel_units as PU
        return e7(out, len(PU.cores_of(a.cores)))
    if a.act == 'e7_analyse':
        return e7_analyse(out)
    if a.act == 'e10':
        return e10(out)
    if a.act == 'e11':
        import parallel_units as PU
        return e11(out, len(PU.cores_of(a.cores)))
    if a.act == 'e14':
        return e14(out)
    if a.act == 'e7b':
        return e7b(out)
    if a.act == 'e13_check':
        return e13_check(out)
    return e8(out)


if __name__ == '__main__':
    # After CellRank's pseudotime kernel has run under the contract's settings, the interpreter's own shutdown can wait
    # forever on a lock (seen 2026-12-01: the work done and written, the process asleep on a futex). Every file is
    # written and closed by then, so the process leaves without that shutdown.
    try:
        rc = main(sys.argv[1:])
    except BaseException:                       # an error must not leave the process waiting in that shutdown either
        import traceback
        traceback.print_exc()
        rc = 1
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(rc or 0)
