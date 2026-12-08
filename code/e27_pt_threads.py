"""E27: where the pseudotime kernel's dependence on the thread count enters (results/prep/E27/PLAN.md).

  run [--arms A1,A2,A3,A4] [--cores1 20] [--cores2 20,21] [--threads2 2]
        each arm in its own process, pinned with taskset under parallel_units.contract_env(T); A4 reads A1's files
  arm <A> --threads T [--limit-dpt] [--pt-from A1]
        one arm's six tasks (E0's), every stage of the pseudotime-kernel pipeline saved to results/prep/E27/<A>/
  analyse
        stage-by-stage comparisons, the gates and the reading of PLAN.md section 4 -> results/prep/E27/analysis.json

Only reads results/prep/bundles/, results/prep/<ds>/full.npz and results/prep/e0/t1/; imports prep_units, protocol_b,
test_b and jumplib without changing them.
"""
import argparse
import json
import os
import resource
import socket
import subprocess
import sys
import time

import numpy as np
import scipy.sparse as sp

HERE = os.path.dirname(os.path.abspath(__file__))
FOLDER = os.path.dirname(HERE)
sys.path.insert(0, HERE)
PREP = os.path.join(FOLDER, 'results', 'prep')
OUT = os.path.join(PREP, 'E27')
E0_T1 = os.path.join(PREP, 'e0', 't1')
TASKS = [('invivo', 'B'), ('invivo', 'Baso'), ('invivo', 'DC'),
         ('cordblood', 'Mast cell'), ('cordblood', 'Monocyte'), ('cordblood', 'DC')]
SAMPLES = ('thin', 'wtd', 'twin')
W5 = 5


def fname(ds, fate):
    return f"{ds}__{fate.replace('/', '_').replace(' ', '_')}.npz"


def say(text):
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {text}"
    with open(os.path.join(OUT, 'run.log'), 'a') as fh:
        fh.write(line + '\n')
    print(line, flush=True)


# --------------------------------------------------------------------------------------------------------- stages
def dpt_stages(pcs, Dm, conn, start, limit):
    """prep_units.dpt_of, returning its intermediate arrays as well: (pseudotime, diffusion-map eigenvectors,
    eigenvalues, root). With limit, BLAS, OpenMP and numba run at one thread inside this step."""
    import anndata as ad
    import scanpy as sc
    from contextlib import ExitStack
    with ExitStack() as stack:
        if limit:
            import numba
            from threadpoolctl import threadpool_limits
            stack.enter_context(threadpool_limits(limits=1))
            old = numba.get_num_threads()
            numba.set_num_threads(1)
            stack.callback(numba.set_num_threads, old)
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
        evecs = np.asarray(a.obsm['X_diffmap'], np.float64).copy()
        evals = np.asarray(a.uns['diffmap_evals'], np.float64).copy()
    return d, evecs, evals, root


def unweighted_sample(B, kidx, start, limit, pt_given, pcs_given=None):
    """prep_units.estimates for GA, CR-CK and CR-PT on the kept cells kidx, in its order, keeping every stage. With
    pcs_given, those components replace the computed ones (arm A5 and later)."""
    import jumplib as J
    import prep_units as U
    import protocol_b as P
    import test_b as TB
    end_of = B['end_of'][kidx]
    K = len(B['ends'])
    pc0 = P.pcs(B, kidx, np.ones(len(kidx), int), 'fixed') if pcs_given is None else np.asarray(pcs_given)
    Dm, conn = U.neighbours_exact(pc0)
    r = dict(pcs=pc0, D=Dm, C=conn)
    r['H_GA'] = J.solve(J.sym_binary(Dm), end_of, K).H
    r['H_CK'] = J.solve(TB.ck_transition(Dm, conn), end_of, K).H
    pt, evecs, evals, root = dpt_stages(pc0, Dm, conn, start[kidx], limit)
    r.update(pt=pt, evecs=evecs, evals=evals, root=np.array(root))
    pt_used = pt if pt_given is None else np.asarray(pt_given, float)
    r['pt_used'] = pt_used
    T = U.pt_transition(Dm, conn, pt_used)
    r['T'] = T
    r['H_PT'] = J.solve(T, end_of, K).H
    return r


def weighted_sample(B, kidx, m, pt_used, pcs_given=None):
    """prep_units.estimates, weighting mode 'all' (E1): GA-w, CR-CK-w and CR-PT-w, keeping every stage."""
    import jumplib as J
    import prep_units as U
    import protocol_b as P
    import test_b as TB
    end_of = B['end_of'][kidx]
    K = len(B['ends'])
    mi = np.rint(m).astype(int)
    assert np.allclose(m, mi)
    pcw = P.pcs(B, kidx, mi, 'fixed') if pcs_given is None else np.asarray(pcs_given)
    Dw, cw = U.neighbours_exact(pcw)
    r = dict(pcs=pcw, D=Dw, C=cw)
    r['H_GA'] = J.solve(TB.weighted_lists(Dw, m), end_of, K).H
    r['H_CK'] = J.solve(U.col_weighted(TB.ck_transition(Dw, cw), m), end_of, K).H
    T = U.col_weighted(U.pt_transition(Dw, cw, pt_used), m)
    r['T'] = T
    r['H_PT'] = J.solve(T, end_of, K).H
    return r


def flatten(prefix, r, out):
    for k, v in r.items():
        if sp.issparse(v):
            v = sp.csr_matrix(v)
            out[f'{prefix}|{k}|data'] = v.data
            out[f'{prefix}|{k}|indices'] = v.indices
            out[f'{prefix}|{k}|indptr'] = v.indptr
            out[f'{prefix}|{k}|shape'] = np.array(v.shape)
        else:
            out[f'{prefix}|{k}'] = np.asarray(v)


def arm(name, threads, limit, pt_from, pcs_from=None):
    import prep_units as U
    import protocol_b as P
    os.makedirs(os.path.join(OUT, name), exist_ok=True)
    runs = os.path.join(OUT, 'RUNS.tsv')
    if not os.path.exists(runs):
        with open(runs, 'w') as fh:
            fh.write('arm\tthreads\tlimit_dpt\tpt_from\tds\tfate\tseconds\tpeak_rss_gib\thost\n')
    # rows written by arms with pcs_from carry it after the pt_from column as 'pt_from|pcs_from' 
    cache = {}
    for ds, fate in TASKS:
        t0 = time.time()
        if ds not in cache:
            cache[ds] = (U.load_bundle(PREP, ds), dict(np.load(os.path.join(PREP, ds, 'full.npz'))))
        B, full = cache[ds]
        keep, kept, E, read = U.thin_gate(B, full, fate, 0, 'f0.2')
        kidx = np.flatnonzero(keep)
        m = np.ones(B['n'], float)
        m[kept[np.isin(kept, E)]] = W5
        start = B['is_start']
        given = None
        if pt_from:
            given = dict(np.load(os.path.join(OUT, pt_from, fname(ds, fate))))
        pcsrc = dict(np.load(os.path.join(OUT, pcs_from, fname(ds, fate)))) if pcs_from else None
        th = unweighted_sample(B, kidx, start, limit, None if given is None else given['thin|pt'],
                               None if pcsrc is None else pcsrc['thin|pcs'])
        wt = weighted_sample(B, kidx, m[kidx], th['pt_used'], None if pcsrc is None else pcsrc['wtd|pcs'])
        u = dict(design='A', group=fate, f=0.2, draw=0)
        tk = P.twin_keep(B, u, int(keep.sum()), read)
        tidx = np.flatnonzero(tk)
        tw = unweighted_sample(B, tidx, start, limit, None if given is None else given['twin|pt'],
                               None if pcsrc is None else pcsrc['twin|pcs'])
        pos = np.full(B['n'], -1)
        pos[kidx] = np.arange(len(kidx))
        tpos = np.full(B['n'], -1)
        tpos[tidx] = np.arange(len(tidx))
        out = dict(read=np.asarray(read), kidx=kidx, tidx=tidx)
        for prefix, r, p in (('thin', th, pos), ('wtd', wt, pos), ('twin', tw, tpos)):
            for fam in ('GA', 'CK', 'PT'):
                r[f'R_{fam}'] = r[f'H_{fam}'][p[read]]
            flatten(prefix, r, out)
        path = os.path.join(OUT, name, fname(ds, fate))
        np.savez_compressed(path + '.partial.npz', **out)
        os.replace(path + '.partial.npz', path)
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 ** 2
        with open(runs, 'a') as fh:
            src = (pt_from or "") + (f"|pcs:{pcs_from}" if pcs_from else "")
            fh.write(f'{name}\t{threads}\t{int(bool(limit))}\t{src}\t{ds}\t{fate}\t{time.time() - t0:.1f}\t'
                     f'{rss:.3f}\t{socket.gethostname()}\n')
        say(f'{name}: {ds} {fate} done ({time.time() - t0:.1f} s)')
    sys.stdout.flush()
    os._exit(0)                                   # CellRank's pseudotime kernel can hang Python's shutdown


# ------------------------------------------------------------------------------------------------------------ run
def run(arms, cores1, cores2, threads2):
    import parallel_units as PU
    os.makedirs(OUT, exist_ok=True)
    spec = {'A1': (1, cores1, False, None), 'A2': (threads2, cores2, False, None),
            'A3': (threads2, cores2, True, None), 'A4': (threads2, cores2, False, 'A1'),
            # added after A2 (PLAN.md, deviation 1): A1's components substituted; A6 also limits the diffusion map
            'A5': (threads2, cores2, False, None), 'A6': (threads2, cores2, True, None)}
    pcs_src = {'A5': 'A1', 'A6': 'A1'}
    path = os.path.join(OUT, 'setting.json')
    old = json.load(open(path))['arms'] if os.path.exists(path) else {}
    setting = dict(arms={**old, **{a: dict(threads=spec[a][0], cores=spec[a][1], limit_dpt=spec[a][2],
                                          pt_from=spec[a][3], pcs_from=pcs_src.get(a)) for a in arms}},
                   contract=PU.CONTRACT, thread_vars=list(PU.THREAD_VARS), python=sys.version.split()[0],
                   host=socket.gethostname(), cpu=PU.setting_of(1)['first_cpu'])
    with open(os.path.join(OUT, 'setting.json'), 'w') as fh:
        json.dump(setting, fh, indent=1)
    for a in arms:
        T, cores, limit, pt_from = spec[a]
        cmd = ['taskset', '-c', cores, sys.executable, '-I', '-B', os.path.abspath(__file__), 'arm', a,
               '--threads', str(T)] + (['--limit-dpt'] if limit else []) + (['--pt-from', pt_from] if pt_from else []) \
            + (['--pcs-from', pcs_src[a]] if a in pcs_src else [])
        say(f'start {a}: {T} thread(s) on cores {cores}, limit_dpt={limit}, pt_from={pt_from}')
        rc = subprocess.run(cmd, env=PU.contract_env(T)).returncode
        say(f'end {a}: exit {rc}')
        if rc:
            return rc
    return 0


# -------------------------------------------------------------------------------------------------------- analyse
def load(arm_name, ds, fate):
    return dict(np.load(os.path.join(OUT, arm_name, fname(ds, fate))))


def csr(z, prefix, key):
    return sp.csr_matrix((z[f'{prefix}|{key}|data'], z[f'{prefix}|{key}|indices'], z[f'{prefix}|{key}|indptr']),
                         shape=tuple(z[f'{prefix}|{key}|shape']))


def dense_diff(x, y):
    """(identical, largest absolute difference, NaN positions equal)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    if x.shape != y.shape:
        return False, float('inf'), False
    same_nan = bool(np.array_equal(np.isnan(x), np.isnan(y)))
    ident = bool(same_nan and np.array_equal(np.nan_to_num(x, nan=0.0), np.nan_to_num(y, nan=0.0)))
    d = float(np.nanmax(np.abs(x - y))) if x.size and same_nan else (0.0 if not x.size else float('inf'))
    return ident, d, same_nan


def sparse_diff(a, b):
    if a.shape != b.shape:
        return dict(identical=False, max_abs=float('inf'), n_entries_differ=None, same_pattern=False)
    same_pattern = bool(np.array_equal(a.indptr, b.indptr) and np.array_equal(a.indices, b.indices))
    ident = bool(same_pattern and np.array_equal(a.data, b.data))
    d = (a - b).tocsr()
    d.eliminate_zeros()
    return dict(identical=ident, max_abs=float(abs(d).max()) if d.nnz else 0.0, n_entries_differ=int(d.nnz),
                same_pattern=same_pattern, nnz=int(a.nnz))


def order_flips(conn, pt1, pt2):
    c = sp.triu(sp.csr_matrix(conn), k=1).tocoo()
    s1 = np.sign(pt1[c.row] - pt1[c.col])
    s2 = np.sign(pt2[c.row] - pt2[c.col])
    return int((s1 != s2).sum()), int(c.nnz)


def compare(z1, z2, prefix):
    r = {}
    for k in ('pcs', 'root', 'evals', 'evecs', 'pt', 'pt_used', 'H_GA', 'H_CK', 'H_PT', 'R_GA', 'R_CK', 'R_PT'):
        if f'{prefix}|{k}' in z1:
            ident, d, same_nan = dense_diff(z1[f'{prefix}|{k}'], z2[f'{prefix}|{k}'])
            r[k] = dict(identical=ident, max_abs=d, same_nan=same_nan)
    for k in ('D', 'C', 'T'):
        r[k] = sparse_diff(csr(z1, prefix, k), csr(z2, prefix, k))
    r['graph_identical'] = bool(r['D']['identical'] and r['C']['identical'])
    if f'{prefix}|pt' in z1:
        n, tot = order_flips(csr(z1, prefix, 'C'), z1[f'{prefix}|pt'], z2[f'{prefix}|pt'])
        r['pt_order_flips_on_joined_pairs'] = n
        r['joined_pairs'] = tot
    return r


def analyse():
    arms = sorted(d for d in os.listdir(OUT) if os.path.isdir(os.path.join(OUT, d)) and d.startswith('A'))
    with open(os.path.join(OUT, 'setting.json')) as fh:
        setting = json.load(fh)
    res = dict(plan='results/prep/E27/PLAN.md', setting=setting, tasks=[dict(ds=d, fate=f) for d, f in TASKS],
               comparisons={}, gate1={}, gate2=None, reading={})
    # Gate 1: A1 against E0's stored one-thread arrays
    worst = 0.0
    g1 = {}
    for ds, fate in TASKS:
        z = load('A1', ds, fate)
        e0 = dict(np.load(os.path.join(E0_T1, f"{ds}_{fate.replace('/', '_')}.npz")))
        rows = {}
        for fam, e0fam in (('GA', 'GA'), ('CK', 'CR-CK'), ('PT', 'CR-PT')):
            for prefix, e0key in (('thin', f'E1|{e0fam}|unit|GA'), ('wtd', f'E1|{e0fam}|unit|GA-w'),
                                  ('twin', f'E1|{e0fam}|twin|GA')):
                ident, d, same_nan = dense_diff(z[f'{prefix}|R_{fam}'], e0[e0key])
                rows[f'{prefix}|{fam}'] = dict(identical=ident, max_abs=d)
                worst = max(worst, d if same_nan else float('inf'))
        g1[f'{ds}|{fate}'] = rows
    res['gate1'] = dict(rows=g1, max_abs=worst, passes=bool(worst == 0.0))
    # Stage comparisons, A1 against every other arm
    for other in [a for a in arms if a != 'A1']:
        res['comparisons'][other] = {}
        for ds, fate in TASKS:
            z1, z2 = load('A1', ds, fate), load(other, ds, fate)
            res['comparisons'][other][f'{ds}|{fate}'] = {p: compare(z1, z2, p) for p in SAMPLES}
    # Gate 2 and the reading
    def pt_key(p):
        # the weighted sample takes the thinned sample's pseudotime
        return 'thin' if p == 'wtd' else p

    def all_or_none(items):
        items = list(items)
        return None if not items else bool(all(items))

    if 'A2' in res['comparisons']:
        c2 = res['comparisons']['A2']
        pt_out = [c2[t][p]['R_PT']['max_abs'] for t in c2 for p in SAMPLES]
        res['gate2'] = dict(max_abs_R_PT=max(pt_out), passes=bool(max(pt_out) > 1e-9))
        same_graph = [(t, p) for t in c2 for p in SAMPLES if c2[t][p]['graph_identical']]
        diff_graph = [(t, p) for t in c2 for p in SAMPLES if not c2[t][p]['graph_identical']]
        moved = [(t, p) for t, p in same_graph if not c2[t][p]['R_PT']['identical']]
        h1_i = all_or_none((not c2[t][pt_key(p)]['evecs']['identical']) or (not c2[t][pt_key(p)]['pt']['identical'])
                           for t, p in moved)
        h1_ii = h1_iii = None
        if 'A3' in res['comparisons']:
            c3 = res['comparisons']['A3']
            h1_ii = all_or_none(c3[t][pt_key(p)]['pt']['identical'] and c3[t][p]['H_PT']['identical']
                                for t, p in same_graph if c3[t][p]['graph_identical'])
        if 'A4' in res['comparisons']:
            c4 = res['comparisons']['A4']
            h1_iii = all_or_none(c4[t][p]['T']['identical'] and c4[t][p]['H_PT']['identical']
                                 for t, p in same_graph if c4[t][p]['graph_identical'])
        h3 = any(c2[t][pt_key(p)]['pt']['identical'] and not c2[t][p]['R_PT']['identical'] for t, p in same_graph)
        sets_differ = [f'{t}|{p}' for t in c2 for p in SAMPLES if not c2[t][p]['D']['same_pattern']]
        res['reading'] = dict(
            samples_with_identical_graph=len(same_graph), samples_with_changed_graph=[f'{t}|{p}' for t, p in diff_graph],
            samples_whose_CR_PT_moved_with_identical_graph=len(moved),
            H1_i_diffmap_or_pt_differs_where_CR_PT_moved=h1_i,
            H1_ii_A3_reproduces_A1=h1_ii, H1_iii_A4_reproduces_A1=h1_iii,
            H1_supported=bool(moved and h1_i and h1_ii and h1_iii),
            H3_supported=bool(h3),
            H2_samples=[f'{t}|{p}' for t, p in diff_graph if not c2[t][p]['R_PT']['identical']],
            samples_whose_neighbour_sets_differ=sets_differ,
            largest_pt_change=max(c2[t][p]['pt']['max_abs'] for t in c2 for p in ('thin', 'twin')),
            largest_kernel_entries_differ=max(c2[t][p]['T']['n_entries_differ'] or 0 for t in c2 for p in SAMPLES),
            largest_pt_order_flips=max(c2[t][p].get('pt_order_flips_on_joined_pairs', 0) for t in c2
                                       for p in ('thin', 'twin')),
            largest_scored_share_change_CR_PT=max(pt_out),
            largest_scored_share_change_GA=max(c2[t][p]['R_GA']['max_abs'] for t in c2 for p in SAMPLES),
            samples_GA_moved=[f'{t}|{p}' for t in c2 for p in SAMPLES if not c2[t][p]['R_GA']['identical']],
            largest_scored_share_change_CK=max(c2[t][p]['R_CK']['max_abs'] for t in c2 for p in SAMPLES),
            components_identical_everywhere=all(c2[t][p]['pcs']['identical'] for t in c2 for p in SAMPLES),
            largest_component_change=max(c2[t][p]['pcs']['max_abs'] for t in c2 for p in SAMPLES))
    # Deviation 1: A1's components substituted at two threads (A5), and with the diffusion map at one thread (A6)
    stages = ('D', 'C', 'evecs', 'pt', 'T', 'H_GA', 'H_CK', 'H_PT')
    for arm_name in ('A5', 'A6'):
        if arm_name not in res['comparisons']:
            continue
        c = res['comparisons'][arm_name]
        first = {}
        for t in c:
            for p in SAMPLES:
                diff = [s for s in stages if s in c[t][p] and not c[t][p][s]['identical']]
                first[f'{t}|{p}'] = diff[0] if diff else None
        res['reading'][arm_name] = dict(
            components_identical=all(c[t][p]['pcs']['identical'] for t in c for p in SAMPLES),
            first_differing_stage=first,
            reproduces_A1_everywhere=all(v is None for v in first.values()),
            largest_scored_share_change_CR_PT=max(c[t][p]['R_PT']['max_abs'] for t in c for p in SAMPLES),
            largest_scored_share_change_GA=max(c[t][p]['R_GA']['max_abs'] for t in c for p in SAMPLES),
            largest_scored_share_change_CK=max(c[t][p]['R_CK']['max_abs'] for t in c for p in SAMPLES))
    if 'A5' in res['reading']:
        r5 = res['reading']['A5']
        r6 = res['reading'].get('A6')
        firsts5 = {v for v in r5['first_differing_stage'].values() if v}
        res['reading']['deviation_1'] = dict(
            components_alone=bool(r5['components_identical'] and r5['reproduces_A1_everywhere']),
            diffusion_map_second_entry=bool(firsts5 & {'evecs', 'pt'}) and bool(r6 and r6['reproduces_A1_everywhere']),
            further_entry_points=sorted(firsts5 - {'evecs', 'pt'}))
    with open(os.path.join(OUT, 'analysis.json'), 'w') as fh:
        json.dump(res, fh, indent=1, allow_nan=True)
    print(json.dumps(dict(gate1=dict(passes=res['gate1']['passes'], max_abs=res['gate1']['max_abs']),
                          gate2=res['gate2'], reading=res['reading']), indent=1))
    return 0


def main(argv):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    r = sub.add_parser('run')
    r.add_argument('--arms', default='A1,A2,A3,A4')
    r.add_argument('--cores1', default='20')
    r.add_argument('--cores2', default='20,21')
    r.add_argument('--threads2', type=int, default=2)
    a = sub.add_parser('arm')
    a.add_argument('name')
    a.add_argument('--threads', type=int, required=True)
    a.add_argument('--limit-dpt', action='store_true')
    a.add_argument('--pt-from', default=None)
    a.add_argument('--pcs-from', default=None)
    sub.add_parser('analyse')
    x = ap.parse_args(argv)
    if x.cmd == 'run':
        return run(x.arms.split(','), x.cores1, x.cores2, x.threads2)
    if x.cmd == 'arm':
        return arm(x.name, x.threads, x.limit_dpt, x.pt_from, x.pcs_from)
    return analyse()


if __name__ == '__main__':
    raise SystemExit(main(sys.argv[1:]))
