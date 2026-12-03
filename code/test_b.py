"""The test of candidate (b), written out in DESIGN_STUDY.md, section 4.3: graph absorption that takes a known
sampling design as weights. It runs once (code/run_test_b.sh), as the ruling of section 10 of
REVIEW_COORDINATOR_2026-11-24.md released it (results/test_b/ruling_section10.json) once results/rule2_se/planning.json
showed a zero loss passing rule 2 with probability of at least 0.8 on both designs. Without a ruling file it refuses
the culture, CellTag and the registered simulations, and runs only on the code-check dataset below.

Designs, known by construction (units as the registered H1: a lineage's end cluster keeps round(f x its cells), drawn
by a permutation with the draw's seed):
  A  lineage thinning: one end cluster at f = 0.5 and 0.2, each lineage in turn, draws 0-2;
  B  origin thinning (culture only): one starting population (LSK; LK = the cohorts LK and LK2) at f = 0.5 and 0.2,
     each in turn, draws 0-2; scored cells are those of the population not thinned. The thinned population's own
     scored cells are not thinned (thinned_cells), so it keeps 22.3% of its cells at f = 0.2.
  U  the noise floor: uniform thinning of the cells outside the scored set to the same number of cells as each unit of
     A or B (seed 1000 for A, 2000 for B, + 10 x the group's index + draw: independent across groups); the scored cells
     are always kept.
Estimators: GA (the registered graph absorption, binary 15-NN joined either way, tuned w = 1); GA-w (design weights
m = 1/f on the thinned cells in gene selection, principal components, neighbour lists, the walk and the end sets);
GA-out (GA with the thinned lineage's share times 1/f, renormalised; design A); DN (the registered density-normalised
absorption, c = 2, w = 1); CR-CK (absorption on the transition matrix of CellRank's connectivity kernel at its
defaults, density normalisation included; solved by the shared solver, checked against CellRank's own fate
probabilities in test_b_check.py).
Weights in the pipeline: gene selection and principal components see each thinned cell m times (weighted moments by
replication, so that with m = 1 the registered pipeline is reproduced exactly); a neighbour list (scanpy's 15-NN,
seed 0) is cut where the summed weight of the listed cells reaches 14; the walk moves to a neighbour in proportion to
its weight.
Scored sets: the benchmark's minima of later end-state cells since its gate 2 (2, primary; 5 beside), and on the
culture, by the ruling of section 10 of REVIEW_COORDINATOR_2026-11-24.md, all scored clones (primary) with the
development half beside. Rule 2, e, the guard and design B's precondition are read on every set; all clones at 2 is
the primary reading. The units are run with every scored cell at 2 kept, which holds every other set. The half at 5 is
the registered split, and at 2 that split as the benchmark extended it (stagec/extend_split.py). Skill is the
benchmark's: means within clone first, then 1 - method / floor. A failure of rule 2 is labelled 'loss shown' (the
interval's lower limit above 0) or 'no decision' (the interval holds both 0 and the point margin).

Usage  OMP_NUM_THREADS=4 MATRIX_THREADS=4 <scrl2-paper>/env/matrix/bin/python -I -B code/test_b.py <dataset> run
           [--ruling <file>]   then   ... code/test_b.py <dataset> analyse [--ruling <file>]
  dataset  check (a Wright-Fisher simulation outside the registered sets, for the code only) | larry | celltag |
           sims (the 20 registered development simulations with signal)
  --ruling  a JSON file with the coordinating session's ruling: {"released": true, "rule2_margin": 0.01,
           "rule2_upper": 0.02, "interval": "clones" or "clones_and_draws"}; required for every dataset but 'check'.
           The interval the rules read: over clones with the draws fixed (registered; the default), or over clones and
           the draws within each lineage or population. Both are always reported.
"""
import argparse
import json
import os
import subprocess
import sys
import time

import numpy as np
import scipy.sparse as sp

HERE = os.path.dirname(os.path.abspath(__file__))
FOLDER = os.path.dirname(HERE)
BENCH = '/home/zeyufu/Desktop/labs/active/scrl2-paper'
sys.path.insert(0, HERE)
sys.path.insert(1, os.path.join(BENCH, 'benchmark'))
sys.path.insert(2, os.path.join(BENCH, 'benchmark', 'stageb'))
sys.path.insert(3, os.path.join(BENCH, 'analysis', 'matrix'))
import jumplib as J  # noqa: E402

LEVELS = (0.5, 0.2)
PRIMARY = 0.2
DRAWS = (0, 1, 2)
BOOT = 1000
# Gate 2 of the benchmark: the primary minimum of later end-state cells is 2, with 5 beside. The units are run with the
# scored set at 2, so that every scored cell at either minimum is kept; the analysis reads both. On the culture the half
# at 5 is the registered split, and at 2 that split as the benchmark extended it to the added clones.
PRIMARY_MIN = 2
MINIMA = (2, 5)
# the culture's scored sets, (half, minimum), the primary first (the ruling of section 10); CellTag has no halves
SETS = {'larry': (('all', 2), ('development', 2), ('all', 5), ('development', 5)), 'celltag': (('all', 2), ('all', 5))}
SPLIT = os.path.join(BENCH, 'results', 'matrix', 'splits', 'larry_clones.json')
SPLIT_EXTENDED = os.path.join(BENCH, 'results', 'benchmark', 'stagec', 'splits', 'larry_clones_min2.json')
DN_C = 2.0
SIMS = [f'M100_K3_s{s}_r{r}' for r in range(5) for s in ('025', '050', '100', '200')]
CHECK = 'M100_K3_s200_r90'                         # outside the registered development and held-out sets
RULE1 = (0.5, 0.75)


# ------------------------------------------------------------------------------------------------------------ data
def load(ds, min_later=None, expression=True, half='development'):
    """Expression (as the registered pipeline takes it), labels, ends, scored cells with their clones and truth, at
    the given minimum of later end-state cells (None: the registered 5), on the culture's development half or on all
    its scored clones (half='all'). expression=False leaves X out (scoring only; the labels are then the same column of
    the benchmark's obs.csv, which the full load checks against them)."""
    if ds in ('larry', 'celltag'):
        import common as C
        import truth as T
        o = T.read_obs(ds)
        d = C.load_lineage_data(ds) if expression else dict(X=None, day=o['day'], state=o['state'])
        assert np.array_equal(o['day'], d['day']) and np.array_equal(o['state'], d['state'])
        ends = list(T.manifest(ds)['ends'])
        t = T.load(ds, min_later)
        rows, clone = t['rows'], t['clone_of_row']
        if ds == 'larry':
            with open(SPLIT_EXTENDED if t['rule']['min_later'] < 5 else SPLIT) as fh:
                dev = set(int(c) for c in json.load(fh)['development'])
            sel = np.isin(o['clone'][rows], list(dev)) if half == 'development' else np.ones(len(rows), bool)
            pop = np.where(o['cohort'] == 'LSK', 'LSK', np.where(np.isin(o['cohort'], ('LK', 'LK2')), 'LK', ''))
            cl, _ = T.cohort_clones(o['clone'], o['cohort'])
            for c in np.unique(cl[(pop == '') & (cl >= 0)]):           # unmatched cells: their clone's population
                v, n = np.unique(pop[(cl == c) & (pop != '')], return_counts=True)
                if len(v):
                    pop[(cl == c) & (pop == '')] = v[n.argmax()]
        else:
            sel = np.ones(len(rows), bool)
            pop = None
        return dict(ds=ds, kind='normalised', X=d['X'], labels=d['state'], ends=ends, K=len(ends),
                    end_of=np.array([ends.index(s) if s in ends else -1 for s in d['state']]),
                    scored=rows[sel], clone=clone[sel], counts=t['counts'][sel],
                    strata={k: v[sel] for k, v in t['strata_counts'].items()}, end_cells=t['end_cells'], pop=pop,
                    n=len(d['state']), min_later=t['rule']['min_later'], half=half if ds == 'larry' else 'all')
    import wf_generate as G
    z = G.generate(ds)
    lab = z['labels']
    ends = sorted(set(lab) - {'start', 'mid'})
    end_of = np.array([ends.index(s) if s in ends else -1 for s in lab])
    scored = np.flatnonzero(end_of < 0)
    return dict(ds=ds, kind='sim', X=z['X'], labels=lab, ends=ends, K=len(ends), end_of=end_of, scored=scored,
                clone=scored.copy(), x_true=z['x'], t_true=z['t'], pop=None, n=len(lab))


# -------------------------------------------------------------------------------------------------------- pipeline
def pcs_weighted(D, keep, m):
    """The registered pipeline's principal components of the kept cells, with each kept cell entering gene selection
    and the components m times (m = 1: exactly the registered pipeline)."""
    rep = np.repeat(np.arange(len(keep)), m)
    first = np.cumsum(m) - m
    if D['kind'] == 'sim':
        Xk = np.asarray(D['X'][keep], np.float64)
        Xe = Xk[rep]
        mean = Xe.mean(0)
        _, _, Vt = np.linalg.svd(Xe - mean, full_matrices=False)
        return (Xk - mean) @ Vt[:50].T
    import anndata as ad
    import scanpy as sc
    a = ad.AnnData(D['X'][keep][rep].copy())
    sc.pp.log1p(a)
    sc.pp.highly_variable_genes(a, n_top_genes=2000, flavor='seurat')
    a = a[:, a.var['highly_variable'].to_numpy()].copy()
    sc.pp.pca(a, n_comps=50, svd_solver='arpack', random_state=0)
    return np.asarray(a.obsm['X_pca'], np.float64)[first]


def neighbours(pcs):
    import anndata as ad
    import scanpy as sc
    a = ad.AnnData(np.zeros((len(pcs), 1), np.float32))
    a.obsm['X_pca'] = np.asarray(pcs, np.float32)
    sc.pp.neighbors(a, n_neighbors=15, n_pcs=pcs.shape[1], use_rep='X_pca', random_state=0)
    return a.obsp['distances'].tocsr(), a.obsp['connectivities'].tocsr()


def ck_transition(Dm, conn):
    """CellRank's connectivity kernel at its defaults (density normalisation on), as the registered CR-CK."""
    import anndata as ad
    import cellrank as cr
    a = ad.AnnData(np.zeros((conn.shape[0], 1), np.float32))
    a.obs_names = [f'c{i}' for i in range(conn.shape[0])]
    a.obsp['connectivities'] = conn
    a.obsp['distances'] = Dm
    k = cr.kernels.ConnectivityKernel(a).compute_transition_matrix()
    return sp.csr_matrix(k.transition_matrix)


def weighted_lists(Dm, m, k=15):
    """Each cell's list, nearest first, cut where the summed weight of the listed cells reaches k - 1; the walk moves
    to a neighbour in proportion to its weight (W_ij = m_j on the lists joined either way)."""
    Dm = Dm.tocsr()
    rows, cols = [], []
    for i in range(Dm.shape[0]):
        js = Dm.indices[Dm.indptr[i]:Dm.indptr[i + 1]]
        ds = Dm.data[Dm.indptr[i]:Dm.indptr[i + 1]]
        js = js[np.argsort(ds, kind='stable')]
        js = js[ds[np.argsort(ds, kind='stable')] > 0]
        cum = np.cumsum(m[js])
        r = int(np.searchsorted(cum, k - 1)) + 1          # first position where the summed weight reaches k - 1
        js = js[:r]
        rows.append(np.full(len(js), i))
        cols.append(js)
    r, c = np.concatenate(rows), np.concatenate(cols)
    A = sp.csr_matrix((np.ones(len(r)), (r, c)), shape=Dm.shape)
    A = ((A + A.T) > 0).astype(float).tocsr()
    return (A @ sp.diags(np.asarray(m, float))).tocsr()


def estimators(D, keep, m, thinned_lineage=None, f=None, which=('GA', 'GA-w', 'GA-out', 'DN', 'CR-CK')):
    """Shares of the kept cells under each estimator."""
    out = {}
    end_of = D['end_of'][keep]
    K = D['K']
    if {'GA', 'GA-out', 'DN', 'CR-CK'} & set(which):
        pcs = pcs_weighted(D, keep, np.ones(len(keep), int))
        Dm, conn = neighbours(pcs)
        if 'GA' in which or 'GA-out' in which:
            out['GA'] = J.solve(J.sym_binary(Dm), end_of, K).H
        if 'GA-out' in which and thinned_lineage is not None:
            P = out['GA'].copy()
            P[:, thinned_lineage] /= f
            out['GA-out'] = P / P.sum(1, keepdims=True)
        if 'DN' in which:
            out['DN'] = J.solve(J.density_normalised(Dm, DN_C), end_of, K).H
        if 'CR-CK' in which:
            out['CR-CK'] = J.solve(ck_transition(Dm, conn), end_of, K).H
    if 'GA-w' in which:
        if np.all(m == 1) and 'GA' in out:
            out['GA-w'] = out['GA']
        else:
            pcs_w = pcs_weighted(D, keep, m)
            Dm_w, _ = neighbours(pcs_w)
            out['GA-w'] = J.solve(weighted_lists(Dm_w, m), end_of, K).H
    return out


# ----------------------------------------------------------------------------------------------------------- units
def unit_list(D):
    U = [dict(design='full', group='all', f=1.0, draw=0)]
    for f in LEVELS:
        for g in D['ends']:
            for s in DRAWS:
                U.append(dict(design='A', group=g, f=f, draw=s))
                U.append(dict(design='UA', group=g, f=f, draw=s))
        if D['pop'] is not None:
            for g in ('LSK', 'LK'):
                for s in DRAWS:
                    U.append(dict(design='B', group=g, f=f, draw=s))
                    U.append(dict(design='UB', group=g, f=f, draw=s))
    return U


def thinned_cells(D, u):
    """Cells the design may thin, and the kept mask."""
    n = D['n']
    if u['design'] in ('A', 'UA'):
        idx = np.flatnonzero(D['labels'] == u['group'])
    else:
        idx = np.flatnonzero(D['pop'] == u['group'])
        # The scored cells of both populations are left out of the thinning, so the thinned population keeps all of its
        # own scored cells (728 LSK, 705 LK at 2 later end-state cells), which design B does not score: at f = 0.2 it
        # keeps 22.3% of its cells, not 20%. GA-w weights them by 1. (Comment corrected on 2026-11-26; it said that this
        # line was never needed. The code is as it ran.)
        idx = np.setdiff1d(idx, D['scored'])
    kept = np.random.default_rng(u['draw']).permutation(idx)[:int(round(u['f'] * len(idx)))]
    keep = np.ones(n, bool)
    keep[idx] = False
    keep[kept] = True
    if u['design'] in ('UA', 'UB'):                           # the same number of cells, thinned uniformly
        target = int(keep.sum())
        sc = np.zeros(n, bool)
        sc[D['scored']] = True
        others = np.flatnonzero(~sc)
        # a seed for each lineage or population and draw: the twins are independent across groups, as the design's
        # units are (one seed per draw made them nested across lineages, and the floor's error then did not average)
        groups = list(D['ends']) if u['design'] == 'UA' else ['LSK', 'LK']
        seed = (1000 if u['design'] == 'UA' else 2000) + 10 * groups.index(u['group']) + u['draw']
        pick = np.random.default_rng(seed).permutation(others)[:target - int(sc.sum())]
        keep = sc.copy()
        keep[pick] = True
    return idx, keep


def unit_name(u):
    return f"{u['design']}_{u['group']}_{u['f']}_{u['draw']}"


def scored_of(D, u):
    """Scored cells of a unit: for design B, those of the population not thinned."""
    if u['design'] in ('B', 'UB'):
        return D['scored'][D['pop'][D['scored']] != u['group']]
    return D['scored']


def run_unit(D, u):
    if u['design'] == 'full':
        keep = np.ones(D['n'], bool)
        m = np.ones(D['n'], int)
        P = estimators(D, np.flatnonzero(keep), m)
        return {k: v for k, v in P.items()}, keep
    idx, keep = thinned_cells(D, u)
    kept = np.flatnonzero(keep)
    if u['design'] in ('UA', 'UB'):
        P = estimators(D, kept, np.ones(len(kept), int), which=('GA',))
    else:
        m = np.ones(D['n'], int)
        m[idx] = int(round(1 / u['f']))
        lin = D['ends'].index(u['group']) if u['design'] == 'A' else None
        which = ('GA', 'GA-w', 'GA-out', 'DN', 'CR-CK') if u['design'] == 'A' else ('GA', 'GA-w', 'DN', 'CR-CK')
        P = estimators(D, kept, m[kept], lin, u['f'], which)
    full = {}
    for k, v in P.items():
        Hf = np.full((D['n'], D['K']), np.nan)
        Hf[kept] = v
        full[k] = Hf
    return full, keep


# -------------------------------------------------------------------------------------------------------- analysis
def per_clone_brier(D, P, cells):
    """Per-cell noise-corrected Brier score and the floor's, for the scored cells `cells` (benchmark rules)."""
    import scores as S
    import truth as T
    pos = {c: q for q, c in enumerate(D['scored'])}
    q = np.array([pos[c] for c in cells])
    counts = D['counts'][q]
    y = counts / counts.sum(1, keepdims=True)
    plug = S.correction_strata_plugin({k: v[q] for k, v in D['strata'].items()})
    floor_row = D['end_cells'] / D['end_cells'].sum()
    Pf, _ = T.fill_missing(P[cells], floor_row)
    return S.brier(Pf, y) - plug, S.brier(np.tile(floor_row, (len(q), 1)), y) - plug, D['clone'][q]


def per_clone_scores(D, P, cells):
    """Means within clone of the corrected Brier score of P and of the floor's, and the clones: the benchmark's skill is
    1 - (mean over clones of the first) / (mean over clones of the second) (score_dryrun.clone_skill)."""
    import scores as S
    sm, sf, cl = per_clone_brier(D, P, cells)
    u, am = S.by_clone(sm, cl)
    _, af = S.by_clone(sf, cl)
    return am, af, u


def draw_resamples(keys, reps, seed):
    """How often each unit enters each resample: within each group (lineage or population), its draws are drawn with
    replacement. keys: the units' (group, draw), in the order of the per-unit values."""
    rng = np.random.default_rng(seed)
    groups = {}
    for q, (g, _) in enumerate(keys):
        groups.setdefault(g, []).append(q)
    M = np.zeros((reps, len(keys)))
    for b in range(reps):
        for idx in groups.values():
            np.add.at(M[b], rng.choice(idx, len(idx)), 1)
    return M


def combine(vals, mult, keys, inflate):
    """The mean of the per-unit values, each counted mult times. With inflate, each unit's deviation from its group's
    mean is first scaled by sqrt(R / (R - 1)), R the group's draws: resampling R draws shrinks their variance by
    (R - 1) / R, and the scaling undoes it."""
    vals = np.asarray(vals, float)
    if inflate:
        gs = np.array([g for g, _ in keys])
        adj = vals.copy()
        for g in np.unique(gs):
            q = gs == g
            R = int(q.sum())
            if R > 1:
                m = vals[q].mean()
                adj[q] = m + np.sqrt(R / (R - 1)) * (vals[q] - m)
        vals = adj
    return float((vals * mult).sum() / mult.sum())


def analyse(D, units_dir, margins):
    """Section 4.3: Delta, the floor, e with its interval, the guard, rules 1-2 (and 3's inputs), the alternatives.
    Every interval is computed two ways: over clones with the draws fixed (the registered form), and over clones and,
    within each lineage or population, its draws (a design unit with its uniform twin). The rules read the form that
    margins['interval'] names: 'clones' unless the ruling says 'clones_and_draws'."""
    interval = margins.get('interval', 'clones')
    full = dict(np.load(os.path.join(units_dir, 'full_all_1.0_0.npz')))
    clones_all = np.unique(D['clone'])
    rng = np.random.default_rng(0)
    boot = [np.bincount(np.searchsorted(clones_all, rng.choice(clones_all, len(clones_all))),
                        minlength=len(clones_all)) for _ in range(BOOT)]
    cpos = {c: q for q, c in enumerate(clones_all)}
    pos_sc = {c: q for q, c in enumerate(D['scored'])}

    def weighted_mean(vals, cells, w):
        cw = np.array([w[cpos[D['clone'][pos_sc[c]]]] for c in cells], float)
        return float((vals * cw).sum() / cw.sum()) if cw.sum() > 0 else np.nan

    out = {}
    designs = ('A', 'B') if D['pop'] is not None else ('A',)
    for dz in designs:
        for f in LEVELS:
            rec = dict(design=dz, f=f, interval=interval)
            tv = {}                                         # estimator -> list of (cells, per-cell TV), one per unit
            skills = {}
            gaw = {}                                        # group -> draw -> (cells, GA-w shares)
            keys = []                                       # the units' (group, draw), in the order of the lists
            for g in (D['ends'] if dz == 'A' else ('LSK', 'LK')):
                for s in DRAWS:
                    u = dict(design=dz, group=g, f=f, draw=s)
                    path = os.path.join(units_dir, unit_name(u) + '.npz')
                    uu = dict(design='U' + dz, group=g, f=f, draw=s)
                    pu = os.path.join(units_dir, unit_name(uu) + '.npz')
                    if not (os.path.exists(path) and os.path.exists(pu)):
                        continue
                    Pd, Pu = dict(np.load(path)), dict(np.load(pu))
                    cells = scored_of(D, u)
                    keys.append((g, s))
                    for est in [k for k in Pd if k not in ('keep',)]:
                        ref = full['GA'] if est in ('GA-w', 'GA-out') else full[est]
                        tv.setdefault(est, []).append((cells, J.tv_rows(Pd[est][cells], ref[cells])))
                    tv.setdefault('floor', []).append((cells, J.tv_rows(Pu['GA'][cells], full['GA'][cells])))
                    if 'GA-w' in Pd:
                        gaw.setdefault(g, {})[s] = (cells, Pd['GA-w'])
                    if D['kind'] != 'sim':
                        for est in ('GA', 'GA-w', 'GA-out', 'DN', 'CR-CK'):
                            if est in Pd:
                                skills.setdefault(est, []).append(per_clone_scores(D, Pd[est], cells))
            if not tv:
                continue
            rec['units'] = [f'{g}_{s}' for g, s in keys]
            Mdraw = draw_resamples(keys, BOOT, seed=1)
            ones_u = np.ones(len(keys))

            def unit_delta(est, w):
                return np.array([weighted_mean(t, c, w) for c, t in tv[est]])

            def both_forms(per_rep):
                """Resampled means: per_rep[b] holds the per-unit values under the clone weights of resample b."""
                return {'clones': np.array([combine(v, ones_u, keys, False) for v in per_rep]),
                        'clones_and_draws': np.array([combine(v, Mdraw[b], keys, True) for b, v in enumerate(per_rep)])}

            def ci(x):
                return [float(np.nanquantile(x, 0.025)), float(np.nanquantile(x, 0.975))]

            one = np.ones(len(clones_all))
            pt = {est: combine(unit_delta(est, one), ones_u, keys, False) for est in tv}
            bs = {est: both_forms([unit_delta(est, w) for w in boot]) for est in tv}
            d_ga, d0 = pt['GA'], pt['floor']
            guard = dict(delta_GA=d_ga, delta_0=d0, above_floor=d_ga - d0,
                         above_floor_ci95={k: ci(bs['GA'][k] - bs['floor'][k]) for k in bs['GA']})
            guard['part1'] = bool(guard['above_floor_ci95'][interval][0] > 0)
            guard['part2'] = bool(d0 <= 0.5 * d_ga)
            guard['holds'] = guard['part1'] and guard['part2']
            rec['guard'] = guard
            rec['delta'] = pt
            rec['plain_ratio'] = {est: pt[est] / d_ga if d_ga > 0 else np.nan for est in pt if est != 'floor'}
            e = {}
            for est in pt:
                if est in ('floor', 'GA'):
                    continue
                e[est] = dict(e=(pt[est] - d0) / (d_ga - d0) if d_ga != d0 else np.nan,
                              ci95={k: ci((bs[est][k] - bs['floor'][k]) / (bs['GA'][k] - bs['floor'][k]))
                                    for k in bs[est]})
                e[est]['rule1'] = bool(guard['holds'] and e[est]['e'] <= RULE1[0]
                                       and e[est]['ci95'][interval][1] < RULE1[1])
            rec['e'] = e
            # the second noise floor: the change between two independent draws of the same design under GA-w
            pairs = []
            for dd in gaw.values():
                ks = sorted(dd)
                for i in range(len(ks)):
                    for j in range(i + 1, len(ks)):
                        c, Pi = dd[ks[i]]
                        pairs.append(float(J.tv_rows(Pi[c], dd[ks[j]][1][c]).mean()))
            rec['GA-w_between_draws'] = float(np.mean(pairs)) if pairs else None
            if skills:
                def unit_skill(lst, w):
                    """The benchmark's skill of each unit; w counts each clone in a bootstrap resample."""
                    vals = []
                    for am, af, cl in lst:
                        cw = np.array([w[cpos[c]] for c in cl], float)
                        vals.append(1 - (am * cw).sum() / (af * cw).sum())
                    return np.array(vals)
                sk = {est: combine(unit_skill(v, one), ones_u, keys, False) for est, v in skills.items()}
                rec['skill'] = sk
                if 'GA-w' in skills:
                    lb = both_forms([unit_skill(skills['GA'], w) - unit_skill(skills['GA-w'], w) for w in boot])
                    loss = sk['GA'] - sk['GA-w']
                    rec['rule2'] = dict(loss=loss, ci95={k: ci(v) for k, v in lb.items()},
                                        margin=margins['rule2_margin'], upper=margins['rule2_upper'])
                    lo, hi = rec['rule2']['ci95'][interval]
                    rec['rule2']['holds'], rec['rule2']['failure'] = rule2_verdict(loss, lo, hi, margins)
            out[f'{dz}_{f}'] = rec
    if D['kind'] == 'sim':                                      # rule 3's simulation arm: error against the truth
        out['error_vs_truth'] = {}
        for f in LEVELS:
            err = {}
            for g in D['ends']:
                for s in DRAWS:
                    path = os.path.join(units_dir, unit_name(dict(design='A', group=g, f=f, draw=s)) + '.npz')
                    if os.path.exists(path):
                        Pd = dict(np.load(path))
                        for est in ('GA', 'GA-w'):
                            err.setdefault(est, []).append(float(((Pd[est][D['scored']] -
                                                                   D['x_true'][D['scored']]) ** 2).sum(1).mean()))
            out['error_vs_truth'][str(f)] = {k: float(np.mean(v)) for k, v in err.items()}
    return out


def rule2_verdict(loss, lo, hi, margins):
    """Rule 2 holds when the loss is at most the point margin and the interval's upper limit is below the upper limit.
    A failure ends the candidate either way, and its kind is named (the ruling of section 10): 'loss shown' when the
    interval's lower limit is above 0; otherwise 'no decision', since the interval then holds both 0 and the point
    margin (a failure with the lower limit at or below 0 has an estimate above the point margin, or an upper limit at
    or above the upper limit, and either puts the point margin inside the interval)."""
    holds = bool(loss <= margins['rule2_margin'] and hi < margins['rule2_upper'])
    return holds, (None if holds else ('loss shown' if lo > 0 else 'no decision'))


def precondition_b2(D, X, reps=2000):
    """Design B's second precondition (section 4.3): the starting population adds nothing to the reference trained on
    clones beyond state. The reference (k = 15 nearest neighbours on cell state X of the scored cells, cross-fitted by
    clone in five folds, benchmark/truth.py) is fitted without the label, and with it: each cell's neighbours restricted
    to its own population. Returns the paired difference in skill (with minus without) and its 95% interval from
    `reps` resamples of clones; the label adds when the interval lies above zero, and design B then gets no verdict."""
    import scores as S
    import truth as T
    cells = D['scored']
    y = D['counts'] / D['counts'].sum(1, keepdims=True)
    cl = D['clone']
    pop = np.asarray(D['pop'])[cells]
    m0 = T.clone_reference(X, y, cl)
    m1 = np.full_like(m0, np.nan)
    for g in np.unique(pop):
        s = pop == g
        m1[s] = T.clone_reference(X[s], y[s], cl[s])
    P0 = np.full((D['n'], D['K']), np.nan)
    P1 = P0.copy()
    P0[cells], P1[cells] = m0, m1
    s0, sf, c = per_clone_brier(D, P0, cells)
    s1, _, _ = per_clone_brier(D, P1, cells)
    _, a0 = S.by_clone(s0, c)
    _, a1 = S.by_clone(s1, c)
    _, af = S.by_clone(sf, c)
    diff = float((a0.mean() - a1.mean()) / af.mean())
    idx = np.random.default_rng(0).integers(0, len(af), (reps, len(af)))
    b = (a0[idx].mean(1) - a1[idx].mean(1)) / af[idx].mean(1)
    ci = [float(np.quantile(b, 0.025)), float(np.quantile(b, 0.975))]
    return dict(skill_without_label=float(1 - a0.mean() / af.mean()), skill_with_label=float(1 - a1.mean() / af.mean()),
                difference=diff, ci95=ci, label_adds=bool(ci[0] > 0), cells=int(len(cells)), clones=int(len(af)))


# ------------------------------------------------------------------------------------------------------------ main
def released(ds, ruling):
    if ds == 'check':
        return dict(rule2_margin=0.01, rule2_upper=0.02, interval='clones_and_draws')
    if not ruling:
        raise SystemExit('The test of (b) is held until the ruling on the benchmark\'s power figure. Pass --ruling.')
    with open(ruling) as fh:
        r = json.load(fh)
    if not r.get('released'):
        raise SystemExit('The ruling does not release the test.')
    interval = r.get('interval', 'clones')
    if interval not in ('clones', 'clones_and_draws'):
        raise SystemExit(f'unknown interval {interval!r}')
    return dict(rule2_margin=float(r['rule2_margin']), rule2_upper=float(r['rule2_upper']), interval=interval)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('dataset')
    ap.add_argument('action', choices=('precondition', 'run', 'analyse'))
    ap.add_argument('--ruling', default=None)
    a = ap.parse_args()
    margins = released(a.dataset, a.ruling)
    names = [CHECK] if a.dataset == 'check' else (SIMS if a.dataset == 'sims' else [a.dataset])
    commit = subprocess.run(['git', '-C', BENCH, 'rev-parse', '--short', 'HEAD'], capture_output=True,
                            text=True).stdout.strip()
    real = a.dataset in ('larry', 'celltag')
    for name in names:
        out = os.path.join(FOLDER, 'results', 'test_b', a.dataset, name)
        units_dir = os.path.join(out, 'units')
        os.makedirs(units_dir, exist_ok=True)
        if a.action == 'precondition':
            import truth as T
            if name != 'larry':
                raise SystemExit('design B applies to the culture only')
            for half, k in SETS[name]:
                D = load(name, k, expression=False, half=half)
                pcs = np.load(os.path.join(T.inputs_dir(name), 'pca50.npy')).astype(float)
                res = precondition_b2(D, pcs[D['scored']])
                res.update(harness_commit=commit, min_later=k, half=half)
                with open(os.path.join(out, f'precondition_b2_{half}_min{k}.json'), 'w') as fh:
                    json.dump(res, fh, indent=1)
                print(json.dumps(res, indent=1))
        elif a.action == 'run':
            # every scored cell of every clone at 2 is kept, which holds every scored set
            D = load(name, PRIMARY_MIN, half='all') if real else load(name)
            for u in unit_list(D):
                path = os.path.join(units_dir, unit_name(u) + '.npz')
                if os.path.exists(path):
                    continue
                from machine import heavy_window           # the author's heavy window (code/machine.py)
                alive = heavy_window()
                if alive:
                    print(f'stopped before {unit_name(u)}: the heavy window is open ({alive[0][:120]})', flush=True)
                    return 3
                t0 = time.time()
                P, keep = run_unit(D, u)
                np.savez_compressed(path, keep=keep, **P)
                print(f'{name} {unit_name(u)}: {int(keep.sum())} cells, {time.time() - t0:.0f} s', flush=True)
        else:
            sets = SETS[name] if real else ((None, None),)
            res = dict(dataset=name, harness_commit=commit, margins=margins, rules_read_at_f=PRIMARY,
                       primary_set=f'{sets[0][0]}@{sets[0][1]}' if real else None, sets={})
            for half, k in sets:
                D = load(name, k, expression=False, half=half) if real else load(name)
                rk = analyse(D, units_dir, margins)
                pre = os.path.join(out, f'precondition_b2_{half}_min{k}.json')
                if D['pop'] is not None:
                    if not os.path.exists(pre):
                        rk['design_B'] = 'no verdict: the second precondition has not been checked'
                    else:
                        with open(pre) as fh:
                            p2 = json.load(fh)
                        rk['design_B'] = 'no verdict: the starting population adds to the reference' \
                            if p2['label_adds'] else 'verdict allowed'
                        rk['precondition_b2'] = p2
                res['sets'][f'{half}@{k}'] = rk
            with open(os.path.join(out, 'analysis.json'), 'w') as fh:
                json.dump(res, fh, indent=1, default=lambda o: o.item() if hasattr(o, 'item') else
                          (o.tolist() if hasattr(o, 'tolist') else str(o)))
            print(json.dumps({k: {q: v for q, v in r.items() if q.startswith(('A_', 'B_', 'error'))}
                              for k, r in res['sets'].items()}, indent=1, default=str)[:4000])
    return 0


if __name__ == '__main__':
    sys.exit(main())
