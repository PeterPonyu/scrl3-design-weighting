"""The protocol for confirmation data of candidate (b) (DESIGN_STUDY.md, section 4.6, with the amendments of section 12
of REVIEW_COORDINATOR_2026-11-24.md): designs constructed on a snapshot, the two estimators, the two estimands, the
intervals and the rules. The drivers (protocol_synthetic.py, protocol_planning_run.py, protocol_confirm.py) call it.

A dataset enters as a *bundle*, built by an adapter:
  name, kind        'expr' (expression) or 'sim' (a Wright-Fisher simulation)
  n, X              the snapshot's cells; for 'expr' the log1p expression on the snapshot's variable genes (sparse),
                    for 'sim' the 50 observed dimensions
  X_stored_all      ('expr', optional) the stored expression on every gene, only for the planning run's comparison
                    with genes selected again on each unit
  labels, ends, end_of   each cell's annotation, the fates, each cell's fate index (-1: in no fate's end population)
  scored            the scored cells (indices into the snapshot); clone, counts, strata, end_cells: their truth, as the
                    benchmark computes it (clone of each scored cell; composition counts over the fates; the strata
                    counts of the noise correction; the end population sizes, for the floor)
  pop, cohort       ('expr', optional) each cell's starting population and cohort, '' for none
  x_true, start     ('sim') the true fate probabilities of every cell; the 'start' cells

Designs (f = 0.2, R draws of each group, a uniform twin for each unit):
  A  a fate's end population, the scored cells never thinned; the unit reads every scored cell
  B  a starting population, all of its cells alike (its scored cells too); the unit reads the other population's
     scored cells
  C  a cohort (the negative control), as B with the cohort in place of the population
  O  (simulations) the 'mid' cells committed toward one fate (true probability above 0.5 for it), each fate in turn:
     a design that acts away from the end populations, on a fate-biased population as design B does; the unit reads
     the 'start' cells. (Thinning every 'mid' cell alike was tried first, on the code-check simulation outside the
     registered sets: it left nothing to correct, C(GA) 5e-5 against the twin's 8e-5.)
The twin keeps the unit's read cells and draws the rest uniformly from the snapshot's other cells, to the unit's size.
Every unit and twin has its own seed: the first 8 hex digits of SHA-256('<dataset>|<design>|<group>|<draw>') and of
'<dataset>|twin|<design>|<group>|<draw>'.

Estimators: GA (graph absorption: 50 principal components, 15-NN joined either way, binary weights, absorbing ends);
GA-w (weights 1/f on the thinned cells in the components, the neighbour lists, the walk and the end sets); beside, on
design A: GA-out (GA's thinned share times 1/f, renormalised), DN (density-normalised, c = 2), CR-CK (CellRank's
connectivity kernel). genes='fixed': the components come from the snapshot's genes as given (the confirmation data);
genes='reselect': each unit selects its 2,000 variable genes again (weighted by replication for GA-w), as in section
4.3 (the planning run's comparison only).

Estimands, in squared distance (the sum over fates of squared differences of shares), per read cell, averaged over a
group's read cells, then over the design's groups (each group equally):
  C(X)  the mean over pairs of draws of the product of the two draws' changes from X's shares on the full snapshot
  N(X)  half the mean squared distance between two draws
  e_S = (C(GA-w) - C(twin)) / (C(GA) - C(twin));  q = (N(GA-w) - N(GA)) / (C(GA) - C(GA-w))
Intervals: normal, 95%, with variance = over clones (BOOT resamples of clones, seed 0, draws fixed) + between draws
(the delete-one-draw jackknife within each group, the twin's draw left out with the design's; ratios linearised).
Rules (section 4.6, point 4): guard (lower limit of C(GA) - C(twin) above 0; C(twin) at most a quarter of C(GA));
S (e_S at most 0.25, upper limit below 0.5); P, read only where S holds (upper limit of q below 1); K (loss of skill,
GA minus GA-w, the mean over groups, at most 0.01, upper limit below 0.02; a failure named 'loss shown' or 'no
decision'); L (design A, per fate: the twin's skill minus GA-w's; 'loss shown' when the interval lies wholly above
0.01; 'passes' at most 0.01 with the upper limit below 0.02; otherwise 'not decided'; the same reading against GA on
the thinned data beside)."""
import hashlib
import itertools
import json
import os
import sys
import time
import warnings

import numpy as np

warnings.filterwarnings('ignore', category=FutureWarning)
warnings.filterwarnings('ignore', message='pkg_resources is deprecated')

HERE = os.path.dirname(os.path.abspath(__file__))
FOLDER = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import test_b as TB  # noqa: E402  (pipeline pieces; its import puts the harness's modules on the path)
import jumplib as J  # noqa: E402

F = 0.2
BOOT = 2000
Z = 1.959963984540054
GUARD_FLOOR = 0.25
RULE_S = (0.25, 0.5)
RULE_P_UPPER = 1.0
RULE_K = (0.01, 0.02)
RULE_L = (0.01, 0.02)
ESTIMATORS_BESIDE = ('GA-out', 'DN', 'CR-CK')


def seed_of(*parts):
    return int(hashlib.sha256('|'.join(str(p) for p in parts).encode('utf-8')).hexdigest()[:8], 16)


# ----------------------------------------------------------------------------------------------------------- units
def design_groups(B, design):
    if design == 'A':
        return list(B['ends'])
    if design == 'B':
        return list(B['b_groups'])
    if design == 'C':
        return list(B['c_groups'])
    if design == 'O':
        return list(B['ends'])
    raise ValueError(design)


def thin(B, u):
    """The unit's kept mask, the thinned cells kept (weighted 1/f in GA-w) and the cells it reads."""
    n = B['n']
    scored = np.zeros(n, bool)
    scored[B['scored']] = True
    d, g = u['design'], u['group']
    if d == 'A':
        idx = np.flatnonzero((B['end_of'] == B['ends'].index(g)) & ~scored)
        read = np.asarray(B['scored'])
    elif d in ('B', 'C'):
        lab = B['pop'] if d == 'B' else B['cohort']
        idx = np.flatnonzero(lab == g)
        read = np.asarray(B['scored'])[lab[B['scored']] != g]
        read = read[lab[read] != '']
    elif d == 'O':
        k = B['ends'].index(g)
        idx = np.flatnonzero((B['labels'] == 'mid') & (B['x_true'][:, k] > 0.5))
        read = np.flatnonzero(B['labels'] == 'start')
    else:
        raise ValueError(d)
    rng = np.random.default_rng(seed_of(B['name'], d, g, u['draw']))
    kept = rng.permutation(idx)[:int(round(u['f'] * len(idx)))]
    keep = np.ones(n, bool)
    keep[idx] = False
    keep[kept] = True
    assert keep[read].all()
    return keep, kept, read


def twin_keep(B, u, size, read):
    rng = np.random.default_rng(seed_of(B['name'], 'twin', u['design'], u['group'], u['draw']))
    keep = np.zeros(B['n'], bool)
    keep[read] = True
    others = np.flatnonzero(~keep)
    keep[rng.permutation(others)[:size - len(read)]] = True
    return keep


def unit_name(u, genes='fixed', twin=False):
    tag = '' if genes == 'fixed' else '_reselect'
    return f"{'T' if twin else ''}{u['design']}_{u['group']}_{u['f']}_{u['draw']}{tag}"


# ------------------------------------------------------------------------------------------------------ estimators
def pcs(B, keep_idx, m, genes):
    """50 principal components of the kept cells, each kept cell counted m times."""
    if B['kind'] == 'sim':
        return TB.pcs_weighted(dict(kind='sim', X=B['X']), keep_idx, m)
    if genes == 'reselect':
        return TB.pcs_weighted(dict(kind='normalised', X=B['X_stored_all']), keep_idx, m)
    import anndata as ad
    import scanpy as sc
    rep = np.repeat(np.arange(len(keep_idx)), m)
    first = np.cumsum(m) - m
    a = ad.AnnData(B['X'][keep_idx][rep].astype(np.float32))
    sc.pp.pca(a, n_comps=50, svd_solver='arpack', random_state=0)
    return np.asarray(a.obsm['X_pca'], np.float64)[first]


def estimators(B, keep_idx, m, which, genes='fixed', thinned_end=None, f=None):
    out = {}
    end_of = B['end_of'][keep_idx]
    K = len(B['ends'])
    if set(which) & {'GA', 'GA-out', 'DN', 'CR-CK'}:
        Dm, conn = TB.neighbours(pcs(B, keep_idx, np.ones(len(keep_idx), int), genes))
        out['GA'] = J.solve(J.sym_binary(Dm), end_of, K).H
        if 'GA-out' in which and thinned_end is not None:
            P = out['GA'].copy()
            P[:, thinned_end] /= f
            out['GA-out'] = P / P.sum(1, keepdims=True)
        if 'DN' in which:
            out['DN'] = J.solve(J.density_normalised(Dm, TB.DN_C), end_of, K).H
        if 'CR-CK' in which:
            out['CR-CK'] = J.solve(TB.ck_transition(Dm, conn), end_of, K).H
    if 'GA-w' in which:
        if np.all(m == 1):
            out['GA-w'] = out['GA']
        else:
            Dm_w, _ = TB.neighbours(pcs(B, keep_idx, m, genes))
            out['GA-w'] = J.solve(TB.weighted_lists(Dm_w, m), end_of, K).H
    return out


def run_unit(B, u, which, genes='fixed'):
    """The unit and its twin: shares at the read cells (NaN where a cell has none)."""
    keep, kept, read = thin(B, u)
    kidx = np.flatnonzero(keep)
    m = np.ones(B['n'], int)
    m[kept] = int(round(1 / u['f']))
    lin = B['ends'].index(u['group']) if u['design'] == 'A' else None
    w = [e for e in which if e in ('GA', 'GA-w') or (u['design'] == 'A' and e in ESTIMATORS_BESIDE)]
    P = estimators(B, kidx, m[kidx], w, genes, lin, u['f'])
    pos = np.full(B['n'], -1)
    pos[kidx] = np.arange(len(kidx))
    unit = dict(keep=keep, read=read, **{k: v[pos[read]] for k, v in P.items()})
    tk = twin_keep(B, u, int(keep.sum()), read)
    tidx = np.flatnonzero(tk)
    Pt = estimators(B, tidx, np.ones(len(tidx), int), ('GA',), genes)
    tpos = np.full(B['n'], -1)
    tpos[tidx] = np.arange(len(tidx))
    twin = dict(keep=tk, read=read, GA=Pt['GA'][tpos[read]])
    return unit, twin


def run_full(B, which, genes='fixed'):
    idx = np.arange(B['n'])
    P = estimators(B, idx, np.ones(B['n'], int), [e for e in which if e != 'GA-out'], genes)
    return P


def run_units(B, units, out_dir, which, genes='fixed', log=print):
    """Each unit once, its file written when done; before each unit the author's heavy window is checked (a running
    benchmark/stagec/window.sh, or a run_capped.sh with BENCH_WINDOW=1: code/machine.py). Returns 3 if it stops."""
    from machine import heavy_window
    os.makedirs(out_dir, exist_ok=True)
    full_path = os.path.join(out_dir, f"full{'' if genes == 'fixed' else '_reselect'}.npz")
    if not os.path.exists(full_path):
        if heavy_window():
            log('stopped before the full snapshot: the heavy window is open')
            return 3
        t0 = time.time()
        np.savez_compressed(full_path, **run_full(B, which, genes))
        log(f"{B['name']} full ({genes}): {B['n']} cells, {time.time() - t0:.0f} s")
    for u in units:
        path = os.path.join(out_dir, unit_name(u, genes) + '.npz')
        tpath = os.path.join(out_dir, unit_name(u, genes, twin=True) + '.npz')
        if os.path.exists(path) and os.path.exists(tpath):
            continue
        alive = heavy_window()
        if alive:
            log(f"stopped before {unit_name(u, genes)}: the heavy window is open ({alive[0][:120]})")
            return 3
        t0 = time.time()
        unit, twin = run_unit(B, u, which, genes)
        np.savez_compressed(path + '.partial.npz', **unit)
        np.savez_compressed(tpath + '.partial.npz', **twin)
        os.replace(path + '.partial.npz', path)
        os.replace(tpath + '.partial.npz', tpath)
        log(f"{B['name']} {unit_name(u, genes)}: {int(unit['keep'].sum())} cells, {time.time() - t0:.0f} s")
    return 0


def units_of(B, design, R, f=F):
    return [dict(design=design, group=g, f=f, draw=s) for g in design_groups(B, design) for s in range(R)]


# -------------------------------------------------------------------------------------------------------- analysis
def load_group(B, out_dir, design, group, R, ests, genes='fixed', f=F):
    """The read cells, and for each estimator (and 'twin') its shares there: an array (R, cells, K)."""
    P, read = {}, None
    for s in range(R):
        u = dict(design=design, group=group, f=f, draw=s)
        d = dict(np.load(os.path.join(out_dir, unit_name(u, genes) + '.npz')))
        t = dict(np.load(os.path.join(out_dir, unit_name(u, genes, twin=True) + '.npz')))
        assert read is None or np.array_equal(read, d['read'])
        read = d['read']
        for e in ests:
            if e in d:
                P.setdefault(e, []).append(d[e])
        P.setdefault('twin', []).append(t['GA'])
    return read, {k: np.array(v) for k, v in P.items()}


def cell_terms(A, full, ok):
    """Per read cell (those in `ok`): the shift (mean over pairs of draws of the product of the two changes) and the
    noise (half the mean squared distance between two draws)."""
    R = A.shape[0]
    dev = A[:, ok] - full[None, ok]
    pairs = list(itertools.combinations(range(R), 2))
    c = np.mean([(dev[i] * dev[j]).sum(1) for i, j in pairs], axis=0)
    nz = np.mean([0.5 * ((A[i, ok] - A[j, ok]) ** 2).sum(1) for i, j in pairs], axis=0)
    return c, nz


def ustat_components(pc):
    """U-statistic variance components of the mean over pairs of draws of the cell-averaged product: pc maps a pair
    (i, j) to its value. zeta1 = Cov(c_ij, c_ik), zeta2 = Var(c_ij), each estimated without bias from products over
    pairs that share one draw, the same pair, or none. Var(mean over pairs of R draws) =
    (4 (R - 2) zeta1 + 2 zeta2) / (R (R - 1))."""
    keys = sorted(pc)
    R = 1 + max(max(k) for k in keys)
    v = {k: pc[k] for k in keys}

    def c(i, j):
        return v[(min(i, j), max(i, j))]
    sq = np.mean([x * x for x in v.values()])
    shared = np.mean([c(i, j) * c(i, k) for i in range(R) for j, k in itertools.combinations(
        [x for x in range(R) if x != i], 2)])
    disjoint = np.mean([c(a, b) * c(cc, d) for a, b, cc, d in
                        (q for quad in itertools.combinations(range(R), 4)
                         for q in ((quad[0], quad[1], quad[2], quad[3]), (quad[0], quad[2], quad[1], quad[3]),
                                   (quad[0], quad[3], quad[1], quad[2])))])
    return float(shared - disjoint), float(sq - disjoint)


def ustat_var(z1, z2, R):
    return (4 * (R - 2) * z1 + 2 * z2) / (R * (R - 1))


def jack_pairs(A, full, ok):
    """For each draw left out: C and N (cell means) from the pairs without it."""
    R = A.shape[0]
    dev = A[:, ok] - full[None, ok]
    pc = {(i, j): float((dev[i] * dev[j]).sum(1).mean()) for i, j in itertools.combinations(range(R), 2)}
    pn = {(i, j): float(0.5 * ((A[i, ok] - A[j, ok]) ** 2).sum(1).mean()) for i, j in itertools.combinations(range(R), 2)}
    C = [np.mean([v for (i, j), v in pc.items() if s not in (i, j)]) for s in range(R)]
    N = [np.mean([v for (i, j), v in pn.items() if s not in (i, j)]) for s in range(R)]
    return np.array(C), np.array(N), pc, pn


def clone_weights(B):
    clones_all = np.unique(B['clone'])
    rng = np.random.default_rng(0)
    W = np.array([np.bincount(np.searchsorted(clones_all, rng.choice(clones_all, len(clones_all))),
                              minlength=len(clones_all)) for _ in range(BOOT)], float)
    return clones_all, W


def per_clone_sums(values, clone_ids, clones_all):
    idx = np.searchsorted(clones_all, clone_ids)
    s = np.bincount(idx, weights=values, minlength=len(clones_all))
    n = np.bincount(idx, minlength=len(clones_all)).astype(float)
    return s, n


def skill_parts(B, read, P):
    """Per clone (of the read cells): the mean corrected Brier score of P and of the floor (the benchmark's skill is
    1 - mean over clones of the first / of the second)."""
    import scores as S
    import truth as T
    pos = {c: q for q, c in enumerate(B['scored'])}
    q = np.array([pos[c] for c in read])
    counts = B['counts'][q]
    y = counts / counts.sum(1, keepdims=True)
    plug = S.correction_strata_plugin({k: v[q] for k, v in B['strata'].items()})
    floor_row = B['end_cells'] / B['end_cells'].sum()
    Pf, _ = T.fill_missing(np.asarray(P, float), floor_row)
    sm = S.brier(Pf, y) - plug
    sf = S.brier(np.tile(floor_row, (len(q), 1)), y) - plug
    u, am = S.by_clone(sm, B['clone'][q])
    _, af = S.by_clone(sf, B['clone'][q])
    return np.asarray(u), np.asarray(am, float), np.asarray(af, float)


def summarise_design(B, out_dir, design, R, ests=('GA', 'GA-w'), genes='fixed', f=F, with_skill=True, W=None,
                     clones_all=None):
    """Everything section 4.6 reads on one design of one dataset."""
    full = dict(np.load(os.path.join(out_dir, f"full{'' if genes == 'fixed' else '_reselect'}.npz")))
    groups = design_groups(B, design)
    has_clones = with_skill and B['kind'] == 'expr'
    if has_clones and W is None:
        clones_all, W = clone_weights(B)
    pos_sc = {c: q for q, c in enumerate(B['scored'])} if has_clones else None
    per = {}
    for g in groups:
        read, P = load_group(B, out_dir, design, g, R, ests, genes, f)
        rec = dict(cells=int(len(read)))
        terms = {}
        names = [x for x in P if x != 'twin'] + ['twin']
        refs = {e: (full['GA'] if e in ('GA-w', 'GA-out', 'twin') else full[e])[read] for e in names}
        ok = np.ones(len(read), bool)                 # the same cells for every estimator of the group
        for e in names:
            ok &= np.isfinite(P[e]).all(axis=(0, 2)) & np.isfinite(refs[e]).all(1)
        rec['cells_without_estimate'] = int((~ok).sum())
        for e in names:
            ref, A = refs[e], P[e]
            c, nz = cell_terms(A, ref, ok)
            Cj, Nj, pc, pn = jack_pairs(A, ref, ok)
            terms[e] = dict(ok=ok, c=c, n=nz, Cj=Cj, Nj=Nj, pc=pc, pn=pn)
            rec[e] = dict(C=float(c.mean()), N=float(nz.mean()), C_pairs=[pc[k] for k in sorted(pc)],
                          N_pairs=[pn[k] for k in sorted(pn)], cells_used=int(ok.sum()),
                          tv_one_draw=float(np.mean([J.tv_rows(A[s][ok], ref[ok]).mean() for s in range(R)])),
                          tv_mean_of_draws=float(J.tv_rows(A[:, ok].mean(0), ref[ok]).mean()),
                          tv_between_draws=float(np.mean([J.tv_rows(A[i][ok], A[j][ok]).mean()
                                                          for i, j in itertools.combinations(range(R), 2)])))
        if has_clones:
            cl = B['clone'][np.array([pos_sc[c] for c in read])]
            for e, t in terms.items():
                cs, cn = per_clone_sums(t['c'], cl[t['ok']], clones_all)
                ns, _ = per_clone_sums(t['n'], cl[t['ok']], clones_all)
                t['boot_C'] = (W @ cs) / np.maximum(W @ cn, 1e-12)
                t['boot_N'] = (W @ ns) / np.maximum(W @ cn, 1e-12)
            sk = {}
            for e in [x for x in P if x != 'twin'] + ['twin']:
                parts = [skill_parts(B, read, P[e][s]) for s in range(R)]
                sk[e] = parts
            u0 = sk['GA'][0][0]
            idx_c = np.searchsorted(clones_all, u0)
            for e in sk:
                for u, _, _ in sk[e]:
                    assert np.array_equal(u, u0)

            def skill_of(parts, w):
                return np.array([1 - (am * w).sum() / (af * w).sum() for _, am, af in parts])
            one = np.ones(len(u0))
            Wc = W[:, idx_c]
            rec['skill'] = {e: dict(per_draw=skill_of(sk[e], one).tolist(), mean=float(skill_of(sk[e], one).mean()))
                            for e in sk}
            boot_sk = {e: np.stack([1 - (Wc @ am) / (Wc @ af) for _, am, af in sk[e]], axis=1) for e in sk}
            full_parts = skill_parts(B, read, full['GA'][read])
            rec['skill']['GA_full'] = float(1 - full_parts[1].sum() / full_parts[2].sum())
            terms['_skill'] = dict(point={e: skill_of(sk[e], one) for e in sk}, boot=boot_sk)
        per[g] = dict(rec=rec, terms=terms)
    return groups, per, full


def ratio_stats(groups, per, num, den, has_boot):
    """A ratio of means over groups: point, variance over clones (bootstrap), over draws (linearised jackknife)."""
    A = np.array([num(per[g]['terms'], 'point') for g in groups])
    Bv = np.array([den(per[g]['terms'], 'point') for g in groups])
    r = A.sum() / Bv.sum()
    var_d = 0.0
    for g in groups:
        t = per[g]['terms']
        R = len(t['GA']['Cj'])
        z = np.array([num(t, ('jack', s)) - r * den(t, ('jack', s)) for s in range(R)])
        var_d += (R - 1) / R * ((z - z.mean()) ** 2).sum()
    var_d /= Bv.sum() ** 2
    var_c = 0.0
    if has_boot:
        Ab = sum(num(per[g]['terms'], 'boot') for g in groups)
        Bb = sum(den(per[g]['terms'], 'boot') for g in groups)
        var_c = float(np.var(Ab / Bb, ddof=1))
    return float(r), float(var_c), float(var_d)


def linear_stats(groups, per, fn, has_boot):
    """A mean over groups of a quantity linear in the groups' C and N (e.g. C(GA) - C(twin))."""
    pt = float(np.mean([fn(per[g]['terms'], 'point') for g in groups]))
    var_d = 0.0
    for g in groups:
        t = per[g]['terms']
        R = len(t['GA']['Cj'])
        z = np.array([fn(t, ('jack', s)) for s in range(R)])
        var_d += (R - 1) / R * ((z - z.mean()) ** 2).sum()
    var_d /= len(groups) ** 2
    var_c = float(np.var(np.mean([fn(per[g]['terms'], 'boot') for g in groups], axis=0), ddof=1)) if has_boot else 0.0
    return pt, var_c, float(var_d)


def getter(est, what):
    """C or N of an estimator under a mode: 'point', ('jack', s) or 'boot'."""
    def f(t, mode):
        x = t[est]
        if mode == 'point':
            return float(x['c'].mean() if what == 'C' else x['n'].mean())
        if mode == 'boot':
            return x['boot_C'] if what == 'C' else x['boot_N']
        return float(x['Cj'][mode[1]] if what == 'C' else x['Nj'][mode[1]])
    return f


def interval(pt, var_c, var_d):
    se = float(np.sqrt(var_c + var_d))
    return dict(value=pt, se=se, se_clones=float(np.sqrt(var_c)), se_draws=float(np.sqrt(var_d)),
                ci95=[pt - Z * se, pt + Z * se])


def rules_on_design(B, groups, per, design, estimators_read=('GA-w',)):
    """The guard and rules S, P, K (and L on design A), for GA-w and, beside, the other estimators read."""
    has_boot = 'boot_C' in per[groups[0]]['terms']['GA']
    Cga, Ctw = getter('GA', 'C'), getter('twin', 'C')
    out = {}
    gap = interval(*linear_stats(groups, per, lambda t, m: Cga(t, m) - Ctw(t, m), has_boot))
    c_ga = float(np.mean([Cga(per[g]['terms'], 'point') for g in groups]))
    c_tw = float(np.mean([Ctw(per[g]['terms'], 'point') for g in groups]))
    guard = dict(C_GA=c_ga, C_twin=c_tw, above_floor=gap, part1=bool(gap['ci95'][0] > 0),
                 part2=bool(c_tw <= GUARD_FLOOR * c_ga))
    guard['holds'] = guard['part1'] and guard['part2']
    out['guard'] = guard
    out['means'] = {e: dict(C=float(np.mean([getter(e, 'C')(per[g]['terms'], 'point') for g in groups])),
                            N=float(np.mean([getter(e, 'N')(per[g]['terms'], 'point') for g in groups])))
                    for e in per[groups[0]]['terms'] if not e.startswith('_')}
    for e in estimators_read:
        if e not in per[groups[0]]['terms']:
            continue
        Ce, Ne, Nga = getter(e, 'C'), getter(e, 'N'), getter('GA', 'N')
        eS = interval(*ratio_stats(groups, per, lambda t, m: Ce(t, m) - Ctw(t, m), lambda t, m: Cga(t, m) - Ctw(t, m),
                                   has_boot))
        q = interval(*ratio_stats(groups, per, lambda t, m: Ne(t, m) - Nga(t, m), lambda t, m: Cga(t, m) - Ce(t, m),
                                  has_boot))
        rS = bool(guard['holds'] and eS['value'] <= RULE_S[0] and eS['ci95'][1] < RULE_S[1])
        rP = bool(rS and q['ci95'][1] < RULE_P_UPPER) if guard['holds'] else False
        rec = dict(e_S=eS, q=q, rule_S=rS, rule_P=rP if rS else None)
        if '_skill' in per[groups[0]]['terms'] and e in per[groups[0]]['terms']['_skill']['point']:
            pts = np.array([per[g]['terms']['_skill']['point']['GA'] - per[g]['terms']['_skill']['point'][e]
                            for g in groups])
            loss = float(pts.mean())
            boot = np.mean([(per[g]['terms']['_skill']['boot']['GA'] - per[g]['terms']['_skill']['boot'][e]).mean(1)
                            for g in groups], axis=0)
            var_c = float(np.var(boot, ddof=1))
            var_d = float(sum(np.var(pts[q_], ddof=1) / pts.shape[1] for q_ in range(len(groups))) / len(groups) ** 2)
            K = interval(loss, var_c, var_d)
            rK = bool(K['value'] <= RULE_K[0] and K['ci95'][1] < RULE_K[1])
            rec['loss'] = K
            rec['rule_K'] = rK
            rec['rule_K_failure'] = None if rK else ('loss shown' if K['ci95'][0] > 0 else 'no decision')
        out[e] = rec
    if design == 'A' and '_skill' in per[groups[0]]['terms']:
        lin = {}
        for g in groups:
            sk = per[g]['terms']['_skill']
            R = len(sk['point']['GA'])
            res = {}
            for ref in ('twin', 'GA'):
                d = sk['point'][ref] - sk['point']['GA-w']
                boot = (sk['boot'][ref] - sk['boot']['GA-w']).mean(1)
                iv = interval(float(d.mean()), float(np.var(boot, ddof=1)), float(np.var(d, ddof=1) / R))
                verdict = ('loss shown' if iv['ci95'][0] > RULE_L[0] else
                           'passes' if (iv['value'] <= RULE_L[0] and iv['ci95'][1] < RULE_L[1]) else 'not decided')
                res[f'against_{ref}'] = dict(iv, verdict=verdict)
            lin[g] = res
        out['rule_L'] = lin
    return out
