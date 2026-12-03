"""Steps 2 and 3 of candidate (a), as fixed in DESIGN_STUDY.md, section 3.1 ("Step 2, as it is run"; "Step 3, as it
is run"; "Step 3's resolution").

Actions, each writing results/step_a/<action>.json in this folder:
  step2        does the clone's day-2 state improve the day-4 regression on held-out clones?
  resolution   h, the half-width of the paired difference between the two forms of the direct fit (no bootstrapped
               fit is computed)
  step3        the bootstrapped fit, its literal form and the two direct fits on the development half
  replicate    condition 4 on the other half (run only if step 3 met conditions 1 to 3)
Everything reads the culture's cell metadata, clone labels and shared principal components through the benchmark's
harness (read only). Neighbour regressions, one thread.
Usage  OMP_NUM_THREADS=1 <scrl2-paper>/env/matrix/bin/python -I -B code/step_a.py <action>
"""
import json
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(os.path.dirname(HERE), 'results', 'step_a')
BENCH = '/home/zeyufu/Desktop/labs/active/scrl2-paper'
sys.path.insert(0, os.path.join(BENCH, 'benchmark'))
sys.path.insert(1, os.path.join(BENCH, 'benchmark', 'stageb'))
import scores as S  # noqa: E402
import truth as T  # noqa: E402

K_NN = 15
FOLDS = 5
REPS = 2000
STEP2_SIZE = 0.01
TIE_SIZE = 0.02
POWER = 1.43                       # (1.96 + 0.84) / 1.96: a gain of 1.43 half-widths is seen with probability 0.8


# ------------------------------------------------------------------------------------------------------------ data
def load():
    ends = list(T.manifest('larry')['ends'])
    o = T.read_obs('larry')
    clone, _ = T.cohort_clones(o['clone'], o['cohort'])
    pcs = np.load(os.path.join(T.inputs_dir('larry'), 'pca50.npy')).astype(np.float64)
    t = T.load('larry')
    with open(os.path.join(BENCH, 'results', 'matrix', 'splits', 'larry_clones.json')) as fh:
        sp = json.load(fh)
    rows = t['rows']
    dev_sel = np.isin(o['clone'][rows], [int(c) for c in sp['development']])
    held_sel = np.isin(o['clone'][rows], [int(c) for c in sp['heldout']])
    return assemble(ends, o['day'], o['end'], o['well'], clone, pcs, t, dev_sel, held_sel)


def assemble(ends, day, end_label, well, clone, pcs, t, dev_sel, held_sel):
    """The per-clone tables the steps need, from per-cell arrays and the truth of the scored cells."""
    K = len(ends)
    o = dict(well=np.asarray(well))
    has = clone >= 0
    eidx = np.array([ends.index(e) if e in ends else -1 for e in end_label])
    is_end = eidx >= 0
    top = int(clone.max()) + 1
    rows = t['rows']
    group = np.full(top, 'none', dtype=object)
    group[np.unique(clone[rows][dev_sel])] = 'dev'
    group[np.unique(clone[rows][held_sel])] = 'held'

    def by_clone_end(mask):
        M = np.zeros((top, K))
        sel = mask & has & is_end
        np.add.at(M, (clone[sel], eidx[sel]), 1)
        return M

    early = (day == 2) & ~is_end & has
    n_early = np.bincount(clone[early], minlength=top)
    early_mean = np.zeros((top, pcs.shape[1]))
    np.add.at(early_mean, clone[early], pcs[early])
    early_mean[n_early > 0] /= n_early[n_early > 0, None]
    end46 = by_clone_end((day == 4) | (day == 6))
    end4 = by_clone_end(day == 4)
    end6 = by_clone_end(day == 6)
    wells = sorted(set(o['well'][(day == 6) & is_end & has].tolist()))
    end6_w = {w: by_clone_end((day == 6) & (o['well'] == w)) for w in wells}
    und4 = np.flatnonzero((day == 4) & ~is_end & has)
    n_und4 = np.bincount(clone[und4], minlength=top)
    return dict(ends=ends, K=K, o=o, clone=clone, pcs=pcs, day=day, eidx=eidx, top=top, t=t, rows=rows,
                dev_sel=dev_sel, held_sel=held_sel, group=group, early=np.flatnonzero(early), n_early=n_early,
                early_mean=early_mean, end46=end46, end4=end4, end6=end6, end6_w=end6_w, und4=und4, n_und4=n_und4,
                floor=t['end_cells'] / t['end_cells'].sum())


def folds_for(D, groups, seed=0):
    """One assignment of the pool's clones (those whose group is in `groups`) to five folds."""
    pool = np.flatnonzero(np.isin(D['group'], groups))
    perm = np.random.default_rng(seed).permutation(pool)
    f = np.full(D['top'], -1)
    f[perm] = np.arange(len(perm)) % FOLDS
    return f


def knn(Xtr, Ytr, Xte, k=K_NN):
    from sklearn.neighbors import NearestNeighbors
    idx = NearestNeighbors(n_neighbors=min(k, len(Xtr))).fit(Xtr).kneighbors(Xte, return_distance=False)
    return Ytr[idx].mean(1)


def comp(M):
    n = M.sum(1, keepdims=True)
    return np.divide(M, n, out=np.zeros_like(M), where=n > 0)


# --------------------------------------------------------------------------------------------------------- scoring
def clone_scores(P, counts, strata, clone_rows, floor):
    """The benchmark's per-clone noise-corrected Brier score of P and of the abundance floor."""
    y = counts / counts.sum(1, keepdims=True)
    plug = S.correction_strata_plugin(strata)
    P = np.where(np.isfinite(P).all(1, keepdims=True), P, floor)
    u, mm = S.by_clone(S.brier(P, y) - plug, clone_rows)
    _, mf = S.by_clone(S.brier(np.tile(floor, (len(P), 1)), y) - plug, clone_rows)
    return mm, mf


def skill_ci(mm, mf, idx):
    b = 1 - mm[idx].mean(1) / mf[idx].mean(1)
    return float(1 - mm.mean() / mf.mean()), [float(np.quantile(b, 0.025)), float(np.quantile(b, 0.975))]


def diff_ci(mm_a, mm_b, mf, idx):
    """skill(a) - skill(b) and its 95% interval over resampled clones."""
    d = (mm_b - mm_a)
    b = d[idx].mean(1) / mf[idx].mean(1)
    return float(d.mean() / mf.mean()), [float(np.quantile(b, 0.025)), float(np.quantile(b, 0.975))]


def commit():
    return subprocess.run(['git', '-C', BENCH, 'rev-parse', '--short', 'HEAD'], capture_output=True,
                          text=True).stdout.strip()


# ---------------------------------------------------------------------------------------------------------- step 2
def step2(D):
    f = folds_for(D, ('dev', 'none'))
    c_all = D['clone'][D['und4']]
    sel = (f[c_all] >= 0) & (D['end6'][c_all].sum(1) >= 5) & (D['n_early'][c_all] >= 1)
    rows = D['und4'][sel]
    c = D['clone'][rows]
    fr = f[c]
    X4, X2 = D['pcs'][rows], D['early_mean'][c]
    Y = comp(D['end6'][c])
    P0, P1, P2 = (np.full(Y.shape, np.nan) for _ in range(3))
    for q in range(FOLDS):
        te, tr = fr == q, fr != q
        if not te.any():
            continue
        v_te = knn(X4[tr], Y[tr], X4[te])
        P0[te] = v_te
        resid = np.full(Y.shape, np.nan)
        for r in range(FOLDS):
            if r == q:
                continue
            fit = (fr != q) & (fr != r)
            ev = fr == r
            if ev.any():
                resid[ev] = Y[ev] - knn(X4[fit], Y[fit], X4[ev])
        R = knn(X2[tr], resid[tr], X2[te])
        p = np.clip(v_te + R, 0, None)
        P1[te] = p / p.sum(1, keepdims=True)
        XJ = np.hstack([X4, X2])
        P2[te] = knn(XJ[tr], Y[tr], XJ[te])
    counts = D['end6'][c]
    strata = {f'6|{w}': M[c] for w, M in D['end6_w'].items()}
    m0, mf = clone_scores(P0, counts, strata, c, D['floor'])
    m1, _ = clone_scores(P1, counts, strata, c, D['floor'])
    m2, _ = clone_scores(P2, counts, strata, c, D['floor'])
    idx = np.random.default_rng(0).integers(0, len(mf), (REPS, len(mf)))
    s0, ci0 = skill_ci(m0, mf, idx)
    s1, ci1 = skill_ci(m1, mf, idx)
    s2, ci2 = skill_ci(m2, mf, idx)
    imp, ici = diff_ci(m1, m0, mf, idx)
    impj, ijci = diff_ci(m2, m0, mf, idx)
    does = bool(imp >= STEP2_SIZE and ici[0] > 0)
    return dict(rows=int(len(rows)), clones=int(len(mf)), rows_development=int((D['group'][c] == 'dev').sum()),
                skill_without=s0, skill_without_ci95=ci0, skill_with=s1, skill_with_ci95=ci1,
                improvement=imp, improvement_ci95=ici, beside_joined_skill=s2, beside_joined_ci95=ci2,
                beside_joined_improvement=impj, beside_joined_improvement_ci95=ijci,
                rule=f'it does when the improvement is >= {STEP2_SIZE} and its lower limit > 0',
                it_does=does, verdict='stop: assumption 1 fails' if does else 'go on to step 3')


# ---------------------------------------------------------------------------------------------------------- step 3
def fit_arms(D, test_group, pool_groups, arms, seed=0):
    """Predictions for the scored cells of `test_group`, every arm cross-fitted on the pool with one fold
    assignment (seed); bootstrapped targets from nested V."""
    f = folds_for(D, pool_groups, seed)
    t = D['t']
    sel = D['dev_sel'] if test_group == 'dev' else D['held_sel']
    test = D['rows'][sel]
    tc = D['clone'][test]
    tf = f[tc]
    assert (tf >= 0).all()
    early = D['early']
    ec = D['clone'][early]
    ef = f[ec]
    later = D['end46'].sum(1)
    n4 = D['end4'].sum(1) + D['n_und4']
    u4c = D['clone'][D['und4']]
    vrow = D['und4'][(f[u4c] >= 0) & (D['end6'][u4c].sum(1) >= 5)]
    vc = D['clone'][vrow]
    vf = f[vc]
    VY = comp(D['end6'][vc])
    P = {a: np.full((len(test), D['K']), np.nan) for a in arms}
    n_train = {a: [] for a in arms}
    for q in range(FOLDS):
        te = tf == q
        if not te.any():
            continue
        Xte = D['pcs'][test[te]]
        tr_e = early[(ef >= 0) & (ef != q)]
        tr_c = D['clone'][tr_e]
        need_v = any(a in arms for a in ('boot', 'literal'))
        if need_v:                                   # V at every undifferentiated day-4 cell of the training clones
            sumV = np.zeros((D['top'], D['K']))
            for r in range(FOLDS):
                if r == q:
                    continue
                fit = (vf != q) & (vf != r)
                cells = D['und4'][f[u4c] == r]
                if len(cells):
                    np.add.at(sumV, D['clone'][cells], knn(D['pcs'][vrow[fit]], VY[fit], D['pcs'][cells]))
        for a in arms:
            if a == 'direct5':
                ok = later[tr_c] >= 5
                Y = comp(D['end46'][tr_c[ok]])
            elif a == 'direct1':
                ok = later[tr_c] >= 1
                Y = comp(D['end46'][tr_c[ok]])
            elif a == 'boot':
                ok = later[tr_c] + D['n_und4'][tr_c] >= 1
                cc = tr_c[ok]
                Y = (D['end46'][cc] + sumV[cc]) / (later[cc] + D['n_und4'][cc])[:, None]
            elif a == 'literal':
                ok = n4[tr_c] >= 1
                cc = tr_c[ok]
                Y = (D['end4'][cc] + sumV[cc]) / n4[cc][:, None]
            else:
                raise ValueError(a)
            P[a][te] = knn(D['pcs'][tr_e[ok]], Y, Xte)
            n_train[a].append(int(ok.sum()))
    counts = t['counts'][sel]
    strata = {k: v[sel] for k, v in t['strata_counts'].items()}
    y = counts / counts.sum(1, keepdims=True)
    sc = {a: clone_scores(P[a], counts, strata, tc, D['floor']) for a in arms}
    mf = sc[arms[0]][1]
    idx = np.random.default_rng(0).integers(0, len(mf), (REPS, len(mf)))
    from score_dryrun import spearman_macro
    out = dict(cells=int(len(test)), clones=int(len(mf)), arms={})
    for a in arms:
        s, ci = skill_ci(sc[a][0], mf, idx)
        out['arms'][a] = dict(skill=s, skill_ci95=ci, slope=float(S.calibration_slope(P[a], y)),
                              S2=spearman_macro(P[a], y), training_cells_per_fold=n_train[a])
    return out, sc, mf, idx


def resolution(D):
    out, sc, mf, idx = fit_arms(D, 'dev', ('dev', 'none'), ('direct5', 'direct1'))
    d, ci = diff_ci(sc['direct1'][0], sc['direct5'][0], mf, idx)
    h = (ci[1] - ci[0]) / 2
    out.update(pair='direct1 - direct5', difference=d, ci95=ci, half_width=h, detectable_gain_80=POWER * h,
               null_reads_as='tie' if POWER * h <= TIE_SIZE else 'too weak to decide')
    return out


def step3(D, test_group='dev', pool=('dev', 'none')):
    arms = ('direct5', 'direct1', 'boot', 'literal')
    out, sc, mf, idx = fit_arms(D, test_group, pool, arms)
    comp_arm = max(('direct5', 'direct1'), key=lambda a: out['arms'][a]['skill'])
    out['comparator'] = comp_arm
    for a in ('boot', 'literal'):
        d, ci = diff_ci(sc[a][0], sc[comp_arm][0], mf, idx)
        out['arms'][a]['paired_vs_comparator'] = dict(difference=d, ci95=ci)
    b = out['arms']['boot']['paired_vs_comparator']
    out['condition3'] = bool(out['arms']['boot']['skill'] > out['arms'][comp_arm]['skill'] and b['ci95'][0] > 0)
    out['reading'] = 'gain' if b['ci95'][0] > 0 else ('loss' if b['ci95'][1] < 0 else 'interval contains zero')
    return out


def foldseeds(D, seeds=(0, 1, 2, 3, 4, 5), gain=0.01):
    """A side look that decides nothing: step 3 on the development half under other assignments of clones to folds,
    and the number of scored clones that would resolve a gain of `gain` at the spread per clone. The per-clone
    contribution d_c = (score of the comparator - score of the fit) / mean floor score has the paired difference as
    its mean, so its standard error is sd(d_c) / sqrt(clones)."""
    arms = ('direct5', 'direct1', 'boot', 'literal')
    rows = []
    for s in seeds:
        out, sc, mf, _ = fit_arms(D, 'dev', ('dev', 'none'), arms, seed=s)
        comp_arm = max(('direct5', 'direct1'), key=lambda a: out['arms'][a]['skill'])
        row = dict(seed=s, comparator=comp_arm, skills={a: out['arms'][a]['skill'] for a in arms})
        for a in ('boot', 'literal'):
            d = (sc[comp_arm][0] - sc[a][0]) / mf.mean()
            d5 = (sc['direct5'][0] - sc[a][0]) / mf.mean()
            n = len(d)
            sd = float(d.std(ddof=1))
            row[a] = dict(paired=float(d.mean()), paired_vs_direct5=float(d5.mean()), sd_per_clone=sd,
                          se=sd / np.sqrt(n),
                          clones_for_halfwidth=float((1.96 * sd / gain) ** 2),
                          clones_for_power80=float(((1.96 + 0.84) * sd / gain) ** 2))
            row[a]['multiple_halfwidth'] = row[a]['clones_for_halfwidth'] / n
            row[a]['multiple_power80'] = row[a]['clones_for_power80'] / n
        rows.append(row)
        print(f"seed {s}: comparator {comp_arm}; boot {row['boot']['paired']:+.4f}, literal "
              f"{row['literal']['paired']:+.4f}", flush=True)
    other = [r for r in rows if r['seed'] != 0]
    summary = {a: dict(paired_range_seeds_1_5=[min(r[a]['paired'] for r in other), max(r[a]['paired'] for r in other)],
                       multiple_halfwidth_seed0=rows[0][a]['multiple_halfwidth'],
                       multiple_power80_seed0=rows[0][a]['multiple_power80'],
                       multiple_halfwidth_range=[min(r[a]['multiple_halfwidth'] for r in rows),
                                                 max(r[a]['multiple_halfwidth'] for r in rows)],
                       multiple_power80_range=[min(r[a]['multiple_power80'] for r in rows),
                                               max(r[a]['multiple_power80'] for r in rows)])
               for a in ('boot', 'literal')}
    return dict(note='a side look; it decides nothing', gain=gain, scored_clones=int(len(mf)), runs=rows,
                summary=summary)


def main():
    action = sys.argv[1]
    D = load()
    os.makedirs(OUT, exist_ok=True)
    if action == 'step2':
        res = step2(D)
    elif action == 'resolution':
        res = resolution(D)
    elif action == 'step3':
        res = step3(D)
        rp = os.path.join(OUT, 'resolution.json')
        with open(rp) as fh:
            rs = json.load(fh)
        res['resolution'] = dict(half_width=rs['half_width'], detectable_gain_80=rs['detectable_gain_80'],
                                 null_reads_as=rs['null_reads_as'])
        if res['reading'] == 'interval contains zero':
            res['reading'] += f" ({rs['null_reads_as']})"
    elif action == 'foldseeds':
        res = foldseeds(D)
    elif action == 'replicate':
        with open(os.path.join(OUT, 'step3.json')) as fh:
            if not json.load(fh)['condition3']:
                raise SystemExit('condition 3 was not met on the development half: the other half stays unused')
        res = step3(D, 'held', ('held', 'none'))
        res['condition4'] = bool(res['arms']['boot']['paired_vs_comparator']['difference'] > 0)
    else:
        raise SystemExit(action)
    res.update(action=action, harness_commit=commit(), k=K_NN, folds=FOLDS, resamples=REPS)
    with open(os.path.join(OUT, f'{action}.json'), 'w') as fh:
        json.dump(res, fh, indent=1)
    print(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
