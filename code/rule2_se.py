"""Rule 2 of the test of (b) (DESIGN_STUDY.md, section 4.3): the paired standard error that it will face, estimated
without the weighted estimator. It served the proposal of results/rule2_se/PROPOSAL.md, and then the check that the
ruling of section 10 of REVIEW_COORDINATOR_2026-11-24.md asks for before the run: margins unchanged (0.01, 0.02), rule 2
read on all scored clones of the culture at 2 later cells, and the test run only if a zero loss passes with probability
of at least 0.8 on both designs.

Rule 2 reads the loss of skill, GA minus GA-w on the same thinned data, as a paired difference over scored clones. The
standard error of such a difference grows with the size of the change between the two predictions. Two estimates:

  existing  Scoring only, from the benchmark's dry run. Each entrant's run on a random 90% of the culture's cells
            (keep_0.9_0) and on the culture with half its Monocyte cluster removed (deplete_Monocyte_0.5_0), each
            against the same entrant's run on the full data. The benchmark's undirected-absorption floor is the
            nearest pair: the same walk as GA, but on the connectivity weights of the shared 15-NN graph, where the
            registered GA uses binary weights. The other entrants show how the standard error grows with the change
            between the two predictions.
  units     The registered GA (test_b.py's pipeline and walk) on two independent uniform thinnings of the culture to
            the size of each unit of designs A and B at f = 0.2. The scored cells of every clone with at least 2 later
            end-state cells are always kept. Seeds are 7000 + draw and 8000 + draw, apart from the test's own twins.
            Each thinning is scored against the other and against the full data. The run stops before each unit
            while the author's window for the benchmark's heavy runs is open (code/machine.py).
  analyse   The units' pairs: per unit and averaged over the units of a design, as rule 2 averages them.
  planning  The planning error by scored set and design, and the probability that rule 2 holds under the margins.
  tables    planning.json as Markdown.

Scores: the benchmark's noise-corrected Brier skill (benchmark/truth.py and scores.py: the plug-in correction within day
and well, means within clone, 1 - method / abundance floor), over the scored cells covered by both runs, on four sets:
all scored clones and the development half, at 2 later end-state cells (gate 2's primary minimum) and at 5. The half
at 5 is the registered split; at 2 it is that split as the benchmark extended it. No split is made here. The
proposal's development-half outputs are kept as existing.json, units.json, proposal.json and tables.md; the sets'
outputs are existing_sets.json, units_sets.json, planning.json and tables_ruling.md.
Usage  <scrl2-paper>/env/matrix/bin/python -I -B code/rule2_se.py existing
       OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 NUMBA_NUM_THREADS=4 MATRIX_THREADS=4 nice -n 19 ...
           code/rule2_se.py units [--limit N] [--draws 0,1,2]   (in a scope of at most 7600M, no swap)
       (draws in the order given; a graph-absorption run on the culture takes 1 to 3 minutes and at most 3.7 GB)
       ... code/rule2_se.py analyse, then planning, then tables
"""
import csv
import json
import os
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
FOLDER = os.path.dirname(HERE)
BENCH = '/home/zeyufu/Desktop/labs/active/scrl2-paper'
sys.path.insert(0, HERE)
sys.path.insert(1, os.path.join(BENCH, 'benchmark'))
sys.path.insert(2, os.path.join(BENCH, 'benchmark', 'stageb'))
sys.path.insert(3, os.path.join(BENCH, 'analysis', 'matrix'))
import scores as S  # noqa: E402
import truth as T  # noqa: E402

OUT = os.path.join(FOLDER, 'results', 'rule2_se')
DRYRUN = os.path.join(BENCH, 'results', 'benchmark', 'stageb', 'dryrun', 'larry')
PERTURBED_INPUTS = os.path.join(BENCH, 'results', 'benchmark', 'stageb', 'perturbed', 'larry')
SPLIT = os.path.join(BENCH, 'results', 'matrix', 'splits', 'larry_clones.json')
# below 5 later cells: the registered split extended to the added clones by the benchmark (stagec/extend_split.py),
# exactly as its scorer reads it (score_dryrun.py, DEV_CLONES_EXTENDED)
SPLIT_EXTENDED = os.path.join(BENCH, 'results', 'benchmark', 'stagec', 'splits', 'larry_clones_min2.json')
MINIMA = (2, 5)                                       # gate 2's primary minimum of later end-state cells, and 5 beside
# the scored sets (half, minimum): since the ruling of section 10, rule 2, e and the guard are read on all scored
# clones of the culture at 2 later cells; the development half at 2 and both sets at 5 are read beside
SETS = (('all', 2), ('development', 2), ('all', 5), ('development', 5))
PRIMARY_SET = 'all@2'
MARGINS = (0.01, 0.02)                                # rule 2, unchanged by the ruling: point margin, upper limit
P_ZERO_MIN = 0.8                                      # the ruling: below this on either design, the test does not run
REPS = 2000
F = 0.2
DRAWS = (0, 1, 2)
SEEDS = (7000, 8000)


def commit():
    return subprocess.run(['git', '-C', BENCH, 'rev-parse', '--short', 'HEAD'], capture_output=True,
                          text=True).stdout.strip()


def benchmark_alive():
    """The processes that show the author's heavy window open (code/machine.py); this study's light runs go beside the
    benchmark's light runs."""
    from machine import heavy_window
    return heavy_window()


# --------------------------------------------------------------------------------------------------------- scoring
def set_name(half, k):
    return f'{half}@{k}'


def context(min_later=None, half='development'):
    """The scored set and what scoring needs. sel marks the rows scored: the development half of the registered split
    (extended below 5 later cells), or every scored row (half='all')."""
    t = T.load('larry', min_later)
    o = T.read_obs('larry')
    with open(SPLIT_EXTENDED if t['rule']['min_later'] < 5 else SPLIT) as fh:
        js = json.load(fh)
    raw = o['clone'][t['rows']]
    counts = t['counts']
    y = counts / counts.sum(1, keepdims=True)
    plug = S.correction_strata_plugin(t['strata_counts'])
    floor_row = t['end_cells'] / t['end_cells'].sum()
    sf = S.brier(np.tile(floor_row, (len(y), 1)), y) - plug
    dev = np.isin(raw, [int(c) for c in js['development']])
    return dict(rows=t['rows'], clone=t['clone_of_row'], y=y, plug=plug, floor_row=floor_row, sf=sf, dev=dev,
                sel=dev if half == 'development' else np.ones(len(dev), bool), half=half,
                assigned=np.isin(raw, [int(c) for c in js['development']] + [int(c) for c in js['heldout']]),
                ends=list(t['ends']), min_later=t['rule']['min_later'])


def per_clone(ctx, P, sel):
    """Per-clone mean corrected Brier score of P over the scored rows sel, and the floor's."""
    rows = ctx['rows'][sel]
    s = S.brier(np.asarray(P)[rows], ctx['y'][sel]) - ctx['plug'][sel]
    u, m = S.by_clone(s, ctx['clone'][sel])
    _, f = S.by_clone(ctx['sf'][sel], ctx['clone'][sel])
    return u, m, f


def pair(ctx, Pa, Pb, sel, reps=REPS, seed=0):
    """Skill of a minus skill of b over the scored rows sel that both runs cover; its bootstrap standard error over
    clones (reps resamples, seed); the mean total-variation distance between a and b over the same cells."""
    rows = ctx['rows']
    both = sel & np.all(np.isfinite(Pa[rows]), 1) & np.all(np.isfinite(Pb[rows]), 1)
    u, ma, mf = per_clone(ctx, Pa, both)
    _, mb, _ = per_clone(ctx, Pb, both)
    d = mb - ma                                       # skill(a) - skill(b) = (mean mb - mean ma) / mean mf
    idx = np.random.default_rng(seed).integers(0, len(mf), (reps, len(mf)))
    boot = d[idx].mean(1) / mf[idx].mean(1)
    # the mean TV over cells (as the test's change), with its standard error over the same clone resamples
    tv_cells = S.tv(Pa[rows[both]], Pb[rows[both]])
    _, inv = np.unique(ctx['clone'][both], return_inverse=True)
    tv_sum, n_c = np.bincount(inv, weights=tv_cells), np.bincount(inv)
    tv_boot = tv_sum[idx].sum(1) / n_c[idx].sum(1)
    return dict(skill_a=float(1 - ma.mean() / mf.mean()), skill_b=float(1 - mb.mean() / mf.mean()),
                difference=float(d.mean() / mf.mean()), se=float(boot.std(ddof=1)),
                tv=float(tv_cells.mean()), tv_se=float(tv_boot.std(ddof=1)), cells=int(both.sum()),
                clones=int(len(mf)), covered_of_selected=float(both.sum() / max(sel.sum(), 1)))


# -------------------------------------------------------------------------------------------- existing (scoring)
def existing():
    """Every scored set of SETS (existing_sets.json; existing.json holds the proposal's development-half reading)."""
    res = dict(harness_commit=commit(), reps=REPS, sets={})
    for half, k in SETS:
        res['sets'][set_name(half, k)] = existing_at(k, half)
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, 'existing_sets.json'), 'w') as fh:
        json.dump(res, fh, indent=1)
    return res


def describe(ctx):
    return (f"{'all scored clones' if ctx['half'] == 'all' else 'development half'}, at least {ctx['min_later']} "
            f"later end-state cells")


def existing_at(min_later, half='development'):
    import score_perturbed as SP
    ctx = context(min_later, half)
    n_full = int(T.manifest('larry')['cells'])
    ends = ctx['ends']
    res = dict(scored_set=describe(ctx), pairs=[])
    print(f"-- {res['scored_set']}", flush=True)
    for tag in ('keep_0.9_0', 'deplete_Monocyte_0.5_0'):
        with open(os.path.join(PERTURBED_INPUTS, tag, 'obs.csv'), newline='') as fh:
            full_cell = np.array([int(r['full_cell']) for r in csv.DictReader(fh)])
        pos = np.full(n_full, -1)
        pos[full_cell] = np.arange(len(full_cell))
        sel = ctx['sel'] & (pos[ctx['rows']] >= 0)
        kept_rows = ctx['rows'][sel]
        base = os.path.join(DRYRUN, 'perturbed', tag)
        names = {d for d in os.listdir(base) if os.path.isdir(os.path.join(base, d)) and '_run' not in d
                 and d not in ('floors', 'floor_abundance')}
        back = {v: k for k, v in SP.REMEDIED.items()}
        for tool in sorted({back.get(d, d) for d in names}):
            n1, P1, v1 = SP.entrant_run(base, tool, ends, len(full_cell), pos[kept_rows])
            n0, P0, v0 = SP.entrant_run(DRYRUN, tool, ends, n_full, kept_rows)
            if P1 is None or P0 is None:
                res['pairs'].append(dict(perturbation=tag, tool=tool, note=f'not finished: {v0} / {v1}'))
                continue
            Pm = np.full((n_full, len(ends)), np.nan)
            Pm[full_cell] = P1
            rec = dict(perturbation=tag, tool=tool, run_full=n0, run_perturbed=n1, **pair(ctx, Pm, P0, sel))
            rec['se_over_tv'] = rec['se'] / rec['tv'] if rec['tv'] > 0 else None
            res['pairs'].append(rec)
            print(f"{tag:24s} {tool:18s} tv {rec['tv']:.4f}  se {rec['se']:.4f}  se/tv "
                  f"{rec['se_over_tv'] if rec['se_over_tv'] is None else round(rec['se_over_tv'], 3)}  "
                  f"clones {rec['clones']}", flush=True)
    _, ga_full, _ = SP.entrant_run(DRYRUN, 'floor_absorption', ends, n_full, ctx['rows'])
    _, m, f = per_clone(ctx, ga_full, ctx['sel'])
    res['GA_full_data'] = dict(skill=float(1 - m.mean() / f.mean()), clones=int(len(f)), cells=int(ctx['sel'].sum()))
    return res


# ----------------------------------------------------------------------------------------------- units (GA runs)
def unit_list(D):
    U = [dict(design='A', group=g, draw=s) for g in D['ends'] for s in DRAWS]
    return U + [dict(design='B', group=g, draw=s) for g in ('LSK', 'LK') for s in DRAWS]


def unit_target(D, u):
    """Cells kept by the design's unit at f = 0.2 (test_b.thinned_cells): its size is the thinnings' size."""
    if u['design'] == 'A':
        idx = np.flatnonzero(D['labels'] == u['group'])
    else:
        idx = np.setdiff1d(np.flatnonzero(D['pop'] == u['group']), D['scored'])
    return D['n'] - len(idx) + int(round(F * len(idx)))


def uniform_keep(D, protect, target, seed):
    """A uniform thinning to target cells that keeps every protected cell (test_b.thinned_cells, design U)."""
    keep = np.zeros(D['n'], bool)
    keep[protect] = True
    others = np.flatnonzero(~keep)
    keep[np.random.default_rng(seed).permutation(others)[:target - int(keep.sum())]] = True
    return keep


def units(limit=None, draws=DRAWS):
    import test_b as B
    D = B.load('larry')
    protect = np.union1d(T.load('larry', 2)['rows'], D['scored'])
    udir = os.path.join(OUT, 'units')
    os.makedirs(udir, exist_ok=True)
    full_path = os.path.join(udir, 'full.npz')
    todo = [('full', None, None)] + [(u, s, f"{u['design']}_{u['group']}_{u['draw']}_{s}") for d in draws
                                      for u in unit_list(D) if u['draw'] == d for s in SEEDS]
    done = 0
    for u, seed, name in todo:
        path = full_path if u == 'full' else os.path.join(udir, name + '.npz')
        if os.path.exists(path):
            continue
        if limit is not None and done >= limit:
            break
        alive = benchmark_alive()
        if alive:
            print(f'stopped before {name or "full"}: the heavy window is open ({alive[0][:120]})', flush=True)
            return 3
        t0 = time.time()
        if u == 'full':
            keep = np.ones(D['n'], bool)
        else:
            keep = uniform_keep(D, protect, unit_target(D, u), seed + u['draw'])
        kept = np.flatnonzero(keep)
        H = B.estimators(D, kept, np.ones(len(kept), int), which=('GA',))['GA']
        P = np.full((D['n'], D['K']), np.nan)
        P[kept] = H
        np.savez_compressed(path, rows=protect, shares=P[protect], kept=int(keep.sum()))
        done += 1
        print(f"{name or 'full'}: {int(keep.sum())} cells, {time.time() - t0:.0f} s, peak "
              f"{__import__('resource').getrusage(0).ru_maxrss / 1024 ** 2:.1f} GB", flush=True)
    return 0


def analyse():
    import test_b as B
    D = B.load('larry', expression=False)
    udir = os.path.join(OUT, 'units')
    res = dict(harness_commit=commit(), reps=REPS, f=F, seeds=list(SEEDS), sets={})
    for half, k in SETS:
        res['sets'][set_name(half, k)] = analyse_at(D, context(k, half), udir)
    with open(os.path.join(OUT, 'units_sets.json'), 'w') as fh:     # units.json holds the proposal's reading
        json.dump(res, fh, indent=1)
    print(json.dumps({k: {dz: {q: v for q, v in d.items() if q != 'units'} for dz, d in r['designs'].items()}
                      for k, r in res['sets'].items()}, indent=1))
    return 0


def analyse_at(D, ctx, udir):
    n = D['n']

    def shares(path):
        z = np.load(path)
        P = np.full((n, D['K']), np.nan)
        P[z['rows']] = z['shares']
        return P

    full = shares(os.path.join(udir, 'full.npz'))
    res = dict(scored_set=describe(ctx), designs={})
    for dz in ('A', 'B'):
        per_unit, mats = [], []
        for u in [u for u in unit_list(D) if u['design'] == dz]:
            paths = [os.path.join(udir, f"{dz}_{u['group']}_{u['draw']}_{s}.npz") for s in SEEDS]
            if not all(os.path.exists(p) for p in paths):
                continue
            P1, P2 = shares(paths[0]), shares(paths[1])
            sel = ctx['sel'].copy()
            if dz == 'B':                                 # the scored cells of the population not thinned
                sel &= D['pop'][ctx['rows']] != u['group']
            rec = dict(unit=u, size=unit_target(D, u), thinning_vs_thinning=pair(ctx, P1, P2, sel),
                       first_vs_full=pair(ctx, P1, full, sel), second_vs_full=pair(ctx, P2, full, sel))
            per_unit.append(rec)
            mats.append((P1, P2, sel))
        if not per_unit:
            continue
        # rule 2's form: the mean over the units of the paired difference, one set of clone resamples for all units
        clones_all = np.unique(ctx['clone'][ctx['sel']])
        cpos = {c: q for q, c in enumerate(clones_all)}
        rng = np.random.default_rng(0)
        W = np.array([np.bincount(np.searchsorted(clones_all, rng.choice(clones_all, len(clones_all))),
                                  minlength=len(clones_all)) for _ in range(REPS)], float)
        diffs, boots = [], []
        for P1, P2, sel in mats:
            u_, m1, f_ = per_clone(ctx, P1, sel)
            _, m2, _ = per_clone(ctx, P2, sel)
            w = W[:, [cpos[c] for c in u_]]
            diffs.append(float((m2.mean() - m1.mean()) / f_.mean()))
            boots.append(((w * m2).sum(1) - (w * m1).sum(1)) / (w * f_).sum(1))
        avg = np.mean(boots, 0)
        tvs = [r['thinning_vs_thinning']['tv'] for r in per_unit]
        ses = [r['thinning_vs_thinning']['se'] for r in per_unit]
        res['designs'][dz] = dict(
            units=per_unit,
            averaged=dict(difference=float(np.mean(diffs)), se=float(avg.std(ddof=1)),
                          ci95=[float(np.quantile(avg, 0.025)), float(np.quantile(avg, 0.975))]),
            per_unit_se=dict(median=float(np.median(ses)), max=float(np.max(ses))),
            per_unit_tv=dict(median=float(np.median(tvs)), max=float(np.max(tvs))),
            per_unit_difference_sd=float(np.std(diffs, ddof=1)) if len(diffs) > 1 else None,
            se_over_tv=float(np.median(np.array(ses) / np.array(tvs))),
            # what the clone bootstrap leaves out: two draws of the same unit size, against its error with draws fixed
            draws_vs_clone_error=dict(
                skill_difference_over_se=[r['thinning_vs_thinning']['difference'] / r['thinning_vs_thinning']['se']
                                          for r in per_unit],
                tv_gap_over_tv_se=[abs(r['first_vs_full']['tv'] - r['second_vs_full']['tv']) /
                                   np.hypot(r['first_vs_full']['tv_se'], r['second_vs_full']['tv_se'])
                                   for r in per_unit],
                rms_skill_difference=float(np.sqrt(np.mean(np.square(diffs))))))
    return res


# ------------------------------------------------------------------------------------------------------- planning
TV_DESIGN = 0.069        # H1 (registered): thinning one lineage's end cluster to 20% moved GA's shares by this (culture)
TV_UPPER = 0.12          # the most GA-w can differ from GA if rule 1 holds: 0.069 + (0.030 + (0.069 - 0.030) / 2)
Z = (1.96, 0.84)         # two-sided 5%, power 80%


def planning():
    """The ruling of section 10 (REVIEW_COORDINATOR_2026-11-24.md): rule 2's margins stay 0.01 and 0.02, and rule 2, e
    and the guard are read on all scored clones at 2 later cells. For every scored set and design, the planning error
    as the proposal computed it (PROPOSAL.md):
    - s_clone = b x TV_DESIGN, b the largest of the absorption floor's two ratios and the GA units' median ratio for
      each kind of pair (for B, also the per-population ratios combined over the two disjoint populations);
    - s_draw = the RMS of the per-unit differences of two thinnings / sqrt(units averaged: 7 or 2 groups x 3 draws);
    - s_total = sqrt(s_clone^2 + s_draw^2).
    Then the probability that rule 2 holds, by true loss, under the unchanged margins, for both forms of the interval
    (the estimate's spread is s_total; the half-width is 1.96 s_total or 1.96 s_clone). The test runs only if design
    B's thinnings were made and a zero loss passes with probability of at least 0.8 on both designs at the primary
    set, with the interval over clones and draws."""
    from scipy.stats import norm
    with open(os.path.join(OUT, 'existing_sets.json')) as fh:
        ex = json.load(fh)
    with open(os.path.join(OUT, 'units_sets.json')) as fh:
        un = json.load(fh)
    m, u = MARGINS
    res = dict(harness_commit=commit(), margins=dict(point=m, upper=u), primary_set=PRIMARY_SET, tv_design=TV_DESIGN,
               tv_upper=TV_UPPER, draws_per_group=len(DRAWS), sets={})

    def p_pass(loss, s_total, half):
        """Both parts hold: the estimate (spread s_total) is at most m, and estimate + half is below u."""
        return float(norm.cdf((min(m, u - half) - loss) / s_total))

    losses = np.arange(0, 0.0251, 0.005)
    for name, exs in ex['sets'].items():
        d_un = un['sets'][name]['designs']
        ratios = {}
        for p in exs['pairs']:
            if p.get('tool') == 'floor_absorption':
                ratios[f"absorption floor (connectivity weights) {p['perturbation']} vs full"] = p['se_over_tv']
        for kind in ('thinning_vs_thinning', 'first_vs_full', 'second_vs_full'):
            r = [x[kind]['se'] / x[kind]['tv'] for x in d_un['A']['units']]
            ratios[f'GA units A, {kind} (median of {len(r)})'] = float(np.median(r))
        b = max(ratios.values())
        b_b = b
        if 'B' in d_un:
            per_pop = {x['unit']['group']: x['thinning_vs_thinning']['se'] / x['thinning_vs_thinning']['tv']
                       for x in d_un['B']['units']}
            ratios['GA units B, thinning_vs_thinning, per population'] = per_pop
            if len(per_pop) == 2:
                b_b = max(b, float(np.sqrt(sum(v ** 2 for v in per_pop.values())) / 2))
        rms_a = d_un['A']['draws_vs_clone_error']['rms_skill_difference']
        des = {}
        for dz, bd, groups in (('A', b, 7), ('B', b_b, 2)):
            n_meas = len(d_un[dz]['units']) if dz in d_un else 0
            measured = n_meas > 0 if dz == 'A' else n_meas == groups     # B is projected from A until both are made
            rms = d_un[dz]['draws_vs_clone_error']['rms_skill_difference'] if measured else rms_a
            s_clone = bd * TV_DESIGN
            s_draw = rms / np.sqrt(groups * len(DRAWS))
            st = float(np.hypot(s_clone, s_draw))
            st_up = float(np.hypot(bd * TV_UPPER, s_draw))
            des[dz] = dict(b=bd, s_clone=s_clone, rms_thinning_difference_per_unit=rms, groups=groups,
                           units_measured=n_meas, projected_from_A=not measured,
                           s_draw=s_draw, s_total=st, s_total_at_tv_upper=st_up,
                           pass_probability={
                               'interval over clones and draws': {f'{L:.3f}': p_pass(L, st, Z[0] * st) for L in losses},
                               'interval over clones': {f'{L:.3f}': p_pass(L, st, Z[0] * s_clone) for L in losses}},
                           zero_loss_at_tv_upper=p_pass(0.0, st_up, Z[0] * st_up))
        res['sets'][name] = dict(scored_set=exs['scored_set'], clones=exs['GA_full_data']['clones'],
                                 GA_skill_full_data=exs['GA_full_data']['skill'], ratios=ratios, designs=des)
    prim = res['sets'][PRIMARY_SET]['designs']
    res['zero_loss_at_primary'] = {dz: d['pass_probability']['interval over clones and draws']['0.000']
                                   for dz, d in prim.items()}
    res['design_B_measured'] = not prim['B']['projected_from_A']
    res['runs'] = bool(res['design_B_measured'] and min(res['zero_loss_at_primary'].values()) >= P_ZERO_MIN)
    with open(os.path.join(OUT, 'planning.json'), 'w') as fh:
        json.dump(res, fh, indent=1)
    print(json.dumps(dict(zero_loss_at_primary=res['zero_loss_at_primary'], design_B_measured=res['design_B_measured'],
                          runs=res['runs']), indent=1))
    return 0


def tables():
    """planning.json and the primary set's pairs as Markdown (results/rule2_se/tables_ruling.md)."""
    with open(os.path.join(OUT, 'existing_sets.json')) as fh:
        ex = json.load(fh)
    with open(os.path.join(OUT, 'units_sets.json')) as fh:
        un = json.load(fh)
    with open(os.path.join(OUT, 'planning.json')) as fh:
        pl = json.load(fh)
    L = [f"**Pairs of graph absorption on the primary set: {pl['sets'][PRIMARY_SET]['scored_set']}** (TV: mean "
         'total-variation change; SE: bootstrap standard error of the skill difference over clones, draws fixed)', '',
         '| Pair | Clones | TV | SE | SE / TV | Δskill | Δskill / SE |', '|---|---|---|---|---|---|---|']
    for p in ex['sets'][PRIMARY_SET]['pairs']:
        if p.get('tool') == 'floor_absorption':
            L.append(f"| absorption floor (connectivity weights), {p['perturbation']} vs full | {p['clones']} | "
                     f"{p['tv']:.4f} | {p['se']:.4f} | {p['se'] / p['tv']:.3f} | {p['difference']:+.4f} | "
                     f"{p['difference'] / p['se']:+.1f} |")
    for dz, d in un['sets'][PRIMARY_SET]['designs'].items():
        for x in d['units']:
            for kind, nm in (('thinning_vs_thinning', 'two thinnings'), ('first_vs_full', 'thinning 1 vs full'),
                             ('second_vs_full', 'thinning 2 vs full')):
                p = x[kind]
                L.append(f"| GA, {dz} {x['unit']['group']} size ({x['size']:,} cells), {nm} | {p['clones']} | "
                         f"{p['tv']:.4f} | {p['se']:.4f} | {p['se'] / p['tv']:.3f} | {p['difference']:+.4f} | "
                         f"{p['difference'] / p['se']:+.1f} |")
    L += ['', f"**Planning error of rule 2's loss, and the probability that it holds under the unchanged margins "
              f"({pl['margins']['point']} and {pl['margins']['upper']})**, interval over clones and draws (over clones "
              'alone in brackets)', '',
          '| Set | Design | Clones | b | s over clones | RMS of two thinnings per unit | s over draws | s total | '
          'zero loss | loss 0.005 | loss 0.01 | loss 0.015 | loss 0.02 | loss 0.025 |',
          '|---|---|---|---|---|---|---|---|---|---|---|---|---|---|']
    for name, s in pl['sets'].items():
        for dz, d in s['designs'].items():
            pp, pc = d['pass_probability']['interval over clones and draws'], d['pass_probability']['interval over clones']
            rms = f"{d['rms_thinning_difference_per_unit']:.4f}" + (' (projected from A)' if d['projected_from_A'] else
                                                                     f" ({d['units_measured']} of {d['groups']} made)")
            L.append(f"| {name} | {dz} | {s['clones']} | {d['b']:.3f} | {d['s_clone']:.4f} | {rms} | {d['s_draw']:.4f} | "
                     f"{d['s_total']:.4f} | " + ' | '.join(f'{pp[k]:.2f} ({pc[k]:.2f})' for k in pp) + ' |')
    L += ['', f"Decision rule: design B measured, and a zero loss passes with probability of at least {P_ZERO_MIN} on "
              f"both designs at {PRIMARY_SET}. Design B measured: {pl['design_B_measured']}. Zero loss at "
              f"{PRIMARY_SET}: " + ', '.join(f'{dz} {v:.3f}' for dz, v in pl['zero_loss_at_primary'].items()) +
          f". The test runs: {pl['runs']}."]
    with open(os.path.join(OUT, 'tables_ruling.md'), 'w') as fh:
        fh.write('\n'.join(L) + '\n')
    print('\n'.join(L))
    return 0


def main():
    a = sys.argv[1:]
    if not a or a[0] not in ('existing', 'units', 'analyse', 'planning', 'tables'):
        raise SystemExit(__doc__)
    if a[0] == 'planning':
        return planning()
    if a[0] == 'tables':
        return tables()
    if a[0] == 'existing':
        existing()
        return 0
    if a[0] == 'units':
        limit = int(a[a.index('--limit') + 1]) if '--limit' in a else None
        draws = tuple(int(x) for x in a[a.index('--draws') + 1].split(',')) if '--draws' in a else DRAWS
        return units(limit, draws)
    return analyse()


if __name__ == '__main__':
    sys.exit(main())
