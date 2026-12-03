"""Readings of the test of (b) by lineage, population and draw (DESIGN_STUDY.md, section 4.3, "Result"), computed after
the run from its saved units on the culture (results/test_b/larry/larry/units). Section 11 of
REVIEW_COORDINATOR_2026-11-24.md asked for them. None of them enters a rule. They are read on the primary set (all
scored clones at 2 later end-state cells, the set the units ran with), at f = 0.2 and 0.5.
  kept    design B: the share of the thinned population that was kept. Its own scored cells were not thinned
          (code/test_b.py, thinned_cells), so it keeps round(f x its other cells) and all of its scored cells, which
          design B does not score. GA-w weights the thinned cells by 1/f and those scored cells by 1.
  groups  e(GA-w) for each lineage or population; for the design, e with one draw left out and with one draw alone;
          the floor as a share of Delta(GA).
  draws   for GA, GA-w and the uniform twin (GA under uniform thinning to the same size), on each lineage's or
          population's scored cells:
          - one draw: the mean over cells of the total variation between a draw's shares and the full data's (Delta,
            as the test reads it);
          - averaged shares: the same for the shares averaged over 2 and over 3 draws (every such set of draws);
          - between two draws: the mean over cells of the total variation between two draws' shares;
          - in squared distance (the sum over fates of squared differences, averaged over cells), one draw's squared
            change from the full data splits exactly in two: the shift, the mean over pairs of draws of the product
            of their two changes, which the draws' independent noise does not enter; and the noise, half the mean
            squared distance between two draws.
          e on the averaged shares, formed as e is on one draw. Means over a design's lineages or populations.
  skill   the benchmark's skill of GA and GA-w on the thinned data for each lineage (design A) and population (design
          B); the loss (GA minus GA-w) with its interval over clones and the group's draws, as section 4.3 reads the
          loss; GA's skill on the full data over the same cells, and GA-w's difference to it with the same interval;
          GA's skill on the uniform twins (a proportional sample of the same size), and GA-w's difference to it, the
          twins' draws paired with the design's by their index (they are independent).
Usage  OMP_NUM_THREADS=4 <scrl2-paper>/env/matrix/bin/python -I -B code/test_b_draws.py
       (writes results/test_b/draws.json)"""
import itertools
import json
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import test_b as TB  # noqa: E402  (its import puts the harness's modules on the path)
import jumplib as J  # noqa: E402

UNITS = os.path.join(TB.FOLDER, 'results', 'test_b', 'larry', 'larry', 'units')
OUT = os.path.join(TB.FOLDER, 'results', 'test_b', 'draws.json')
ESTS = ('GA', 'GA-w', 'twin')


def load_unit(dz, g, f, s):
    u = dict(design=dz, group=g, f=f, draw=s)
    return u, dict(np.load(os.path.join(UNITS, TB.unit_name(u) + '.npz')))


def ratio(d):
    return float((d['GA-w'] - d['twin']) / (d['GA'] - d['twin']))


def group_units(D, dz, g, f):
    """The group's scored cells; per estimator the shares there, one row block per draw; the design's units."""
    P = {k: [] for k in ESTS}
    units, twins, cells = [], [], None
    for s in TB.DRAWS:
        u, Pd = load_unit(dz, g, f, s)
        _, Pu = load_unit('U' + dz, g, f, s)
        c = TB.scored_of(D, u)
        assert cells is None or np.array_equal(c, cells)
        assert Pd['keep'][c].all() and Pu['keep'][c].all()       # no scored cell is dropped
        assert Pd['keep'].sum() == Pu['keep'].sum()              # the twin has the unit's size
        cells = c
        P['GA'].append(Pd['GA'][c])
        P['GA-w'].append(Pd['GA-w'][c])
        P['twin'].append(Pu['GA'][c])
        units.append(Pd)
        twins.append(Pu)
    return cells, {k: np.array(v) for k, v in P.items()}, units, twins


def draw_readings(P, full):
    R = P['GA'].shape[0]
    pairs = list(itertools.combinations(range(R), 2))
    out = {}
    for k in ESTS:
        A = P[k]
        dev = A - full[None]
        single = [float(J.tv_rows(A[s], full).mean()) for s in range(R)]
        averaged = {str(r): float(np.mean([J.tv_rows(A[list(q)].mean(0), full).mean()
                                           for q in itertools.combinations(range(R), r)])) for r in range(2, R + 1)}
        between = [float(J.tv_rows(A[i], A[j]).mean()) for i, j in pairs]
        sq = [float((dev[s] ** 2).sum(1).mean()) for s in range(R)]
        cross = [float((dev[i] * dev[j]).sum(1).mean()) for i, j in pairs]
        noise = [float(0.5 * ((A[i] - A[j]) ** 2).sum(1).mean()) for i, j in pairs]
        assert abs(np.mean(sq) - np.mean(cross) - np.mean(noise)) < 1e-12
        out[k] = dict(single=single, single_mean=float(np.mean(single)), averaged=averaged, between=between,
                      between_mean=float(np.mean(between)), sq=sq, sq_mean=float(np.mean(sq)), shift_sq=cross,
                      shift_sq_mean=float(np.mean(cross)), noise_sq=noise, noise_sq_mean=float(np.mean(noise)))
    return out


def design_summary(per):
    """Means over the design's groups (each group has the same number of draws), and the ratios."""
    G = list(per)
    m = {k: {q: float(np.mean([per[g]['draws'][k][q] for g in G]))
             for q in ('single_mean', 'between_mean', 'sq_mean', 'shift_sq_mean', 'noise_sq_mean')} for k in ESTS}
    for k in ESTS:
        for r in per[G[0]]['draws'][k]['averaged']:
            m[k][f'averaged_{r}'] = float(np.mean([per[g]['draws'][k]['averaged'][r] for g in G]))
    R = len(TB.DRAWS)
    res = dict(means=m,
               e_one_draw=ratio({k: m[k]['single_mean'] for k in ESTS}),
               e_averaged={r: ratio({k: m[k][f'averaged_{r}'] for k in ESTS}) for r in ('2', '3')},
               floor_share_of_delta_GA=m['twin']['single_mean'] / m['GA']['single_mean'],
               noise_between_draws_GAw_over_GA=m['GA-w']['between_mean'] / m['GA']['between_mean'],
               noise_between_draws_twin_over_GA=m['twin']['between_mean'] / m['GA']['between_mean'],
               shift_sq_GAw_over_GA=m['GA-w']['shift_sq_mean'] / m['GA']['shift_sq_mean'],
               shift_sq_twin_over_GA=m['twin']['shift_sq_mean'] / m['GA']['shift_sq_mean'],
               e_shift_sq=ratio({k: m[k]['shift_sq_mean'] for k in ESTS}),
               e_root_shift=ratio({k: np.sqrt(max(m[k]['shift_sq_mean'], 0.0)) for k in ESTS}),
               leave_one_draw_out={}, one_draw_alone={})
    for s0 in range(R):
        rest = {k: float(np.mean([np.mean([per[g]['draws'][k]['single'][s] for s in range(R) if s != s0])
                                  for g in G])) for k in ESTS}
        alone = {k: float(np.mean([per[g]['draws'][k]['single'][s0] for g in G])) for k in ESTS}
        res['leave_one_draw_out'][str(s0)] = ratio(rest)
        res['one_draw_alone'][str(s0)] = ratio(alone)
    return res


def main():
    commit = subprocess.run(['git', '-C', TB.BENCH, 'rev-parse', '--short', 'HEAD'], capture_output=True,
                            text=True).stdout.strip()
    D = TB.load('larry', TB.PRIMARY_MIN, expression=False, half='all')
    full = dict(np.load(os.path.join(UNITS, 'full_all_1.0_0.npz')))
    clones_all = np.unique(D['clone'])
    rng = np.random.default_rng(0)                                 # the clone resamples of code/test_b.py, analyse
    boot = [np.bincount(np.searchsorted(clones_all, rng.choice(clones_all, len(clones_all))),
                        minlength=len(clones_all)) for _ in range(TB.BOOT)]

    def unit_skill(sc, w):
        am, af, cl = sc
        cw = w[np.searchsorted(clones_all, cl)].astype(float)
        return 1 - (am * cw).sum() / (af * cw).sum()

    def ci(x):
        return [float(np.quantile(x, 0.025)), float(np.quantile(x, 0.975))]

    one = np.ones(len(clones_all))
    res = dict(note='computed after the run from its saved units; no reading here enters a rule (section 4.3)',
               harness_commit=commit, set='all@2', cells=int(len(D['scored'])), clones=int(len(clones_all)))

    # design B: the kept share of the thinned population
    pop = np.asarray(D['pop'])
    kept = dict(unlabelled_cells=int((pop == '').sum()))
    for f in TB.LEVELS:
        for g in ('LSK', 'LK'):
            in_g = pop == g
            n_g = int(in_g.sum())
            sc_g = int(np.isin(np.flatnonzero(in_g), D['scored']).sum())
            rows = []
            for s in TB.DRAWS:
                u, Pd = load_unit('B', g, f, s)
                idx, keep = TB.thinned_cells(D, u)
                assert np.array_equal(keep, Pd['keep'])              # the saved mask is the code's
                k_g = int(Pd['keep'][in_g].sum())
                m = np.ones(D['n'])
                m[idx] = round(1 / f)
                rows.append(dict(draw=s, kept=k_g, kept_share=k_g / n_g,
                                 kept_share_of_thinned=(k_g - sc_g) / (n_g - sc_g),
                                 weighted_size_over_population=float(m[Pd['keep'] & in_g].sum() / n_g)))
            kept[f'{g}_{f}'] = dict(population=n_g, its_scored_cells=sc_g, draws=rows)
        n_all = sum(kept[f'{g}_{f}']['population'] for g in ('LSK', 'LK'))
        k_all = sum(np.mean([r['kept'] for r in kept[f'{g}_{f}']['draws']]) for g in ('LSK', 'LK'))
        kept[f'both_{f}'] = dict(kept_share=float(k_all / n_all),
                                 mean_of_the_two_shares=float(np.mean([kept[f'{g}_{f}']['draws'][0]['kept_share']
                                                                       for g in ('LSK', 'LK')])))
    res['kept_design_B'] = kept
    print('kept', json.dumps({k: (v if not isinstance(v, dict) or 'draws' not in v else
                                  dict(population=v['population'], scored=v['its_scored_cells'],
                                       share=[round(r['kept_share'], 4) for r in v['draws']],
                                       weighted=[round(r['weighted_size_over_population'], 4) for r in v['draws']]))
                              for k, v in kept.items()}), flush=True)

    for dz in ('A', 'B'):
        groups = D['ends'] if dz == 'A' else ('LSK', 'LK')
        for f in TB.LEVELS:
            per = {}
            for g in groups:
                cells, P, units, twins = group_units(D, dz, g, f)
                fg = full['GA'][cells]
                dr = draw_readings(P, fg)
                rec = dict(cells=int(len(cells)), draws=dr,
                           e_one_draw=ratio({k: dr[k]['single_mean'] for k in ESTS}),
                           e_averaged_3=ratio({k: dr[k]['averaged']['3'] for k in ESTS}))
                # skill, per draw, with the interval over clones and the group's draws (code/test_b.py, analyse)
                sk = {k: [TB.per_clone_scores(D, Pd[k], cells) for Pd in units] for k in ('GA', 'GA-w')}
                sk['twin'] = [TB.per_clone_scores(D, Pu['GA'], cells) for Pu in twins]
                sk_full = TB.per_clone_scores(D, full['GA'], cells)
                keys = [(g, s) for s in TB.DRAWS]
                Mdraw = TB.draw_resamples(keys, TB.BOOT, seed=1)
                ones_u = np.ones(len(keys))
                point = {k: [float(unit_skill(v, one)) for v in sk[k]] for k in sk}
                s_full = float(unit_skill(sk_full, one))
                loss_b = [TB.combine([unit_skill(a, w) - unit_skill(b, w) for a, b in zip(sk['GA'], sk['GA-w'])],
                                     Mdraw[q], keys, True) for q, w in enumerate(boot)]
                vs_full_b = [TB.combine([unit_skill(b, w) - unit_skill(sk_full, w) for b in sk['GA-w']],
                                        Mdraw[q], keys, True) for q, w in enumerate(boot)]
                vs_twin_b = [TB.combine([unit_skill(t, w) - unit_skill(b, w) for t, b in zip(sk['twin'], sk['GA-w'])],
                                        Mdraw[q], keys, True) for q, w in enumerate(boot)]
                rec['skill'] = dict(GA=float(np.mean(point['GA'])), GA_w=float(np.mean(point['GA-w'])),
                                    twin=float(np.mean(point['twin'])), twin_per_draw=point['twin'],
                                    loss_vs_twin=float(np.mean(point['twin']) - np.mean(point['GA-w'])),
                                    loss_vs_twin_ci95_clones_and_draws=ci(vs_twin_b),
                                    GA_per_draw=point['GA'], GA_w_per_draw=point['GA-w'],
                                    loss=float(TB.combine(np.array(point['GA']) - np.array(point['GA-w']), ones_u,
                                                          keys, False)),
                                    loss_ci95_clones_and_draws=ci(loss_b), GA_full_data=s_full,
                                    GA_w_minus_GA_full=float(np.mean(point['GA-w']) - s_full),
                                    GA_w_minus_GA_full_ci95=ci(vs_full_b))
                per[g] = rec
            summ = design_summary(per)
            summ['loss_mean_over_groups'] = float(np.mean([per[g]['skill']['loss'] for g in groups]))
            res[f'{dz}_{f}'] = dict(groups=per, design=summ)
            print(dz, f, json.dumps({q: v for q, v in summ.items() if q != 'means'}), flush=True)
            for g in groups:
                r = per[g]
                print(f"  {g}: e {r['e_one_draw']:.3f} (averaged {r['e_averaged_3']:.3f}); skill GA "
                      f"{r['skill']['GA']:.3f} GA-w {r['skill']['GA_w']:.3f} twin {r['skill']['twin']:.3f} full "
                      f"{r['skill']['GA_full_data']:.3f}; loss {r['skill']['loss']:.4f} "
                      f"{np.round(r['skill']['loss_ci95_clones_and_draws'], 4)}; twin minus GA-w "
                      f"{r['skill']['loss_vs_twin']:.4f} {np.round(r['skill']['loss_vs_twin_ci95_clones_and_draws'], 4)}",
                      flush=True)
            print('  means', json.dumps(summ['means']), flush=True)
    with open(OUT, 'w') as fh:
        json.dump(res, fh, indent=1)
    print('written', OUT)
    return 0


if __name__ == '__main__':
    sys.exit(main())
