"""Section 4.6, point 5: the synthetic check of recovery in expectation, run before the protocol is fixed, on the 20
development Wright-Fisher simulations with signal (discovery data: M100_K3, seeds 0-4, selection 0.25 to 2). Released
by section 12 of REVIEW_COORDINATOR_2026-11-24.md.

Designs (code/protocol_b.py), f = 0.2, 20 draws per group, a uniform twin for each unit:
  A  each of the three fates' end populations; the unit reads every cell outside the end populations
  O  for each fate in turn, the 'mid' cells (neither start nor end) committed toward it (true probability above 0.5)
     kept at f, the 'start' cells read: a design that acts away from the end populations, on a fate-biased population
     as design B does (thinning every 'mid' cell alike left nothing to correct on the code-check simulation)
In each simulation and design: e_S and q (code/protocol_b.py), with their standard errors from the draws (the
simulations have no clones); and against the true probabilities x, d(X) = the mean over read cells of
||mean of the 20 draws of X - x||^2 less N(X)/20 (the noise a mean of 20 draws still carries), for GA-w and the twin,
and r = (d(GA-w) - d(twin)) / d(twin).

It passes when, for each design, over the 20 simulations:
  1. the mean of e_S is at most 0.1 and the upper limit of its 95% t-interval is below 0.25;
  2. the mean of r is at most 0.10 and the upper limit of its 95% t-interval is below 0.25.
The estimators are checked as well, for GA, GA-w and the twin (reported, and a failure is a failure of the check):
  3. unbiased: C from six disjoint sets of three draws (draws 0-17) averages to C from all 20: the mean over the
     simulations of the difference, over the design's C(GA), has a 95% t-interval that holds 0 or lies within +-0.05;
  4. the jackknife at three draws: its variance, as a geometric mean over the simulations of (mean over the six sets
     of the jackknife variance) / (variance of C over the six sets), lies within a factor of 1.5^2 of 1.
  Beside: the U-statistic variance components from all 20 draws give the share of the variance of C (and of the
  linearised e_S) at three draws that acts through single draws (falling as 1/R) rather than pairs (1/(R(R-1))).
Usage  OMP_NUM_THREADS=4 <scrl2-paper>/env/matrix/bin/python -I -B code/protocol_synthetic.py run|analyse"""
import itertools
import json
import os
import subprocess
import sys

import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import protocol_b as P  # noqa: E402
import test_b as TB  # noqa: E402

R = 20
OUT = os.path.join(P.FOLDER, 'results', 'protocol', 'synthetic')
DESIGNS = ('A', 'O')


def bundle(name):
    D = TB.load(name)
    return dict(name=name, kind='sim', n=D['n'], X=D['X'], labels=np.asarray(D['labels']), ends=list(D['ends']),
                end_of=D['end_of'], scored=D['scored'], x_true=D['x_true'])


def run():
    for name in TB.SIMS:
        B = bundle(name)
        units = [u for d in DESIGNS for u in P.units_of(B, d, R)]
        rc = P.run_units(B, units, os.path.join(OUT, name, 'units'), ('GA', 'GA-w'),
                         log=lambda s: print(s, flush=True))
        if rc:
            return rc
    return 0


def tci(x):
    x = np.asarray(x, float)
    m, se = x.mean(), x.std(ddof=1) / np.sqrt(len(x))
    t = stats.t.ppf(0.975, len(x) - 1)
    return dict(mean=float(m), ci95=[float(m - t * se), float(m + t * se)], n=int(len(x)))


def analyse():
    from machine import heavy_window
    if heavy_window():
        print('stopped before the analysis: the heavy window is open', flush=True)
        return 3
    res = dict(note='section 4.6, point 5: the synthetic check of recovery in expectation (discovery simulations)',
               draws=R, f=P.F, sims={})
    sets = [tuple(range(3 * k, 3 * k + 3)) for k in range(6)]
    per_design = {d: dict(e_S=[], q=[], r=[], bias={}, jack_log_ratio={}, single_share={}) for d in DESIGNS}
    for name in TB.SIMS:
        B = bundle(name)
        out_dir = os.path.join(OUT, name, 'units')
        rec = {}
        for d in DESIGNS:
            groups, per, full = P.summarise_design(B, out_dir, d, R, with_skill=False)
            rules = P.rules_on_design(B, groups, per, d)
            # against the truth: the 20-draw means, less the noise they still carry
            dist = {}
            for e in ('GA-w', 'twin', 'GA'):
                vals = []
                for g in groups:
                    read, Pg = P.load_group(B, out_dir, d, g, R, ('GA', 'GA-w'))
                    ok = per[g]['terms'][e]['ok']
                    A = Pg[e][:, ok]
                    x = B['x_true'][read][ok]
                    vals.append(float(((A.mean(0) - x) ** 2).sum(1).mean() - per[g]['terms'][e]['n'].mean() / R))
                dist[e] = float(np.mean(vals))
            r = (dist['GA-w'] - dist['twin']) / dist['twin']
            # the estimators: six disjoint sets of three draws
            c20 = {}
            for e in ('GA', 'GA-w', 'twin'):
                m6, jk, emp, c_all = [], [], [], []
                for g in groups:
                    pc = per[g]['terms'][e]['pc']
                    c_all.append(np.mean(list(pc.values())))
                    vals3, jvars = [], []
                    for S in sets:
                        prs = list(itertools.combinations(S, 2))
                        v = np.mean([pc[p] for p in prs])
                        loo = np.array([pc[p] for p in prs[::-1]])   # the pair without each draw, in S's order
                        jvars.append((2 / 3) * ((loo - loo.mean()) ** 2).sum())
                        vals3.append(v)
                    m6.append(np.mean(vals3))
                    jk.append(np.mean(jvars))
                    emp.append(np.var(vals3, ddof=1))
                c20[e] = float(np.mean(c_all))
                per_design[d]['bias'].setdefault(e, []).append((np.mean(m6) - np.mean(c_all)))
                per_design[d]['jack_log_ratio'].setdefault(e, []).append(float(np.log(np.sum(jk) / np.sum(emp))))
            for e in ('GA', 'GA-w', 'twin'):
                per_design[d]['bias'][e][-1] /= c20['GA']
            # the share of the variance at three draws that acts through single draws
            shares = {}
            for e in ('GA-w', 'twin', 'GA'):
                z1 = np.mean([P.ustat_components(per[g]['terms'][e]['pc'])[0] for g in groups])
                z2 = np.mean([P.ustat_components(per[g]['terms'][e]['pc'])[1] for g in groups])
                shares[e] = float(4 * z1 / (4 * z1 + 2 * z2)) if (4 * z1 + 2 * z2) > 0 else None
            eS = rules['GA-w']['e_S']['value']
            zpc = []
            for g in groups:
                t = per[g]['terms']
                zpc.append({k: (t['GA-w']['pc'][k] - t['twin']['pc'][k]) - eS * (t['GA']['pc'][k] - t['twin']['pc'][k])
                            for k in t['GA']['pc']})
            z1 = np.mean([P.ustat_components(z)[0] for z in zpc])
            z2 = np.mean([P.ustat_components(z)[1] for z in zpc])
            shares['e_S'] = float(4 * z1 / (4 * z1 + 2 * z2)) if (4 * z1 + 2 * z2) > 0 else None
            for e, v in shares.items():
                per_design[d]['single_share'].setdefault(e, []).append(v)
            per_design[d]['e_S'].append(eS)
            per_design[d]['q'].append(rules['GA-w']['q']['value'])
            per_design[d]['r'].append(r)
            rec[d] = dict(guard=rules['guard'], e_S=rules['GA-w']['e_S'], q=rules['GA-w']['q'],
                          means=rules['means'], distance_to_truth=dist, r=r, C_all_draws=c20,
                          single_draw_share_at_3=shares)
        res['sims'][name] = rec
        print(name, json.dumps({d: dict(e_S=round(rec[d]['e_S']['value'], 4), q=round(rec[d]['q']['value'], 3),
                                        r=round(rec[d]['r'], 4), guard=rec[d]['guard']['holds']) for d in DESIGNS}),
              flush=True)
    verdict = {}
    for d in DESIGNS:
        pdg = per_design[d]
        e = tci(pdg['e_S'])
        rr = tci(pdg['r'])
        bias = {k: tci(v) for k, v in pdg['bias'].items()}
        jack = {k: float(np.exp(np.mean(v))) for k, v in pdg['jack_log_ratio'].items()}
        c1 = bool(e['mean'] <= 0.1 and e['ci95'][1] < 0.25)
        c2 = bool(rr['mean'] <= 0.10 and rr['ci95'][1] < 0.25)
        c3 = all((b['ci95'][0] <= 0 <= b['ci95'][1]) or (abs(b['ci95'][0]) <= 0.05 and abs(b['ci95'][1]) <= 0.05)
                 for b in bias.values())
        c4 = all(1 / 2.25 <= v <= 2.25 for v in jack.values())
        share = {k: float(np.mean([x for x in v if x is not None])) for k, v in pdg['single_share'].items()}
        verdict[d] = dict(e_S=e, r=rr, q=tci(pdg['q']), bias_of_C=bias, jackknife_over_empirical_variance=jack,
                          single_draw_share_at_3=share, condition_1=c1, condition_2=c2, condition_3=c3,
                          condition_4=c4, passes=bool(c1 and c2 and c3 and c4))
    res['verdict'] = verdict
    res['passes'] = all(v['passes'] for v in verdict.values())
    res['harness_commit'] = subprocess.run(['git', '-C', TB.BENCH, 'rev-parse', '--short', 'HEAD'],
                                           capture_output=True, text=True).stdout.strip()
    with open(os.path.join(OUT, 'analysis.json'), 'w') as fh:
        json.dump(res, fh, indent=1)
    print(json.dumps({d: {k: v for k, v in verdict[d].items()} for d in DESIGNS}, indent=1), flush=True)
    print('synthetic check', 'PASSES' if res['passes'] else 'FAILS', flush=True)
    return 0


if __name__ == '__main__':
    act = sys.argv[1] if len(sys.argv) > 1 else ''
    sys.exit(run() if act == 'run' else analyse() if act == 'analyse' else 2)
