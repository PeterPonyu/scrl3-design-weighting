"""M10 of the measurement plan (DESIGN_STUDY.md, section 2.5) at both of the benchmark's minima of later end-state cells:
2 (its primary since gate 2) and 5 (registered, and the minimum at which section 2.5 fixed M10).

It reads the full-data shares that code/measure_jumps.py writes for 'baseline' and each 'graph:<name>'
(results/jumps/<dataset>/<part>_shares.npz: every clone's scored cells at a minimum of 2). It scores them as
measure_jumps.bench_skill does: the benchmark's skill with its 95% interval, S2, and, for a compared graph, the paired
difference from the registered graph's same walk ('as built' against the undirected walk). Scored cells are the
culture's development half and all of CellTag's clones. At 5 the culture's half is the registered split, and at 2 the
split as the benchmark extended it.
Check: at 5 every number must equal the M10 that measure_jumps.py wrote (to 1e-12); the script stops otherwise.
Writes results/jumps/<dataset>/m10_both_minima.json.
Usage  <scrl2-paper>/env/matrix/bin/python -I -B code/m10_rescore.py <larry|celltag>
"""
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import measure_jumps as M  # noqa: E402
import truth as T  # noqa: E402

MINIMA = (2, 5)
SPLIT = os.path.join(M.BENCH, 'results', 'matrix', 'splits', 'larry_clones.json')
SPLIT_EXTENDED = os.path.join(M.BENCH, 'results', 'benchmark', 'stagec', 'splits', 'larry_clones_min2.json')


def scoring(ds, k):
    t = T.load(ds, k)
    if ds == 'larry':
        with open(SPLIT_EXTENDED if t['rule']['min_later'] < 5 else SPLIT) as fh:
            dev = [int(c) for c in json.load(fh)['development']]
        sel = np.isin(T.read_obs(ds)['clone'][t['rows']], dev)
    else:
        sel = np.ones(len(t['rows']), bool)
    return dict(truth=t, score_sel=sel)


def main(ds):
    folder = os.path.join(M.FOLDER, 'results', 'jumps', ds)
    n = int(T.manifest(ds)['cells'])
    ctx = {k: scoring(ds, k) for k in MINIMA}

    def full(z, w):
        P = np.full((n, z[w].shape[1]), np.nan)
        P[z['rows']] = z[w]
        return P

    base = np.load(os.path.join(folder, 'baseline_shares.npz'))
    H0 = {w: full(base, w) for w in ('undirected', 'back05')}
    res = dict(dataset=ds, harness_commit=M.harness_commit(), minima={str(k): {} for k in MINIMA})
    worst = 0.0
    for path in sorted(glob.glob(os.path.join(folder, '*_shares.npz'))):
        part = os.path.basename(path)[:-len('_shares.npz')]
        z = np.load(path)
        with open(os.path.join(folder, part + '.json')) as fh:
            rec = json.load(fh)
        for w in [w for w in z.files if w != 'rows']:
            P = full(z, w)
            ref = None if part == 'baseline' else (H0['undirected'] if w == 'as_built' else H0[w])
            for k in MINIMA:
                r = M.bench_skill(ctx[k], P, ref)
                res['minima'][str(k)][f'{part}/{w}'] = r
                if k == 5:                                    # the check against measure_jumps.py's own M10
                    old = rec['M10_baseline'][w] if part == 'baseline' else rec[f"M10_{w.replace('_', ' ')}"]
                    for key in ('skill', 'diff_vs_baseline'):
                        if key in old and old[key] is not None:
                            worst = max(worst, abs(old[key] - r[key]))
    res['check_at_5_max_abs_difference'] = worst
    if worst > 1e-12:
        raise SystemExit(f'M10 at 5 does not reproduce measure_jumps.py: largest difference {worst:.2e}')
    with open(os.path.join(folder, 'm10_both_minima.json'), 'w') as fh:
        json.dump(M.jsonable(res), fh, indent=1)
    for key in res['minima']['2']:
        a, b = res['minima']['2'][key], res['minima']['5'][key]
        d = lambda r: '' if 'diff_vs_baseline' not in r else \
            f" diff {r['diff_vs_baseline']:+.3f} ({r['diff_ci95'][0]:+.3f} to {r['diff_ci95'][1]:+.3f})"
        print(f"{key:28s} at 2: {a['skill']:.3f}{d(a)} | at 5: {b['skill']:.3f}{d(b)}")
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1]))
