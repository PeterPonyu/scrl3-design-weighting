"""The count of candidate (a) over the training pool, and the interval of the first count (DESIGN_STUDY.md, section
3.1; the pool was changed after the first count had been read, by the ruling in REVIEW_COORDINATOR_2026-11-24.md,
section 8). Recomputes the ruling's numbers independently from the culture's cell metadata and clone labels.

Pool: every clone (taken within a starting population) that holds an early cell, a day-2 cell outside the end
clusters. Under condition 2 the direct fit can use a clone with at least one later end-state cell.
Usage  <scrl2-paper>/env/matrix/bin/python -I -B code/count_a_pool.py
"""
import json
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(os.path.dirname(HERE), 'results', 'count_a')
BENCH = '/home/zeyufu/Desktop/labs/active/scrl2-paper'
sys.path.insert(0, os.path.join(BENCH, 'benchmark'))
import truth as T  # noqa: E402

REPS = 2000


def main():
    ends = list(T.manifest('larry')['ends'])
    o = T.read_obs('larry')
    clone, _ = T.cohort_clones(o['clone'], o['cohort'])
    day, is_end, has = o['day'], np.isin(o['end'], ends), clone >= 0
    top = int(clone.max()) + 1
    cnt = lambda m: np.bincount(clone[m & has], minlength=top)
    early = cnt((day == 2) & ~is_end)
    end4, end6 = cnt((day == 4) & is_end), cnt((day == 6) & is_end)
    und4 = cnt((day == 4) & ~is_end)
    later_end = end4 + end6
    pool = np.flatnonzero(early > 0)
    direct = pool[later_end[pool] > 0]
    only_boot = pool[(later_end[pool] == 0) & (end4[pool] + und4[pool] > 0)]
    t = T.load('larry')
    scored_clones = np.unique(t['clone_of_row'])
    unscored = np.setdiff1d(pool, scored_clones)
    with open(os.path.join(BENCH, 'results', 'matrix', 'splits', 'larry_clones.json')) as fh:
        dev = set(int(c) for c in json.load(fh)['development'])
    rows = t['rows']
    dev_clones = np.unique(clone[rows][np.isin(o['clone'][rows], list(dev))])
    res = dict(
        harness_commit=subprocess.run(['git', '-C', BENCH, 'rev-parse', '--short', 'HEAD'], capture_output=True,
                                      text=True).stdout.strip(),
        pool=dict(clones=int(len(pool)), early_cells=int(early[pool].sum())),
        direct_under_condition2=dict(clones=int(len(direct)), later_end_state_cells=int(later_end[direct].sum()),
                                     early_cells=int(early[direct].sum())),
        added_by_bootstrap=dict(undiff_day4_cells=int(und4[pool].sum()),
                                early_cells_only_bootstrap=int(early[only_boot].sum()),
                                clones_only_bootstrap=int(len(only_boot))),
        ratio_cells=float(und4[pool].sum() / later_end[direct].sum()),
        ratio_early=float(early[only_boot].sum() / early[direct].sum()),
        unscored=dict(clones=int(len(unscored)), undiff_day4=int(und4[unscored].sum()),
                      later_end_state=int(later_end[unscored].sum()),
                      ratio=float(und4[unscored].sum() / later_end[unscored].sum())))
    # the first count's ratio with its 95% interval over the development half's scored clones
    u, e = und4[dev_clones].astype(float), later_end[dev_clones].astype(float)
    idx = np.random.default_rng(0).integers(0, len(dev_clones), (REPS, len(dev_clones)))
    b = u[idx].sum(1) / e[idx].sum(1)
    res['first_count'] = dict(ratio=float(u.sum() / e.sum()), ci95=[float(np.quantile(b, 0.025)),
                                                                   float(np.quantile(b, 0.975))],
                              clones=int(len(dev_clones)), resamples=REPS, seed=0)
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, 'count_a_pool.json'), 'w') as fh:
        json.dump(res, fh, indent=1)
    print(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
