"""Planning power of the locked protocol (protocol_planning_run.power_tables) recomputed with the t interval taken over
the k simulated datasets of each Monte Carlo row. The locked t_upper took len(x), the number of Monte Carlo rows
(20,000), as k: standard error sd/sqrt(20000) and 19,999 degrees of freedom. Same stored planning summary, same seed,
same draws; only the interval changes. Run from the project root: python3 -B code/protocol_planning_fix.py"""
import json
import os
import sys

import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, 'code'))
import protocol_planning_run as PR  # noqa: E402

stored = json.load(open(os.path.join(ROOT, 'results', 'protocol', 'planning', 'analysis.json')))
summ, draws = stored['summary'], stored['draws']


def t_upper_fixed(x):
    k = x.shape[-1]
    return x.mean(axis=-1) + stats.t.ppf(0.95, k - 1) * x.std(axis=-1, ddof=1) / np.sqrt(k)


out = {}
for label, fn in (('locked', PR.t_upper), ('fixed', t_upper_fixed)):
    PR.t_upper = fn
    res = PR.power_tables(summ, draws['R_A'], draws['R_B'])
    out[label] = dict(joint_design_A=res['joint_design_A'], by_rule=res['by_rule'])
lk = stored['amendment_4']['joint_design_A'][0]
assert abs(out['locked']['joint_design_A'][0]['p_all_k4'] - lk['p_all_k4']) < 1e-12, 'locked value not reproduced'
assert abs(out['locked']['joint_design_A'][0]['p_all_k6'] - lk['p_all_k6']) < 1e-12, 'locked value not reproduced'
with open(os.path.join(ROOT, 'results', 'protocol', 'planning', 'power_fixed.json'), 'w') as fh:
    json.dump(out, fh, indent=1)
for label in ('locked', 'fixed'):
    for row in out[label]['joint_design_A']:
        print(label, row['label'], {k: round(v, 5) for k, v in row.items() if k.startswith('p_')})
