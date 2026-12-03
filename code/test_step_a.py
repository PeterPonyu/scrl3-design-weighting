"""Known-answer checks of step_a.py on synthetic clones (no data file).

A culture-like design: clones with day-2, day-4 and day-6 cells; fate composition drawn per clone; later cells end in
an end state by that composition, or stay undifferentiated. Cell state is noise in 10 dimensions.
1. No signal in state: every arm of step 3 and both forms of step 2 score at or below zero (no leak across clones).
2. Signal in state (each clone's cells sit near a point that encodes its composition): the direct and bootstrapped
   fits gain skill, and the day-2 state, which carries the same signal as day 4, adds little in step 2.
Usage  OMP_NUM_THREADS=1 <scrl2-paper>/env/matrix/bin/python -I -B code/test_step_a.py
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import step_a as A  # noqa: E402

FAILED = []


def check(name, ok, detail=''):
    print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}")
    if not ok:
        FAILED.append(name)


def synthetic(signal, seed=0, n_clones=1500, K=3, day2_signal=True):
    rng = np.random.default_rng(seed)
    ends = [f'E{k}' for k in range(K)]
    comp = rng.dirichlet(np.ones(K) * 0.5, n_clones)
    centre = np.hstack([comp * 3.0, np.zeros((n_clones, 7))]) if signal else np.zeros((n_clones, 10))
    day, end, well, clone, X = [], [], [], [], []

    def add(c, d, e, w):
        day.append(d), end.append(e), well.append(w), clone.append(c)
        mu = centre[c] if (d != 2 or day2_signal) else np.zeros(10)
        X.append(mu + rng.normal(scale=0.6, size=10))

    for c in range(n_clones):
        for _ in range(rng.integers(1, 3)):
            add(c, 2, '', 0)
        for _ in range(rng.integers(0, 5)):
            add(c, 4, ends[rng.choice(K, p=comp[c])] if rng.uniform() < 0.5 else '', 1)
        for _ in range(rng.integers(0, 10)):
            add(c, 6, ends[rng.choice(K, p=comp[c])] if rng.uniform() < 0.85 else '', int(rng.integers(1, 3)))
    day, end, well, clone, X = map(np.asarray, (day, end, well, clone, X))
    is_end = np.isin(end, ends)
    later = (day > 2) & is_end
    tot = np.zeros((n_clones, K))
    for k, e in enumerate(ends):
        np.add.at(tot[:, k], clone[later & (end == e)], 1)
    early = (day == 2) & ~is_end
    rows = np.flatnonzero(early & (tot[clone].sum(1) >= 5))
    keys = np.array([f'{d}|{w}' for d, w in zip(day, well)])
    strata = {}
    for s in np.unique(keys[later]):
        E = np.zeros((n_clones, K))
        for k, e in enumerate(ends):
            np.add.at(E[:, k], clone[later & (keys == s) & (end == e)], 1)
        strata[s] = E[clone[rows]]
    t = dict(rows=rows, counts=tot[clone[rows]], strata_counts=strata, clone_of_row=clone[rows],
             end_cells=np.array([(end == e).sum() for e in ends], float))
    sc = np.unique(clone[rows])
    perm = rng.permutation(sc)
    dev = set(perm[:len(sc) // 2].tolist())
    dev_sel = np.isin(clone[rows], list(dev))
    return A.assemble(ends, day, end, well, clone, X, t, dev_sel, ~dev_sel)


def main():
    D = synthetic(False)
    s2 = A.step2(D)
    s3 = A.step3(D)
    worst = max(a['skill'] for a in s3['arms'].values())
    check('no signal: every arm of step 3 scores at or below zero (no leak)', worst < 0.02,
          ', '.join(f"{k} {v['skill']:.3f}" for k, v in s3['arms'].items()))
    check('no signal: step 2 scores at or below zero, with and without the day-2 state',
          max(s2['skill_without'], s2['skill_with']) < 0.02,
          f"without {s2['skill_without']:.3f}, with {s2['skill_with']:.3f}")
    D = synthetic(True)
    s2 = A.step2(D)
    s3 = A.step3(D)
    check('signal: the direct and bootstrapped fits gain skill', min(s3['arms'][a]['skill'] for a in
                                                                  ('direct5', 'direct1', 'boot')) > 0.2,
          ', '.join(f"{k} {v['skill']:.3f}" for k, v in s3['arms'].items()))
    check('day-2 state a second noisy reading of the clone: step 2 detects what it adds (assumption 1 fails)',
          s2['improvement_ci95'][0] > 0,
          f"improvement {s2['improvement']:.4f} ({s2['improvement_ci95'][0]:.4f} to {s2['improvement_ci95'][1]:.4f})")
    D = synthetic(True, day2_signal=False)
    s2 = A.step2(D)
    check('day-2 state without signal: step 2 finds no improvement of the step-2 size', not s2['it_does'],
          f"improvement {s2['improvement']:.4f} ({s2['improvement_ci95'][0]:.4f} to {s2['improvement_ci95'][1]:.4f})")
    print('\n' + ('ALL PASS' if not FAILED else f'FAILED: {FAILED}'))
    sys.exit(1 if FAILED else 0)


if __name__ == '__main__':
    main()
