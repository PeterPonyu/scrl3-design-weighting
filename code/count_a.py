"""Step 1 of candidate (a): the count (DESIGN_STUDY.md, section 3.1, "The count, as it is read").

Reads the culture's cell metadata and clone labels through the benchmark's truth module (read only), and the
registered split of the clones. No expression is read and nothing is fitted.

Usage  <scrl2-paper>/env/matrix/bin/python -I -B code/count_a.py
Writes results/count_a/count_a.json and count_a.md in this folder.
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

SPLIT = os.path.join(BENCH, 'results', 'matrix', 'splits', 'larry_clones.json')
RATIO_STOP = 0.2


def harness_commit():
    return subprocess.run(['git', '-C', BENCH, 'rev-parse', '--short', 'HEAD'], capture_output=True,
                          text=True).stdout.strip()


def main():
    man = T.manifest('larry')
    ends = list(man['ends'])
    o = T.read_obs('larry')
    clone, split_labels = T.cohort_clones(o['clone'], o['cohort'])
    day = o['day']
    is_end = np.isin(o['end'], ends)
    has = clone >= 0
    top = int(clone.max()) + 1

    def per_clone(mask):
        return np.bincount(clone[mask & has], minlength=top)

    end4 = per_clone((day == 4) & is_end)
    end6 = per_clone((day == 6) & is_end)
    und4 = per_clone((day == 4) & ~is_end)
    und6 = per_clone((day == 6) & ~is_end)
    all4 = end4 + und4
    later_end = end4 + end6

    t = T.load('larry')
    scored_rows = t['rows']
    with open(SPLIT) as fh:
        sp = json.load(fh)
    dev, held = set(int(c) for c in sp['development']), set(int(c) for c in sp['heldout'])
    # halves are defined on the original clone labels; a label split by starting population stays in its half
    orig_scored = o['clone'][scored_rows]
    scored_clone = clone[scored_rows]
    dev_rows = scored_rows[np.isin(orig_scored, list(dev))]
    held_rows = scored_rows[np.isin(orig_scored, list(held))]
    dev_clones = np.unique(clone[dev_rows])
    held_clones = np.unique(clone[held_rows])
    scored_clones = np.unique(scored_clone)

    early = (day == 2) & ~is_end & has
    group = np.full(len(day), 'none', dtype=object)
    group[np.isin(clone, dev_clones) & has] = 'development'
    group[np.isin(clone, held_clones) & has] = 'other half'

    def band(n):
        return np.where(n == 0, '0', np.where(n < 5, '1-4', '>=5'))

    cl = np.clip(clone, 0, None)
    table1 = {}
    for g in ('development', 'other half', 'none'):
        sel = early & (group == g)
        rows = {}
        for d4 in (True, False):
            for b in ('0', '1-4', '>=5'):
                m = sel & ((all4[cl] > 0) == d4) & (band(later_end[cl]) == b)
                rows[f"day4={'yes' if d4 else 'no'}, later end-state {b}"] = dict(
                    early_cells=int(m.sum()), clones=int(len(np.unique(clone[m]))))
        table1[g] = rows

    def table2(cls):
        cls = np.asarray(cls, int)
        e4, e6, u4, u6 = int(end4[cls].sum()), int(end6[cls].sum()), int(und4[cls].sum()), int(und6[cls].sum())
        e_d = e4 + e6
        return dict(clones=int(len(cls)), end_state_day4=e4, end_state_day6=e6, E_D=e_d, U_4=u4,
                    undifferentiated_day6=u6, ratio_U4_over_ED=(u4 / e_d) if e_d else None,
                    literal_form_cells_day4=e4 + u4,
                    literal_form_over_ED=((e4 + u4) / e_d) if e_d else None,
                    clones_with_day4_cells=int((all4[cls] > 0).sum()))

    t2_dev = table2(dev_clones)
    t2_held = table2(held_clones)

    # early cells to which only the bootstrapped fit can give a target: clone has day-4 cells, no later end-state
    only_boot = early & (all4[cl] > 0) & (later_end[cl] == 0)
    only_boot_by_group = {g: dict(early_cells=int((only_boot & (group == g)).sum()),
                                  clones=int(len(np.unique(clone[only_boot & (group == g)]))))
                          for g in ('development', 'other half', 'none')}

    # training rows of the day-4 regression: undifferentiated day-4 cells whose clone has >= 5 day-6 end-state cells
    d4rows = (day == 4) & ~is_end & has & (end6[cl] >= 5)
    d4_by_group = {g: dict(cells=int((d4rows & (group == g)).sum()),
                           clones=int(len(np.unique(clone[d4rows & (group == g)]))))
                   for g in ('development', 'other half', 'none')}

    ratio = t2_dev['ratio_U4_over_ED']
    verdict = 'stop' if ratio is None or ratio < RATIO_STOP else 'continue to step 2'
    res = dict(
        what='count of candidate (a), DESIGN_STUDY.md section 3.1',
        harness_commit=harness_commit(), inputs=os.path.join(T.inputs_dir('larry'), 'obs.csv'),
        split=SPLIT, clones_split_by_starting_population=int(split_labels),
        scored_set=dict(cells=int(len(scored_rows)), clones=int(len(scored_clones)),
                        development_cells=int(len(dev_rows)), development_clones=int(len(dev_clones)),
                        other_half_cells=int(len(held_rows)), other_half_clones=int(len(held_clones))),
        table1_early_cells=table1, table2_development=t2_dev, table2_other_half=t2_held,
        early_cells_only_bootstrapped_target=only_boot_by_group,
        day4_regression_training_rows=d4_by_group,
        decision=dict(ratio=ratio, threshold=RATIO_STOP, verdict=verdict))
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, 'count_a.json'), 'w') as fh:
        json.dump(res, fh, indent=1)

    L = [f"# Count of candidate (a) (harness commit {res['harness_commit']})", '',
         f"Scored set: {res['scored_set']['cells']} cells in {res['scored_set']['clones']} clones; development half "
         f"{res['scored_set']['development_cells']} cells in {res['scored_set']['development_clones']} clones; other "
         f"half {res['scored_set']['other_half_cells']} in {res['scored_set']['other_half_clones']}.", '',
         '## Table 1: early cells (day 2, outside the end clusters), by the clone\'s group', '',
         '| Clone has day-4 cells | Later end-state cells | Development: cells (clones) | Other half | Neither half |',
         '|---|---|---|---|---|']
    for key in table1['development']:
        d4, b = key.split(', later end-state ')
        cells = [f"{table1[g][key]['early_cells']} ({table1[g][key]['clones']})"
                 for g in ('development', 'other half', 'none')]
        L.append(f"| {d4.split('=')[1]} | {b} | " + ' | '.join(cells) + ' |')
    L += ['', '## Table 2: clones with a scored early cell', '',
          '| | Development | Other half |', '|---|---|---|']
    for k in ('clones', 'clones_with_day4_cells', 'end_state_day4', 'end_state_day6', 'E_D', 'U_4',
              'undifferentiated_day6', 'ratio_U4_over_ED', 'literal_form_cells_day4', 'literal_form_over_ED'):
        a, b = t2_dev[k], t2_held[k]
        f = (lambda v: f'{v:.3f}') if 'ratio' in k or 'over' in k else (lambda v: f'{v}')
        L.append(f'| {k} | {f(a)} | {f(b)} |')
    L += ['', f"Early cells that only the bootstrapped fit can target: {only_boot_by_group}",
          f"Training rows of the day-4 regression: {d4_by_group}", '',
          f"**Decision:** U_4 / E_D on the development half = {ratio:.3f} (stop below {RATIO_STOP}): {verdict}."]
    with open(os.path.join(OUT, 'count_a.md'), 'w') as fh:
        fh.write('\n'.join(L) + '\n')
    print('\n'.join(L))


if __name__ == '__main__':
    main()
