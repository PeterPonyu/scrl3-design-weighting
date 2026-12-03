"""Readings beside the verdict of the test of (b) (DESIGN_STUDY.md, section 4.3), computed after the run from its saved
units (results/test_b/<dataset>/<name>/units). None of them enters a rule. The test's code (code/test_b.py) left out
two numbers that section 4.3 names beside the rules: the rank score S2, and in the simulations the benchmark's response
index. Section 4.3 also planned rule 2 for a difference between GA-w and GA of 0.069 (up to 0.12 within rule 1); its
realised value is read here.
  S2          the benchmark's rank score (score_dryrun.spearman_macro, the same at c0080f9 and at the harness's later
              commits) of each estimator over a unit's scored cells against their clones' compositions, cells without
              an estimate given the floor row (truth.fill_missing), as section 2.5's M10 scores it; the mean over a
              design's units at each level; with the same estimator on the full data over the same cells beside.
              On the culture and CellTag, on every scored set of code/test_b.py.
  tv_GAw_GA   the mean over a unit's scored cells of the total variation between GA-w's and GA's shares on the same
              thinned data; the mean over a design's units.
  response    (simulations) the response index of the thinned lineage's share over the scored cells, by the formula
              of scores.response_index at c0080f9: the change of the estimator's share over the change of the share
              that follows abundance fully (scores.abundance_reference), over the cells whose reference change exceeds
              0.01; 0 for no response, 1 for a full one. Before: the estimator's own shares on the full data (GA's for
              GA-w and GA-out, which equal GA there). With one lineage thinned and each cell its own clone, the later
              signed and clone-weighted form gives the same number; the script checks that it does. The mean over the
              units at each level.
Usage  OMP_NUM_THREADS=4 <scrl2-paper>/env/matrix/bin/python -I -B code/test_b_beside.py
       (writes results/test_b/beside.json)"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import test_b as TB  # noqa: E402  (its import puts the harness's modules on the path)
import jumplib as J  # noqa: E402

OUT = os.path.join(TB.FOLDER, 'results', 'test_b', 'beside.json')


def s2_of(D, P, cells):
    import truth as T
    from score_dryrun import spearman_macro
    pos = {c: q for q, c in enumerate(D['scored'])}
    q = np.array([pos[c] for c in cells])
    counts = D['counts'][q]
    y = counts / counts.sum(1, keepdims=True)
    floor_row = D['end_cells'] / D['end_cells'].sum()
    Pf, cov = T.fill_missing(np.asarray(P)[cells], floor_row)
    return float(spearman_macro(Pf[cov], y[cov]))


def response_c0080f9(p_before, p_after, ref_after, min_ref_change=0.01):
    d_obs = np.asarray(p_after, float) - np.asarray(p_before, float)
    d_ref = np.asarray(ref_after, float) - np.asarray(p_before, float)
    keep = np.abs(d_ref) > min_ref_change
    if not keep.any():
        return np.nan
    return float(d_obs[keep].sum() / d_ref[keep].sum())


def units_of(D, dz, f):
    for g in (D['ends'] if dz == 'A' else ('LSK', 'LK')):
        for s in TB.DRAWS:
            yield g, dict(design=dz, group=g, f=f, draw=s)


def real(ds):
    units_dir = os.path.join(TB.FOLDER, 'results', 'test_b', ds, ds, 'units')
    full = dict(np.load(os.path.join(units_dir, 'full_all_1.0_0.npz')))
    out = {}
    for half, k in TB.SETS[ds]:
        D = TB.load(ds, k, expression=False, half=half)
        rec = dict(cells=int(len(D['scored'])), clones=int(len(np.unique(D['clone']))))
        for dz in (('A', 'B') if D['pop'] is not None else ('A',)):
            for f in TB.LEVELS:
                s2, s2_full, tvw = {}, {}, []
                for _, u in units_of(D, dz, f):
                    Pd = dict(np.load(os.path.join(units_dir, TB.unit_name(u) + '.npz')))
                    cells = TB.scored_of(D, u)
                    for est in [e for e in Pd if e != 'keep']:
                        s2.setdefault(est, []).append(s2_of(D, Pd[est], cells))
                        ref = full['GA'] if est in ('GA-w', 'GA-out') else full[est]
                        s2_full.setdefault(est, []).append(s2_of(D, ref, cells))
                    tvw.append(float(J.tv_rows(Pd['GA-w'][cells], Pd['GA'][cells]).mean()))
                rec[f'{dz}_{f}'] = dict(units=len(tvw), S2={e: float(np.mean(v)) for e, v in s2.items()},
                                        S2_full_data={e: float(np.mean(v)) for e, v in s2_full.items()},
                                        tv_GAw_GA=float(np.mean(tvw)))
        out[f'{half}@{k}'] = rec
        print(ds, f'{half}@{k}', json.dumps({q: v for q, v in rec.items() if q.startswith(('A_0.2', 'B_0.2'))}),
              flush=True)
    return out


def sims():
    import scores as S
    out = {}
    checked = 0
    for name in TB.SIMS:
        D = TB.load(name)
        units_dir = os.path.join(TB.FOLDER, 'results', 'test_b', 'sims', name, 'units')
        full = dict(np.load(os.path.join(units_dir, 'full_all_1.0_0.npz')))
        cells = D['scored']
        rec = {}
        for f in TB.LEVELS:
            ri, tvw = {}, []
            for g, u in units_of(D, 'A', f):
                j = D['ends'].index(g)
                Pd = dict(np.load(os.path.join(units_dir, TB.unit_name(u) + '.npz')))
                for est in [e for e in Pd if e != 'keep']:
                    before = (full['GA'] if est in ('GA-w', 'GA-out') else full[est])[cells, j]
                    after = Pd[est][cells, j]
                    ref = S.abundance_reference(before, f)
                    r = response_c0080f9(before, after, ref)
                    r_later = S.response_index(before, after, ref)
                    assert (np.isnan(r) and np.isnan(r_later)) or abs(r - r_later) < 1e-10, (name, u, est, r, r_later)
                    checked += 1
                    ri.setdefault(est, []).append(r)
                tvw.append(float(J.tv_rows(Pd['GA-w'][cells], Pd['GA'][cells]).mean()))
            rec[str(f)] = dict(units=len(tvw), response_index={e: float(np.nanmean(v)) for e, v in ri.items()},
                               tv_GAw_GA=float(np.mean(tvw)))
        out[name] = rec
        print(name, json.dumps(rec['0.2']), flush=True)
    return out, checked


def main():
    import subprocess
    commit = subprocess.run(['git', '-C', TB.BENCH, 'rev-parse', '--short', 'HEAD'], capture_output=True,
                            text=True).stdout.strip()
    res = dict(note='computed after the run from its saved units; no reading here enters a rule (section 4.3)',
               harness_commit=commit, larry=real('larry'), celltag=real('celltag'))
    res['sims'], res['response_index_checks'] = sims()
    with open(OUT, 'w') as fh:
        json.dump(res, fh, indent=1)
    print('written', OUT, '; response-index forms checked equal on', res['response_index_checks'], 'units x estimators')
    return 0


if __name__ == '__main__':
    sys.exit(main())
