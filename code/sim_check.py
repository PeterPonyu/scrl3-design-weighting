"""The check of section 2.5 on the simulations: the measures find no jumps where none exist, and find planted ones.

The criteria were fixed before this script was first run (DESIGN_STUDY.md, section 2.5, "Check on the simulations").

Null datasets: the registered Wright-Fisher development simulations M100_K3 at s = 0, 1 and 2 (seed 0) and the route
simulation c1 (seed 0), through the registered pipeline for simulations (15 neighbours on 50 PCs, DPT). tau is the
noise scale of section 2.5 on each dataset (ten subsamples of 90%).
- N1: no single edge, removed alone (M12), changes the scored cells' shares by more than tau on average.
- N2: removing every edge with a detour of 5 or more (if there is none, of 3 or more) moves the shares by less than
  tau (M7).
- N3: at most 0.1% of the edges have a detour of 5 or more.
Reported beside: the edges that join cells more than 0.25 apart in true progress (expected none), and the share of
edges that join different true fates, with the precision and recall of the flags against them.

Planted: on M100_K3_s200_r0 and M100_K3_s000_r0, two edges are added to the registered graph: e1 from the start cell
of lowest true progress to the end cell of F0 with the highest; e2 from the start cell of second-lowest progress to
the cell outside the end clusters nearest t = 0.7 (on s = 2, among those with x_0 > 0.9).
- P1: both planted edges have a detour of 5 or more.
- P2: e1, removed alone, changes the scored cells' shares by more than tau on average (e2 is reported).
- P3: removing every edge with a detour of 5 or more brings the shares back to within tau of the null solution.
- P4: M12's change for each planted edge equals a re-solve without it (to 1e-9).

Usage  OMP_NUM_THREADS=1 MATRIX_THREADS=1 <scrl2-paper>/env/matrix/bin/python -I -B code/sim_check.py
"""
import json
import os
import sys
import time

import numpy as np
import scipy.sparse as sp

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import jumplib as J  # noqa: E402
import measure_jumps as MJ  # noqa: E402

OUT = os.path.join(os.path.dirname(HERE), 'results', 'jumps', 'sim_check')
NULLS = ('wf:M100_K3_s000_r0', 'wf:M100_K3_s100_r0', 'wf:M100_K3_s200_r0', 'route:route_c1_r0')
PLANTED = ('wf:M100_K3_s200_r0', 'wf:M100_K3_s000_r0')


def m12_all(D, A, ab, fl):
    sel = np.flatnonzero(fl['J5_3'])
    st = np.zeros(D['n'], bool)
    st[D['start']] = True
    se = np.flatnonzero((st[fl['rows']] & (D['end_of'][fl['cols']] >= 0)) |
                        (st[fl['cols']] & (D['end_of'][fl['rows']] >= 0)))
    sel = np.union1d(sel, se)
    r_, c_ = fl['rows'][sel], fl['cols'][sel]
    a = np.where(D['end_of'][r_] < 0, r_, c_)
    b = np.where(D['end_of'][r_] < 0, c_, r_)
    return J.m12_one_edge(ab, a, b, np.ones(len(a)), D['scored'], D['start']), sel


def null_check(ds, tau_draws=10):
    t0 = time.time()
    D = MJ.load(ds)
    th = MJ.part_thresholds(D, tau_draws)
    tau = th['tau_undirected']
    A = MJ.build(D, 'baseline')
    fs, fl, _ = MJ.flag_summary(D, A)
    ab = J.solve(A, D['end_of'], D['K'])
    res, sel = m12_all(D, A, ab, fl)
    ok = [r for r in res if 'cells_mean' in r]
    largest = max((r['cells_mean'] for r in ok), default=0.0)
    key = 'J5' if fl['J5'].any() else 'J5_3'
    Fm = J.flagged_matrix(D['n'], fl['rows'], fl['cols'], fl[key])
    m7 = J.m7_shift(ab.H, J.solve(J.without(A, Fm), D['end_of'], D['K']).H, D['scored'])['mean'] \
        if fl[key].any() else 0.0
    share5 = float(fl['J5'].mean())
    out = dict(dataset=ds, tau=tau, tau_cell=th['tau_cell_undirected'], edges=int(len(fl['rows'])),
               detour_counts=fs['detour_counts'], M12_edges=len(res), M12_largest_cells_mean=largest,
               M12_largest=sorted(ok, key=lambda r: -r['cells_mean'])[:5], removed_set=key, M7_removing=m7,
               share_detour5=share5, M2=fs['M2'], M3=fs['M3'],
               N1=bool(largest <= tau), N2=bool(m7 < tau), N3=bool(share5 <= 0.001), seconds=round(time.time() - t0))
    if 't_true' in D:
        t = D['t_true']
        out['edges_progress_over_0.25'] = int((np.abs(t[fl['rows']] - t[fl['cols']]) > 0.25).sum())
        out['largest_progress_gap_on_an_edge'] = float(np.abs(t[fl['rows']] - t[fl['cols']]).max())
    return out, D, A, ab, tau


def planted_check(ds, D, A, ab0, tau):
    t, x, lab = D['t_true'], D['x_true'], D['labels']
    start = D['start'][np.argsort(t[D['start']])]
    e1 = (int(start[0]), int(np.flatnonzero(D['end_of'] == 0)[np.argmax(t[D['end_of'] == 0])]))
    cand = np.flatnonzero((D['end_of'] < 0) & (lab != 'start'))
    if 's200' in ds:
        cand = cand[x[cand, 0] > 0.9]
    e2 = (int(start[1]), int(cand[np.argmin(np.abs(t[cand] - 0.7))]))
    n = D['n']
    P = sp.csr_matrix((np.ones(4), ([e1[0], e1[1], e2[0], e2[1]], [e1[1], e1[0], e2[1], e2[0]])), shape=(n, n))
    A2 = ((A + P) > 0).astype(float).tocsr()
    fs, fl, _ = MJ.flag_summary(D, A2)
    ab = J.solve(A2, D['end_of'], D['K'])
    out = dict(dataset=ds, planted={'e1': e1, 'e2': e2}, tau=tau,
               progress_gap={'e1': float(abs(t[e1[0]] - t[e1[1]])), 'e2': float(abs(t[e2[0]] - t[e2[1]]))})
    det = {}
    for nm, (i, j) in (('e1', e1), ('e2', e2)):
        r, c = min(i, j), max(i, j)
        m = np.flatnonzero((fl['rows'] == r) & (fl['cols'] == c))
        det[nm] = int(fl['detour'][m[0]])
    out['detour'] = det
    m12 = {}
    for nm, (i, j) in (('e1', e1), ('e2', e2)):
        a, b = (i, j) if D['end_of'][i] < 0 else (j, i)
        r = J.m12_one_edge(ab, [a], [b], [1.0], D['scored'], D['start'])[0]
        F1 = J.flagged_matrix(n, np.array([a]), np.array([b]), np.array([True]))
        H_wo = J.solve(J.without(A2, F1), D['end_of'], D['K']).raw
        direct = J.tv_rows(H_wo[D['scored']], ab.raw[D['scored']]).mean()
        m12[nm] = dict(cells_mean=r.get('cells_mean'), start_mean=r.get('start_mean'), cR=r['cR'],
                       resolve_error=float(abs(direct - r['cells_mean'])))
    out['M12'] = m12
    F5 = J.flagged_matrix(n, fl['rows'], fl['cols'], fl['J5'])
    H_pruned = J.solve(J.without(A2, F5), D['end_of'], D['K']).H
    out['M7_planted_vs_null'] = J.m7_shift(ab0.H, ab.H, D['scored'])['mean']
    out['M7_pruned_vs_null'] = J.m7_shift(ab0.H, H_pruned, D['scored'])['mean']
    out['edges_detour5'] = int(fl['J5'].sum())
    out['P1'] = bool(det['e1'] >= 5 and det['e2'] >= 5)
    out['P2'] = bool(m12['e1']['cells_mean'] > tau)
    out['P3'] = bool(out['M7_pruned_vs_null'] < tau)
    out['P4'] = bool(max(m['resolve_error'] for m in m12.values()) < 1e-9)
    return out


def main():
    os.makedirs(OUT, exist_ok=True)
    rec = dict(null=[], planted=[], started=time.strftime('%Y-%m-%d %H:%M:%S'))
    keep = {}
    for ds in NULLS:
        r, D, A, ab, tau = null_check(ds)
        rec['null'].append(r)
        keep[ds] = (D, A, ab, tau)
        print(f"{ds}: tau {r['tau']:.4f}; largest M12 {r['M12_largest_cells_mean']:.4f}; M7 removing "
              f"{r['removed_set']} {r['M7_removing']:.4f}; detour>=5 share {r['share_detour5']:.5f}; "
              f"N1 {r['N1']} N2 {r['N2']} N3 {r['N3']}; {r['seconds']} s", flush=True)
    for ds in PLANTED:
        D, A, ab, tau = keep[ds]
        r = planted_check(ds, D, A, ab, tau)
        rec['planted'].append(r)
        print(f"{ds} planted: detours {r['detour']}; M12 e1 {r['M12']['e1']['cells_mean']:.4f} "
              f"(start {r['M12']['e1']['start_mean']:.4f}), e2 {r['M12']['e2']['cells_mean']:.4f}; M7 planted vs null "
              f"{r['M7_planted_vs_null']:.4f}, pruned vs null {r['M7_pruned_vs_null']:.4f}; "
              f"P1 {r['P1']} P2 {r['P2']} P3 {r['P3']} P4 {r['P4']}", flush=True)
    rec['all_pass'] = all(r['N1'] and r['N2'] and r['N3'] for r in rec['null']) and \
        all(r['P1'] and r['P2'] and r['P3'] and r['P4'] for r in rec['planted'])
    with open(os.path.join(OUT, 'sim_check.json'), 'w') as fh:
        json.dump(MJ.jsonable(rec), fh, indent=1)
    print('ALL PASS' if rec['all_pass'] else 'NOT ALL PASS')


if __name__ == '__main__':
    main()
