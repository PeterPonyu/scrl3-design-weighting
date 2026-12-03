"""Known-answer tests of jumplib.py on small synthetic graphs (no data file).

Usage  OMP_NUM_THREADS=1 MATRIX_THREADS=1 <scrl2-paper>/env/matrix/bin/python -I -B code/test_jumplib.py
Each check prints its result; the script exits non-zero if any check fails.
"""
import os
import sys

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import dijkstra

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(1, '/home/zeyufu/Desktop/labs/active/scrl2-paper/analysis/matrix')
import jumplib as J  # noqa: E402

FAILED = []


def check(name, ok, detail=''):
    print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}")
    if not ok:
        FAILED.append(name)


def branching(n=600, seed=0, dim=6, noise=0.15):
    """Points on a Y: a stem from 0 to 1 and two branches from 1 to 2, in `dim` dimensions with noise. Returns X, the
    progress t, the branch (0 stem, 1, 2) and end labels (the last fifth of each branch)."""
    rng = np.random.default_rng(seed)
    t = rng.uniform(0, 2, n)
    br = np.where(t < 1, 0, rng.integers(1, 3, n))
    X = np.zeros((n, dim))
    X[:, 0] = np.minimum(t, 1) * 3
    up = np.clip(t - 1, 0, None) * 3
    X[br == 1, 1] = up[br == 1]
    X[br == 2, 2] = up[br == 2]
    X += rng.normal(scale=noise, size=X.shape)
    end_of = np.full(n, -1)
    end_of[(br == 1) & (t > 1.8)] = 0
    end_of[(br == 2) & (t > 1.8)] = 1
    return X, t, br, end_of


def main():
    X, t, br, end_of = branching()
    n = len(X)
    Dm = J.knn_distances(X, 10)
    A = J.sym_binary(Dm)
    K = 2

    # 1. absorption against the registered solver
    import common as C
    lab = np.where(end_of == 0, 'E0', np.where(end_of == 1, 'E1', 'x'))
    ref = C._absorb(A, lab, ['E0', 'E1'], solver='direct')
    ab = J.solve(A, end_of, K)
    ok = np.isfinite(ref).all(1)
    check('absorption = registered solver (undirected)', np.allclose(ab.raw[ok], ref[ok], atol=1e-10)
          and np.array_equal(np.isfinite(ab.raw).all(1), ok), f'max diff {np.abs(ab.raw[ok] - ref[ok]).max():.1e}')
    Wb = J.backward_weighted(A, t, 0.05)
    ref_b = C._absorb(Wb, lab, ['E0', 'E1'], solver='direct')
    ab_b = J.solve(Wb, end_of, K)
    check('absorption = registered solver (backward weight 0.05)', np.allclose(ab_b.raw[ok], ref_b[ok], atol=1e-10),
          f'max diff {np.nanmax(np.abs(ab_b.raw - ref_b)):.1e}')

    # 2. M12: the rank-one update against a re-solve without the edge, for edges inside and into the ends
    C_ = sp.triu(A, 1).tocoo()
    rng = np.random.default_rng(1)
    trans = end_of < 0
    inner = np.flatnonzero(trans[C_.row] & trans[C_.col])
    into = np.flatnonzero(trans[C_.row] ^ trans[C_.col])
    pick = np.concatenate([rng.choice(inner, 40, replace=False), rng.choice(into, 10, replace=False)])
    a = np.where(trans[C_.row[pick]], C_.row[pick], C_.col[pick])
    b = np.where(trans[C_.row[pick]], C_.col[pick], C_.row[pick])
    cells = np.flatnonzero(trans)
    res = J.m12_one_edge(ab, a, b, np.ones(len(a)), cells, cells)
    worst = 0.0
    bridges = 0
    for q, r in enumerate(res):
        F = J.flagged_matrix(n, np.array([a[q]]), np.array([b[q]]), np.array([True]))
        ab2 = J.solve(J.without(A, F), end_of, K)
        if r.get('bridge'):
            bridges += 1
            continue
        tv = J.tv_rows(ab2.raw[cells], ab.raw[cells])
        worst = max(worst, abs(tv.mean() - r['cells_mean']), abs(tv.max() - r['cells_max']))
    check('M12 rank-one update = re-solve', worst < 1e-9, f'largest error {worst:.1e} over {len(res)} edges, '
          f'{bridges} bridges')

    # 3. a planted edge from the stem to an end moves the stem: M12 and the bound of section 2.3
    stem_far = int(np.flatnonzero((br == 0) & (t < 0.05))[0])
    end_cell = int(np.flatnonzero(end_of == 0)[0])
    P = sp.csr_matrix(([1.0, 1.0], ([stem_far, end_cell], [end_cell, stem_far])), shape=(n, n))
    A2 = ((A + P) > 0).astype(float).tocsr()
    ab2 = J.solve(A2, end_of, K)
    r = J.m12_one_edge(ab2, [stem_far], [end_cell], [1.0], cells, np.flatnonzero((br == 0) & (t < 0.5)))[0]
    tv = J.tv_rows(ab2.raw[cells], ab.raw[cells])
    check('planted stem-to-end edge: M12 = re-solve', abs(tv.mean() - r['cells_mean']) < 1e-9,
          f"mean change {r['cells_mean']:.3f}, stem {r['start_mean']:.3f}, cR {r['cR']:.2f}")
    bound = np.abs(ab.raw[stem_far] - np.eye(K)[0]).sum() / 2
    check('change at every cell <= the bound |h(a)-h(b)| cR/(1+cR) of section 2.3 (adding the edge)',
          tv.max() <= bound + 1e-12, f'max {tv.max():.3f}, difference across the edge {bound:.3f}')

    # 4. detour (J5) against shortest paths with the edge removed
    S = J.support(A2)
    C2 = sp.triu(S, 1).tocoo()
    ell = J.detour(S, C2.row, C2.col)
    pick = np.concatenate([np.flatnonzero(ell >= 3), rng.choice(np.flatnonzero(ell == 2), 100, replace=False)])
    bad = 0
    for e in pick:
        i, j = C2.row[e], C2.col[e]
        F = J.flagged_matrix(n, np.array([i]), np.array([j]), np.array([True]))
        d = dijkstra(J.without(S, F), directed=False, indices=i, unweighted=True)[j]
        bad += int(min(d, 5) != ell[e])
    planted = (C2.row == min(stem_far, end_cell)) & (C2.col == max(stem_far, end_cell))
    check('detour = shortest path without the edge (capped at 5)', bad == 0,
          f'{len(pick)} edges checked, {int((ell >= 3).sum())} with detour >= 3; planted edge detour '
          f'{int(ell[planted][0])}')

    # 5. expected visits and flux against the fundamental matrix
    idx = ab.idx
    T = (sp.diags(1 / ab.d) @ A).toarray()
    Q = T[np.ix_(idx, idx)]
    N = np.linalg.inv(np.eye(len(idx)) - Q)
    start = np.flatnonzero((br == 0) & (t < 0.1) & (end_of < 0))
    s = np.zeros(len(idx))
    s[ab.pos[start]] = 1 / len(start)
    v = s @ N
    y = ab.visits(start)
    check('expected visits = s (I - Q)^-1', np.allclose(ab.d[idx] * y[idx], v, atol=1e-10),
          f'max diff {np.abs(ab.d[idx] * y[idx] - v).max():.1e}')
    Fm = J.flagged_matrix(n, np.array([0]), np.array([1]), np.array([False]))
    check('flux share 0 without flagged edges', J.m4_flux(ab, start, Fm) == 0.0)

    # 6. neighbour-list overlap against sets
    L = [set(Dm.indices[Dm.indptr[i]:Dm.indptr[i + 1]]) | {i} for i in range(n)]
    Jv = J.list_overlap(Dm, C2.row[:300], C2.col[:300])
    brute = np.array([len(L[i] & L[j]) / len(L[i] | L[j]) for i, j in zip(C2.row[:300], C2.col[:300])])
    check('neighbour-list overlap = sets', np.allclose(Jv, brute), f'max diff {np.abs(Jv - brute).max():.1e}')

    # 7. optimiser: the planted edge shortens the geodesic of the far stem cells
    Fp = J.flagged_matrix(n, np.array([stem_far]), np.array([end_cell]), np.array([True]))
    m8 = J.m8_optimiser(A2, Fp, end_of, K, start)
    check('M8: planted edge lies on the shortest paths of the start cells to end 0', m8[0]['share_start_cells'] > 0.5,
          f"share {m8[0]['share_start_cells']:.2f}, moves saved {m8[0]['mean_moves_saved']:.1f}")

    print('\n' + ('ALL PASS' if not FAILED else f'FAILED: {FAILED}'))
    sys.exit(1 if FAILED else 0)


if __name__ == '__main__':
    main()
