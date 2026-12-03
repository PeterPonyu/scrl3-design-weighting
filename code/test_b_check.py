"""Known-answer checks of test_b.py on synthetic data only (no data file; the culture, CellTag and the registered
simulations are not touched, since the test of (b) is held).

1. With all weights 1, the weighted pipeline reproduces the registered pipeline's principal components (counts kind
   and simulation kind) and the registered graph.
2. Gene selection and components by replication equal weighted moments (simulation kind: the weighted covariance).
3. The cut of a weighted neighbour list: its summed weight reaches 14, and without its last cell it does not.
4. CR-CK by the shared solver equals CellRank's fate probabilities for its connectivity kernel.
5. A smoke run of design A on the code-check simulation (M100_K3_s200_r90, outside the registered sets): five units,
   the analysis end to end, and the direction of GA-w against GA.
6. Rule 2's skill on synthetic clones of one to four scored cells equals the benchmark's per-clone skill
   (score_dryrun.clone_skill), and differs from the earlier weighting of clones by their cells.
7. The interval over clones and draws equals the interval over clones when the three draws are identical, and is wider
   when they differ.
8. Rule 2's verdict, and the kind of a failure ('loss shown' or 'no decision'), on six cases.

Usage  OMP_NUM_THREADS=1 MATRIX_THREADS=1 <scrl2-paper>/env/matrix/bin/python -I -B code/test_b_check.py
"""
import os
import shutil
import sys

import numpy as np
import scipy.sparse as sp

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import jumplib as J  # noqa: E402
import test_b as TB  # noqa: E402

FAILED = []


def check(name, ok, detail=''):
    print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}")
    if not ok:
        FAILED.append(name)


def subspace_gap(A, B):
    """Largest principal angle (sine) between the column spaces of A and B."""
    qa, _ = np.linalg.qr(A)
    qb, _ = np.linalg.qr(B)
    s = np.linalg.svd(qa.T @ qb, compute_uv=False)
    return float(np.sqrt(max(0.0, 1 - s.min() ** 2)))


def main():
    import common as C
    rng = np.random.default_rng(0)

    # 1a. counts kind, weights 1: the registered pipeline's PCs and graph
    n, g = 900, 2600
    lam = rng.gamma(0.3, 1.0, size=(1, g)) * (1 + 3 * (rng.uniform(size=(n, 1)) > 0.5) * (rng.uniform(size=(1, g)) > 0.9))
    X = sp.csr_matrix(rng.poisson(lam).astype(np.float32))
    labels = np.where(rng.uniform(size=n) < 0.1, 'start', 'x')
    pipe = C.shared_pipeline(X, labels, 'start', 'normalised', need_umap=False)
    D = dict(kind='normalised', X=X)
    keep = np.arange(n)
    pcs = TB.pcs_weighted(D, keep, np.ones(n, int))
    check('weights 1 reproduce the registered PCs (counts)', np.allclose(np.abs(pcs), np.abs(pipe['pcs']), atol=1e-4),
          f"max diff {np.abs(np.abs(pcs) - np.abs(pipe['pcs'])).max():.1e}")
    Dm, _ = TB.neighbours(pcs)
    A_reg = J.sym_binary(pipe['adata'].obsp['distances'])
    A_w = TB.weighted_lists(Dm, np.ones(n, int))
    check('weights 1 reproduce the registered graph', (A_reg != A_w).nnz == 0, f'{(A_reg != A_w).nnz} differing entries')

    # 1b and 2. simulation kind: weights 1 = registered; replication = weighted covariance
    import wf_generate as G
    z = G.generate(TB.CHECK)
    Dsim = dict(kind='sim', X=z['X'])
    keep = np.arange(len(z['X']))
    pipe_s = C.shared_pipeline(z['X'], z['labels'], 'start', 'sim', need_umap=False)
    p1 = TB.pcs_weighted(Dsim, keep, np.ones(len(keep), int))
    check('weights 1 reproduce the registered PCs (simulation)', np.allclose(np.abs(p1), np.abs(pipe_s['pcs']),
                                                                             atol=1e-6))
    m = np.where(rng.uniform(size=len(keep)) < 0.3, 5, 1)
    pw = TB.pcs_weighted(Dsim, keep, m)
    Xd = np.asarray(z['X'], np.float64)
    mu = (m[:, None] * Xd).sum(0) / m.sum()
    cov = ((Xd - mu).T * m) @ (Xd - mu) / m.sum()
    w, V = np.linalg.eigh(cov)
    V = V[:, ::-1][:, :10]
    gap = subspace_gap((Xd - mu) @ V, pw[:, :10])
    check('replication = weighted covariance (first 10 components)', gap < 1e-6, f'largest sine {gap:.1e}')

    # 3. the cut of weighted lists
    Dm_s, _ = TB.neighbours(pipe_s['pcs'])
    W = TB.weighted_lists(Dm_s, m)
    bad = 0
    Dm_s = Dm_s.tocsr()
    for i in rng.choice(len(keep), 300, replace=False):
        js = Dm_s.indices[Dm_s.indptr[i]:Dm_s.indptr[i + 1]]
        ds = Dm_s.data[Dm_s.indptr[i]:Dm_s.indptr[i + 1]]
        o = np.argsort(ds, kind='stable')
        js = js[o][ds[o] > 0]
        cum = np.cumsum(m[js])
        r = int(np.searchsorted(cum, 14)) + 1
        own = js[:r]
        bad += int(not (cum[min(r, len(cum)) - 1] >= 14 or r >= len(js)) or (r > 1 and cum[r - 2] >= 14))
        bad += int(not np.all(np.asarray(W[i, own].todense()).ravel() == m[own]))
    check('weighted lists are cut where the summed weight reaches 14, and moves follow the weights', bad == 0,
          f'{bad} rows wrong of 300')

    # 4. CR-CK by the shared solver against CellRank
    import anndata as ad
    import cellrank as cr
    from cellrank.estimators import GPCCA
    sub = np.arange(1500)
    Dm4, conn4 = TB.neighbours(pipe_s['pcs'][sub])
    lab4 = z['labels'][sub]
    ends = sorted(set(lab4) - {'start', 'mid'})
    end_of = np.array([ends.index(s) if s in ends else -1 for s in lab4])
    H = J.solve(TB.ck_transition(Dm4, conn4), end_of, len(ends)).H
    a = ad.AnnData(np.zeros((len(sub), 1), np.float32))
    a.obs_names = [f'c{i}' for i in range(len(sub))]
    a.obsp['connectivities'] = conn4
    a.obsp['distances'] = Dm4
    k = cr.kernels.ConnectivityKernel(a).compute_transition_matrix()
    est = GPCCA(k)
    nm = np.asarray(a.obs_names)
    est.set_terminal_states({e: list(nm[lab4 == e]) for e in ends})
    est.compute_fate_probabilities(solver='direct', use_petsc=False, show_progress_bar=False)
    F = np.asarray(est.fate_probabilities[ends].X)
    ok = np.isfinite(H).all(1)
    check('CR-CK by the shared solver = CellRank', np.allclose(H[ok], F[ok], atol=1e-8),
          f'max diff {np.abs(H[ok] - F[ok]).max():.1e}')

    # 4b. design B's second precondition on synthetic clones: a label that carries fate is detected, a random one not
    nc = 400
    clone = np.repeat(np.arange(nc), 2)
    Xs = rng.normal(size=(2 * nc, 5))
    for kind in ('label carries fate', 'label random'):
        popc = rng.integers(0, 2, nc)
        if kind == 'label carries fate':
            p1 = np.where(popc == 1, 0.85, 0.15)
        else:
            p1 = 1 / (1 + np.exp(-2 * Xs[::2, 0]))
        cnt = np.stack([rng.binomial(20, 1 - p1), np.zeros(nc)], 1)
        cnt[:, 1] = 20 - cnt[:, 0]
        cnt = np.repeat(cnt, 2, 0)
        Ds = dict(scored=np.arange(2 * nc), clone=clone, counts=cnt, strata={'s': cnt}, end_cells=np.array([1.0, 1.0]),
                  pop=np.repeat(np.where(popc == 1, 'LSK', 'LK'), 2), n=2 * nc, K=2)
        r = TB.precondition_b2(Ds, Xs, reps=500)
        want = kind == 'label carries fate'
        check(f'precondition B2 on synthetic clones ({kind})', r['label_adds'] == want,
              f"difference {r['difference']:.3f} ({r['ci95'][0]:.3f} to {r['ci95'][1]:.3f})")

    # 5. smoke run on the code-check simulation
    Dc = TB.load(TB.CHECK)
    out = os.path.join(TB.FOLDER, 'results', 'test_b', 'check', 'smoke')
    shutil.rmtree(out, ignore_errors=True)
    os.makedirs(os.path.join(out, 'units'))
    units = [dict(design='full', group='all', f=1.0, draw=0)] + \
        [dict(design=d, group='F0', f=f, draw=0) for d in ('A', 'UA') for f in (0.5, 0.2)]
    for u in units:
        P, keep_mask = TB.run_unit(Dc, u)
        np.savez_compressed(os.path.join(out, 'units', TB.unit_name(u) + '.npz'), keep=keep_mask, **P)
    res = TB.analyse(Dc, os.path.join(out, 'units'), dict(rule2_margin=0.01, rule2_upper=0.02))
    r = res['A_0.2']
    finite = all(np.isfinite(v) for v in r['delta'].values())
    check('smoke run: the analysis runs and every change is finite', finite,
          f"Delta {', '.join(f'{k} {v:.4f}' for k, v in r['delta'].items())}")
    check('smoke run: GA-w changes less than GA under lineage thinning (direction)',
          r['delta']['GA-w'] < r['delta']['GA'], f"e(GA-w) {r['e']['GA-w']['e']:.2f}, guard {r['guard']}")

    # 6. rule 2's skill is the benchmark's: means within clone first (clones of one to four scored cells), then
    # 1 - method / floor, as score_dryrun.clone_skill computes it; the earlier weighting of clones by their cells differs
    import score_dryrun as SD
    K6, nc6 = 3, 120
    sizes = rng.integers(1, 5, nc6)
    clone6 = np.repeat(np.arange(nc6), sizes)
    ns = len(clone6)
    comp = rng.dirichlet(np.ones(K6), nc6)
    cnt6 = np.array([rng.multinomial(int(rng.integers(2, 12)), comp[c]) for c in clone6], float)
    n6 = ns + 3 * 50
    lab6 = np.array(['x'] * ns + [f'E{k}' for k in range(K6) for _ in range(50)])
    D6 = dict(kind='normalised', ends=[f'E{k}' for k in range(K6)], K=K6, scored=np.arange(ns), clone=clone6,
              counts=cnt6, strata={'d|w': cnt6}, end_cells=np.full(K6, 50.0), pop=None, labels=lab6, n=n6)
    out6 = os.path.join(TB.FOLDER, 'results', 'test_b', 'check', 'rule2_skill')
    shutil.rmtree(out6, ignore_errors=True)
    os.makedirs(out6)
    shares = {e: np.vstack([rng.dirichlet(np.ones(K6), ns), np.eye(K6)[np.repeat(np.arange(K6), 50)]])
              for e in ('GA', 'GA-w')}
    full6 = np.vstack([rng.dirichlet(np.ones(K6), ns), np.eye(K6)[np.repeat(np.arange(K6), 50)]])
    np.savez_compressed(os.path.join(out6, 'full_all_1.0_0.npz'), GA=full6)
    np.savez_compressed(os.path.join(out6, 'A_E0_0.2_0.npz'), **shares)
    np.savez_compressed(os.path.join(out6, 'UA_E0_0.2_0.npz'), GA=shares['GA'])
    r6 = TB.analyse(D6, out6, dict(rule2_margin=0.01, rule2_upper=0.02))['A_0.2']
    want, cell_w = {}, {}
    for e in ('GA', 'GA-w'):
        sm, sf, cl = TB.per_clone_brier(D6, shares[e], D6['scored'])
        want[e] = SD.clone_skill(sm, sf, cl)
        cell_w[e] = 1 - sm.sum() / sf.sum()
    gap = max(abs(r6['skill'][e] - want[e]) for e in want)
    check("rule 2's skill = the benchmark's per-clone skill (score_dryrun.clone_skill)", gap < 1e-12,
          f"GA {r6['skill']['GA']:.5f} vs {want['GA']:.5f}; loss {r6['rule2']['loss']:.5f} vs "
          f"{want['GA'] - want['GA-w']:.5f}; weighting clones by cells would give GA {cell_w['GA']:.5f}")
    check('the check discriminates: weighting clones by their cells gives another skill',
          abs(cell_w['GA'] - want['GA']) > 1e-4, f"{abs(cell_w['GA'] - want['GA']):.5f}")

    # 7. the interval over clones and draws: three draws of one lineage. Identical draws: it equals the interval over
    # clones exactly. Draws whose GA-w leans to a different end each time: it is wider.
    widths = {}
    for case in ('identical draws', 'draws that differ'):
        out7 = os.path.join(TB.FOLDER, 'results', 'test_b', 'check', 'interval_' + case.split()[0])
        shutil.rmtree(out7, ignore_errors=True)
        os.makedirs(out7)
        np.savez_compressed(os.path.join(out7, 'full_all_1.0_0.npz'), GA=full6)
        for s in TB.DRAWS:
            lean = np.eye(K6)[(s if case == 'draws that differ' else 0) % K6]
            gaw = 0.7 * shares['GA'] + 0.3 * lean
            np.savez_compressed(os.path.join(out7, f'A_E0_0.2_{s}.npz'), GA=shares['GA'], **{'GA-w': gaw})
            np.savez_compressed(os.path.join(out7, f'UA_E0_0.2_{s}.npz'), GA=shares['GA'])
        r7 = TB.analyse(D6, out7, dict(rule2_margin=0.01, rule2_upper=0.02, interval='clones_and_draws'))['A_0.2']
        c1, c2 = r7['rule2']['ci95']['clones'], r7['rule2']['ci95']['clones_and_draws']
        widths[case] = (c1[1] - c1[0], c2[1] - c2[0], max(abs(c1[0] - c2[0]), abs(c1[1] - c2[1])))
    w_same, w_diff = widths['identical draws'], widths['draws that differ']
    check('interval over clones and draws: identical draws give the interval over clones',
          w_same[2] < 1e-12, f'largest difference of limits {w_same[2]:.1e}')
    check('interval over clones and draws: draws that differ widen it', w_diff[1] > 1.5 * w_diff[0],
          f'width over clones {w_diff[0]:.4f}, over clones and draws {w_diff[1]:.4f}')

    # 8. rule 2's verdict and the kind of a failure (loss, lower and upper limit; margins 0.01 and 0.02)
    mg = dict(rule2_margin=0.01, rule2_upper=0.02)
    cases = [((0.005, -0.003, 0.015), (True, None)), ((0.009, 0.001, 0.019), (True, None)),
             ((0.012, 0.004, 0.020), (False, 'loss shown')), ((0.012, -0.002, 0.026), (False, 'no decision')),
             ((0.004, -0.010, 0.021), (False, 'no decision')), ((-0.010, -0.030, 0.021), (False, 'no decision'))]
    bad8 = [c for c, want in cases if TB.rule2_verdict(*c, mg) != want]
    check("rule 2's verdict and the kind of its failure on six cases", not bad8, f'wrong: {bad8}')
    print('\n' + ('ALL PASS' if not FAILED else f'FAILED: {FAILED}'))
    sys.exit(1 if FAILED else 0)


if __name__ == '__main__':
    main()
