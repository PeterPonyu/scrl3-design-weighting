"""Weighted Waddington-OT wrapper (bench-wot): scales source/target measures dx, dy, q, duality gap, and local PCA."""
import logging
import os
import shutil
import sys
import time

BENCH_STAGEB_IN = '../external-envs/benchmark/stageb/include'
if os.path.isdir(BENCH_STAGEB_IN):
    sys.path.insert(0, BENCH_STAGEB_IN)
else:
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..', 'scrl2-paper', 'benchmark', 'stageb', 'include')))

import shared as S  # noqa: E402
import anndata  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import scipy.sparse  # noqa: E402
import sklearn.decomposition  # noqa: E402
import sklearn.metrics.pairwise  # noqa: E402
import wot  # noqa: E402


def _weighted_median(mat, wmat):
    """Exact weighted median of mat with nonnegative entry weights wmat (matches np.median when w==1)."""
    flat = np.asarray(mat, dtype=np.float64).ravel()
    w = np.asarray(wmat, dtype=np.float64).ravel()
    order = np.argsort(flat, kind='mergesort')
    sf = flat[order]
    sw = w[order]
    cw = np.cumsum(sw)
    tot = cw[-1]
    if tot <= 0:
        return float(np.median(flat))
    i_hi = int(np.searchsorted(cw, 0.5 * tot, side='right'))
    i_lo = int(np.searchsorted(cw, 0.5 * tot, side='left'))
    if i_hi >= len(sf):
        return float(sf[-1])
    if cw[i_lo] > 0.5 * tot:
        return float(sf[i_lo])
    return 0.5 * (float(sf[i_lo]) + float(sf[i_hi]))


def _weighted_compute_pca(m1, m2, n_components, w1, w2):
    """Weighted PCA matching exact replication of cells (m_k copies)."""
    x1 = m1 if not scipy.sparse.isspmatrix(m1) else m1.toarray()
    x2 = m2 if not scipy.sparse.isspmatrix(m2) else m2.toarray()
    x = np.vstack([x1, x2]).astype(np.float64)
    w = np.concatenate([w1, w2]).astype(np.float64)
    mean_shift = np.average(x, axis=0, weights=w)
    xc = (x - mean_shift) * np.sqrt(w)[:, None]
    n_components = min(n_components, xc.shape[0])
    pca = sklearn.decomposition.PCA(n_components=n_components, random_state=58951)
    pca.fit(xc.T)
    comp = pca.components_.T / np.sqrt(w)[:, None]
    m1_len = x1.shape[0]
    return comp[:m1_len], comp[m1_len:m1_len + x2.shape[0]], pca, mean_shift


def _weighted_primal(C, K, R, dx, dy, p, q, a, b, epsilon, lambda1, lambda2):
    F1 = lambda x, y: wot.ot.fdiv(lambda1, x, p, y)
    F2 = lambda x, y: wot.ot.fdiv(lambda2, x, q, y)
    wij = dx[:, None] * dy[None, :]
    with np.errstate(divide='ignore'):
        return (F1(np.dot(R, dy), dx) + F2(np.dot(R.T, dx), dy)
                + np.sum(wij * (epsilon * (R * np.nan_to_num(np.log(R)) - R + K) + R * C)))


def _weighted_dual(C, K, R, dx, dy, p, q, a, b, epsilon, lambda1, lambda2):
    F1c = lambda u, v: wot.ot.fdivstar(lambda1, u, p, v)
    F2c = lambda u, v: wot.ot.fdivstar(lambda2, u, q, v)
    wij = dx[:, None] * dy[None, :]
    return (-F1c(-epsilon * np.log(a), dx) - F2c(-epsilon * np.log(b), dy)
            - epsilon * np.sum(wij * (R - K)))


def _weighted_duality_gap_solver(C, G, lambda1, lambda2, epsilon, batch_size, tolerance, tau,
                                 epsilon0, max_iter, wx=None, wy=None, **ignored):
    C = np.asarray(C, dtype=np.float64)
    epsilon_scalings = 5
    scale_factor = np.exp(-np.log(epsilon) / epsilon_scalings)
    I, J = C.shape
    dx = (np.ones(I) / I) if wx is None else (wx / wx.sum())
    dy = (np.ones(J) / J) if wy is None else (wy / wy.sum())
    p = G
    q = np.ones(J) * (np.average(G) if wx is None else np.average(G, weights=wx))
    u, v = np.zeros(I), np.zeros(J)
    a, b = np.ones(I), np.ones(J)
    epsilon_i = epsilon0 * scale_factor
    current_iter = 0

    for e in range(epsilon_scalings + 1):
        duality_gap = np.inf
        u = u + epsilon_i * np.log(a)
        v = v + epsilon_i * np.log(b)
        epsilon_i = epsilon_i / scale_factor
        _K = np.exp(-C / epsilon_i)
        alpha1 = lambda1 / (lambda1 + epsilon_i)
        alpha2 = lambda2 / (lambda2 + epsilon_i)
        K = np.exp((np.array([u]).T - C + np.array([v])) / epsilon_i)
        a, b = np.ones(I), np.ones(J)
        old_a, old_b = a, b
        threshold = tolerance if e == epsilon_scalings else 1e-6

        while duality_gap > threshold:
            for _ in range(batch_size if e == epsilon_scalings else 5):
                current_iter += 1
                old_a, old_b = a, b
                a = (p / K.dot(b * dy)) ** alpha1 * np.exp(-u / (lambda1 + epsilon_i))
                b = (q / K.T.dot(a * dx)) ** alpha2 * np.exp(-v / (lambda2 + epsilon_i))
                if max(max(abs(a)), max(abs(b))) > tau:
                    u = u + epsilon_i * np.log(a)
                    v = v + epsilon_i * np.log(b)
                    K = np.exp((np.array([u]).T - C + np.array([v])) / epsilon_i)
                    a, b = np.ones(I), np.ones(J)
                if current_iter >= max_iter:
                    return ((K.T * a).T * b) * dy[None, :]
            _a = a * np.exp(u / epsilon_i)
            _b = b * np.exp(v / epsilon_i)
            if e == epsilon_scalings:
                R = (K.T * a).T * b
                pri = _weighted_primal(C, _K, R, dx, dy, p, q, _a, _b, epsilon_i, lambda1, lambda2)
                dua = _weighted_dual(C, _K, R, dx, dy, p, q, _a, _b, epsilon_i, lambda1, lambda2)
                duality_gap = (pri - dua) / abs(pri)
            else:
                duality_gap = max(
                    np.linalg.norm(_a - old_a * np.exp(u / epsilon_i)) / (1 + np.linalg.norm(_a)),
                    np.linalg.norm(_b - old_b * np.exp(v / epsilon_i)) / (1 + np.linalg.norm(_b)))
    return R * dy[None, :]


def _patch_wot():
    """Patch OTModel.compute_single_transport_map to propagate obs['__weight__'] cleanly."""
    import gc
    orig_solver = _weighted_duality_gap_solver

    def _compute_single_w(self, config):
        gc.collect()
        t0 = config.pop('t0', None)
        t1 = config.pop('t1', None)
        ds = self.matrix
        covariate = config.pop('covariate', None)
        p0_idx = ds.obs[self.day_field] == float(t0)
        p1_idx = ds.obs[self.day_field] == float(t1)
        p0 = ds[p0_idx, :]
        p1 = ds[p1_idx, :]
        wx = p0.obs['__weight__'].to_numpy(dtype=np.float64)
        wy = p1.obs['__weight__'].to_numpy(dtype=np.float64)
        local_pca = config.pop('local_pca', None)
        eigenvals = None
        if local_pca is not None and local_pca > 0:
            p0_x, p1_x, pca, _ = _weighted_compute_pca(p0.X, p1.X, local_pca, wx, wy)
            eigenvals = np.diag(pca.singular_values_)
        else:
            p0_x = p0.X
            p1_x = p1.X
        if eigenvals is not None:
            p0_c = p0_x.dot(eigenvals)
            p1_c = p1_x.dot(eigenvals)
        else:
            p0_c, p1_c = p0_x, p1_x
        raw_C = sklearn.metrics.pairwise.pairwise_distances(
            p0_c.toarray() if scipy.sparse.isspmatrix(p0_c) else p0_c,
            p1_c.toarray() if scipy.sparse.isspmatrix(p1_c) else p1_c,
            metric='sqeuclidean', n_jobs=-1)
        C = raw_C / _weighted_median(raw_C, wx[:, None] * wy[None, :])
        config['C'] = C
        config['wx'] = wx
        config['wy'] = wy
        delta_days = t1 - t0
        if self.cell_growth_rate_field in p0.obs.columns:
            config['G'] = np.power(p0.obs[self.cell_growth_rate_field].values, delta_days)
        else:
            config['G'] = np.ones(C.shape[0])
        tmap, learned_growth = wot.ot.compute_transport_matrix(solver=orig_solver, **config)
        learned_growth.append(tmap.sum(axis=1))
        obs_growth = {'g' + str(i): np.power(g, 1.0 / delta_days) for i, g in enumerate(learned_growth)}
        return anndata.AnnData(tmap, pd.DataFrame(index=p0.obs.index, data=obs_growth), pd.DataFrame(index=p1.obs.index))

    wot.ot.OTModel.compute_single_transport_map = _compute_single_w


def main():
    logging.basicConfig(level=logging.WARNING)
    o = S.obs()
    X = S.x_log1p().toarray().astype(np.float64)
    genes = S.genes()
    n = len(o['cell'])
    names = ['c%d' % i for i in o['cell']]
    obs_df = pd.DataFrame({'day': S.time_tier_days(o)}, index=names)
    w_path = os.environ.get('BENCH_WEIGHTS_NPY', '')
    weighted = False
    if w_path and os.path.exists(w_path):
        m = np.asarray(np.load(w_path), dtype=np.float64)
        assert len(m) == n, (len(m), n)
        if np.any(m != 1.0):
            weighted = True
            obs_df['__weight__'] = m
            _patch_wot()

    adata = anndata.AnnData(X=X, obs=obs_df, var=pd.DataFrame(index=genes))
    out = S.out_dir('wot')
    work = os.path.join(out, 'work')
    shutil.rmtree(work, ignore_errors=True)
    os.makedirs(work, exist_ok=True)
    S.stamp('cells', n, '; wot', '; weighted', weighted)
    ot_model = wot.ot.OTModel(adata)
    days = sorted(float(d) for d in S.manifest()['days'])
    tps = [float(t) for t in ot_model.timepoints]
    assert set(tps) <= set(days) and tps[-1] == days[-1], (days, tps)
    last = days[-1]
    ot_model.compute_all_transport_maps(tmap_out=os.path.join(work, 'tmaps'))
    tm = wot.tmap.TransportMapModel.from_directory(os.path.join(work, 'tmaps'))
    at_last = obs_df['day'].to_numpy() == last
    csets = {f: list(adata.obs_names[at_last & (o['end'] == f)]) for f in S.FATES}
    pops = tm.population_from_cell_sets(csets, at_time=last)
    fate_ds = tm.fates(pops)
    raw = np.asarray(fate_ds.X, dtype=np.float64)
    cols = [str(c) for c in fate_ds.var_names]
    rcells = np.asarray([int(s[1:]) for s in fate_ds.obs_names])
    sub = raw[:, [cols.index(f) for f in S.FATES]]
    den = sub.sum(1)
    day_r = obs_df['day'].to_numpy()[rcells]
    ok = (day_r < last) & np.isfinite(den) & (den > 0)
    shares = np.full((n, len(S.FATES)), np.nan)
    shares[rcells[ok]] = sub[ok] / den[ok, None]
    shutil.rmtree(work, ignore_errors=True)
    S.save_shares('wot', shares, note='Weighted WOT' if weighted else 'Stock WOT (m=1)',
                  versions=dict(wot='1.0.8.post2', anndata=anndata.__version__, numpy=np.__version__),
                  settings=dict(weighted=weighted, last_day=last))


if __name__ == '__main__':
    main()
