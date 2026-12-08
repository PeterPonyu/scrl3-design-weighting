"""Weighted Palantir wrapper (bench-main): multiplies Markov transition weights into cell j by m_j."""
import os
import sys

BENCH_STAGEB_IN = '../external-envs/benchmark/stageb/include'
if os.path.isdir(BENCH_STAGEB_IN):
    sys.path.insert(0, BENCH_STAGEB_IN)
else:
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..', 'scrl2-paper', 'benchmark', 'stageb', 'include')))

import shared as S  # noqa: E402
import anndata as ad  # noqa: E402
import numpy as np  # noqa: E402
import palantir  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.sparse import csr_matrix, find  # noqa: E402
from sklearn.neighbors import NearestNeighbors  # noqa: E402


def _patch_markov(weight_by_name):
    """Monkeypatch palantir.core._construct_markov_chain to multiply column y by m_y before row normalisation."""
    def _construct_markov_chain_w(wp_data, knn, pseudotime, n_jobs):
        print('Markov chain construction (weighted)...')
        waypoints = wp_data.index
        N = len(waypoints)
        nbrs = NearestNeighbors(n_neighbors=knn, metric='euclidean', n_jobs=n_jobs).fit(wp_data)
        dist, ind = nbrs.kneighbors(wp_data)
        adpative_k = np.min([int(np.floor(knn / 3)) - 1, 30])
        adaptive_std = np.ravel(dist[:, adpative_k])
        pt = pseudotime[waypoints].values
        traj = pt[ind]
        cut = (pt - adaptive_std)[:, None]
        keep = traj >= cut
        row_idx, nbr_idx = np.nonzero(keep)
        cols = ind[row_idx, nbr_idx]
        data = dist[row_idx, nbr_idx]
        kNN = csr_matrix((data, (row_idx, cols)), shape=(N, N))
        x, y, z = find(kNN)
        aff = np.exp(-(z ** 2) / (adaptive_std[x] ** 2) * 0.5 - (z ** 2) / (adaptive_std[y] ** 2) * 0.5)
        m_wp = np.asarray([weight_by_name[str(c)] for c in waypoints], dtype=np.float64)
        aff_w = aff * m_wp[y]
        W = csr_matrix((aff_w, (x, y)), [N, N])
        D = np.ravel(W.sum(axis=1))
        x2, y2, z2 = find(W)
        T = csr_matrix((z2 / D[x2], (x2, y2)), [N, N])
        return T

    palantir.core._construct_markov_chain = _construct_markov_chain_w


def main():
    o = S.obs()
    pcs = S.pca()
    n = len(o['cell'])
    names = np.array([str(i) for i in range(n)])
    root = str(int(np.flatnonzero(o['is_root'])[0]))
    a = ad.AnnData(X=np.zeros((n, 1), dtype=np.float32),
                   obs=pd.DataFrame({'group': pd.Categorical(o['end'])}, index=names),
                   obsm={'X_pca': pcs})

    w_path = os.environ.get('BENCH_WEIGHTS_NPY', '')
    weighted = False
    if w_path and os.path.exists(w_path):
        m = np.asarray(np.load(w_path), dtype=np.float64)
        assert len(m) == n, (len(m), n)
        if np.any(m != 1.0):
            weighted = True
            _patch_markov({str(i): float(m[i]) for i in range(n)})

    S.stamp('cells', n, '; palantir', palantir.__version__, '; root', root, '; weighted', weighted)
    fallback = os.environ.get('BENCH_PALANTIR_FALLBACK', '') == '1'
    palantir.utils.run_diffusion_maps(a)
    palantir.utils.determine_multiscale_space(a)
    term = palantir.utils.find_terminal_states(a, list(S.FATES), celltype_column='group',
                                               **({'fallback_seed': 0} if fallback else {}))
    n_jobs = int(os.environ.get('OMP_NUM_THREADS', os.environ.get('BENCH_THREADS', '8')))
    palantir.core.run_palantir(a, early_cell=root, terminal_states=term, n_jobs=n_jobs)
    P_df = a.obsm['palantir_fate_probabilities']
    if not isinstance(P_df, pd.DataFrame):
        P_df = pd.DataFrame(P_df, index=names, columns=a.uns.get('palantir_fate_probabilities_columns'))
    M = np.column_stack([P_df[f].to_numpy(float) if f in P_df.columns else np.full(len(P_df), np.nan)
                         for f in S.FATES])
    S.save_shares('palantir', M, note='Weighted Palantir' if weighted else 'Stock Palantir (m=1)',
                  versions=dict(palantir=palantir.__version__, anndata=ad.__version__, numpy=np.__version__),
                  settings=dict(weighted=weighted, terminal_states=term.to_dict()))


if __name__ == '__main__':
    main()
