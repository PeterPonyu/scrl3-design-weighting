"""Weighted StationaryOT wrapper (bench-statot, Python 3.8 compatible): weights sink target measure nu and eps."""
import os
import sys

BENCH_STAGEB_IN = '../external-envs/benchmark/stageb/include'
if os.path.isdir(BENCH_STAGEB_IN):
    sys.path.insert(0, BENCH_STAGEB_IN)
else:
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..', 'scrl2-paper', 'benchmark', 'stageb', 'include')))

import shared as S  # noqa: E402
import numpy as np  # noqa: E402
import ot  # noqa: E402
import statot.inference as I  # noqa: E402
from sklearn.metrics.pairwise import euclidean_distances  # noqa: E402


def main():
    o = S.obs()
    x = S.pca().astype(np.float64)
    n = len(x)
    sink = np.isin(o['end'], S.FATES)
    labels = np.where(sink, o['end'], '').astype(str)
    w_path = os.environ.get('BENCH_WEIGHTS_NPY', '')
    weighted = False
    m = None
    if w_path and os.path.exists(w_path):
        m = np.asarray(np.load(w_path), dtype=np.float64)
        assert len(m) == n, (len(m), n)
        if np.any(m != 1.0):
            weighted = True

    S.stamp('cells', n, '; sinks', int(sink.sum()), '; POT', ot.__version__, '; weighted', weighted)
    C = euclidean_distances(x, x)
    C = np.square(C)
    g = np.ones(n, dtype=np.float64)
    g[sink] = 0.0
    dt = 0.25

    if not weighted:
        eps = 0.025 * np.mean(C)
        gamma, mu, nu = I.statot(x, C=C, eps=eps, method='ent', g=g, dt=dt, maxiter=5000, tol=1e-9)
    else:
        w_sum = float(m.sum())
        mean_c_w = float((m @ C @ m) / (w_sum * w_sum))
        eps = 0.025 * mean_c_w
        mu = (g ** dt) * m
        nu = mu.sum() * (m / w_sum)
        gamma = ot.sinkhorn(mu, nu, C, eps, numItermax=5000, stopThr=1e-9 * mu.sum(), verbose=False)
    del C
    P = I.row_normalise(gamma, sink_idx=sink)
    del gamma
    res = I.compute_fate_probs_lineages(P, sink, labels)
    B, lin = (res if isinstance(res, tuple) else (res, sorted(set(labels[sink]))))
    lin = [str(v) for v in lin]
    B = np.asarray(B, dtype=float)
    Q = np.column_stack([B[:, lin.index(f)] for f in S.FATES])
    S.save_shares('statot', S.renorm(Q),
                  note='Weighted StationaryOT' if weighted else 'Stock StationaryOT (m=1)',
                  versions=dict(statot='0.0.14', POT=ot.__version__, numpy=np.__version__),
                  settings=dict(weighted=weighted, eps=float(eps)))


if __name__ == '__main__':
    main()
