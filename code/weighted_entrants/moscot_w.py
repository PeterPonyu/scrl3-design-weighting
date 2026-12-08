"""Weighted moscot wrapper (bench-moscot): passes per-timepoint normalised marginals a, b via TemporalProblem.prepare."""
import os
import sys

BENCH_STAGEB_IN = '../external-envs/benchmark/stageb/include'
if os.path.isdir(BENCH_STAGEB_IN):
    sys.path.insert(0, BENCH_STAGEB_IN)
else:
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..', 'scrl2-paper', 'benchmark', 'stageb', 'include')))

import shared as S  # noqa: E402
import anndata as ad  # noqa: E402
import moscot  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from moscot.problems.time import TemporalProblem  # noqa: E402


def main():
    o = S.obs()
    day = S.time_tier_days(o)
    n = len(o['cell'])
    names = np.array([str(i) for i in range(n)])
    end = pd.Categorical(np.where(np.isin(o['end'], S.FATES), o['end'], np.nan), categories=list(S.FATES))
    obs_df = pd.DataFrame({'day': day, 'end': end}, index=names)
    days = sorted(set(day))

    w_path = os.environ.get('BENCH_WEIGHTS_NPY', '')
    weighted = False
    prep_kwargs = dict(time_key='day')
    if w_path and os.path.exists(w_path):
        m = np.asarray(np.load(w_path), dtype=np.float64)
        assert len(m) == n, (len(m), n)
        if np.any(m != 1.0):
            weighted = True
            w_norm = np.zeros(n, dtype=np.float64)
            for d in days:
                sel = day == d
                w_norm[sel] = m[sel] / m[sel].sum()
            obs_df['w_marginal'] = w_norm
            prep_kwargs['a'] = 'w_marginal'
            prep_kwargs['b'] = 'w_marginal'

    a = ad.AnnData(X=S.x_log1p().astype(np.float32), obs=obs_df)
    S.stamp('cells', n, '; days', days, '; moscot', moscot.__version__, '; weighted', weighted)
    tp = TemporalProblem(a).prepare(**prep_kwargs)
    tp = tp.solve()
    pulled = {f: tp.pull(source=days[0], target=days[-1], data='end', subset=f, return_all=True, key_added=None)
              for f in S.FATES}
    M = np.full((n, len(S.FATES)), np.nan)
    for t in days[:-1]:
        idx = np.flatnonzero(day == t)
        for j, f in enumerate(S.FATES):
            M[idx, j] = np.asarray(pulled[f][t], dtype=float).ravel()
    S.save_shares('moscot', S.renorm(M),
                  note='Weighted moscot marginals' if weighted else 'Stock moscot (m=1)',
                  versions=dict(moscot=moscot.__version__, anndata=ad.__version__, numpy=np.__version__),
                  settings=dict(weighted=weighted, days=days))


if __name__ == '__main__':
    main()
