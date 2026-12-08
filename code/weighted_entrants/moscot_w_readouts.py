"""Weighted moscot wrapper saving both scaled (scale_by_marginals=True) and unscaled (scale_by_marginals=False) readouts.

Clean copy of code/weighted_entrants/moscot_w.py with two differences for E22:
1. Solves TemporalProblem once and saves both readouts of the same solution into shares.npz:
   - shares / shares_scaled:   tp.pull(..., scale_by_marginals=True)  (moscot default, used in E19)
   - shares_unscaled:          tp.pull(..., scale_by_marginals=False)
   Both are row-normalised across S.FATES via S.renorm(M).
2. Whenever BENCH_WEIGHTS_NPY points to an existing .npy file, runs the weighted branch unconditionally
   (no np.any(m != 1.0) shortcut), so explicit m=1 passes uniform marginals a='w_marginal', b='w_marginal'.
   When BENCH_WEIGHTS_NPY is unset, runs the stock unweighted prepare(time_key='day') path.
"""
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


def _pull_matrix(tp, day, days, n, scale_by_marginals):
    pulled = {
        f: tp.pull(
            source=days[0],
            target=days[-1],
            data='end',
            subset=f,
            return_all=True,
            key_added=None,
            scale_by_marginals=scale_by_marginals,
        )
        for f in S.FATES
    }
    M = np.full((n, len(S.FATES)), np.nan)
    for t in days[:-1]:
        idx = np.flatnonzero(day == t)
        for j, f in enumerate(S.FATES):
            M[idx, j] = np.asarray(pulled[f][t], dtype=float).ravel()
    return M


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

    M_scaled = _pull_matrix(tp, day, days, n, scale_by_marginals=True)
    M_unscaled = _pull_matrix(tp, day, days, n, scale_by_marginals=False)
    shares_scaled = S.renorm(M_scaled)
    shares_unscaled = S.renorm(M_unscaled)

    same_nan = bool(np.array_equal(np.isnan(shares_scaled), np.isnan(shares_unscaled)))
    both = np.isfinite(shares_scaled).all(1) & np.isfinite(shares_unscaled).all(1)
    max_diff = float(np.abs(shares_scaled[both] - shares_unscaled[both]).max()) if both.any() else float('nan')

    b_diag = {}
    for pair, prob in tp.problems.items():
        b_post = np.asarray(prob.solution.b, dtype=np.float64).ravel()
        b_prior = np.asarray(prob.b, dtype=np.float64).ravel()
        rel_err = np.abs(b_post - b_prior) / np.maximum(b_prior, 1e-30)
        b_diag[f'{pair[0]}->{pair[1]}'] = dict(
            converged=bool(prob.solution.converged),
            b_post_min=float(b_post.min()),
            b_post_max=float(b_post.max()),
            b_post_ratio=float(b_post.max() / max(b_post.min(), 1e-30)),
            b_prior_min=float(b_prior.min()),
            b_prior_max=float(b_prior.max()),
            b_max_abs_err=float(np.abs(b_post - b_prior).max()),
            b_max_rel_err=float(rel_err.max()),
        )

    S.save_shares(
        'moscot',
        shares_scaled,
        note='Weighted moscot marginals (scaled + unscaled readouts)' if weighted else 'Stock moscot (scaled + unscaled readouts)',
        versions=dict(moscot=moscot.__version__, anndata=ad.__version__, numpy=np.__version__),
        settings=dict(
            weighted=weighted,
            days=days,
            readouts=['scaled', 'unscaled'],
            same_nan_scaled_vs_unscaled=same_nan,
            max_abs_diff_scaled_vs_unscaled=max_diff,
            b_diagnostics=b_diag,
        ),
        raw=dict(
            shares_scaled=shares_scaled,
            shares_unscaled=shares_unscaled,
            pulled_scaled=M_scaled,
            pulled_unscaled=M_unscaled,
        ),
    )


if __name__ == '__main__':
    main()
