"""E28 moscot wrapper: configurable epsilon / tau_a and five pull readouts from one solve.

Readouts saved in shares.npz:
  shares_row_stochastic : WOT-style Chapman-Kolmogorov composition P^{(t->t+1)} = diag(a^{(t)})^{-1} T^{(t->t+1)}
                          pulled backward on raw binary fate indicators 1_f (no per-fate normalization,
                          no target-marginal division; source-marginal normalization at each step)
  shares_raw_mass       : tp.pull(..., normalize=False, scale_by_marginals=False)
  shares_raw_scaled     : tp.pull(..., normalize=False, scale_by_marginals=True)
  shares_norm_scaled    : tp.pull(..., normalize=True,  scale_by_marginals=True)  [moscot default]
  shares_norm_unscaled  : tp.pull(..., normalize=True,  scale_by_marginals=False) [E22 unscaled]
"""
import os
import sys

BENCH_STAGEB_IN = '../external-envs/benchmark/stageb/include'
if os.path.isdir(BENCH_STAGEB_IN):
    sys.path.insert(0, BENCH_STAGEB_IN)
else:
    sys.path.insert(0, os.path.abspath(os.path.join(
        os.path.dirname(__file__), '..', '..', '..', 'scrl2-paper', 'benchmark', 'stageb', 'include')))

import shared as S  # noqa: E402
import anndata as ad  # noqa: E402
import moscot  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from moscot.problems.time import TemporalProblem  # noqa: E402


def _pull_matrix(tp, day, days, n, normalize, scale_by_marginals):
    pulled = {
        f: tp.pull(
            source=days[0],
            target=days[-1],
            data='end',
            subset=f,
            return_all=True,
            key_added=None,
            normalize=normalize,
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


def _pull_row_stochastic(tp, day, days, n, end_arr):
    """Exact WOT-style row-stochastic composition P^{(t->t+1)} = diag(row_sum(T))^{-1} T on raw indicators 1_f."""
    idx_last = np.flatnonzero(day == days[-1])
    V = np.column_stack([(end_arr[idx_last] == f).astype(np.float64) for f in S.FATES])
    M = np.full((n, len(S.FATES)), np.nan)
    for k in range(len(days) - 2, -1, -1):
        t0, t1 = days[k], days[k + 1]
        prob = tp.problems[(t0, t1)]
        TV = np.asarray(prob.solution.pull(V, scale_by_marginals=False), dtype=np.float64)
        a_post = np.asarray(prob.solution.pull(np.ones((V.shape[0], 1)), scale_by_marginals=False), dtype=np.float64)
        V = TV / np.where(a_post > 0, a_post, np.nan)
        M[np.flatnonzero(day == t0)] = V
    return M


def main():
    o = S.obs()
    day = S.time_tier_days(o)
    n = len(o['cell'])
    names = np.array([str(i) for i in range(n)])
    end = pd.Categorical(np.where(np.isin(o['end'], S.FATES), o['end'], np.nan), categories=list(S.FATES))
    obs_df = pd.DataFrame({'day': day, 'end': end}, index=names)
    days = sorted(set(day))

    eps = float(os.environ.get('BENCH_MOSCOT_EPS', '0.05'))
    tau_a = float(os.environ.get('BENCH_MOSCOT_TAUA', '1.0'))
    tau_b = float(os.environ.get('BENCH_MOSCOT_TAUB', '1.0'))
    all5 = os.environ.get('BENCH_MOSCOT_ALL5', '1') == '1'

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
    S.stamp('cells', n, '; days', days, '; moscot', moscot.__version__,
            '; eps', eps, '; tau_a', tau_a, '; weighted', weighted)
    tp = TemporalProblem(a).prepare(**prep_kwargs)
    tp = tp.solve(epsilon=eps, tau_a=tau_a, tau_b=tau_b)

    raw_out = {}
    finite_counts = {}
    M_rs = _pull_row_stochastic(tp, day, days, n, o['end'])
    sh_rs = S.renorm(M_rs)
    raw_out['shares_row_stochastic'] = sh_rs
    finite_counts['row_stochastic'] = int(np.isfinite(sh_rs).all(1).sum())

    specs = [('norm_scaled', True, True)]
    if all5:
        specs += [
            ('raw_mass', False, False),
            ('raw_scaled', False, True),
            ('norm_unscaled', True, False),
        ]
    for name, norm, sbm in specs:
        M = _pull_matrix(tp, day, days, n, normalize=norm, scale_by_marginals=sbm)
        sh = S.renorm(M)
        raw_out[f'shares_{name}'] = sh
        finite_counts[name] = int(np.isfinite(sh).all(1).sum())

    b_diag = {}
    for pair, prob in tp.problems.items():
        b_post = np.asarray(prob.solution.b, dtype=np.float64).ravel()
        b_prior = np.asarray(prob.b, dtype=np.float64).ravel()
        rel_err = np.abs(b_post - b_prior) / np.maximum(b_prior, 1e-30)
        b_diag[f'{pair[0]}->{pair[1]}'] = dict(
            converged=bool(prob.solution.converged),
            b_max_abs_err=float(np.abs(b_post - b_prior).max()),
            b_max_rel_err=float(rel_err.max()),
        )

    S.save_shares(
        'moscot',
        raw_out['shares_row_stochastic'],
        note=f'E28 moscot eps={eps} tau_a={tau_a} tau_b={tau_b} weighted={weighted}',
        versions=dict(moscot=moscot.__version__, anndata=ad.__version__, numpy=np.__version__),
        settings=dict(
            weighted=weighted,
            epsilon=eps,
            tau_a=tau_a,
            tau_b=tau_b,
            days=days,
            readouts=['row_stochastic'] + [s[0] for s in specs],
            finite_counts=finite_counts,
            b_diagnostics=b_diag,
        ),
        raw=raw_out,
    )


if __name__ == '__main__':
    main()
