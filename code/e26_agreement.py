"""E26 gate 1: jumplib_amg against jumplib (SuperLU) on the 12,000-cell bundles, both graph types the units solve.

For each dataset: all cells kept; the unweighted graph (J.sym_binary of exact neighbours on 'fixed' PCs, as GA) and a
weighted graph (test_b.weighted_lists with weight 5 on a seeded fifth of the end cells, as GA-w nominal).
Pass: max |H_amg - H_lu| <= 1e-9 on every dataset and graph. Writes results/prep/E26/agreement.json.
"""
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import e24_fullsize_large as E24  # noqa: E402  (sets the harness paths)
import jumplib as J  # noqa: E402
import jumplib_amg as JA  # noqa: E402
import prep_units as U  # noqa: E402
import protocol_b as P  # noqa: E402
import test_b as TB  # noqa: E402
import pickle  # noqa: E402

OUT = os.path.join(E24.ROOT, 'results', 'prep', 'E26')
TOL = 1e-9


def main(datasets):
    rec = dict(tolerance=TOL, rtol=JA.RTOL, datasets={})
    ok = True
    for ds in datasets:
        B = pickle.load(open(os.path.join(E24.ROOT, 'results', 'prep', 'bundles', f'{ds}.pkl'), 'rb'))
        n = B['n']
        kidx = np.arange(n)
        pcs = P.pcs(B, kidx, np.ones(n, int), 'fixed')
        Dm, _ = U.neighbours_exact(pcs)
        end_of, K = B['end_of'], len(B['ends'])
        rng = np.random.default_rng(0)
        ends = np.flatnonzero(end_of >= 0)
        m = np.ones(n)
        m[rng.choice(ends, size=max(1, len(ends) // 5), replace=False)] = 5.0
        graphs = dict(unweighted=J.sym_binary(Dm), weighted=TB.weighted_lists(Dm, m))
        out = {}
        for g, W in graphs.items():
            t = time.perf_counter(); a = J.solve(W, end_of, K); t_lu = time.perf_counter() - t
            t = time.perf_counter(); b = JA.solve(W, end_of, K); t_amg = time.perf_counter() - t
            assert np.array_equal(a.idx, b.idx)
            fin = np.isfinite(a.H)
            assert np.array_equal(fin, np.isfinite(b.H))
            diff = float(np.abs(a.H[fin] - b.H[fin]).max())
            out[g] = dict(n=int(n), transient=int(len(a.idx)), max_abs_diff=diff, superlu_s=round(t_lu, 2),
                          amg_s=round(t_amg, 2), iterations=b.iterations, scaling=b.scaling, passed=diff <= TOL)
            ok &= diff <= TOL
            print(ds, g, out[g], flush=True)
        rec['datasets'][ds] = out
    rec['passed'] = bool(ok)
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, 'agreement.json'), 'w') as fh:
        json.dump(rec, fh, indent=1)
    print('PASSED' if ok else 'FAILED')
    return 0 if ok else 1


if __name__ == '__main__':
    raise SystemExit(main(sys.argv[1].split(',') if len(sys.argv) > 1 else
                          ['cordblood', 'crest', 'ctm_iep', 'ctm_lsk', 'cytokine', 'invivo']))
