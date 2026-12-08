"""Absorption probabilities by AMG-preconditioned conjugate gradients, for graphs too large for SuperLU.

Same problem as jumplib.Absorption: L_T H_T = W_TE on the transient cells that can reach an end cluster, with
L_T = D_T - W_TT. jumplib factorises L_T with SuperLU; on the full-size iEP snapshot (218,800 transient cells) that
factorisation stops at SuperLU's 32-bit storage limit ("Can't expand MemType 0", E24). Here L_T is solved column by
column with conjugate gradients, preconditioned by smoothed-aggregation AMG (pyamg).

CG needs a symmetric positive definite system. Both graphs the units use give one after a diagonal scaling:
  - J.sym_binary: W symmetric, so L_T is the grounded Laplacian (s = 1);
  - test_b.weighted_lists: W = A diag(m) with A symmetric 0/1, a reversible walk; diag(m_T) L_T is symmetric
    (s = m, read off W as each column's largest entry).
The scaling is checked numerically before solving; a graph that fits neither case raises.

Only H (and raw, absorbed_mass, idx, pos) are provided: the units of E24/E26 use nothing else. visits() and the
factorisation (lu) of jumplib.Absorption are not available here.
"""
import numpy as np
import pyamg
import scipy.sparse as sp
from scipy.sparse.linalg import cg

import jumplib as J

RTOL = 1e-12          # per column, relative to ||b||; agreement with SuperLU checked in results/prep/E26/agreement.json
MAXITER = 5000


def _scaling(W):
    """s with diag(s) (D - W) symmetric, or raise."""
    asym = abs(W - W.T)
    if asym.nnz == 0 or asym.max() == 0:
        return np.ones(W.shape[0]), 'symmetric'
    s = np.asarray(W.max(axis=0).todense()).ravel()
    if (s <= 0).any():
        raise ValueError('graph is neither symmetric nor A diag(m) with m > 0')
    S = sp.diags(s) @ W
    err = abs(S - S.T).max()
    if err > 1e-12 * max(abs(S).max(), 1.0):
        raise ValueError(f'diag(s) W is not symmetric (max asymmetry {err:.3g})')
    return s, 'reversible, s = column maxima of W'


class Absorption:
    def __init__(self, W, end_of, K, rtol=RTOL):
        W = sp.csr_matrix(W, dtype=float)
        self.W, self.end_of, self.K = W, np.asarray(end_of), K
        n = W.shape[0]
        self.d = np.asarray(W.sum(1)).ravel()
        ab = self.end_of >= 0
        self.reach = J.reach_any_end(W, self.end_of)
        self.idx = np.flatnonzero(~ab & self.reach & (self.d > 0))
        self.pos = np.full(n, -1)
        self.pos[self.idx] = np.arange(len(self.idx))
        onehot = sp.csr_matrix((np.ones(int(ab.sum())), (np.flatnonzero(ab), self.end_of[ab])), shape=(n, K))
        H = np.full((n, K), np.nan)
        self.iterations, self.scaling = [], None
        if len(self.idx):
            s, self.scaling = _scaling(W)
            st = s[self.idx]
            Wt = W[self.idx]
            L = (sp.diags(self.d[self.idx]) - Wt[:, self.idx]).tocsr()
            A = (sp.diags(st) @ L).tocsr()
            A = (0.5 * (A + A.T)).tocsr()                       # removes rounding-level asymmetry only
            rhs = st[:, None] * np.asarray((Wt @ onehot).todense())
            ml = pyamg.smoothed_aggregation_solver(A, symmetry='hermitian')
            M = ml.aspreconditioner(cycle='V')
            X = np.zeros_like(rhs)
            for k in range(K):
                if not rhs[:, k].any():
                    continue
                it = [0]

                def cb(_x, it=it):
                    it[0] += 1
                X[:, k], info = cg(A, rhs[:, k], rtol=rtol, atol=0.0, M=M, maxiter=MAXITER, callback=cb)
                if info != 0:
                    raise RuntimeError(f'CG did not reach rtol={rtol} on column {k} (info={info})')
                self.iterations.append(it[0])
            H[self.idx] = X
        H[ab] = np.eye(K)[self.end_of[ab]]
        self.raw = H
        mass = H.sum(1)
        self.absorbed_mass = mass
        with np.errstate(invalid='ignore', divide='ignore'):
            self.H = np.where(mass[:, None] > 0, H / mass[:, None], np.nan)

    def visits(self, start):
        raise NotImplementedError('jumplib_amg.Absorption keeps no factorisation; use jumplib for visits')


def solve(W, end_of, K):
    return Absorption(W, end_of, K)
