"""Graphs, jump flags, absorption and the numbers M1-M12 of DESIGN_STUDY.md, section 2.5.

Pure functions on arrays and sparse matrices; nothing here reads a dataset. Conventions:
- W: sparse weights, row i = moves out of cell i (symmetric for an undirected walk). Degree d_i = sum_j W_ij.
- end_of: one integer per cell, -1 for a transient cell, else the index of its end cluster (fate).
- H: absorption probabilities, cells x fates; NaN for a cell from which no end cluster can be reached.
- A graph's flags are computed on its undirected support (the structure of W + W^T).
"""
import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.sparse.linalg import splu


# ----------------------------------------------------------------------------------------------------------- graphs
def support(W):
    """Undirected 0/1 support of W, without the diagonal."""
    S = (abs(W) + abs(W).T).tocsr()
    S.setdiag(0)
    S.eliminate_zeros()
    S.data[:] = 1.0
    return S


def knn_distances(X, k, n_jobs=1):
    """Exact k-nearest neighbours in scanpy's convention (k counts the cell itself): each row holds the distances to
    the k - 1 nearest other cells."""
    from sklearn.neighbors import NearestNeighbors
    X = np.asarray(X, float)
    n = len(X)
    dist, idx = NearestNeighbors(n_neighbors=k, n_jobs=n_jobs).fit(X).kneighbors(X)
    own = idx == np.arange(n)[:, None]
    keep = ~own
    keep[~own.any(1), -1] = False                  # a row whose own cell is not listed (duplicates) drops its last
    cols = idx[keep].reshape(n, k - 1)
    vals = dist[keep].reshape(n, k - 1)
    rows = np.repeat(np.arange(n), k - 1)
    return sp.csr_matrix((vals.ravel(), (rows, cols.ravel())), shape=(n, n))


def sym_binary(Dm):
    """The registered graph absorption's graph: neighbours joined either way, unweighted (cells at distance 0 are not
    joined, as in the registered rule (Dm > 0))."""
    A = (Dm > 0).astype(float)
    return ((A + A.T) > 0).astype(float).tocsr()


def mutual_binary(Dm):
    """Mutual neighbours only: an edge is kept when each cell is in the other's list."""
    A = (Dm > 0).astype(float)
    return A.multiply(A.T).tocsr()


def row_kth(Dm, K):
    """Distance from each cell to its K-th nearest other cell in its row of Dm (rows must hold at least K entries)."""
    out = np.empty(Dm.shape[0])
    for i in range(Dm.shape[0]):
        r = np.sort(Dm.data[Dm.indptr[i]:Dm.indptr[i + 1]])
        out[i] = r[min(K, len(r)) - 1]
    return out


def row_max(Dm):
    return np.asarray(Dm.max(1).todense()).ravel()


def list_overlap(Dm, rows, cols):
    """Jaccard overlap of the neighbour lists of Dm (each list including its own cell, Seurat's convention) for the
    pairs (rows[e], cols[e])."""
    n = Dm.shape[0]
    L = ((Dm > 0).astype(np.float32) + sp.identity(n, dtype=np.float32, format='csr')).tocsr()
    L.data[:] = 1.0
    size = np.asarray(L.sum(1)).ravel()
    inter = np.zeros(len(rows))
    order = np.argsort(rows, kind='stable')
    r_sorted = rows[order]
    bounds = np.searchsorted(r_sorted, np.arange(0, n + 4096, 4096))
    for b in range(len(bounds) - 1):
        lo, hi = bounds[b], bounds[b + 1]
        if lo == hi:
            continue
        e = order[lo:hi]
        r0 = b * 4096
        blk = (L[r0:min(r0 + 4096, n)] @ L.T).tocsr()
        inter[e] = np.asarray(blk[rows[e] - r0, cols[e]]).ravel()
    return inter / (size[rows] + size[cols] - inter)


def snn_pruned(Dm, A, thr=1.0 / 15):
    """Edges of A kept when the overlap of the two neighbour lists of Dm is above thr (Seurat's prune.SNN = 1/15)."""
    C = sp.triu(A, 1).tocoo()
    J = list_overlap(Dm, C.row, C.col)
    keep = J > thr
    M = sp.csr_matrix((np.ones(int(keep.sum())), (C.row[keep], C.col[keep])), shape=A.shape)
    return (M + M.T).tocsr()


def edge_lengths(X, A):
    C = A.tocoo()
    X = np.asarray(X, float)
    d = np.sqrt(((X[C.row] - X[C.col]) ** 2).sum(1))
    return C.row, C.col, d


def gauss_local(X, A, sigma):
    """Locally scaled Gaussian weights on the edges of A: exp(-d_ij^2 / (sigma_i sigma_j)) (Zelnik-Manor and Perona)."""
    r, c, d = edge_lengths(X, A)
    w = np.exp(-d ** 2 / (sigma[r] * sigma[c]))
    return sp.csr_matrix((w, (r, c)), shape=A.shape)


def density_normalised(Dm, c):
    """The registered density-normalised absorption's weights (alpha = 1): K = exp(-d^2 / eps) on the neighbour
    distances, eps = c x the median squared distance to the farthest listed neighbour, joined by the maximum, then
    divided by the density at both ends."""
    kth = row_max(Dm)
    eps = c * np.median(kth ** 2)
    K = Dm.copy().tocsr()
    K.data = np.exp(-K.data ** 2 / eps)
    K = K.maximum(K.T).tocsr()
    q = np.asarray(K.sum(1)).ravel()
    return (sp.diags(1 / q) @ K @ sp.diags(1 / q)).tocsr()


def backward_weighted(W, t, w):
    """Moves against the pseudotime t (from i to j with t_j < t_i) multiplied by w (the registered rule)."""
    C = W.tocoo()
    back = t[C.col] < t[C.row]
    return sp.csr_matrix((np.where(back, w * C.data, C.data), (C.row, C.col)), shape=W.shape)


# ------------------------------------------------------------------------------------------------------ absorption
def reach_any_end(W, end_of):
    """Cells from which an end cluster can be reached along the directed moves of W."""
    ends = np.flatnonzero(end_of >= 0)
    R = (W.T.tocsr() != 0).astype(np.int8)            # reverse moves
    seen = np.zeros(W.shape[0], bool)
    seen[ends] = True
    frontier = ends
    while len(frontier):
        nxt = np.unique(R[frontier].indices)
        nxt = nxt[~seen[nxt]]
        seen[nxt] = True
        frontier = nxt
    return seen


class Absorption:
    """Absorption probabilities of the walk with moves proportional to W, absorbed in the end clusters.

    L_T = D_T - W_TT on the transient cells that can reach an end cluster; L_T H_T = W_TE (one-hot of the ends).
    For an undirected walk this is the grounded Laplacian, and G = L_T^-1 gives the exact effect of one edge (M12).
    The factorisation is kept for further solves."""

    def __init__(self, W, end_of, K):
        W = sp.csr_matrix(W, dtype=float)
        self.W, self.end_of, self.K = W, np.asarray(end_of), K
        n = W.shape[0]
        self.d = np.asarray(W.sum(1)).ravel()
        ab = self.end_of >= 0
        self.reach = reach_any_end(W, self.end_of)
        self.idx = np.flatnonzero(~ab & self.reach & (self.d > 0))
        self.pos = np.full(n, -1)
        self.pos[self.idx] = np.arange(len(self.idx))
        Wt = W[self.idx]
        L = (sp.diags(self.d[self.idx]) - Wt[:, self.idx]).tocsc()
        onehot = sp.csr_matrix((np.ones(int(ab.sum())), (np.flatnonzero(ab), self.end_of[ab])), shape=(n, K))
        self.rhs = np.asarray((Wt @ onehot).todense())
        self.lu = splu(L) if len(self.idx) else None
        H = np.full((n, K), np.nan)
        if len(self.idx):
            H[self.idx] = self.lu.solve(self.rhs)
        H[ab] = np.eye(K)[self.end_of[ab]]
        self.raw = H
        mass = H.sum(1)
        self.absorbed_mass = mass
        with np.errstate(invalid='ignore', divide='ignore'):
            self.H = np.where(mass[:, None] > 0, H / mass[:, None], np.nan)

    def visits(self, start):
        """Expected visits y with flux(i -> j) = y_i W_ij, for the walk started uniformly on the start cells that it
        solves; v_i = d_i y_i are the expected visits to cell i."""
        s = np.zeros(len(self.idx))
        p = self.pos[np.asarray(start)]
        p = p[p >= 0]
        s[p] = 1.0 / max(len(p), 1)
        y = self.lu.solve(s, trans='T')
        out = np.zeros(self.W.shape[0])
        out[self.idx] = y
        return out


def solve(W, end_of, K):
    return Absorption(W, end_of, K)


def tv_rows(P, Q):
    return 0.5 * np.abs(np.asarray(P, float) - np.asarray(Q, float)).sum(1)


# ------------------------------------------------------------------------------------------------------------ flags
def flag_length(Dm, rows, cols, X):
    """J1: d_ij / min(sigma_i, sigma_j), sigma = distance to the farthest listed neighbour of Dm."""
    sig = row_max(Dm)
    X = np.asarray(X, float)
    d = np.sqrt(((X[rows] - X[cols]) ** 2).sum(1))
    return d / np.minimum(sig[rows], sig[cols])


def common_neighbour_counts(A, rows, cols, chunk=None):
    """For each pair, the number of common neighbours in A (0/1, symmetric, no diagonal), by blocks of rows of
    A @ A (the block size keeps a block near 2e7 stored entries)."""
    n = A.shape[0]
    A = A.tocsr()
    if chunk is None:
        deg = max(A.nnz / max(n, 1), 1.0)
        chunk = int(max(64, min(4096, 2e7 / deg ** 2)))
    out = np.zeros(len(rows))
    order = np.argsort(rows, kind='stable')
    r_sorted = rows[order]
    bounds = np.searchsorted(r_sorted, np.arange(0, n + chunk, chunk))
    for b in range(len(bounds) - 1):
        lo, hi = bounds[b], bounds[b + 1]
        if lo == hi:
            continue
        e = order[lo:hi]
        r0 = b * chunk
        blk = (A[r0:min(r0 + chunk, n)] @ A).tocsr()
        out[e] = np.asarray(blk[rows[e] - r0, cols[e]]).ravel()
    return out


def _nbrs(A, i):
    return A.indices[A.indptr[i]:A.indptr[i + 1]]


def detour(A, rows, cols, cn=None):
    """J5: the number of moves from i to j once the edge (i, j) is removed, as 2, 3, 4 or 5 (meaning 5 or more).
    Exact by two balls of radius 2 without the edge: a path of length <= 4 has a middle cell within 2 moves of both
    ends. Pairs with a common neighbour have a detour of 2."""
    A = A.tocsr()
    if cn is None:
        cn = common_neighbour_counts(A, rows, cols)
    ell = np.full(len(rows), 2, dtype=np.int8)
    for e in np.flatnonzero(cn == 0):
        i, j = rows[e], cols[e]
        ni = _nbrs(A, i)
        ni = ni[ni != j]
        nj = _nbrs(A, j)
        nj = nj[nj != i]
        bj = np.union1d(nj, np.concatenate([_nbrs(A, k) for k in nj]) if len(nj) else nj)
        if np.intersect1d(ni, bj, assume_unique=False).size:
            ell[e] = 3
            continue
        bi = np.union1d(np.append(ni, i), np.concatenate([_nbrs(A, k) for k in ni]) if len(ni) else ni)
        bj = np.union1d(np.append(nj, j), bj)
        ell[e] = 4 if np.intersect1d(bi, bj).size else 5
    return ell


def crossing(end_of, rows, cols):
    """J4: both cells in end clusters of two different fates."""
    a, b = end_of[rows], end_of[cols]
    return (a >= 0) & (b >= 0) & (a != b)


def edge_flags(Dm, A, X, end_of, with_detour=True):
    """The flags of every undirected edge of A (upper triangle): J1, J3 (overlap <= 1/15), J4 and J5 (detour)."""
    C = sp.triu(A, 1).tocoo()
    r, c = C.row, C.col
    out = dict(rows=r, cols=c)
    out['J1'] = flag_length(Dm, r, c, X) > 1.0
    J = list_overlap(Dm, r, c)
    out['overlap'] = J
    out['J3'] = J <= 1.0 / 15
    out['J4'] = crossing(end_of, r, c)
    if with_detour:
        cn = common_neighbour_counts(A, r, c)
        ell = detour(A, r, c, cn)
        out['detour'] = ell
        out['J5_3'] = ell >= 3
        out['J5'] = ell >= 5
    return out


def flagged_matrix(n, rows, cols, mask):
    M = sp.csr_matrix((np.ones(int(mask.sum())), (rows[mask], cols[mask])), shape=(n, n))
    return ((M + M.T) > 0).astype(float).tocsr()


def without(W, F):
    """W without the edges of the 0/1 symmetric matrix F (both directions)."""
    keep = W.multiply(F) != 0
    return (W - W.multiply(keep)).tocsr()


# ----------------------------------------------------------------------------------------------------- the numbers
def m4_flux(ab, start, F):
    """M4: share of the walk's expected moves from the start cells that use a flagged edge (F 0/1 symmetric)."""
    y = ab.visits(start)
    W = ab.W
    total = float((ab.d * y).sum())
    used = float((sp.diags(y) @ W.multiply(F)).sum())
    return used / total if total > 0 else np.nan


def m5_fate_joined(W, F, end_of, K):
    """M5: h solved without the flagged edges; sum over the removed pairs of w_ij TV(h_i, h_j) over the same sum on
    all edges of W."""
    ab = solve(without(W, F), end_of, K)
    H = ab.H
    C = sp.triu(W + W.T, 1).tocoo()
    ok = np.isfinite(H[C.row]).all(1) & np.isfinite(H[C.col]).all(1)
    t = tv_rows(H[C.row[ok]], H[C.col[ok]]) * C.data[ok]
    fl = np.asarray(F[C.row[ok], C.col[ok]]).ravel() > 0
    den = t.sum()
    return (float(t[fl].sum() / den) if den > 0 else np.nan), ab


def m6_one_visit(W, F, H, cells):
    """M6: for each cell, sum over its flagged edges of w_ij (h_i - h_j), over d_i - sum of those weights; the mean
    TV size over the cells (cells without a flagged edge count 0)."""
    W = W.tocsr()
    WF = W.multiply(F).tocsr()
    out = np.zeros(len(cells))
    for q, i in enumerate(cells):
        js = WF.indices[WF.indptr[i]:WF.indptr[i + 1]]
        if not len(js) or not np.isfinite(H[i]).all():
            continue
        w = WF.data[WF.indptr[i]:WF.indptr[i + 1]]
        ok = np.isfinite(H[js]).all(1)
        rest = W[i].sum() - w.sum()
        if rest <= 0:
            continue
        shift = (w[ok, None] * (H[i] - H[js[ok]])).sum(0) / rest
        out[q] = 0.5 * np.abs(shift).sum()
    return float(out.mean()), out


def m7_shift(H0, H1, cells):
    """M7: mean TV change of the cells' shares between two solutions; cells undefined in either are counted apart."""
    a, b = H0[cells], H1[cells]
    ok = np.isfinite(a).all(1) & np.isfinite(b).all(1)
    t = tv_rows(a[ok], b[ok])
    return dict(mean=float(t.mean()) if ok.any() else np.nan, cells=int(ok.sum()), undefined=int((~ok).sum()),
                per_cell=t)


def m8_optimiser(A, F, end_of, K, start):
    """M8: for each end cluster, the share of start cells whose shortest path (in moves) to it gets longer once the
    flagged edges are removed (so every shortest path uses one), and the mean number of moves they save."""
    out = {}
    A0 = support(A)
    A1 = without(A0, F)
    for k in range(K):
        src = np.flatnonzero(end_of == k)
        d0 = dijkstra(A0, directed=False, indices=src, unweighted=True, min_only=True)[start]
        d1 = dijkstra(A1, directed=False, indices=src, unweighted=True, min_only=True)[start]
        uses = d1 > d0
        saved = (d1 - d0)[uses & np.isfinite(d1)]
        out[k] = dict(share_start_cells=float(uses.mean()), mean_moves_saved=float(saved.mean()) if len(saved) else 0.0,
                      unreachable_without=int((~np.isfinite(d1)).sum()), median_moves=float(np.median(d0)))
    return out


def m9_cost(W, W0, end_of, J4_matrix=None):
    """M9: connected parts; share of cells that cannot reach any end cluster; share of the edges of W0 that W removed
    and that are not lineage crossings."""
    ncomp, comp = connected_components(W, directed=False)
    reach = reach_any_end(W, end_of)
    S0, S1 = support(W0), support(W)
    removed = (S0 - S0.multiply(S1)).tocsr()
    removed.eliminate_zeros()
    nrem = removed.nnz // 2
    if J4_matrix is not None and nrem:
        not_j4 = (removed - removed.multiply(J4_matrix)).nnz // 2
        share = not_j4 / nrem
    else:
        share = np.nan
    return dict(parts=int(ncomp), cells_without_end=float((~reach).mean()), edges_removed=int(nrem),
                share_removed_not_crossing=float(share) if nrem else np.nan, edges=int(S1.nnz // 2))


def m12_one_edge(ab, a_list, b_list, c_list, cells, start, batch=256):
    """M12: exact effect on the shares of removing one edge (a, b) of weight c from an undirected walk, by the
    rank-one update h' - h = c (h_a - h_b) (G_xa - G_xb) / (1 - c R_ab), G = L_T^-1; for b in an end cluster, G_xb
    = 0 and h_b is its one-hot. Returns per edge: c R_ab, the mean and largest TV change over `cells` and over
    `start`, and whether the edge is a bridge (removing it cuts cells off from every end)."""
    n_t = len(ab.idx)
    H = ab.raw
    res = []
    a_list, b_list, c_list = np.asarray(a_list), np.asarray(b_list), np.asarray(c_list, float)
    cells_p = ab.pos[np.asarray(cells)]
    start_p = ab.pos[np.asarray(start)]
    for s0 in range(0, len(a_list), batch):
        a, b, c = a_list[s0:s0 + batch], b_list[s0:s0 + batch], c_list[s0:s0 + batch]
        pa, pb = ab.pos[a], ab.pos[b]
        U = np.zeros((n_t, len(a)))
        m = np.arange(len(a))
        U[pa[pa >= 0], m[pa >= 0]] += 1.0
        U[pb[pb >= 0], m[pb >= 0]] -= 1.0
        G = ab.lu.solve(U)
        R = np.where(pa >= 0, G[np.clip(pa, 0, None), m], 0.0) - np.where(pb >= 0, G[np.clip(pb, 0, None), m], 0.0)
        dh = H[a] - H[b]                                    # edges x fates
        denom = 1.0 - c * R
        for q in range(len(a)):
            rec = dict(a=int(a[q]), b=int(b[q]), c=float(c[q]), cR=float(c[q] * R[q]))
            if pa[q] < 0 or not np.isfinite(dh[q]).all():
                rec.update(skipped='an end not solved')
                res.append(rec)
                continue
            if denom[q] < 1e-9:
                rec.update(bridge=True)
                res.append(rec)
                continue
            coef = c[q] * dh[q] / denom[q]                    # fates
            for name, P in (('cells', cells_p), ('start', start_p)):
                P = P[P >= 0]
                g = G[P, q]
                t = 0.5 * np.abs(g[:, None] * coef[None, :]).sum(1)
                rec[f'{name}_mean'] = float(t.mean()) if len(t) else np.nan
                rec[f'{name}_max'] = float(t.max()) if len(t) else np.nan
            res.append(rec)
    return res


def m11_convergence(H_by_k, cells):
    """M11: mean TV change of the cells' shares between successive values of k."""
    ks = sorted(H_by_k)
    return {f'{ks[q]}->{ks[q + 1]}': m7_shift(H_by_k[ks[q]], H_by_k[ks[q + 1]], cells)['mean']
            for q in range(len(ks) - 1)}


def precision_recall(flag, truth):
    flag, truth = np.asarray(flag, bool), np.asarray(truth, bool)
    tp = int((flag & truth).sum())
    return dict(flagged=int(flag.sum()), truth=int(truth.sum()), both=tp,
                precision=tp / flag.sum() if flag.sum() else np.nan,
                recall=tp / truth.sum() if truth.sum() else np.nan)
