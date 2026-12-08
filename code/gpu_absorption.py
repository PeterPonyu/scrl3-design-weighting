"""GPU check (scRL 3 Part 3): deterministic CUDA exact k-NN and sparse absorption solver.

Implements PLAN.md under results/prep/gpu_check/:
  verify     Accuracy and determinism gate on all six 12k tier-1 bundles (full GA and
             non-symmetric weighted GA-w at nominal w=5 and exact w=n/k).
  benchmark  Scale speed-up and memory comparison (12k to 65k+ cells) on booked GPU vs
             1-thread CPU baseline under parallel_units.CONTRACT.
"""
import argparse
import json
import os
import resource
import sys
import time

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

import numpy as np  # noqa: E402
import scipy.sparse as sp  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..'))
PREP = os.path.join(ROOT, 'results', 'prep')
OUT = os.path.join(PREP, 'gpu_check')
F = 0.2

sys.path.insert(0, HERE)
import e16_exact_weights as E16  # noqa: E402
import jumplib as J  # noqa: E402
import parallel_units as PU  # noqa: E402
import prep_units as U  # noqa: E402
import protocol_b as P  # noqa: E402
import test_b as TB  # noqa: E402


def _require_cuda_device():
    import torch
    cvd = os.environ.get('CUDA_VISIBLE_DEVICES', '')
    if not cvd.strip():
        raise SystemExit('CUDA_VISIBLE_DEVICES must be restricted to a booked GPU (e.g. 2 or 3)')
    if not torch.cuda.is_available():
        raise SystemExit('CUDA is not available in this interpreter')
    if torch.cuda.device_count() != 1:
        raise SystemExit(f'Expected 1 visible GPU, saw {torch.cuda.device_count()} ({cvd!r})')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    try:
        torch.use_deterministic_algorithms(True)
    except Exception:
        pass
    dev = torch.device('cuda:0')
    props = torch.cuda.get_device_properties(dev)
    return torch, dev, dict(cuda_visible_devices=cvd, name=props.name, vram_gib=round(props.total_memory / 1024**3, 2))


def gpu_knn_dm(torch, dev, pcs, k=15, block=2048):
    """Exact blockwise Euclidean distances on float32 PCs -> CSR distance matrix matching scanpy sklearn 15-NN."""
    X_f32 = np.asarray(pcs, dtype=np.float32)
    N = X_f32.shape[0]
    X = torch.as_tensor(X_f32, device=dev, dtype=torch.float64)
    k_eff = min(k, N)
    nbr_idx = torch.empty((N, k_eff - 1), device=dev, dtype=torch.int64)
    nbr_dist = torch.empty((N, k_eff - 1), device=dev, dtype=torch.float64)
    with torch.no_grad():
        for i0 in range(0, N, block):
            i1 = min(i0 + block, N)
            dmat = torch.cdist(X[i0:i1], X, p=2.0, compute_mode='donot_use_mm_for_euclid_dist')
            # Pin self at -1 so self is always position 0, preserving exact duplicates if any
            rows_local = torch.arange(i1 - i0, device=dev)
            cols_global = torch.arange(i0, i1, device=dev)
            dmat[rows_local, cols_global] = -1.0
            vals, inds = torch.topk(dmat, k=k_eff, dim=1, largest=False, sorted=True)
            nbr_dist[i0:i1] = vals[:, 1:]
            nbr_idx[i0:i1] = inds[:, 1:]
    idx_np = nbr_idx.cpu().numpy()
    dist_np = nbr_dist.cpu().numpy()
    indptr = np.arange(0, N * (k_eff - 1) + 1, k_eff - 1, dtype=np.int32)
    Dm = sp.csr_matrix((dist_np.ravel().astype(np.float64), idx_np.ravel().astype(np.int32), indptr), shape=(N, N))
    Dm.sort_indices()
    return Dm


def _apply_neumann(torch, Q_csr, x, p=6):
    """Horner evaluation of M^{-1} x = sum_{s=0}^p Q^s x."""
    if p <= 0:
        return x
    y = x
    for _ in range(p):
        y = x + torch.sparse.mm(Q_csr, y)
    return y


def _spmm_a(torch, Q_csr, v):
    return v - torch.sparse.mm(Q_csr, v)


def _bicgstab_col(torch, Q_csr, b, pre_order=6, tol=1e-11, max_iter=500):
    """Right-preconditioned BiCGSTAB for (I - Q) x = b on GPU float64."""
    n = b.shape[0]
    bnorm = float(torch.linalg.vector_norm(b))
    if bnorm == 0.0:
        return torch.zeros_like(b), 0, 0.0, False
    x = torch.zeros_like(b)
    r = b.clone()
    r_hat = r.clone()
    rho_prev = torch.tensor(1.0, device=b.device, dtype=torch.float64)
    alpha = torch.tensor(1.0, device=b.device, dtype=torch.float64)
    omega = torch.tensor(1.0, device=b.device, dtype=torch.float64)
    v = torch.zeros_like(b)
    p = torch.zeros_like(b)
    rel = float(torch.linalg.vector_norm(r)) / bnorm
    for it in range(1, max_iter + 1):
        rho = torch.dot(r_hat, r)
        if abs(float(rho)) < 1e-30:
            return x, it, rel, False
        if it == 1:
            p = r.clone()
        else:
            if abs(float(omega)) < 1e-30:
                return x, it, rel, False
            beta = (rho / rho_prev) * (alpha / omega)
            p = r + beta * (p - omega * v)
        y = _apply_neumann(torch, Q_csr, p, pre_order)
        v = _spmm_a(torch, Q_csr, y)
        denom = torch.dot(r_hat, v)
        if abs(float(denom)) < 1e-30:
            return x, it, rel, False
        alpha = rho / denom
        s = r - alpha * v
        snorm = float(torch.linalg.vector_norm(s))
        if snorm / bnorm <= tol:
            x = x + alpha * y
            res = float(torch.linalg.vector_norm(b - _spmm_a(torch, Q_csr, x))) / bnorm
            return x, it, res, res <= tol
        z = _apply_neumann(torch, Q_csr, s, pre_order)
        t = _spmm_a(torch, Q_csr, z)
        tt = torch.dot(t, t)
        if float(tt) < 1e-30:
            return x, it, float(torch.linalg.vector_norm(s)) / bnorm, False
        omega = torch.dot(t, s) / tt
        x = x + alpha * y + omega * z
        r = s - omega * t
        rho_prev = rho
        rel = float(torch.linalg.vector_norm(r)) / bnorm
        if rel <= tol:
            true_rel = float(torch.linalg.vector_norm(b - _spmm_a(torch, Q_csr, x))) / bnorm
            if true_rel <= tol:
                return x, it, true_rel, True
    return x, max_iter, rel, False


def _gmres_col(torch, Q_csr, b, x0=None, pre_order=6, restart=50, tol=1e-11, max_cycles=20):
    """Right-preconditioned restarted GMRES(m) fallback on GPU float64."""
    n = b.shape[0]
    bnorm = float(torch.linalg.vector_norm(b))
    if bnorm == 0.0:
        return torch.zeros_like(b), 0, 0.0, True
    x = torch.zeros_like(b) if x0 is None else x0.clone()
    total_it = 0
    for _ in range(max_cycles):
        r0 = b - _spmm_a(torch, Q_csr, x)
        beta = float(torch.linalg.vector_norm(r0))
        rel = beta / bnorm
        if rel <= tol:
            return x, total_it, rel, True
        m = min(restart, n)
        V = torch.zeros((n, m + 1), device=b.device, dtype=torch.float64)
        Z = torch.zeros((n, m), device=b.device, dtype=torch.float64)
        H_he = np.zeros((m + 1, m), dtype=np.float64)
        V[:, 0:1] = r0 / beta
        k_done = 0
        for j in range(m):
            total_it += 1
            z_j = _apply_neumann(torch, Q_csr, V[:, j:j + 1], pre_order)
            Z[:, j:j + 1] = z_j
            w = _spmm_a(torch, Q_csr, z_j).squeeze(1)
            for i in range(j + 1):
                hij = float(torch.dot(w, V[:, i]))
                H_he[i, j] = hij
                w = w - hij * V[:, i]
            hn = float(torch.linalg.vector_norm(w))
            H_he[j + 1, j] = hn
            k_done = j + 1
            if hn < 1e-30:
                break
            V[:, j + 1] = w / hn
            e1 = np.zeros(k_done + 1, dtype=np.float64)
            e1[0] = beta
            y_np, _, _, _ = np.linalg.lstsq(H_he[:k_done + 1, :k_done], e1, rcond=None)
            approx_res = np.linalg.norm(H_he[:k_done + 1, :k_done] @ y_np - e1) / bnorm
            if approx_res <= tol:
                break
        e1 = np.zeros(k_done + 1, dtype=np.float64)
        e1[0] = beta
        y_np, _, _, _ = np.linalg.lstsq(H_he[:k_done + 1, :k_done], e1, rcond=None)
        y_t = torch.as_tensor(y_np, device=b.device, dtype=torch.float64).unsqueeze(1)
        x = x + Z[:, :k_done] @ y_t
        true_rel = float(torch.linalg.vector_norm(b - _spmm_a(torch, Q_csr, x))) / bnorm
        if true_rel <= tol:
            return x, total_it, true_rel, True
    true_rel = float(torch.linalg.vector_norm(b - _spmm_a(torch, Q_csr, x))) / bnorm
    return x, total_it, true_rel, true_rel <= 1e-9


def gpu_solve_absorption(torch, dev, W, end_of, K, tol=1e-11, pre_order=6):
    """GPU sparse absorption solve equivalent to jumplib.Absorption."""
    W = sp.csr_matrix(W, dtype=np.float64)
    n = W.shape[0]
    d = np.asarray(W.sum(1)).ravel()
    end_of = np.asarray(end_of)
    ab = end_of >= 0
    reach = J.reach_any_end(W, end_of)
    idx = np.flatnonzero(~ab & reach & (d > 0))
    H = np.full((n, K), np.nan, dtype=np.float64)
    col_stats = []
    if len(idx):
        Wt = W[idx]
        inv_d = 1.0 / d[idx]
        Q = (sp.diags(inv_d) @ Wt[:, idx]).tocsr()
        Q.sort_indices()
        onehot = sp.csr_matrix((np.ones(int(ab.sum())), (np.flatnonzero(ab), end_of[ab])), shape=(n, K))
        R_rhs = np.asarray((sp.diags(inv_d) @ (Wt @ onehot)).todense(), dtype=np.float64)

        Q_csr = torch.sparse_csr_tensor(
            torch.as_tensor(Q.indptr, device=dev, dtype=torch.int64),
            torch.as_tensor(Q.indices, device=dev, dtype=torch.int64),
            torch.as_tensor(Q.data, device=dev, dtype=torch.float64),
            size=Q.shape,
        )
        # Note: torch.sparse.mm supports 2D @ 2D CSR x dense reliably; run 1-col matrices
        X_sol = np.zeros((len(idx), K), dtype=np.float64)
        for k in range(K):
            b = torch.as_tensor(R_rhs[:, k:k + 1], device=dev, dtype=torch.float64)
            # 1D vector helpers expect shape (n,) for dot, (n,1) for spmm: adapt cleanly
            b1 = b[:, 0]
            # Wrap spmm for 1D vectors
            x, it_bi, rel_bi, ok_bi = _bicgstab_1d(torch, Q_csr, b1, pre_order=pre_order, tol=tol)
            used_gmres = False
            iters, rel = it_bi, rel_bi
            if not ok_bi:
                used_gmres = True
                x, it_gm, rel, _ = _gmres_col(torch, Q_csr, b.clone(), x0=x.unsqueeze(1),
                                              pre_order=pre_order, tol=tol)
                x = x[:, 0]
                iters = it_bi + it_gm
            X_sol[:, k] = x.cpu().numpy()
            col_stats.append(dict(fate_idx=k, iters=iters, rel_res=rel, gmres_fallback=used_gmres))
        H[idx] = X_sol
    H[ab] = np.eye(K, dtype=np.float64)[end_of[ab]]
    mass = H.sum(1)
    with np.errstate(invalid='ignore', divide='ignore'):
        H_out = np.where(mass[:, None] > 0, H / mass[:, None], np.nan)
    return H_out, col_stats


def _bicgstab_1d(torch, Q_csr, b, pre_order=6, tol=1e-11, max_iter=500):
    def mv(v):
        return (v.unsqueeze(1) - torch.sparse.mm(Q_csr, v.unsqueeze(1))).squeeze(1)

    def apply_pre(v):
        if pre_order <= 0:
            return v
        y = v.unsqueeze(1)
        vx = y
        for _ in range(pre_order):
            y = vx + torch.sparse.mm(Q_csr, y)
        return y.squeeze(1)

    bnorm = float(torch.linalg.vector_norm(b))
    if bnorm == 0.0:
        return torch.zeros_like(b), 0, 0.0, True
    x = torch.zeros_like(b)
    r = b.clone()
    r_hat = r.clone()
    rho_prev = torch.tensor(1.0, device=b.device, dtype=torch.float64)
    alpha = torch.tensor(1.0, device=b.device, dtype=torch.float64)
    omega = torch.tensor(1.0, device=b.device, dtype=torch.float64)
    v = torch.zeros_like(b)
    p = torch.zeros_like(b)
    rel = 1.0
    for it in range(1, max_iter + 1):
        rho = torch.dot(r_hat, r)
        if abs(float(rho)) < 1e-30:
            return x, it, rel, False
        if it == 1:
            p = r.clone()
        else:
            if abs(float(omega)) < 1e-30:
                return x, it, rel, False
            beta = (rho / rho_prev) * (alpha / omega)
            p = r + beta * (p - omega * v)
        y = apply_pre(p)
        v = mv(y)
        denom = torch.dot(r_hat, v)
        if abs(float(denom)) < 1e-30:
            return x, it, rel, False
        alpha = rho / denom
        s = r - alpha * v
        if float(torch.linalg.vector_norm(s)) / bnorm <= tol:
            x = x + alpha * y
            res = float(torch.linalg.vector_norm(b - mv(x))) / bnorm
            return x, it, res, res <= tol
        z = apply_pre(s)
        t = mv(z)
        tt = torch.dot(t, t)
        if float(tt) < 1e-30:
            return x, it, float(torch.linalg.vector_norm(s)) / bnorm, False
        omega = torch.dot(t, s) / tt
        x = x + alpha * y + omega * z
        r = s - omega * t
        rho_prev = rho
        rel = float(torch.linalg.vector_norm(r)) / bnorm
        if rel <= tol:
            true_rel = float(torch.linalg.vector_norm(b - mv(x))) / bnorm
            if true_rel <= tol:
                return x, it, true_rel, True
    return x, max_iter, rel, False


def _compare_knn_sets(Dm_gpu, Dm_cpu, pcs):
    """Count cells with different 14-neighbor sets, separating exact distance ties vs non-tie mismatches."""
    n = Dm_gpu.shape[0]
    diff_cells = 0
    ties = 0
    non_ties = 0
    X = np.asarray(pcs, np.float32).astype(np.float64)
    for i in range(n):
        sg = set(Dm_gpu.indices[Dm_gpu.indptr[i]:Dm_gpu.indptr[i + 1]])
        sc = set(Dm_cpu.indices[Dm_cpu.indptr[i]:Dm_cpu.indptr[i + 1]])
        if sg != sc:
            diff_cells += 1
            # Check exact distance tie at boundary
            d_all = np.linalg.norm(X - X[i], axis=1)
            d_all[i] = -1.0
            k_max = max(len(sg), len(sc))
            part = np.sort(d_all)
            d_14 = part[k_max]
            # Count if multiple cells share boundary distance within 1e-12
            if np.sum(np.abs(d_all - d_14) <= 1e-12 * max(1.0, d_14)) > 1:
                ties += 1
            else:
                non_ties += 1
    return dict(total_cells=n, differing_cells=diff_cells, boundary_ties=ties, non_tie_mismatches=non_ties)


def _compare_shares(H_gpu, H_cpu):
    mg = np.isfinite(H_gpu).all(1)
    mc = np.isfinite(H_cpu).all(1)
    same_nan = bool(np.array_equal(mg, mc))
    both = mg & mc
    diff = float(np.abs(H_gpu[both] - H_cpu[both]).max()) if both.any() else float('nan')
    return dict(same_nan=same_nan, cells_compared=int(both.sum()), max_abs_diff=diff)


# ---------------------------------------------------------------------------------------------------------- verify
def verify(core):
    torch, dev, gpu_info = _require_cuda_device()
    os.makedirs(OUT, exist_ok=True)
    # Write setting.json explicitly separating GPU from CPU
    setting = dict(hardware='cuda_gpu', gpu=gpu_info, cpu_baseline_core=core, torch=torch.__version__,
                   deterministic=True, tf32=False, dtype='float64')
    with open(os.path.join(OUT, 'setting.json'), 'w') as fh:
        json.dump(setting, fh, indent=1)

    results = {}
    all_pass = True
    for ds in U.TIER1:
        B = U.load_bundle(PREP, ds)
        full = E16.load_full(ds)
        # 1. Unweighted full snapshot GA
        pcs_full = full['pcs']
        Dm_cpu, _ = U.neighbours_exact(pcs_full)
        H_cpu_full = J.solve(J.sym_binary(Dm_cpu), B['end_of'], len(B['ends'])).H
        torch.cuda.synchronize()
        Dm_gpu = gpu_knn_dm(torch, dev, pcs_full)
        H_gpu1, stats_full = gpu_solve_absorption(torch, dev, J.sym_binary(Dm_gpu), B['end_of'], len(B['ends']))
        torch.cuda.synchronize()
        Dm_gpu2 = gpu_knn_dm(torch, dev, pcs_full)
        H_gpu2, _ = gpu_solve_absorption(torch, dev, J.sym_binary(Dm_gpu2), B['end_of'], len(B['ends']))

        knn_cmp = _compare_knn_sets(Dm_gpu, Dm_cpu, pcs_full)
        cmp_cpu = _compare_shares(H_gpu1, H_cpu_full)
        cmp_stored = _compare_shares(H_gpu1, full['GA'])
        rep_diff = float(np.nanmax(np.abs(H_gpu1 - H_gpu2))) if np.isfinite(H_gpu1).any() else 0.0
        rep_eq = bool(np.array_equal(H_gpu1, H_gpu2, equal_nan=True))
        max_res_full = max(s['rel_res'] for s in stats_full) if stats_full else 0.0

        # 2. Weighted GA-w (fate 0, draw 0, nominal w=5 & exact w=n/k)
        fate0 = B['ends'][0]
        keep, kept, E, read = U.thin_gate(B, full, fate0, 0, 'f0.2')
        kidx = np.flatnonzero(keep)
        inE = np.isin(kept, E)
        pos = np.full(B['n'], -1)
        pos[kidx] = np.arange(len(kidx))
        w_checks = {}
        for mode_name, wt, pca_fn in (
            ('nominal_w5', 5.0, lambda m_: P.pcs(B, kidx, np.round(m_).astype(int), 'fixed')),
            ('exact_nk', E16.exact_weight(len(E))[1], lambda m_: U.pcs_frac(B, kidx, m_)),
        ):
            m = np.ones(B['n'], float)
            m[kept[inE] if mode_name == 'nominal_w5' else kept] = wt
            mk = m[kidx]
            pcs_w = pca_fn(mk)
            Dw_cpu, _ = U.neighbours_exact(pcs_w)
            H_w_cpu = J.solve(TB.weighted_lists(Dw_cpu, mk), B['end_of'][kidx], len(B['ends'])).H
            Dw_gpu = gpu_knn_dm(torch, dev, pcs_w)
            H_w_gpu, stats_w = gpu_solve_absorption(torch, dev, TB.weighted_lists(Dw_gpu, mk),
                                                    B['end_of'][kidx], len(B['ends']))
            knn_w = _compare_knn_sets(Dw_gpu, Dw_cpu, pcs_w)
            cmp_w = _compare_shares(H_w_gpu[pos[read]], H_w_cpu[pos[read]])
            max_rw = max(s['rel_res'] for s in stats_w) if stats_w else 0.0
            w_checks[mode_name] = dict(weight=float(wt), knn=knn_w, shares=cmp_w, max_rel_res=max_rw,
                                       gmres_cols=sum(1 for s in stats_w if s['gmres_fallback']))

        ds_ok = (
            knn_cmp['non_tie_mismatches'] == 0
            and cmp_cpu['same_nan'] and cmp_cpu['max_abs_diff'] < 1e-6
            and cmp_stored['same_nan'] and cmp_stored['max_abs_diff'] < 1e-6
            and rep_eq and max_res_full <= 1e-9
            and all(v['knn']['non_tie_mismatches'] == 0 and v['shares']['same_nan']
                    and v['shares']['max_abs_diff'] < 1e-6 and v['max_rel_res'] <= 1e-9
                    for v in w_checks.values())
        )
        all_pass &= ds_ok
        results[ds] = dict(
            passes=ds_ok,
            full_ga=dict(knn=knn_cmp, vs_cpu=cmp_cpu, vs_stored=cmp_stored, repeat_bit_identical=rep_eq,
                         repeat_max_diff=rep_diff, max_rel_res=max_res_full,
                         gmres_cols=sum(1 for s in stats_full if s['gmres_fallback'])),
            weighted=w_checks,
        )
        print(f"verify {ds:10s}: pass={ds_ok} full_diff={cmp_cpu['max_abs_diff']:.2e} "
              f"non_ties={knn_cmp['non_tie_mismatches']} w5={w_checks['nominal_w5']['shares']['max_abs_diff']:.2e} "
              f"wnk={w_checks['exact_nk']['shares']['max_abs_diff']:.2e}", flush=True)

    out = dict(verify_passed=all_pass, datasets=results)
    with open(os.path.join(OUT, 'verify.json'), 'w') as fh:
        json.dump(out, fh, indent=1)
    return 0 if all_pass else 1


# ------------------------------------------------------------------------------------------------------- benchmark
def _cpu_baseline_child(pcs_path, end_path, k_ends, out_json):
    t0 = time.time()
    pcs = np.load(pcs_path)
    end_of = np.load(end_path)
    t_k0 = time.time()
    Dm, _ = U.neighbours_exact(pcs)
    t_knn = time.time() - t_k0
    t_s0 = time.time()
    H = J.solve(J.sym_binary(Dm), end_of, int(k_ends)).H
    t_solve = time.time() - t_s0
    rss_mib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    out_npy = out_json.replace('.json', '.npy')
    np.save(out_npy, H)
    json.dump(dict(status='OK', knn_s=t_knn, solve_s=t_solve, total_s=t_knn + t_solve, peak_rss_mib=rss_mib),
              open(out_json, 'w'), indent=1)
    return 0


def benchmark(core):
    torch, dev, gpu_info = _require_cuda_device()
    os.makedirs(os.path.join(OUT, 'bench_tmp'), exist_ok=True)
    # 12k bundles + available true-size bundles from E18
    targets = [(f'12k_{ds}', U.load_bundle(PREP, ds)) for ds in U.TIER1]
    import e18_fullsize as E18  # noqa: E402
    for ds in ('cordblood', 'crest', 'ctm_lsk', 'cytokine', 'invivo', 'ctm_iep'):
        bd = E18.bundle_dir(ds)
        if os.path.exists(os.path.join(bd, 'meta.json')):
            targets.append((f'full_{ds}', E18.load_full_bundle(ds)))

    env_cpu = PU.contract_env(1)
    rows = []
    for label, B in targets:
        n = int(B['n'])
        # Obtain 50 PCs once on CPU or reuse full.npz if present
        if label.startswith('12k_'):
            pcs = E16.load_full(label[4:])['pcs']
        elif os.path.exists(os.path.join(E18.bundle_dir(label[5:]), 'full.npz')):
            pcs = np.load(os.path.join(E18.bundle_dir(label[5:]), 'full.npz'))['pcs']
        else:
            pcs = P.pcs(B, np.arange(n), np.ones(n, int), 'fixed')

        # GPU timing (warm up once on first item cleanly, reset peak memory)
        torch.cuda.reset_peak_memory_stats(dev)
        torch.cuda.synchronize()
        tg0 = time.time()
        Dm_g = gpu_knn_dm(torch, dev, pcs)
        torch.cuda.synchronize()
        tg_knn = time.time() - tg0
        ts0 = time.time()
        H_g, st = gpu_solve_absorption(torch, dev, J.sym_binary(Dm_g), B['end_of'], len(B['ends']))
        torch.cuda.synchronize()
        tg_solve = time.time() - ts0
        vram_mib = torch.cuda.max_memory_allocated(dev) / 1024**2

        # CPU 1-thread baseline in isolated taskset child
        pcs_p = os.path.join(OUT, 'bench_tmp', f'{label}_pcs.npy')
        end_p = os.path.join(OUT, 'bench_tmp', f'{label}_end.npy')
        res_j = os.path.join(OUT, 'bench_tmp', f'{label}_cpu.json')
        np.save(pcs_p, np.asarray(pcs, np.float32))
        np.save(end_p, B['end_of'])
        import subprocess
        rc = subprocess.run(
            ['taskset', '-c', str(core), sys.executable, '-I', '-B', os.path.abspath(__file__),
             'cpu-child', pcs_p, end_p, str(len(B['ends'])), res_j],
            env=env_cpu,
        ).returncode
        if rc == 0 and os.path.exists(res_j):
            cpu_info = json.load(open(res_j))
            H_c = np.load(res_j.replace('.json', '.npy'))
            cmp = _compare_shares(H_g, H_c)
            speedup = cpu_info['total_s'] / max(tg_knn + tg_solve, 1e-6)
        else:
            cpu_info = dict(status=f'FAILED/OOM_rc_{rc}', knn_s=None, solve_s=None, total_s=None, peak_rss_mib=None)
            cmp = dict(same_nan=None, max_abs_diff=None)
            speedup = None
        row = dict(
            label=label, n=n,
            gpu_knn_s=round(tg_knn, 4), gpu_solve_s=round(tg_solve, 4), gpu_total_s=round(tg_knn + tg_solve, 4),
            gpu_vram_mib=round(vram_mib, 1),
            gpu_max_rel_res=max(s['rel_res'] for s in st) if st else 0.0,
            cpu=cpu_info, speedup=round(speedup, 2) if speedup else None, share_cmp=cmp,
        )
        rows.append(row)
        print(f"bench {label:16s} (N={n:6d}): GPU {row['gpu_total_s']:.2f}s (VRAM {vram_mib:.0f} MiB) | "
              f"CPU {cpu_info['total_s']}s | speedup={row['speedup']}x | diff={cmp['max_abs_diff']}", flush=True)

    verify_data = json.load(open(os.path.join(OUT, 'verify.json'))) if os.path.exists(os.path.join(OUT, 'verify.json')) else {}
    analysis = dict(made=time.strftime('%Y-%m-%d %H:%M:%S'), gpu=gpu_info, verify=verify_data, benchmark=rows)
    with open(os.path.join(OUT, 'analysis.json'), 'w') as fh:
        json.dump(analysis, fh, indent=1)

    lines = ['# GPU Check Report (Deterministic Exact k-NN + Sparse Absorption)', '',
             f"GPU: `{gpu_info['name']}` (`CUDA_VISIBLE_DEVICES={gpu_info['cuda_visible_devices']}`) | "
             f"Verify gate passed: **{verify_data.get('verify_passed')}**", '',
             '| dataset | N | CPU kNN+solve (s) | GPU kNN+solve (s) | speed-up | GPU VRAM (MiB) | CPU RSS (MiB) | max diff | max rel res |',
             '|---|---|---|---|---|---|---|---|---|']
    for r in rows:
        ct = f"{r['cpu']['total_s']:.2f}" if r['cpu']['total_s'] is not None else r['cpu']['status']
        cr = f"{r['cpu']['peak_rss_mib']:.0f}" if r['cpu']['peak_rss_mib'] is not None else '—'
        df = f"{r['share_cmp']['max_abs_diff']:.2e}" if r['share_cmp']['max_abs_diff'] is not None else '—'
        sp_s = f"{r['speedup']:.1f}x" if r['speedup'] is not None else '—'
        lines.append(
            f"| {r['label']} | {r['n']} | {ct} | {r['gpu_total_s']:.2f} ({r['gpu_knn_s']:.2f}+{r['gpu_solve_s']:.2f}) | "
            f"{sp_s} | {r['gpu_vram_mib']:.0f} | {cr} | {df} | {r['gpu_max_rel_res']:.2e} |")
    with open(os.path.join(OUT, 'REPORT.md'), 'w') as fh:
        fh.write('\n'.join(lines) + '\n')
    return 0


def main(argv):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='act', required=True)
    for act in ('verify', 'benchmark'):
        p = sub.add_parser(act)
        p.add_argument('--core', type=int, default=48)
    pc = sub.add_parser('cpu-child')
    pc.add_argument('pcs_path')
    pc.add_argument('end_path')
    pc.add_argument('k_ends', type=int)
    pc.add_argument('out_json')
    a = ap.parse_args(argv)
    if a.act == 'verify':
        return verify(a.core)
    if a.act == 'benchmark':
        return benchmark(a.core)
    if a.act == 'cpu-child':
        return _cpu_baseline_child(a.pcs_path, a.end_path, a.k_ends, a.out_json)
    return 2


if __name__ == '__main__':
    raise SystemExit(main(sys.argv[1:]))
