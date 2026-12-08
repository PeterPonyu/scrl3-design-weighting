"""E21: The list cut when one cell weighs more than k - 1 (B4 Part 2).

Implements results/prep/E21/PLAN.md (exploratory; does not alter test_b.py or the locked estimator):
  verify   Exact bit-for-bit acceptance checks:
             (1) mathematical invariants for variants F, M5, U and unit-weight identity;
             (2) simulations: L reproduces e19_failure_map's GA, twin and GA-w (alpha=1.0) bit-for-bit
                 on representative (sim, f, k) cells (and stored E19 units if on disk), plus full 20-sim
                 cross-check of (f=0.02, k=15) against results/prep/E19_failure_map/analysis.json;
             (3) real data: L at f=0.2, draws 0 and 1, reproduces results/prep/E1/GA/ stored units
                 (nominal weights) bit-for-bit;
             (4) fate inclusion/exclusion audit at f in {0.02, 0.05} (keeping fates with >= 3 kept cells).
  run      Executes both the full simulation grid (Design A, f in {0.02, 0.05, 0.1, 0.2}, k in {10, 15, 30},
           20 sims x 20 draws x 4 variants L/F/M5/U) and the real-data descriptive arm (f in {0.02, 0.05},
           6 tier-1 datasets, exact neighbours, nominal weights, draws 0-5, 4 variants), under
           parallel_units.CONTRACT (1 worker per core, 1 thread per worker), bounded by --max-gib.
  analyse  Scores all simulation and real-data tasks, cross-checks all 12 (f, k) cells of L against
           E19_failure_map/analysis.json, evaluates the pre-specified boundary-repair reading rule, lists
           excluded real-data fates, writes analysis.json and REPORT.md, and draws e21_list_cut.{svg,png}
           plus e21_list_cut.provenance.tsv (Arial, black text).

Run with the pinned matrix interpreter:
  ../external-envs/env/matrix/bin/python -I -B code/e21_list_cut.py verify
"""
import argparse
import fcntl
import glob
import json
import multiprocessing as mp
import os
import resource
import socket
import subprocess
import sys
import time
import warnings

import numpy as np
import scipy.sparse as sp

warnings.filterwarnings('ignore', category=FutureWarning)
warnings.filterwarnings('ignore', message='pkg_resources is deprecated')

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..'))
PREP = os.path.join(ROOT, 'results', 'prep')
OUT = os.path.join(PREP, 'E21')
E19_DIR = os.path.join(PREP, 'E19_failure_map')
E1_GA_DIR = os.path.join(PREP, 'E1', 'GA')

VARIANTS = ('L', 'F', 'M5', 'U')
CANDIDATES = ('F', 'M5', 'U')
SIM_FS = (0.02, 0.05, 0.1, 0.2)
SIM_KS = (10, 15, 30)
R_SIM = 20

REAL_FS = (0.02, 0.05)
REAL_K = 15
R_REAL = 6
MIN_KEPT_REAL = 3

# Reading rule thresholds (pre-specified in PLAN.md / B4 Part 2)
RULE_MIN_WINS = 15        # out of 20 sims at BOTH f=0.02 and f=0.05 at EVERY k
RULE_F02_TOL = 0.01       # |mean e_S(v) - mean e_S(L)| <= 0.01 and |mean q(v) - mean q(L)| <= 0.01 at f=0.2

sys.path.insert(0, HERE)
import e19_failure_map as E19  # noqa: E402
import jumplib as J  # noqa: E402
import parallel_units as PU  # noqa: E402
import prep_units as U  # noqa: E402
import protocol_b as P  # noqa: E402
import protocol_confirm as PC  # noqa: E402
import protocol_synthetic as PS  # noqa: E402
import test_b as TB  # noqa: E402


def say(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {text}"
    print(line, flush=True)
    with open(path, 'a') as fh:
        fh.write(line + '\n')


def peak_rss_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


# ---------------------------------------------------------------------------------------------- list variants
def _sorted_pos_nbrs(Dm, i):
    """Row i's positive-distance neighbours sorted ascending by distance (stable), matching test_b.weighted_lists."""
    js = Dm.indices[Dm.indptr[i]:Dm.indptr[i + 1]]
    ds = Dm.data[Dm.indptr[i]:Dm.indptr[i + 1]]
    o = np.argsort(ds, kind='stable')
    js = js[o]
    return js[ds[o] > 0]


def lists_L(Dm, m, k=15):
    """Variant L (locked): test_b.weighted_lists unchanged."""
    return TB.weighted_lists(Dm, m, k=k)


def lists_F(Dm, m, k=15):
    """Variant F (fractional last neighbour): L's lists and symmetrized support, but in each row i,
    the weight of i's own last listed neighbour j becomes min(m_j, (k - 1) - sum of weights of i's
    earlier listed neighbours), so row i's own listed weight totals k - 1 whenever total available >= k - 1."""
    Dm = Dm.tocsr()
    m = np.asarray(m, dtype=float)
    rows, cols = [], []
    last_rows, last_cols, last_vals = [], [], []
    target = float(k - 1)
    for i in range(Dm.shape[0]):
        js = _sorted_pos_nbrs(Dm, i)
        if len(js) == 0:
            continue
        cum = np.cumsum(m[js])
        r = int(np.searchsorted(cum, k - 1)) + 1
        js = js[:r]
        rows.append(np.full(len(js), i, dtype=np.int64))
        cols.append(js)
        s_prev = float(cum[len(js) - 2]) if len(js) >= 2 else 0.0
        j_last = int(js[-1])
        w_last = min(float(m[j_last]), target - s_prev)
        last_rows.append(i)
        last_cols.append(j_last)
        last_vals.append(w_last)
    if rows:
        r_arr = np.concatenate(rows)
        c_arr = np.concatenate(cols)
    else:
        r_arr = np.array([], dtype=np.int64)
        c_arr = np.array([], dtype=np.int64)
    A = sp.csr_matrix((np.ones(len(r_arr)), (r_arr, c_arr)), shape=Dm.shape)
    A = ((A + A.T) > 0).astype(float).tocsr()
    W = (A @ sp.diags(m)).tocsr()
    W.sort_indices()
    for i, j, wl in zip(last_rows, last_cols, last_vals):
        st, en = W.indptr[i], W.indptr[i + 1]
        pos = st + int(np.searchsorted(W.indices[st:en], j))
        assert pos < en and W.indices[pos] == j
        W.data[pos] = wl
    return W


def lists_M5(Dm, m, k=15, floor=5):
    """Variant M5 (floor of five): L's cut, but never fewer than 5 distinct positive-distance neighbours."""
    Dm = Dm.tocsr()
    m = np.asarray(m, dtype=float)
    rows, cols = [], []
    for i in range(Dm.shape[0]):
        js = _sorted_pos_nbrs(Dm, i)
        if len(js) == 0:
            continue
        cum = np.cumsum(m[js])
        r = max(int(floor), int(np.searchsorted(cum, k - 1)) + 1)
        js = js[:r]
        rows.append(np.full(len(js), i, dtype=np.int64))
        cols.append(js)
    if rows:
        r_arr = np.concatenate(rows)
        c_arr = np.concatenate(cols)
    else:
        r_arr = np.array([], dtype=np.int64)
        c_arr = np.array([], dtype=np.int64)
    A = sp.csr_matrix((np.ones(len(r_arr)), (r_arr, c_arr)), shape=Dm.shape)
    A = ((A + A.T) > 0).astype(float).tocsr()
    return (A @ sp.diags(m)).tocsr()


def lists_U(Dm, m, k=15):
    """Variant U (unweighted lists): plain k nearest neighbours (sym_binary), weights in the walk only."""
    A = J.sym_binary(Dm)
    return (A @ sp.diags(np.asarray(m, dtype=float))).tocsr()


LIST_BUILDERS = {
    'L': lists_L,
    'F': lists_F,
    'M5': lists_M5,
    'U': lists_U,
}


def build_walk_matrix(variant, Dm, m, k=15):
    return LIST_BUILDERS[variant](Dm, m, k=k)


# ---------------------------------------------------------------------------------------------- simulation arm
def sim_full_path(sim):
    return os.path.join(OUT, 'sim', 'full', f'{sim}.npz')


def sim_task_path(sim, f, k):
    return os.path.join(OUT, 'sim', 'units', sim, f'A_f{f:g}_k{k}.npz')


def compute_sim_full_data(B):
    """Full-snapshot GA shares at k in SIM_KS, identical to e19_failure_map.ensure_full without writing to E19."""
    pcs = E19.weighted_sim_pcs(B['X'], np.arange(B['n']), np.ones(B['n'], float))
    data = {}
    for k in SIM_KS:
        Dm, _ = E19.neighbours_k(pcs, k)
        data[f'k{k}'] = J.solve(J.sym_binary(Dm), B['end_of'], len(B['ends'])).H
    return data


def ensure_sim_full(sim):
    fp = sim_full_path(sim)
    if os.path.exists(fp):
        return dict(np.load(fp, allow_pickle=False))
    B = PS.bundle(sim)
    data = compute_sim_full_data(B)
    os.makedirs(os.path.dirname(fp), exist_ok=True)
    tmp = f"{fp}.{os.getpid()}.partial.npz"
    np.savez_compressed(tmp, **data)
    os.replace(tmp, fp)
    return data


def eval_sim_task(B, full_data, sim, f, k, variants=VARIANTS):
    """Run Design A, all 3 fates, R=20 draws for (sim, f, k) at true weight w = 1/f across variants."""
    full_GA = full_data[f'k{k}']
    groups = P.design_groups(B, 'A')
    K_ends = len(B['ends'])
    w = float(1.0 / f)
    arrays = {}
    for g in groups:
        read_ref = None
        ga_list, tw_list = [], []
        gaw_lists = {v: [] for v in variants}
        for s in range(R_SIM):
            u = dict(design='A', group=g, f=f, draw=s)
            keep, kept, read = P.thin(B, u)
            if read_ref is None:
                read_ref = read
            kidx = np.flatnonzero(keep)
            pos = np.full(B['n'], -1)
            pos[kidx] = np.arange(len(kidx))
            # Unweighted GA
            pcs_u = E19.weighted_sim_pcs(B['X'], kidx, np.ones(len(kidx), float))
            Dm_u, _ = E19.neighbours_k(pcs_u, k)
            H_u = J.solve(J.sym_binary(Dm_u), B['end_of'][kidx], K_ends).H
            ga_list.append(H_u[pos[read]])
            # Twin GA
            tk = P.twin_keep(B, u, int(keep.sum()), read)
            tidx = np.flatnonzero(tk)
            tpos = np.full(B['n'], -1)
            tpos[tidx] = np.arange(len(tidx))
            pcs_t = E19.weighted_sim_pcs(B['X'], tidx, np.ones(len(tidx), float))
            Dm_t, _ = E19.neighbours_k(pcs_t, k)
            H_t = J.solve(J.sym_binary(Dm_t), B['end_of'][tidx], K_ends).H
            tw_list.append(H_t[tpos[read]])
            # Weighted PCA + k-NN computed once; all variants share Dm_w and mk
            m = np.ones(B['n'], float)
            m[kept] = w
            mk = m[kidx]
            pcs_w = E19.weighted_sim_pcs(B['X'], kidx, mk)
            Dm_w, _ = E19.neighbours_k(pcs_w, k)
            end_k = B['end_of'][kidx]
            for v in variants:
                W_v = build_walk_matrix(v, Dm_w, mk, k=k)
                H_v = J.solve(W_v, end_k, K_ends).H
                gaw_lists[v].append(H_v[pos[read]])
        key_g = g.replace('/', '_')
        arrays[f'{key_g}__read'] = read_ref
        arrays[f'{key_g}__full'] = full_GA[read_ref]
        arrays[f'{key_g}__xtrue'] = B['x_true'][read_ref]
        arrays[f'{key_g}__GA'] = np.array(ga_list)
        arrays[f'{key_g}__twin'] = np.array(tw_list)
        for v in variants:
            arrays[f'{key_g}__GAw_{v}'] = np.array(gaw_lists[v])
    return arrays


def sim_tasks_all():
    # Heaviest k=30 first to eliminate tail stragglers across workers
    return [(sim, f, k) for k in (30, 15, 10) for f in SIM_FS for sim in TB.SIMS]


# ---------------------------------------------------------------------------------------------- real-data arm
def fate_safe(fate):
    return fate.replace('/', '_')


def real_task_path(ds, f, fate, draw):
    return os.path.join(OUT, 'real', ds, f'f{f:g}', f'A_{fate_safe(fate)}_{f:g}_{draw}.npz')


def real_fate_eligibility(bundles=None):
    """For each tier-1 dataset and f in REAL_FS, list included (n_kept >= 3) and excluded fates."""
    out = {}
    for ds in U.TIER1:
        B = bundles[ds] if bundles and ds in bundles else U.load_bundle(PREP, ds)
        ds_rec = {}
        for f in REAL_FS:
            inc, exc = [], []
            for fate in B['ends']:
                E, _ = U.gate_cells(B, None, fate, None)
                n_end = int(len(E))
                n_kept = int(round(f * n_end))
                entry = dict(fate=fate, n_end=n_end, n_kept=n_kept)
                if n_kept >= MIN_KEPT_REAL:
                    inc.append(entry)
                else:
                    exc.append(entry)
            ds_rec[f'{f:g}'] = dict(
                included=inc,
                excluded=exc,
                n_included=len(inc),
                n_excluded=len(exc),
                n_total=len(B['ends']),
            )
        out[ds] = ds_rec
    return out


def thin_real(B, fate, draw, f):
    """Exact thinning mask matching prep_units.thin_gate (extra=None) and protocol_b.thin for Design A."""
    E, _ = U.gate_cells(B, None, fate, None)
    rng = np.random.default_rng(P.seed_of(B['name'], 'A', fate, draw))
    kept = rng.permutation(E)[:int(round(f * len(E)))]
    keep = np.ones(B['n'], bool)
    keep[E] = False
    keep[kept] = True
    read = np.asarray(B['scored'])
    assert keep[read].all()
    return keep, kept, E, read


def eval_real_unit(B, f, fate, draw, variants=VARIANTS):
    """Compute GA, twin, and all variants L/F/M5/U on a real-data unit with exact neighbours & nominal weights."""
    keep, kept, E, read = thin_real(B, fate, draw, f)
    kidx = np.flatnonzero(keep)
    K_ends = len(B['ends'])
    end_k = B['end_of'][kidx]
    w_nom = int(round(1.0 / f))
    assert abs(w_nom * f - 1.0) < 1e-9, f'non-integer nominal weight for f={f}'
    pos = np.full(B['n'], -1)
    pos[kidx] = np.arange(len(kidx))

    # Unweighted GA
    pc0 = P.pcs(B, kidx, np.ones(len(kidx), int), 'fixed')
    Dm0, _ = U.neighbours_exact(pc0)
    H_ga = J.solve(J.sym_binary(Dm0), end_k, K_ends).H

    # Twin GA
    u_meta = dict(design='A', group=fate, f=f, draw=draw)
    tk = P.twin_keep(B, u_meta, int(keep.sum()), read)
    tidx = np.flatnonzero(tk)
    tpos = np.full(B['n'], -1)
    tpos[tidx] = np.arange(len(tidx))
    pc_t = P.pcs(B, tidx, np.ones(len(tidx), int), 'fixed')
    Dm_t, _ = U.neighbours_exact(pc_t)
    H_tw = J.solve(J.sym_binary(Dm_t), B['end_of'][tidx], K_ends).H

    # Weighted PCA (exact E1 replication) + exact 15-NN computed once; shared across all 4 variants
    m = np.ones(B['n'], int)
    m[kept] = w_nom
    mk_int = m[kidx]
    mk_flt = mk_int.astype(float)
    pcw = P.pcs(B, kidx, mk_int, 'fixed')
    Dw, _ = U.neighbours_exact(pcw)

    out = dict(
        keep=keep,
        read=read,
        twin_keep=tk,
        GA=H_ga[pos[read]],
        twin=H_tw[tpos[read]],
        weight=np.float64(w_nom),
        n_end=np.int64(len(E)),
        n_kept=np.int64(len(kept)),
    )
    for v in variants:
        W_v = build_walk_matrix(v, Dw, mk_flt, k=REAL_K)
        H_v = J.solve(W_v, end_k, K_ends).H
        out[f'GAw_{v}'] = H_v[pos[read]]
    return out


REAL_DS_ORDER = ('ctm_iep', 'crest', 'cytokine', 'ctm_lsk', 'cordblood', 'invivo')


def real_tasks_all(elig=None):
    if elig is None:
        elig = real_fate_eligibility()
    tasks = []
    # Heaviest dataset first (ctm_iep ~90s/unit), grouped by dataset so round-robin workers hold 1 dataset at a time
    for ds in REAL_DS_ORDER:
        for f in REAL_FS:
            for item in elig[ds][f'{f:g}']['included']:
                for draw in range(R_REAL):
                    tasks.append((ds, f, item['fate'], draw))
    return tasks


# ---------------------------------------------------------------------------------------------- scoring helpers
def score_sim_arrays(z, variants=VARIANTS):
    """Score one (sim, f, k) dict of arrays across variants using E19's exact definitions."""
    groups = sorted({key.rsplit('__', 1)[0] for key in z})
    out_by_var = {}
    for v in variants:
        wkey = f'GAw_{v}'
        per = {}
        dist_vals = {'GA': [], 'twin': [], wkey: []}
        dropped_total = 0
        for g in groups:
            ref = z[f'{g}__full']
            xt = z[f'{g}__xtrue']
            A_ga = z[f'{g}__GA']
            A_tw = z[f'{g}__twin']
            A_gw = z[f'{g}__{wkey}']
            ok = np.isfinite(ref).all(1)
            for A_ in (A_ga, A_tw, A_gw):
                ok &= np.isfinite(A_).all(axis=(0, 2))
            dropped_total += int((~ok).sum())
            terms = {}
            for est, A_ in (('GA', A_ga), ('twin', A_tw), ('GA-w', A_gw)):
                c, nz = P.cell_terms(A_, ref, ok)
                Cj, Nj, _, _ = P.jack_pairs(A_, ref, ok)
                terms[est] = dict(ok=ok, c=c, n=nz, Cj=Cj, Nj=Nj)
                d_val = float(((A_[:, ok].mean(0) - xt[ok]) ** 2).sum(1).mean() - nz.mean() / R_SIM)
                dist_vals[wkey if est == 'GA-w' else est].append(d_val)
            per[g] = dict(terms=terms)
        rules = P.rules_on_design(dict(ends=groups, kind='sim'), groups, per, 'A')
        m = rules['means']
        gaw = rules['GA-w']
        d_tw = float(np.mean(dist_vals['twin']))
        d_gw = float(np.mean(dist_vals[wkey]))
        r_val = float((d_gw - d_tw) / d_tw) if d_tw > 0 else float('nan')
        c_tw = m['twin']['C']
        excess = float(m['GA']['C'] / c_tw) if c_tw > 0 else float('nan')
        out_by_var[v] = dict(
            guard=bool(rules['guard']['holds']),
            e_S=float(gaw['e_S']['value']),
            q=float(gaw['q']['value']),
            r=r_val,
            excess_shift=excess,
            C_GA=float(m['GA']['C']),
            C_GAw=float(m['GA-w']['C']),
            C_twin=float(c_tw),
            N_GA=float(m['GA']['N']),
            N_GAw=float(m['GA-w']['N']),
            cells_dropped=int(dropped_total),
        )
    return out_by_var


def aggregate_sim_cell(recs):
    """Aggregate 20 simulation records identically to e19_failure_map.analyse."""
    guards = sum(1 for r in recs if r['guard'])
    es_vals = np.array([r['e_S'] for r in recs], float)
    q_vals = np.array([r['q'] for r in recs if np.isfinite(r['q']) and r['C_GA'] > r['C_GAw']], float)
    r_vals = np.array([r['r'] for r in recs if np.isfinite(r['r'])], float)
    ex_vals = np.array([r['excess_shift'] for r in recs if np.isfinite(r['excess_shift'])], float)
    es_up = float(PC.t_upper(es_vals)) if len(es_vals) >= 2 else float('nan')
    q_up = float(PC.t_upper(q_vals)) if len(q_vals) >= 2 else float('nan')
    es_tci = PS.tci(es_vals) if len(es_vals) >= 2 else dict(mean=float(np.nanmean(es_vals)), ci95=[float('nan'), float('nan')], n=len(es_vals))
    r_tci = PS.tci(r_vals) if len(r_vals) >= 2 else dict(mean=float('nan'), ci95=[float('nan'), float('nan')], n=len(r_vals))
    rule_s = bool(guards >= 14 and np.isfinite(es_up) and es_vals.mean() <= P.RULE_S[0] and es_up < P.RULE_S[1])
    rule_p = bool(rule_s and np.isfinite(q_up) and q_up < P.RULE_P_UPPER)
    return dict(
        seeds=len(recs),
        guard_pass=int(guards),
        e_S=dict(
            mean=float(es_vals.mean()),
            sd=float(es_vals.std(ddof=1)) if len(es_vals) >= 2 else float('nan'),
            median=float(np.median(es_vals)),
            min=float(np.min(es_vals)),
            max=float(np.max(es_vals)),
            ci95=es_tci['ci95'],
            upper=es_up,
            per_sim=[float(x) for x in es_vals],
        ),
        q=dict(
            mean=float(q_vals.mean()) if len(q_vals) else float('nan'),
            sd=float(q_vals.std(ddof=1)) if len(q_vals) >= 2 else float('nan'),
            upper=q_up,
            n_pos=int(len(q_vals)),
            per_sim=[float(r['q']) for r in recs],
        ),
        r=dict(
            mean=float(r_vals.mean()) if len(r_vals) else float('nan'),
            sd=float(r_vals.std(ddof=1)) if len(r_vals) >= 2 else float('nan'),
            ci95=r_tci['ci95'],
            upper=float(PC.t_upper(r_vals)) if len(r_vals) >= 2 else float('nan'),
            per_sim=[float(r['r']) for r in recs],
        ),
        excess_shift_mean=float(ex_vals.mean()) if len(ex_vals) else float('nan'),
        cells_dropped_total=int(sum(r['cells_dropped'] for r in recs)),
        rule_S=rule_s,
        rule_P=rule_p,
        pass_SP=bool(rule_s and rule_p),
    )


def e19_summary_lookup():
    """Load Design A, alpha=1.0 cell summaries from results/prep/E19_failure_map/analysis.json."""
    path = os.path.join(E19_DIR, 'analysis.json')
    if not os.path.exists(path):
        return {}
    data = json.load(open(path))
    out = {}
    for row in data['grid']:
        if row['design'] == 'A' and row['alpha'] == 1.0:
            out[(int(row['k']), float(row['f']))] = row
    return out


# ---------------------------------------------------------------------------------------------- verify
def check_list_invariants(Dm, m, k, label):
    """Exhaustively check mathematical invariants of L, F, M5, U on a given (Dm, m, k)."""
    Dm = Dm.tocsr()
    m = np.asarray(m, dtype=float)
    n = Dm.shape[0]
    W_L = lists_L(Dm, m, k=k)
    W_F = lists_F(Dm, m, k=k)
    W_M5 = lists_M5(Dm, m, k=k)
    W_U = lists_U(Dm, m, k=k)

    # 1. F has identical sparsity support to L
    sup_L = (W_L != 0).astype(np.int8)
    sup_F = (W_F != 0).astype(np.int8)
    f_support_eq = ((sup_L != sup_F).nnz == 0)

    # 2. Check every row i for F's listed weight sum, F's earlier/reverse weights, and M5's min count
    W_F_csr = W_F.tocsr()
    W_L_csr = W_L.tocsr()
    max_f_sum_err = 0.0
    max_f_other_err = 0.0
    n_rows_capped = 0
    n_rows_ge_k1 = 0
    n_rows_lt_k1 = 0
    m5_min_kept = None
    m5_min_shortfall = 0
    m5_all_distinct = True
    m5_rows_A, m5_cols_A = [], []
    for i in range(n):
        js = _sorted_pos_nbrs(Dm, i)
        if len(js) == 0:
            continue
        cum = np.cumsum(m[js])
        r_L = int(np.searchsorted(cum, k - 1)) + 1
        js_L = js[:r_L]
        # Row lookup in W_F
        row_idx = W_F_csr.indices[W_F_csr.indptr[i]:W_F_csr.indptr[i + 1]]
        row_dat = W_F_csr.data[W_F_csr.indptr[i]:W_F_csr.indptr[i + 1]]
        f_map = dict(zip(row_idx.tolist(), row_dat.tolist()))
        listed_sum = sum(f_map[int(j)] for j in js_L)
        total_avail = float(cum[-1])
        if total_avail >= k - 1:
            n_rows_ge_k1 += 1
            err = abs(listed_sum - float(k - 1))
        else:
            n_rows_lt_k1 += 1
            err = abs(listed_sum - total_avail)
        max_f_sum_err = max(max_f_sum_err, err)
        if f_map[int(js_L[-1])] < m[int(js_L[-1])] - 1e-12:
            n_rows_capped += 1
        # Every entry in row i EXCEPT i's own last listed neighbour must equal W_L[i, j]
        j_last = int(js_L[-1])
        l_idx = W_L_csr.indices[W_L_csr.indptr[i]:W_L_csr.indptr[i + 1]]
        l_dat = W_L_csr.data[W_L_csr.indptr[i]:W_L_csr.indptr[i + 1]]
        for jj, lv in zip(l_idx.tolist(), l_dat.tolist()):
            if jj != j_last:
                max_f_other_err = max(max_f_other_err, abs(f_map[jj] - lv))
        # M5 checks
        r_M5 = max(5, r_L)
        js_M5 = js[:r_M5]
        expected_min = min(5, len(js))
        if len(js_M5) < expected_min:
            m5_min_shortfall += 1
        if len(js) >= 5:
            m5_min_kept = len(js_M5) if m5_min_kept is None else min(m5_min_kept, len(js_M5))
        if len(set(js_M5.tolist())) != len(js_M5) or (js_M5 == i).any():
            m5_all_distinct = False
        m5_rows_A.append(np.full(len(js_M5), i, dtype=np.int64))
        m5_cols_A.append(js_M5)

    # Check M5 matrix exact construction
    A_m5 = sp.csr_matrix((np.ones(sum(len(x) for x in m5_rows_A)),
                          (np.concatenate(m5_rows_A), np.concatenate(m5_cols_A))), shape=Dm.shape)
    A_m5 = ((A_m5 + A_m5.T) > 0).astype(float).tocsr()
    W_M5_ref = (A_m5 @ sp.diags(m)).tocsr()
    m5_exact = ((W_M5 - W_M5_ref).nnz == 0)

    # 3. U exact k-NN check
    A_u_ref = J.sym_binary(Dm)
    W_U_ref = (A_u_ref @ sp.diags(m)).tocsr()
    u_support_eq = (((W_U != 0).astype(np.int8) != (A_u_ref != 0).astype(np.int8)).nnz == 0)
    u_exact = ((W_U - W_U_ref).nnz == 0)

    # 4. Unit-weight identity check (m = 1 everywhere -> L == F == M5 == U == sym_binary(Dm))
    ones = np.ones(n, dtype=float)
    W_ref1 = J.sym_binary(Dm)
    unit_id = {}
    for v in VARIANTS:
        Wv1 = build_walk_matrix(v, Dm, ones, k=k)
        unit_id[v] = bool((Wv1 - W_ref1).nnz == 0)

    ok = bool(
        f_support_eq
        and max_f_sum_err <= 1e-12
        and max_f_other_err == 0.0
        and m5_min_shortfall == 0
        and m5_all_distinct
        and (m5_min_kept is None or m5_min_kept >= 5)
        and m5_exact
        and u_support_eq
        and u_exact
        and all(unit_id.values())
    )
    return dict(
        label=label,
        n=int(n),
        k=int(k),
        ok=ok,
        F=dict(
            support_eq_L=bool(f_support_eq),
            max_listed_weight_sum_err=float(max_f_sum_err),
            max_non_last_entry_err=float(max_f_other_err),
            rows_ge_k_minus_1=int(n_rows_ge_k1),
            rows_lt_k_minus_1=int(n_rows_lt_k1),
            rows_capped=int(n_rows_capped),
        ),
        M5=dict(
            min_distinct_nbrs_when_avail_ge_5=int(m5_min_kept) if m5_min_kept is not None else None,
            shortfall_rows=int(m5_min_shortfall),
            all_distinct_non_self=bool(m5_all_distinct),
            matrix_exact=bool(m5_exact),
        ),
        U=dict(
            support_eq_sym_binary=bool(u_support_eq),
            matrix_exact=bool(u_exact),
        ),
        unit_weight_identity=unit_id,
    )


def _verify_invariants_child(out_file):
    """Run mathematical invariant tests on synthetic edge cases and real simulation graphs."""
    results = []
    # Synthetic edge case: rows with total_weight < k-1, exact ties, self/zero distance, fractional weights
    rng = np.random.default_rng(42)
    n_syn = 30
    rows, cols, vals = [], [], []
    for i in range(n_syn):
        # First 5 rows have only 3 positive neighbours (total weight < k-1 when m=1 or < 5 for M5)
        deg = 3 if i < 5 else 9
        nbrs = [j for j in range(n_syn) if j != i][:deg]
        dists = np.linspace(0.1, 1.0, deg)
        if i == 10:
            dists[2] = dists[1]  # tie in distance
        rows.extend([i] * deg)
        cols.extend(nbrs)
        vals.extend(dists.tolist())
        # Add explicit zero-distance self entry to test ds > 0 filtering
        rows.append(i)
        cols.append(i)
        vals.append(0.0)
    Dm_syn = sp.csr_matrix((vals, (rows, cols)), shape=(n_syn, n_syn))
    m_int = np.ones(n_syn, float)
    m_int[rng.choice(n_syn, 4, replace=False)] = 50.0
    m_frac = np.ones(n_syn, float)
    m_frac[rng.choice(n_syn, 5, replace=False)] = 5.37
    results.append(check_list_invariants(Dm_syn, m_int, k=10, label='synthetic_edge_m50_k10'))
    results.append(check_list_invariants(Dm_syn, m_frac, k=10, label='synthetic_edge_mfrac_k10'))

    # Real simulation Dm_w graphs across (f, k) boundary regimes
    B = PS.bundle('M100_K3_s025_r0')
    for f, k in ((0.02, 10), (0.05, 15), (0.2, 30)):
        u = dict(design='A', group='F0', f=f, draw=0)
        keep, kept, _ = P.thin(B, u)
        kidx = np.flatnonzero(keep)
        m = np.ones(B['n'], float)
        m[kept] = float(1.0 / f)
        mk = m[kidx]
        pcs_w = E19.weighted_sim_pcs(B['X'], kidx, mk)
        Dm_w, _ = E19.neighbours_k(pcs_w, k)
        results.append(check_list_invariants(Dm_w, mk, k=k, label=f'sim_M100_K3_s025_r0_f{f:g}_k{k}'))

    with open(out_file, 'w') as fh:
        json.dump(results, fh, indent=1)
    return 0 if all(r['ok'] for r in results) else 1


def _verify_sim_child(tasks_file, out_file):
    """Worker for simulation bit-for-bit verification against e19_failure_map."""
    tasks = json.load(open(tasks_file))
    cache_B, cache_full = {}, {}
    out = []
    for item in tasks:
        sim = item['sim']
        f = float(item['f'])
        k = int(item['k'])
        mode = item['mode']
        if sim not in cache_B:
            cache_B[sim] = PS.bundle(sim)
            cache_full[sim] = compute_sim_full_data(cache_B[sim])
        B = cache_B[sim]
        full_data = cache_full[sim]
        t0 = time.time()
        arr_e21 = eval_sim_task(B, full_data, sim, f, k, variants=VARIANTS if mode == 'array_eq' else ('L',))
        dt = time.time() - t0
        rec = dict(sim=sim, f=f, k=k, mode=mode, seconds=round(dt, 3), peak_rss_mb=round(peak_rss_mb(), 1))
        if mode == 'array_eq':
            arr_e19 = E19.eval_task(B, full_data, sim, 'A', f, k)
            checks = {}
            for g in P.design_groups(B, 'A'):
                kg = g.replace('/', '_')
                checks[kg] = dict(
                    read=bool(np.array_equal(arr_e21[f'{kg}__read'], arr_e19[f'{kg}__read'])),
                    full=bool(np.array_equal(arr_e21[f'{kg}__full'], arr_e19[f'{kg}__full'], equal_nan=True)),
                    xtrue=bool(np.array_equal(arr_e21[f'{kg}__xtrue'], arr_e19[f'{kg}__xtrue'], equal_nan=True)),
                    GA=bool(np.array_equal(arr_e21[f'{kg}__GA'], arr_e19[f'{kg}__GA'], equal_nan=True)),
                    twin=bool(np.array_equal(arr_e21[f'{kg}__twin'], arr_e19[f'{kg}__twin'], equal_nan=True)),
                    GAw_L_vs_E19_1=bool(np.array_equal(arr_e21[f'{kg}__GAw_L'], arr_e19[f'{kg}__GAw_1'], equal_nan=True)),
                )
            # Also check against stored E19_failure_map/units/<sim>/A_f<f>_k<k>.npz if present on disk
            stored_p = E19.task_path(sim, 'A', f, k)
            stored_checks = None
            if os.path.exists(stored_p):
                z_st = dict(np.load(stored_p, allow_pickle=False))
                stored_checks = {}
                for g in P.design_groups(B, 'A'):
                    kg = g.replace('/', '_')
                    stored_checks[kg] = dict(
                        GA=bool(np.array_equal(arr_e21[f'{kg}__GA'], z_st[f'{kg}__GA'], equal_nan=True)),
                        twin=bool(np.array_equal(arr_e21[f'{kg}__twin'], z_st[f'{kg}__twin'], equal_nan=True)),
                        GAw_L_vs_stored_1=bool(np.array_equal(arr_e21[f'{kg}__GAw_L'], z_st[f'{kg}__GAw_1'], equal_nan=True)),
                    )
            ok = all(all(v.values()) for v in checks.values())
            if stored_checks is not None:
                ok = ok and all(all(v.values()) for v in stored_checks.values())
            rec.update(ok=bool(ok), vs_e19_code=checks, vs_e19_stored_npz=stored_checks)
            if item.get('also_score_L'):
                rec['scores_L'] = score_sim_arrays(arr_e21, variants=('L',))['L']
        else:
            # summary_cell mode: score variant L for full 20-sim cross-check against E19 analysis.json
            rec['scores_L'] = score_sim_arrays(arr_e21, variants=('L',))['L']
            rec['ok'] = True
        out.append(rec)
    with open(out_file, 'w') as fh:
        json.dump(out, fh)
    return 0 if all(r['ok'] for r in out) else 1


def _verify_real_child(tasks_file, out_file):
    """Worker for real-data bit-for-bit verification of L at f=0.2 (draws 0, 1) against E1 stored units."""
    tasks = json.load(open(tasks_file))
    cache_B = {}
    out = []
    for ds, fate, draw in tasks:
        if ds not in cache_B:
            cache_B.clear()
            cache_B[ds] = U.load_bundle(PREP, ds)
        B = cache_B[ds]
        t0 = time.time()
        # Run all 4 variants on the first draw so we also get an accurate timing estimate for real-data runs!
        variants_run = VARIANTS if draw == 0 else ('L',)
        res = eval_real_unit(B, 0.2, fate, draw, variants=variants_run)
        dt = time.time() - t0

        u_meta = dict(design='A', group=fate, f=0.2, draw=draw)
        d_e1 = os.path.join(E1_GA_DIR, ds, 'units')
        u_ref = dict(np.load(os.path.join(d_e1, P.unit_name(u_meta) + '.npz')))
        t_ref = dict(np.load(os.path.join(d_e1, P.unit_name(u_meta, twin=True) + '.npz')))

        checks = dict(
            keep=bool(np.array_equal(res['keep'], u_ref['keep'])),
            read=bool(np.array_equal(res['read'], u_ref['read'])),
            GA=bool(np.array_equal(res['GA'], u_ref['GA'], equal_nan=True)),
            GAw_L=bool(np.array_equal(res['GAw_L'], u_ref['GA-w'], equal_nan=True)),
            twin_keep=bool(np.array_equal(res['twin_keep'], t_ref['keep'])),
            twin_read=bool(np.array_equal(res['read'], t_ref['read'])),
            twin_GA=bool(np.array_equal(res['twin'], t_ref['GA'], equal_nan=True)),
        )
        ok = all(checks.values())
        out.append(dict(
            ds=ds,
            fate=fate,
            draw=int(draw),
            variants_run=list(variants_run),
            ok=bool(ok),
            checks=checks,
            seconds=round(dt, 3),
            peak_rss_mb=round(peak_rss_mb(), 1),
        ))
    with open(out_file, 'w') as fh:
        json.dump(out, fh)
    return 0 if all(r['ok'] for r in out) else 1


def verify(cores, real_datasets=None):
    """Run all pre-run acceptance checks under parallel_units.CONTRACT (1 thread per core)."""
    os.makedirs(OUT, exist_ok=True)
    tmp_dir = os.path.join(OUT, 'logs', 'verify_parts')
    os.makedirs(tmp_dir, exist_ok=True)
    for old_p in glob.glob(os.path.join(tmp_dir, '*')):
        os.remove(old_p)
    log = os.path.join(OUT, 'verify.log')
    env = PU.contract_env(1)
    t_all = time.time()

    say(log, f'verify start on cores {cores} (host {socket.gethostname()})')

    # 1. Mathematical invariants (single pinned core)
    inv_out = os.path.join(tmp_dir, 'invariants.json')
    p_inv = subprocess.run(
        ['taskset', '-c', str(cores[0]), sys.executable, '-I', '-B', os.path.abspath(__file__),
         'verify-invariants-child', inv_out],
        env=env, capture_output=True, text=True,
    )
    if p_inv.returncode != 0 or not os.path.exists(inv_out):
        say(log, f'invariants failed rc={p_inv.returncode}: {p_inv.stderr}')
        return 1
    inv_res = json.load(open(inv_out))
    inv_ok = all(r['ok'] for r in inv_res)
    say(log, f'invariants: {sum(r["ok"] for r in inv_res)}/{len(inv_res)} passed')

    # 2. Simulation verification:
    #    (a) 3 representative (sim, f, k) cells covering k in {10, 15, 30} & f in {0.02, 0.05, 0.2}
    #        bit-for-bit against e19_failure_map.eval_task (and stored npz if present)
    #    (b) All 20 sims at (f=0.02, k=15) cross-checked against stored results/prep/E19_failure_map/analysis.json
    summary_cell_f, summary_cell_k = 0.02, 15
    rep_cells = [
        dict(sim='M100_K3_s200_r4', f=0.2, k=30, mode='array_eq'),
        dict(sim='M100_K3_s100_r2', f=0.02, k=15, mode='array_eq', also_score_L=True),
        dict(sim='M100_K3_s025_r0', f=0.02, k=10, mode='array_eq'),
    ]
    sum_cells = [dict(sim=s, f=summary_cell_f, k=summary_cell_k, mode='summary_cell')
                 for s in TB.SIMS if s != 'M100_K3_s100_r2']
    # Assign heaviest array_eq jobs first; keep k=30 array_eq solo on worker 0 when len(cores) >= 4
    sim_jobs = rep_cells + sum_cells
    n_sim_w = min(len(cores), len(sim_jobs))
    sim_shards = [[] for _ in range(n_sim_w)]
    for idx, job in enumerate(sim_jobs):
        if idx < n_sim_w:
            sim_shards[idx].append(job)
        else:
            # Avoid piling extra work onto the heaviest k=30 worker (idx 0)
            target_w = 1 + ((idx - n_sim_w) % max(1, n_sim_w - 1)) if n_sim_w > 1 else 0
            sim_shards[target_w].append(job)
    procs, sim_out_files = [], []
    t_sim = time.time()
    for i in range(n_sim_w):
        tf = os.path.join(tmp_dir, f'sim_tasks_{i:02d}.json')
        of = os.path.join(tmp_dir, f'sim_out_{i:02d}.json')
        json.dump(sim_shards[i], open(tf, 'w'))
        sim_out_files.append(of)
        procs.append(subprocess.Popen(
            ['taskset', '-c', str(cores[i]), sys.executable, '-I', '-B', os.path.abspath(__file__),
             'verify-sim-child', tf, of],
            env=env, stdout=subprocess.DEVNULL,
            stderr=open(os.path.join(tmp_dir, f'sim_err_{i:02d}.log'), 'w'),
        ))
    sim_rcs = [p.wait() for p in procs]
    sim_res = []
    for of in sim_out_files:
        if os.path.exists(of):
            sim_res.extend(json.load(open(of)))
    dt_sim = time.time() - t_sim

    arr_res = [r for r in sim_res if r['mode'] == 'array_eq']
    arr_ok = (len(arr_res) == len(rep_cells)) and all(r['ok'] for r in arr_res) and not any(sim_rcs)

    sum_res_map = {r['sim']: r['scores_L'] for r in sim_res if 'scores_L' in r}
    e19_ref_map = e19_summary_lookup()
    e19_ref = e19_ref_map.get((summary_cell_k, summary_cell_f))
    sum_check = dict(f=summary_cell_f, k=summary_cell_k, n_sims=len(sum_res_map))
    if len(sum_res_map) == len(TB.SIMS) and e19_ref is not None:
        agg_L = aggregate_sim_cell([sum_res_map[s] for s in TB.SIMS])
        metric_pairs = dict(
            e_S_mean=(agg_L['e_S']['mean'], e19_ref['e_S']['mean']),
            e_S_upper=(agg_L['e_S']['upper'], e19_ref['e_S']['upper']),
            q_mean=(agg_L['q']['mean'], e19_ref['q']['mean']),
            q_upper=(agg_L['q']['upper'], e19_ref['q']['upper']),
            r_mean=(agg_L['r']['mean'], e19_ref['r']['mean']),
            r_upper=(agg_L['r']['upper'], e19_ref['r']['upper']),
            excess_shift_mean=(agg_L['excess_shift_mean'], e19_ref['excess_shift_mean']),
        )
        abs_diffs = {k_: abs(a - b) for k_, (a, b) in metric_pairs.items()}
        rel_diffs = {k_: abs(a - b) / max(abs(b), 1.0) for k_, (a, b) in metric_pairs.items()}
        max_abs_diff = max(abs_diffs.values())
        max_rel_diff = max(rel_diffs.values())
        flags_eq = dict(
            guard_pass_eq=bool(agg_L['guard_pass'] == e19_ref['guard_pass']),
            rule_S_eq=bool(agg_L['rule_S'] == e19_ref['rule_S']),
            rule_P_eq=bool(agg_L['rule_P'] == e19_ref['rule_P']),
        )
        # Cross-host summary check (L20 Xeon vs laptop): allow <= 1e-12 relative IEEE-754 rounding
        sum_ok = bool(max_rel_diff <= 1e-12 and all(flags_eq.values()))
        sum_check.update(
            ok=sum_ok,
            max_abs_diff=float(max_abs_diff),
            max_rel_diff=float(max_rel_diff),
            bit_identical=bool(max_abs_diff == 0.0),
            abs_diffs=abs_diffs,
            rel_diffs=rel_diffs,
            flags=flags_eq,
            e21_L=dict(e_S=agg_L['e_S']['mean'], q=agg_L['q']['mean'], r=agg_L['r']['mean']),
            e19_stored=dict(e_S=e19_ref['e_S']['mean'], q=e19_ref['q']['mean'], r=e19_ref['r']['mean']),
        )
    else:
        sum_ok = False
        sum_check['ok'] = False
        sum_check['reason'] = 'missing sims or E19 analysis.json'
    say(log, f"sim verify: array_eq={arr_ok} ({len(arr_res)}/{len(rep_cells)}), "
             f"summary_20sim_vs_E19_ok={sum_ok} max_rel_diff={sum_check.get('max_rel_diff', float('nan')):.3e} "
             f"max_abs_diff={sum_check.get('max_abs_diff', float('nan')):.3e} ({dt_sim:.1f}s)")

    # 3. Real-data verification: L at f=0.2, draws 0 and 1 vs stored E1 units
    ds_list = list(real_datasets) if real_datasets else list(REAL_DS_ORDER)
    bundles = {ds: U.load_bundle(PREP, ds) for ds in U.TIER1}
    elig = real_fate_eligibility(bundles)
    real_jobs = [(ds, fate, draw) for ds in ds_list for fate in bundles[ds]['ends'] for draw in (0, 1)]
    n_real_w = min(len(cores), len(real_jobs))
    # Round-robin over heaviest-first dataset order spreads ctm_iep across workers while keeping 1 dataset in RAM
    real_shards = [real_jobs[i::n_real_w] for i in range(n_real_w)]
    procs, real_out_files = [], []
    t_real = time.time()
    for i in range(n_real_w):
        tf = os.path.join(tmp_dir, f'real_tasks_{i:02d}.json')
        of = os.path.join(tmp_dir, f'real_out_{i:02d}.json')
        json.dump(real_shards[i], open(tf, 'w'))
        real_out_files.append(of)
        procs.append(subprocess.Popen(
            ['taskset', '-c', str(cores[i]), sys.executable, '-I', '-B', os.path.abspath(__file__),
             'verify-real-child', tf, of],
            env=env, stdout=subprocess.DEVNULL,
            stderr=open(os.path.join(tmp_dir, f'real_err_{i:02d}.log'), 'w'),
        ))
    real_rcs = [p.wait() for p in procs]
    real_res = []
    for of in real_out_files:
        if os.path.exists(of):
            real_res.extend(json.load(open(of)))
    dt_real = time.time() - t_real
    real_mismatches = [r for r in real_res if not r['ok']]
    real_ok = (len(real_res) == len(real_jobs)) and not real_mismatches and not any(real_rcs)
    say(log, f'real verify (E1 f=0.2 draws 0-1): {sum(r["ok"] for r in real_res)}/{len(real_jobs)} passed '
             f'({dt_real:.1f}s)')

    # 4. Timing & task count summary for runtime estimation
    sim_4v_secs = [r['seconds'] for r in arr_res]
    real_4v_secs = [r['seconds'] for r in real_res if len(r['variants_run']) == 4]
    sim_peak_mb = max((r['peak_rss_mb'] for r in sim_res), default=0.0)
    real_peak_mb = max((r['peak_rss_mb'] for r in real_res), default=0.0)
    n_sim_tasks = len(sim_tasks_all())
    n_real_tasks = len(real_tasks_all(elig))
    est_sim_20c_min = (np.mean(sim_4v_secs) * n_sim_tasks / 20.0 / 60.0) if sim_4v_secs else None
    est_real_20c_min = (np.mean(real_4v_secs) * n_real_tasks / 20.0 / 60.0) if real_4v_secs else None

    passed = bool(inv_ok and arr_ok and sum_ok and real_ok)
    report = dict(
        made=time.strftime('%Y-%m-%d %H:%M:%S'),
        host=socket.gethostname(),
        cores=cores,
        passed=passed,
        invariants=dict(passed=inv_ok, checks=inv_res),
        sim_array_bit_for_bit=dict(passed=arr_ok, worker_exits=sorted(set(sim_rcs)), cells=arr_res),
        sim_20sim_vs_e19_analysis=sum_check,
        real_e1_bit_for_bit=dict(
            passed=real_ok,
            datasets=ds_list,
            draws=[0, 1],
            checked=len(real_res),
            expected=len(real_jobs),
            worker_exits=sorted(set(real_rcs)),
            mismatches=real_mismatches[:20],
            by_dataset={ds: dict(
                checked=sum(1 for r in real_res if r['ds'] == ds),
                ok=sum(1 for r in real_res if r['ds'] == ds and r['ok']),
                mean_4v_seconds=round(float(np.mean([r['seconds'] for r in real_res
                                                     if r['ds'] == ds and len(r['variants_run']) == 4])), 2)
                if any(r['ds'] == ds and len(r['variants_run']) == 4 for r in real_res) else None,
            ) for ds in ds_list},
        ),
        real_fate_eligibility=elig,
        task_counts=dict(
            sim_tasks=n_sim_tasks,
            sim_draws_total=n_sim_tasks * 3 * R_SIM,
            real_tasks=n_real_tasks,
            real_included_f002=sum(elig[ds]['0.02']['n_included'] for ds in U.TIER1),
            real_excluded_f002=sum(elig[ds]['0.02']['n_excluded'] for ds in U.TIER1),
            real_included_f005=sum(elig[ds]['0.05']['n_included'] for ds in U.TIER1),
            real_excluded_f005=sum(elig[ds]['0.05']['n_excluded'] for ds in U.TIER1),
        ),
        timing_and_memory=dict(
            verify_wall_seconds=round(time.time() - t_all, 2),
            sim_4variant_task_seconds=dict(
                n=len(sim_4v_secs),
                mean=round(float(np.mean(sim_4v_secs)), 2) if sim_4v_secs else None,
                values=[round(x, 2) for x in sim_4v_secs],
            ),
            real_4variant_task_seconds=dict(
                n=len(real_4v_secs),
                mean=round(float(np.mean(real_4v_secs)), 2) if real_4v_secs else None,
                min=round(float(np.min(real_4v_secs)), 2) if real_4v_secs else None,
                max=round(float(np.max(real_4v_secs)), 2) if real_4v_secs else None,
            ),
            sim_worker_peak_rss_mb=round(float(sim_peak_mb), 1),
            real_worker_peak_rss_mb=round(float(real_peak_mb), 1),
            est_runtime_20cores_minutes=dict(
                sim=round(float(est_sim_20c_min), 1) if est_sim_20c_min is not None else None,
                real=round(float(est_real_20c_min), 1) if est_real_20c_min is not None else None,
                total=round(float(est_sim_20c_min + est_real_20c_min), 1)
                if (est_sim_20c_min is not None and est_real_20c_min is not None) else None,
            ),
        ),
    )
    with open(os.path.join(OUT, 'verify.json'), 'w') as fh:
        json.dump(report, fh, indent=1)
    say(log, f'verify finished: passed={passed} in {report["timing_and_memory"]["verify_wall_seconds"]}s')
    print(json.dumps(dict(
        passed=passed,
        invariants_ok=inv_ok,
        sim_array_ok=arr_ok,
        sim_20sim_vs_e19=dict(
            ok=sum_ok,
            max_abs_diff=sum_check.get('max_abs_diff'),
            max_rel_diff=sum_check.get('max_rel_diff'),
        ),
        real_e1_ok=real_ok,
        real_checked=f"{sum(r['ok'] for r in real_res)}/{len(real_jobs)}",
        task_counts=report['task_counts'],
        timing_and_memory=report['timing_and_memory'],
    ), indent=1), flush=True)
    return 0 if passed else 1


# ---------------------------------------------------------------------------------------------- workers & run
def _sim_full_worker(sims_file):
    sims = json.load(open(sims_file))
    for sim in sims:
        ensure_sim_full(sim)
    return 0


def sim_worker(me, n_w, core_id):
    from machine import heavy_window
    tasks = sim_tasks_all()
    order = tasks[me::n_w] + [t for i, t in enumerate(tasks) if i % n_w != me]
    log = os.path.join(OUT, 'logs', f'sim_worker_{me:02d}.log')
    tsv = os.path.join(OUT, 'logs', f'runs_sim_{me:02d}.tsv')
    cache_B, cache_full = {}, {}
    done = 0
    pid = os.getpid()
    for sim, f, k in order:
        p = sim_task_path(sim, f, k)
        if os.path.exists(p):
            continue
        lock = os.path.join(OUT, 'locks', f'sim__{sim}__f{f:g}__k{k}.lock')
        try:
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            continue
        try:
            if os.path.exists(p):
                continue
            if os.environ.get('SCRL3_ALLOW_CONCURRENT') != '1' and heavy_window():
                say(log, 'stopped: heavy window open')
                return 3
            if sim not in cache_B:
                cache_B[sim] = PS.bundle(sim)
                cache_full[sim] = ensure_sim_full(sim)
            t_start = time.strftime('%Y-%m-%dT%H:%M:%S')
            t0 = time.time()
            arrs = eval_sim_task(cache_B[sim], cache_full[sim], sim, f, k, variants=VARIANTS)
            # If E19 stored npz exists on this machine, assert bit-for-bit match on every single cell!
            e19_p = E19.task_path(sim, 'A', f, k)
            if os.path.exists(e19_p):
                z19 = dict(np.load(e19_p, allow_pickle=False))
                for g in P.design_groups(cache_B[sim], 'A'):
                    kg = g.replace('/', '_')
                    assert np.array_equal(arrs[f'{kg}__GA'], z19[f'{kg}__GA'], equal_nan=True), (sim, f, k, g, 'GA')
                    assert np.array_equal(arrs[f'{kg}__twin'], z19[f'{kg}__twin'], equal_nan=True), (sim, f, k, g, 'twin')
                    assert np.array_equal(arrs[f'{kg}__GAw_L'], z19[f'{kg}__GAw_1'], equal_nan=True), (sim, f, k, g, 'L')
            os.makedirs(os.path.dirname(p), exist_ok=True)
            tmp = f'{p}.{pid}.partial.npz'
            np.savez_compressed(tmp, **arrs)
            os.replace(tmp, p)
            dt = time.time() - t0
            done += 1
            with open(tsv, 'a') as tf:
                tf.write(f'sim\t{sim}\t{f:g}\t{k}\t-\t0-19\t{dt:.3f}\t{peak_rss_mb():.1f}\t{core_id}\t{pid}\t{t_start}\n')
            say(log, f'{sim} f={f:g} k={k}: {dt:.1f}s (rss {peak_rss_mb():.0f} MB)')
        finally:
            os.close(fd)
            if os.path.exists(lock):
                os.remove(lock)
    say(log, f'sim_worker {me}: done {done}')
    return 0


def real_worker(tasks_file, me, n_w, core_id):
    from machine import heavy_window
    tasks = [tuple(x) for x in json.load(open(tasks_file))]
    # Round-robin over heaviest-first dataset-grouped tasks spreads slow ctm_iep across all workers
    # while still keeping at most 1 dataset bundle in RAM per worker
    order = tasks[me::n_w] + [t for i, t in enumerate(tasks) if i % n_w != me]
    log = os.path.join(OUT, 'logs', f'real_worker_{me:02d}.log')
    tsv = os.path.join(OUT, 'logs', f'runs_real_{me:02d}.tsv')
    cur_ds, cur_B = None, None
    done = 0
    pid = os.getpid()
    for ds, f, fate, draw in order:
        f = float(f)
        draw = int(draw)
        p = real_task_path(ds, f, fate, draw)
        if os.path.exists(p):
            continue
        lock = os.path.join(OUT, 'locks', f'real__{ds}__f{f:g}__{fate_safe(fate)}__{draw}.lock')
        try:
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            continue
        try:
            if os.path.exists(p):
                continue
            if os.environ.get('SCRL3_ALLOW_CONCURRENT') != '1' and heavy_window():
                say(log, 'stopped: heavy window open')
                return 3
            if ds != cur_ds:
                cur_B = U.load_bundle(PREP, ds)
                cur_ds = ds
            t_start = time.strftime('%Y-%m-%dT%H:%M:%S')
            t0 = time.time()
            arrs = eval_real_unit(cur_B, f, fate, draw, variants=VARIANTS)
            os.makedirs(os.path.dirname(p), exist_ok=True)
            tmp = f'{p}.{pid}.partial.npz'
            np.savez_compressed(tmp, **arrs)
            os.replace(tmp, p)
            dt = time.time() - t0
            done += 1
            with open(tsv, 'a') as tf:
                tf.write(f'real\t{ds}\t{f:g}\t{REAL_K}\t{fate}\t{draw}\t{dt:.3f}\t{peak_rss_mb():.1f}\t{core_id}\t{pid}\t{t_start}\n')
            say(log, f'{ds} f={f:g} {fate} draw={draw}: {dt:.1f}s (rss {peak_rss_mb():.0f} MB)')
        finally:
            os.close(fd)
            if os.path.exists(lock):
                os.remove(lock)
    say(log, f'real_worker {me}: done {done}')
    return 0


def run(cores, max_gib, arm='all'):
    from machine import heavy_window
    vpath = os.path.join(OUT, 'verify.json')
    if not os.path.exists(vpath) or not json.load(open(vpath)).get('passed'):
        raise SystemExit('refused to run E21: verify.json missing or passed!=true; run verify first')
    for d in ('logs', 'locks', os.path.join('sim', 'full'), os.path.join('sim', 'units'), 'real'):
        os.makedirs(os.path.join(OUT, d), exist_ok=True)
    log = os.path.join(OUT, 'run.log')
    held = open(os.path.join(OUT, '.run.lock'), 'w')
    try:
        fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        say(log, 'another run holds E21: not started')
        return 1
    diff = PU.check_setting(OUT, 1)
    if diff:
        say(log, f'setting mismatch: {diff}')
        return 1
    if os.environ.get('SCRL3_ALLOW_CONCURRENT') != '1' and heavy_window():
        say(log, 'not started: heavy window open')
        return 3
    for p in glob.glob(os.path.join(OUT, 'locks', '*.lock')):
        os.remove(p)

    # Estimate per-worker RSS from verify.json (with conservative floor & 1.25x safety margin)
    vdata = json.load(open(vpath))
    sim_rss_gib = max(0.8, (vdata.get('timing_and_memory', {}).get('sim_worker_peak_rss_mb', 500.0) / 1024.0) * 1.25)
    real_rss_gib = max(1.5, (vdata.get('timing_and_memory', {}).get('real_worker_peak_rss_mb', 1000.0) / 1024.0) * 1.25)
    headroom = max(2.0, min(4.0, max_gib * 0.1))
    avail_gib = max(2.0, max_gib - headroom)
    w_sim = max(1, min(len(cores), int(avail_gib / sim_rss_gib)))
    w_real = max(1, min(len(cores), int(avail_gib / real_rss_gib)))

    env = PU.contract_env(1)
    t_run_start = time.strftime('%Y-%m-%dT%H:%M:%S')
    t0_all = time.time()
    say(log, f'run start (pid={os.getpid()}): arm={arm}, cores={cores}, max_gib={max_gib}, '
             f'w_sim={w_sim} (est {sim_rss_gib:.2f} GiB/w), w_real={w_real} (est {real_rss_gib:.2f} GiB/w), '
             f'host={socket.gethostname()}')

    rcs_all = []
    # --- Simulation arm ---
    if arm in ('all', 'sim'):
        missing_full = [s for s in TB.SIMS if not os.path.exists(sim_full_path(s))]
        if missing_full:
            n_fw = min(w_sim, len(missing_full))
            say(log, f'pre-building {len(missing_full)} sim full.npz files across {n_fw} workers')
            fprocs = []
            for i in range(n_fw):
                sf = os.path.join(OUT, 'logs', f'full_sims_{i:02d}.json')
                json.dump(missing_full[i::n_fw], open(sf, 'w'))
                fprocs.append(subprocess.Popen(
                    ['taskset', '-c', str(cores[i]), sys.executable, '-I', '-B', os.path.abspath(__file__),
                     'sim-full-worker', sf],
                    env=env, stdout=subprocess.DEVNULL,
                    stderr=open(os.path.join(OUT, 'logs', f'sim_full_{i:02d}.err'), 'a'),
                ))
            frcs = [p.wait() for p in fprocs]
            if any(frcs):
                say(log, f'sim full pre-build failed: exits={frcs}')
                return 1
        stasks = sim_tasks_all()
        stodo = [t for t in stasks if not os.path.exists(sim_task_path(*t))]
        say(log, f'sim arm: {len(stodo)}/{len(stasks)} tasks remaining, {w_sim} workers on {cores[:w_sim]}')
        if stodo:
            t0_s = time.time()
            procs = [
                subprocess.Popen(
                    ['taskset', '-c', str(cores[i]), sys.executable, '-I', '-B', os.path.abspath(__file__),
                     'sim-worker', '--me', str(i), '--n', str(w_sim), '--core', str(cores[i])],
                    env=env, stdout=subprocess.DEVNULL,
                    stderr=open(os.path.join(OUT, 'logs', f'sim_worker_{i:02d}.err'), 'a'),
                )
                for i in range(w_sim)
            ]
            srcs = [p.wait() for p in procs]
            rcs_all.extend(srcs)
            sleft = [t for t in stasks if not os.path.exists(sim_task_path(*t))]
            say(log, f'sim arm ended exits={sorted(set(srcs))} in {time.time() - t0_s:.0f}s; {len(sleft)} left')
            if sleft or any(srcs):
                _write_runs_tsv(t_run_start, cores, max_gib, arm, time.time() - t0_all, rcs_all)
                return 1

    # --- Real-data arm ---
    if arm in ('all', 'real'):
        elig = real_fate_eligibility()
        rtasks = real_tasks_all(elig)
        rtodo = [t for t in rtasks if not os.path.exists(real_task_path(*t))]
        say(log, f'real arm: {len(rtodo)}/{len(rtasks)} tasks remaining, {w_real} workers on {cores[:w_real]}')
        if rtodo:
            rtasks_file = os.path.join(OUT, 'logs', 'real_tasks.json')
            json.dump(rtasks, open(rtasks_file, 'w'))
            t0_r = time.time()
            procs = [
                subprocess.Popen(
                    ['taskset', '-c', str(cores[i]), sys.executable, '-I', '-B', os.path.abspath(__file__),
                     'real-worker', rtasks_file, '--me', str(i), '--n', str(w_real), '--core', str(cores[i])],
                    env=env, stdout=subprocess.DEVNULL,
                    stderr=open(os.path.join(OUT, 'logs', f'real_worker_{i:02d}.err'), 'a'),
                )
                for i in range(w_real)
            ]
            rrcs = [p.wait() for p in procs]
            rcs_all.extend(rrcs)
            rleft = [t for t in rtasks if not os.path.exists(real_task_path(*t))]
            say(log, f'real arm ended exits={sorted(set(rrcs))} in {time.time() - t0_r:.0f}s; {len(rleft)} left')
            if rleft or any(rrcs):
                _write_runs_tsv(t_run_start, cores, max_gib, arm, time.time() - t0_all, rcs_all)
                return 1

    wall = time.time() - t0_all
    _write_runs_tsv(t_run_start, cores, max_gib, arm, wall, rcs_all)
    say(log, f'run complete in {wall:.0f}s')
    return 0


def _write_runs_tsv(start_time, cores, max_gib, arm, wall_seconds, rcs):
    header = 'arm\ttarget\tf\tk\tfate\tdraw\tseconds\tpeak_rss_mb\tcore\tpid\tstart_time\n'
    rows = [header]
    for pattern in ('runs_sim_*.tsv', 'runs_real_*.tsv'):
        for tf in sorted(glob.glob(os.path.join(OUT, 'logs', pattern))):
            rows.extend(open(tf).readlines())
    with open(os.path.join(OUT, 'RUNS.tsv'), 'w') as fh:
        fh.writelines(rows)
    meta = dict(
        pid=os.getpid(),
        start_time=start_time,
        end_time=time.strftime('%Y-%m-%dT%H:%M:%S'),
        wall_seconds=round(float(wall_seconds), 2),
        host=socket.gethostname(),
        cores=cores,
        max_gib=float(max_gib),
        arm=arm,
        command=' '.join([sys.executable, '-I', '-B', os.path.abspath(__file__), 'run',
                          '--cores', f'{cores[0]}-{cores[-1]}', '--max-gib', str(max_gib), '--arm', arm]),
        worker_exits=sorted(set(rcs)),
    )
    with open(os.path.join(OUT, 'run_meta.json'), 'w') as fh:
        json.dump(meta, fh, indent=1)


# ---------------------------------------------------------------------------------------------- analysis
def _score_sim_shard(tasks):
    out = []
    for sim, f, k in tasks:
        z = dict(np.load(sim_task_path(sim, f, k), allow_pickle=False))
        out.append(((sim, f, k), score_sim_arrays(z, variants=VARIANTS)))
    return out


def _summarise_real_ds_f(args):
    """Score one real-data (ds, f) across all 4 variants on the included fates (n_kept >= 3)."""
    ds, f, inc_fates = args
    B = U.load_bundle(PREP, ds)
    full_GA = dict(np.load(os.path.join(PREP, ds, 'full.npz')))['GA']
    clones_all, W = P.clone_weights(B)
    pos_sc = {c: q for q, c in enumerate(B['scored'])}

    # Load all draws once per fate
    loaded = {}
    for fate in inc_fates:
        read_ref = None
        arrs = {k: [] for k in ('GA', 'twin', *(f'GAw_{v}' for v in VARIANTS))}
        for s in range(R_REAL):
            d = dict(np.load(real_task_path(ds, f, fate, s), allow_pickle=False))
            assert read_ref is None or np.array_equal(read_ref, d['read'])
            read_ref = d['read']
            for k in arrs:
                arrs[k].append(d[k])
        loaded[fate] = (read_ref, {k: np.array(v) for k, v in arrs.items()})

    out_by_var = {}
    for v in VARIANTS:
        wkey = f'GAw_{v}'
        per = {}
        for g in inc_fates:
            read, Pg = loaded[g]
            ref = full_GA[read]
            P_map = {'GA': Pg['GA'], 'GA-w': Pg[wkey], 'twin': Pg['twin']}
            ok = np.isfinite(ref).all(1)
            for e in ('GA', 'GA-w', 'twin'):
                ok &= np.isfinite(P_map[e]).all(axis=(0, 2))
            rec = dict(cells=int(len(read)), cells_without_estimate=int((~ok).sum()))
            terms = {}
            for e in ('GA', 'GA-w', 'twin'):
                A = P_map[e]
                c, nz = P.cell_terms(A, ref, ok)
                Cj, Nj, pc, pn = P.jack_pairs(A, ref, ok)
                terms[e] = dict(ok=ok, c=c, n=nz, Cj=Cj, Nj=Nj, pc=pc, pn=pn)
                rec[e] = dict(C=float(c.mean()), N=float(nz.mean()), cells_used=int(ok.sum()))
            cl = B['clone'][np.array([pos_sc[c] for c in read])]
            for e, t in terms.items():
                cs, cn = P.per_clone_sums(t['c'], cl[t['ok']], clones_all)
                ns, _ = P.per_clone_sums(t['n'], cl[t['ok']], clones_all)
                t['boot_C'] = (W @ cs) / np.maximum(W @ cn, 1e-12)
                t['boot_N'] = (W @ ns) / np.maximum(W @ cn, 1e-12)
            sk = {e: [P.skill_parts(B, read, P_map[e][s]) for s in range(R_REAL)] for e in ('GA', 'GA-w', 'twin')}
            u0 = sk['GA'][0][0]
            idx_c = np.searchsorted(clones_all, u0)
            one = np.ones(len(u0))
            Wc = W[:, idx_c]

            def skill_of(parts, w):
                return np.array([1 - (am * w).sum() / (af * w).sum() for _, am, af in parts])

            rec['skill'] = {e: dict(per_draw=skill_of(sk[e], one).tolist(), mean=float(skill_of(sk[e], one).mean()))
                            for e in sk}
            boot_sk = {e: np.stack([1 - (Wc @ am) / (Wc @ af) for _, am, af in sk[e]], axis=1) for e in sk}
            terms['_skill'] = dict(point={e: skill_of(sk[e], one) for e in sk}, boot=boot_sk)
            per[g] = dict(rec=rec, terms=terms)

        rules = P.rules_on_design(B, inc_fates, per, 'A')
        gv = rules['GA-w']
        by_fate = {
            g: dict(
                **{f'{w}_{e}': per[g]['rec'][e][w] for e in ('GA', 'GA-w', 'twin') for w in 'CN'},
                cells_without_estimate=per[g]['rec']['cells_without_estimate'],
                skill_GA=per[g]['rec']['skill']['GA']['mean'],
                skill_GAw=per[g]['rec']['skill']['GA-w']['mean'],
            )
            for g in inc_fates
        }
        out_by_var[v] = dict(
            guard=bool(rules['guard']['holds']),
            C_GA=float(rules['guard']['C_GA']),
            C_twin=float(rules['guard']['C_twin']),
            e_S=gv['e_S'],
            q=gv['q'],
            loss=gv.get('loss'),
            rule_S=gv['rule_S'],
            rule_P=gv['rule_P'],
            rule_K=gv.get('rule_K'),
            means=rules['means'],
            by_fate=by_fate,
        )
    return ds, f, out_by_var


def _plot_e21_figure(grid_lookup, paired_lookup):
    """Draw e21_list_cut.{svg,png} and e21_list_cut.provenance.tsv: e_S vs f by variant, faceted by k."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    plt.rcParams['font.family'] = 'sans-serif'
    plt.rcParams['font.sans-serif'] = ['Arial', 'Liberation Sans', 'DejaVu Sans']
    plt.rcParams['text.color'] = '#000000'
    plt.rcParams['axes.labelcolor'] = '#000000'
    plt.rcParams['axes.edgecolor'] = '#000000'
    plt.rcParams['xtick.color'] = '#000000'
    plt.rcParams['ytick.color'] = '#000000'

    styles = {
        'L':  dict(label='L (locked cut)',            color='#000000', marker='o', ls='-',  offset=-0.06),
        'F':  dict(label='F (fractional last)',       color='#0072B2', marker='s', ls='--', offset=-0.02),
        'M5': dict(label='M5 (floor of 5)',           color='#D55E00', marker='^', ls='-.', offset=0.02),
        'U':  dict(label='U (unweighted k-NN lists)', color='#009E73', marker='D', ls=':',  offset=0.06),
    }

    fig, axes = plt.subplots(1, len(SIM_KS), figsize=(12.2, 4.6), sharey=True)
    fig.subplots_adjust(left=0.07, right=0.99, bottom=0.22, top=0.84, wspace=0.10)
    prov = ['k\tf\tvariant\te_S_mean\te_S_ci95_lo\te_S_ci95_hi\te_S_t95_upper\tq_mean\tr_mean\twins_below_L']

    all_vals = []
    for k in SIM_KS:
        for f in SIM_FS:
            for v in VARIANTS:
                cell = grid_lookup[(k, f, v)]
                all_vals.extend([cell['e_S']['ci95'][0], cell['e_S']['ci95'][1]])
    y_min = min(-0.04, float(np.nanmin(all_vals)) - 0.02)
    y_max = max(0.28, float(np.nanmax(all_vals)) + 0.03)

    for idx, k in enumerate(SIM_KS):
        ax = axes[idx]
        f_crit = 1.0 / (k - 1)
        ax.axhline(0.0, color='#666666', lw=0.9, ls='--', zorder=1)
        ax.axhline(0.25, color='#999999', lw=0.8, ls=':', zorder=1)
        ax.axvline(f_crit, color='#888888', lw=1.0, ls='--', zorder=1)
        ax.text(
            f_crit * 1.04, y_max - 0.015 * (y_max - y_min),
            f'f = 1/{k - 1} ({f_crit:.3f})',
            fontsize=8, color='#000000', va='top', ha='left',
        )

        for v in VARIANTS:
            st = styles[v]
            xs = [f * (10.0 ** (st['offset'] * 0.35)) for f in SIM_FS]
            ys = [grid_lookup[(k, f, v)]['e_S']['mean'] for f in SIM_FS]
            yerr_lo = [ys[i] - grid_lookup[(k, f, v)]['e_S']['ci95'][0] for i, f in enumerate(SIM_FS)]
            yerr_hi = [grid_lookup[(k, f, v)]['e_S']['ci95'][1] - ys[i] for i, f in enumerate(SIM_FS)]
            ax.errorbar(
                xs, ys, yerr=[yerr_lo, yerr_hi],
                color=st['color'], marker=st['marker'], linestyle=st['ls'],
                linewidth=1.6, markersize=5.5, capsize=3.0, capthick=1.1,
                label=st['label'], zorder=3,
            )
            for f in SIM_FS:
                c = grid_lookup[(k, f, v)]
                wins = paired_lookup[(v, k, f)]['wins_below_L'] if v != 'L' else -1
                prov.append(
                    f"{k}\t{f:g}\t{v}\t{c['e_S']['mean']:.6g}\t{c['e_S']['ci95'][0]:.6g}\t"
                    f"{c['e_S']['ci95'][1]:.6g}\t{c['e_S']['upper']:.6g}\t"
                    f"{c['q']['mean']:.6g}\t{c['r']['mean']:.6g}\t{wins}"
                )

        ax.set_xscale('log')
        ax.set_xticks(SIM_FS)
        ax.set_xticklabels([f'{f:g}' for f in SIM_FS], fontsize=9, color='#000000')
        ax.minorticks_off()
        ax.set_xlim(0.015, 0.27)
        ax.set_ylim(y_min, y_max)
        ax.set_title(f'k = {k} neighbours', fontsize=10.5, fontweight='bold', color='#000000')
        ax.set_xlabel('Thinning fraction f', fontsize=10, color='#000000')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.tick_params(colors='#000000', labelsize=9)
        if idx == 0:
            ax.set_ylabel('Residual shift share e_S (mean, 95% t-CI)', fontsize=10, color='#000000')

    handles, labels = axes[0].get_legend_handles_labels()
    leg = fig.legend(handles, labels, loc='lower center', ncol=4, frameon=False, fontsize=9.5,
                     bbox_to_anchor=(0.52, 0.01))
    for text in leg.get_texts():
        text.set_color('#000000')
    fig.suptitle('E21: Weighted-List Cut Variants Across Thinning Fraction f and k (Design A, 20 WF Simulations)',
                 fontsize=11, fontweight='bold', color='#000000', y=0.96)

    for ext in ('svg', 'png'):
        fig.savefig(os.path.join(OUT, f'e21_list_cut.{ext}'), dpi=300, bbox_inches='tight')
    plt.close(fig)
    with open(os.path.join(OUT, 'e21_list_cut.provenance.tsv'), 'w') as fh:
        fh.write('\n'.join(prov) + '\n')


def analyse(procs):
    t0 = time.time()
    # 1. Verify completeness of simulation and real-data tasks
    stasks = sim_tasks_all()
    smiss = [t for t in stasks if not os.path.exists(sim_task_path(*t))]
    if smiss:
        raise SystemExit(f'{len(smiss)} sim tasks missing, e.g. {smiss[:3]}')

    elig = real_fate_eligibility()
    rtasks = real_tasks_all(elig)
    rmiss = [t for t in rtasks if not os.path.exists(real_task_path(*t))]
    if rmiss:
        raise SystemExit(f'{len(rmiss)} real tasks missing, e.g. {rmiss[:3]}')

    # 2. Score simulation tasks in parallel
    n_sp = min(procs, len(stasks))
    shards = [stasks[i::n_sp] for i in range(n_sp)]
    with mp.get_context('fork').Pool(n_sp) as pool:
        parts = pool.map(_score_sim_shard, shards)
    sim_by_task = {key: val for part in parts for key, val in part}

    # Aggregate simulation grid (k, f, variant)
    sim_grid = []
    grid_lookup = {}
    for k in SIM_KS:
        for f in SIM_FS:
            for v in VARIANTS:
                recs = [sim_by_task[(sim, f, k)][v] for sim in TB.SIMS]
                row = dict(k=int(k), f=float(f), variant=v, nominal_weight=float(1.0 / f), **aggregate_sim_cell(recs))
                sim_grid.append(row)
                grid_lookup[(k, f, v)] = row

    # Cross-check L across all 12 (k, f) cells against stored E19_failure_map/analysis.json
    e19_ref_map = e19_summary_lookup()
    e19_crosscheck = []
    max_e19_diff = 0.0
    max_e19_rel_diff = 0.0
    for k in SIM_KS:
        for f in SIM_FS:
            L_row = grid_lookup[(k, f, 'L')]
            ref = e19_ref_map.get((k, f))
            if ref is None:
                e19_crosscheck.append(dict(k=k, f=f, found=False))
                continue
            pairs = dict(
                e_S_mean=(L_row['e_S']['mean'], ref['e_S']['mean']),
                e_S_upper=(L_row['e_S']['upper'], ref['e_S']['upper']),
                q_mean=(L_row['q']['mean'], ref['q']['mean']),
                q_upper=(L_row['q']['upper'], ref['q']['upper']),
                r_mean=(L_row['r']['mean'], ref['r']['mean']),
                r_upper=(L_row['r']['upper'], ref['r']['upper']),
                excess_shift_mean=(L_row['excess_shift_mean'], ref['excess_shift_mean']),
            )
            diffs = {k_: abs(a - b) for k_, (a, b) in pairs.items()}
            rel_diffs = {k_: abs(a - b) / max(abs(b), 1.0) for k_, (a, b) in pairs.items()}
            md = max(diffs.values())
            mrd = max(rel_diffs.values())
            max_e19_diff = max(max_e19_diff, md)
            max_e19_rel_diff = max(max_e19_rel_diff, mrd)
            e19_crosscheck.append(dict(
                k=k, f=f, found=True,
                max_abs_diff=float(md),
                max_rel_diff=float(mrd),
                guard_eq=bool(L_row['guard_pass'] == ref['guard_pass']),
                diffs=diffs,
                rel_diffs=rel_diffs,
            ))

    # Paired comparisons vs L & pre-specified reading rule
    paired_rows = []
    paired_lookup = {}
    reading_rule = {}
    for v in CANDIDATES:
        cond1_cells = []
        cond2_cells = []
        for k in SIM_KS:
            for f in SIM_FS:
                L_es = np.array(grid_lookup[(k, f, 'L')]['e_S']['per_sim'], float)
                V_es = np.array(grid_lookup[(k, f, v)]['e_S']['per_sim'], float)
                diff_es = V_es - L_es
                wins = int(np.sum(V_es < L_es))
                ties = int(np.sum(V_es == L_es))
                losses = int(np.sum(V_es > L_es))
                mean_diff_es = float(grid_lookup[(k, f, v)]['e_S']['mean'] - grid_lookup[(k, f, 'L')]['e_S']['mean'])
                mean_diff_q = float(grid_lookup[(k, f, v)]['q']['mean'] - grid_lookup[(k, f, 'L')]['q']['mean'])
                mean_diff_r = float(grid_lookup[(k, f, v)]['r']['mean'] - grid_lookup[(k, f, 'L')]['r']['mean'])
                prow = dict(
                    variant=v, k=int(k), f=float(f),
                    wins_below_L=wins, ties_with_L=ties, losses_above_L=losses, n_sims=len(TB.SIMS),
                    mean_diff_e_S=mean_diff_es,
                    median_diff_e_S=float(np.median(diff_es)),
                    mean_diff_q=mean_diff_q,
                    mean_diff_r=mean_diff_r,
                )
                paired_rows.append(prow)
                paired_lookup[(v, k, f)] = prow
                if f in (0.02, 0.05):
                    cond1_cells.append(dict(
                        k=int(k), f=float(f),
                        wins_below_L=wins,
                        required=RULE_MIN_WINS,
                        passes=bool(wins >= RULE_MIN_WINS),
                        mean_diff_e_S=mean_diff_es,
                    ))
                if f == 0.2:
                    es_ok = bool(np.isfinite(mean_diff_es) and abs(mean_diff_es) <= RULE_F02_TOL)
                    q_ok = bool(np.isfinite(mean_diff_q) and abs(mean_diff_q) <= RULE_F02_TOL)
                    cond2_cells.append(dict(
                        k=int(k), f=0.2,
                        abs_diff_mean_e_S=float(abs(mean_diff_es)),
                        abs_diff_mean_q=float(abs(mean_diff_q)),
                        tol=RULE_F02_TOL,
                        e_S_within_tol=es_ok,
                        q_within_tol=q_ok,
                        passes=bool(es_ok and q_ok),
                    ))
        c1_ok = all(c['passes'] for c in cond1_cells)
        c2_ok = all(c['passes'] for c in cond2_cells)
        reading_rule[v] = dict(
            repairs_boundary=bool(c1_ok and c2_ok),
            condition_1_boundary_wins=dict(passes=bool(c1_ok), cells=cond1_cells),
            condition_2_f02_stability=dict(passes=bool(c2_ok), cells=cond2_cells),
        )

    # 3. Score real-data arm in parallel (6 datasets x 2 fractions = 12 jobs)
    real_jobs = [
        (ds, f, [x['fate'] for x in elig[ds][f'{f:g}']['included']])
        for f in REAL_FS for ds in U.TIER1
    ]
    with mp.get_context('fork').Pool(min(procs, len(real_jobs))) as pool:
        real_parts = pool.map(_summarise_real_ds_f, real_jobs, chunksize=1)

    real_per = {f'{f:g}': {v: {} for v in VARIANTS} for f in REAL_FS}
    for ds, f, by_v in real_parts:
        fk = f'{f:g}'
        for v in VARIANTS:
            real_per[fk][v][ds] = by_v[v]

    real_summary = {}
    for f in REAL_FS:
        fk = f'{f:g}'
        real_summary[fk] = dict(
            excluded_fates={ds: elig[ds][fk]['excluded'] for ds in U.TIER1},
            included_counts={ds: elig[ds][fk]['n_included'] for ds in U.TIER1},
            variants={},
        )
        for v in VARIANTS:
            per_ds = real_per[fk][v]
            vals = {
                ds: dict(e_S=r['e_S']['value'], q=r['q']['value'], loss=r['loss']['value'])
                for ds, r in per_ds.items() if r['guard']
            }
            five = {ds: x for ds, x in vals.items() if ds != 'crest'}
            real_summary[fk]['variants'][v] = dict(
                datasets=per_ds,
                counted=sorted(vals),
                across_all=PC.across(vals) if vals else None,
                across_no_crest=PC.across(five) if five else None,
            )

    # 4. Collect RUNS.tsv timing / memory stats if present
    runs_stats = _read_runs_stats()

    # 5. Write analysis.json, figure, and REPORT.md
    analysis = dict(
        made=time.strftime('%Y-%m-%d %H:%M:%S'),
        status='exploratory (does not change the locked estimator)',
        variants=list(VARIANTS),
        sim_grid=sim_grid,
        sim_paired_vs_L=paired_rows,
        reading_rule=reading_rule,
        e19_crosscheck=dict(
            max_abs_diff=float(max_e19_diff),
            max_rel_diff=float(max_e19_rel_diff),
            cells=e19_crosscheck,
        ),
        real_fate_eligibility=elig,
        real_descriptive=real_summary,
        runs_stats=runs_stats,
        analyse_seconds=round(time.time() - t0, 2),
    )
    with open(os.path.join(OUT, 'analysis.json'), 'w') as fh:
        json.dump(analysis, fh, indent=1, default=lambda o: o.tolist() if hasattr(o, 'tolist') else str(o))

    _plot_e21_figure(grid_lookup, paired_lookup)
    _write_report(analysis, grid_lookup, paired_lookup)
    print(f"E21 analyse finished in {analysis['analyse_seconds']}s | E19 max_diff={max_e19_diff:.3e}", flush=True)
    for v in CANDIDATES:
        rr = reading_rule[v]
        print(f"  {v}: repairs_boundary={rr['repairs_boundary']} "
              f"(cond1={rr['condition_1_boundary_wins']['passes']}, cond2={rr['condition_2_f02_stability']['passes']})",
              flush=True)
    return 0


def _read_runs_stats():
    p = os.path.join(OUT, 'RUNS.tsv')
    meta_p = os.path.join(OUT, 'run_meta.json')
    out = dict(run_meta=json.load(open(meta_p)) if os.path.exists(meta_p) else None)
    if not os.path.exists(p):
        return out
    by_arm = {}
    with open(p) as fh:
        hdr = fh.readline().strip().split('\t')
        for ln in fh:
            parts = ln.strip().split('\t')
            if len(parts) < 8:
                continue
            arm = parts[0]
            sec = float(parts[6])
            rss = float(parts[7])
            by_arm.setdefault(arm, []).append((sec, rss))
    for arm, vals in by_arm.items():
        secs = [x[0] for x in vals]
        rsss = [x[1] for x in vals]
        out[arm] = dict(
            tasks=len(vals),
            total_cpu_seconds=round(float(np.sum(secs)), 1),
            mean_seconds=round(float(np.mean(secs)), 2),
            max_seconds=round(float(np.max(secs)), 2),
            peak_rss_mb=round(float(np.max(rsss)), 1),
        )
    return out


def _fmt(val, digits=3):
    if val is None or not np.isfinite(val):
        return 'NA'
    return f'{val:.{digits}f}'


def _write_report(analysis, grid_lookup, paired_lookup):
    lines = [
        '# E21 Report: The List Cut When One Cell Weighs More Than k − 1',
        '',
        f"Generated: {analysis['made']}  ",
        'Status: Exploratory. E21 does not change the locked estimator (`test_b.weighted_lists` was not modified).',
        '',
        '## 1. Setup, Commands, Wall Times, and Memory',
        '',
        '- Plan: `results/prep/E21/PLAN.md`',
        '- Code: `code/e21_list_cut.py`',
        '- Setting: `results/prep/E21/setting.json` (1 thread per worker, 1 worker per core, `parallel_units.CONTRACT`)',
        '- Receipts: `results/prep/E21/verify.json`, `results/prep/E21/RUNS.tsv`, `results/prep/E21/analysis.json`',
        '- Figure: `results/prep/E21/e21_list_cut.svg`, `results/prep/E21/e21_list_cut.png`, `results/prep/E21/e21_list_cut.provenance.tsv`',
        '',
    ]
    rs = analysis.get('runs_stats', {})
    rm = rs.get('run_meta')
    if rm:
        lines.append(f"Run command: `{rm.get('command', '')}`  ")
        lines.append(f"Host: `{rm.get('host', '')}` | Wall time: `{rm.get('wall_seconds')} s` | "
                     f"Cores: `{rm.get('cores')}` | Memory cap: `{rm.get('max_gib')} GiB`")
        lines.append('')
    for arm in ('sim', 'real'):
        if arm in rs:
            a = rs[arm]
            lines.append(f"- `{arm}` arm (`RUNS.tsv`): {a['tasks']} tasks, total CPU `{a['total_cpu_seconds']} s`, "
                         f"mean `{a['mean_seconds']} s`/task (max `{a['max_seconds']} s`), peak worker RSS `{a['peak_rss_mb']} MB`.")
    lines.append(f"- E19 cross-check across all 12 simulation `(k, f)` cells for `L` (`analysis.json` vs `results/prep/E19_failure_map/analysis.json`): "
                 f"max abs difference `{analysis['e19_crosscheck']['max_abs_diff']:.3e}`, "
                 f"max rel difference `{analysis['e19_crosscheck']['max_rel_diff']:.3e}`.")
    lines += ['', '## 2. Pre-Specified Reading Rule Verdict (Simulations, `analysis.json`)', '',
              'A variant repairs the boundary if (1) its `e_S` is strictly below `L` in at least 15/20 simulations (paired by simulation and mask) at both `f = 0.02` and `f = 0.05` at every `k ∈ {10, 15, 30}`, and (2) at `f = 0.2`, its mean `e_S` and mean `q` are both within `0.01` of `L` at every `k ∈ {10, 15, 30}`.',
              '',
              '| variant | repairs boundary | cond 1 (>=15/20 wins at f=0.02 & 0.05, all k) | min wins (/20) | cond 2 (|Δe_S| & |Δq| <= 0.01 at f=0.2, all k) | max |Δe_S| at 0.2 | max |Δq| at 0.2 |',
              '|---|---|---|---|---|---|---|']
    for v in CANDIDATES:
        rr = analysis['reading_rule'][v]
        c1 = rr['condition_1_boundary_wins']
        c2 = rr['condition_2_f02_stability']
        min_w = min(c['wins_below_L'] for c in c1['cells'])
        max_de = max(c['abs_diff_mean_e_S'] for c in c2['cells'])
        max_dq = max(c['abs_diff_mean_q'] for c in c2['cells'])
        lines.append(
            f"| {v} | **{rr['repairs_boundary']}** | {c1['passes']} | {min_w}/20 | "
            f"{c2['passes']} | {_fmt(max_de, 4)} | {_fmt(max_dq, 4)} |"
        )

    lines += ['', '## 3. Simulation Grid Results (Design A, True Weights, 20 Sims × 20 Draws, `analysis.json`)', '',
              '| k | f | w | variant | guard (/20) | e_S mean (upper) | q mean (upper) | r mean (upper) | wins < L (/20) | Δe_S vs L |',
              '|---|---|---|---|---|---|---|---|---|---|']
    for k in SIM_KS:
        for f in SIM_FS:
            for v in VARIANTS:
                c = grid_lookup[(k, f, v)]
                if v == 'L':
                    w_str, de_str = '—', '—'
                else:
                    pr = paired_lookup[(v, k, f)]
                    w_str = f"{pr['wins_below_L']}/20"
                    de_str = f"{pr['mean_diff_e_S']:+.4f}"
                lines.append(
                    f"| {k} | {f:g} | {c['nominal_weight']:g} | {v} | {c['guard_pass']} | "
                    f"{_fmt(c['e_S']['mean'])} ({_fmt(c['e_S']['upper'])}) | "
                    f"{_fmt(c['q']['mean'])} ({_fmt(c['q']['upper'])}) | "
                    f"{_fmt(c['r']['mean'])} ({_fmt(c['r']['upper'])}) | {w_str} | {de_str} |"
                )

    lines += ['', '## 4. Real-Data Descriptive Arm (`f ∈ {0.02, 0.05}`, Exact Neighbours, Nominal Weights, Draws 0–5)', '',
              'Only fates keeping at least 3 cells (`int(round(f * n_end)) >= 3`) are included. These runs are descriptive only.',
              '', '### Left-out fates (`analysis.json`)', '']
    for f in REAL_FS:
        fk = f'{f:g}'
        exc_parts = []
        for ds in U.TIER1:
            ex = analysis['real_fate_eligibility'][ds][fk]['excluded']
            if ex:
                exc_parts.append(f"{ds}: " + ', '.join(f"{x['fate']} (n={x['n_end']}, kept={x['n_kept']})" for x in ex))
        n_inc = sum(analysis['real_fate_eligibility'][ds][fk]['n_included'] for ds in U.TIER1)
        n_exc = sum(analysis['real_fate_eligibility'][ds][fk]['n_excluded'] for ds in U.TIER1)
        lines.append(f"- `f = {fk}` (`{n_inc}/39` fates included, `{n_exc}` left out): " + ('; '.join(exc_parts) if exc_parts else 'none') + '.')

    for f in REAL_FS:
        fk = f'{f:g}'
        lines += ['', f'### Real-data across-dataset summary at `f = {fk}` (`analysis.json`)', '',
                  '| variant | counted datasets | e_S mean (upper) | q mean (upper) | K loss mean (upper) |',
                  '|---|---|---|---|---|']
        for v in VARIANTS:
            vs = analysis['real_descriptive'][fk]['variants'][v]
            ac = vs['across_all'] or {}
            if 'S' in ac:
                lines.append(
                    f"| {v} | {len(vs['counted'])} ({', '.join(vs['counted'])}) | "
                    f"{_fmt(ac['S']['mean'])} ({_fmt(ac['S']['upper'])}) | "
                    f"{_fmt(ac['P']['mean'])} ({_fmt(ac['P']['upper'])}) | "
                    f"{_fmt(ac['K']['mean'], 4)} ({_fmt(ac['K']['upper'], 4)}) |"
                )
            else:
                lines.append(f"| {v} | {len(vs['counted'])} ({', '.join(vs['counted'])}) | {ac.get('verdict', 'NA')} | — | — |")

        lines += ['', f'### Real-data per-dataset metrics at `f = {fk}` (`analysis.json`)', '',
                  '| dataset | fates | variant | guard | e_S | q | K (loss) |',
                  '|---|---|---|---|---|---|---|']
        for ds in U.TIER1:
            n_inc = analysis['real_fate_eligibility'][ds][fk]['n_included']
            n_tot = analysis['real_fate_eligibility'][ds][fk]['n_total']
            for v in VARIANTS:
                r = analysis['real_descriptive'][fk]['variants'][v]['datasets'][ds]
                lines.append(
                    f"| {ds} | {n_inc}/{n_tot} | {v} | {r['guard']} | "
                    f"{_fmt(r['e_S']['value'])} | {_fmt(r['q']['value'])} | "
                    f"{_fmt(r['loss']['value'], 4) if r.get('loss') else 'NA'} |"
                )

    lines += ['', '## 5. Deviations, Failures, and Pending Items', '',
              '- Deviations from `PLAN.md`: none.',
              '- Pending items: none.',
              '- Scope note: E21 is exploratory and does not alter the locked estimator (`test_b.weighted_lists`).',
              '']
    with open(os.path.join(OUT, 'REPORT.md'), 'w') as fh:
        fh.write('\n'.join(lines))


# ---------------------------------------------------------------------------------------------- CLI
def main(argv):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='act', required=True)

    p_v = sub.add_parser('verify')
    p_v.add_argument('--cores', default='0-19')
    p_v.add_argument('--real-datasets', default='')

    p_vi = sub.add_parser('verify-invariants-child')
    p_vi.add_argument('out_file')

    p_vs = sub.add_parser('verify-sim-child')
    p_vs.add_argument('tasks_file')
    p_vs.add_argument('out_file')

    p_vr = sub.add_parser('verify-real-child')
    p_vr.add_argument('tasks_file')
    p_vr.add_argument('out_file')

    p_run = sub.add_parser('run')
    p_run.add_argument('--cores', default='0-19')
    p_run.add_argument('--max-gib', type=float, default=46.0)
    p_run.add_argument('--arm', choices=('all', 'sim', 'real'), default='all')

    p_sf = sub.add_parser('sim-full-worker')
    p_sf.add_argument('sims_file')

    p_sw = sub.add_parser('sim-worker')
    p_sw.add_argument('--me', type=int, required=True)
    p_sw.add_argument('--n', type=int, required=True)
    p_sw.add_argument('--core', type=int, required=True)

    p_rw = sub.add_parser('real-worker')
    p_rw.add_argument('tasks_file')
    p_rw.add_argument('--me', type=int, required=True)
    p_rw.add_argument('--n', type=int, required=True)
    p_rw.add_argument('--core', type=int, required=True)

    p_an = sub.add_parser('analyse')
    p_an.add_argument('--cores', default='0-19')

    a = ap.parse_args(argv)
    if a.act == 'verify':
        ds = [x for x in a.real_datasets.split(',') if x] or None
        return verify(PU.cores_of(a.cores), real_datasets=ds)
    if a.act == 'verify-invariants-child':
        return _verify_invariants_child(a.out_file)
    if a.act == 'verify-sim-child':
        return _verify_sim_child(a.tasks_file, a.out_file)
    if a.act == 'verify-real-child':
        return _verify_real_child(a.tasks_file, a.out_file)
    if a.act == 'run':
        return run(PU.cores_of(a.cores), a.max_gib, arm=a.arm)
    if a.act == 'sim-full-worker':
        return _sim_full_worker(a.sims_file)
    if a.act == 'sim-worker':
        return sim_worker(a.me, a.n, a.core)
    if a.act == 'real-worker':
        return real_worker(a.tasks_file, a.me, a.n, a.core)
    if a.act == 'analyse':
        cores = PU.cores_of(a.cores)
        if os.environ.get('E21_ANALYSE_CHILD') != '1':
            env = dict(PU.contract_env(1), E21_ANALYSE_CHILD='1')
            return subprocess.run(
                ['taskset', '-c', ','.join(map(str, cores)), sys.executable, '-I', '-B',
                 os.path.abspath(__file__), 'analyse', '--cores', a.cores],
                env=env,
            ).returncode
        return analyse(min(len(cores), 24))
    return 2


if __name__ == '__main__':
    try:
        rc = main(sys.argv[1:])
    except BaseException:
        import traceback
        traceback.print_exc()
        rc = 1
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(rc or 0)
