"""E29: CellRank 2 PseudotimeKernel with design-weighted diffusion pseudotime (DPT).

Reuses E1 cached bundles, exact thinned masks, and E1 stored CR-PT full / unweighted / twin arrays
(results/prep/E1/CR-PT/) without modifying E1 or any frozen confirmation file.
Tests three DPT variants on all 6 Tier-1 datasets x 39 fates x 6 draws (234 thinned units):
  w_pca_dpt      : DPT with unweighted operator on weighted-PCA neighbour graph (pcw, Dw, cw)
  w_full_dpt     : DPT with exact replicated-equivalent design-weighted diffusion operator on (pcw, Dw, cw)
  fixed_full_dpt : unthinned full-snapshot DPT held fixed on retained cells (direct test of ordering perturbation)
"""
import argparse
import concurrent.futures
import json
import os
import platform
import queue
import socket
import subprocess
import sys
import threading
import time

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import eigsh

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
PREP = os.path.join(ROOT, 'results', 'prep')
OUT = os.path.join(PREP, 'E29')
R = 6
F = 0.2
W5 = 5

sys.path.insert(0, HERE)
import jumplib as J  # noqa: E402
import parallel_units as PU  # noqa: E402
import prep_units as U  # noqa: E402
import protocol_b as P  # noqa: E402
import protocol_confirm as PC  # noqa: E402


def dpt_weighted(pcs, conn, start, m, n_comps=15, n_dcs=10):
    """Exact design-weighted DPT (equivalent to replicating cell j m_j times).
    Matches Scanpy sc.tl.diffmap(n_comps=15) + sc.tl.dpt(n_dcs=10) at m == 1 to float32 precision."""
    m = np.asarray(m, dtype=np.float64)
    W = sp.csr_matrix(conn, dtype=np.float64)
    q = np.asarray(W @ m).ravel()
    q_inv = np.where(q > 0, 1.0 / q, 0.0)
    K = sp.diags(q_inv) @ W @ sp.diags(q_inv)
    d = np.asarray(K @ m).ravel()
    z_inv = np.where(d > 0, 1.0 / np.sqrt(d), 0.0)
    sm = np.sqrt(m)
    s = sm * z_inv
    S_sym = (sp.diags(s) @ K @ sp.diags(s)).tocsr()
    nc = min(S_sym.shape[0] - 1, n_comps)
    v0 = np.random.RandomState(0).standard_normal(S_sym.shape[0])
    evals, evecs = eigsh(S_sym, k=nc, which='LM', v0=v0)
    order = np.argsort(-evals)
    evals = evals[order].astype(np.float32)[:n_dcs]
    ebasis = (evecs[:, order] / sm[:, None]).astype(np.float32)[:, :n_dcs]
    st = np.flatnonzero(start)
    w_st = m[st]
    mu_st = (pcs[st] * w_st[:, None]).sum(0) / w_st.sum()
    iroot = int(st[np.argmin(((pcs[st] - mu_st) ** 2).sum(1))])
    n_cc, labels = connected_components(W, directed=False)
    row = np.zeros(len(m), dtype=np.float64)
    for j in range(evals.size):
        diff = ebasis[iroot, j] - ebasis[:, j]
        if evals[j] < 0.9994:
            row += ((evals[j] / (1.0 - evals[j])) * diff) ** 2
        else:
            row += diff ** 2
    dpt = np.sqrt(row)
    if n_cc > 1:
        dpt[labels != labels[iroot]] = np.inf
    fin = np.isfinite(dpt)
    if fin.any() and dpt[fin].max() > 0:
        dpt[fin] /= dpt[fin].max()
    dpt[~fin] = dpt[fin].max() if fin.any() else 0.0
    return dpt


def _parse_cores(spec):
    out = []
    for part in spec.split(','):
        if '-' in part:
            a, b = part.split('-', 1)
            out.extend(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return out


def _unit_path(variant, ds, fate, draw):
    uname = P.unit_name(dict(design='A', group=fate, f=F, draw=draw))
    return os.path.join(OUT, variant, ds, 'units', uname + '.npz')


def _worker_dataset(ds):
    """Run all missing fates x draws for one dataset (invoked in a single-thread pinned subprocess)."""
    B = U.load_bundle(PREP, ds)
    K = len(B['ends'])
    start_all = B['is_start']
    e1_dir = os.path.join(PREP, 'E1', 'CR-PT', ds, 'units')

    # 1. Verify m=1 unit-weight equivalence on full snapshot against E1 stored full.npz
    full_e1 = dict(np.load(os.path.join(e1_dir, 'full.npz')))['GA']
    kidx_full = np.arange(B['n'])
    pc0_f = P.pcs(B, kidx_full, np.ones(B['n'], int), 'fixed')
    Dm_f, conn_f = U.neighbours_exact(pc0_f)
    pt_stock_f = U.dpt_of(pc0_f, Dm_f, conn_f, start_all)
    vpath = os.path.join(OUT, 'verify', f'{ds}.json')
    if os.path.exists(vpath):
        verify_rec = json.load(open(vpath))
    else:
        pt_w1_f = dpt_weighted(pc0_f, conn_f, start_all, np.ones(B['n']))
        H_w1_f = J.solve(U.pt_transition(Dm_f, conn_f, pt_w1_f), B['end_of'], K).H
        verify_rec = dict(
            dataset=ds,
            pt_max_abs_diff=float(np.abs(pt_stock_f - pt_w1_f).max()),
            H_max_abs_diff=float(np.nanmax(np.abs(full_e1 - H_w1_f))),
        )
        os.makedirs(os.path.dirname(vpath), exist_ok=True)
        with open(vpath, 'w') as fh:
            json.dump(verify_rec, fh, indent=1)

    # Link/copy E1 full.npz and twins once per variant so protocol_b.summarise_design works directly
    for var in ('w_pca_dpt', 'w_full_dpt', 'fixed_full_dpt'):
        udir = os.path.join(OUT, var, ds, 'units')
        os.makedirs(udir, exist_ok=True)
        dst_full = os.path.join(udir, 'full.npz')
        if not os.path.exists(dst_full):
            np.savez_compressed(dst_full, GA=full_e1)

    t0 = time.time()
    n_done = 0
    for fate in B['ends']:
        fi = B['ends'].index(fate)
        for draw in range(R):
            u_name = P.unit_name(dict(design='A', group=fate, f=F, draw=draw))
            t_name = P.unit_name(dict(design='TA', group=fate, f=F, draw=draw))
            e1_u = os.path.join(e1_dir, u_name + '.npz')
            e1_t = os.path.join(e1_dir, t_name + '.npz')
            p_pca = _unit_path('w_pca_dpt', ds, fate, draw)
            p_full = _unit_path('w_full_dpt', ds, fate, draw)
            p_fix = _unit_path('fixed_full_dpt', ds, fate, draw)
            # Ensure twin file copied for protocol_b
            for var in ('w_pca_dpt', 'w_full_dpt', 'fixed_full_dpt'):
                dst_t = os.path.join(OUT, var, ds, 'units', t_name + '.npz')
                if not os.path.exists(dst_t):
                    os.makedirs(os.path.dirname(dst_t), exist_ok=True)
                    tz = dict(np.load(e1_t))
                    np.savez_compressed(dst_t, **tz)
            need_pca = not os.path.exists(p_pca)
            need_full = not os.path.exists(p_full)
            need_fix = not os.path.exists(p_fix)
            if not (need_pca or need_full or need_fix):
                continue

            uz = dict(np.load(e1_u))
            keep = uz['keep']
            read = uz['read']
            kidx = np.flatnonzero(keep)
            pos = np.full(B['n'], -1)
            pos[kidx] = np.arange(len(kidx))
            rpos = pos[read]

            # Exact nominal weights: W5 on kept cells of the thinned end population (outside scored cells)
            scored_mask = np.zeros(B['n'], bool)
            scored_mask[B['scored']] = True
            m_all = np.ones(B['n'], int)
            m_all[(B['end_of'] == fi) & ~scored_mask & keep] = W5
            m = m_all[kidx]
            end_of = B['end_of'][kidx]

            pcw = P.pcs(B, kidx, m, 'fixed')
            Dw, cw = U.neighbours_exact(pcw)

            to_save = []
            if need_pca:
                pt_pca = dpt_weighted(pcw, cw, start_all[kidx], np.ones(len(kidx)))
                to_save.append((p_pca, J.solve(U.col_weighted(U.pt_transition(Dw, cw, pt_pca), m), end_of, K).H))
            if need_full:
                pt_full = dpt_weighted(pcw, cw, start_all[kidx], m)
                to_save.append((p_full, J.solve(U.col_weighted(U.pt_transition(Dw, cw, pt_full), m), end_of, K).H))
            if need_fix:
                pt_fix = pt_stock_f[kidx]
                to_save.append((p_fix, J.solve(U.col_weighted(U.pt_transition(Dw, cw, pt_fix), m), end_of, K).H))

            for path, H in to_save:
                os.makedirs(os.path.dirname(path), exist_ok=True)
                tmp = path + '.partial.npz'
                np.savez_compressed(tmp, keep=keep, read=read, GA=uz['GA'], **{'GA-w': H[rpos]})
                os.replace(tmp, path)
            n_done += 1

    dt = time.time() - t0
    print(f'E29 {ds:10s}: {n_done} units in {dt:.1f}s | verify m=1 pt_diff={verify_rec["pt_max_abs_diff"]:.2e} '
          f'H_diff={verify_rec["H_max_abs_diff"]:.2e}', flush=True)


def run_all(cores):
    os.makedirs(OUT, exist_ok=True)
    cpu = ''
    try:
        with open('/proc/cpuinfo') as fh:
            cpu = next((ln.split(':', 1)[1].strip() for ln in fh if ln.startswith('model name')), '')
    except OSError:
        pass
    setting = dict(
        made=time.strftime('%Y-%m-%d %H:%M:%S'),
        hardware='cpu',
        threads=1,
        cores=list(cores),
        nice=19,
        python=platform.python_version(),
        host=socket.gethostname(),
        cpu=cpu,
    )
    with open(os.path.join(OUT, 'setting.json'), 'w') as fh:
        json.dump(setting, fh, indent=1)

    q = queue.Queue()
    for c in cores:
        q.put(str(c))
    lock = threading.Lock()
    runs_path = os.path.join(OUT, 'RUNS.tsv')
    if not os.path.exists(runs_path):
        with open(runs_path, 'w') as fh:
            fh.write('dataset\tpid\tstart_time\tcore\trc\tseconds\n')

    def _launch(ds):
        c = q.get()
        try:
            env = os.environ.copy()
            env.update(PU.CONTRACT)
            env['CUDA_VISIBLE_DEVICES'] = ''
            cmd = ['taskset', '-c', c, 'nice', '-n', '19', sys.executable, '-I', os.path.abspath(__file__),
                   'worker', '--dataset', ds]
            logf = os.path.join(OUT, 'logs', f'{ds}.log')
            os.makedirs(os.path.dirname(logf), exist_ok=True)
            st = time.strftime('%Y-%m-%dT%H:%M:%S')
            t0 = time.time()
            with open(logf, 'w') as fh:
                proc = subprocess.Popen(cmd, env=env, stdout=fh, stderr=subprocess.STDOUT)
                pid = proc.pid
                rc = proc.wait()
            dt = time.time() - t0
            with lock:
                with open(runs_path, 'a') as fh:
                    fh.write(f'{ds}\t{pid}\t{st}\t{c}\t{rc}\t{dt:.2f}\n')
            txt = open(logf).read().strip().splitlines()
            tail = txt[-1] if txt else ''
            print(f'  [{ds}] core={c} rc={rc} ({dt:.1f}s): {tail}', flush=True)
            return rc
        finally:
            q.put(c)

    with concurrent.futures.ThreadPoolExecutor(max_workers=len(cores)) as ex:
        rcs = list(ex.map(_launch, U.TIER1))
    return 0 if all(r == 0 for r in rcs) else 1


def analyse():
    prep = json.load(open(os.path.join(PREP, 'analysis.json')))
    e1_pt = prep['analyses']['E1|CR-PT']
    e1_ck = prep['analyses']['E1|CR-CK']
    e1_ga = prep['analyses']['E1|GA']

    verify = {}
    for ds in U.TIER1:
        vp = os.path.join(OUT, 'verify', f'{ds}.json')
        if os.path.exists(vp):
            verify[ds] = json.load(open(vp))

    variants = {}
    for var in ('w_pca_dpt', 'w_full_dpt', 'fixed_full_dpt'):
        per_ds = {}
        values = {}
        for ds in U.TIER1:
            B = U.load_bundle(PREP, ds)
            udir = os.path.join(OUT, var, ds, 'units')
            groups, per, _ = P.summarise_design(B, udir, 'A', R, ests=('GA', 'GA-w'), f=F, with_skill=True)
            rules = P.rules_on_design(B, groups, per, 'A')
            g = rules['GA-w']
            gd = rules['guard']
            guard_ratio = float(gd['C_twin'] / gd['C_GA']) if gd.get('C_GA') else float('nan')
            per_ds[ds] = dict(
                guard=gd['holds'],
                guard_ratio=guard_ratio,
                C_GA=float(gd['C_GA']),
                C_twin=float(gd['C_twin']),
                e_S=g['e_S'],
                q=g['q'],
                loss=g['loss'],
                rule_S=g['rule_S'],
                rule_P=g['rule_P'],
                rule_K=g['rule_K'],
            )
            if rules['guard']['holds']:
                values[ds] = dict(e_S=g['e_S']['value'], q=g['q']['value'], loss=g['loss']['value'])
        ax = PC.across(values)
        variants[var] = dict(datasets=per_ds, counted=sorted(values), across=ax)

    res = dict(
        made=time.strftime('%Y-%m-%d %H:%M:%S'),
        verify_m1=verify,
        reference=dict(
            GA_w=dict(counted=e1_ga['counted'], across=e1_ga['across']),
            CR_CK_w=dict(counted=e1_ck['counted'], across=e1_ck['across']),
            CR_PT_w_unweighted_dpt=dict(counted=e1_pt['counted'], across=e1_pt['across'],
                                        datasets={ds: dict(guard=d['guard'], e_S=d['e_S']['value'], q=d['q']['value'],
                                                           loss=d['loss']['value'])
                                                  for ds, d in e1_pt['datasets'].items() if ds in U.TIER1}),
        ),
        variants=variants,
    )
    out_json = os.path.join(OUT, 'analysis.json')
    with open(out_json, 'w') as fh:
        json.dump(res, fh, indent=1, default=lambda o: o.tolist() if hasattr(o, 'tolist') else str(o))

    lines = [
        '# E29 Report: CellRank 2 `PseudotimeKernel` with Design-Weighted DPT',
        '',
        f"Generated: {res['made']}",
        '',
        '| variant | guard | e_S mean [UL] (S) | q mean [UL] (P) | K mean [UL] (K) |',
        '|---|---:|---|---|---|',
    ]
    for lab, node in [
        ('GA-w (reference)', res['reference']['GA_w']),
        ('CR-CK-w (reference)', res['reference']['CR_CK_w']),
        ('CR-PT-w, unweighted DPT (E1)', res['reference']['CR_PT_w_unweighted_dpt']),
        ('CR-PT-w, weighted-PCA DPT (E29)', variants['w_pca_dpt']),
        ('CR-PT-w, design-weighted DPT (E29)', variants['w_full_dpt']),
        ('CR-PT-w, fixed full-snapshot DPT (E29)', variants['fixed_full_dpt']),
    ]:
        ax = node['across']
        lines.append(
            f"| {lab} | {len(node['counted'])}/6 | "
            f"{ax['S']['mean']:.3f} [{ax['S']['upper']:.3f}] ({ax['S']['holds']}) | "
            f"{ax['P']['mean']:.3f} [{ax['P']['upper']:.3f}] ({ax['P']['holds']}) | "
            f"{ax['K']['mean']:.3f} [{ax['K']['upper']:.3f}] ({ax['K']['holds']}) |"
        )
    lines += ['', '## Per-dataset `e_S` comparison', '', '| dataset | E1 unweighted DPT | E29 weighted-PCA DPT | E29 design-weighted DPT | E29 fixed full-snapshot DPT |', '|---|---:|---:|---:|---:|']
    for ds in U.TIER1:
        r0 = res['reference']['CR_PT_w_unweighted_dpt']['datasets'][ds]
        r1 = variants['w_pca_dpt']['datasets'][ds]
        r2 = variants['w_full_dpt']['datasets'][ds]
        r3 = variants['fixed_full_dpt']['datasets'][ds]
        g = lambda r: '' if r['guard'] else ' (guard failed)'
        lines.append(f"| {ds} | {r0['e_S']:.3f}{g(r0)} | {r1['e_S']['value']:.3f}{g(r1)} | {r2['e_S']['value']:.3f}{g(r2)} | {r3['e_S']['value']:.3f}{g(r3)} |")
    with open(os.path.join(OUT, 'REPORT.md'), 'w') as fh:
        fh.write('\n'.join(lines) + '\n')
    print('\n'.join(lines), flush=True)
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=('run', 'worker', 'analyse', 'all'))
    ap.add_argument('--cores', default='16-19')
    ap.add_argument('--dataset', default=None)
    args = ap.parse_args()
    if args.cmd == 'worker':
        _worker_dataset(args.dataset)
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(0)
    cores = _parse_cores(args.cores)
    if args.cmd in ('run', 'all'):
        rc = run_all(cores)
        if rc != 0:
            sys.exit(rc)
    if args.cmd in ('analyse', 'all'):
        analyse()


if __name__ == '__main__':
    main()
