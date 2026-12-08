"""E19 Part 2: Failure map of design weights across f, weight error, k, and design (A, O) on 20 WF simulations.

Implements results/prep/E19_failure_map/PLAN.md.
"""
import argparse
import fcntl
import glob
import json
import multiprocessing as mp
import os
import socket
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..'))
PREP = os.path.join(ROOT, 'results', 'prep')
OUT = os.path.join(PREP, 'E19_failure_map')
DESIGNS = ('A', 'O')
FS = (0.02, 0.05, 0.1, 0.2, 0.5)
ALPHAS = (0.5, 1.0, 1.5)
KS = (10, 15, 30)
R = 20

sys.path.insert(0, HERE)
import jumplib as J  # noqa: E402
import parallel_units as PU  # noqa: E402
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


def weighted_sim_pcs(X, keep_idx, m):
    """Weighted-covariance PCA on low-dimensional simulation features (handles non-integer weights cleanly)."""
    Xk = np.asarray(X[keep_idx], dtype=np.float64)
    w = np.asarray(m, dtype=np.float64)
    mean = (w[:, None] * Xk).sum(axis=0) / w.sum()
    Xc = (Xk - mean) * np.sqrt(w)[:, None]
    _, _, Vt = np.linalg.svd(Xc, full_matrices=False)
    return (Xk - mean) @ Vt[:50].T


def neighbours_k(pcs, k):
    import anndata as ad
    import scanpy as sc
    a = ad.AnnData(np.zeros((len(pcs), 1), np.float32))
    a.obsm['X_pca'] = np.asarray(pcs, np.float32)
    sc.pp.neighbors(a, n_neighbors=int(k), n_pcs=pcs.shape[1], use_rep='X_pca', random_state=0)
    return a.obsp['distances'].tocsr(), a.obsp['connectivities'].tocsr()


def task_path(sim, design, f, k):
    return os.path.join(OUT, 'units', sim, f"{design}_f{f:g}_k{k}.npz")


def full_path(sim):
    return os.path.join(OUT, 'full', f"{sim}.npz")


def ensure_full(sim):
    fp = full_path(sim)
    if os.path.exists(fp):
        return dict(np.load(fp, allow_pickle=False))
    B = PS.bundle(sim)
    pcs = weighted_sim_pcs(B['X'], np.arange(B['n']), np.ones(B['n'], float))
    data = {}
    for k in KS:
        Dm, _ = neighbours_k(pcs, k)
        H = J.solve(J.sym_binary(Dm), B['end_of'], len(B['ends'])).H
        data[f'k{k}'] = H
    os.makedirs(os.path.dirname(fp), exist_ok=True)
    np.savez_compressed(fp + '.partial.npz', **data)
    os.replace(fp + '.partial.npz', fp)
    return data


def eval_task(B, full_data, sim, design, f, k):
    """Run all groups and R=20 draws for (sim, design, f, k) across ALPHAS=(0.5, 1.0, 1.5)."""
    full_GA = full_data[f'k{k}']
    groups = P.design_groups(B, design)
    K_ends = len(B['ends'])
    arrays = {}
    for g in groups:
        read_ref = None
        ga_list, tw_list = [], []
        gaw_lists = {a: [] for a in ALPHAS}
        for s in range(R):
            u = dict(design=design, group=g, f=f, draw=s)
            keep, kept, read = P.thin(B, u)
            if read_ref is None:
                read_ref = read
            kidx = np.flatnonzero(keep)
            pos = np.full(B['n'], -1)
            pos[kidx] = np.arange(len(kidx))
            # Unweighted GA
            pcs_u = weighted_sim_pcs(B['X'], kidx, np.ones(len(kidx), float))
            Dm_u, _ = neighbours_k(pcs_u, k)
            H_u = J.solve(J.sym_binary(Dm_u), B['end_of'][kidx], K_ends).H
            ga_list.append(H_u[pos[read]])
            # Twin GA
            tk = P.twin_keep(B, u, int(keep.sum()), read)
            tidx = np.flatnonzero(tk)
            tpos = np.full(B['n'], -1)
            tpos[tidx] = np.arange(len(tidx))
            pcs_t = weighted_sim_pcs(B['X'], tidx, np.ones(len(tidx), float))
            Dm_t, _ = neighbours_k(pcs_t, k)
            H_t = J.solve(J.sym_binary(Dm_t), B['end_of'][tidx], K_ends).H
            tw_list.append(H_t[tpos[read]])
            # Weighted GA-w for each multiplier alpha
            for a in ALPHAS:
                w = float(a / f)
                m = np.ones(B['n'], float)
                m[kept] = w
                mk = m[kidx]
                pcs_w = weighted_sim_pcs(B['X'], kidx, mk)
                Dm_w, _ = neighbours_k(pcs_w, k)
                W_w = TB.weighted_lists(Dm_w, mk, k=k)
                H_w = J.solve(W_w, B['end_of'][kidx], K_ends).H
                gaw_lists[a].append(H_w[pos[read]])
        key_g = g.replace('/', '_')
        arrays[f'{key_g}__read'] = read_ref
        arrays[f'{key_g}__full'] = full_GA[read_ref]
        arrays[f'{key_g}__xtrue'] = B['x_true'][read_ref]
        arrays[f'{key_g}__GA'] = np.array(ga_list)
        arrays[f'{key_g}__twin'] = np.array(tw_list)
        for a in ALPHAS:
            arrays[f'{key_g}__GAw_{a:g}'] = np.array(gaw_lists[a])
    return arrays


def tasks_all():
    return [(sim, d, f, k) for sim in TB.SIMS for d in DESIGNS for f in FS for k in KS]


def worker(me, n_w, core_id):
    from machine import heavy_window
    tasks = tasks_all()
    order = tasks[me::n_w] + [t for i, t in enumerate(tasks) if i % n_w != me]
    log = os.path.join(OUT, 'logs', f'worker_{me:02d}.log')
    tsv = os.path.join(OUT, 'logs', f'runs_{me:02d}.tsv')
    cache_B, cache_full = {}, {}
    done = 0
    for sim, d, f, k in order:
        p = task_path(sim, d, f, k)
        if os.path.exists(p):
            continue
        lock = os.path.join(OUT, 'locks', f'{sim}__{d}__f{f:g}__k{k}.lock')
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
                cache_full[sim] = ensure_full(sim)
            t0 = time.time()
            arrs = eval_task(cache_B[sim], cache_full[sim], sim, d, f, k)
            os.makedirs(os.path.dirname(p), exist_ok=True)
            np.savez_compressed(p + '.partial.npz', **arrs)
            os.replace(p + '.partial.npz', p)
            dt = time.time() - t0
            done += 1
            with open(tsv, 'a') as tf:
                tf.write(f'{sim}\t{d}\t{f:g}\t{k}\t{dt:.3f}\t{core_id}\n')
            say(log, f'{sim} {d} f={f:g} k={k}: {dt:.1f} s')
        finally:
            os.close(fd)
            if os.path.exists(lock):
                os.remove(lock)
    say(log, f'worker {me}: done {done}')
    return 0


def run(cores):
    from machine import heavy_window
    for d in ('logs', 'locks', 'full', 'units'):
        os.makedirs(os.path.join(OUT, d), exist_ok=True)
    log = os.path.join(OUT, 'run.log')
    held = open(os.path.join(OUT, '.run.lock'), 'w')
    try:
        fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        say(log, 'another run holds E19_failure_map: not started')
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

    # Pre-build full.npz across sims first to prevent lock races on full/<sim>.npz
    for sim in TB.SIMS:
        ensure_full(sim)

    tasks = tasks_all()
    todo = [t for t in tasks if not os.path.exists(task_path(*t))]
    say(log, f'run: {len(todo)}/{len(tasks)} tasks, {len(cores)} workers on {cores}, host {socket.gethostname()}')
    t0 = time.time()
    env = PU.contract_env(1)
    procs = [
        subprocess.Popen(
            ['taskset', '-c', str(c), sys.executable, '-I', '-B', os.path.abspath(__file__),
             'worker', '--me', str(i), '--n', str(len(cores)), '--core', str(c)],
            env=env, stdout=subprocess.DEVNULL,
            stderr=open(os.path.join(OUT, 'logs', f'worker_{i:02d}.err'), 'a'))
        for i, c in enumerate(cores)
    ]
    rcs = [p.wait() for p in procs]
    tsv_rows = ['sim\tdesign\tf\tk\tseconds\tcore\n']
    for tf in sorted(glob.glob(os.path.join(OUT, 'logs', 'runs_*.tsv'))):
        tsv_rows.extend(open(tf).readlines())
    with open(os.path.join(OUT, 'RUNS.tsv'), 'w') as fh:
        fh.writelines(tsv_rows)
    left = [t for t in tasks if not os.path.exists(task_path(*t))]
    say(log, f'run ended exits={sorted(set(rcs))} in {time.time() - t0:.0f}s; {len(left)} left')
    return 0 if not left and not any(rcs) else 1


# --------------------------------------------------------------------------------------------------------- analysis
def _score_sim_task(sim, d, f, k):
    z = dict(np.load(task_path(sim, d, f, k), allow_pickle=False))
    groups = sorted({key.rsplit('__', 1)[0] for key in z})
    out_by_alpha = {}
    # Load GA, twin once across groups
    for a in ALPHAS:
        wkey = f'GAw_{a:g}'
        per = {}
        dist_vals = {'GA': [], 'twin': [], wkey: []}
        for g in groups:
            ref = z[f'{g}__full']
            xt = z[f'{g}__xtrue']
            A_ga = z[f'{g}__GA']
            A_tw = z[f'{g}__twin']
            A_gw = z[f'{g}__{wkey}']
            ok = np.isfinite(ref).all(1)
            for A_ in (A_ga, A_tw, A_gw):
                ok &= np.isfinite(A_).all(axis=(0, 2))
            terms = {}
            for est, A_ in (('GA', A_ga), ('twin', A_tw), ('GA-w', A_gw)):
                c, nz = P.cell_terms(A_, ref, ok)
                Cj, Nj, _, _ = P.jack_pairs(A_, ref, ok)
                terms[est] = dict(ok=ok, c=c, n=nz, Cj=Cj, Nj=Nj)
                d_val = float(((A_[:, ok].mean(0) - xt[ok]) ** 2).sum(1).mean() - nz.mean() / R)
                dist_vals['GA-w' if est == 'GA-w' else est] = dist_vals.get('GA-w' if est == 'GA-w' else est, [])
                dist_vals[wkey if est == 'GA-w' else est].append(d_val)
            per[g] = dict(terms=terms)
        rules = P.rules_on_design(dict(ends=groups, kind='sim'), groups, per, d)
        m = rules['means']
        gaw = rules['GA-w']
        d_tw = float(np.mean(dist_vals['twin']))
        d_gw = float(np.mean(dist_vals[wkey]))
        r_val = float((d_gw - d_tw) / d_tw) if d_tw > 0 else float('nan')
        c_tw = m['twin']['C']
        excess = float(m['GA']['C'] / c_tw) if c_tw > 0 else float('nan')
        out_by_alpha[str(a)] = dict(
            guard=rules['guard']['holds'],
            e_S=gaw['e_S']['value'],
            q=gaw['q']['value'],
            r=r_val,
            excess_shift=excess,
            C_GA=m['GA']['C'],
            C_GAw=m['GA-w']['C'],
            C_twin=c_tw,
            N_GA=m['GA']['N'],
            N_GAw=m['GA-w']['N'],
        )
    return (sim, d, f, k), out_by_alpha


def _score_worker(tasks):
    return [_score_sim_task(*t) for t in tasks]


def _plot_heatmap(grid_rows):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    plt.rcParams['font.family'] = 'sans-serif'
    plt.rcParams['font.sans-serif'] = ['Arial', 'DejaVu Sans']

    fig, axes = plt.subplots(len(DESIGNS) * 2, len(KS), figsize=(13.5, 11.5), constrained_layout=True)
    alpha_labels = [f'{a:g}x' for a in ALPHAS]
    f_labels = [f'{f:g}' for f in FS]

    lookup = {(r['design'], r['k'], r['f'], r['alpha']): r for r in grid_rows}
    prov = ['design\tk\tf\talpha\te_S_mean\te_S_upper\tq_mean\tq_upper\tr_mean\texcess_shift\trule_S\trule_P\tpass_SP']

    for d_idx, d in enumerate(DESIGNS):
        for m_idx, (metric_key, title_m, vmin, vmax, cmap) in enumerate((
            ('e_S', 'Residual shift share e_S', 0.0, 1.0, 'RdYlBu_r'),
            ('q', 'Noise cost q', 0.0, 2.0, 'PuBuGn'),
        )):
            row_i = d_idx * 2 + m_idx
            for k_idx, k in enumerate(KS):
                ax = axes[row_i, k_idx]
                mat = np.full((len(ALPHAS), len(FS)), np.nan)
                for ai, a in enumerate(ALPHAS):
                    for fi, f in enumerate(FS):
                        cell = lookup[(d, k, f, a)]
                        mat[ai, fi] = cell[metric_key]['mean']
                ax.imshow(mat, aspect='auto', cmap=cmap, vmin=vmin, vmax=vmax, origin='lower')
                for ai, a in enumerate(ALPHAS):
                    for fi, f in enumerate(FS):
                        cell = lookup[(d, k, f, a)]
                        val = mat[ai, fi]
                        fail_sp = not (cell['rule_S'] and cell['rule_P'])
                        txt = f"{val:.2f}" if np.isfinite(val) else 'NA'
                        ax.text(fi, ai, txt, ha='center', va='center', fontsize=8,
                                color='white' if (np.isfinite(val) and val > (vmin + vmax) * 0.65) else 'black')
                        if fail_sp:
                            ax.add_patch(Rectangle((fi - 0.48, ai - 0.48), 0.96, 0.96, fill=False,
                                                   edgecolor='#b2182b', linewidth=1.8))
                        if metric_key == 'e_S':
                            prov.append(
                                f"{d}\t{k}\t{f:g}\t{a:g}\t{cell['e_S']['mean']:.6g}\t{cell['e_S']['upper']:.6g}\t"
                                f"{cell['q']['mean']:.6g}\t{cell['q']['upper']:.6g}\t{cell['r']['mean']:.6g}\t"
                                f"{cell['excess_shift_mean']:.6g}\t{cell['rule_S']}\t{cell['rule_P']}\t{not fail_sp}")
                ax.set_xticks(range(len(FS)))
                ax.set_xticklabels(f_labels, fontsize=8)
                ax.set_yticks(range(len(ALPHAS)))
                ax.set_yticklabels(alpha_labels, fontsize=8)
                if k_idx == 0:
                    ax.set_ylabel(f'Design {d}: {title_m}\nWeight mult.', fontsize=9)
                if row_i == 0:
                    ax.set_title(f'k = {k} neighbours', fontsize=10, fontweight='bold')
                if row_i == len(DESIGNS) * 2 - 1:
                    ax.set_xlabel('Thinning fraction f', fontsize=9)
    fig.suptitle('Where Design Weights Remove Shift or Fail Across Thinning, Weight Error, and k (Red outline = S or P fails)',
                 fontsize=11, fontweight='bold')
    for ext in ('svg', 'png'):
        fig.savefig(os.path.join(OUT, f'failure_map_heatmap.{ext}'), dpi=300)
    plt.close(fig)
    with open(os.path.join(OUT, 'failure_map_heatmap.provenance.tsv'), 'w') as fh:
        fh.write('\n'.join(prov) + '\n')


def analyse(procs):
    tasks = tasks_all()
    missing = [t for t in tasks if not os.path.exists(task_path(*t))]
    if missing:
        raise SystemExit(f'{len(missing)} tasks missing, e.g. {missing[:3]}')
    n = min(procs, len(tasks))
    shards = [tasks[i::n] for i in range(n)]
    with mp.get_context('fork').Pool(n) as pool:
        parts = pool.map(_score_worker, shards)
    by_task = {k: v for part in parts for k, v in part}

    grid_rows = []
    for d in DESIGNS:
        for k in KS:
            for f in FS:
                for a in ALPHAS:
                    ak = str(a)
                    recs = [by_task[(sim, d, f, k)][ak] for sim in TB.SIMS]
                    guards = sum(1 for r in recs if r['guard'])
                    es_vals = np.array([r['e_S'] for r in recs], float)
                    q_vals = np.array([r['q'] for r in recs if np.isfinite(r['q']) and r['C_GA'] > r['C_GAw']], float)
                    r_vals = np.array([r['r'] for r in recs if np.isfinite(r['r'])], float)
                    ex_vals = np.array([r['excess_shift'] for r in recs if np.isfinite(r['excess_shift'])], float)
                    es_up = float(PC.t_upper(es_vals)) if len(es_vals) >= 2 else float('nan')
                    q_up = float(PC.t_upper(q_vals)) if len(q_vals) >= 2 else float('nan')
                    rule_s = bool(guards >= 14 and np.isfinite(es_up) and es_vals.mean() <= P.RULE_S[0] and es_up < P.RULE_S[1])
                    rule_p = bool(rule_s and np.isfinite(q_up) and q_up < P.RULE_P_UPPER)
                    grid_rows.append(dict(
                        design=d, k=k, f=f, alpha=a, nominal_weight=float(a / f),
                        seeds=len(recs), guard_pass=guards,
                        e_S=dict(mean=float(es_vals.mean()), upper=es_up),
                        q=dict(mean=float(q_vals.mean()) if len(q_vals) else float('nan'), upper=q_up, n_pos=int(len(q_vals))),
                        r=dict(mean=float(r_vals.mean()) if len(r_vals) else float('nan'),
                               upper=float(PC.t_upper(r_vals)) if len(r_vals) >= 2 else float('nan')),
                        excess_shift_mean=float(ex_vals.mean()) if len(ex_vals) else float('nan'),
                        rule_S=rule_s, rule_P=rule_p, pass_SP=bool(rule_s and rule_p),
                    ))

    analysis = dict(made=time.strftime('%Y-%m-%d %H:%M:%S'), grid=grid_rows)
    with open(os.path.join(OUT, 'analysis.json'), 'w') as fh:
        json.dump(analysis, fh, indent=1)
    _plot_heatmap(grid_rows)

    lines = ['# E19 Part 2 Report: Failure Map Across Thinning, Weight Error, and k', '',
             f"Generated: {analysis['made']} | Grid size: {len(grid_rows)} cells (20 WF sims x 20 draws each)", '',
             '| design | k | f | alpha (weight) | guard (/20) | e_S mean (upper) | q mean (upper) | r vs twin | excess C_GA/C_tw | S | P |',
             '|---|---|---|---|---|---|---|---|---|---|---|']
    for r in grid_rows:
        lines.append(
            f"| {r['design']} | {r['k']} | {r['f']:g} | {r['alpha']:g}x ({r['nominal_weight']:g}) | {r['guard_pass']} | "
            f"{r['e_S']['mean']:.3f} ({r['e_S']['upper']:.3f}) | "
            f"{r['q']['mean']:.3f} ({r['q']['upper']:.3f}) | "
            f"{r['r']['mean']:.3f} | {r['excess_shift_mean']:.1f}x | {r['rule_S']} | {r['rule_P']} |")
    with open(os.path.join(OUT, 'REPORT.md'), 'w') as fh:
        fh.write('\n'.join(lines) + '\n')
    print(f"E19_failure_map: {sum(r['pass_SP'] for r in grid_rows)}/{len(grid_rows)} cells pass both S and P", flush=True)
    return 0


def main(argv):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='act', required=True)
    p_run = sub.add_parser('run')
    p_run.add_argument('--cores', default='48-95')
    p_wk = sub.add_parser('worker')
    p_wk.add_argument('--me', type=int, required=True)
    p_wk.add_argument('--n', type=int, required=True)
    p_wk.add_argument('--core', type=int, required=True)
    p_an = sub.add_parser('analyse')
    p_an.add_argument('--cores', default='48-95')
    a = ap.parse_args(argv)
    if a.act == 'run':
        return run(PU.cores_of(a.cores))
    if a.act == 'worker':
        return worker(a.me, a.n, a.core)
    if a.act == 'analyse':
        return analyse(min(48, len(PU.cores_of(a.cores))))
    return 2


if __name__ == '__main__':
    raise SystemExit(main(sys.argv[1:]))
