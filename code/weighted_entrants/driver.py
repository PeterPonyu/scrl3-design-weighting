"""Orchestrator for E19 Part 1 (weighted_entrants): accept, prepare, run, and analyse across 5 tools & 6 datasets."""
import argparse
import concurrent.futures
import json
import os
import shutil
import subprocess
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.dirname(HERE)
ROOT = os.path.dirname(CODE)
PREP = os.path.join(ROOT, 'results', 'prep')
OUT = os.path.join(PREP, 'E19_entrants')
BENCH = ('../external-envs'
         if os.path.isdir('../external-envs')
         else os.path.abspath(os.path.join(ROOT, '..', 'eval_bench')))
TOOLS = ('palantir', 'wot', 'moscot', 'statot', 'stemnet')
R = 6
F = 0.2

sys.path.insert(0, CODE)
import e16_exact_weights as E16  # noqa: E402
import parallel_units as PU  # noqa: E402
import prep_units as U  # noqa: E402
import protocol_b as P  # noqa: E402
import protocol_confirm as PC  # noqa: E402
from weighted_entrants import snapshots as SN  # noqa: E402


def _tool_cmd(tool, snap_dir, out_dir, weights_npy=None):
    os.makedirs(out_dir, exist_ok=True)
    env = os.environ.copy()
    env.update(dict(
        CUDA_VISIBLE_DEVICES='',
        OMP_NUM_THREADS='8', MKL_NUM_THREADS='8', OPENBLAS_NUM_THREADS='8', NUMBA_NUM_THREADS='8',
        OPENBLAS_CORETYPE='Haswell', MKL_ENABLE_INSTRUCTIONS='AVX2', ONEDNN_MAX_CPU_ISA='AVX2',
        NUMBA_CPU_NAME='haswell', NUMBA_CPU_FEATURES='',
        NPY_DISABLE_CPU_FEATURES='AVX512F AVX512CD AVX512_SKX AVX512_CLX AVX512_CNL AVX512_ICL',
        XLA_FLAGS='--xla_cpu_max_isa=avx2',
        BENCH_THREADS='8',
        BENCH_INPUTS=snap_dir,
        BENCH_INPUTS_DIR=snap_dir,
        BENCH_PARTITION=os.path.join(snap_dir, 'partition.csv'),
        BENCH_OUT=os.path.dirname(out_dir),
        BENCH_OUT_DIR=out_dir,
    ))
    if weights_npy:
        env['BENCH_WEIGHTS_NPY'] = weights_npy
    else:
        env.pop('BENCH_WEIGHTS_NPY', None)

    if tool == 'palantir':
        env['BENCH_PALANTIR_FALLBACK'] = '1'
        cmd = [os.path.join(BENCH, 'env', 'bench-main', 'bin', 'python'), '-I',
               os.path.join(HERE, 'palantir_w.py')]
    elif tool == 'wot':
        cmd = [os.path.join(BENCH, 'env', 'bench-wot', 'bin', 'python'), '-I',
               os.path.join(HERE, 'wot_w.py')]
    elif tool == 'moscot':
        cmd = [os.path.join(BENCH, 'env', 'bench-moscot', 'bin', 'python'), '-I',
               os.path.join(HERE, 'moscot_w.py')]
    elif tool == 'statot':
        cmd = [os.path.join(BENCH, 'env', 'bench-statot', 'bin', 'python'), '-I',
               os.path.join(HERE, 'statot_w.py')]
    elif tool == 'stemnet':
        rbin = os.path.join(BENCH, 'env', 'bench-r-conda', 'stemnet', 'bin')
        env['PATH'] = f"{rbin}:/usr/bin:/bin"
        cmd = [os.path.join(rbin, 'Rscript'), '--vanilla', os.path.join(HERE, 'stemnet_w.R')]
    else:
        raise ValueError(tool)
    return cmd, env


def _stock_cmd(tool, snap_dir, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    env = os.environ.copy()
    env.update(dict(
        CUDA_VISIBLE_DEVICES='',
        OMP_NUM_THREADS='8', MKL_NUM_THREADS='8', OPENBLAS_NUM_THREADS='8', NUMBA_NUM_THREADS='8',
        OPENBLAS_CORETYPE='Haswell', MKL_ENABLE_INSTRUCTIONS='AVX2', ONEDNN_MAX_CPU_ISA='AVX2',
        NUMBA_CPU_NAME='haswell', NUMBA_CPU_FEATURES='',
        NPY_DISABLE_CPU_FEATURES='AVX512F AVX512CD AVX512_SKX AVX512_CLX AVX512_CNL AVX512_ICL',
        XLA_FLAGS='--xla_cpu_max_isa=avx2',
        BENCH_THREADS='8',
        BENCH_DATASET='custom',
        BENCH_INPUTS=snap_dir,
        BENCH_INPUTS_DIR=snap_dir,
        BENCH_PARTITION=os.path.join(snap_dir, 'partition.csv'),
        BENCH_OUT=out_dir,
        BENCH_OUT_DIR=out_dir,
    ))
    if tool in ('palantir', 'moscot', 'statot'):
        if tool == 'palantir':
            env['BENCH_PALANTIR_FALLBACK'] = '1'
        py = os.path.join(BENCH, 'env', f"bench-{'main' if tool == 'palantir' else tool}", 'bin', 'python')
        script = os.path.join(BENCH, 'benchmark', 'stageb', 'include', tool, 'run.py')
        # shared.out_dir(tool) appends tool name to BENCH_OUT
        return [py, '-I', script], env
    if tool == 'wot':
        py = os.path.join(BENCH, 'env', 'bench-wot', 'bin', 'python')
        return [py, '-I', os.path.join(BENCH, 'benchmark', 'stageb', 'entrants', 'wot', 'run.py')], env
    rbin = os.path.join(BENCH, 'env', 'bench-r-conda', 'stemnet', 'bin')
    env['PATH'] = f"{rbin}:/usr/bin:/bin"
    return [os.path.join(rbin, 'Rscript'), '--vanilla',
            os.path.join(BENCH, 'benchmark', 'stageb', 'entrants', 'stemnet', 'run.R')], env


def _load_shares(tool, out_dir, ends):
    if tool == 'stemnet':
        df = pd.read_csv(os.path.join(out_dir, 'shares.csv'))
        return df[list(ends)].to_numpy(dtype=np.float64)
    z = np.load(os.path.join(out_dir, 'shares.npz'))
    k = 'shares' if 'shares' in z.files else z.files[0]
    return np.asarray(z[k], dtype=np.float64)


def _run_Pinned(cmd, env, core_range, log_file):
    full_cmd = ['taskset', '-c', core_range] + cmd
    t0 = time.time()
    with open(log_file, 'w') as fh:
        rc = subprocess.run(full_cmd, env=env, stdout=fh, stderr=subprocess.STDOUT).returncode
    return rc, time.time() - t0


# ---------------------------------------------------------------------------------------------------------- accept
def accept(cores, tools=None, cohort='cordblood'):
    os.makedirs(os.path.join(OUT, 'accept'), exist_ok=True)
    tl = [t for t in (tools or TOOLS)]
    if cohort == 'celltag':
        snap_dir = os.path.join(BENCH, 'results', 'benchmark', 'gate1b', 'inputs', 'celltag')
    else:
        snap_dir = SN.export_subset_snapshot(cohort, np.ones(12000, bool),
                                             os.path.join(OUT, 'snapshots', f'{cohort}_full'), f'full:{cohort}')
    man = json.load(open(os.path.join(snap_dir, 'manifest.json')))
    ends = man['ends']
    n_cells = int(man['cells'])
    w_ones = os.path.join(OUT, 'accept', f'w_ones_{cohort}.npy')
    np.save(w_ones, np.ones(n_cells, dtype=np.float64))
    core_range = f"{cores[0]}-{cores[min(7, len(cores) - 1)]}"
    report = {}
    all_ok = True
    for tool in tl:
        stock_base = os.path.join(OUT, 'accept', tool, 'stock')
        wrap_base = os.path.join(OUT, 'accept', tool, 'wrap_ones')
        shutil.rmtree(stock_base, ignore_errors=True)
        shutil.rmtree(wrap_base, ignore_errors=True)
        wrap_out = os.path.join(wrap_base, tool)
        c_st, e_st = _stock_cmd(tool, snap_dir, stock_base)
        c_wr, e_wr = _tool_cmd(tool, snap_dir, wrap_out, weights_npy=w_ones)
        stock_out = stock_base if tool == 'stemnet' else os.path.join(
            stock_base, 'palantir_fallback' if (tool == 'palantir' and e_st.get('BENCH_PALANTIR_FALLBACK') == '1') else tool)
        rc1, t1 = _run_Pinned(c_st, e_st, core_range, os.path.join(OUT, 'accept', f'{tool}_stock.log'))
        rc2, t2 = _run_Pinned(c_wr, e_wr, core_range, os.path.join(OUT, 'accept', f'{tool}_wrap.log'))
        if rc1 != 0 or rc2 != 0:
            all_ok = False
            report[tool] = dict(passed=False, rc_stock=rc1, rc_wrap=rc2)
            continue
        A = _load_shares(tool, stock_out, ends)
        B = _load_shares(tool, wrap_out, ends)
        same_nan = bool(np.array_equal(np.isnan(A), np.isnan(B)))
        both = np.isfinite(A).all(1) & np.isfinite(B).all(1)
        diff = 0.0 if (same_nan and not both.any()) else (float(np.abs(A[both] - B[both]).max()) if both.any() else float('nan'))
        ok = same_nan and (diff == 0.0)
        all_ok &= ok
        report[tool] = dict(passed=ok, same_nan=same_nan, max_abs_diff=diff, stock_s=round(t1, 1), wrap_s=round(t2, 1))
        print(f"accept {tool:10s}: passed={ok} same_nan={same_nan} max_abs_diff={diff:.3e} "
              f"({t1:.1f}s / {t2:.1f}s)", flush=True)
    res = dict(passed=all_ok, tools=report, cohort=cohort)
    with open(os.path.join(OUT, 'acceptance.json'), 'w') as fh:
        json.dump(res, fh, indent=1)
    return 0 if all_ok else 1


# --------------------------------------------------------------------------------------------------------- prepare
def prepare():
    os.makedirs(os.path.join(OUT, 'snapshots'), exist_ok=True)
    snap_meta = {}
    for ds in U.TIER1:
        fate, n_unsc, all_sizes = SN.median_unscored_fate(ds)
        draws_meta = {}
        for d in range(R):
            info = SN.build_unit_inputs(ds, fate, d, os.path.join(OUT, 'snapshots'))
            draws_meta[str(d)] = dict(
                full_dir=info['full_dir'], thin_dir=info['thin_dir'], twin_dir=info['twin_dir'],
                weight_nominal=info['weight_nominal'], weight_exact=info['weight_exact'],
                n_end=info['n_end'], n_kept=info['n_kept'],
            )
            np.savez_compressed(
                os.path.join(info['thin_dir'], 'masks_and_read.npz'),
                keep=info['keep'], tk=info['tk'], read=info['read'],
            )
        snap_meta[ds] = dict(fate=fate, unscored_size=n_unsc, all_unscored=all_sizes, draws=draws_meta)
        print(f"prepare {ds:10s}: median fate={fate!r} (unscored={n_unsc})", flush=True)
    with open(os.path.join(OUT, 'snapshots_index.json'), 'w') as fh:
        json.dump(snap_meta, fh, indent=1)
    return 0


# ------------------------------------------------------------------------------------------------------------- run
def _done_file(tool, out_dir):
    return os.path.join(out_dir, 'shares.csv' if tool == 'stemnet' else 'shares.npz')


def run(cores, tools=None, datasets=None):
    acc = os.path.join(OUT, 'acceptance.json')
    if not os.path.exists(acc) or not json.load(open(acc)).get('passed'):
        raise SystemExit('Refused to run: acceptance.json missing or passed!=true; run accept first!')
    snap_idx = json.load(open(os.path.join(OUT, 'snapshots_index.json')))
    tl = [t for t in (tools or TOOLS)]
    dsl = [d for d in (datasets or U.TIER1)]

    # Build 8-core CPU slots cleanly from cores list
    slots = [cores[i:i + 8] for i in range(0, len(cores), 8) if len(cores[i:i + 8]) >= 8]
    if not slots:
        slots = [cores]
    # Setting metadata per tool
    for tool in tl:
        td = os.path.join(OUT, 'runs', tool)
        os.makedirs(td, exist_ok=True)
        with open(os.path.join(td, 'setting.json'), 'w') as fh:
            json.dump(dict(threads=8, slots=len(slots), hardware='cpu', cores=list(cores)), fh, indent=1)

    jobs = []
    for ds in dsl:
        meta = snap_idx[ds]
        full_dir = meta['draws']['0']['full_dir']
        for tool in tl:
            out_full = os.path.join(OUT, 'runs', tool, ds, 'full', tool)
            jobs.append((tool, ds, 'full', -1, full_dir, None, out_full))
            for d in range(R):
                dm = meta['draws'][str(d)]
                jobs.append((tool, ds, 'E', d, dm['thin_dir'], None,
                             os.path.join(OUT, 'runs', tool, ds, f'd{d}_E', tool)))
                jobs.append((tool, ds, 'twin', d, dm['twin_dir'], None,
                             os.path.join(OUT, 'runs', tool, ds, f'd{d}_twin', tool)))
                jobs.append((tool, ds, 'Ew_nominal', d, dm['thin_dir'],
                             os.path.join(dm['thin_dir'], 'w_nominal.npy'),
                             os.path.join(OUT, 'runs', tool, ds, f'd{d}_Ew_nominal', tool)))
                jobs.append((tool, ds, 'Ew_exact', d, dm['thin_dir'],
                             os.path.join(dm['thin_dir'], 'w_exact.npy'),
                             os.path.join(OUT, 'runs', tool, ds, f'd{d}_Ew_exact', tool)))

    todo = [j for j in jobs if not os.path.exists(_done_file(j[0], j[6]))]
    print(f"E19_entrants run: {len(todo)}/{len(jobs)} jobs across {len(slots)} x 8-core slots", flush=True)
    os.makedirs(os.path.join(OUT, 'logs'), exist_ok=True)

    import queue
    q = queue.Queue()
    for sl in slots:
        q.put(f"{sl[0]}-{sl[-1]}")

    def exec_job(job):
        tool, ds, kind, draw, sdir, wpath, odir = job
        core_range = q.get()
        try:
            if os.path.exists(_done_file(tool, odir)):
                return job, 0, 0.0
            logf = os.path.join(OUT, 'logs', f'{tool}_{ds}_{kind}_d{draw}.log')
            cmd, env = _tool_cmd(tool, sdir, odir, weights_npy=wpath)
            rc, dt = _run_Pinned(cmd, env, core_range, logf)
            return job, rc, dt
        finally:
            q.put(core_range)

    tsv_rows = ['tool\tdataset\tkind\tdraw\trc\tseconds\n']
    failures = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(slots)) as ex:
        for job, rc, dt in ex.map(exec_job, todo):
            tool, ds, kind, draw, _, _, _ = job
            tsv_rows.append(f"{tool}\t{ds}\t{kind}\t{draw}\t{rc}\t{dt:.2f}\n")
            if rc != 0:
                failures.append((tool, ds, kind, draw, rc))
            else:
                print(f"done {tool:10s} {ds:10s} {kind:11s} d={draw}: {dt:.1f}s", flush=True)
    with open(os.path.join(OUT, 'RUNS.tsv'), 'w') as fh:
        fh.writelines(tsv_rows)
    if failures:
        print('FAILURES:', failures[:20], flush=True)
    return 0 if not failures else 1


# --------------------------------------------------------------------------------------------------------- analyse
def _embed_on_read(P_sub, keep_mask, read):
    """Map run outputs (indexed along np.flatnonzero(keep_mask)) onto full-snapshot `read` indices."""
    n_full = len(keep_mask)
    M = np.full((n_full, P_sub.shape[1]), np.nan, dtype=np.float64)
    M[np.flatnonzero(keep_mask)] = P_sub
    return M[read]


def _summarise_tool_setting(tool, setting_kind, snap_idx, datasets):
    per_ds = {}
    values = {}
    for ds in datasets:
        B = U.load_bundle(PREP, ds)
        meta = snap_idx[ds]
        fate = meta['fate']
        ends = B['ends']
        full_dir = os.path.join(OUT, 'runs', tool, ds, 'full', tool)
        if not os.path.exists(_done_file(tool, full_dir)):
            per_ds[ds] = dict(missing='full')
            continue
        P_full = _load_shares(tool, full_dir, ends)
        read = None
        P_e, P_ew, P_tw = [], [], []
        missing = False
        for d in range(R):
            dm = meta['draws'][str(d)]
            mr = np.load(os.path.join(dm['thin_dir'], 'masks_and_read.npz'))
            if read is None:
                read = mr['read']
            de = os.path.join(OUT, 'runs', tool, ds, f'd{d}_E', tool)
            dw = os.path.join(OUT, 'runs', tool, ds, f'd{d}_Ew_{setting_kind}', tool)
            dt_ = os.path.join(OUT, 'runs', tool, ds, f'd{d}_twin', tool)
            if not all(os.path.exists(_done_file(tool, p)) for p in (de, dw, dt_)):
                missing = True
                break
            P_e.append(_embed_on_read(_load_shares(tool, de, ends), mr['keep'], read))
            P_ew.append(_embed_on_read(_load_shares(tool, dw, ends), mr['keep'], read))
            P_tw.append(_embed_on_read(_load_shares(tool, dt_, ends), mr['tk'], read))
        if missing:
            per_ds[ds] = dict(missing='units')
            continue
        A_e, A_ew, A_tw = np.array(P_e), np.array(P_ew), np.array(P_tw)
        ref = P_full[read]
        ok = np.isfinite(ref).all(1) & np.isfinite(A_e).all(axis=(0, 2)) & np.isfinite(A_ew).all(axis=(0, 2)) & np.isfinite(A_tw).all(axis=(0, 2))
        if not ok.any():
            per_ds[ds] = dict(guard=False, why='no cell with finite estimates across full/E/E-w/twin')
            continue
        clones_all, W = P.clone_weights(B)
        pos_sc = {c: q for q, c in enumerate(B['scored'])}
        cl = B['clone'][np.array([pos_sc[c] for c in read])]
        terms = {}
        for name, Arr in (('GA', A_e), ('GA-w', A_ew), ('twin', A_tw)):
            c, nz = P.cell_terms(Arr, ref, ok)
            Cj, Nj, pc, pn = P.jack_pairs(Arr, ref, ok)
            cs, cn = P.per_clone_sums(c, cl[ok], clones_all)
            ns, _ = P.per_clone_sums(nz, cl[ok], clones_all)
            terms[name] = dict(ok=ok, c=c, n=nz, Cj=Cj, Nj=Nj, pc=pc, pn=pn,
                               boot_C=(W @ cs) / np.maximum(W @ cn, 1e-12),
                               boot_N=(W @ ns) / np.maximum(W @ cn, 1e-12))
        sk = {name: [P.skill_parts(B, read, Arr[s]) for s in range(R)] for name, Arr in (('GA', A_e), ('GA-w', A_ew), ('twin', A_tw))}
        u0 = sk['GA'][0][0]
        idx_c = np.searchsorted(clones_all, u0)
        one = np.ones(len(u0))
        Wc = W[:, idx_c]

        def skill_of(parts, w):
            return np.array([1 - (am * w).sum() / (af * w).sum() for _, am, af in parts])

        boot_sk = {e: np.stack([1 - (Wc @ am) / (Wc @ af) for _, am, af in sk[e]], axis=1) for e in sk}
        terms['_skill'] = dict(point={e: skill_of(sk[e], one) for e in sk}, boot=boot_sk)
        per = {fate: dict(terms=terms)}
        rules = P.rules_on_design(B, [fate], per, 'A')
        g = rules['GA-w']
        c_e = float(terms['GA']['c'].mean())
        c_tw = float(terms['twin']['c'].mean())
        excess = float(c_e / c_tw) if c_tw > 0 else float('nan')
        per_ds[ds] = dict(
            fate=fate, cells_used=int(ok.sum()), cells_read=int(len(read)),
            guard=rules['guard']['holds'], C_E=c_e, C_Ew=float(terms['GA-w']['c'].mean()), C_twin=c_tw,
            excess_shift=excess, e_S=g['e_S'], q=g['q'], loss=g.get('loss'),
            rule_S=g['rule_S'], rule_P=g['rule_P'], rule_K=g.get('rule_K'),
        )
        if rules['guard']['holds']:
            values[ds] = dict(e_S=g['e_S']['value'], q=g['q']['value'], loss=g['loss']['value'])
    ax_six = PC.across(values) if values else None
    five = {k: v for k, v in values.items() if k != 'crest'}
    ax_five = PC.across(five) if five else None
    carries = bool(ax_six and 'S' in ax_six and ax_six['S']['holds'] and ax_six['P']['holds'])
    return dict(datasets=per_ds, counted=sorted(values), across_six=ax_six, across_five_no_crest=ax_five,
                carries=carries)


def analyse():
    snap_idx = json.load(open(os.path.join(OUT, 'snapshots_index.json')))
    datasets = list(U.TIER1)
    res = dict(made=time.strftime('%Y-%m-%d %H:%M:%S'), tools={})
    for tool in TOOLS:
        res['tools'][tool] = {
            sk: _summarise_tool_setting(tool, sk, snap_idx, datasets)
            for sk in ('nominal', 'exact')
        }
    with open(os.path.join(OUT, 'analysis.json'), 'w') as fh:
        json.dump(res, fh, indent=1, default=lambda o: o.tolist() if hasattr(o, 'tolist') else str(o))

    lines = ['# E19 Part 1 Report: Design Weights Inside Five Benchmark Entrants', '',
             f"Generated: {res['made']}", '',
             '| tool | weighting | counted | excess C(E)/C(tw) | e_S mean (upper, S) | q mean (upper, P) | K mean (upper, K) | carries (S & P) |',
             '|---|---|---|---|---|---|---|---|']
    for tool in TOOLS:
        for sk in ('nominal', 'exact'):
            st = res['tools'][tool][sk]
            ax = st['across_six'] or {}
            ex_vals = [r['excess_shift'] for r in st['datasets'].values() if r.get('guard') and np.isfinite(r.get('excess_shift', np.nan))]
            ex_med = f"{np.median(ex_vals):.1f}x" if ex_vals else '—'
            if 'S' in ax:
                lines.append(
                    f"| {tool} | {sk} | {len(st['counted'])} | {ex_med} | "
                    f"{ax['S']['mean']:.3f} ({ax['S']['upper']:.3f}, {ax['S']['holds']}) | "
                    f"{ax['P']['mean']:.3f} ({ax['P']['upper']:.3f}, {ax['P']['holds']}) | "
                    f"{ax['K']['mean']:.3f} ({ax['K']['upper']:.3f}, {ax['K']['holds']}) | **{st['carries']}** |")
            else:
                lines.append(f"| {tool} | {sk} | {len(st['counted'])} | {ex_med} | {ax.get('verdict', 'no data')} | — | — | False |")
    with open(os.path.join(OUT, 'REPORT.md'), 'w') as fh:
        fh.write('\n'.join(lines) + '\n')
    print(open(os.path.join(OUT, 'REPORT.md')).read(), flush=True)
    return 0


def main(argv):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='act', required=True)
    p_ac = sub.add_parser('accept')
    p_ac.add_argument('--cores', default='48-95')
    p_ac.add_argument('--tools', default='')
    p_ac.add_argument('--cohort', default='cordblood')
    sub.add_parser('prepare')
    p_ru = sub.add_parser('run')
    p_ru.add_argument('--cores', default='48-95')
    p_ru.add_argument('--tools', default='')
    p_ru.add_argument('--datasets', default='')
    sub.add_parser('analyse')
    a = ap.parse_args(argv)
    if a.act == 'accept':
        return accept(PU.cores_of(a.cores), [x for x in a.tools.split(',') if x] or None, cohort=a.cohort)
    if a.act == 'prepare':
        return prepare()
    if a.act == 'run':
        return run(PU.cores_of(a.cores),
                   [x for x in a.tools.split(',') if x] or None,
                   [x for x in a.datasets.split(',') if x] or None)
    if a.act == 'analyse':
        return analyse()
    return 2


if __name__ == '__main__':
    raise SystemExit(main(sys.argv[1:]))
