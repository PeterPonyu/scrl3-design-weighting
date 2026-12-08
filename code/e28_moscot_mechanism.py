"""E28 orchestrator: dissect the moscot failure mechanism (readout composition x epsilon).

Reuses the exact E19/E22 snapshots (results/prep/E22/snapshots/) without modifying E19 or E22.
Regimes (nominal weights across all 6 Tier-1 datasets x 6 draws = 114 solves each):
  eps005_bal  epsilon=0.05, tau_a=1.0, tau_b=1.0 (all 5 readouts: row_stochastic, raw_mass, raw_scaled, norm_scaled, norm_unscaled)
  eps0001_bal epsilon=1e-3, tau_a=1.0, tau_b=1.0 (row_stochastic + norm_scaled [default moscot])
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

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
PREP = os.path.join(ROOT, 'results', 'prep')
E22_DIR = os.path.join(PREP, 'E22')
OUT = os.path.join(PREP, 'E28')
WE_DIR = os.path.join(HERE, 'weighted_entrants')
BENCH = ('../external-envs'
         if os.path.isdir('../external-envs')
         else os.path.abspath(os.path.join(ROOT, '..', 'scrl2-paper')))

R = 6
REGIMES = {
    'eps005_bal': dict(eps=0.05, tau_a=1.0, tau_b=1.0, weightings=('nominal',),
                       readouts=('row_stochastic', 'raw_mass', 'raw_scaled', 'norm_scaled', 'norm_unscaled'), all5=True),
    'eps0001_bal': dict(eps=1e-3, tau_a=1.0, tau_b=1.0, weightings=('nominal',),
                        readouts=('row_stochastic', 'norm_scaled'), all5=False),
}

sys.path.insert(0, HERE)
import prep_units as U  # noqa: E402
import protocol_b as P  # noqa: E402
import protocol_confirm as PC  # noqa: E402

_TSV_LOCK = threading.Lock()
RUNS_HEADER = 'regime\tpid\tstart_time\tcores\tthreads\tdataset\tkind\tdraw\trc\tseconds\n'


def _append_run(row):
    os.makedirs(OUT, exist_ok=True)
    p = os.path.join(OUT, 'RUNS.tsv')
    with _TSV_LOCK:
        need = not os.path.exists(p) or os.path.getsize(p) == 0
        with open(p, 'a') as fh:
            if need:
                fh.write(RUNS_HEADER)
            fh.write('\t'.join(str(x) for x in row) + '\n')


def _parse_cores(spec):
    out = []
    for part in spec.split(','):
        if '-' in part:
            a, b = part.split('-', 1)
            out.extend(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return out


def _slots(cores, threads):
    return [','.join(str(c) for c in cores[i:i + threads]) for i in range(0, len(cores) - threads + 1, threads)]


def _env_for(threads, snap_dir, out_dir, cfg, weights_npy=None):
    os.makedirs(out_dir, exist_ok=True)
    t = str(int(threads))
    env = os.environ.copy()
    env.update(dict(
        CUDA_VISIBLE_DEVICES='',
        OMP_NUM_THREADS=t,
        MKL_NUM_THREADS=t,
        OPENBLAS_NUM_THREADS=t,
        NUMBA_NUM_THREADS=t,
        MATRIX_THREADS=t,
        OPENBLAS_CORETYPE='Haswell',
        MKL_ENABLE_INSTRUCTIONS='AVX2',
        ONEDNN_MAX_CPU_ISA='AVX2',
        NUMBA_CPU_NAME='haswell',
        NUMBA_CPU_FEATURES='',
        NPY_DISABLE_CPU_FEATURES='AVX512F AVX512CD AVX512_SKX AVX512_CLX AVX512_CNL AVX512_ICL AVX512_SPR',
        XLA_FLAGS='--xla_cpu_max_isa=avx2',
        BENCH_THREADS=t,
        BENCH_DATASET='custom',
        BENCH_INPUTS=snap_dir,
        BENCH_INPUTS_DIR=snap_dir,
        BENCH_PARTITION=os.path.join(snap_dir, 'partition.csv'),
        BENCH_OUT=os.path.dirname(out_dir),
        BENCH_OUT_DIR=out_dir,
        BENCH_MOSCOT_EPS=str(cfg['eps']),
        BENCH_MOSCOT_TAUA=str(cfg['tau_a']),
        BENCH_MOSCOT_TAUB=str(cfg['tau_b']),
        BENCH_MOSCOT_ALL5='1' if cfg['all5'] else '0',
    ))
    if weights_npy:
        env['BENCH_WEIGHTS_NPY'] = weights_npy
    else:
        env.pop('BENCH_WEIGHTS_NPY', None)
    return env


def _has_readouts(out_dir, readouts):
    p = os.path.join(out_dir, 'shares.npz')
    if not os.path.exists(p):
        return False
    try:
        z = np.load(p)
        return all(f'shares_{r}' in z.files for r in readouts)
    except Exception:
        return False


def run_all(cores, threads, regimes):
    os.makedirs(OUT, exist_ok=True)
    snap_idx = json.load(open(os.path.join(E22_DIR, 'snapshots_index.json')))
    slots = _slots(cores, threads)
    cpu = ''
    try:
        with open('/proc/cpuinfo') as fh:
            cpu = next((ln.split(':', 1)[1].strip() for ln in fh if ln.startswith('model name')), '')
    except OSError:
        pass
    setting = dict(
        made=time.strftime('%Y-%m-%d %H:%M:%S'),
        hardware='cpu',
        threads=int(threads),
        cores=list(cores),
        slots=len(slots),
        nice=19,
        regimes=regimes,
        XLA_FLAGS='--xla_cpu_max_isa=avx2',
        python=platform.python_version(),
        host=socket.gethostname(),
        cpu=cpu,
    )
    with open(os.path.join(OUT, 'setting.json'), 'w') as fh:
        json.dump(setting, fh, indent=1)

    py = os.path.join(BENCH, 'env', 'bench-moscot', 'bin', 'python')
    script = os.path.join(WE_DIR, 'moscot_w_mech.py')
    jobs = []
    for reg in regimes:
        cfg = REGIMES[reg]
        for ds in U.TIER1:
            meta = snap_idx[ds]
            full_dir = meta['draws']['0']['full_dir']
            out_full = os.path.join(OUT, 'runs', reg, ds, 'full', 'moscot')
            if not _has_readouts(out_full, cfg['readouts']):
                jobs.append((reg, ds, 'full', -1, full_dir, None, out_full))
            for d in range(R):
                dm = meta['draws'][str(d)]
                specs = [
                    ('E', dm['thin_dir'], None),
                    ('twin', dm['twin_dir'], None),
                ]
                for wk in cfg['weightings']:
                    specs.append((f'Ew_{wk}', dm['thin_dir'], os.path.join(dm['thin_dir'], f'w_{wk}.npy')))
                for kind, sdir, wpath in specs:
                    od = os.path.join(OUT, 'runs', reg, ds, f'd{d}_{kind}', 'moscot')
                    if not _has_readouts(od, cfg['readouts']):
                        jobs.append((reg, ds, kind, d, sdir, wpath, od))

    print(f'E28: {len(jobs)} solves across {len(slots)} x {threads}-core slots (cores {cores[0]}-{cores[-1]})', flush=True)
    if not jobs:
        return 0

    q = queue.Queue()
    for sl in slots:
        q.put(sl)
    done = [0]
    failed = []
    t_start = time.time()

    def _exec(job):
        reg, ds, kind, d, sdir, wpath, od = job
        cfg = REGIMES[reg]
        c_spec = q.get()
        try:
            env = _env_for(threads, sdir, od, cfg, weights_npy=wpath)
            logf = os.path.join(OUT, 'logs', reg, ds, f'{kind}_d{d}.log')
            os.makedirs(os.path.dirname(logf), exist_ok=True)
            cmd = ['taskset', '-c', c_spec, 'nice', '-n', '19', py, '-I', script]
            st = time.strftime('%Y-%m-%dT%H:%M:%S')
            t0 = time.time()
            with open(logf, 'w') as fh:
                proc = subprocess.Popen(cmd, env=env, stdout=fh, stderr=subprocess.STDOUT)
                pid = proc.pid
                rc = proc.wait()
            dt = time.time() - t0
            _append_run((reg, pid, st, c_spec, threads, ds, kind, d, rc, f'{dt:.2f}'))
            with _TSV_LOCK:
                done[0] += 1
                if rc != 0 or not _has_readouts(od, cfg['readouts']):
                    failed.append((reg, ds, kind, d, rc))
                if done[0] % 10 == 0 or done[0] == len(jobs) or rc != 0:
                    el = time.time() - t_start
                    print(f'  [{done[0]:3d}/{len(jobs)}] {reg} {ds} {kind} d={d} rc={rc} ({dt:.1f}s; elapsed {el:.0f}s)', flush=True)
            return rc
        finally:
            q.put(c_spec)

    with concurrent.futures.ThreadPoolExecutor(max_workers=len(slots)) as ex:
        list(ex.map(_exec, jobs))
    if failed:
        print('FAILED JOBS:', failed, flush=True)
        return 1
    return 0


def _embed_on_read(P_sub, keep_mask, read):
    M = np.full((len(keep_mask), P_sub.shape[1]), np.nan, dtype=np.float64)
    M[np.flatnonzero(keep_mask)] = P_sub
    return M[read]


def _summarise(reg, readout, wk, snap_idx):
    key = f'shares_{readout}'
    per_ds = {}
    values = {}
    conv_total = 0
    conv_ok = 0
    max_b_rel = 0.0
    for ds in U.TIER1:
        B = U.load_bundle(PREP, ds)
        meta = snap_idx[ds]
        fate = meta['fate']
        full_dir = os.path.join(OUT, 'runs', reg, ds, 'full', 'moscot')
        P_full = np.asarray(np.load(os.path.join(full_dir, 'shares.npz'))[key], dtype=np.float64)
        ds_conv = []
        read = None
        P_e, P_ew, P_tw = [], [], []
        for d in range(R):
            dm = meta['draws'][str(d)]
            mr = np.load(os.path.join(dm['thin_dir'], 'masks_and_read.npz'))
            if read is None:
                read = mr['read']
            de = os.path.join(OUT, 'runs', reg, ds, f'd{d}_E', 'moscot')
            dw = os.path.join(OUT, 'runs', reg, ds, f'd{d}_Ew_{wk}', 'moscot')
            dt_ = os.path.join(OUT, 'runs', reg, ds, f'd{d}_twin', 'moscot')
            P_e.append(_embed_on_read(np.asarray(np.load(os.path.join(de, 'shares.npz'))[key], float), mr['keep'], read))
            P_ew.append(_embed_on_read(np.asarray(np.load(os.path.join(dw, 'shares.npz'))[key], float), mr['keep'], read))
            P_tw.append(_embed_on_read(np.asarray(np.load(os.path.join(dt_, 'shares.npz'))[key], float), mr['tk'], read))
            summ = json.load(open(os.path.join(dw, 'summary.json')))
            for bd in summ.get('settings', {}).get('b_diagnostics', {}).values():
                conv_total += 1
                c_ = bool(bd['converged'])
                conv_ok += int(c_)
                ds_conv.append(c_)
                max_b_rel = max(max_b_rel, float(bd['b_max_rel_err']))
        A_e, A_ew, A_tw = np.array(P_e), np.array(P_ew), np.array(P_tw)
        ref = P_full[read]
        ok = (np.isfinite(ref).all(1)
              & np.isfinite(A_e).all(axis=(0, 2))
              & np.isfinite(A_ew).all(axis=(0, 2))
              & np.isfinite(A_tw).all(axis=(0, 2)))
        if not ok.any():
            per_ds[ds] = dict(fate=fate, cells_used=0, cells_read=int(len(read)), guard=False)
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
            terms[name] = dict(
                ok=ok, c=c, n=nz, Cj=Cj, Nj=Nj, pc=pc, pn=pn,
                boot_C=(W @ cs) / np.maximum(W @ cn, 1e-12),
                boot_N=(W @ ns) / np.maximum(W @ cn, 1e-12),
            )
        sk = {name: [P.skill_parts(B, read, Arr[s]) for s in range(R)]
              for name, Arr in (('GA', A_e), ('GA-w', A_ew), ('twin', A_tw))}
        u0 = sk['GA'][0][0]
        idx_c = np.searchsorted(clones_all, u0)
        one = np.ones(len(u0))
        Wc = W[:, idx_c]

        def skill_of(parts, w):
            return np.array([1 - (am * w).sum() / (af * w).sum() for _, am, af in parts])

        boot_sk = {e: np.stack([1 - (Wc @ am) / (Wc @ af) for _, am, af in sk[e]], axis=1) for e in sk}
        terms['_skill'] = dict(point={e: skill_of(sk[e], one) for e in sk}, boot=boot_sk)
        rules = P.rules_on_design(B, [fate], {fate: dict(terms=terms)}, 'A')
        g = rules['GA-w']
        c_e = float(terms['GA']['c'].mean())
        c_tw = float(terms['twin']['c'].mean())
        per_ds[ds] = dict(
            fate=fate, cells_used=int(ok.sum()), cells_read=int(len(read)),
            all_converged=all(ds_conv),
            guard=rules['guard']['holds'],
            C_E=c_e, C_Ew=float(terms['GA-w']['c'].mean()), C_twin=c_tw,
            excess_shift=float(c_e / c_tw) if c_tw > 0 else float('nan'),
            e_S=g['e_S'], q=g['q'], loss=g.get('loss'),
            rule_S=g['rule_S'], rule_P=g['rule_P'], rule_K=g['rule_K'],
        )
        if rules['guard']['holds']:
            values[ds] = dict(e_S=g['e_S']['value'], q=g['q']['value'], loss=g['loss']['value'])
    ax = PC.across(values) if values else None
    carries = bool(ax and 'S' in ax and ax['S']['holds'] and ax['P']['holds'])
    return dict(
        datasets=per_ds,
        counted=sorted(values),
        across_six=ax,
        carries=carries,
        sinkhorn_converged=f'{conv_ok}/{conv_total}',
        max_b_rel_err=max_b_rel,
    )


def analyse(regimes):
    snap_idx = json.load(open(os.path.join(E22_DIR, 'snapshots_index.json')))
    res = dict(made=time.strftime('%Y-%m-%d %H:%M:%S'), regimes={})
    for reg in regimes:
        cfg = REGIMES[reg]
        rnode = dict(eps=cfg['eps'], tau_a=cfg['tau_a'], tau_b=cfg['tau_b'], readouts={})
        for ro in cfg['readouts']:
            rnode['readouts'][ro] = {wk: _summarise(reg, ro, wk, snap_idx) for wk in cfg['weightings']}
        res['regimes'][reg] = rnode
    out_json = os.path.join(OUT, 'analysis.json')
    with open(out_json, 'w') as fh:
        json.dump(res, fh, indent=1, default=lambda o: o.tolist() if hasattr(o, 'tolist') else str(o))

    lines = [
        '# E28 Report: Disentangling the `moscot` Failure Mechanism',
        '',
        f"Generated: {res['made']}",
        '',
        '| regime | eps | tau_a | readout | weights | guard | converged | e_S mean [UL] (S) | q mean [UL] (P) | K mean [UL] (K) | carries |',
        '|---|---:|---:|---|---|---:|---|---|---|---|---|',
    ]
    for reg in regimes:
        rn = res['regimes'][reg]
        for ro, wmap in rn['readouts'].items():
            for wk, st in wmap.items():
                ax = st['across_six'] or {}
                if 'S' in ax:
                    s_str = f"{ax['S']['mean']:.3f} [{ax['S']['upper']:.3f}] ({ax['S']['holds']})"
                    p_str = f"{ax['P']['mean']:.3f} [{ax['P']['upper']:.3f}] ({ax['P']['holds']})"
                    k_str = f"{ax['K']['mean']:.3f} [{ax['K']['upper']:.3f}] ({ax['K']['holds']})"
                else:
                    s_str = ax.get('verdict', 'no verdict')
                    p_str = k_str = '—'
                lines.append(
                    f"| {reg} | {rn['eps']} | {rn['tau_a']} | {ro} | {wk} | {len(st['counted'])}/6 | "
                    f"{st['sinkhorn_converged']} | {s_str} | {p_str} | {k_str} | **{st['carries']}** |"
                )
    with open(os.path.join(OUT, 'REPORT.md'), 'w') as fh:
        fh.write('\n'.join(lines) + '\n')
    print('\n'.join(lines), flush=True)
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=('run', 'analyse', 'all'))
    ap.add_argument('--cores', default='8-15')
    ap.add_argument('--threads', type=int, default=2)
    ap.add_argument('--regimes', nargs='+', default=list(REGIMES))
    args = ap.parse_args()
    cores = _parse_cores(args.cores)
    if args.cmd in ('run', 'all'):
        rc = run_all(cores, args.threads, args.regimes)
        if rc != 0:
            sys.exit(rc)
    if args.cmd in ('analyse', 'all'):
        analyse(args.regimes)


if __name__ == '__main__':
    main()
