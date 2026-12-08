"""Snapshot exporter and median-fate selector for weighted_entrants (benchmark input layout, no clone column)."""
import csv
import json
import os
import shutil
import sys

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse as sp

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.dirname(HERE)
ROOT = os.path.dirname(CODE)
PREP = os.path.join(ROOT, 'results', 'prep')
BENCH = ('../external-envs'
         if os.path.isdir('../external-envs')
         else os.path.abspath(os.path.join(ROOT, '..', 'eval_bench')))
CONFIRM_IN = os.path.join(BENCH, 'results', 'benchmark', 'confirm', 'inputs')
ID = {'invivo': 'C1', 'cytokine': 'C2', 'ctm_lsk': 'C3', 'ctm_iep': 'C4', 'crest': 'C5', 'cordblood': 'C8'}

sys.path.insert(0, CODE)
import e16_exact_weights as E16  # noqa: E402
import prep_units as U  # noqa: E402
import protocol_b as P  # noqa: E402


def median_unscored_fate(ds):
    """Select the end population whose unscored cell count is the median (ties: smaller name)."""
    B = U.load_bundle(PREP, ds)
    sc_mask = np.zeros(B['n'], bool)
    sc_mask[B['scored']] = True
    sizes = []
    for i, f in enumerate(B['ends']):
        n_unsc = int(((B['end_of'] == i) & ~sc_mask).sum())
        sizes.append((n_unsc, f))
    sizes_sorted = sorted(sizes)
    idx = (len(sizes_sorted) - 1) // 2 if len(sizes_sorted) % 2 == 0 else len(sizes_sorted) // 2
    # Also note upper index matches for odd counts; for even (like C1=8 ends), lower median
    return sizes_sorted[idx][1], sizes_sorted[idx][0], sizes_sorted


def source_snapshot_dir(ds):
    return os.path.join(CONFIRM_IN, f'{ID[ds]}_12000')


def _compute_pipeline(X_hvg, obs_sub, ends):
    """Mirror perturb.py's shared pipeline on kept HVG expression (50 PCs, 15-NN, 15-comp diffmap, DPT)."""
    a = ad.AnnData(X_hvg.copy())
    sc.pp.pca(a, n_comps=50, svd_solver='arpack', random_state=0)
    pcs = np.ascontiguousarray(np.asarray(a.obsm['X_pca'], dtype=np.float64))
    a.obs_names = [f'c{i}' for i in range(a.n_obs)]
    sc.pp.neighbors(a, n_neighbors=15, n_pcs=50, use_rep='X_pca', random_state=0)
    st = np.flatnonzero(obs_sub['is_start'].astype(bool).to_numpy())
    if len(st):
        root = int(st[np.argmin(((pcs[st] - pcs[st].mean(0)) ** 2).sum(1))])
    else:
        root = 0
    sc.tl.diffmap(a, n_comps=15)
    a.uns['iroot'] = root
    sc.tl.dpt(a)
    dpt = a.obs['dpt_pseudotime'].to_numpy(float).copy()
    fin = np.isfinite(dpt)
    if (~fin).any():
        dpt[~fin] = dpt[fin].max() if fin.any() else 0.0
    obs_out = obs_sub.copy()
    obs_out['cell'] = np.arange(len(obs_out))
    obs_out['is_root'] = np.arange(len(obs_out)) == root
    # Drop any clone/set_aside columns for strict separation (keep obs columns required by shared.py + perturb)
    drop_cols = [c for c in ('clone', 'set_aside', 'scored') if c in obs_out.columns]
    if drop_cols:
        obs_out = obs_out.drop(columns=drop_cols)
    return dict(
        pcs=pcs,
        dpt=dpt,
        conn=sp.csr_matrix(a.obsp['connectivities']),
        dist=sp.csr_matrix(a.obsp['distances']),
        obs=obs_out,
        root=root,
        dpt_finite=float(fin.mean()),
    )


def export_subset_snapshot(ds, keep_mask, out_dir, tag_spec, extra_meta=None):
    """Write a subset snapshot (full / thinned / twin) in benchmark input layout (perturb.py style, no clones)."""
    if os.path.exists(os.path.join(out_dir, 'manifest.json')) and os.path.exists(os.path.join(out_dir, 'pca50.npy')):
        return out_dir
    src = source_snapshot_dir(ds)
    obs0 = pd.read_csv(os.path.join(src, 'obs.csv'), keep_default_na=False)
    man0 = json.load(open(os.path.join(src, 'manifest.json')))
    X0 = sp.load_npz(os.path.join(src, 'X_hvg_log1p.npz')).tocsr()
    genes = [g.strip() for g in open(os.path.join(src, 'genes_hvg.txt')) if g.strip()]

    keep_mask = np.asarray(keep_mask, dtype=bool)
    rows = np.flatnonzero(keep_mask)
    if len(rows) == len(obs0) and np.all(keep_mask):
        # Full snapshot copy without clones/set_aside in obs.csv
        tmp = out_dir + '.part'
        shutil.rmtree(tmp, ignore_errors=True)
        os.makedirs(tmp, exist_ok=True)
        for fn in ('X_hvg_log1p.npz', 'genes_hvg.txt', 'pca50.npy', 'dpt.npy',
                   'knn15_connectivities.npz', 'knn15_distances.npz', 'partition.csv'):
            p_src = os.path.join(src, fn)
            if os.path.exists(p_src):
                shutil.copy2(p_src, os.path.join(tmp, fn))
        obs_clean = obs0.drop(columns=[c for c in ('clone', 'set_aside', 'scored') if c in obs0.columns])
        obs_clean.to_csv(os.path.join(tmp, 'obs.csv'), index=False)
        man = dict(man0, spec=tag_spec, built_by='weighted_entrants/snapshots.py')
        if extra_meta:
            man.update(extra_meta)
        with open(os.path.join(tmp, 'manifest.json'), 'w') as fh:
            json.dump(man, fh, indent=1)
        os.replace(tmp, out_dir)
        return out_dir

    obs_sub = obs0.iloc[rows].reset_index(drop=True).copy()
    X_sub = X0[rows].copy()
    pip = _compute_pipeline(X_sub, obs_sub, list(man0['ends']))
    ends = list(man0['ends'])
    man = {k: v for k, v in man0.items() if k not in ('root', 'dpt_finite', 'leiden_clusters')}
    man.update(
        spec=tag_spec,
        cells=int(len(rows)),
        start_cells=int(pip['obs']['is_start'].astype(bool).sum()),
        end_cells={e: int((pip['obs']['end'] == e).sum()) for e in ends},
        days=sorted(float(x) for x in np.unique(pip['obs']['day'])),
        root=pip['root'],
        dpt_finite=pip['dpt_finite'],
        built_by='weighted_entrants/snapshots.py',
    )
    if extra_meta:
        man.update(extra_meta)

    tmp = out_dir + '.part'
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp, exist_ok=True)
    pip['obs'].to_csv(os.path.join(tmp, 'obs.csv'), index=False)
    sp.save_npz(os.path.join(tmp, 'X_hvg_log1p.npz'), X_sub)
    with open(os.path.join(tmp, 'genes_hvg.txt'), 'w') as fh:
        fh.write('\n'.join(genes) + '\n')
    np.save(os.path.join(tmp, 'pca50.npy'), pip['pcs'])
    np.save(os.path.join(tmp, 'dpt.npy'), pip['dpt'])
    sp.save_npz(os.path.join(tmp, 'knn15_connectivities.npz'), pip['conn'])
    sp.save_npz(os.path.join(tmp, 'knn15_distances.npz'), pip['dist'])
    with open(os.path.join(tmp, 'partition.csv'), 'w', newline='') as fh:
        wr = csv.writer(fh)
        wr.writerow(['cell', 'leiden', 'group'])
        for c in range(len(rows)):
            wr.writerow([c, '0', '0'])
    with open(os.path.join(tmp, 'manifest.json'), 'w') as fh:
        json.dump(man, fh, indent=1)
    os.replace(tmp, out_dir)
    return out_dir


def build_unit_inputs(ds, fate, draw, snap_root):
    """Build (or reuse) full, thinned, and twin input folders + nominal/exact weights aligned to thinned cells."""
    B = U.load_bundle(PREP, ds)
    full = E16.load_full(ds)
    keep, kept, E, read = U.thin_gate(B, full, fate, draw, 'f0.2')
    u = dict(design='A', group=fate, f=0.2, draw=draw)
    tk = P.twin_keep(B, u, int(keep.sum()), read)
    n_end = int(len(E))
    n_kept, wt_exact = E16.exact_weight(n_end)
    assert len(kept) == n_kept

    full_dir = export_subset_snapshot(ds, np.ones(B['n'], bool), os.path.join(snap_root, f'{ds}_full'),
                                      f'full:{ds}')
    safe_f = fate.replace('/', '_').replace(' ', '_')
    thin_dir = export_subset_snapshot(
        ds, keep, os.path.join(snap_root, f'{ds}_thin_{safe_f}_d{draw}'),
        f'thin:{ds}:{fate}:{draw}', extra_meta=dict(fate=fate, draw=draw, kind='thin'))
    twin_dir = export_subset_snapshot(
        ds, tk, os.path.join(snap_root, f'{ds}_twin_{safe_f}_d{draw}'),
        f'twin:{ds}:{fate}:{draw}', extra_meta=dict(fate=fate, draw=draw, kind='twin'))

    # Write weights aligned to kept cells of thin_dir (length = keep.sum())
    kidx = np.flatnonzero(keep)
    m_nom = np.ones(B['n'], dtype=np.float64)
    m_nom[kept] = 5.0
    m_ex = np.ones(B['n'], dtype=np.float64)
    m_ex[kept] = wt_exact
    for wtag, vec in (('w_nominal.npy', m_nom[kidx]), ('w_exact.npy', m_ex[kidx])):
        np.save(os.path.join(thin_dir, wtag), vec)

    # Return full-snapshot cell indices of keep, read, and tk for downstream scoring
    return dict(full_dir=full_dir, thin_dir=thin_dir, twin_dir=twin_dir,
                keep=keep, tk=tk, read=read, weight_nominal=5.0, weight_exact=float(wt_exact),
                n_end=n_end, n_kept=n_kept)
