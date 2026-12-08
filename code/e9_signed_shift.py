"""Signed change of the thinned fate's share under each weighted component (E1, E9, E12), from the stored units.

For each analysis, dataset and thinned fate, the change is the thinned estimate's share of that fate minus the full
snapshot's GA share, averaged over the scored cells with finite estimates and over the six draws. Fates are then
averaged equally within a dataset, and the six tier-1 datasets equally. Read-only on the stored units; writes
results/prep/e9_signed_shift.json.

Usage: python -I code/e9_signed_shift.py
"""
import json
import os
import pickle

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PREP = os.path.join(os.path.dirname(HERE), 'results', 'prep')
TIER1 = ('invivo', 'cytokine', 'ctm_lsk', 'ctm_iep', 'crest', 'cordblood')
ANALYSES = {'E1': 'all three', 'E9_pca': 'components only', 'E9_lists': 'lists only', 'E9_walk': 'walk only',
            'E12_pca_lists': 'components and lists', 'E12_walk_pca': 'walk and components',
            'E12_walk_lists': 'walk and lists'}
R = 6


def ends_of(ds):
    with open(os.path.join(PREP, 'bundles', f'{ds}.pkl'), 'rb') as fh:
        return list(pickle.load(fh)['ends'])


def fate_changes(analysis, ds, ends):
    d = os.path.join(PREP, analysis, 'GA', ds, 'units')
    full = np.load(os.path.join(d, 'full.npz'))['GA']
    rows = []
    for k, fate in enumerate(ends):
        ga, gaw, twin = [], [], []
        for r in range(R):
            u = np.load(os.path.join(d, f'A_{fate}_0.2_{r}.npz'))
            t = np.load(os.path.join(d, f'TA_{fate}_0.2_{r}.npz'))
            ref = full[u['read']]
            ok = (np.isfinite(ref).all(1) & np.isfinite(u['GA']).all(1) & np.isfinite(u['GA-w']).all(1)
                  & np.isfinite(t['GA']).all(1))
            ga.append(np.mean(u['GA'][ok, k] - ref[ok, k]))
            gaw.append(np.mean(u['GA-w'][ok, k] - ref[ok, k]))
            twin.append(np.mean(t['GA'][ok, k] - ref[ok, k]))
        rows.append(dict(fate=fate, GA=float(np.mean(ga)), GA_w=float(np.mean(gaw)), twin=float(np.mean(twin))))
    return rows


def main():
    ends = {ds: ends_of(ds) for ds in TIER1}
    out: dict = dict(made='code/e9_signed_shift.py', draws=R, f=0.2, datasets=list(TIER1),
               definition='thinned share of the thinned fate minus the full-snapshot GA share; mean over scored '
                          'cells and draws, then fates equally within a dataset, then datasets equally',
               analyses={})
    for a, label in ANALYSES.items():
        per_ds = {}
        for ds in TIER1:
            rows = fate_changes(a, ds, ends[ds])
            per_ds[ds] = dict(GA=float(np.mean([r['GA'] for r in rows])),
                              GA_w=float(np.mean([r['GA_w'] for r in rows])),
                              twin=float(np.mean([r['twin'] for r in rows])),
                              fates_above_full_GA_w=int(sum(r['GA_w'] > 0 for r in rows)), fates=len(rows),
                              per_fate=rows)
        mean = {e: float(np.mean([per_ds[ds][e] for ds in TIER1])) for e in ('GA', 'GA_w', 'twin')}
        out['analyses'][a] = dict(weights_in=label, mean_over_datasets=mean,
                                  datasets_GA_w_below_GA=int(sum(per_ds[ds]['GA_w'] < per_ds[ds]['GA'] for ds in TIER1)),
                                  datasets_GA_w_above_full=int(sum(per_ds[ds]['GA_w'] > 0 for ds in TIER1)),
                                  per_dataset=per_ds)
        print(f"{a:15s} {label:22s} GA {mean['GA']:+.4f}  GA-w {mean['GA_w']:+.4f}  twin {mean['twin']:+.4f}")
    with open(os.path.join(PREP, 'e9_signed_shift.json'), 'w') as fh:
        json.dump(out, fh, indent=1)


if __name__ == '__main__':
    main()
