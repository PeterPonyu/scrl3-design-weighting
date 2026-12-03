"""Section 4.6, point 5: the planning run, on the discovery data at the confirmation size, before the protocol is fixed.
Released by section 12 of REVIEW_COORDINATOR_2026-11-24.md.

Data: the culture and CellTag, each limited to L = 12,000 cells by the harness's own draw
(benchmark/stageb/data/prepare.py, mask_for 'limit:12000:0': every scored cell at the primary minimum kept, the others
drawn at random with seed 0), the truth from the full data (benchmark/truth.py). The snapshot's 2,000 variable genes
are selected on it as the harness's pipeline does (log1p of the stored values; Seurat flavour), and fixed.
Units (code/protocol_b.py), f = 0.2, uniform twins:
  the culture   design A at 6 draws; design B at 15 draws (each population in turn, all of its cells alike, its
                scored cells thinned too); design A at 3 draws again with genes selected again on each unit (as in
                section 4.3), the same seeds as the first three draws
  CellTag       design A at 6 draws
Analysis:
  - the guard and rules S, P, K (and L) as section 4.6 reads them, with their intervals and the two parts of their
    variance (clones; draws);
  - R_A and R_B: the smallest numbers of draws, at least 6, at which the standard error of e_S, its part from the
    draws projected as if it fell only as 1/R (the clones' part unchanged), is at most 0.05 on design A (the larger
    of the culture's and CellTag's) and 0.10 on design B; the U-statistic projection beside;
  - the gene set: design A on the culture at 3 draws, genes fixed against genes selected again: the differences of
    e_S and of the loss of skill (the result comes back if they exceed 0.1 and 0.005);
  - amendment 4 (section 12): the probability that each of rules S, P (read where S holds) and K holds across four
    and across six datasets, and the three together, for named true means and spreads between datasets; and for
    design B on one dataset at R_B draws, at the discovery values. A dataset's standard error at R draws is the
    culture's, its clones' part scaled by 985 over the dataset's analysed clones after the set-aside (section 2.4 of
    the benchmark's protocol: 451, 824, 460, 311, 518, 97 at 2 later cells, three quarters kept).
Usage  OMP_NUM_THREADS=4 MATRIX_THREADS=4 <scrl2-paper>/env/matrix/bin/python -I -B code/protocol_planning_run.py
           run larry|celltag   |   analyse"""
import json
import os
import subprocess
import sys

import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import protocol_b as P  # noqa: E402
import test_b as TB  # noqa: E402

L = 12000
OUT = os.path.join(P.FOLDER, 'results', 'protocol', 'planning')
PLAN = {'larry': [('A', 6, 'fixed'), ('B', 15, 'fixed'), ('A', 3, 'reselect')], 'celltag': [('A', 6, 'fixed')]}
CONFIRMATION_CLONES = dict(invivo=451, cytokine=824, ctm_lsk=460, ctm_iep=311, crest=518, cordblood=97)
SET_ASIDE_KEPT = 0.75
TARGET_SE = dict(A=0.05, B=0.10)
R_MIN, R_MAX = 6, 60
MC = 20000


def bundle(ds):
    import anndata as ad
    import pandas as pd
    import scanpy as sc
    import scipy.sparse as sp
    sys.path.insert(0, os.path.join(TB.BENCH, 'benchmark', 'stageb', 'data'))
    import prepare as PR
    full_obs = pd.read_csv(os.path.join(PR.FULL[ds], 'obs.csv'), keep_default_na=False)
    keep = PR.mask_for(full_obs, f'limit:{L}:0', ds)
    D = TB.load(ds, TB.PRIMARY_MIN, expression=True, half='all')
    idx = np.flatnonzero(keep)
    assert len(idx) == L and keep[D['scored']].all()
    pos = np.full(D['n'], -1)
    pos[idx] = np.arange(len(idx))
    stored = sp.csr_matrix(D['X'], dtype=np.float32)[idx]
    a = ad.AnnData(stored.copy())
    sc.pp.log1p(a)
    sc.pp.highly_variable_genes(a, n_top_genes=2000, flavor='seurat')
    hv = a.var['highly_variable'].to_numpy()
    X = sp.csr_matrix(a.X[:, hv], dtype=np.float32)
    end_of = D['end_of'][idx]
    sizes = {e: int((end_of == k).sum()) for k, e in enumerate(D['ends'])}
    assert min(sizes.values()) >= 30, sizes          # every end state is a fate at L (section 2.5's rule)
    B = dict(name=ds, kind='expr', n=len(idx), X=X, X_stored_all=stored, labels=np.asarray(D['labels'])[idx],
             ends=list(D['ends']), end_of=end_of, scored=pos[D['scored']], clone=D['clone'], counts=D['counts'],
             strata=D['strata'], end_cells=D['end_cells'], end_sizes_at_L=sizes)
    if D['pop'] is not None:
        B['pop'] = np.asarray(D['pop'])[idx]
        B['b_groups'] = ['LSK', 'LK']
    return B


def run(ds):
    B = bundle(ds)
    print(ds, 'snapshot', B['n'], 'cells; ends at L', B['end_sizes_at_L'], flush=True)
    for design, R, genes in PLAN[ds]:
        rc = P.run_units(B, P.units_of(B, design, R), os.path.join(OUT, ds, 'units'), ('GA', 'GA-w'), genes,
                         log=lambda s: print(s, flush=True))
        if rc:
            return rc
    return 0


def projected_se(iv, R_plan, R):
    return float(np.sqrt(iv['se_clones'] ** 2 + iv['se_draws'] ** 2 * R_plan / R))


def choose_R(iv, R_plan, target):
    for R in range(R_MIN, R_MAX + 1):
        if projected_se(iv, R_plan, R) <= target:
            return R
    return None


def t_upper(x):
    k = len(x)
    return x.mean(axis=-1) + stats.t.ppf(0.95, k - 1) * x.std(axis=-1, ddof=1) / np.sqrt(k)


def across(mu, tau, se, rng, n=MC):
    """Dataset-level estimates: a true value per dataset N(mu, tau^2), estimated with error N(0, se_d^2)."""
    k = len(se)
    return mu + tau * rng.standard_normal((n, k)) + rng.standard_normal((n, k)) * np.asarray(se)[None, :]


def power_tables(summ, R_A, R_B):
    rng = np.random.default_rng(0)
    cul = summ['larry']['A_fixed']
    ct = summ['celltag']['A_fixed']
    out = dict(model='a dataset-level estimate is a true value N(mu, tau^2) across datasets plus an estimation error '
                     'N(0, se_d^2); se_d is the culture\'s at L, its clones\' part scaled by 985 / the dataset\'s '
                     'analysed clones after the set-aside, its draws\' part projected to R_A as 1/R; rules S, P and K '
                     'read across datasets on the mean (point) and the upper limit of its one-sided 95% t-interval; '
                     'the three rules\' errors drawn independently. k = 4: the four datasets with the fewest clones.')
    n_cul = cul['clones']
    se = {}
    for key, name in (('e_S', 'e_S'), ('q', 'q'), ('loss', 'loss')):
        iv = cul['GA-w'][name]
        se[key] = {d: float(np.sqrt(iv['se_clones'] ** 2 * n_cul / (n * SET_ASIDE_KEPT)
                                    + iv['se_draws'] ** 2 * cul['R'] / R_A)) for d, n in CONFIRMATION_CLONES.items()}
    out['se_by_dataset'] = se
    order = sorted(CONFIRMATION_CLONES, key=lambda d: CONFIRMATION_CLONES[d])
    sets = {6: order, 4: order[:4]}
    disc = {k: cul['GA-w'][k]['value'] for k in ('e_S', 'q', 'loss')}
    disc_ct = {k: ct['GA-w'][k]['value'] for k in ('e_S', 'q', 'loss')}
    spread = {k: float(abs(disc[k] - disc_ct[k]) / np.sqrt(2)) for k in disc}
    out['discovery_values_at_L'] = dict(culture=disc, celltag=disc_ct, spread_from_the_two=spread)

    def p_rule(rule, mu, tau, k):
        x = across(mu, tau, [se[rule][d] for d in sets[k]], rng)
        m, up = x.mean(1), t_upper(x)
        if rule == 'e_S':
            return (m <= P.RULE_S[0]) & (up < P.RULE_S[1])
        if rule == 'q':
            return up < P.RULE_P_UPPER
        return (m <= P.RULE_K[0]) & (up < P.RULE_K[1])
    grid = dict(e_S=dict(mu=[disc['e_S'], 0.10, 0.20], tau=[max(spread['e_S'], 0.01), 0.05, 0.10, 0.20]),
                q=dict(mu=[disc['q'], 0.30, 0.60], tau=[max(spread['q'], 0.01), 0.10, 0.30]),
                loss=dict(mu=[disc['loss'], 0.0, 0.005, 0.01], tau=[max(spread['loss'], 0.001), 0.005, 0.01, 0.02]))
    table = []
    for rule, g in grid.items():
        for mu in g['mu']:
            for tau in g['tau']:
                table.append(dict(rule=rule, mu=float(mu), tau=float(tau),
                                  **{f'p_k{k}': float(p_rule(rule, mu, tau, k).mean()) for k in (4, 6)}))
    out['by_rule'] = table
    joint = []
    for label, taus in (('spreads from the two discovery datasets', spread),
                        ('larger spreads', dict(e_S=0.10, q=0.30, loss=0.01))):
        row = dict(label=label, mu=disc, tau={k: float(max(v, 1e-3)) for k, v in taus.items()})
        for k in (4, 6):
            s = p_rule('e_S', disc['e_S'], max(taus['e_S'], 1e-3), k)
            p = p_rule('q', disc['q'], max(taus['q'], 1e-3), k)
            kk = p_rule('loss', disc['loss'], max(taus['loss'], 1e-3), k)
            row[f'p_S_k{k}'] = float(s.mean())
            row[f'p_P_given_S_k{k}'] = float((s & p).mean() / max(s.mean(), 1e-12))
            row[f'p_K_k{k}'] = float(kk.mean())
            row[f'p_all_k{k}'] = float((s & p & kk).mean())
        joint.append(row)
    out['joint_design_A'] = joint
    # design B on the in-vivo experiment alone, at R_B draws, at the discovery values
    cb = summ['larry']['B_fixed']
    n_b = CONFIRMATION_CLONES['invivo'] * SET_ASIDE_KEPT
    rows = []
    for label, mu in (('the culture at L (planning run)', {k: cb['GA-w'][k]['value'] for k in ('e_S', 'q', 'loss')}),
                      ('the culture at 49,116 cells (section 4.3)', dict(e_S=-0.0456, q=0.4441, loss=-0.0145))):
        row = dict(label=label, mu=mu)
        ps = {}
        for key in ('e_S', 'q', 'loss'):
            iv = cb['GA-w'][key]
            s_ = float(np.sqrt(iv['se_clones'] ** 2 * cb['clones'] / n_b + iv['se_draws'] ** 2 * cb['R'] / R_B))
            row[f'se_{key}'] = s_
            x = mu[key] + s_ * rng.standard_normal(MC)
            up = x + P.Z * s_
            ps[key] = ((x <= P.RULE_S[0]) & (up < P.RULE_S[1]) if key == 'e_S' else
                       (up < P.RULE_P_UPPER) if key == 'q' else (x <= P.RULE_K[0]) & (up < P.RULE_K[1]))
        row.update(p_S=float(ps['e_S'].mean()), p_P_given_S=float((ps['e_S'] & ps['q']).mean() /
                                                                  max(ps['e_S'].mean(), 1e-12)),
                   p_K=float(ps['loss'].mean()), p_all=float((ps['e_S'] & ps['q'] & ps['loss']).mean()))
        rows.append(row)
    out['design_B_one_dataset'] = rows
    return out


def analyse():
    from machine import heavy_window
    if heavy_window():
        print('stopped before the analysis: the heavy window is open', flush=True)
        return 3
    summ = {}
    for ds in ('larry', 'celltag'):
        B = bundle(ds)
        clones_all, W = P.clone_weights(B)
        out_dir = os.path.join(OUT, ds, 'units')
        summ[ds] = {}
        for design, R, genes in PLAN[ds]:
            groups, per, _ = P.summarise_design(B, out_dir, design, R, genes=genes, W=W, clones_all=clones_all)
            rules = P.rules_on_design(B, groups, per, design)
            rec = dict(rules, R=R, genes=genes, clones=int(len(clones_all)),
                       groups={g: per[g]['rec'] for g in groups})
            if genes == 'fixed' and design == 'A' and ds == 'larry':      # the same draws as the comparison
                g3, per3, _ = P.summarise_design(B, out_dir, design, 3, genes='fixed', W=W, clones_all=clones_all)
                rec['first_three_draws'] = P.rules_on_design(B, g3, per3, design)
            summ[ds][f'{design}_{genes}'] = rec
            print(ds, design, genes, json.dumps({k: (rec[k]['value'] if isinstance(rec.get(k), dict) and 'value' in
                                                     rec[k] else None) for k in ()}), flush=True)
            print(f"  guard {rec['guard']['holds']}; e_S {rec['GA-w']['e_S']['value']:.4f} (se {rec['GA-w']['e_S']['se']:.4f}:"
                  f" clones {rec['GA-w']['e_S']['se_clones']:.4f}, draws {rec['GA-w']['e_S']['se_draws']:.4f}); q "
                  f"{rec['GA-w']['q']['value']:.3f} (se {rec['GA-w']['q']['se']:.3f}); loss "
                  f"{rec['GA-w']['loss']['value']:.4f} (se {rec['GA-w']['loss']['se']:.4f}); S {rec['GA-w']['rule_S']},"
                  f" P {rec['GA-w']['rule_P']}, K {rec['GA-w']['rule_K']}", flush=True)
    # the numbers of draws
    iv_a = [summ[ds]['A_fixed']['GA-w']['e_S'] for ds in ('larry', 'celltag')]
    R_A_each = [choose_R(iv, 6, TARGET_SE['A']) for iv in iv_a]
    R_A = max(r for r in R_A_each if r is not None) if all(r is not None for r in R_A_each) else None
    R_B = choose_R(summ['larry']['B_fixed']['GA-w']['e_S'], 15, TARGET_SE['B'])
    draws = dict(target_se=TARGET_SE, R_A_by_dataset=dict(zip(('larry', 'celltag'), R_A_each)), R_A=R_A, R_B=R_B,
                 projection_rule='draws part x R_plan / R, clones part unchanged; at least 6')
    # beside: the U-statistic projection of the draws' part of e_S
    # the gene set
    fx = summ['larry']['A_fixed']['first_three_draws']['GA-w']
    rs = summ['larry']['A_reselect']['GA-w']
    gene = dict(e_S_fixed=fx['e_S']['value'], e_S_reselect=rs['e_S']['value'],
                loss_fixed=fx['loss']['value'], loss_reselect=rs['loss']['value'])
    gene['e_S_difference'] = gene['e_S_fixed'] - gene['e_S_reselect']
    gene['loss_difference'] = gene['loss_fixed'] - gene['loss_reselect']
    gene['comes_back'] = bool(abs(gene['e_S_difference']) > 0.1 or abs(gene['loss_difference']) > 0.005)
    res = dict(note='section 4.6, point 5: the planning run (discovery data at L = 12,000 cells)',
               harness_commit=subprocess.run(['git', '-C', TB.BENCH, 'rev-parse', '--short', 'HEAD'],
                                             capture_output=True, text=True).stdout.strip(),
               summary=summ, draws=draws, gene_set=gene)
    if R_A is not None and R_B is not None:
        res['amendment_4'] = power_tables(summ, R_A, R_B)
        jA = res['amendment_4']['joint_design_A'][0]
        res['comes_back_on_power'] = bool(min(jA['p_all_k4'], jA['p_all_k6']) < 0.5)
    with open(os.path.join(OUT, 'analysis.json'), 'w') as fh:
        json.dump(res, fh, indent=1, default=lambda o: o.tolist() if hasattr(o, 'tolist') else str(o))
    print(json.dumps(dict(draws=draws, gene_set=gene, comes_back_on_power=res.get('comes_back_on_power')), indent=1),
          flush=True)
    return 0


if __name__ == '__main__':
    act = sys.argv[1] if len(sys.argv) > 1 else ''
    if act == 'run':
        sys.exit(run(sys.argv[2]))
    sys.exit(analyse() if act == 'analyse' else 2)
