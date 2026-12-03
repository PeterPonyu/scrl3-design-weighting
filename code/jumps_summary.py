"""Section 2.5's readings, applied to the measurement's records of one dataset (results/jumps/<dataset>/*.json).

Nothing is computed here but comparisons; every number comes from the records that code/measure_jumps.py and
code/m10_rescore.py wrote. The readings, as section 2.5 fixed them:
- The walker: "M5 and M7 are both small" means (i) removing the edges with a detour of 5 or more, and each pruning
  control (mutual, snn, mutual_snn), gives an M7 below tau; (ii) M5 is at most twice the flagged edges' share of the
  weight; (iii) M5 is within its band. With no edge standing out in M12 (removed alone, a change above tau on average),
  jumps do not matter for the walker. Each walk has its own tau; the band of M5 exists for the undirected walk only.
- A control earns a place as a default only if it lowers M2 and M5 (below the lower end of the band), leaves M9 small
  (at least 99% of the scored cells can still reach an end cluster) and does not lower M10 beyond its interval (the 95%
  interval of the paired difference in skill does not lie wholly below zero). The walk read is the undirected walk of
  an undirected graph and a direction graph's walk as built; M10 at 5 later end-state cells, as fixed, with 2 beside.
  A control's M7 is material when it exceeds tau.
- M7 of the two walks; M8 against M4; M11 against tau; the grid's four measures, as a description.
Writes results/jumps/<dataset>/readings.json and readings.md.
Usage  <scrl2-paper>/env/matrix/bin/python -I -B code/jumps_summary.py <larry|celltag>
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
FOLDER = os.path.dirname(HERE)
GRAPHS = ('k5', 'k10', 'k15x', 'k30', 'k50', 'k100', 'umap', 'gauss7', 'dn', 'mutual', 'snn', 'mutual_snn', 'diff10',
          'cr_hard', 'cr_soft', 'back05')
DIRECTION = ('cr_hard', 'cr_soft', 'back05')
PRUNING = ('mutual', 'snn', 'mutual_snn')
FAMILY = dict(k5='neighbours', k10='neighbours', k15x='neighbours (exact 15)', k30='neighbours', k50='neighbours',
              k100='neighbours', umap='weights', gauss7='weights', dn='weights', mutual='pruning', snn='pruning',
              mutual_snn='pruning', diff10='space', cr_hard='direction', cr_soft='direction', back05='direction')


def read(folder, name):
    path = os.path.join(folder, name + '.json')
    if not os.path.exists(path):
        return None
    with open(path) as fh:
        return json.load(fh)


def walker(bl, th, graphs, w):
    tau = th[f'tau_{w}']
    j5 = bl[w]['J5']
    flagged = j5['flagged']
    m7 = j5['M7_removing_flagged']['mean'] if flagged else 0.0
    m5 = j5['M5'] if flagged else 0.0
    ratio = j5.get('M5_over_weight_share') if flagged else None
    prune = {g: graphs[g][f'M7_{w}']['mean'] for g in PRUNING if graphs.get(g)}
    band = th['band_M5_J5'] if w == 'undirected' else None
    out = dict(tau=tau, J5_edges=flagged, M7_removing_J5=m7, i_J5_below_tau=m7 < tau,
               M7_pruning=prune, i_pruning_below_tau=all(v < tau for v in prune.values()) if len(prune) == 3 else None,
               M5=m5, M5_over_weight_share=ratio, ii_at_most_twice=(m5 == 0.0) if ratio is None else ratio <= 2,
               band_M5=band, iii_within_band=(band[0] <= m5 <= band[1]) if band else None)
    small = [out['i_J5_below_tau'], out['i_pruning_below_tau'], out['ii_at_most_twice']]
    if band:
        small.append(out['iii_within_band'])
    out['M5_and_M7_small'] = None if any(v is None for v in small) else all(small)
    return out


def control(g, rec, m5, m10, th):
    w = 'as built' if g in DIRECTION else 'undirected'
    m2 = rec['flags']['M2']['J4']
    m5v = None
    if m5 and isinstance(m5.get(g), dict):
        m5v = m5[g][w]['M5']
    m7 = rec[f'M7_{w}']
    reach = 1 - m7['undefined'] / rec['scored']
    d5 = rec[f'M10_{w}']
    key = f"graph_{g}/{w.replace(' ', '_')}"
    d2 = m10['minima']['2'].get(key) if m10 else None
    out = dict(family=FAMILY[g], walk=w, M2_J4=m2, lowers_M2=m2 < th['band_M2_J4'][0],
               M5_J5=m5v, lowers_M5=None if m5v is None else m5v < th['band_M5_J5'][0],
               scored_reaching=reach, cells_without_end=rec[f'M9_{w}']['cells_without_end'],
               parts=rec[f'M9_{w}']['parts'], M9_small=reach >= 0.99,
               M10_at_5=dict(skill=d5['skill'], diff=d5['diff_vs_baseline'], diff_ci95=d5['diff_ci95']),
               M10_not_lower_at_5=d5['diff_ci95'][1] >= 0,
               M10_at_2=None if d2 is None else dict(skill=d2['skill'], diff=d2['diff_vs_baseline'],
                                                    diff_ci95=d2['diff_ci95']),
               M10_not_lower_at_2=None if d2 is None else d2['diff_ci95'][1] >= 0,
               M7=m7['mean'], M7_material=m7['mean'] > th['tau_undirected'],
               M1_J5=rec['flags'].get('M1_J5'), edges=rec['flags']['edges'],
               stability={f: rec['M10_stability'][f]['mean'] for f in rec['M10_stability']})
    if w == 'undirected' and 'M7_back05' in rec:
        out['back05'] = dict(M7=rec['M7_back05']['mean'], M7_material=rec['M7_back05']['mean'] > th['tau_back05'],
                             M10_diff_at_5=rec['M10_back05']['diff_vs_baseline'],
                             M10_diff_ci95_at_5=rec['M10_back05']['diff_ci95'],
                             M5_J5=m5[g]['back05']['M5'] if m5 and isinstance(m5.get(g), dict) else None)
    conds = [out['lowers_M2'], out['lowers_M5'], out['M9_small'], out['M10_not_lower_at_5']]
    out['conditions_met'] = None if any(v is None for v in conds) else all(conds)
    out['conditions_failed'] = [n for n, v in zip(('lowers M2', 'lowers M5', 'M9 small', 'M10 not lower'), conds)
                                if v is False]
    out['conditions_unknown'] = [n for n, v in zip(('lowers M2', 'lowers M5', 'M9 small', 'M10 not lower'), conds)
                                 if v is None]
    return out


def checks(graphs, m5):
    """The J5 edges that part m5 found on each graph must equal those that graph:<name> found."""
    out = {}
    for g, rec in graphs.items():
        if rec is None or not m5 or not isinstance(m5.get(g), dict) or rec['flags'].get('M1_J5') is None:
            continue
        n_graph = round(rec['flags']['M1_J5'] * rec['flags']['edges'])
        out[g] = dict(graph_part=n_graph, m5_part=m5[g]['J5_edges'], same=n_graph == m5[g]['J5_edges'],
                      edges_same=rec['flags']['edges'] == m5[g]['edges'])
    return out


def fmt(x, d=4):
    if x is None:
        return 'n/a'
    if isinstance(x, bool):
        return 'yes' if x else 'no'
    if isinstance(x, float):
        return f'{x:.{d}f}' if abs(x) >= 10 ** -d or x == 0 else f'{x:.1e}'
    return str(x)


def markdown(R):
    th, L = R['thresholds'], []
    L.append(f"# Readings of section 2.5: {R['dataset']}\n")
    L.append(f"Harness commits of the parts: {', '.join(sorted(set(R['harness_commits'].values())))}. "
             f"Cells {R['cells']}, ends {R['ends']}, scored {R['scored']}, start {R['start']}.\n")
    L.append(f"tau: undirected {fmt(th['tau_undirected'])}, backward-weighted {fmt(th['tau_back05'])}; bands: "
             f"M1(J5) {[fmt(v, 6) for v in th['band_M1_J5']]}, M2(J4) {[fmt(v, 6) for v in th['band_M2_J4']]}, "
             f"M5(J5) {[fmt(v, 6) for v in th['band_M5_J5']]}\n")
    L.append('## The walker\n')
    L.append('| Walk | tau | J5 edges | M7 removing J5 | pruning M7 (mutual, snn, both) | M5 | M5 / weight share | '
             'within band | small | M12 edges above tau |')
    L.append('|---|---|---|---|---|---|---|---|---|---|')
    for w in ('undirected', 'back05'):
        r = R['walker'][w]
        pr = ', '.join(fmt(v) for v in r['M7_pruning'].values())
        L.append(f"| {w} | {fmt(r['tau'])} | {r['J5_edges']} | {fmt(r['M7_removing_J5'])} | {pr} | {fmt(r['M5'], 6)} | "
                 f"{fmt(r['M5_over_weight_share'], 2)} | {fmt(r['iii_within_band'])} | {fmt(r['M5_and_M7_small'])} | "
                 f"{R['M12']['edges_above_tau'] if w == 'undirected' else 'n/a'} |")
    L.append(f"\nJumps do not matter for the walker (undirected): {fmt(R['jumps_do_not_matter_undirected'])}.\n")
    m12 = R['M12']
    L.append(f"M12: {m12['edges']} edges, {m12['bridges']} bridges; quantiles of the mean change "
             f"{[fmt(v, 6) for v in (m12['quantiles'] or [])]}; largest:")
    for e in m12['largest']:
        L.append(f"- cells_mean {fmt(e['cells_mean'], 6)}, start_mean {fmt(e['start_mean'], 6)}, cR {fmt(e['cR'], 3)}, "
                 f"detour {e['detour']}, J4 {fmt(e['J4'])}, start-to-end {fmt(e['start_to_end'])}")
    L.append('\n## The two walks: M7 when the flagged edges are removed, and M4\n')
    L.append('| Flag | M7 undirected | / tau | M7 backward | / tau | M4 undirected | M4 backward |')
    L.append('|---|---|---|---|---|---|---|')
    for k, r in R['two_walks'].items():
        L.append(f"| {k} | {fmt(r['undirected'])} | {fmt(r['undirected_over_tau'], 2)} | {fmt(r['back05'])} | "
                 f"{fmt(r['back05_over_tau'], 2)} | {fmt(r['M4_undirected'])} | {fmt(r['M4_back05'])} |")
    L.append('\n## M8 against M4 (undirected walk)\n')
    for k, r in R['M8_vs_M4'].items():
        L.append(f"- {k}: M4 {fmt(r['M4'])}; M8 share of start cells per end {[fmt(v, 3) for v in r['M8_share']]}, "
                 f"moves saved {[fmt(v, 2) for v in r['M8_moves_saved']]}")
    L.append('\n## The controls\n')
    L.append('| Graph | Family | Walk | M2 (J4) | lowers M2 | M5 (J5) | lowers M5 | scored reaching | M9 small | '
             'M10 diff at 5 (95%) | not lower | diff at 2 (95%) | M7 | material | met |')
    L.append('|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|')
    for g, r in R['controls'].items():
        d5, d2 = r['M10_at_5'], r['M10_at_2']
        s2 = 'n/a' if d2 is None else f"{d2['diff']:+.3f} ({d2['diff_ci95'][0]:+.3f}, {d2['diff_ci95'][1]:+.3f})"
        L.append(f"| {g} | {r['family']} | {r['walk']} | {fmt(r['M2_J4'], 6)} | {fmt(r['lowers_M2'])} | "
                 f"{fmt(r['M5_J5'], 6)} | {fmt(r['lowers_M5'])} | {fmt(r['scored_reaching'], 4)} | {fmt(r['M9_small'])} | "
                 f"{d5['diff']:+.3f} ({d5['diff_ci95'][0]:+.3f}, {d5['diff_ci95'][1]:+.3f}) | "
                 f"{fmt(r['M10_not_lower_at_5'])} | {s2} | {fmt(r['M7'])} | {fmt(r['M7_material'])} | "
                 f"{fmt(r['conditions_met'])} |")
    met = [g for g, r in R['controls'].items() if r['conditions_met']]
    L.append(f"\nControls meeting every condition: {', '.join(met) if met else 'none'}.\n")
    L.append('## M11 against tau (undirected)\n')
    for kind, r in R['M11'].items():
        L.append(f"- {kind}: " + ', '.join(f"{k} {fmt(v)}{' (below tau)' if v < th['tau_undirected'] else ''}"
                                          for k, v in r.items()))
    L.append('\n## The grid (section 2.4)\n')
    for name, r in R['grid'].items():
        if isinstance(r, dict):
            L.append(f"- {name}: points {r['points']}, occupied {fmt(r['occupied'], 3)}, moves {r['moves']}, "
                     f"G1 {fmt(r['G1'], 4)}, G2 {fmt(r['G2'], 4)}, G3 {fmt(r['G3'], 4)}, G4 {fmt(r['G4'], 5)}")
        else:
            L.append(f'- {name}: {r}')
    L.append('\n## M10 of the registered graph\n')
    for k in ('2', '5'):
        for w in ('undirected', 'back05'):
            r = R['M10_baseline'].get(k, {}).get(w)
            if r:
                L.append(f"- at {k}, {w}: skill {r['skill']:.4f} ({r['skill_ci95'][0]:+.3f} to "
                         f"{r['skill_ci95'][1]:+.3f}), S2 {fmt(r['S2'], 3)}, {r['clones']} clones, {r['cells']} cells")
    L.append(f"\nCheck, J5 edges of part m5 against the graph parts: {R['checks_summary']}\n")
    return '\n'.join(L) + '\n'


def main(ds):
    folder = os.path.join(FOLDER, 'results', 'jumps', ds)
    th, bl = read(folder, 'thresholds'), read(folder, 'baseline')
    graphs = {g: read(folder, f'graph_{g}') for g in GRAPHS}
    m5, m11, grid, m10 = read(folder, 'm5'), read(folder, 'm11'), read(folder, 'grid'), read(folder, 'm10_both_minima')
    parts = dict(thresholds=th, baseline=bl, m5=m5, m11=m11, grid=grid, **{f'graph_{g}': r for g, r in graphs.items()})
    R = dict(dataset=ds, cells=bl['cells'], ends=bl['ends'], scored=bl['scored'], start=bl['start'],
             harness_commits={p: r['harness_commit'] for p, r in parts.items() if r},
             missing=[p for p, r in parts.items() if r is None] + ([] if m10 else ['m10_both_minima']),
             m10_harness_commit=m10['harness_commit'] if m10 else None,
             thresholds={k: th[k] for k in th if k.startswith(('tau', 'band', 'mean_change'))})
    R['walker'] = {w: walker(bl, th, graphs, w) for w in ('undirected', 'back05')}
    q = bl['M12'].get('cells_mean_quantiles')
    R['M12'] = dict(edges=bl['M12']['edges'], bridges=bl['M12']['bridges'], edges_above_tau=bl['M12'].get('edges_above_tau'),
                    tau=bl['M12'].get('tau'), quantiles=q, start_to_end_edges=bl.get('start_to_end_edges'),
                    largest=bl['M12']['largest'][:5])
    R['jumps_do_not_matter_undirected'] = bool(R['walker']['undirected']['M5_and_M7_small']) and \
        R['M12']['edges_above_tau'] == 0
    R['two_walks'] = {}
    for k in ('J3', 'J5_3', 'J5'):
        r = {}
        for w in ('undirected', 'back05'):
            qk = bl[w][k]
            v = qk['M7_removing_flagged']['mean'] if qk['flagged'] else 0.0
            r[w], r[f'{w}_over_tau'] = v, v / th[f'tau_{w}']
            r[f'M4_{w}'] = qk.get('M4_flux', 0.0)
        r['flagged'] = bl['undirected'][k]['flagged']
        R['two_walks'][k] = r
    R['M8_vs_M4'] = {}
    for k in ('J3', 'J5_3', 'J5'):
        qk = bl['undirected'][k]
        if qk['flagged']:
            R['M8_vs_M4'][k] = dict(M4=qk['M4_flux'], M8_share=[v['share_start_cells'] for v in qk['M8'].values()],
                                    M8_moves_saved=[v['mean_moves_saved'] for v in qk['M8'].values()])
    R['controls'] = {g: control(g, rec, m5, m10, th) for g, rec in graphs.items() if rec}
    R['M11'] = {k: v for k, v in m11.items() if k in ('unweighted', 'fixed_bandwidth')} if m11 else {}
    R['grid'] = {k: grid[k] for k in ('3d_n30', '2d_default')} if grid else {}
    R['M10_baseline'] = {k: {w: m10['minima'][k].get(f'baseline/{w}') for w in ('undirected', 'back05')}
                         for k in ('2', '5')} if m10 else {}
    R['checks'] = checks(graphs, m5)
    R['checks_summary'] = (f"{sum(c['same'] and c['edges_same'] for c in R['checks'].values())} of "
                           f"{len(R['checks'])} graphs agree") if R['checks'] else 'part m5 not run yet'
    with open(os.path.join(folder, 'readings.json'), 'w') as fh:
        json.dump(R, fh, indent=1)
    with open(os.path.join(folder, 'readings.md'), 'w') as fh:
        fh.write(markdown(R))
    print(markdown(R))
    if R['checks'] and not all(c['same'] and c['edges_same'] for c in R['checks'].values()):
        raise SystemExit('part m5 disagrees with the graph parts on the J5 edges')
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1]))
