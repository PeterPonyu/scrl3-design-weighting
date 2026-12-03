# Analyses after the confirmation (written 2026-12-01, before any of them ran)

These analyses prepare a methods paper on design-weighted graph absorption for a journal that judges soundness. The
confirmation's verdict (`results/protocol/confirmation/analysis.json`) stays the primary result:
- rules S and P held;
- rule K was not decided;
- the claim ends there.

Everything below uses the confirmation datasets, whose outcomes are already known, so each result is exploratory and is
reported as such. The settings are fixed here, before the first run. Code: `code/prep_units.py`. Results:
`results/prep/`.

## Common settings

- **Data.** The seven confirmation bundles, through `code/protocol_adapter.py`: 12,000 cells each, the same scored
  cells and truth.
  - The six tier-1 datasets carry the across-dataset rules.
  - Rodriguez-Fraticelli et al. is reported beside them.
- **Neighbours.** Exact: scanpy's neighbours with `transformer='sklearn'` (brute force, Euclidean, 15 neighbours) on
  the same 50 components. Everything else is unchanged from `code/protocol_b.py`:
  - the components;
  - the binary symmetric graph of GA;
  - GA-w's lists cut by weight;
  - the solver.

  The confirmation's run used the approximate search, whose results move with the thread count. **E0** checks the
  exact search against the thread count: six units, at 1 and at 4 threads, must agree to 1e-10.
- **Design A.** A fate's end population (its scored cells never thinned) is thinned, at R = 6 draws per fate, each
  with its uniform twin. The seeds are those of `protocol_b.thin` and `protocol_b.twin_keep`.
- **Estimands, rules and intervals.** As in section 4.6: `protocol_b.summarise_design` and `rules_on_design`.
  - Each dataset has its guard and its e_S, q and loss of skill (K).
  - Across the tier-1 datasets whose guard holds, there are the mean and the one-sided 95% t upper limit, as in
    `protocol_confirm.across`.
  - Each estimator family is read against its own unweighted estimate on the thinned data, its own twin and its own
    estimate on the full snapshot.

## The analyses

**E1. Exact neighbours.** Design A at f = 0.2 with weights 5, as in the confirmation, with the exact search. It is the
base for every comparison below, and it shows whether the confirmation's reading depends on the search.

**E2. A wrong fraction.** The data are thinned at a true fraction f, but weighted with 5, as if f were 0.2:

| f | true weight | weight used / true weight |
|---|---|---|
| 0.1 | 10 | 0.5 |
| 0.15 | 6.67 | 0.75 |
| 0.25 | 4 | 1.25 |
| 0.3 | 3.33 | 1.5 |

**E3. Other fractions, weighted correctly.** f = 0.1 with weights 10, and f = 0.5 with weights 2. The draws at
f = 0.1 are the same thinnings as in E2.

**E4. An impure sort.**
- The gate holds the fate's end population E plus contaminants:
  - they are drawn once per dataset, fate and purity, at random, from the cells outside E that are not scored;
  - there are |E|(1 − p)/p of them, for a purity p of 0.9 or 0.8.
- The gate is thinned at f = 0.2.
- Weights are given by label, as a user would: 5 on the kept cells of E only.

**E5. A gate that cuts through maturing states.**
- The gate holds E plus the intermediate cells nearest to E:
  - these are cells in no end population and not scored;
  - they are ranked by their distance to the nearest cell of E, in the full snapshot's 50 components;
  - the gate takes 0.25|E| or 0.5|E| of them.
- The gate is thinned at f = 0.2.
- There are two weightings:
  - by label: 5 on kept cells of E only;
  - by gate: 5 on every kept cell of the gate. A user needs per-cell sort records for this.

**E6. Design weights inside CellRank 2.** On E1's units, two kernels:
- the connectivity kernel, CR-CK;
- the pseudotime kernel at its defaults, CR-PT, which the benchmark's CellRank entrant uses. Its pseudotime is DPT
  computed afresh on each unit's kept cells, as the harness computes it:
  - 15 diffusion components;
  - the root is the start cell nearest the start cells' mean.

The weighted versions (CR-CK-w, CR-PT-w) build the kernel on the graph of the weighted components. They then multiply
each column by the cell's weight and normalise each row: T′_ij ∝ T_ij m_j. Absorption uses the study's solver.

**E7. A diagnostic from one sample** (on the six tier-1 datasets, draw 0 of each E1 unit).
- The design is applied again to the thinned data: its kept cells of E are thinned once more at f₂ = 0.5, at 6 draws.
- The unit's data, weighted by 5, stand in for the full snapshot. On the twice-thinned data:
  - the mirror's uncorrected estimate keeps the unit's weights (5 on the twice-kept cells of E);
  - its corrected one restores them (10).

  This sentence was corrected before E7 ran; it first left the uncorrected estimate unweighted, which mirrors nothing.
- The reference for the shift is the unit's own GA-w. The noise is measured between the six draws.
- The same formulas give a predicted q̂ for each fate.
- It is read against E1's q for that fate:
  - the rank correlation;
  - the share of fates where q̂ < 1 agrees with q < 1.

**E8. The in-vivo stated design, varied** (exact neighbours, full snapshot, missing shares at the floor).
- The weights by label at the harvests (days 9 and 16):
  - Neu and Mono at 5, 10 or 20;
  - Ery at 1, 2 or 3.
- Each of the 9 weightings is read against the composition reweighted by each of the 9 sets of factors. The Brier
  differences with GA form a 9 × 9 table, with clone bootstrap intervals for the diagonal.

## What is reported

For each analysis:
- per dataset, the guard and e_S, q and K;
- across datasets, S, P and K by section 4.6's rule, labelled exploratory;
- against E1, the change in each.

E7 reports its two agreement numbers, and E8 its table. Nothing here changes the confirmation's verdict.

## Additions after the Codex reading, before the main run (2026-12-01)

- **E9. Where the weights act.** On E1's thinnings, the weights are placed in one part only:
  - the components only (weighted PCA, unweighted binary lists);
  - the lists only (each list cut by weight, edges unweighted);
  - the walk only (unweighted lists, T′_ij ∝ A_ij m_j).

  GA-w (all three parts) is E1.
- **E11. Genes chosen on the observed cells.**
  - E1's thinnings, with section 3.6's gene selection redone on each unit's kept cells, as a user would on sorted
    data:
    - scaling to the median total where the harness scales;
    - log1p;
    - 2,000 variable genes;
    - 50 components;
    - each kept cell of E entering 5 times for GA-w.
  - The twin's genes are chosen on the twin's own cells.
  - The reference stays GA on the full snapshot with the harness's genes.
  - It answers whether the confirmation's genes, chosen on the unthinned snapshot, carried information a user would
    not have.
- **E10. Why skill moves.** This uses E1's saved shares, with no new units. Cord blood (a loss) is contrasted with iEP
  (a gain) by:
  - paired raw Brier differences per fate component;
  - calibration;
  - the skill's denominator.

## E0's result (2026-12-01, before the main run)

E0 was not met at 1e-10. The largest differences between 1 and 4 threads over the six units were:

| family | largest difference |
|---|---|
| GA | 2.1 × 10⁻⁷ (one twin; its units were identical) |
| CR-CK | 2.3 × 10⁻⁶ |
| CR-PT | 1.3 × 10⁻², through the diffusion pseudotime and the kernel's thresholds |

The approximate search, by comparison, gave up to 0.25. So the exact search removes the dependence that mattered for
GA, while the pseudotime kernel keeps one of its own.

Every unit is therefore made at one thread under `parallel_units.CONTRACT` (the setting recorded in
`results/prep/setting.json`). A rented box must reproduce the laptop's units at that setting.

## Additions after the round-2 review (2026-12-01, evening, before they ran)

These come from `review/2026-12-01-round2/01_codex.md`, item 2 of its highest-value changes plus its audit points. They
use E1's thinnings: the same masks and seeds, with f = 0.2 and six draws, on all seven datasets. They are exploratory,
as above.

- **E12. The ablation's pairs.** The weights in two parts out of three:
  - walk and components: the weighted components' unweighted lists, then T′_ij ∝ A_ij m_j;
  - walk and lists: the unweighted components, lists cut by weight, then T′_ij ∝ A_ij m_j. This is `weighted_lists` on
    the unweighted graph.
  - components and lists: the weighted components, lists cut by weight, with unweighted edges.

  Together with E9 (single parts) and E1 (all three), this completes the lattice.
- **E13. Fractional weights at a fixed retention.**
  - The data are thinned to f = 0.2, as in E1, and weighted with 2.5, 3.75, 5, 6.25 or 7.5: 0.5 to 1.5 times the true
    weight 5, so the stated fraction is 2 to 0.67 times the true one.
  - The components come from the weighted covariance: rows are centred on the weighted mean and scaled by the square
    root of their weight, and the 50 leading singular vectors are taken by ARPACK. They are not made by replication.
  - The lists are cut and the walk weighted with the real weights.
  - At weight 5 this computes what E1 computes by replication. The agreement between the two is reported as a check.
- **E14. Absolute errors.** From E1's units, no new run, per dataset:
  - the mean total variation of one draw from the full answer, and the mean squared change (C + N), for GA, GA-w and the
    twin;
  - the raw Brier score against the clones (without the sampling correction) of GA, GA-w and the twin, with GA-w minus
    GA paired over the clones' bootstrap draws.
- **E15. A reweighted-diffusion baseline** (target-measure diffusion, after Banisch 2020).
  - The kernel K is the unweighted graph's UMAP connectivities, and q_j = Σ_i K_ij estimates the sampling density.
  - Unweighted, TMD moves by K_ij q_j^(−1/2). Weighted, TMD-w moves by K_ij m_j^(1/2) q_j^(−1/2): the target density is
    the sampling density times the design weights.
  - Absorption is as for GA. TMD-w is read against TMD on the thinned data, its own twin and TMD on the full snapshot.
- **E7b. The warning with disjoint draws.**
  - The measured q per fate is recomputed from draws 1–5 of E1, leaving out draw 0, which gave q̂.
  - Reported: the rank correlation and the agreement on q < 1 over the fates with both; the abstentions (q̂ undefined);
    each source left out in turn; and a bootstrap over datasets for the rank correlation.

## Where it runs

Units run at one thread each, on as many cores as the machine has, under `parallel_units.CONTRACT`. A rented CPU box
runs the same code from a capsule, only after:
- E0 passes there;
- three of the laptop's units are reproduced there to 1e-10 (`box/README.md`);
- the author has approved the offer and its cost.
