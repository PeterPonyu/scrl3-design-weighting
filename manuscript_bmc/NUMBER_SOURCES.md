# Every number in DRAFT_v1.md, its exploratory additions and Additional file 1, and its source

Abbreviations:
- C = `results/protocol/confirmation/analysis.json`;
- P = `results/prep/analysis.json`;
- DS = `DESIGN_STUDY.md`;
- PP = `PREP_PROTOCOL.md`;
- RP = `results/prep/REPORT.md`;
- A2 = `scrl2-paper/notes/benchmark/A2_DATASETS.md`.

Items 3, 13–16, 21 and 24 were checked against the files on 2026-12-01.

1. f = 0.2 ("a fifth"), weights 5: DS §4.6 point 2, design A; `protocol_b.py` `F`; PP E1.
2. 39 fates (8, 8, 7, 2, 11, 3), six lineage-traced datasets: DS §4.6 point 2.
3. Six draws per fate: C `fixed.R_A`; DS §4.6 point 1.
4. 12,000 cells, ≥30 cells per end state, a quarter of the clones held out, seed 0, 2,000 genes: DS §4.6 point 2 and
   "The estimators". The confirmation adapter calls `benchmark/confirm/score.py` at its primary minimum of two
   end-state cells. The transplant snapshot retains 5,998 of 7,352 eligible cells (benchmark protocol §2.7).
   Per-dataset variance-correction strata are in the benchmark's `results/benchmark/confirm/tables/T1.tsv`,
   column `truth.strata`.
5. 50 components, 15 neighbours, list cut at k − 1 with k = 15, unthinned weight 1: `protocol_b.py` docstring;
   `prep_units.py` `lists_cut`.
6. 10% Gr1+ and 50% Ter119+: DS §4.6 point 3 (GEO GSM4185643).
7. The guard (a quarter, a half in amplitude, lower limit > 0); S 0.25/0.5; P 1; K 0.01/0.02; L 0.01/0.02: DS §4.6
   point 4; `protocol_b.py` constants.
8. At least four of six datasets; one-sided 95% t-interval, k − 1 degrees of freedom: DS §4.6, "Across datasets".
9. The confirmation used 2,000 clone bootstrap resamples (seed 0). The delete-one-draw jackknife overestimated the draw variance by about 1.8-fold in the planning simulation. DS §4.6 and C `fixed.synthetic_check.ruling` describe the setting.
10. 20 simulations; 3% to 16% of the damage: DS §4.6 point 5, the synthetic check.
11. 0.94 and 0.97; a planned spread of 0.02: DS §4.6, amendment 4.
12. 1.8% / 4.3%, 13.6% / 21.0%, −0.090 / 0.069, five datasets: C `across_design_A.{S,P,K}.{mean,upper}`.
13. 43% (CREST): C `datasets.crest.A.guard.C_twin / C_GA`.
14. 4% to 29%: C `datasets.<the five counted>.A.means`, (C+N) of GA-w over that of GA.
15. TV 0.033–0.232 (GA) and 0.003–0.022 (twin): C `datasets.*.A.groups.*.{GA,twin}.tv_one_draw`, the mean over
    fates.
16. iEP gain 0.371; cord blood loss 0.069 (0.034 to 0.103); range −0.371 to +0.069: C
    `datasets.{ctm_iep,cordblood}.A.GA-w.loss`.
17. 6 of 39; 15 passed and 24 undecided: C `fates_below_GA_on_the_thinned_data`; C
    `datasets.*.A.rule_L.*.against_twin.verdict`.
18. S and P hold with the cord-blood source left out; "fewer than four" otherwise; three studies: C
    `leave_one_source_out`; C `means_by_source.values`.
19. 3.17 / 5.81 (output rescaled): C `correction_of_the_output.rules.S`.
20. 0.081, 0.048, −0.020 (transplant): C `datasets.rodriguez.A.GA-w.{e_S,q,loss}.value`.
21. q = 3.13 (2.18 to 4.08): C `datasets.invivo.B.GA-w.q`.
22. −0.014 (−0.019 to −0.008), +0.016: C `datasets.invivo.stated_design`.
23. Skill −1.95 to −0.55 on five of seven: C `datasets.*.A.groups.*.skill.GA_full`.
24. E1: 0.041/0.090, 0.153/0.225, six counted: P `analyses["E1|GA"].across`, `.counted`.
25. E2: 0.191, 0.107, 0.022, 0.068: P `analyses["E2_{0.5,0.75,1.25,1.5}|GA"].across.S.mean`; the design in PP E2.
26. E3: 0.074, 0.004: P `analyses["E3_0.1|GA","E3_0.5|GA"].across.S.mean`.
27. E4: 0.040, 0.042: P `analyses["E4_0.9|GA","E4_0.8|GA"].across.S.mean`.
28. E11: 0.023/0.059, q 0.146: P `analyses["E11|GA"].across`.
29. q at most 0.255, upper limits at most 0.467: P, E2–E4 and E11, `.across.P`.
    Including the fixed-retention, fractional-weight E13 series raises the largest mean q to 0.280 and its upper limit to 0.469. Both come from `analyses["E13_1.5|GA"].across.P`.
30. CellRank connectivity kernel: 0.044/0.083, 0.194/0.392, six datasets: P `analyses["E1|CR-CK"].across`.
31. CellRank pseudotime kernel: 0.111/0.170, 0.109/0.197, five datasets: P `analyses["E1|CR-PT"].across`.
32. E9: 1.047, 1.763, 0.184/0.332, q 0.187; all three 0.041: P `analyses["E9_pca|GA","E9_lists|GA","E9_walk|GA",
    "E1|GA"].across`.
33. E5 by label: 0.097/0.163, 0.155/0.248 ("10% to 16%"); by gate: 0.041, 0.028; rule S fails on two of six datasets
    at 50%: P `analyses["E5_*|GA"]`.
34. The unthinned answer, +0.5 (mast cells) and −0.46 (monocytes) on cord blood, and −0.016 on iEP:
    `results/prep/e10_full.json` (+0.495, −0.462; skill −0.827; iEP skill 0.323). The thinned and weighted values
    0.414, −0.459, 0.472, −0.715 and −0.316, −0.071, −0.283, +0.286: `results/prep/e10.json`.
35. Overlapping-draw E7 has 34 jointly defined fates and rank correlation 0.64. Its four paired adverse fates
    include three alarms. Results and Figure 5b report the disjoint-draw E7b diagnostic below. The abstract reports the graph and clonal endpoints.
    Source: `results/prep/e7.json`.
36. E8: days 9 and 16; weights 5/10/20 and 1/2/3: PP E8; `prep_units.py` `E8_NM`, `E8_ERY`.
37. Thread dependence: 0.25; 2.1 × 10⁻⁷; 2.3 × 10⁻⁶; 1.3 × 10⁻²: PP "E0's result".
38. Table 1:
    - scored cells: 479, 933, 395, 668, 900, 81, 5,998;
    - clones: 338, 622, 337, 240, 390, 66, 144;

    from C `datasets.*.A.groups.<fate>.cells` and the bundles' clone labels. Times and accessions: A2.

## Added in DRAFT_v1 (round-2 corrections and analyses)

- Variance 3.6–5.4× and weighted/twin mean squared error 2.6–100× (root-mean-square distance 1.60–10.03× after taking the square root within each counted dataset): C `datasets.<counted>.A.means` (N of GA-w over
  N of GA; C+N of GA-w over that of the twin).
- Diagnostic: q̂ defined for 35, q for 38 (draws 2–6), 34 with both; ρ 0.58 (0.18–0.85 over datasets; 0.38–0.80 with
  each source left out); five fates with q ≥ 1, three flagged, one missed, one undefined; six of nine alarms false:
  `results/prep/e7b.json`.
- Total variation 0.032 / 0.066 / 0.016 (in vivo) and 0.046 / 0.233 / 0.002 (iEP); raw Brier GA-w − GA lower on five
  of seven, +0.004 (CREST) and +0.028 (cord blood): `results/prep/e14.json`.
- E12: walk + components 0.089, walk + lists 0.092, components + lists 1.822: `results/prep/analysis.json`
  `analyses["E12_*|GA"].across.S.mean`.
- E13: 0.247, 0.082, 0.032, 0.056 (q 0.209, 0.280 at 1.25 and 1.5): `analyses["E13_*|GA"].across`. The agreement with
  replication at weight 5, at most 0.07 per share (0.065 transplant, 0.023 cytokine): `results/prep/e13_check.json`.
- E15: 0.238 (upper 0.314), q 0.082: `analyses["E15|TMD"].across`.

## Round-three revisions

- The five qualifying confirmation datasets had a sample standard deviation of 0.167 in skill loss. Take the sample standard deviation of `datasets.<id>.A.GA-w.loss.value` for the five IDs in `across_design_A.datasets`. [Confirmation](../results/protocol/confirmation/analysis.json)
- **Paired clonal outcome in Figure 4c.** Six longitudinal datasets, 39 fates and 234 paired draws. The six differences in raw Brier error and their intervals are `datasets.*.brier_GAw_minus_TMDw` and `paired_clone_ci95`. The equal-dataset mean is −0.01144. The equal-study mean is −0.01347. Within GA, the mean weight effect is −0.02153 and becomes +0.00512 when Jindal is omitted. Read `equal_dataset_mean`, `equal_source_mean` and `leave_one_source_out.Jindal`. The graph-target rankings are the signs of `difference_on_full_GA` and `difference_on_full_TMD`. A13 gives the complete tables. [Paired results](../review/2026-12-02-round3/common_outcomes.json) · [Reanalysis](../review/2026-12-02-round3/common_outcomes.py)
- **E7b.** Among 34 fates with finite paired ratios, 27 classifications agreed with the measured ratio. Always predicting benefit classified 30 correctly. The counters correspond to `all.n × all.agreement` and `all.n × all.always_helps` and can also be counted directly from the fate rows. Five measured adverse fates include one without a predicted ratio. [Disjoint-draw data](../results/prep/e7b.json)
- **IV4.** Six libraries, 7,342 cells, 2,023/2,033 Neu in IV4_Neu, 92/904 Mono in IV4_Mo and 2,983/3,610 Neu across both Rest libraries. Table A14 sums the public expression annotations within library. Supplementary Methods §2.6 gives the overall harvest fractions and tissues. [Cross-tabulation](../review/2026-12-02-round3/library_concordance.json) · [Publisher supplement retrieval and hash](../research_notes/R7_weinreb_supplement_in_vivo.md)
- **Public example.** The 700-cell vignette and all 13 ordered read cells have their own checksum and comparison values. One controlled draw gave mean total variation of 0.006801 unweighted, 0.173563 weighted and 0.016069 for the twin. [Expected output](public_vignette_expected.json) · [Run instructions](PUBLIC_VIGNETTE.md)


## PDF referee revision

- **Figure 2 and the locked decision.** The five qualifying cohorts, S/P/K means and upper limits come from `across_design_A`. For the exact reference implementation use `analyses["E1|GA"].across`. The CREST guard ratios are the twin shift divided by the unweighted GA shift in the respective cohort records (0.4324 and 0.1095 before rounding to the displayed precision). Four threads were used for the locked implementation and one for exact search. [Locked record](../results/protocol/confirmation/analysis.json) · [Exact record](../results/prep/analysis.json)
- **Study uncertainty.** A15 groups cohorts by the source labels in the common-outcome records. Averaging within each study first gives the locked skill upper limit of 0.180 across three studies and the exact upper limit of 0.096 across four studies. On the same five cohorts, the exact residual shift is 0.0191 (cohort upper limit 0.0456). The interval procedure and all six cohort/study rows are printed with the table. [Table A15](ADDITIONAL_FILE_1.md) · [Builder](build_additional_file.py)
- **Exploratory Brier contrast.** The four-study interval for weighted GA minus weighted TMD is −0.02704 to +0.00011. The cohort mean after omitting Jindal is −0.01102. For weighted minus unweighted GA the same omission gives +0.00512. These use `by_source` and `leave_one_source_out.Jindal`. [Study rows and individual estimates](../review/2026-12-02-round3/common_outcomes.json)
