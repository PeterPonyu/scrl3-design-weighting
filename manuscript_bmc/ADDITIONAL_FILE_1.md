# Additional file 1

## Concise verification, study-level uncertainty and archive guide

This supplement summarises the locked confirmation results, exploratory sensitivity tables, paired estimator contrasts, study-level uncertainty, physical-sort library audit, and protocol deviations (A1–A9). Full multi-page per-fate TSVs and verbatim frozen protocol files live inside `scRL3-supporting-records.zip`.

### A1. Source records, code pins and public-input vignette

All numbers trace directly to the SHA-256-indexed JSON/TSV files below (`results/protocol/FIXED.md` and `harness_pin.json` record the exact code pins inside `scRL3-supporting-records.zip`).

| Record | Path | SHA-256 prefix |
|---|---|---|
| Confirmation analysis | `results/protocol/confirmation/analysis.json` | `c0adfc3d8fb9ff64` |
| Exploratory analyses (E1–E15) | `results/prep/analysis.json` | `04f3854a3c8a93ee` |
| Frozen protocol & code hashes | `results/protocol/FIXED.md` | `a1483779bcf21249` |
| Exploratory plan | `PREP_PROTOCOL.md` | `96b40f81791531f1` |
| Paired GA-w vs TMD-w outcomes | `review/2026-12-02-round3/common_outcomes.json` | `b534212fe20a3db3` |
| IV4 day-9 library cross-tab | `review/2026-12-02-round3/library_concordance.json` | `d8f66f212ea08134` |
| Sample-size planning grid | `review/2026-12-02-round3/skill_loss_design.tsv` | `aee3fc1dc166fd92` |
| Figure mark provenance (882 rows) | `manuscript_bmc/figures/provenance.tsv` | `ff28429cbad002c5` |

**Public-input vignette & reproduction.** The standalone vignette (`PUBLIC_VIGNETTE.md`, `public_vignette.py`) runs one controlled thinning on Scanpy’s PBMC example and checks predictions against `public_vignette_expected.json`. Run the commands below to reproduce the verification suite, Additional file 1, figures, and PDFs:

- Verify math & sample sizes: `python manuscript_bmc/verify_numbers.py`
- Reproduce Additional file 1: `python -B manuscript_bmc/build_additional_file.py`
- Reproduce public vignette: `python -B manuscript_bmc/public_vignette.py --check`

### A2. Protocol-locked retrospective validation by cohort and CREST guard

Five longitudinal cohorts passed the shift guard (Twin/GA ≤ 0.25) under four-thread approximate neighbour search. CREST failed the approximate guard (Twin/GA = `0.4324`) and was excluded from the primary aggregate; under single-thread exact neighbours CREST passed (`0.109`), leaving the frozen confirmation verdict unchanged.

| Dataset | Counted | Guard C(GA) | C(twin) | Twin/GA | e_S [95% CI] | Noise q [95% CI] | Skill loss K [95% CI] |
|---|---:|---:|---:|---:|---:|---:|---:|
| In vivo (LARRY) | yes | 0.0081 | 0.0002 | 0.0261 | 0.0039 [-0.0543 to 0.0621] | 0.1783 [0.1032 to 0.2534] | -0.0683 [-0.1105 to -0.0261] |
| Cytokine (LARRY) | yes | 0.005 | 0.0001 | 0.0277 | 0.0204 [-0.0111 to 0.0519] | 0.1133 [0.0795 to 0.1472] | -0.0147 [-0.0182 to -0.0113] |
| CellTag-multi LSK | yes | 0.0156 | 0.0003 | 0.02 | -0.0176 [-0.0555 to 0.0204] | 0.184 [0.136 to 0.2319] | -0.0641 [-0.09 to -0.0383] |
| CellTag-multi iEP | yes | 0.1211 | 2.44e-05 | 0.0002 | 0.0339 [0.0173 to 0.0505] | 0.0073 [0.0011 to 0.0135] | -0.3711 [-0.4125 to -0.3297] |
| CREST | no | 0.0095 | 0.0041 | 0.4324 | 0.2088 [-0.1333 to 0.551] | 0.5908 [0.0721 to 1.1096] | -0.0231 [-0.0473 to 0.0011] |
| Cord blood | yes | 0.0054 | 8.04e-05 | 0.0148 | 0.0492 [-0.0739 to 0.1722] | 0.1949 [-0.0895 to 0.4792] | 0.0686 [0.0343 to 0.103] |
| Transplant (non-longitudinal) | no | 0.0162 | 0.0002 | 0.0142 | 0.0806 [0.0474 to 0.1138] | 0.0484 [0.0226 to 0.0742] | -0.0203 [-0.0544 to 0.0138] |

Across the 5 qualifying cohorts, Rules S (0.018, 0.0427) and P (0.1356, 0.2104) passed, whereas Rule K (-0.0899, 0.0689) missed the 0.02 margin. All 39 per-fate values (`e_S`, `q`, `K`, and Rule L) are archived in `archived_tables/per_fate_confirmation.tsv`.

### A3. Exploratory analyses (E1–E15) and implementation check

Exploratory analyses opened the confirmation cohorts under single-thread exact Euclidean kNN search to test weight sensitivity (E2, E3, E13), sort purity (E4), boundary-cutting gates (E5), feature selection (E11), CellRank 2 kernels (E6), component ablation (E9, E12), reweighted diffusion (E15), and fractional-weight vs integer-replication equivalence (E13 check).

| Code | Analysis summary | Family | Counted | S (mean, UL) | P (mean, UL) | K (mean, UL) |
|---|---|---|---:|---:|---:|---:|
| E1 | Exact kNN reference (f = 0.2, w = 5) | GA | 6 | 0.041, 0.0897 | 0.1525, 0.2253 | -0.0759, 0.0513 |
| E1 | CellRank 2 weighted connectivity kernel | CR-CK | 6 | 0.044, 0.083 | 0.1939, 0.3922 | -0.062, 0.0623 |
| E1 | CellRank 2 weighted pseudotime kernel | CR-PT | 5 | 0.1108, 0.1699 | 0.1095, 0.1965 | -0.0729, 0.0471 |
| E9_pca | Ablation: PCA weighting only | GA | 6 | 1.0474, 1.1275 | 1.3762, 4.4673 | 0.0081, 0.0248 |
| E9_lists | Ablation: neighbour-list cut weighting only | GA | 6 | 1.7628, 2.2969 | -0.0231, -0.0014 | 0.0284, 0.0774 |
| E9_walk | Ablation: transition-walk weighting only | GA | 6 | 0.1843, 0.3319 | 0.1866, 0.367 | -0.0493, 0.0973 |
| E12_walk_pca | Ablation: walk + PCA weighting | GA | 6 | 0.0887, 0.1671 | 0.1362, 0.2538 | -0.0601, 0.0825 |
| E12_walk_lists | Ablation: walk + list-cut weighting | GA | 6 | 0.0916, 0.183 | 0.1899, 0.3102 | -0.0665, 0.0649 |
| E12_pca_lists | Ablation: PCA + list-cut (no walk) | GA | 6 | 1.8224, 2.3023 | -0.0571, 0.0156 | 0.0356, 0.0935 |
| E2_0.5 | Weight error 0.5× (f = 0.10, w = 5) | GA | 6 | 0.1907, 0.2415 | 0.1288, 0.2497 | -0.1313, 0.0565 |
| E2_0.75 | Weight error 0.75× (f = 0.15, w = 5) | GA | 6 | 0.1067, 0.164 | 0.1366, 0.2078 | -0.1022, 0.0529 |
| E2_1.25 | Weight error 1.25× (f = 0.25, w = 5) | GA | 6 | 0.0219, 0.0567 | 0.2554, 0.4556 | -0.0534, 0.0485 |
| E2_1.5 | Weight error 1.5× (f = 0.30, w = 5) | GA | 6 | 0.068, 0.1469 | 0.2525, 0.4669 | -0.032, 0.0538 |
| E3_0.1 | Severe thinning (f = 0.10, w = 10) | GA | 6 | 0.074, 0.1334 | 0.1932, 0.3541 | -0.1389, 0.0853 |
| E3_0.5 | Mild thinning (f = 0.50, w = 2) | GA | 6 | 0.0037, 0.0535 | 0.11, 0.1939 | -0.0087, 0.0215 |
| E13_0.5 | Fixed f = 0.2, weight 2.5 (weighted PCA) | GA | 6 | 0.2467, 0.2911 | 0.0955, 0.1618 | -0.0644, 0.0319 |
| E13_0.75 | Fixed f = 0.2, weight 3.75 (weighted PCA) | GA | 6 | 0.0822, 0.1162 | 0.1129, 0.177 | -0.076, 0.0421 |
| E13_1.0 | Fixed f = 0.2, true weight 5.0 (weighted PCA) | GA | 6 | 0.041, 0.0897 | 0.1525, 0.2253 | -0.0759, 0.0513 |
| E13_1.25 | Fixed f = 0.2, weight 6.25 (weighted PCA) | GA | 6 | 0.0324, 0.0956 | 0.2092, 0.3251 | -0.0743, 0.058 |
| E13_1.5 | Fixed f = 0.2, weight 7.5 (weighted PCA) | GA | 6 | 0.0561, 0.1486 | 0.2796, 0.4685 | -0.0682, 0.0685 |
| E4_0.9 | Impure sort, 90% purity | GA | 6 | 0.0401, 0.1105 | 0.1607, 0.2759 | -0.0714, 0.0543 |
| E4_0.8 | Impure sort, 80% purity | GA | 6 | 0.0423, 0.1174 | 0.1426, 0.224 | -0.0718, 0.0468 |
| E5_0.25_label | Boundary gate +25% maturing, weighted by label | GA | 6 | 0.0973, 0.1634 | 0.1431, 0.2165 | -0.0846, 0.0339 |
| E5_0.25_gate | Boundary gate +25% maturing, weighted by gate | GA | 6 | 0.0405, 0.0912 | 0.1494, 0.2351 | -0.0747, 0.0526 |
| E5_0.5_label | Boundary gate +50% maturing, weighted by label | GA | 6 | 0.1547, 0.2482 | 0.1418, 0.2356 | -0.0864, 0.0366 |
| E5_0.5_gate | Boundary gate +50% maturing, weighted by gate | GA | 6 | 0.0278, 0.0564 | 0.1938, 0.3852 | -0.0831, 0.0545 |
| E11 | 2,000 HVGs reselected on kept cells only | GA | 6 | 0.0231, 0.0587 | 0.1458, 0.2573 | -0.0797, 0.0469 |
| E15 | Reweighted target-measure diffusion (TMD-w) | TMD | 6 | 0.238, 0.3142 | 0.0815, 0.1694 | -0.0528, 0.0379 |

At weight 5, weighted-covariance PCA (E13) and integer cell replication (E1) produced the same rule decisions across all cohorts (`e13_check.json`); maximum single-cell fate-share difference was `0.00013` (Cord blood), `0.00059` (iEP), `0.00073` (CREST), `0.00762` (In vivo), `0.01711` (LSK), `0.02294` (Cytokine), and `0.06522` (Transplant).

### A4. Absolute graph errors and clonal calibration mechanism

Under exact neighbours (E1), single-draw total variation (TV) and squared deviation (C + N) measure proximity to the full snapshot, while raw clonal Brier score compares thinned versus weighted forecasts against clonal outcomes (`e14.json`). Weighting moves predictions toward the unthinned graph, improving skill on iEP (−0.283 to +0.286, matching unthinned +0.323) while restoring an existing unthinned mast-cell overprediction on cord blood (−0.459 to −0.715, matching unthinned −0.827).

| Cohort | TV (GA → GA-w → twin) | Squared dev. (GA → GA-w → twin) | Raw Brier GA-w − GA [95% CI] |
|---|---|---|---:|
| In vivo (LARRY) | 0.066 → 0.032 → 0.016 | 0.0082 → 0.0018 → 0.0004 | -0.0048 [-0.0052 to -0.0043] |
| Cytokine (LARRY) | 0.045 → 0.019 → 0.011 | 0.0053 → 0.0009 → 0.0003 | -0.0064 [-0.0071 to -0.0056] |
| CellTag-multi LSK | 0.069 → 0.03 → 0.016 | 0.0164 → 0.0036 → 0.001 | -0.0129 [-0.015 to -0.0108] |
| CellTag-multi iEP | 0.233 → 0.046 → 0.002 | 0.1216 → 0.0052 → 1.58e-05 | -0.1368 [-0.1478 to -0.1259] |
| CREST | 0.08 → 0.061 → 0.05 | 0.0083 → 0.0041 → 0.0025 | 0.0035 [0.0026 to 0.0043] |
| Cord blood | 0.033 → 0.012 → 0.005 | 0.0055 → 0.0015 → 0.0001 | 0.0282 [0.0217 to 0.0348] |
| Transplant (non-longitudinal) | 0.087 → 0.032 → 0.01 | 0.0158 → 0.0022 → 0.0003 | -0.0018 [-0.0036 to -0.0001] |

| Calibration contrast (`e10.json`) | Thinned fate | Corrected Brier (floor / GA / GA-w) | Skill (full / GA / GA-w) |
|---|---|---:|---:|
| Cord blood | Mast cell | 0.43 / 0.627 / 0.737 | -0.827 / -0.459 / -0.715 |
| Cord blood | Monocyte | 0.43 / 0.811 / 0.783 | -0.827 / -0.888 / -0.822 |
| Cord blood | DC | 0.43 / 0.784 / 0.787 | -0.827 / -0.824 / -0.831 |
| CellTag-multi iEP | reprogramming | 0.368 / 0.472 / 0.263 | 0.323 / -0.283 / 0.286 |
| CellTag-multi iEP | dead-end | 0.368 / 0.32 / 0.256 | 0.323 / 0.129 / 0.304 |

Detailed per-outcome prediction biases are archived in `archived_tables/calibration_by_fate.tsv`.

### A5. Disjoint-draw diagnostic at the tested threshold

Across 34 paired fates (draw 1 predicting q ≥ 1 on draws 2–6), the diagnostic achieved 27/34 (0.794) accuracy versus 30/34 (0.882) for always predicting benefit, with 6 of 9 alarms false and 3 of 5 true harms flagged (1 missed, 1 abstained). Overall Spearman ρ was 0.582 (dataset-bootstrap 95% CI 0.18–0.85); leave-one-study-out checks follow, and all 39 fate rows live in `archived_tables/diagnostic_39fates.tsv`.

| Omitted study | Paired fates | Spearman ρ | Diagnostic accuracy | Always-benefit accuracy |
|---|---:|---:|---:|---:|
| None (all studies) | 34 | 0.582 | 0.794 | 0.882 |
| Gao and Barile | 32 | 0.593 | 0.781 | 0.875 |
| Jindal | 26 | 0.474 | 0.769 | 0.885 |
| Weinreb | 18 | 0.381 | 0.889 | 0.889 |
| Xie | 26 | 0.804 | 0.769 | 0.885 |

### A6. Paired comparison of weighted GA and weighted TMD on common outcomes

Across all 39 fates (234 paired draws, 25,540 scored cell–fate entries), weighted GA lowered raw clonal Brier error relative to weighted TMD in five of six cohorts (equal-cohort mean −0.01144; equal-study −0.01347, 95% CI −0.02704 to +0.00011).

| Cohort / omission | Weighted GA − weighted TMD [95% CI] | Weighted − plain GA | Weighted − plain TMD | GA − TMD MSE (full GA / full TMD) |
|---|---:|---:|---:|---:|
| In vivo (LARRY) | -0.00174 [-0.00262, -0.00083] | -0.00476 | -0.00448 | -0.00164 / -0.00032 |
| Cytokine (LARRY) | -0.00326 [-0.00519, -0.00133] | -0.00637 | -0.00441 | -0.00103 / +0.00042 |
| CellTag-multi LSK | +0.00313 [-0.00134, +0.00758] | -0.01287 | -0.00747 | -0.00335 / +0.00129 |
| CellTag-multi iEP | -0.02770 [-0.03008, -0.02527] | -0.13677 | -0.09367 | -0.02323 / -0.02369 |
| CREST | -0.02291 [-0.02529, -0.02045] | +0.00345 | -0.00103 | -0.00645 / -0.00113 |
| Cord blood | -0.01617 [-0.02466, -0.00850] | +0.02815 | +0.02899 | +0.00014 / +0.00105 |
| Equal datasets | -0.01144 | -0.02153 | -0.01368 | — |
| Equal studies | -0.01347 | -0.01219 | -0.00676 | — |
| Without Gao and Barile | -0.01050 | -0.03146 | -0.02221 | — |
| Without Jindal | -0.01102 | +0.00512 | +0.00477 | — |
| Without Weinreb | -0.01591 | -0.02951 | -0.01829 | — |
| Without Xie | -0.00915 | -0.02652 | -0.01621 | — |

### A7. Study-level uncertainty and neighbour-search comparison

Cohorts within the same publication were averaged first before applying one-sided 95% Student t upper limits (t(0.95, k−1) SD / √k) across independent studies. Restricting exact neighbours to the original five cohorts isolates search algorithmic differences from CREST’s eligibility change.

| Pipeline and cohort set | Unit | n | Residual shift e_S [95% UL] | Added noise q [95% UL] | Skill loss K [95% UL] |
|---|---|---:|---:|---:|---:|
| Locked approximate (4 threads) | Cohort | 5 | 0.0180 [0.0427] | 0.1356 [0.2104] | -0.0899 [0.0689] |
| Locked approximate (4 threads) | Study | 3 | 0.0232 [0.0613] | 0.1454 [0.2291] | -0.0635 [0.1799] |
| Exact neighbours, same five (1 thread) | Cohort | 5 | 0.0191 [0.0456] | 0.1291 [0.2010] | -0.0934 [0.0650] |
| Exact neighbours, same five (1 thread) | Study | 3 | 0.0237 [0.0600] | 0.1372 [0.2077] | -0.0669 [0.1712] |
| Exact neighbours, all qualifying (1 thread) | Cohort | 6 | 0.0410 [0.0897] | 0.1525 [0.2253] | -0.0759 [0.0513] |
| Exact neighbours, all qualifying (1 thread) | Study | 4 | 0.0554 [0.1329] | 0.1703 [0.2578] | -0.0473 [0.0960] |

| Study-level paired raw Brier contrast (4 studies, df = 3) | Mean | Two-sided 95% t interval |
|---|---:|---:|
| Weighted GA minus weighted TMD | -0.01347 | [-0.02704, +0.00011] |
| Weighted minus unweighted GA | -0.01219 | [-0.08239, +0.05801] |

### A8. Day-9 IV4 library and expression annotations

Public metadata for the Weinreb in vivo day-9 IV4 harvest contain 7,342 cells across six libraries (GEO GSM4185643; Weinreb Supplementary Methods §2.6). Although overall cohort harvest fractions (~10% Gr1+, ~50% Ter119+, ~100% other) are reported, neither GEO nor the supplement maps each individual IV4 library to specific gate and tissue retention fractions (SHA-256 `6da971028a622d07`).

| Library | B | Baso | DC | Ery | Mono | NK | Neu | Prog | T | Undifferentiated | Total |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| IV4_Ebm | 3 | 0 | 15 | 289 | 3 | 9 | 72 | 3 | 1 | 24 | 419 |
| IV4_Esp | 0 | 0 | 1 | 353 | 1 | 0 | 10 | 8 | 0 | 3 | 376 |
| IV4_Mo | 4 | 16 | 278 | 39 | 92 | 9 | 438 | 21 | 0 | 7 | 904 |
| IV4_Neu | 1 | 0 | 4 | 0 | 5 | 0 | 2023 | 0 | 0 | 0 | 2033 |
| IV4_Rest_1 | 17 | 22 | 47 | 119 | 21 | 13 | 1617 | 64 | 5 | 7 | 1932 |
| IV4_Rest_2 | 16 | 24 | 76 | 99 | 11 | 15 | 1366 | 62 | 4 | 5 | 1678 |

### A9. Protocol deviations, prior exposure and archive index

The confirmation protocol and code were frozen on 26 November before weighting results were computed. Before running confirmation, the analyst had inspected prior benchmark outcomes (`scRL2`) on these datasets; all weighting estimands, decision thresholds, and adapter mappings were locked prior to scoring. Verbatim protocol logs (`FIXED.md`, `DEVIATIONS.md`, `PREP_PROTOCOL.md`) are preserved in `scRL3-supporting-records.zip`.

| Deviation | Scope | Summary and impact on primary verdict |
|---|---|---|
| D1 | Transplant Design B omitted | Prepared per-cell fields lacked HSC/Kit library IDs; Transplant Design A and all primary tier-1 cohorts ran as specified (unaffected). |
| D2 | Expression scaling tolerance | `CellTag-multi` snapshots (`ctm_lsk`, `ctm_iep`) were count-normalised per cell before log1p; adapter verifies per-cell scaling factor (max spread ≤ 8.5×10⁻⁷), changing zero values. |
| D3 | Confirmation harness SHA pins | Seven benchmark truth/scoring modules plus dataset inputs and adapter were SHA-256 pinned in `harness_pin.json` before execution; runs abort on mismatch. |
| D4 | Subdirectories for slash fates | CellTag LSK fates `Baso/Eos` and `Ery/Meg` map onto nested unit paths; parent directories (`A_Baso/`, `A_Ery/`, `TA_*`) were created with zero change to code or unit contents. |

| Archive entry inside `scRL3-supporting-records.zip` | Contents archived for source verification | Linked figure or section |
|---|---|---|
| `results/protocol/confirmation/analysis.json`, `FIXED.md`, `DEVIATIONS.md`, `harness_pin.json` | Frozen confirmation results, code pins, and complete verbatim deviation ledger | Fig. 2, A2, A9 |
| `PREP_PROTOCOL.md`, `results/prep/analysis.json`, `e7*.json`, `e10*.json`, `e13_check.json`, `e14.json` | Exploratory specifications and full exact-neighbour result JSONs (E0–E15) | Figs 2–5, A3–A5 |
| `archived_tables/per_fate_confirmation.tsv`, `diagnostic_39fates.tsv`, `calibration_by_fate.tsv` | Complete multi-page per-fate confirmation (39 rows), diagnostic (39 rows), and bias breakdown tables | A2, A4, A5 |
| `review/2026-12-02-round3/{common_outcomes,library_concordance}.json`, `skill_loss_design.tsv` | Paired GA-w/TMD-w Brier matrices, IV4 library cross-tab, and sample-size planning grid | Figs 4c, 5c, A6–A8 |
| `manuscript_bmc/figures/provenance.tsv`, `public_vignette*` | Mark-level figure provenance (882 rows) and self-contained PBMC public vignette | Figs 1–5, A1 |
