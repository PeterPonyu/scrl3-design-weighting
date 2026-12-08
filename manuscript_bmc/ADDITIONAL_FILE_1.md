# Additional file 1

Figures S1–S6 and Tables S1–S4 support the article. The values plotted in each figure, the tabulations behind the figures and the per-fate tables (28 files in `archived_tables/`) are in the attached `scRL3-supporting-records.zip`.

## Supplementary figures

![Figure S1](figures/FigS1.pdf)

**Figure S1. Exploratory analyses E1–E17.** (a) Residual shift e_S, (b) added noise q and (c) clonal skill loss K, mean (dot) and one-sided 95% upper limit (bar end) over the datasets that passed the guard, with exact neighbours: six datasets, five for the pseudotime kernel. Values beyond the axis are printed as mean [upper limit]; dashed lines mark the rule limits.

At weight 5 the weighted covariance (E13) and replication of each kept cell (E1) gave the same rule decisions on every dataset; single-cell shares differed by at most 0.00013 (cord blood) to 0.065 (transplant) (`results/prep/e13_check.json`). The two routes compute the same weighted components with different arithmetic, and their rounding can reorder neighbours whose distances nearly tie.

![Figure S2](figures/FigS2.pdf)

**Figure S2. Draws, clones and studies as sources of uncertainty.** (a) Share (%) of the variance of each mean over datasets that comes from draws (dark grey; the mean jackknife variance within a dataset), clones (mid grey; the mean bootstrap variance, under 1%) and datasets (light grey; the remainder), at 6 and 24 draws per fate (E17). (b) Jackknife variance divided by the variance between disjoint blocks of 3, 6 or 12 draws: the median over the six datasets of the ratio of means over 200 random partitions; above 1 the jackknife is conservative. (c) Means over datasets (filled) and over studies (open) with one-sided 95% upper limits, for the locked approximate search and for exact search on the same five datasets (three studies) and on all six (four studies); study means average the datasets of each study first.

![Figure S3](figures/FigS3.pdf)

**Figure S3. Single-cell error and sensitivity to near-ties (E23, post hoc).** (a, b) Absolute difference between the thinned fate's share in one draw and its unthinned share, over all scored cells of the 234 thinned samples, for graph absorption (a; GA, GA-w with nominal and exact weights, uniform twin) and CellRank 2's connectivity kernel (b; CK, CK-w with nominal and exact weights, twin), each against its own unthinned graph. Boxes span the quartiles, ticks mark medians, whiskers reach the 95th percentile and dots the largest value; log axis, with values below 1.5 × 10⁻⁴ drawn at that floor; dashed line at 0.05. (c) Thinned samples in which some cell's share changed by more than 0.05 between nominal and exact weights, for GA-w (filled) and CK-w (open), with the counts. (d) Largest such change over cells.

E23 read the stored units of E1 and E16 and ran the connectivity kernel with exact weights on the same 234 draws. Ten nominal-weight kernel units reproduced the stored results bit for bit, and the graph built with exact weights matched E16's in all 234 units (largest difference 0). The kernel was to be called less sensitive to near-ties if its share of samples changed by more than 0.05 was lower than GA-w's on at least four of the six datasets (`results/prep/E23/PLAN.md`).

![Figure S4](figures/FigS4.pdf)

**Figure S4. Full-size snapshots (E18, E24, E26) and joint thinning (E20).** (a) e_S, q and K from 12,000 cells to the full snapshot for cord blood, CREST, LSK, cytokine, in vivo and iEP (cells in brackets; iEP from E26, post hoc), with nominal (solid line, filled) and exact weights (dashed line, open). (b–d) e_S, q and K, mean and one-sided 95% upper limit, when two end populations were thinned to 0.1 and 0.5 (the reading named in advance) or both to 0.2, the three largest to 0.1, 0.2 and 0.5 (five datasets with three or more end populations), or one population to 0.1, 0.2 or 0.5; nominal (filled) and exact weights (open) over the datasets that passed the guard, and the 20 planning simulations with true weights (grey; not scored for K). Dashed lines mark the rule limits.

E18 compared shares over the fates present at both sizes after renormalising over them; on the full cytokine and LSK snapshots the added end populations took 10.9% and 0.0% of GA-w's share. Shares over all full-size fates gave e_S 0.054 (upper limit 0.120), q 0.065 (0.103) and K −0.002 (0.060) with nominal weights. E26 solved the absorption by conjugate gradients preconditioned with smoothed-aggregation algebraic multigrid (Methods); on the six 12,000-cell snapshots, with and without weights, its absorption probabilities agreed with the sparse LU factorisation to within 3.1 × 10⁻¹², and it reproduced E24's in vivo e_S, q and K with both weightings to within 3.2 × 10⁻⁵. In E20 a joint draw keeps the intersection of the single-population draws; all 35 acceptance checks passed, among them that a pair with one retention set to 1 equals the single-population thinning bit for bit.

![Figure S5](figures/FigS5.pdf)

**Figure S5. Clonal error of weighted GA and weighted TMD, the diagnostic by study, and the IV4 libraries.** (a) Raw clonal Brier error with weights minus without, for GA (filled; 95% clone-bootstrap interval, and for the study mean a two-sided 95% t interval over four studies) and TMD (open), by dataset, for equal weighting of datasets or of studies, and with one study left out. (b) Squared-error difference, weighted GA minus weighted TMD, to the full GA graph (filled) and to the full TMD graph (open); negative values favour weighted GA. (c) Fates classified correctly by the re-thinning diagnostic (filled) and by always predicting benefit (open), with each study left out; ρ, rank correlation between predicted and measured ratios over n paired fates. (d) Cells of each day-9 IV4 library by expression annotation; blank cells hold none.

The public metadata of the in vivo day-9 IV4 harvest (GEO GSM4185643) list 7,342 cells in six libraries. The source study reports harvest fractions (about 10% of Gr1+, 50% of Ter119+ and all other cells), but neither GEO nor its supplement links each library to a gate, a tissue and a retention fraction (metadata SHA-256 `6da971028a622d07`).

![Figure S6](figures/FigS6.pdf)

**Figure S6. Other estimators, the neighbour-list cut and moscot's readout.** (a) e_S, q and K, mean and one-sided 95% upper limit over the datasets that passed the guard, with nominal (filled) and exact weights (open) in five other estimators (E19); arrowheads mark limits beyond the axis, and dashed lines the rule limits. (b) Simulations, of 20, in which a variant of the neighbour-list cut left less shift than the locked cut, by neighbour number k and retention f (E21). (c) e_S on the six datasets, mean and one-sided 95% upper limit, for the locked cut and the three variants at f = 0.02 (filled) and 0.05 (open), for description only. (d) moscot's e_S and q with the pull's default division by the target marginals and without it (E22). (e) Largest absolute difference at unit weights between moscot's two readouts by dataset (filled; open, 99th percentile), and between each wrapper with its weighted code forced to run and the unmodified estimator on cord blood (0, identical output).

## Absent values

**Table S1. Absent values.** Values that a figure leads the reader to expect but does not show, with their cause and the record that holds the reason.

| Where | Absent value | Cause | Record |
|---|---|---|---|
| Fig. 4c; Fig. S5a–b | Transplant dataset under weighted TMD | Not computed: the common-outcome comparison matched draws on the six longitudinal datasets; the transplant dataset is analysed separately | `results/supplementary/common_outcomes.json` |
| Fig. 5b | Predicted q̂ for LSK Ccr7_DC, CREST GLUAL1, CREST GLUBM2 and cord blood DC; measured q for CREST GABABI | Undefined: the estimated or measured shift removed was not positive | `results/prep/e7b.json` |
| Fig. 6a; Fig. S6a | Palantir means | No verdict: the guard held on 1 of 6 datasets, and a mean needs 4 | `results/prep/E19_entrants/analysis.json` |
| Fig. 6a | Palantir e_S and q on CREST | Undefined (0/0): thinning moved no Palantir share on CREST, so C of GA, GA-w and the twin were all 0 | `results/prep/E19_entrants/analysis.json` |
| Fig. 3; Fig. S4b–d | Three end populations thinned on iEP | Not applicable: iEP has two end populations (5 datasets remain) | `results/prep/E20/analysis.json` |

## Estimator settings

**Table S2. Settings of the five estimators that took the design weights (E19, E22).** Each read the kept cells of a draw: the 50 principal components of the kept cells (ARPACK, seed 0) or their log1p expression on the snapshot's 2,000 genes. m is the design weight of a cell.

| Estimator | Input | Settings | Where the weights enter |
|---|---|---|---|
| Palantir 1.4.6 | Principal components | Diffusion map with 10 components and 30 neighbours (α = 0) and its multiscale space; 1,200 waypoints, 30 neighbours, at most 25 iterations, seed 20; one terminal cell per end population | The affinity of each transition into waypoint j, multiplied by m_j before row normalisation |
| Waddington-OT 1.0.8 | log1p expression | Local principal components (30); ε = 0.05, λ1 = 1, λ2 = 50, ε0 = 1, τ = 10,000; growth rate 1, one growth iteration; duality-gap solver, tolerance 10⁻⁸ | Source and target cell measures, and the measures of the cost scaling, local components and duality gap |
| moscot 0.5.2 | log1p expression | Temporal problem on consecutive time points; local principal components (30); squared Euclidean cost scaled by its mean; ε = 10⁻³; τ_a = τ_b = 1 (balanced); full rank; default pull, which divides by the target marginals and renormalises at each time point | Source and target marginals, m_j / Σ_i m_i within each time point |
| StationaryOT 0.0.14 | Principal components | Entropic transport on the squared Euclidean cost, ε = 0.025 × the mean cost; dt = 0.25; growth 1 outside and 0 in the end populations, which are sinks; at most 5,000 Sinkhorn iterations, tolerance 10⁻⁹ | Source mass g^dt m, a target measure proportional to m, and the mean cost that sets ε |
| STEMNET 0.1 | log1p expression | Multinomial elastic net (glmnet, α = 0.1) on the end-state cells; λ, the largest within one standard error of the minimum 10-fold cross-validated misclassification; seed 1234 | Observation weights of the end-state cells in the fit and the cross-validation |

## Records, protocol and deviations

**Table S3. Records.** The values in the article and in this file are read from these records, all in the attached archive; SHA-256 prefixes identify the versions.

| Contents | Record | SHA-256 prefix | Used in |
|---|---|---|---|
| Locked confirmation | `results/protocol/confirmation/analysis.json` | `c0adfc3d8fb9ff64` | Figs 1, 2 |
| Fixed protocol and code hashes | `results/protocol/FIXED.md` | `a1483779bcf21249` | Methods |
| Exploratory plan | `PREP_PROTOCOL.md` | `5b1c12a4046604cd` | Methods |
| Planning power, corrected interval | `results/protocol/planning/power_fixed.json` | `30768787a8978e8b` | Methods; Table S4 |
| Exploratory analyses E1–E15 | `results/prep/analysis.json` | `04f3854a3c8a93ee` | Figs 1–4, S1 |
| Re-thinning diagnostic, E7 | `results/prep/e7b.json` | `c8f4356ebe2f1277` | Figs 5b, S5c |
| Clonal calibration, E10 | `results/prep/e10.json` | `88ae08e147626cb0` | Fig. 5a |
| Absolute error and raw Brier, E14 | `results/prep/e14.json` | `4e6e8225a2166073` | Fig. S5a |
| Exact inclusion probabilities, E16 | `results/prep/E16/analysis.json` | `820f64c1e1cf627e` | Figs 3, S1 |
| Twenty-four draws per fate, E17 | `results/prep/E17/analysis.json` | `28220b7087cb130c` | Figs S1, S2 |
| Full-size snapshots, E18 | `results/prep/E18/analysis.json` | `d249ac7d31b70caf` | Fig. S4a |
| Five other estimators, E19 | `results/prep/E19_entrants/analysis.json` | `2fc3dc145759633d` | Figs 6a, S6a |
| Unit-weight acceptance of the wrappers, E19 | `results/prep/E19_entrants/acceptance.json` | `530f48bd8d02afa0` | Methods |
| Simulated failure map, E19 | `results/prep/E19_failure_map/analysis.json` | `831b5a92e854357f` | Fig. 6b |
| Joint thinning, E20 | `results/prep/E20/analysis.json` | `5d8cc5e33bd74a98` | Figs 3, S4b–d |
| Neighbour-list cut, E21 | `results/prep/E21/analysis.json` | `12a7c862a4656bd6` | Figs 6c, S6b–c |
| moscot readouts, E22 | `results/prep/E22/analysis.json` | `dbb484dac819424e` | Fig. S6d–e |
| Forced unit-weight check, E22 | `results/prep/E22/forced_m1_check.json` | `b7ad8fc0f8116862` | Fig. S6e |
| Single-cell error and near-ties, E23 | `results/prep/E23/analysis.json` | `5c4c6e05c81df801` | Fig. S3 |
| Full-size in vivo and iEP, E24 | `results/prep/E24/analysis.json` | `da0a3b29a978a628` | Results; Fig. S4a |
| Failure map with exact search, E25 | `results/prep/E25/analysis.json` | `bf7ff6544c5496f6` | Methods |
| Full-size in vivo and iEP by conjugate gradients, E26 | `results/prep/E26/analysis.json` | `0899fc32323f5a3e` | Results; Fig. S4a |
| Thread dependence of the pseudotime kernel, E27 | `results/prep/E27/analysis.json` | `995add0a24fdea22` | Results; Methods |
| Weighted GA and TMD on common outcomes | `results/supplementary/common_outcomes.json` | `b534212fe20a3db3` | Figs 4c, S5a–b |
| IV4 day-9 libraries | `results/supplementary/library_concordance.json` | `d8f66f212ea08134` | Fig. S5d |
| Sample-size grid | `results/supplementary/skill_loss_design.tsv` | `aee3fc1dc166fd92` | Fig. 5c |
| Figure values, Figs 2–6 (1,261 rows) | `manuscript_bmc/figures/provenance.tsv` | `38c3e29dfba4870b` | Figs 2–6 |
| Figure values, Fig. 1 (30 rows) | `manuscript_bmc/figures/Fig1.provenance.tsv` | `56299455aa69dd99` | Fig. 1 |

The values plotted in Figures S1–S6 (1,218 rows) are in `manuscript_bmc/figures/FigS<n>.provenance.tsv`. `PREP_PROTOCOL.md` is the plan of E1–E15; from E17 on, each record's folder also holds the plan written before its run (`PLAN.md`), its report and its run log. The code is under `code/`, and `CONTENTS.tsv` in the archive gives the SHA-256 of every file. `public_vignette.py` runs one controlled thinning on Scanpy's PBMC example, compares the four prediction matrices with `public_vignette_expected.json`, and recomputes the cord-blood value of Fig. 4c from the saved clonal Brier scores (`python -B manuscript_bmc/public_vignette.py --check`). `python manuscript_bmc/verify_numbers.py` recomputes the article's values from the records, and `python -B manuscript_bmc/build_additional_file.py` rebuilds this file.

The confirmation protocol and code were fixed on 26 November 2026, before any weighting result on the confirmation data was computed. Although unweighted baseline behaviour on these public datasets had been observed previously, the estimands, thresholds and adapter mappings were fixed before scoring. The reserved quarter of each dataset's clones was never scored, but its cells stayed in the snapshots and entered the graphs. `FIXED.md`, `DEVIATIONS.md` and `PREP_PROTOCOL.md` are in the archive.

**Table S4. Deviations from the confirmation protocol.** None changed the design, the estimators, the rules or the datasets.

| Deviation | Scope | Change | Effect on the decision |
|---|---|---|---|
| D1 | Transplant design B | Not run: the prepared per-cell fields hold no HSC or Kit library; design A ran as fixed on the transplant dataset and on every longitudinal dataset | None |
| D2 | Expression check | On CellTag-multi LSK and iEP the stored values are counts scaled per cell before log1p; the adapter's check accepts one scaling factor per cell (largest spread 8.5×10⁻⁷) | None; no value changed |
| D3 | Truth code hashed at the run | Seven truth and scoring modules, each dataset's inputs and the adapter were hashed in `harness_pin.json` before the first unit; a later mismatch stops the run | None |
| D4 | Fate names with a slash | LSK fates Baso/Eos and Ery/Meg map to nested unit paths; the four parent folders were created and the run resumed | None; no code or unit changed |

Planning correction. The locked planning script (`code/protocol_planning_run.py`) used the number of Monte Carlo rows, not the number of datasets, as the size of its t interval, and so gave the joint rules a power of 0.94 with four and 0.97 with six datasets. With the number of datasets (`code/protocol_planning_fix.py`) the power is 0.61 and 0.84, all of the loss coming from rule K.
