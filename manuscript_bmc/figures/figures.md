# Figures for DRAFT_v1.md

Made by `make_figures.py`:

    /home/zeyufu/Desktop/labs/active/scrl2-paper/env/matrix/bin/python -I make_figures.py

Each figure is 7.2 in wide, as a 300 dpi PNG and a vector PDF. `provenance.tsv` has one row per plotted or printed value,
with its file and JSON path. The current TSV contains 846 entries. Fig. 1a and 1b are schematics.

**Conventions**
- Colours: GA blue, GA-w orange, twin grey (the default colour cycle). In Figs 4 and 5b each dataset has its own colour
  and marker.
- Intervals: a line through a point is a 95% interval. A line capped at one end only (Figs 2, 3), or a hatched
  extension of a bar (Fig. 4), runs to the one-sided 95% upper limit of a mean over datasets.
- Open marks are not counted in the mean over datasets. That means CREST where its guard failed (the confirmation, and
  the pseudotime kernel) and the transplant dataset, which is reported beside.
- Dashed lines are rule limits: S at 0.25 and 0.5, P at 1, K at 0.01 and 0.02. In Fig. 5b they are the lines at 1.
- Font: Arial. Italic mathematical symbols are set in Liberation Sans Italic, because the Arial italic files on this
  machine are truncated and cannot be embedded in a PDF. Liberation Sans is metric-compatible with Arial.

**Figure 1**
- **a** (schematic): one branching snapshot shown four ways:
  - the full snapshot;
  - design A, thinned, with GA;
  - the same sample weighted, with GA-w;
  - the uniform twin.

  Below them, the three places where the weight enters GA-w:
  - (i) the components, by replication;
  - (ii) the neighbour lists, cut where the summed weight reaches k − 1 = 14;
  - (iii) the walk, with P_ij ∝ m_j.
- **b** (schematic): six draws per estimator around the full answer p, with the shift C and the noise N, and Eqs. 4 and
  5 for e_S and q.
- **c**: total variation of one draw from the full answer (`tv_one_draw`), for GA, GA-w and the twin on all seven
  datasets. Bars are the mean over the fates thinned; dots are single fates.

**Figure 2**
- Panels a–c show the residual excess shift, added noise and clonal skill loss with pointwise cohort intervals. Orange circles are the single-thread exact reference implementation. Grey squares are the four-thread approximate search specified by the protocol.
- Each panel gives the two qualifying-cohort means with one-sided upper limits. Exact search counts six cohorts and locked approximate search counts five. Open marks fall outside their own mean. For clonal loss, both upper limits (0.051 and 0.069) exceed 0.02. The same-five and equal-study comparisons are in Additional file 1, A15.

**Figure 3**
- **a, b**: the mean over six datasets of e_S and q, with the one-sided upper limit, for 19 analyses, in this order:
  - E1;
  - E2 (×4, "retention varied"): f of 0.1 to 0.3, with weights of 5;
  - E13 (×5, "fixed retention"): f = 0.2, with weights of 0.5 to 1.5 times the true one;
  - E3 (×2), E4 (×2), E5 (×4) and E11.

**Figure 4**
- **a** (top row): e_S and q for GA, CellRank's connectivity kernel and CellRank's pseudotime kernel (E1). The dataset
  legend and the note on open points sit to the right.
- **b** (middle row): e_S for every combination of the places where the weights enter, in this order:
  - components only, lists only (E9);
  - components + lists (E12);
  - walk only (E9);
  - walk + components, walk + lists (E12);
  - all three (E1).

  Set slightly apart, the last bar is reweighted diffusion (TMD, E15). A grey line at e_S = 1 marks no shift removed.
- In panels a and b the bars average the counted datasets. Each residual shift uses the estimator family’s own full graph, unweighted estimate and twin.
- **c** gives the paired raw clonal Brier difference between weighted GA and weighted TMD on the same outcomes. Points and intervals are cohort-specific with 2,000 paired clone resamples conditional on the six draws per fate. The diamond is the equal-dataset average. Negative values favour weighted GA. [Values and source omission](../../review/2026-12-02-round3/common_outcomes.json)

**Figure 5**
- **a**: mean estimated minus mean observed share per fate, with each estimate's skill (printed). The data are cord
  blood with mast cells thinned, and iEP with the reprogramming population thinned.
  - GA and GA-w on the thinned sample come from `results/prep/e10.json`.
  - "GA, unthinned" (light grey) is GA on the full snapshot, from `results/prep/e10_full.json`. It is the answer that
    GA-w aims at.
- **b**: q̂ against q on log axes, for the 34 fates where both are defined (`results/prep/e7b.json`). q̂ comes from the
  first draw; q is measured against the full data on draws 2–6, which did not enter q̂.
  - One fate has q̂ < 0 (CREST GABABL2, q̂ = −0.91). It is drawn in a strip below the axis.
  - Printed in the panel:
    - the quadrant counts: 6 false alarms, 3 flagged, 1 missed, 24 with no alarm;
    - Spearman ρ = 0.58, with its 95% interval of 0.18–0.85 over a bootstrap of datasets;
    - the two classification counts, 27/34 for the diagnostic and 30/34 for always predicting benefit;
    - one harmful fate (q ≥ 1) whose q̂ is undefined. That fate is CREST GLUBM2 (q = 3.74 on draws 2–6); it is not
      drawn.

Among the 34 fates with both estimates, the diagnostic classified 27 correctly and always predicting benefit classified 30 correctly. The caption records the abstention separately. [Manuscript legends](../DRAFT_v1.md)
