# Figure 1 graphical abstract

**Inverse-probability weights undo the thinning shift in fate predictions.** Top, the same snapshot three times. Full: scored early cells (dark), intermediate cells (grey) and two end populations (rose, teal) on a neighbour graph. Thinned: a fraction *f* = 0.2 of the rose population is kept at random and the rest removed (dashed). Weighted: each kept rose cell carries the weight 1/*f* = 5 in the components, the neighbour lists and the walk. The forked band from the early cells, and the stacked bar under them, illustrate their fate probabilities: thinning pushes them away from the thinned population; weighting restores them. Below, the locked evaluation (five datasets): weighting left 1.8% of the excess squared shift that thinning adds beyond a uniform subsample of the same size (rule S held, check mark); the mean clonal skill loss was -0.090, a gain, but its one-sided 95% upper limit, 0.069, exceeded the 0.02 margin (dashed), so clonal noninferiority was undecided (question mark).

## Alt text

Three drawings of the same cell snapshot, above two small gauges. Full: dark early cells at the left, grey intermediate cells on a forking trajectory, an rose end population at the top right and a teal end population at the bottom right; a forked band from the early cells splits evenly toward the two end populations, and a stacked bar under the early cells is half rose, half teal. Thinned: eight of ten rose cells are dashed (removed), the band toward the rose population narrows and the bar turns mostly teal. Weighted: the kept rose cells are enlarged and marked x5, and the band and the bar are even again. Below: excess shift, a grey bar of 100% for the thinned sample and a black bar of 1.8% after weighting, with a check mark; clonal skill, a mean skill loss of -0.090 (a gain) with an upper limit of 0.069 crossing the dashed 0.02 margin, with a question mark and the word undecided.

## Figure sources

- [Locked evaluation](../../../results/protocol/confirmation/analysis.json): `across_design_A.S.mean` and `.holds` (excess shift); `across_design_A.K.mean`, `.upper` and `.holds` (clonal skill); `across_design_A.datasets`.
- [protocol_b.py](../../../code/protocol_b.py): `F` (kept fraction) and `RULE_K` (margin), read without running the file after its SHA-256 matched `fixed.code_sha256` of the locked evaluation.
- The cell drawings and the band widths are illustrative. [Manuscript](../../latex/main.tex) gives the methods and the full results.
- [Generator](make_graphical_abstract.py) writes this caption, the SVG, PDF and 300-dpi PNG.
