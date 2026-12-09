# Design-Weighted Graph Absorption

Implementation and analysis code for:

> **Inverse-probability weights in the graph walk recover cell-fate predictions after thinning of terminal populations**  
> Zeyu Fu (ORCID: 0009-0001-8329-0108), Army Medical University

## Summary

Under 20% random retention of terminal populations across longitudinal single-cell cohorts, inverse-probability weighting (`1/f`) in weighted principal components, weight-cut neighbour lists, and graph transition probabilities removes nearly all excess squared shift beyond uniform subsampling (`e_S = 0.018`, 95% UL `0.043` locked; `0.041`, UL `0.090` exact) while keeping added draw variance modest (`q` UL `0.210-0.225`). Recovery extends to CellRank 2 kernels (including weighted- and fixed-pseudotime checks), Waddington-OT, StationaryOT, STEMNET, repaired moscot (`eps = 0.05` with fitted-row-sum row-stochastic composition: `e_S = 0.009`, `q = 0.052`), joint multi-population thinning, and full-size snapshots up to 226,614 cells (`e_S` UL `0.081`, `q` UL `0.075` pooled across all six datasets). Clonal noninferiority on the thinned baseline remains undecided (`K` UL `0.069` locked, `0.051` exact vs `0.02` margin), and re-anchoring prospective matched-aliquot trials to the unsorted aliquot reduces empirical between-dataset SD from `0.167` to `0.030` (`16/22` specimens at zero true mean loss for 80%/90% power).

## Repositories and archives

Raw single-cell expression files (`*.h5ad`) and processed result tables are stored outside Git:

- GitHub (method implementation and analysis code): https://github.com/PeterPonyu/scrl3-design-weighting
- Zenodo (archived software release): https://doi.org/10.5281/zenodo.24774349
- Figshare (processed result tables `Supplementary_Source_Data.xlsx` and `scRL3-supporting-records.zip`): https://doi.org/10.6084/m9.figshare.35203708

## Layout

- `code/`: Design-weighted graph absorption (`jumplib.py`), AMG conjugate-gradient full-size solver (`jumplib_amg.py`), thinning designs and exact-neighbour evaluation (`protocol_b.py`, `prep_units.py`), CellRank 2 and target-measure diffusion comparisons, multi-estimator wrappers (`weighted_entrants/`), and simulation/sensitivity scripts. Some evaluation scripts reuse shared estimator environments and helper adapters from the companion benchmark codebase (`../external-envs`; `code/test_b.py` retains its frozen path to preserve its SHA-256 hash in `FIXED.md`).
- `results/protocol/` and `PREP_PROTOCOL.md`: Frozen confirmation lock (`FIXED.md`), logged deviations (`DEVIATIONS.md`, including harness commit IDs `e89f0c1d` / `dd7f6dca` / `0a09cff6` under D3), pre-lock synthetic check (`synthetic/analysis.json`), and post-lock exploratory protocol (`PREP_PROTOCOL.md`).
- `DATA_RECORD.md`: Public accessions (GEO, Figshare, scLTdb) for all seven cohorts. Note that server-generated records in the Figshare archive carry server-local UTC+8 timestamps (16 hours ahead of PST).

## License

MIT License (`LICENSE`).
