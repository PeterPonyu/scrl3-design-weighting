# scRL3 BMC Bioinformatics Manuscript (`manuscript_bmc`)

## Canonical deliverables (worktree folder only)

Built directly into `manuscript_bmc/output/` and checksummed in `output/MANIFEST.sha256`:

- `output/scRL3-manuscript.pdf` — *BMC Bioinformatics* Research article built from `latex/main.tex` (`newtxtext`/`newtxmath` + `tgheros`, `sn-vancouver-num.bst`) with vector Figs 1–5 (`figures/Fig1.pdf`–`Fig5.pdf`, including the embedded Figure 1 design schematic and Fig 5c prospective physical-sort power panel).
- `output/scRL3-additional-file-1.pdf` — Concise LaTeX Additional file 1 (`A1–A9`) built from `latex/additional_file_1.tex` and `latex/generated/addfile_body.tex`, with `scRL3-supporting-records.zip` embedded as a PDF attachment.
- `output/scRL3-supporting-records.zip` — Companion archive of the 35 verified protocol, analysis, archived per-fate TSV, provenance, and vignette files plus `CONTENTS.tsv`.
- `output/scRL3-figures.html` and `output/Fig*.svg` — Self-contained single-file HTML gallery bundling all five standalone vector SVG figures alongside per-figure SVGs and `figures/provenance.tsv` (882 mark-level rows).

## Standalone schematic, figure generator & verification

- `figures/Fig1_schematic_overview.svg` — Generated vector schematic (canonical Figure 1) summarizing controlled thinning, inverse-probability walk weighting, protocol rules, and prospective physical-sort planning.
- `figures/Fig1_schematic_overview.html` — Self-contained single-file HTML viewer embedding the vector SVG with one-click SVG download.
- `figures/make_schematic_overview.py` — Deterministic generator for the Figure 1 SVG, HTML, and PDF schematic.
- `figures/make_figures.py` — Deterministic generator for Figs 2–5 (SVG, PDF, 300-dpi PNG, `provenance.tsv`) and `scRL3-figures.html`.
- `verify_numbers.py` — Independent programmatic mathematical and statistical verification script checking all reported ratios, exact numerical integrals across `skill_loss_design.tsv`, paired Brier differences, and frozen SHA-256 hashes.

## Archival repositories and DOIs

- **GitHub (lean code, vignette & LaTeX sources only):** https://github.com/PeterPonyu/scrl3-design-weighting
- **Zenodo (code archive, reserved draft DOI):** `doi:10.5281/zenodo.24774349`
- **Figshare (source data & `Supplementary_Source_Data.xlsx`, reserved private DOI):** `doi:10.6084/m9.figshare.35203708` (private reviewer link in `release/figshare_state.json`)

## Single rebuild commands

From `/home/zeyufu/Desktop/labs/active/scrl3-design`:

```sh
python3 manuscript_bmc/build_latex.py
python3 manuscript_bmc/release_tools.py all
```
