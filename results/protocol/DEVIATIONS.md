# Deviations from section 4.6 for the run on the confirmation data

Written by the coordinating session on 2026-11-30, before the run's first unit. Section 4.6 and the code that
`FIXED.md` records are unchanged (their SHA-256 checked the same day). The run is made through `code/run_confirmation.py`
and `code/run_confirmation.sh`, which call the fixed `code/protocol_confirm.py` and add only what is written here.

## D1. Design B on Rodriguez-Fraticelli et al. is not run

Section 4.6, point 7.4 foresaw it: "No library column is listed, so design B on Rodriguez-Fraticelli et al. (beside)
may not be possible from these inputs." The harness's prepared per-cell fields (`obs.csv`) hold no HSC or Kit library.
Their cohort is the mouse. The library is in the full file's metadata only, which the adapter may not read: it maps the
prepared inputs' fields. The fixed runner's plan still lists design B there, and `protocol_confirm.analyse()` would stop on
it before writing anything. `code/run_confirmation.py` therefore removes Rodriguez-Fraticelli et al. from `DESIGN_B` before it
calls the fixed `run` and `analyse`. Design B there was beside, deciding nothing. Design A there (beside, three draws),
every tier-1 dataset and every other design run as fixed.

## D2. The adapter's check of the expression accepts the harness's scaling per cell

The adapter takes `X_hvg_log1p.npz` as the harness stored it, never recomputed: the log1p expression on the snapshot's
2,000 variable genes that every entrant of the benchmark was given. Its check, written first as "log1p of
`X_hvg_stored.npz`", held on five datasets. On CellTag-multi's two datasets (`ctm_lsk`, `ctm_iep`), the stored values
are counts, and the harness scaled each cell to the median total (normalize_total) before log1p, as their manifests
record. There the check now requires that expm1(X) is the stored row times one factor per cell: the same nonzero
pattern, and a ratio constant within each cell. The largest relative spread is 8.5e-7 and 6.7e-7. This is a check
only; no value of X changes.

## D3. The confirmation truth's code is pinned at the run

Section 4.6 takes "the truth and the scores" from the benchmark. On the confirmation data the benchmark computes the
truth with `benchmark/confirm/score.py` (`truth`, through `meta.py` and `snapshot.py`). That module did not exist at
the harness commit `FIXED.md` records (e89f0c1), so `FIXED.md`'s check of harness functions (`benchmark/scores.py`,
`benchmark/truth.py`, unchanged) does not cover it. Before the first unit, `code/run_confirmation.py pin` records the
benchmark repository's commit and the SHA-256 of seven harness files:
- `benchmark/confirm/score.py`, `meta.py` and `snapshot.py`;
- `benchmark/scores.py`, `truth.py`, `stats.py` and `decide.py`.

It also records the hashes of each dataset's prepared inputs, of the adapter and of itself, in
`results/protocol/confirmation/harness_pin.json`. Every later `run` and `analyse` refuses if any of them has changed.
The benchmark's session was asked to hold any change to those files until the run ends.

## D4. Folders for fate names that hold a slash

CellTag-multi LSK has two fates whose names hold a '/': Baso/Eos and Ery/Meg. The fixed `protocol_b.unit_name` (design,
fate, f, draw) then names a unit as a path inside a folder, for example `units/A_Baso/Eos_0.2_0.npz`. The run's first
attempt stopped there at 22:36:04 with FileNotFoundError, before any of that dataset's units was written. Its full run
(`full.npz`) had been written.

The fixed code writes and reads each unit by that same name and never lists a folder: `run_units`, `load_group` and
`summarise_design` all build the path from `unit_name`. So the four folders those names imply (`A_Baso`, `TA_Baso`,
`A_Ery`, `TA_Ery` under `results/protocol/confirmation/ctm_lsk/units/`) were created at 2026-11-30 22:45. The run was
then started again, and each dataset resumed at its first unit not yet written.

No name, no unit and no code changed. No other dataset has such a fate: cord blood's "Mast cell" holds a space, which
a path takes as it is.

## The files of the run

- `code/protocol_adapter.py`, SHA-256 d7830f2c0b8b6b9fce6a464ef93c3653b050c53481be9be0f7a741781eae11b1, recorded in
  `FIXED.md` by `code/protocol_fix.py --adapter` at 2026-11-30 22:25:48.
- `code/run_confirmation.py`, SHA-256 f4c444a1051b1ac1b5caa5195fabd81b8a919d9667c4ecc642f46742e0669237 (D1, D3).
- `code/run_confirmation.sh`, SHA-256 83de796e6cda1ad74ae83ef027a6c2c6ddc26fd66574c8eaf7161a4c3a773afb: the pin, then two
  lines side by side at 4 threads and nice 19 on cores 0-3 and 4-7, then the analysis.

## The adapter's check on the culture (point 7.4)

Run on 2026-11-30 against the bundle that `protocol_planning_run.bundle('larry')` builds from the same snapshot.

Equal: n, the 2,000 genes and their order, X (largest difference 0), the labels, the ends, `end_of`, the scored cells,
the clones, the counts, the strata and `b_groups`.

Two differences, neither reaching a scored cell or the confirmation data:
- **pop at five cells with no cohort, none scored.** The planning run filled them from their clone's population; the
  adapter maps the prepared cohort, which is empty there. In vivo every snapshot cell has a cohort.
- **end_cells.** The planning run took the culture's full-file end-population sizes, as the discovery truth gives
  them. The adapter takes the snapshot's, which is what the benchmark's confirmation floor uses
  (`score.Snapshot.floor`). On the culture the floor's shares differ by at most 0.0056.

## A statement on who ran it

The run is made by the coordinating session. That session had read the benchmark's results on the same confirmation
datasets before it (its first reading, 2026-11-30 20:20:07). It had also seen their inclusion records, including that
the in-vivo experiment fails the benchmark's section 2.3, point 4; that rule is the benchmark's and is not one of this
protocol's.

Section 4.6, the code it fixes, R_A, R_B, the rules and the datasets were all fixed on 2026-11-26, before any of those
results existed. The adapter maps fields only. Nothing in this run was chosen after those results were read except D1
to D3, which follow from the prepared inputs and the protocol's own text.
