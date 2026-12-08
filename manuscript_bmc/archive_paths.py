"""The files of the supporting-records archive, the path each takes in it, and the bytes it holds.

The archive mirrors the repository, except that the records of the common-outcome comparison, the IV4 libraries and
the sample-size grid are filed under results/supplementary/. In text files, the absolute paths of the machines that
ran the analyses become paths relative to the repository root, and their host names become 'workstation' and 'server'.
A file is archived byte for byte when it is frozen (results/protocol/, results/prep/E1/, results/prep/E16/) or when
another archived file holds its SHA-256 (the code hashed in FIXED.md, for example). CONTENTS.tsv gives, for each
changed file, the SHA-256 of the repository file it was made from.

Used by build_latex.py (the archive) and build_additional_file.py (record paths and SHA-256 prefixes in Table S3).
"""
from __future__ import annotations

import hashlib
import re
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANUSCRIPT_DIR = ROOT / "manuscript_bmc"

SUPPORT_RECORDS = [
    "PREP_PROTOCOL.md",
    "results/protocol/FIXED.md",
    "results/protocol/DEVIATIONS.md",
    "results/protocol/confirmation/analysis.json",
    "results/protocol/confirmation/harness_pin.json",
    "results/prep/analysis.json",
    "results/prep/SUMMARY.md",
    "results/prep/E16/analysis.json",
    "results/prep/E16/count.json",
    "results/prep/E16/fate_crest_GABABL1.json",
    "results/protocol/planning/analysis.json",
    "results/protocol/planning/power_fixed.json",
    "code/e16_exact_weights.py",
    *(f"results/prep/E17/{name}" for name in ("analysis.json", "verify_stored.json", "PLAN.md", "REPORT.md", "RUNS.tsv")),
    "code/e17_draws.py",
    "results/prep/e9_signed_shift.json",
    "code/e9_signed_shift.py",
    *(f"results/prep/E18/{name}" for name in ("analysis.json", "snapshots.json", "PLAN.md", "REPORT.md", "RUNS.tsv")),
    "code/e18_fullsize.py",
    *(f"results/prep/E19_entrants/{name}" for name in ("analysis.json", "acceptance.json", "PLAN.md", "REPORT.md", "RUNS.tsv")),
    *(
        f"code/weighted_entrants/{name}"
        for name in ("__init__.py", "driver.py", "snapshots.py", "shared.py", "read_inputs.R", "palantir_w.py", "wot_w.py",
                     "moscot_w.py", "statot_w.py", "stemnet_w.R")
    ),
    *(f"results/prep/E19_failure_map/{name}" for name in ("analysis.json", "PLAN.md", "REPORT.md", "RUNS.tsv")),
    "code/e19_failure_map.py",
    *(f"results/prep/E20/{name}" for name in ("analysis.json", "verify.json", "PLAN.md", "REPORT.md", "RUNS.tsv", "setting.json")),
    "code/e20_multi_thin.py",
    *(f"results/prep/E21/{name}" for name in ("analysis.json", "verify.json", "PLAN.md", "REPORT.md", "RUNS.tsv", "run_meta.json", "setting.json")),
    "code/e21_list_cut.py",
    *(f"results/prep/E22/{name}" for name in ("analysis.json", "verify_m1.json", "forced_m1_check.json", "PLAN.md", "REPORT.md", "RUNS.tsv", "setting.json")),
    "code/e22_moscot_readouts.py",
    *(
        f"results/prep/E23/{name}"
        for name in ("analysis.json", "e23a.json", "verify.json", "PLAN.md", "REPORT.md", "RUNS.tsv", "setting.json", "run_meta.json")
    ),
    "code/e23_cell_level.py",
    *(
        f"results/prep/E24/{name}"
        for name in ("analysis.json", "snapshots.json", "pending.json", "nn_timing.json", "probe.json", "prep_probe_100.out", "PLAN.md", "REPORT.md", "RUNS.tsv")
    ),
    "code/e24_fullsize_large.py",
    *(
        f"results/prep/E25/{name}"
        for name in ("analysis.json", "verify.json", "PLAN.md", "REPORT.md", "RUNS.tsv", "setting.json", "MANIFEST_units.json")
    ),
    "code/e25_failure_map_exact.py",
    *(
        f"results/prep/E26/{name}"
        for name in ("analysis.json", "gate3.json", "agreement.json", "verify.json", "snapshots.json", "pending.json",
                     "nn_timing.json", "probe.json", "PLAN.md", "REPORT.md", "RUNS.tsv")
    ),
    *(f"code/{name}" for name in ("e26_fullsize_amg.py", "jumplib_amg.py", "e26_agreement.py", "e26_gate3.py")),
    *(f"results/prep/E27/{name}" for name in ("analysis.json", "PLAN.md", "REPORT.md", "RUNS.tsv", "setting.json")),
    "code/e27_pt_threads.py",
    "code/weighted_entrants/moscot_w_readouts.py",
    *(f"code/weighted_entrants/forced_m1/{name}" for name in ("moscot_w.py", "palantir_w.py", "statot_w.py", "stemnet_w.R", "wot_w.py")),
    "code/protocol_planning_run.py",
    "code/protocol_planning_fix.py",
    "code/jumplib.py",
    "code/prep_units.py",
    "code/protocol_b.py",
    "code/test_b.py",
    "manuscript_bmc/figures/provenance.tsv",
    "manuscript_bmc/figures/Fig1.provenance.tsv",
    "manuscript_bmc/figures/make_figures.py",
    "manuscript_bmc/figures/make_schematic_overview.py",
    "manuscript_bmc/figures/make_supp_figures.py",
    *(f"manuscript_bmc/figures/FigS{i}.provenance.tsv" for i in range(1, 7)),
    "manuscript_bmc/build_additional_file.py",
    "manuscript_bmc/archive_paths.py",
    "manuscript_bmc/verify_numbers.py",
    "manuscript_bmc/ADDITIONAL_FILE_1.md",
    *sorted(p.relative_to(ROOT).as_posix() for p in (MANUSCRIPT_DIR / "archived_tables").glob("*.tsv")),
    "manuscript_bmc/PUBLIC_VIGNETTE.md",
    "manuscript_bmc/public_vignette.py",
    "manuscript_bmc/public_vignette_expected.json",
    "manuscript_bmc/vignette-requirements.txt",
    *(f"results/prep/{name}.json" for name in ("e7", "e7b", "e10", "e10_full", "e13_check", "e14")),
    *(
        f"review/2026-12-02-round3/{name}"
        for name in (
            "common_outcomes.json",
            "common_outcomes.py",
            "library_concordance.json",
            "library_concordance.py",
            "skill_loss_design.tsv",
            "plan_skill_loss.py",
        )
    ),
]

ALIASES = (("review/2026-12-02-round3/", "results/supplementary/"),)
FROZEN_PREFIXES = ("results/protocol/", "results/prep/E1/", "results/prep/E16/")
TEXT_SUFFIXES = {".py", ".R", ".md", ".json", ".tsv", ".out", ".txt", ".log", ".csv"}
# Machine paths and host names come from archive_redactions.tsv, which stays out of the archive; the folder alias
# applies to every text file, with and without the closing slash.
REDACTIONS = MANUSCRIPT_DIR / "archive_redactions.tsv"
MACHINE = tuple(
    (re.compile(pat.encode()), rep.encode())
    for pat, rep in (ln.split("\t") for ln in (REDACTIONS.read_text().splitlines() if REDACTIONS.exists() else [])
                     if ln and not ln.startswith("#"))
)
SUBSTITUTIONS = MACHINE + (
    (re.compile(rb"review/2026-12-02-round3/"), b"results/supplementary/"),
    (re.compile(rb"review/2026-12-02-round3\b"), b"results/supplementary"),
)
LEFTOVER = re.compile(b"|".join([rb"/home/[A-Za-z0-9_.-]+"] + [pat.pattern for pat, rep in MACHINE if rep in (b"workstation", b"server")]))


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def archive_path(rel: str) -> str:
    for old, new in ALIASES:
        if rel.startswith(old):
            return new + rel[len(old):]
    return rel


@lru_cache(maxsize=1)
def pinned() -> frozenset[str]:
    """Files archived byte for byte: frozen records, and files whose SHA-256 another archived text file holds."""
    texts = {rel: (ROOT / rel).read_bytes() for rel in SUPPORT_RECORDS if Path(rel).suffix in TEXT_SUFFIXES}
    out = {rel for rel in SUPPORT_RECORDS if rel.startswith(FROZEN_PREFIXES)}
    for rel in SUPPORT_RECORDS:
        digest = sha256((ROOT / rel).read_bytes()).encode()
        if any(digest in body for other, body in texts.items() if other != rel):
            out.add(rel)
    return frozenset(out)


def archived_bytes(rel: str) -> bytes:
    data = (ROOT / rel).read_bytes()
    if rel in pinned() or Path(rel).suffix not in TEXT_SUFFIXES:
        return data
    for pattern, repl in SUBSTITUTIONS:
        data = pattern.sub(repl, data)
    return data


def archived_sha256(rel: str) -> str:
    return sha256(archived_bytes(rel))


NOTES = (
    "Supporting records of the article and of its Additional file 1.\n"
    "Paths mirror the repository; the records of the common-outcome comparison, the IV4 libraries and the sample-size "
    "grid are in results/supplementary/.\n"
    "In text files, absolute paths of the machines that ran the analyses are written relative to the repository root, "
    "and host names read 'workstation' and 'server'. Frozen records and files whose SHA-256 another record holds are "
    "unchanged; for every changed file, column source_sha256 of CONTENTS.tsv gives the SHA-256 of the file it was "
    "made from.\n"
    "code/weighted_entrants/shared.py and read_inputs.R bundle the input and output helpers loaded by the estimator "
    "wrappers.\n"
    "python manuscript_bmc/verify_numbers.py, run from the folder this archive is unpacked into, recomputes the "
    "article's values from these records; the parts that need per-draw unit files or the manuscript source are "
    "reported as skipped.\n"
)
