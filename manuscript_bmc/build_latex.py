#!/usr/bin/env python3
"""Canonical LaTeX build and packaging entrypoint for the scRL3 BMC Bioinformatics paper."""

from __future__ import annotations

import csv
import hashlib
import io
import re
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import fitz  # PyMuPDF

MANUSCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = MANUSCRIPT_DIR.parent
LATEX_DIR = MANUSCRIPT_DIR / "latex"
FIGURES_DIR = MANUSCRIPT_DIR / "figures"
BUILD_DIR = MANUSCRIPT_DIR / "build"
OUTPUT_DIR = MANUSCRIPT_DIR / "output"
MATRIX_PYTHON = Path("/home/zeyufu/Desktop/labs/active/scrl2-paper/env/matrix/bin/python")

FROZEN_CONFIRM_SHA256 = "c0adfc3d8fb9ff64458ccffca742c5656be3e39d3d22ef9d2a71014cd91517f7"

SUPPORT_RECORDS = [
    "PREP_PROTOCOL.md",
    "results/protocol/FIXED.md",
    "results/protocol/DEVIATIONS.md",
    "results/protocol/confirmation/analysis.json",
    "results/protocol/confirmation/harness_pin.json",
    "results/prep/analysis.json",
    "results/prep/SUMMARY.md",
    "code/jumplib.py",
    "code/prep_units.py",
    "code/protocol_b.py",
    "code/test_b.py",
    "manuscript_bmc/figures/provenance.tsv",
    "manuscript_bmc/figures/make_figures.py",
    "manuscript_bmc/figures/make_schematic_overview.py",
    "manuscript_bmc/build_additional_file.py",
    "manuscript_bmc/ADDITIONAL_FILE_1.md",
    "manuscript_bmc/archived_tables/per_fate_confirmation.tsv",
    "manuscript_bmc/archived_tables/diagnostic_39fates.tsv",
    "manuscript_bmc/archived_tables/calibration_by_fate.tsv",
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


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def run_cmd(cmd: list[str], cwd: Path) -> subprocess.CompletedProcess[str]:
    proc = subprocess.run(cmd, cwd=cwd, text=True, capture_output=True)
    if proc.returncode != 0:
        sys.stderr.write(proc.stdout)
        sys.stderr.write(proc.stderr)
        raise RuntimeError(f"Command failed ({proc.returncode}): {' '.join(cmd)}")
    return proc


def verify_and_build_figures_and_addfile() -> None:
    confirm_path = REPO_ROOT / "results/protocol/confirmation/analysis.json"
    got = sha256_bytes(confirm_path.read_bytes())
    assert got == FROZEN_CONFIRM_SHA256, f"Frozen confirmation hash mismatch: {got}"

    py = str(MATRIX_PYTHON if MATRIX_PYTHON.exists() else Path(sys.executable))
    run_cmd([py, "-I", str(FIGURES_DIR / "make_schematic_overview.py")], cwd=FIGURES_DIR)
    run_cmd([py, "-I", str(FIGURES_DIR / "make_figures.py")], cwd=FIGURES_DIR)
    for idx in range(1, 6):
        for ext in (".pdf", ".svg"):
            fig = FIGURES_DIR / f"Fig{idx}{ext}"
            if not fig.exists():
                raise FileNotFoundError(f"Missing vector figure: {fig}")
    assert (FIGURES_DIR / "scRL3-figures.html").exists(), "Missing scRL3-figures.html"

    # Regenerate ADDITIONAL_FILE_1.md twice to prove byte-for-byte determinism
    add_md = MANUSCRIPT_DIR / "ADDITIONAL_FILE_1.md"
    run_cmd([py, "-B", "manuscript_bmc/build_additional_file.py"], cwd=REPO_ROOT)
    first_bytes = add_md.read_bytes()
    run_cmd([py, "-B", "manuscript_bmc/build_additional_file.py"], cwd=REPO_ROOT)
    second_bytes = add_md.read_bytes()
    assert first_bytes == second_bytes, "build_additional_file.py is not deterministic"


def verify_cross_references() -> None:
    tex = (LATEX_DIR / "main.tex").read_text()
    add = (MANUSCRIPT_DIR / "ADDITIONAL_FILE_1.md").read_text()

    defined = set(re.findall(r"^### (A\d+)\.", add, flags=re.M))
    cited: set[str] = set()
    for block in re.findall(r"Additional file~1[^.;)]*", tex):
        cited.update(re.findall(r"\b(A\d+)\b", block))
        for a, b in re.findall(r"\bA(\d+)--A(\d+)\b", block):
            cited.update(f"A{k}" for k in range(int(a), int(b) + 1))

    assert cited <= defined, f"Undefined Additional file sections in main.tex: {cited - defined}"
    assert defined <= cited, f"Uncited Additional file sections in main.tex: {defined - cited}"

    # Verify structured abstract <= 350 words
    m_abs = re.search(r"\\noindent\\textbf\{Background\.\}(.*?)\\noindent\\textbf\{Keywords:\}", tex, flags=re.S)
    assert m_abs, "Could not locate structured abstract block"
    abs_clean = re.sub(r"\\[a-zA-Z]+\{([^}]*)\}", r"\1", m_abs.group(1))
    abs_clean = re.sub(r"[\\{}%()$]|\\vspace\{[^}]*\}", " ", abs_clean)
    words = [w for w in abs_clean.split() if w.strip()]
    assert len(words) <= 350, f"Abstract exceeds 350 words: {len(words)}"
    print(f"scRL3 cross-reference audit OK ({sorted(defined)}); structured abstract ~{len(words)} words.")


def build_and_verify_support_zip(zip_path: Path) -> None:
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_rows = ["archive_path\tbytes\tsha256"]
    with zipfile.ZipFile(zip_path, "w") as zf:
        for rel in sorted(SUPPORT_RECORDS):
            data = (REPO_ROOT / rel).read_bytes()
            zf.writestr(zipfile.ZipInfo(rel, (2026, 12, 2, 0, 0, 0)), data, compress_type=zipfile.ZIP_DEFLATED)
            manifest_rows.append(f"{rel}\t{len(data)}\t{sha256_bytes(data)}")
        zf.writestr(
            zipfile.ZipInfo("CONTENTS.tsv", (2026, 12, 2, 0, 0, 0)),
            ("\n".join(manifest_rows) + "\n").encode(),
            compress_type=zipfile.ZIP_DEFLATED,
        )

    with zipfile.ZipFile(zip_path) as zf:
        bad = zf.testzip()
        assert bad is None, f"Corrupt member in {zip_path}: {bad}"
        names = zf.namelist()
        rows = list(csv.DictReader(io.StringIO(zf.read("CONTENTS.tsv").decode()), delimiter="\t"))
        assert len(names) == len(rows) + 1 == len(set(names))
        assert set(names) == {"CONTENTS.tsv", *(r["archive_path"] for r in rows)}
        for row in rows:
            ap = row["archive_path"]
            data = zf.read(ap)
            assert data == (REPO_ROOT / ap).read_bytes()
            assert int(row["bytes"]) == len(data)
            assert row["sha256"] == sha256_bytes(data)


def check_latex_log(log_path: Path) -> None:
    text = log_path.read_text(errors="replace")
    for pat in (
        r"^! ",
        r"LaTeX Warning: Reference .* undefined",
        r"LaTeX Warning: There were undefined citations",
        r"Citation .* undefined",
        r"^Overfull \\hbox.*$",
    ):
        matches = re.findall(pat, text, flags=re.M)
        assert not matches, f"LaTeX log {log_path.name} matched {pat!r}: {matches[:5]}"


def compile_latex() -> None:
    BUILD_DIR.mkdir(parents=True, exist_ok=True)
    run_cmd([sys.executable, str(LATEX_DIR / "gen_additional_file_tex.py")], cwd=LATEX_DIR)
    for stem in ("main", "additional_file_1"):
        run_cmd(
            ["latexmk", "-pdf", "-interaction=nonstopmode", f"-outdir={BUILD_DIR}", f"{stem}.tex"],
            cwd=LATEX_DIR,
        )
        check_latex_log(BUILD_DIR / f"{stem}.log")


def embed_zip_and_package(zip_path: Path) -> list[str]:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    main_out = OUTPUT_DIR / "scRL3-manuscript.pdf"
    add_out = OUTPUT_DIR / "scRL3-additional-file-1.pdf"
    shutil.copy2(BUILD_DIR / "main.pdf", main_out)

    deliverables = [
        "scRL3-manuscript.pdf",
        "scRL3-additional-file-1.pdf",
        "scRL3-supporting-records.zip",
    ]
    for fig_asset in (
        *(f"Fig{i}.svg" for i in range(1, 6)),
        "Fig1_schematic_overview.svg",
        "Fig1_schematic_overview.html",
        "scRL3-figures.html",
    ):
        shutil.copy2(FIGURES_DIR / fig_asset, OUTPUT_DIR / fig_asset)
        deliverables.append(fig_asset)

    zip_bytes = zip_path.read_bytes()
    doc = fitz.open(BUILD_DIR / "additional_file_1.pdf")
    assert doc.page_count > 0
    assert doc.get_toc(), "Additional file 1 PDF is missing outline bookmarks"
    doc.embfile_add(
        zip_path.name,
        zip_bytes,
        filename=zip_path.name,
        ufilename=zip_path.name,
        desc="Supporting protocol records, analysis JSONs, archived per-fate TSVs, provenance table, vignette and SHA-256 index",
    )
    doc.save(add_out, garbage=3, deflate=True)
    doc.close()

    with fitz.open(main_out) as dm:
        assert dm.page_count > 0
        assert dm.get_toc(), "Main manuscript PDF is missing outline bookmarks"
        assert "pdfTeX" in (dm.metadata.get("producer") or "")
    with fitz.open(add_out) as da:
        assert da.page_count > 0
        assert da.get_toc(), "Saved Additional file 1 PDF lost outline bookmarks"
        assert da.embfile_count() == 1
        assert da.embfile_get(0) == zip_bytes, "Embedded ZIP payload mismatch"
        assert "pdfTeX" in (da.metadata.get("producer") or "")
    return deliverables


def write_manifest(deliverables: list[str]) -> None:
    lines = [f"{sha256_bytes((OUTPUT_DIR / name).read_bytes())}  {name}" for name in deliverables]
    (OUTPUT_DIR / "MANIFEST.sha256").write_text("\n".join(lines) + "\n")


def main() -> None:
    verify_and_build_figures_and_addfile()
    verify_cross_references()
    zip_path = OUTPUT_DIR / "scRL3-supporting-records.zip"
    build_and_verify_support_zip(zip_path)
    compile_latex()
    deliverables = embed_zip_and_package(zip_path)
    write_manifest(deliverables)
    print("Built scRL3 LaTeX deliverables successfully:")
    print((OUTPUT_DIR / "MANIFEST.sha256").read_text().strip())


if __name__ == "__main__":
    main()
