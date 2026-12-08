#!/usr/bin/env python3
"""Canonical LaTeX build and packaging entrypoint for the scRL3 BMC Bioinformatics paper."""

from __future__ import annotations

import csv
import hashlib
import importlib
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
MATRIX_PYTHON = Path("../external-envs/env/matrix/bin/python")

FROZEN_CONFIRM_SHA256 = "c0adfc3d8fb9ff64458ccffca742c5656be3e39d3d22ef9d2a71014cd91517f7"

sys.path.insert(0, str(MANUSCRIPT_DIR))
import archive_paths as AP  # noqa: E402  (the archive's file list, paths and bytes)

SUPPORT_RECORDS = AP.SUPPORT_RECORDS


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
    run_cmd([py, "-I", str(FIGURES_DIR / "make_supp_figures.py")], cwd=FIGURES_DIR)
    for stem in (*(f"Fig{i}" for i in range(1, 7)), *(f"FigS{i}" for i in range(1, 7))):
        for ext in (".pdf", ".svg"):
            fig = FIGURES_DIR / f"{stem}{ext}"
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


def refresh_records() -> None:
    """Re-read the archive's file list once the Additional file builder has written archived_tables/."""
    global SUPPORT_RECORDS
    importlib.reload(AP)
    SUPPORT_RECORDS = AP.SUPPORT_RECORDS
    tables = {p.relative_to(REPO_ROOT).as_posix() for p in (MANUSCRIPT_DIR / "archived_tables").glob("*.tsv")}
    missing = sorted(tables - set(SUPPORT_RECORDS))
    assert not missing, f"archived tables missing from the archive's file list: {missing}"


def _first_citations(text: str, pattern: str) -> list[int]:
    """Numbers of supplementary items in order of first citation; pattern captures the text after the noun."""
    order: list[int] = []
    for m in re.finditer(pattern, text):
        for n in re.findall(r"\bS(\d+)", m.group(1)):
            if int(n) not in order:
                order.append(int(n))
    return order


def verify_cross_references() -> None:
    tex = (LATEX_DIR / "main.tex").read_text()
    add = (MANUSCRIPT_DIR / "ADDITIONAL_FILE_1.md").read_text()
    body = tex.split("\\section*{Additional files}")[0]

    figs_defined = [int(n) for n in re.findall(r"^!\[Figure S(\d+)\]", add, flags=re.M)]
    tabs_defined = [int(n) for n in re.findall(r"^\*\*Table S(\d+)\.", add, flags=re.M)]
    assert figs_defined == list(range(1, len(figs_defined) + 1)), f"Additional-file figures out of order: {figs_defined}"
    assert tabs_defined == list(range(1, len(tabs_defined) + 1)), f"Additional-file tables out of order: {tabs_defined}"
    assert not re.search(r"Additional file~1, A\d", tex), "main.tex still points to a lettered Additional-file section"

    fig_cited = _first_citations(body, r"\bFigs?\.?(?:~|\s)+(S\d+[^;)]*)")
    tab_cited = _first_citations(body, r"\bTables?(?:~|\s)+(S\d+[^;)]*)")
    assert fig_cited == figs_defined, f"Supplementary figures cited {fig_cited}, defined {figs_defined} (first-citation order)"
    assert tab_cited == tabs_defined, f"Supplementary tables cited {tab_cited}, defined {tabs_defined} (first-citation order)"
    listing = tex.split("\\section*{Additional files}")[1]
    assert f"Figures S1--S{len(figs_defined)}" in listing and f"Tables S1--S{len(tabs_defined)}" in listing

    # Every supplementary item named inside the Additional file exists, and every record of Table S3 is in the archive.
    for noun, count in ((r"Figs?\.?|Figures?", len(figs_defined)), (r"Tables?", len(tabs_defined))):
        for m in re.finditer(rf"\b(?:{noun})\s+([^|;()]*)", add):
            for n in re.findall(r"\bS(\d+)", m.group(1).split(". ")[0]):
                assert int(n) <= count, f"Additional file names {noun.split('?')[0]} S{n}, which does not exist"
    tab3 = add.split("**Table S3.")[1].split("\n\n")[1]
    records = re.findall(r"^\| [^|]+ \| `([^`]+)` \|", tab3, flags=re.M)
    archived = {AP.archive_path(r) for r in SUPPORT_RECORDS}
    assert records and set(records) <= archived, f"Table S3 records missing from the archive: {set(records) - archived}"

    # Verify structured abstract <= 350 words
    m_abs = re.search(r"\\noindent\\textbf\{Background\.\}(.*?)\\noindent\\textbf\{Keywords:\}", tex, flags=re.S)
    assert m_abs, "Could not locate structured abstract block"
    abs_clean = re.sub(r"\\[a-zA-Z]+\{([^}]*)\}", r"\1", m_abs.group(1))
    abs_clean = re.sub(r"[\\{}%()$]|\\vspace\{[^}]*\}", " ", abs_clean)
    words = [w for w in abs_clean.split() if w.strip()]
    assert len(words) <= 350, f"Abstract exceeds 350 words: {len(words)}"
    print(f"scRL3 cross-reference audit OK (Figures S1-S{len(figs_defined)}, Tables S1-S{len(tabs_defined)}, "
          f"{len(records)} records of Table S3 in the archive); structured abstract ~{len(words)} words.")


def build_and_verify_support_zip(zip_path: Path) -> None:
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_rows = ["archive_path\tbytes\tsha256\tsource_sha256"]
    stamp = (2026, 12, 2, 0, 0, 0)
    order = sorted(SUPPORT_RECORDS, key=AP.archive_path)
    assert len({AP.archive_path(r) for r in order}) == len(order), "two records share an archive path"
    with zipfile.ZipFile(zip_path, "w") as zf:
        for rel in order:
            src = (REPO_ROOT / rel).read_bytes()
            data = AP.archived_bytes(rel)
            ap = AP.archive_path(rel)
            zf.writestr(zipfile.ZipInfo(ap, stamp), data, compress_type=zipfile.ZIP_DEFLATED)
            manifest_rows.append(f"{ap}\t{len(data)}\t{sha256_bytes(data)}\t{'' if data == src else sha256_bytes(src)}")
        zf.writestr(zipfile.ZipInfo("README.txt", stamp), AP.NOTES.encode(), compress_type=zipfile.ZIP_DEFLATED)
        zf.writestr(
            zipfile.ZipInfo("CONTENTS.tsv", stamp),
            ("\n".join(manifest_rows) + "\n").encode(),
            compress_type=zipfile.ZIP_DEFLATED,
        )

    with zipfile.ZipFile(zip_path) as zf:
        bad = zf.testzip()
        assert bad is None, f"Corrupt member in {zip_path}: {bad}"
        names = zf.namelist()
        rows = list(csv.DictReader(io.StringIO(zf.read("CONTENTS.tsv").decode()), delimiter="\t"))
        assert len(names) == len(rows) + 2 == len(set(names))
        assert set(names) == {"CONTENTS.tsv", "README.txt", *(r["archive_path"] for r in rows)}
        by_path = {AP.archive_path(r): r for r in SUPPORT_RECORDS}
        left = []
        for row in rows:
            ap = row["archive_path"]
            rel = by_path[ap]
            data = zf.read(ap)
            src = (REPO_ROOT / rel).read_bytes()
            assert data == AP.archived_bytes(rel)
            assert int(row["bytes"]) == len(data)
            assert row["sha256"] == sha256_bytes(data)
            assert row["source_sha256"] == ("" if data == src else sha256_bytes(src))
            if rel in AP.pinned():
                assert data == src, f"pinned record changed in the archive: {rel}"
            if AP.LEFTOVER.search(data):
                left.append(ap)
        assert all(by_path[ap] in AP.pinned() for ap in left), f"machine paths left in unpinned files: {left}"
    changed = sum(1 for r in rows if r["source_sha256"])
    print(f"Supporting records: {len(rows)} files ({changed} with machine paths or names replaced); "
          f"machine paths left only in pinned files: {left}")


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
        *(f"Fig{i}.svg" for i in range(1, 7)),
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
    refresh_records()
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
