#!/usr/bin/env python3
"""Generate the LaTeX body of scRL3 Additional file 1 from ADDITIONAL_FILE_1.md.

The Markdown holds an intro paragraph, figure directives (![Figure Sn](figures/FigSn.pdf)) each followed by a caption
paragraph (**Figure Sn. Title.** text) and an optional note, '## ' sections, and tables whose caption paragraph
(**Table Sn. Title.** text) sits just above them. Figures become floats at their printed size, with the note set
under the caption; tables become unbreakable blocks (caption above a tabularx), so the figures can float to page tops.
"""

from pathlib import Path
import re

HERE = Path(__file__).resolve().parent
MANUSCRIPT_DIR = HERE.parent
SRC_MD = MANUSCRIPT_DIR / "ADDITIONAL_FILE_1.md"
OUT_TEX = HERE / "generated" / "addfile_body.tex"

SUPERSCRIPT = str.maketrans("⁻⁰¹²³⁴⁵⁶⁷⁸⁹", "-0123456789")
# Longer strings first: each is replaced once and protected from later escaping.
MATH_REPLACEMENTS = [
    ("q̂", r"$\hat{q}$"),
    ("m_j / Σ_i m_i", r"$m_j / \sum_i m_i$"),
    ("τ_a = τ_b = 1", r"$\tau_a = \tau_b = 1$"),
    ("g^dt m", r"$g^{\mathrm{d}t}\, m$"),
    ("1.5 × 10⁻⁴", r"$1.5 \times 10^{-4}$"),
    ("8.5×10⁻⁷", r"$8.5 \times 10^{-7}$"),
    ("10⁻⁸", r"$10^{-8}$"),
    ("10⁻⁹", r"$10^{-9}$"),
    ("10⁻³", r"$10^{-3}$"),
    ("m_j", r"$m_j$"),
    ("ε0", r"$\varepsilon_0$"),
    ("λ1", r"$\lambda_1$"),
    ("λ2", r"$\lambda_2$"),
    ("ε", r"$\varepsilon$"),
    ("λ", r"$\lambda$"),
    ("τ", r"$\tau$"),
    ("α", r"$\alpha$"),
    ("e_S", r"$e_S$"),
    ("ρ", r"$\rho$"),
]

FIG_RE = re.compile(r"^!\[Figure S(\d+)\]\((?:figures/)?(FigS\d+)\.pdf\)$")
FIG_CAP_RE = re.compile(r"^\*\*Figure S(\d+)\. (.+?)\*\* (.*)$")
TAB_CAP_RE = re.compile(r"^\*\*Table S(\d+)\. (.+?)\*\* (.*)$")

# Column specifications of Tables S1-S4 (text width 182 mm).
TABLE_SPECS = {
    1: r">{\raggedright\arraybackslash}p{2.35cm}>{\raggedright\arraybackslash}p{4.3cm}"
       r">{\raggedright\arraybackslash}X>{\raggedright\arraybackslash}p{4.1cm}",
    2: r">{\raggedright\arraybackslash}p{2.05cm}>{\raggedright\arraybackslash}p{1.75cm}"
       r">{\raggedright\arraybackslash}X>{\raggedright\arraybackslash}p{4.4cm}",
    3: r">{\raggedright\arraybackslash}X>{\raggedright\arraybackslash}p{6.35cm}"
       r">{\raggedright\arraybackslash}p{2.55cm}>{\raggedright\arraybackslash}p{2.35cm}",
    4: r">{\raggedright\arraybackslash}p{1.35cm}>{\raggedright\arraybackslash}p{2.9cm}"
       r">{\raggedright\arraybackslash}X>{\raggedright\arraybackslash}p{2.6cm}",
}


def _escape_code(inner: str) -> str:
    if re.fullmatch(r"[0-9a-f]{40,64}", inner):
        return r"{\footnotesize\ttfamily\seqsplit{" + inner + "}}"
    if " " not in inner and re.search(r"[/_.\-]", inner) and len(inner) >= 12:
        return r"\nolinkurl{" + inner.replace("%", r"\%").replace("#", r"\#") + "}"
    esc = (
        inner.replace("\\", r"\textbackslash{}")
        .replace("_", r"\_")
        .replace("%", r"\%")
        .replace("&", r"\&")
        .replace("#", r"\#")
        .replace("$", r"\$")
        .replace("{", r"\{")
        .replace("}", r"\}")
        .replace("~", r"\textasciitilde{}")
        .replace("^", r"\textasciicircum{}")
        .replace("<", r"\textless{}")
        .replace(">", r"\textgreater{}")
        .replace("--", r"-{}-")
    )
    return r"\texttt{" + esc + "}"


def tex_escape(text: str) -> str:
    """Convert Markdown text with inline code, bold and symbols to safe LaTeX."""
    text = re.sub(r'"([^"\n]+)"', "\x01LQ\x01\\1\x01RQ\x01", text)
    out = []
    for part in re.split(r"(`[^`]+`)", text):
        if part.startswith("`") and part.endswith("`") and len(part) > 1:
            out.append(_escape_code(part[1:-1]))
            continue
        seg_out = []
        for seg in re.split(r"(\*\*[^*]+\*\*)", part):
            is_bold = seg.startswith("**") and seg.endswith("**") and len(seg) > 4
            s = seg[2:-2] if is_bold else seg
            protected: list[str] = []

            def stash(val: str) -> str:
                protected.append(val)
                return f"\x00P{len(protected) - 1}\x00"

            for src, rep in MATH_REPLACEMENTS:
                if src in s:
                    s = s.replace(src, stash(rep))
            # Any other "a × 10ⁿ" with a superscript exponent (values written by the builder from the records).
            s = re.sub(r"(\d+(?:\.\d+)?) × 10([⁻⁰¹²³⁴⁵⁶⁷⁸⁹]+)",
                       lambda m: stash(rf"${m.group(1)} \times 10^{{{m.group(2).translate(SUPERSCRIPT)}}}$"), s)
            for a, b in (("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"), ("$", r"\$"), ("#", r"\#"),
                         ("_", r"\_"), ("{", r"\{"), ("}", r"\}"), ("~", r"\textasciitilde{}"),
                         ("^", r"\textasciicircum{}"), ("§", r"\S{}"), ("—", "---"), ("–", "--"), ("’", "'"),
                         ("‘", "`"), ("“", "``"), ("”", "''"), ("→", r"$\to$"), ("×", r"$\times$"), ("≥", r"$\ge$"),
                         ("≤", r"$\le$"), ("−", r"$-$"), ("Σ", r"$\Sigma$")):
                s = s.replace(a, b)
            s = re.sub(r"(?<![A-Za-z0-9\\-])-(\d)", r"$-$\1", s)
            # Single-letter symbols (q, K, C, f, k, m, n, j and the t of a t interval) in math italic, as in the article.
            s = re.sub(r"(?<!rule )(?<!rules )(?<![\w\\$])([qKCfkmnjt])(?![\w$])", r"$\1$", s)
            for idx, val in enumerate(protected):
                s = s.replace(f"\x00P{idx}\x00", val)
            seg_out.append(r"\textbf{" + s + "}" if is_bold else s)
        out.append("".join(seg_out))
    return "".join(out).replace("\x01LQ\x01", "``").replace("\x01RQ\x01", "''")


def paragraph(lines: list[str], i: int) -> tuple[str, int]:
    """Join the lines of one paragraph starting at i; return it and the index after it."""
    para = []
    while i < len(lines) and lines[i].strip() and not lines[i].startswith(("#", "|", "![")):
        para.append(lines[i].strip())
        i += 1
    return " ".join(para), i


def skip_blank(lines: list[str], i: int) -> int:
    while i < len(lines) and not lines[i].strip():
        i += 1
    return i


def emit_figure(n: int, stem: str, cap: str, note: str | None) -> list[str]:
    m = FIG_CAP_RE.match(cap)
    assert m and int(m.group(1)) == n, f"Figure S{n} needs a caption paragraph '**Figure S{n}. Title.** text'"
    out = [r"\begin{figure}[tbp]", r"\centering", rf"\includegraphics{{{stem}.pdf}}",
           rf"\caption{{\textbf{{{tex_escape(m.group(2))}}} {tex_escape(m.group(3))}}}\label{{fig:S{n}}}"]
    if note:
        out += [r"\par\vspace{2pt}", r"\begin{minipage}{\textwidth}\small " + tex_escape(note) + r"\end{minipage}"]
    out += [r"\end{figure}", ""]
    return out


def emit_table(n: int, cap: str, rows: list[list[str]]) -> list[str]:
    """An unbreakable block: caption above a tabularx, so the floats can still sit at the top of each page."""
    m = TAB_CAP_RE.match(cap)
    assert m and int(m.group(1)) == n
    headers, body = rows[0], rows[2:]
    out = [r"\par\noindent\begin{minipage}{\textwidth}", r"\captionof{table}{\textbf{" + tex_escape(m.group(2)) + "} "
           + tex_escape(m.group(3)) + "}" + rf"\label{{tab:S{n}}}", r"\vspace{-2pt}", r"\footnotesize",
           r"\setlength{\tabcolsep}{3.5pt}", rf"\begin{{tabularx}}{{\textwidth}}{{{TABLE_SPECS[n]}}}", r"\toprule",
           " & ".join(r"\textbf{" + tex_escape(h) + "}" for h in headers) + r" \\", r"\midrule"]
    for r in body:
        assert len(r) == len(headers), (n, r)
        out.append(" & ".join(tex_escape(c) for c in r) + r" \\")
    out += [r"\bottomrule", r"\end{tabularx}", r"\end{minipage}", r"\par\medskip", ""]
    return out


def main():
    lines = SRC_MD.read_text(encoding="utf-8").splitlines()
    assert lines[0].strip() == "# Additional file 1"
    intro: list[str] = []
    figs: list[str] = []
    text: list[str] = []
    seen_fig, seen_tab = [], []
    i = 1
    while i < len(lines):
        raw = lines[i].rstrip()
        if not raw.strip():
            i += 1
            continue
        m = FIG_RE.match(raw.strip())
        if m:
            n = int(m.group(1))
            i = skip_blank(lines, i + 1)
            cap, i = paragraph(lines, i)
            j = skip_blank(lines, i)
            note = None
            if j < len(lines) and lines[j].strip() and not lines[j].startswith(("#", "|", "![", "**Table", "**Figure")):
                note, i = paragraph(lines, j)
            figs += emit_figure(n, m.group(2), cap, note)
            seen_fig.append(n)
            continue
        if raw.startswith("## "):
            title = raw[3:].strip()
            if title == "Supplementary figures":
                i += 1
                continue
            esc = tex_escape(title)
            text += [rf"\section*{{{esc}}}", rf"\addcontentsline{{toc}}{{section}}{{{esc}}}", ""]
            i += 1
            continue
        if TAB_CAP_RE.match(raw.strip()):
            cap, i = paragraph(lines, i)
            i = skip_blank(lines, i)
            rows = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                rows.append([c.strip() for c in lines[i].strip().strip("|").split("|")])
                i += 1
            assert len(rows) >= 3 and set("".join(rows[1])) <= set("-:"), f"table after '{cap[:40]}' is malformed"
            n = int(TAB_CAP_RE.match(cap).group(1))
            text += emit_table(n, cap, rows)
            seen_tab.append(n)
            continue
        assert not raw.startswith(("|", "#")), f"unexpected line {i + 1}: {raw[:60]}"
        para, i = paragraph(lines, i)
        if seen_fig:
            # A paragraph after the tables is kept on one page, so that no figure splits a sentence.
            text.extend([r"\par\noindent\begin{minipage}{\textwidth}" + tex_escape(para) + r"\end{minipage}",
                         r"\par\medskip", ""])
        else:
            intro.extend([tex_escape(para), ""])
    assert seen_fig == list(range(1, len(seen_fig) + 1)), f"figures out of order: {seen_fig}"
    assert seen_tab == list(range(1, len(seen_tab) + 1)), f"tables out of order: {seen_tab}"
    # The figures float; the first one may not sit above the title block on page 1.
    out = [r"\suppressfloats[t]", ""] + intro + figs + text
    OUT_TEX.parent.mkdir(parents=True, exist_ok=True)
    OUT_TEX.write_text("\n".join(out) + "\n", encoding="utf-8")
    print(f"Wrote {OUT_TEX} ({len(seen_fig)} figures, {len(seen_tab)} tables, {len(out)} lines)")


if __name__ == "__main__":
    main()
