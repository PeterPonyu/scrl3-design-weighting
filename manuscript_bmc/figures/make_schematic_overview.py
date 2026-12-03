#!/usr/bin/env python3
"""Generate companion vector schematic (SVG + single-file HTML) for scRL3 design-weighted graph absorption."""

from __future__ import annotations

import html
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent

SVG_CONTENT = """<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1100 580" width="1100" height="580" font-family="Arial, Liberation Sans, Helvetica, sans-serif">
  <defs>
    <marker id="arr-navy" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
      <path d="M 0 1.5 L 9 5 L 0 8.5 z" fill="#334155"/>
    </marker>
    <marker id="arr-blue" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
      <path d="M 0 1.5 L 9 5 L 0 8.5 z" fill="#2C7BB6"/>
    </marker>
    <marker id="arr-teal" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
      <path d="M 0 1.5 L 9 5 L 0 8.5 z" fill="#2D8659"/>
    </marker>
  </defs>

  <rect x="0" y="0" width="1100" height="580" fill="#FFFFFF"/>

  <!-- ================= PANEL A: Controlled thinning & twin design ================= -->
  <g id="panel-a">
    <text x="16" y="25" font-size="16" font-weight="700" fill="#0F172A">a</text>
    <text x="34" y="25" font-size="13" font-weight="700" fill="#163A52">Controlled terminal thinning (f = 0.2) and uniform twin floor</text>
    <rect x="16" y="34" width="522" height="236" rx="8" fill="#F8FAFC" stroke="#CBD5E1" stroke-width="1.2"/>

    <!-- Box 1: Full snapshot -->
    <rect x="28" y="48" width="152" height="150" rx="6" fill="#FFFFFF" stroke="#94A3B8"/>
    <text x="104" y="64" font-size="9.8" font-weight="700" fill="#163A52" text-anchor="middle">Full snapshot</text>
    <circle cx="52" cy="116" r="4" fill="#334155"/><circle cx="62" cy="126" r="4" fill="#334155"/><circle cx="58" cy="106" r="4" fill="#334155"/>
    <text x="58" y="144" font-size="8.2" fill="#475569" text-anchor="middle">Scored</text>
    <text x="58" y="154" font-size="8.2" fill="#475569" text-anchor="middle">early cells</text>
    <g fill="#7C3AED"><circle cx="136" cy="84" r="4.5"/><circle cx="148" cy="78" r="4.5"/><circle cx="158" cy="88" r="4.5"/><circle cx="144" cy="94" r="4.5"/><circle cx="156" cy="100" r="4.5"/></g>
    <text x="147" y="114" font-size="8.2" font-weight="700" fill="#6D28D9" text-anchor="middle">End E1 (100%)</text>
    <g fill="#2D8659"><circle cx="136" cy="154" r="4.5"/><circle cx="148" cy="148" r="4.5"/><circle cx="158" cy="158" r="4.5"/><circle cx="145" cy="166" r="4.5"/></g>
    <text x="147" y="182" font-size="8.2" font-weight="700" fill="#166534" text-anchor="middle">End E2 (100%)</text>

    <line x1="180" y1="123" x2="196" y2="123" stroke="#334155" stroke-width="1.5" marker-end="url(#arr-navy)"/>

    <!-- Box 2: Design A thinned -->
    <rect x="200" y="48" width="156" height="150" rx="6" fill="#FDF2F2" stroke="#C84B55" stroke-width="1.1"/>
    <text x="278" y="64" font-size="9.8" font-weight="700" fill="#991B1B" text-anchor="middle">Design A thinned (GA)</text>
    <circle cx="222" cy="116" r="4" fill="#334155"/><circle cx="232" cy="126" r="4" fill="#334155"/><circle cx="228" cy="106" r="4" fill="#334155"/>
    <circle cx="312" cy="84" r="4.5" fill="#7C3AED"/>
    <g fill="none" stroke="#94A3B8" stroke-dasharray="2 1.5"><circle cx="324" cy="78" r="4.5"/><circle cx="334" cy="88" r="4.5"/><circle cx="320" cy="94" r="4.5"/><circle cx="332" cy="100" r="4.5"/></g>
    <text x="318" y="114" font-size="8.2" font-weight="700" fill="#991B1B" text-anchor="middle">E1 kept f = 0.2</text>
    <g fill="#2D8659"><circle cx="310" cy="154" r="4.5"/><circle cx="322" cy="148" r="4.5"/><circle cx="332" cy="158" r="4.5"/><circle cx="319" cy="166" r="4.5"/></g>
    <text x="278" y="185" font-size="8.2" fill="#991B1B" text-anchor="middle">Large shift C(GA) vs full graph</text>

    <line x1="356" y1="123" x2="372" y2="123" stroke="#2C7BB6" stroke-width="1.5" marker-end="url(#arr-blue)"/>

    <!-- Box 3: Weighted GA-w -->
    <rect x="376" y="48" width="150" height="150" rx="6" fill="#EEF5FA" stroke="#2C7BB6" stroke-width="1.1"/>
    <text x="451" y="64" font-size="9.8" font-weight="700" fill="#163A52" text-anchor="middle">Weighted (GA-w)</text>
    <circle cx="398" cy="116" r="4" fill="#334155"/><circle cx="408" cy="126" r="4" fill="#334155"/><circle cx="404" cy="106" r="4" fill="#334155"/>
    <circle cx="486" cy="88" r="8.5" fill="#7C3AED" stroke="#163A52" stroke-width="1.4"/>
    <text x="486" y="91" font-size="8.5" font-weight="700" fill="#FFFFFF" text-anchor="middle">5×</text>
    <text x="484" y="112" font-size="8.2" font-weight="700" fill="#1E40AF" text-anchor="middle">Weight m = 1/f</text>
    <g fill="#2D8659"><circle cx="476" cy="154" r="4.5"/><circle cx="488" cy="148" r="4.5"/><circle cx="498" cy="158" r="4.5"/><circle cx="485" cy="166" r="4.5"/></g>
    <text x="451" y="185" font-size="8.2" fill="#163A52" text-anchor="middle">Other cells keep weight 1</text>

    <!-- Bottom bar: MSE split -->
    <rect x="28" y="206" width="498" height="54" rx="5" fill="#FFFFFF" stroke="#64748B"/>
    <text x="277" y="222" font-size="9.0" font-weight="700" fill="#163A52" text-anchor="middle">Six longitudinal cohorts (39 fates, 6 draws each) + 1 transplant cohort · Uniform twin sets sampling floor</text>
    <text x="277" y="236" font-size="8.4" fill="#334155" text-anchor="middle">MSE = C (squared shift) + N (draw variance)   ·   e_S = [C(GA-w) − C(twin)] / [C(GA) − C(twin)]</text>
    <text x="277" y="250" font-size="8.4" fill="#334155" text-anchor="middle">Added noise per unit shift removed:  q = [N(GA-w) − N(GA)] / [C(GA) − C(GA-w)]  (q &lt; 1 lowers MSE)</text>
  </g>

  <!-- Arrow A -> B -->
  <line x1="538" y1="152" x2="556" y2="152" stroke="#334155" stroke-width="1.7" marker-end="url(#arr-navy)"/>

  <!-- ================= PANEL B: Three entry points of weight m_j ================= -->
  <g id="panel-b">
    <text x="562" y="25" font-size="16" font-weight="700" fill="#0F172A">b</text>
    <text x="580" y="25" font-size="13" font-weight="700" fill="#163A52">Where inverse-probability weights m = 1/f enter the pipeline</text>
    <rect x="562" y="34" width="522" height="236" rx="8" fill="#F8FAFC" stroke="#CBD5E1" stroke-width="1.2"/>

    <!-- Step (i) -->
    <rect x="576" y="48" width="154" height="128" rx="6" fill="#FFFFFF" stroke="#2C7BB6" stroke-width="1.1"/>
    <text x="653" y="65" font-size="10" font-weight="700" fill="#163A52" text-anchor="middle">(i) Principal components</text>
    <text x="653" y="84" font-size="8.8" fill="#334155" text-anchor="middle">Weighted covariance</text>
    <text x="653" y="97" font-size="8.8" fill="#334155" text-anchor="middle">(or m-fold replication)</text>
    <text x="653" y="114" font-size="8.5" fill="#64748B" text-anchor="middle">50 leading PCs read at</text>
    <text x="653" y="126" font-size="8.5" fill="#64748B" text-anchor="middle">one copy per cell</text>
    <rect x="588" y="142" width="130" height="24" rx="4" fill="#FDF2F2" stroke="#FCA5A5"/>
    <text x="653" y="157" font-size="8.4" font-weight="700" fill="#991B1B" text-anchor="middle">Alone: e_S = 1.047 (no fix)</text>

    <line x1="730" y1="112" x2="744" y2="112" stroke="#2C7BB6" stroke-width="1.5" marker-end="url(#arr-blue)"/>

    <!-- Step (ii) -->
    <rect x="748" y="48" width="154" height="128" rx="6" fill="#FFFFFF" stroke="#2C7BB6" stroke-width="1.1"/>
    <text x="825" y="65" font-size="10" font-weight="700" fill="#163A52" text-anchor="middle">(ii) Neighbour lists</text>
    <text x="825" y="84" font-size="8.8" fill="#334155" text-anchor="middle">Exact Euclidean kNN,</text>
    <text x="825" y="97" font-size="8.8" fill="#334155" text-anchor="middle">cut when Σ m ≥ k − 1</text>
    <text x="825" y="114" font-size="8.5" fill="#64748B" text-anchor="middle">(k = 15, joined either way;</text>
    <text x="825" y="126" font-size="8.5" fill="#64748B" text-anchor="middle">single-thread reproducible)</text>
    <rect x="760" y="142" width="130" height="24" rx="4" fill="#FDF2F2" stroke="#FCA5A5"/>
    <text x="825" y="157" font-size="8.4" font-weight="700" fill="#991B1B" text-anchor="middle">Alone: e_S = 1.763 (worse)</text>

    <line x1="902" y1="112" x2="916" y2="112" stroke="#2D8659" stroke-width="1.5" marker-end="url(#arr-teal)"/>

    <!-- Step (iii) -->
    <rect x="920" y="48" width="152" height="128" rx="6" fill="#F0F7F4" stroke="#2D8659" stroke-width="1.4"/>
    <text x="996" y="65" font-size="10" font-weight="700" fill="#166534" text-anchor="middle">(iii) Weighted walk ★</text>
    <text x="996" y="84" font-size="8.8" font-weight="700" fill="#163A52" text-anchor="middle">W_ij = A_ij · m_j</text>
    <text x="996" y="99" font-size="8.8" fill="#334155" text-anchor="middle">(I − Q) h_l = R_l</text>
    <text x="996" y="116" font-size="8.5" fill="#166534" text-anchor="middle">Essential step: transfers</text>
    <text x="996" y="128" font-size="8.5" fill="#166534" text-anchor="middle">also to CellRank 2 kernels</text>
    <rect x="932" y="142" width="128" height="24" rx="4" fill="#DCFCE7" stroke="#2D8659"/>
    <text x="996" y="157" font-size="8.4" font-weight="700" fill="#166534" text-anchor="middle">Walk alone: e_S = 0.184</text>

    <!-- Bottom bar: All three vs GA-out -->
    <rect x="576" y="186" width="496" height="72" rx="6" fill="#FFFFFF" stroke="#64748B"/>
    <text x="588" y="204" font-size="9.5" font-weight="700" fill="#166534">All three stages combined (GA-w): e_S = 0.041 (exact, 6 cohorts) · 0.018 (locked, 5 cohorts)</text>
    <text x="588" y="222" font-size="8.8" fill="#334155">• CellRank 2 connectivity (e_S = 0.044) &amp; pseudotime (0.111) kernels also recover shift; TMD leaves e_S = 0.238</text>
    <text x="588" y="240" font-size="8.8" fill="#991B1B" font-weight="700">• Rescaling output probabilities alone (GA-out) overshoots severely: e_S = 3.17 (UL 5.81)</text>
  </g>

  <!-- Downward connectors (placed cleanly right of titles) -->
  <line x1="518" y1="270" x2="518" y2="311" stroke="#334155" stroke-width="1.6" marker-end="url(#arr-navy)"/>
  <line x1="1042" y1="270" x2="1042" y2="311" stroke="#334155" stroke-width="1.6" marker-end="url(#arr-navy)"/>

  <!-- ================= PANEL C: Protocol-locked vs exact validation ================= -->
  <g id="panel-c">
    <text x="16" y="304" font-size="16" font-weight="700" fill="#0F172A">c</text>
    <text x="34" y="304" font-size="13" font-weight="700" fill="#163A52">Joint protocol rules: graph recovery holds, clonal skill stays open</text>
    <rect x="16" y="314" width="600" height="252" rx="8" fill="#F8FAFC" stroke="#CBD5E1" stroke-width="1.2"/>

    <!-- Rule S -->
    <rect x="28" y="328" width="184" height="224" rx="6" fill="#F0F7F4" stroke="#2D8659" stroke-width="1.2"/>
    <rect x="28" y="328" width="184" height="26" rx="6" fill="#2D8659"/>
    <rect x="28" y="344" width="184" height="10" fill="#2D8659"/>
    <text x="120" y="345" font-size="9.8" font-weight="700" fill="#FFFFFF" text-anchor="middle">Rule S · Shift left (PASS)</text>
    <text x="120" y="372" font-size="17" font-weight="700" fill="#166534" text-anchor="middle">1.8% / 4.1%</text>
    <text x="120" y="386" font-size="8.5" fill="#166534" text-anchor="middle">Locked (5) / Exact (6)</text>
    <line x1="40" y1="396" x2="200" y2="396" stroke="#BBF7D0"/>
    <g font-size="8.6" fill="#334155">
      <text x="38" y="413">• Margin: mean ≤ 25%,</text>
      <text x="45" y="425">one-sided 95% UL &lt; 50%</text>
      <text x="38" y="443">• Locked UL: 4.3% (study 6.1%)</text>
      <text x="38" y="457">• Exact UL: 9.0% (5-coh: 4.6%)</text>
      <text x="38" y="475" font-weight="700" fill="#166534">Robust across E2–E5, E11, E13:</text>
      <text x="38" y="490">• 0.5–1.5× weight errors</text>
      <text x="38" y="504">• 80–90% sort purity</text>
      <text x="38" y="518">• Re-selected HVGs (2.3%)</text>
      <text x="38" y="532">• Gate-cut maturing states</text>
    </g>

    <!-- Rule P -->
    <rect x="224" y="328" width="184" height="224" rx="6" fill="#EEF5FA" stroke="#2C7BB6" stroke-width="1.2"/>
    <rect x="224" y="328" width="184" height="26" rx="6" fill="#2C7BB6"/>
    <rect x="224" y="344" width="184" height="10" fill="#2C7BB6"/>
    <text x="316" y="345" font-size="9.8" font-weight="700" fill="#FFFFFF" text-anchor="middle">Rule P · Added noise (PASS)</text>
    <text x="316" y="372" font-size="17" font-weight="700" fill="#1E40AF" text-anchor="middle">13.6% / 15.3%</text>
    <text x="316" y="386" font-size="8.5" fill="#1E40AF" text-anchor="middle">of shift removed (q &lt; 1)</text>
    <line x1="236" y1="396" x2="396" y2="396" stroke="#BFDBFE"/>
    <g font-size="8.6" fill="#334155">
      <text x="234" y="413">• Margin: 95% UL &lt; 100%</text>
      <text x="234" y="429">• Locked UL: 21.0% (study 22.9%)</text>
      <text x="234" y="443">• Exact UL: 22.5% (study 25.8%)</text>
      <text x="234" y="461" font-weight="700" fill="#1E40AF">Variance caveat:</text>
      <text x="234" y="476">• Draw variance rises 3.6–5.4×</text>
      <text x="234" y="490">• One-sample re-thinning</text>
      <text x="241" y="502">diagnostic failed baseline</text>
      <text x="241" y="514">(27/34 vs 30/34; ρ = 0.58)</text>
      <text x="234" y="532">• Progenitor sort hurts (q = 3.13)</text>
    </g>

    <!-- Rule K -->
    <rect x="420" y="328" width="184" height="224" rx="6" fill="#FDF2F2" stroke="#C84B55" stroke-width="1.2"/>
    <rect x="420" y="328" width="184" height="26" rx="6" fill="#C84B55"/>
    <rect x="420" y="344" width="184" height="10" fill="#C84B55"/>
    <text x="512" y="345" font-size="9.8" font-weight="700" fill="#FFFFFF" text-anchor="middle">Rule K · Clonal skill (OPEN)</text>
    <text x="512" y="372" font-size="17" font-weight="700" fill="#991B1B" text-anchor="middle">UL 0.069 &gt; 0.02</text>
    <text x="512" y="386" font-size="8.5" fill="#991B1B" text-anchor="middle">noninferiority not met</text>
    <line x1="432" y1="396" x2="592" y2="396" stroke="#FECACA"/>
    <g font-size="8.6" fill="#334155">
      <text x="430" y="413">• Locked mean: −0.090 (gain)</text>
      <text x="437" y="425">UL: 0.069 (3 studies: 0.180)</text>
      <text x="430" y="441">• Exact mean: −0.076</text>
      <text x="437" y="453">UL: 0.051 (4 studies: 0.096)</text>
      <text x="430" y="471" font-weight="700" fill="#991B1B">Mechanism (Fig. 5a):</text>
      <text x="430" y="486">• iEP: +0.371 gain (fixes bias)</text>
      <text x="430" y="500">• Cord blood: −0.069 loss</text>
      <text x="437" y="512">(restores unthinned bias)</text>
      <text x="430" y="532">• Cohort SD = 0.167 (vs 0.02 plan)</text>
    </g>
  </g>

  <!-- Arrow C -> D -->
  <line x1="616" y1="440" x2="634" y2="440" stroke="#334155" stroke-width="1.7" marker-end="url(#arr-navy)"/>

  <!-- ================= PANEL D: Next physical-sort experiment ================= -->
  <g id="panel-d">
    <text x="640" y="304" font-size="16" font-weight="700" fill="#0F172A">d</text>
    <text x="658" y="304" font-size="13" font-weight="700" fill="#163A52">Requirements for a prospective physical-sort validation</text>
    <rect x="640" y="314" width="444" height="252" rx="8" fill="#FEF9EC" stroke="#D97706" stroke-width="1.2"/>

    <rect x="654" y="328" width="416" height="66" rx="6" fill="#FFFFFF" stroke="#2C7BB6" stroke-width="1.1"/>
    <text x="666" y="345" font-size="10" font-weight="700" fill="#163A52">1 · Two independent biological references per specimen</text>
    <text x="666" y="361" font-size="8.8" fill="#334155">• Independently profiled unsorted aliquot → supplies unthinned graph target</text>
    <text x="666" y="376" font-size="8.8" fill="#334155">• Separate lineage readout → scores clonal accuracy without circular reweighting</text>
    <text x="666" y="389" font-size="8.4" fill="#64748B">  Predict on common progenitors or a projection fixed before scoring.</text>

    <rect x="654" y="402" width="416" height="58" rx="6" fill="#FFFFFF" stroke="#2D8659" stroke-width="1.1"/>
    <text x="666" y="419" font-size="10" font-weight="700" fill="#166534">2 · Per-gate FACS inclusion fractions &amp; per-cell sort labels</text>
    <text x="666" y="435" font-size="8.8" fill="#334155">• Record exact retention fraction f for every sorted gate (positive on every state)</text>
    <text x="666" y="450" font-size="8.8" fill="#334155">• Per-cell sort records recover gates cutting maturing states (e_S 0.028 vs 0.155)</text>

    <rect x="654" y="468" width="416" height="84" rx="6" fill="#FFFFFF" stroke="#C84B55" stroke-width="1.1"/>
    <text x="666" y="485" font-size="10" font-weight="700" fill="#991B1B">3 · Specimen-level sample size for clonal noninferiority (Rule K)</text>
    <text x="666" y="500" font-size="8.6" fill="#334155">Joint target: observed mean loss ≤ 0.01 and one-sided 95% UL &lt; 0.02 (true mean 0)</text>
    <g font-size="8.6" font-weight="700" text-anchor="middle">
      <rect x="666" y="510" width="124" height="32" rx="4" fill="#F0F7F4" stroke="#2D8659"/>
      <text x="728" y="524" fill="#166534">SD = 0.020</text>
      <text x="728" y="536" fill="#334155" font-weight="400">n = 8 (80%) / 11 (90%)</text>

      <rect x="798" y="510" width="128" height="32" rx="4" fill="#FEF9EC" stroke="#D97706"/>
      <text x="862" y="524" fill="#92400E">SD = 0.050</text>
      <text x="862" y="536" fill="#334155" font-weight="400">n = 41 (80%) / 56 (90%)</text>

      <rect x="934" y="510" width="124" height="32" rx="4" fill="#FDF2F2" stroke="#C84B55"/>
      <text x="996" y="524" fill="#991B1B">Cohort SD = 0.167</text>
      <text x="996" y="536" fill="#334155" font-weight="400">n = 433 / 599 specimens</text>
    </g>
  </g>
</svg>
"""


def write_single_file_html(svg_text: str, out_html: Path) -> None:
    title = "Overview Schematic — scRL3 Design-Weighted Graph Absorption"
    caption = (
        "Companion overview schematic for scRL3 (BMC Bioinformatics). "
        "(a) Controlled random thinning of one terminal population (f = 0.2) versus its uniform twin and inverse-probability "
        "weighting (m = 1/f). (b) The three entry points of weights into PCA, weight-cut neighbour lists, and the transition "
        "walk; weighting the walk is essential while output rescaling overshoots (e_S = 3.17). (c) Protocol-locked and "
        "exact-neighbour outcomes across Rules S, P, and K. (d) Measurement requirements and specimen sample-size grid for a "
        "prospective physical-sort noninferiority study."
    )
    doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>{html.escape(title)}</title>
<style>
  body {{ margin: 0; padding: 24px; background: #F1F5F9; font-family: Arial, Helvetica, sans-serif; color: #0F172A; }}
  .card {{ max-width: 1160px; margin: 0 auto; background: #FFFFFF; border: 1px solid #CBD5E1; border-radius: 10px; padding: 20px 24px 22px; box-shadow: 0 2px 10px rgba(15,23,42,0.06); }}
  .bar {{ display: flex; justify-content: space-between; align-items: center; margin-bottom: 12px; gap: 12px; flex-wrap: wrap; }}
  .title {{ font-size: 16px; font-weight: 700; color: #163A52; }}
  .btn {{ background: #163A52; color: #FFFFFF; border: none; border-radius: 6px; padding: 7px 14px; font-size: 13px; cursor: pointer; }}
  .btn:hover {{ background: #2C5E8A; }}
  .stage {{ width: 100%; overflow-x: auto; border: 1px solid #E2E8F0; border-radius: 6px; background: #FFFFFF; }}
  .stage svg {{ display: block; width: 100%; height: auto; }}
  .caption {{ margin-top: 14px; font-size: 13px; line-height: 1.5; color: #334155; }}
</style>
</head>
<body>
<div class="card">
  <div class="bar">
    <div class="title">{html.escape(title)}</div>
    <button class="btn" id="dlBtn">Download Vector SVG</button>
  </div>
  <div class="stage" id="svgStage">
{svg_text}
  </div>
  <p class="caption">{html.escape(caption)}</p>
</div>
<script>
document.getElementById('dlBtn').addEventListener('click', function () {{
  const svg = document.querySelector('#svgStage svg');
  const blob = new Blob([svg.outerHTML], {{ type: 'image/svg+xml;charset=utf-8' }});
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = 'Fig1_schematic_overview.svg';
  a.click();
  URL.revokeObjectURL(a.href);
}});
</script>
</body>
</html>
"""
    out_html.write_text(doc, encoding="utf-8")


def main() -> None:
    svg_path = HERE / "Fig1_schematic_overview.svg"
    html_path = HERE / "Fig1_schematic_overview.html"
    pdf_path = HERE / "Fig1_schematic_overview.pdf"

    svg_path.write_text(SVG_CONTENT, encoding="utf-8")
    write_single_file_html(SVG_CONTENT, html_path)
    subprocess.run(
        ["inkscape", str(svg_path), "--export-type=pdf", f"--export-filename={pdf_path}"],
        check=True,
    )
    print(f"Generated {svg_path.name} ({svg_path.stat().st_size} B), {html_path.name} ({html_path.stat().st_size} B), {pdf_path.name} ({pdf_path.stat().st_size} B)")


if __name__ == "__main__":
    main()
