# Additional file 1

## Design, deviations, prior exposure and complete result audit

The first sections reproduce the protocol-locked retrospective validation and subsequent analyses. A13–A15 give the paired comparisons, public library counts and study-level uncertainty. A dash or a nonfinite entry denotes an undefined estimate.

### A1. Source records

- Confirmation analysis: `results/protocol/confirmation/analysis.json`; SHA-256 `c0adfc3d8fb9ff64458ccffca742c5656be3e39d3d22ef9d2a71014cd91517f7`.
- Preparation analysis: `results/prep/analysis.json`; SHA-256 `04f3854a3c8a93ee28941a99df09f63cfae1cc4898c3ae1c55e702882111a600`.
- Frozen protocol record: `results/protocol/FIXED.md`; SHA-256 `a1483779bcf21249dbb0ae9b0e4f33400e6c21dccb3c21bbe72066a7f95a6a8e`.
- Preparation protocol: `PREP_PROTOCOL.md`; SHA-256 `96b40f81791531f19f3acdd7da267d7b903feaa782404036998d00ec75b012c4`.
- Paired outcomes, exploratory. `review/2026-12-02-round3/common_outcomes.json`. SHA-256 `b534212fe20a3db3de4c827696aa0428bd7e87adbac3aba90fe73edf990f84d1`.
- IV4 cross-tabulation. `review/2026-12-02-round3/library_concordance.json`. SHA-256 `d8f66f212ea081342bece3635019f4fe05a8103609907ffc9ba0769e3a9bbd3e`.
- Figure values: `manuscript_bmc/figures/provenance.tsv`.

### A2. Protocol-locked retrospective validation by cohort

| Dataset | Counted | Guard C(GA) | Guard C(twin) | Twin/GA | Guard | Shift left e_S [95% CI] | Noise q [95% CI] | Skill loss K [95% CI] |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| In vivo (LARRY) | yes | 0.0081 | 0.0002 | 0.0261 | held | 0.0039 [-0.0543 to 0.0621] | 0.1783 [0.1032 to 0.2534] | -0.0683 [-0.1105 to -0.0261] |
| Cytokine (LARRY) | yes | 0.005 | 0.0001 | 0.0277 | held | 0.0204 [-0.0111 to 0.0519] | 0.1133 [0.0795 to 0.1472] | -0.0147 [-0.0182 to -0.0113] |
| CellTag-multi LSK | yes | 0.0156 | 0.0003 | 0.02 | held | -0.0176 [-0.0555 to 0.0204] | 0.184 [0.136 to 0.2319] | -0.0641 [-0.09 to -0.0383] |
| CellTag-multi iEP | yes | 0.1211 | 2.44e-05 | 0.0002 | held | 0.0339 [0.0173 to 0.0505] | 0.0073 [0.0011 to 0.0135] | -0.3711 [-0.4125 to -0.3297] |
| CREST | no | 0.0095 | 0.0041 | 0.4324 | FAILED | 0.2088 [-0.1333 to 0.551] | 0.5908 [0.0721 to 1.1096] | -0.0231 [-0.0473 to 0.0011] |
| Cord blood | yes | 0.0054 | 8.04e-05 | 0.0148 | held | 0.0492 [-0.0739 to 0.1722] | 0.1949 [-0.0895 to 0.4792] | 0.0686 [0.0343 to 0.103] |
| Transplant (reported beside) | no | 0.0162 | 0.0002 | 0.0142 | held | 0.0806 [0.0474 to 0.1138] | 0.0484 [0.0226 to 0.0742] | -0.0203 [-0.0544 to 0.0138] |

The prespecified aggregate counted 5 datasets: S = 0.018, 0.0427, P = 0.1356, 0.2104, K = -0.0899, 0.0689. The joint protocol claim is **not supported** because rule K is inconclusive.

### A3. Per-dataset and per-fate values for the confirmatory design

For each fate, `e_S` and `q` are reconstructed from the saved C and N estimands. `K` is the mean skill of
GA minus GA-w (positive is a loss). Rule L compares the weighted graph with the twin and with GA on the
same thinning. A zero denominator gives no ratio. Reading q as a noise cost requires positive shift removed. 
In the E7b warning analysis a nonpositive shift removed instead gives an undefined diagnostic.

| Dataset | Fate | Cells | e_S | q | K | Rule L vs twin | Rule L vs GA |
|---|---|---:|---:|---:|---:|---|---|
| In vivo (LARRY) | B | 479 | 0.0049 | 0.2892 | -0.0508 | 0.0852 [0.0015, 0.1689] — not decided | -0.0508 [-0.1326, 0.0309] — not decided |
| In vivo (LARRY) | Baso | 479 | -0.2752 | 1.631 | 0.0963 | 0.0524 [-0.0562, 0.1609] — not decided | 0.0963 [-0.0247, 0.2174] — not decided |
| In vivo (LARRY) | DC | 479 | 0.0657 | 0.3148 | -0.29 | -0.0375 [-0.089, 0.014] — passes | -0.29 [-0.4486, -0.1315] — passes |
| In vivo (LARRY) | Ery | 479 | 0.015 | 0.0522 | -0.4292 | 0.0157 [-0.0549, 0.0862] — not decided | -0.4292 [-0.7344, -0.1241] — passes |
| In vivo (LARRY) | Mono | 479 | -0.0841 | 0.3162 | -0.0378 | -0.0162 [-0.0446, 0.0122] — passes | -0.0378 [-0.0781, 0.0025] — passes |
| In vivo (LARRY) | NK | 479 | -0.0185 | 1.1473 | 0.015 | 0.0102 [-0.0307, 0.051] — not decided | 0.015 [-0.0229, 0.053] — not decided |
| In vivo (LARRY) | Neu | 479 | -0.1013 | 0.4072 | -0.0199 | 0.0325 [-0.0341, 0.0991] — not decided | -0.0199 [-0.0852, 0.0453] — not decided |
| In vivo (LARRY) | T | 479 | -0.0166 | 0.2583 | 0.1701 | 0.0304 [-0.0619, 0.1227] — not decided | 0.1701 [0.0537, 0.2864] — loss shown |
| Cytokine (LARRY) | Ba | 933 | -0.0081 | 0.5033 | 0.0014 | 0.0007 [-0.0054, 0.0069] — passes | 0.0014 [-0.0074, 0.0102] — passes |
| Cytokine (LARRY) | Er | 933 | 0.0302 | 0.1952 | 0.0252 | 0.0053 [-0.0057, 0.0163] — passes | 0.0252 [0.0129, 0.0375] — loss shown |
| Cytokine (LARRY) | Ma | 933 | 0.2884 | 1.3153 | 0.006 | 0.0062 [0.0016, 0.0108] — passes | 0.006 [0.0001, 0.012] — passes |
| Cytokine (LARRY) | Mk | 933 | 0.0919 | 0.1647 | -0.0023 | -0.0013 [-0.0062, 0.0036] — passes | -0.0023 [-0.0087, 0.0042] — passes |
| Cytokine (LARRY) | Mo | 933 | -0.0081 | 0.0466 | -0.1994 | 0.0114 [-0.0099, 0.0327] — not decided | -0.1994 [-0.2331, -0.1657] — passes |
| Cytokine (LARRY) | Neu | 933 | 0.0184 | 0.0423 | 0.0415 | -0.0067 [-0.0144, 0.0009] — passes | 0.0415 [0.0251, 0.058] — loss shown |
| Cytokine (LARRY) | cDC | 933 | 0.3077 | 0.9628 | 0.0014 | 0.0021 [-0.0027, 0.0069] — passes | 0.0014 [-0.0019, 0.0047] — passes |
| Cytokine (LARRY) | pDC1 | 933 | 0.2269 | 0.5496 | 0.0082 | -0.0077 [-0.0156, 0.0002] — passes | 0.0082 [0.0006, 0.0158] — passes |
| CellTag-multi LSK | Baso/Eos | 395 | 0.5444 | 0.6379 | -0.0305 | -0.0034 [-0.0158, 0.0091] — passes | -0.0305 [-0.0467, -0.0143] — passes |
| CellTag-multi LSK | Ccr7_DC | 395 | 1.455 | -1.8738 | -0.0043 | 0.0058 [-0.0068, 0.0184] — passes | -0.0043 [-0.0153, 0.0068] — passes |
| CellTag-multi LSK | Ery/Meg | 395 | -0.0038 | 0.1129 | 0.4116 | -0.0183 [-0.0825, 0.046] — not decided | 0.4116 [0.2656, 0.5576] — loss shown |
| CellTag-multi LSK | Lym | 395 | -0.0296 | 0.4582 | 0.0424 | 0.0255 [-0.0093, 0.0602] — not decided | 0.0424 [-0.0222, 0.107] — not decided |
| CellTag-multi LSK | Mono | 395 | -0.0366 | 0.1231 | -0.9552 | 0.0535 [-0.1028, 0.2098] — not decided | -0.9552 [-1.2568, -0.6535] — passes |
| CellTag-multi LSK | Neutro | 395 | -0.0075 | 0.2342 | 0.0836 | -0.0335 [-0.0777, 0.0107] — passes | 0.0836 [0.0204, 0.1469] — loss shown |
| CellTag-multi LSK | pDC | 395 | 0.5434 | 2.4597 | 0.0033 | 0.0121 [-0.0015, 0.0258] — not decided | 0.0033 [-0.0081, 0.0146] — passes |
| CellTag-multi iEP | reprogramming | 668 | 0.0307 | 0.0057 | -0.5668 | 0.034 [0.0022, 0.0657] — not decided | -0.5668 [-0.7022, -0.4314] — passes |
| CellTag-multi iEP | dead-end | 668 | 0.046 | 0.0132 | -0.1754 | 0.02 [-0.0032, 0.0431] — not decided | -0.1754 [-0.2564, -0.0944] — passes |
| CREST | DA | 900 | 0.7325 | 0.2966 | -0.0569 | -0.0977 [-0.2057, 0.0103] — passes | -0.0569 [-0.1508, 0.0369] — not decided |
| CREST | GABABI | 900 | 0.6548 | -1.327 | -0.0125 | 0.0246 [-0.0657, 0.1148] — not decided | -0.0125 [-0.0944, 0.0695] — not decided |
| CREST | GABABL1 | 900 | 0.3438 | -9.3668 | -0.055 | 0.0135 [-0.1105, 0.1375] — not decided | -0.055 [-0.1161, 0.0061] — passes |
| CREST | GABABL2 | 900 | -0.4406 | -0.0788 | -0.0906 | -0.0184 [-0.073, 0.0361] — not decided | -0.0906 [-0.1352, -0.0461] — passes |
| CREST | GABABL4 | 900 | 0.0762 | 0.2509 | 0.0473 | -0.0456 [-0.0991, 0.0078] — passes | 0.0473 [-0.0521, 0.1467] — not decided |
| CREST | GABAUnk | 900 | 0.3969 | 2.2055 | -0.0304 | -0.0274 [-0.1175, 0.0627] — not decided | -0.0304 [-0.1283, 0.0675] — not decided |
| CREST | GLUAL1 | 900 | 0.6383 | 5.2234 | -0.0026 | -9.23e-05 [-0.0555, 0.0554] — not decided | -0.0026 [-0.0606, 0.0555] — not decided |
| CREST | GLUBM1 | 900 | 0.1119 | 0.1094 | -0.0282 | -0.0384 [-0.0763, -0.0005] — passes | -0.0282 [-0.0858, 0.0293] — not decided |
| CREST | GLUBM2 | 900 | 7.2158 | 1.0325 | 0.0354 | 0.0263 [-0.0404, 0.093] — not decided | 0.0354 [-0.0444, 0.1153] — not decided |
| CREST | GLUFP | 900 | -1.8258 | 0.024 | -0.0825 | -0.0338 [-0.1069, 0.0394] — not decided | -0.0825 [-0.1361, -0.0289] — passes |
| CREST | GLUMHB1 | 900 | -0.0247 | 1.1525 | 0.0222 | 0.0159 [-0.0992, 0.1311] — not decided | 0.0222 [-0.0899, 0.1344] — not decided |
| Cord blood | Mast cell | 81 | 0.052 | 0.1933 | 0.2589 | -0.092 [-0.2387, 0.0546] — not decided | 0.2589 [0.1445, 0.3733] — loss shown |
| Cord blood | Monocyte | 81 | -0.4275 | 0.138 | -0.0591 | 0.0203 [-0.0171, 0.0577] — not decided | -0.0591 [-0.0818, -0.0365] — passes |
| Cord blood | DC | 81 | 0.8816 | 7.3862 | 0.0061 | 0.012 [0.0038, 0.0202] — not decided | 0.0061 [-0.0003, 0.0125] — passes |
| Transplant (reported beside) | Mk | 5998 | 0.0374 | 0.0071 | 0.4966 | -0.2391 [-0.4183, -0.0599] — passes | 0.4966 [0.0997, 0.8935] — loss shown |
| Transplant (reported beside) | Ery | 5998 | 0.0888 | 0.0833 | -0.2748 | 0.1205 [0.0188, 0.2222] — loss shown | -0.2748 [-0.453, -0.0966] — passes |
| Transplant (reported beside) | GM | 5998 | -0.0124 | 0.3239 | -0.2451 | 0.0144 [-0.0718, 0.1007] — not decided | -0.2451 [-0.4219, -0.0683] — passes |
| Transplant (reported beside) | Ba | 5998 | 0.2017 | 0.1413 | -0.0364 | 0.0294 [-0.0088, 0.0676] — not decided | -0.0364 [-0.0725, -0.0003] — passes |
| Transplant (reported beside) | preB | 5998 | 0.8139 | 0.6828 | 0.0265 | 0.0551 [0.002, 0.1082] — not decided | 0.0265 [-0.0033, 0.0563] — not decided |
| Transplant (reported beside) | preDC | 5998 | 0.0113 | 0.1268 | -0.0889 | 0.0165 [-0.0641, 0.0972] — not decided | -0.0889 [-0.189, 0.0112] — passes |

### A4. Confirmation guard failure

CREST is the sole failed guard. Its twin/GA shift ratio is 0.4324, above the prespecified quarter; CREST is therefore excluded from the primary aggregate. In the exact-neighbour
exploratory analysis the guard held, so that rerun is reported only as exploratory and does not change the frozen
confirmation.

### A5. Analyses performed after the confirmation (exploratory)

| Analysis | Family | Counted | S (mean, upper) | P (mean, upper) | K (mean, upper) |
|---|---|---:|---:|---:|---:|
| E1 | GA | 6 | 0.041, 0.0897 | 0.1525, 0.2253 | -0.0759, 0.0513 |
| E1 | CR-CK | 6 | 0.044, 0.083 | 0.1939, 0.3922 | -0.062, 0.0623 |
| E1 | CR-PT | 5 | 0.1108, 0.1699 | 0.1095, 0.1965 | -0.0729, 0.0471 |
| E9_pca | GA | 6 | 1.0474, 1.1275 | 1.3762, 4.4673 | 0.0081, 0.0248 |
| E9_lists | GA | 6 | 1.7628, 2.2969 | -0.0231, -0.0014 | 0.0284, 0.0774 |
| E9_walk | GA | 6 | 0.1843, 0.3319 | 0.1866, 0.367 | -0.0493, 0.0973 |
| E2_0.5 | GA | 6 | 0.1907, 0.2415 | 0.1288, 0.2497 | -0.1313, 0.0565 |
| E3_0.1 | GA | 6 | 0.074, 0.1334 | 0.1932, 0.3541 | -0.1389, 0.0853 |
| E2_0.75 | GA | 6 | 0.1067, 0.164 | 0.1366, 0.2078 | -0.1022, 0.0529 |
| E2_1.25 | GA | 6 | 0.0219, 0.0567 | 0.2554, 0.4556 | -0.0534, 0.0485 |
| E2_1.5 | GA | 6 | 0.068, 0.1469 | 0.2525, 0.4669 | -0.032, 0.0538 |
| E3_0.5 | GA | 6 | 0.0037, 0.0535 | 0.11, 0.1939 | -0.0087, 0.0215 |
| E4_0.9 | GA | 6 | 0.0401, 0.1105 | 0.1607, 0.2759 | -0.0714, 0.0543 |
| E4_0.8 | GA | 6 | 0.0423, 0.1174 | 0.1426, 0.224 | -0.0718, 0.0468 |
| E5_0.25_label | GA | 6 | 0.0973, 0.1634 | 0.1431, 0.2165 | -0.0846, 0.0339 |
| E5_0.25_gate | GA | 6 | 0.0405, 0.0912 | 0.1494, 0.2351 | -0.0747, 0.0526 |
| E5_0.5_label | GA | 6 | 0.1547, 0.2482 | 0.1418, 0.2356 | -0.0864, 0.0366 |
| E5_0.5_gate | GA | 6 | 0.0278, 0.0564 | 0.1938, 0.3852 | -0.0831, 0.0545 |
| E12_walk_pca | GA | 6 | 0.0887, 0.1671 | 0.1362, 0.2538 | -0.0601, 0.0825 |
| E12_walk_lists | GA | 6 | 0.0916, 0.183 | 0.1899, 0.3102 | -0.0665, 0.0649 |
| E12_pca_lists | GA | 6 | 1.8224, 2.3023 | -0.0571, 0.0156 | 0.0356, 0.0935 |
| E13_0.5 | GA | 6 | 0.2467, 0.2911 | 0.0955, 0.1618 | -0.0644, 0.0319 |
| E13_0.75 | GA | 6 | 0.0822, 0.1162 | 0.1129, 0.177 | -0.076, 0.0421 |
| E13_1.0 | GA | 6 | 0.041, 0.0897 | 0.1525, 0.2253 | -0.0759, 0.0513 |
| E13_1.25 | GA | 6 | 0.0324, 0.0956 | 0.2092, 0.3251 | -0.0743, 0.058 |
| E13_1.5 | GA | 6 | 0.0561, 0.1486 | 0.2796, 0.4685 | -0.0682, 0.0685 |
| E15 | TMD | 6 | 0.238, 0.3142 | 0.0815, 0.1694 | -0.0528, 0.0379 |
| E11 | GA | 6 | 0.0231, 0.0587 | 0.1458, 0.2573 | -0.0797, 0.0469 |

### A6. Disjoint-draw diagnostic at the tested threshold

Among 34 paired fates the diagnostic classified 27 correctly and always predicting benefit classified 30 correctly. Six of nine alarms were false. Of five measured adverse fates, three were detected, one was missed and one lacked a prediction. The first draw supplied the prediction, and the other five draws supplied the measured ratio. A ratio of at least one counts as adverse. A dash marks an undefined ratio.

| Cohort | Thinned fate | Measured q | Predicted q | Decision |
|---|---|---:|---:|---|
| In vivo (LARRY) | B | 0.283 | 0.199 | Correct benefit |
| In vivo (LARRY) | Baso | 1.1818 | 1.2563 | Detected harm |
| In vivo (LARRY) | DC | 0.4365 | 0.3863 | Correct benefit |
| In vivo (LARRY) | Ery | 0.0487 | 0.0681 | Correct benefit |
| In vivo (LARRY) | Mono | 0.2933 | 0.9789 | Correct benefit |
| In vivo (LARRY) | NK | 0.6487 | 9.0326 | False alarm |
| In vivo (LARRY) | Neu | 0.4187 | 1.6267 | False alarm |
| In vivo (LARRY) | T | 0.2714 | 0.5081 | Correct benefit |
| Cytokine (LARRY) | Ba | 0.4667 | 0.5618 | Correct benefit |
| Cytokine (LARRY) | Er | 0.218 | 0.1675 | Correct benefit |
| Cytokine (LARRY) | Ma | 1.2226 | 0.5108 | Missed harm |
| Cytokine (LARRY) | Mk | 0.2174 | 0.4307 | Correct benefit |
| Cytokine (LARRY) | Mo | 0.0341 | 0.1338 | Correct benefit |
| Cytokine (LARRY) | Neu | 0.0394 | 0.1818 | Correct benefit |
| Cytokine (LARRY) | cDC | 0.7181 | 10.0319 | False alarm |
| Cytokine (LARRY) | pDC1 | 0.5662 | 1.3044 | False alarm |
| CellTag-multi LSK | Baso/Eos | 0.5217 | 0.5671 | Correct benefit |
| CellTag-multi LSK | Ccr7_DC | 0.7747 | — | Abstained |
| CellTag-multi LSK | Ery/Meg | 0.1147 | 0.2677 | Correct benefit |
| CellTag-multi LSK | Lym | 0.404 | 2.2194 | False alarm |
| CellTag-multi LSK | Mono | 0.1279 | 0.2833 | Correct benefit |
| CellTag-multi LSK | Neutro | 0.2286 | 0.7876 | Correct benefit |
| CellTag-multi LSK | pDC | 1.0472 | 1.5172 | Detected harm |
| CellTag-multi iEP | reprogramming | 0.0051 | 0.0001 | Correct benefit |
| CellTag-multi iEP | dead-end | 0.0045 | 0.0426 | Correct benefit |
| CREST | DA | 0.1594 | 0.3925 | Correct benefit |
| CREST | GABABI | — | 0.3413 | No measured ratio |
| CREST | GABABL1 | 0.758 | 0.1682 | Correct benefit |
| CREST | GABABL2 | 0.2109 | -0.9134 | Correct benefit |
| CREST | GABABL4 | 0.1514 | 0.1637 | Correct benefit |
| CREST | GABAUnk | 1.1924 | 1.9523 | Detected harm |
| CREST | GLUAL1 | 0.0168 | — | Abstained |
| CREST | GLUBM1 | 0.0956 | 0.8834 | Correct benefit |
| CREST | GLUBM2 | 3.7401 | — | Abstained |
| CREST | GLUFP | 0.1611 | 5.2732 | False alarm |
| CREST | GLUMHB1 | 0.5138 | 0.0715 | Correct benefit |
| Cord blood | Mast cell | 0.1877 | 0.3032 | Correct benefit |
| Cord blood | Monocyte | 0.0372 | 0.4411 | Correct benefit |
| Cord blood | DC | 0.6194 | — | Abstained |

| Omitted study | Paired fates | Spearman ρ | Diagnostic accuracy | Always-benefit accuracy |
|---|---:|---:|---:|---:|
| None | 34 | 0.582 | 0.7941 | 0.8824 |
| Gao and Barile | 32 | 0.5935 | 0.7812 | 0.875 |
| Jindal | 26 | 0.4742 | 0.7692 | 0.8846 |
| Weinreb | 18 | 0.3808 | 0.8889 | 0.8889 |
| Xie | 26 | 0.8038 | 0.7692 | 0.8846 |

The 95% interval for Spearman ρ from resampling datasets was 0.18–0.85. The source record retains full precision. [Diagnostic record](../results/prep/e7b.json)

### A7. Why clonal skill changes

Observed share and prediction bias give each clone equal weight. Bias is the average predicted share minus the average observed share. The table also gives each outcome’s contribution to raw Brier error. The unthinned bias is common to the thinning conditions within each cohort.

| Cohort | Thinned population | Scored outcome | Observed share | Bias, full GA | Bias, GA | Bias, weighted GA | Brier, GA | Brier, weighted GA |
|---|---|---|---:|---:|---:|---:|---:|---:|
| Cord blood | Mast cell | Mast cell | 0.3867 | 0.4951 | 0.4142 | 0.4716 | 0.3212 | 0.381 |
| Cord blood | Mast cell | Monocyte | 0.5518 | -0.4623 | -0.3969 | -0.444 | 0.3011 | 0.3507 |
| Cord blood | Mast cell | DC | 0.0616 | -0.0329 | -0.0173 | -0.0276 | 0.0301 | 0.0306 |
| Cord blood | Monocyte | Mast cell | 0.3867 | 0.4951 | 0.5037 | 0.4934 | 0.4205 | 0.4065 |
| Cord blood | Monocyte | Monocyte | 0.5518 | -0.4623 | -0.4723 | -0.4611 | 0.3852 | 0.3711 |
| Cord blood | Monocyte | DC | 0.0616 | -0.0329 | -0.0314 | -0.0322 | 0.0309 | 0.0308 |
| Cord blood | DC | Mast cell | 0.3867 | 0.4951 | 0.4972 | 0.4976 | 0.4109 | 0.4118 |
| Cord blood | DC | Monocyte | 0.5518 | -0.4623 | -0.4582 | -0.4599 | 0.3666 | 0.3685 |
| Cord blood | DC | DC | 0.0616 | -0.0329 | -0.039 | -0.0378 | 0.0318 | 0.0317 |
| CellTag-multi iEP | reprogramming | reprogramming | 0.6673 | -0.0155 | -0.3156 | -0.0707 | 0.2528 | 0.1482 |
| CellTag-multi iEP | reprogramming | dead-end | 0.3327 | 0.0155 | 0.3156 | 0.0707 | 0.2528 | 0.1482 |
| CellTag-multi iEP | dead-end | reprogramming | 0.6673 | -0.0155 | 0.1502 | 0.0198 | 0.177 | 0.1448 |
| CellTag-multi iEP | dead-end | dead-end | 0.3327 | 0.0155 | -0.1502 | -0.0198 | 0.177 | 0.1448 |

| Cohort | Thinned population | Corrected Brier, abundance | Corrected Brier, GA | Corrected Brier, weighted GA | Skill, full GA | Skill, GA | Skill, weighted GA |
|---|---|---:|---:|---:|---:|---:|---:|
| Cord blood | Mast cell | 0.4299 | 0.6273 | 0.7371 | -0.8275 | -0.4592 | -0.7147 |
| Cord blood | Monocyte | 0.4299 | 0.8115 | 0.7833 | -0.8275 | -0.8877 | -0.8222 |
| Cord blood | DC | 0.4299 | 0.7841 | 0.7869 | -0.8275 | -0.8241 | -0.8306 |
| CellTag-multi iEP | reprogramming | 0.3676 | 0.4719 | 0.2626 | 0.3226 | -0.2835 | 0.2858 |
| CellTag-multi iEP | dead-end | 0.3676 | 0.3201 | 0.2559 | 0.3226 | 0.1292 | 0.304 |

[Thinned calibration](../results/prep/e10.json) · [Unthinned calibration](../results/prep/e10_full.json)

### A8. Absolute graph-error and Brier comparisons

These exact-neighbour E1 summaries give equal weight to thinned fates within cohort. Each graph-error column measures a single draw against the full graph. The twin retained the same number of cells under uniform sampling.

| Cohort | TV, GA | TV, weighted GA | TV, twin | Squared change, GA | Squared change, weighted GA | Squared change, twin |
|---|---:|---:|---:|---:|---:|---:|
| In vivo (LARRY) | 0.06608 | 0.03204 | 0.01613 | 0.0082 | 0.00178 | 0.00043 |
| Cytokine (LARRY) | 0.04532 | 0.01938 | 0.01058 | 0.00527 | 0.00085 | 0.00025 |
| CellTag-multi LSK | 0.06905 | 0.02986 | 0.01564 | 0.01638 | 0.00358 | 0.00101 |
| CellTag-multi iEP | 0.23283 | 0.04578 | 0.00174 | 0.12157 | 0.00522 | 0.00002 |
| CREST | 0.08024 | 0.06082 | 0.04986 | 0.00832 | 0.00414 | 0.00247 |
| Cord blood | 0.03264 | 0.0125 | 0.00524 | 0.00551 | 0.00153 | 0.00014 |
| Transplant (reported beside) | 0.08723 | 0.0319 | 0.01018 | 0.01584 | 0.00223 | 0.00027 |

| Cohort | Raw Brier, GA | Raw Brier, weighted GA | Raw Brier, twin | Weighted minus GA [95% interval] |
|---|---:|---:|---:|---:|
| In vivo (LARRY) | 0.24811 | 0.24336 | 0.24324 | -0.0048 [-0.0052 to -0.0043] |
| Cytokine (LARRY) | 0.45919 | 0.45283 | 0.45178 | -0.0064 [-0.0071 to -0.0056] |
| CellTag-multi LSK | 0.42295 | 0.41008 | 0.40831 | -0.0129 [-0.015 to -0.0108] |
| CellTag-multi iEP | 0.42978 | 0.29301 | 0.28266 | -0.1368 [-0.1478 to -0.1259] |
| CREST | 0.54762 | 0.55107 | 0.54559 | 0.0035 [0.0026 to 0.0043] |
| Cord blood | 0.7661 | 0.79425 | 0.80643 | 0.0282 [0.0217 to 0.0348] |
| Transplant (reported beside) | 0.38837 | 0.38653 | 0.38567 | -0.0018 [-0.0036 to -0.0001] |

[Absolute errors and paired intervals](../results/prep/e14.json)

### A9. Replication versus fractional-weight implementation

Maximum absolute difference in a weighted fate share across read cells, fates and draws at the true weight of five. E13 used weighted covariance. E1 used integer replication.

| Cohort | Maximum share difference |
|---|---:|
| In vivo (LARRY) | 0.007616 |
| Cytokine (LARRY) | 0.022939 |
| CellTag-multi LSK | 0.017106 |
| CellTag-multi iEP | 0.000592 |
| CREST | 0.000727 |
| Cord blood | 0.00013 |
| Transplant (reported beside) | 0.065215 |

[Implementation comparison](../results/prep/e13_check.json)

### A10. Exploratory analysis specifications

# Analyses after the confirmation (written 2026-12-01, before any of them ran)

These analyses prepare a methods paper on design-weighted graph absorption for a journal that judges soundness. The
confirmation's verdict (`results/protocol/confirmation/analysis.json`) stays the primary result:
- rules S and P held;
- rule K was not decided;
- the claim ends there.

Everything below uses the confirmation datasets, whose outcomes are already known, so each result is exploratory and is
reported as such. The settings are fixed here, before the first run. Code: `code/prep_units.py`. Results:
`results/prep/`.

## Common settings

- **Data.** The seven confirmation bundles, through `code/protocol_adapter.py`: 12,000 cells each, the same scored
  cells and truth.
  - The six tier-1 datasets carry the across-dataset rules.
  - Rodriguez-Fraticelli et al. is reported beside them.
- **Neighbours.** Exact: scanpy's neighbours with `transformer='sklearn'` (brute force, Euclidean, 15 neighbours) on
  the same 50 components. Everything else is unchanged from `code/protocol_b.py`:
  - the components;
  - the binary symmetric graph of GA;
  - GA-w's lists cut by weight;
  - the solver.

  The confirmation's run used the approximate search, whose results move with the thread count. **E0** checks the
  exact search against the thread count: six units, at 1 and at 4 threads, must agree to 1e-10.
- **Design A.** A fate's end population (its scored cells never thinned) is thinned, at R = 6 draws per fate, each
  with its uniform twin. The seeds are those of `protocol_b.thin` and `protocol_b.twin_keep`.
- **Estimands, rules and intervals.** As in section 4.6: `protocol_b.summarise_design` and `rules_on_design`.
  - Each dataset has its guard and its e_S, q and loss of skill (K).
  - Across the tier-1 datasets whose guard holds, there are the mean and the one-sided 95% t upper limit, as in
    `protocol_confirm.across`.
  - Each estimator family is read against its own unweighted estimate on the thinned data, its own twin and its own
    estimate on the full snapshot.

## The analyses

**E1. Exact neighbours.** Design A at f = 0.2 with weights 5, as in the confirmation, with the exact search. It is the
base for every comparison below, and it shows whether the confirmation's reading depends on the search.

**E2. A wrong fraction.** The data are thinned at a true fraction f, but weighted with 5, as if f were 0.2:

| f | true weight | weight used / true weight |
|---|---|---|
| 0.1 | 10 | 0.5 |
| 0.15 | 6.67 | 0.75 |
| 0.25 | 4 | 1.25 |
| 0.3 | 3.33 | 1.5 |

**E3. Other fractions, weighted correctly.** f = 0.1 with weights 10, and f = 0.5 with weights 2. The draws at
f = 0.1 are the same thinnings as in E2.

**E4. An impure sort.**
- The gate holds the fate's end population E plus contaminants:
  - they are drawn once per dataset, fate and purity, at random, from the cells outside E that are not scored;
  - there are |E|(1 − p)/p of them, for a purity p of 0.9 or 0.8.
- The gate is thinned at f = 0.2.
- Weights are given by label, as a user would: 5 on the kept cells of E only.

**E5. A gate that cuts through maturing states.**
- The gate holds E plus the intermediate cells nearest to E:
  - these are cells in no end population and not scored;
  - they are ranked by their distance to the nearest cell of E, in the full snapshot's 50 components;
  - the gate takes 0.25|E| or 0.5|E| of them.
- The gate is thinned at f = 0.2.
- There are two weightings:
  - by label: 5 on kept cells of E only;
  - by gate: 5 on every kept cell of the gate. A user needs per-cell sort records for this.

**E6. Design weights inside CellRank 2.** On E1's units, two kernels:
- the connectivity kernel, CR-CK;
- the pseudotime kernel at its defaults, CR-PT, which the benchmark's CellRank entrant uses. Its pseudotime is DPT
  computed afresh on each unit's kept cells, as the harness computes it:
  - 15 diffusion components;
  - the root is the start cell nearest the start cells' mean.

The weighted versions (CR-CK-w, CR-PT-w) build the kernel on the graph of the weighted components. They then multiply
each column by the cell's weight and normalise each row: T′_ij ∝ T_ij m_j. Absorption uses the study's solver.

**E7. A diagnostic from one sample** (on the six tier-1 datasets, draw 0 of each E1 unit).
- The design is applied again to the thinned data: its kept cells of E are thinned once more at f₂ = 0.5, at 6 draws.
- The unit's data, weighted by 5, stand in for the full snapshot. On the twice-thinned data:
  - the mirror's uncorrected estimate keeps the unit's weights (5 on the twice-kept cells of E);
  - its corrected one restores them (10).

  This sentence was corrected before E7 ran; it first left the uncorrected estimate unweighted, which mirrors nothing.
- The reference for the shift is the unit's own GA-w. The noise is measured between the six draws.
- The same formulas give a predicted q̂ for each fate.
- It is read against E1's q for that fate:
  - the rank correlation;
  - the share of fates where q̂ < 1 agrees with q < 1.

**E8. The in-vivo stated design, varied** (exact neighbours, full snapshot, missing shares at the floor).
- The weights by label at the harvests (days 9 and 16):
  - Neu and Mono at 5, 10 or 20;
  - Ery at 1, 2 or 3.
- Each of the 9 weightings is read against the composition reweighted by each of the 9 sets of factors. The Brier
  differences with GA form a 9 × 9 table, with clone bootstrap intervals for the diagonal.

## What is reported

For each analysis:
- per dataset, the guard and e_S, q and K;
- across datasets, S, P and K by section 4.6's rule, labelled exploratory;
- against E1, the change in each.

E7 reports its two agreement numbers, and E8 its table. Nothing here changes the confirmation's verdict.

## Additions after the Codex reading, before the main run (2026-12-01)

- **E9. Where the weights act.** On E1's thinnings, the weights are placed in one part only:
  - the components only (weighted PCA, unweighted binary lists);
  - the lists only (each list cut by weight, edges unweighted);
  - the walk only (unweighted lists, T′_ij ∝ A_ij m_j).

  GA-w (all three parts) is E1.
- **E11. Genes chosen on the observed cells.**
  - E1's thinnings, with section 3.6's gene selection redone on each unit's kept cells, as a user would on sorted
    data:
    - scaling to the median total where the harness scales;
    - log1p;
    - 2,000 variable genes;
    - 50 components;
    - each kept cell of E entering 5 times for GA-w.
  - The twin's genes are chosen on the twin's own cells.
  - The reference stays GA on the full snapshot with the harness's genes.
  - It answers whether the confirmation's genes, chosen on the unthinned snapshot, carried information a user would
    not have.
- **E10. Why skill moves.** This uses E1's saved shares, with no new units. Cord blood (a loss) is contrasted with iEP
  (a gain) by:
  - paired raw Brier differences per fate component;
  - calibration;
  - the skill's denominator.

## E0's result (2026-12-01, before the main run)

E0 was not met at 1e-10. The largest differences between 1 and 4 threads over the six units were:

| family | largest difference |
|---|---|
| GA | 2.1 × 10⁻⁷ (one twin; its units were identical) |
| CR-CK | 2.3 × 10⁻⁶ |
| CR-PT | 1.3 × 10⁻², through the diffusion pseudotime and the kernel's thresholds |

The approximate search, by comparison, gave up to 0.25. So the exact search removes the dependence that mattered for
GA, while the pseudotime kernel keeps one of its own.

Every unit is therefore made at one thread under `parallel_units.CONTRACT` (the setting recorded in
`results/prep/setting.json`). A rented box must reproduce the laptop's units at that setting.

## Additions after the round-2 review (2026-12-01, evening, before they ran)

These come from `review/2026-12-01-round2/01_codex.md`, item 2 of its highest-value changes plus its audit points. They
use E1's thinnings: the same masks and seeds, with f = 0.2 and six draws, on all seven datasets. They are exploratory,
as above.

- **E12. The ablation's pairs.** The weights in two parts out of three:
  - walk and components: the weighted components' unweighted lists, then T′_ij ∝ A_ij m_j;
  - walk and lists: the unweighted components, lists cut by weight, then T′_ij ∝ A_ij m_j. This is `weighted_lists` on
    the unweighted graph.
  - components and lists: the weighted components, lists cut by weight, with unweighted edges.

  Together with E9 (single parts) and E1 (all three), this completes the lattice.
- **E13. Fractional weights at a fixed retention.**
  - The data are thinned to f = 0.2, as in E1, and weighted with 2.5, 3.75, 5, 6.25 or 7.5: 0.5 to 1.5 times the true
    weight 5, so the stated fraction is 2 to 0.67 times the true one.
  - The components come from the weighted covariance: rows are centred on the weighted mean and scaled by the square
    root of their weight, and the 50 leading singular vectors are taken by ARPACK. They are not made by replication.
  - The lists are cut and the walk weighted with the real weights.
  - At weight 5 this computes what E1 computes by replication. The agreement between the two is reported as a check.
- **E14. Absolute errors.** From E1's units, no new run, per dataset:
  - the mean total variation of one draw from the full answer, and the mean squared change (C + N), for GA, GA-w and the
    twin;
  - the raw Brier score against the clones (without the sampling correction) of GA, GA-w and the twin, with GA-w minus
    GA paired over the clones' bootstrap draws.
- **E15. A reweighted-diffusion baseline** (target-measure diffusion, after Banisch 2020).
  - The kernel K is the unweighted graph's UMAP connectivities, and q_j = Σ_i K_ij estimates the sampling density.
  - Unweighted, TMD moves by K_ij q_j^(−1/2). Weighted, TMD-w moves by K_ij m_j^(1/2) q_j^(−1/2): the target density is
    the sampling density times the design weights.
  - Absorption is as for GA. TMD-w is read against TMD on the thinned data, its own twin and TMD on the full snapshot.
- **E7b. The warning with disjoint draws.**
  - The measured q per fate is recomputed from draws 1–5 of E1, leaving out draw 0, which gave q̂.
  - Reported: the rank correlation and the agreement on q < 1 over the fates with both; the abstentions (q̂ undefined);
    each source left out in turn; and a bootstrap over datasets for the rank correlation.

## Where it runs

Units run at one thread each, on as many cores as the machine has, under `parallel_units.CONTRACT`. A rented CPU box
runs the same code from a capsule, only after:
- E0 passes there;
- three of the laptop's units are reproduced there to 1e-10 (`box/README.md`);
- the author has approved the offer and its cost.

### A11. Protocol deviations and prior exposure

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

### A12. Reproduction and provenance

- `manuscript_bmc/figures/provenance.tsv` maps every plotted value to its result file and JSON path.
- The November 26 record pins the confirmation protocol and its code. The adapter and harness have separate pins. Preparation and subsequent comparisons used cohorts whose confirmation outcomes were known. [Protocol and code hashes](../results/protocol/FIXED.md) · [Harness pins](../results/protocol/confirmation/harness_pin.json)
- The public vignette runs one controlled draw on a public example and verifies the predictions and the cord-blood Brier difference in Fig. 4c. [Instructions and expected output](PUBLIC_VIGNETTE.md)
- Run `python -B manuscript_bmc/build_additional_file.py` from the project root in the documented Python environment with SciPy installed to rebuild this file.

### A13. Paired comparison on a common clonal outcome and two graph targets

Six longitudinal cohorts contributed 39 fates and 234 paired draws. Both weighted methods had complete graph predictions on 25,540 scored cell-by-thinned-fate combinations. The graph endpoint uses squared Euclidean distance over the fate probabilities. The clonal endpoint uses raw multivariate Brier error with equal clone weight within each fate and equal weight across thinned fates. Lower values indicate less error. Intervals are paired, pointwise clone-bootstrap intervals (2,000 resamples, seed 0), conditional on the thinning draws.

| Cohort | Weighted GA − weighted TMD, raw Brier [95% interval] | Weighted − plain GA | Weighted − plain TMD | GA − TMD MSE to full GA | GA − TMD MSE to full TMD |
|---|---:|---:|---:|---:|---:|
| In vivo (LARRY) | -0.00174 [-0.00262, -0.00083] | -0.00476 | -0.00448 | -0.00164 | -0.00032 |
| Cytokine (LARRY) | -0.00326 [-0.00519, -0.00133] | -0.00637 | -0.00441 | -0.00103 | +0.00042 |
| CellTag-multi LSK | +0.00313 [-0.00134, +0.00758] | -0.01287 | -0.00747 | -0.00335 | +0.00129 |
| CellTag-multi iEP | -0.02770 [-0.03008, -0.02527] | -0.13677 | -0.09367 | -0.02323 | -0.02369 |
| CREST | -0.02291 [-0.02529, -0.02045] | +0.00345 | -0.00103 | -0.00645 | -0.00113 |
| Cord blood | -0.01617 [-0.02466, -0.00850] | +0.02815 | +0.02899 | +0.00014 | +0.00105 |

The reference for each of the last two columns is common to both weighted methods. The ratios 0.041 (E1) and 0.238 (E15) in Fig. 4b each use their own family’s full graph, unweighted shift and uniform twin.

| Averaging or omission | Weighted GA − weighted TMD | Weighted − plain GA | Weighted − plain TMD |
|---|---:|---:|---:|
| Equal datasets | -0.01144 | -0.02153 | -0.01368 |
| Equal studies | -0.01347 | -0.01219 | -0.00676 |
| Without Gao and Barile | -0.01050 | -0.03146 | -0.02221 |
| Without Jindal | -0.01102 | +0.00512 | +0.00477 |
| Without Weinreb | -0.01591 | -0.02951 | -0.01829 |
| Without Xie | -0.00915 | -0.02652 | -0.01621 |

Omission rows average the remaining datasets equally. Only five cohorts met the frozen confirmation guard. The confirmation skill-loss upper limit was 0.069 against a 0.02 margin. [Analysis](../review/2026-12-02-round3/common_outcomes.py) · [Absolute scores, intervals and graph targets](../review/2026-12-02-round3/common_outcomes.json)

### A14. Day-9 IV4 library and expression annotations

The public metadata contain 7,342 rows for this mouse and time point. Columns are the expression annotations in the public file. Each cell contributes once to its recorded library.

| Library | B | Baso | DC | Ery | Mono | NK | Neu | Prog | T | Undifferentiated | Total |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| IV4_Ebm | 3 | 0 | 15 | 289 | 3 | 9 | 72 | 3 | 1 | 24 | 419 |
| IV4_Esp | 0 | 0 | 1 | 353 | 1 | 0 | 10 | 8 | 0 | 3 | 376 |
| IV4_Mo | 4 | 16 | 278 | 39 | 92 | 9 | 438 | 21 | 0 | 7 | 904 |
| IV4_Neu | 1 | 0 | 4 | 0 | 5 | 0 | 2023 | 0 | 0 | 0 | 2033 |
| IV4_Rest_1 | 17 | 22 | 47 | 119 | 21 | 13 | 1617 | 64 | 5 | 7 | 1932 |
| IV4_Rest_2 | 16 | 24 | 76 | 99 | 11 | 15 | 1366 | 62 | 4 | 5 | 1678 |

Weinreb et al. describe in Supplementary Methods §2.6 (PDF p. 5) the marrow and spleen harvest and approximate overall fractions of 10% for Gr1+, 50% for Ter119+ and 100% for other subsets. The GEO sample description agrees. Neither specifies the gate, tissue and inclusion fraction for each named IV4 library. Annotations and recovered cell counts alone do not identify those fractions. The original stated-design sensitivity remains a proxy comparison. [Published methods](https://ftp.ebi.ac.uk/pub/databases/biostudies/S-EPMC/074/S-EPMC7608074/Files/NIHMS1633606-supplement-Supplmentary_Information.pdf) · [GEO sample](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSM4185643)

Public metadata SHA-256 `6da971028a622d0744fbadeebb102822e282996e2528a17e1ba9257f0a03085f`. [Cross-tabulation](../review/2026-12-02-round3/library_concordance.py) · [Counts](../review/2026-12-02-round3/library_concordance.json)

### A15. Study-level uncertainty and the neighbour-search comparison

Cohort rows give each qualifying cohort equal weight. For the post hoc study rows, average cohort effects within each study, then take the mean of those study means. The one-sided 95% upper limit adds t(0.95, k−1) times their sample standard deviation divided by √k. The small number of studies limits precision. The locked decision used equal cohort weights.

| Search and cohort set | Unit | n | Residual shift [upper] | Added noise [upper] | Skill loss [upper] |
|---|---|---:|---:|---:|---:|
| Locked approximate | Cohort | 5 | 0.0180 [0.0427] | 0.1356 [0.2104] | -0.0899 [0.0689] |
| Locked approximate | Study | 3 | 0.0232 [0.0613] | 0.1454 [0.2291] | -0.0635 [0.1799] |
| Exact, same five | Cohort | 5 | 0.0191 [0.0456] | 0.1291 [0.2010] | -0.0934 [0.0650] |
| Exact, same five | Study | 3 | 0.0237 [0.0600] | 0.1372 [0.2077] | -0.0669 [0.1712] |
| Exact, all qualifying | Cohort | 6 | 0.0410 [0.0897] | 0.1525 [0.2253] | -0.0759 [0.0513] |
| Exact, all qualifying | Study | 4 | 0.0554 [0.1329] | 0.1703 [0.2578] | -0.0473 [0.0960] |

The locked five comprise two Weinreb cohorts, two Jindal cohorts and one Gao and Barile cohort. CREST adds the Xie study in the six-cohort exact analysis. Restricting exact search to the same five isolates the comparison of analysis pipelines from the change in eligible cohorts. The exact runs also used one numerical thread, while the locked runs used four.

| Paired raw Brier contrast | Studies | Study mean | Two-sided 95% t interval |
|---|---:|---:|---:|
| Weighted GA minus weighted TMD | 4 | -0.01347 | [-0.02704, +0.00011] |
| Weighted minus unweighted GA | 4 | -0.01219 | [-0.08239, +0.05801] |

| Study | Weighted GA minus weighted TMD | Weighted minus unweighted GA |
|---|---:|---:|
| Gao and Barile | -0.01617 | +0.02815 |
| Jindal | -0.01229 | -0.07482 |
| Weinreb | -0.00250 | -0.00556 |
| Xie | -0.02291 | +0.00345 |

The Brier intervals use four studies and three degrees of freedom. The 234 thinnings are repeated measurements within six cohorts. A13 gives the paired clone intervals by cohort and the study-omission estimates. [Locked results](../results/protocol/confirmation/analysis.json) · [Exact-neighbour analysis](../results/prep/analysis.json) · [Paired Brier results](../review/2026-12-02-round3/common_outcomes.json)
