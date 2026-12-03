<!-- Internal BMC Bioinformatics Research article. Source records and verification are documented in NUMBER_SOURCES.md. -->

# Recovering graph-based cell-fate predictions after random thinning of terminal populations

**Author:** Zeyu Fu (ORCID: 0009-0001-8329-0108)  
**Affiliation:** State Key Laboratory of Trauma and Chemical Poisoning, Institute of Combined Injury, Chongqing Engineering Research Center for Nanomedicine, College of Preventive Medicine, Army Medical University, No. 30 Gaotanyan Street, Shapingba District, 400038, Chongqing, China  
**Correspondence:** fuzeyu09@gmail.com, tel. +86-18523909106

## Abstract

**Background.** Removing cells from a terminal population by sorting or selective capture alters the fate probabilities of a random walk on a single-cell graph. We tested whether weighting each retained cell by its inverse sampling fraction (1/f) inside principal components, neighbour lists and transition probabilities recovers the numerical predictions of the unthinned graph and preserves agreement with sampled clonal outcomes.

**Results.** In a protocol-locked retrospective validation across six longitudinal lineage-tracing cohorts, we randomly retained 20% of each terminal population in turn under approximate neighbour search and three joint criteria; the analyst had previously seen benchmark results on these cohorts. Five cohorts from three studies passed the shift guard. Weighting left 1.8% of the excess squared shift (one-sided 95% upper limit 4.3%; criterion mean ≤ 25%, limit < 50%) and added variance equal to 13.6% of the shift removed (upper limit 21.0%; limit < 100%). Mean clonal skill loss was −0.090 (between-cohort SD 0.167), with an upper limit of 0.069 against a 0.02 noninferiority margin (0.180 when weighting studies equally). Under single-thread exact neighbour search, adopted post hoc as the reproducible reference implementation, all six cohorts qualified, leaving 4.1% of the excess shift (upper limit 9.0%) and a skill-loss upper limit of 0.051 (0.096 across four studies). Weighting acted primarily through the transition walk, extended to CellRank 2 kernels, and tolerated 0.5–1.5-fold weight errors and 80–90% sort purity, whereas rescaling output probabilities overshot severely (e_S = 3.17). Clonal skill tracked the accuracy of the unthinned graph, restoring a mast-cell overprediction in cord blood while removing thinning bias in reprogramming.

**Conclusions.** Inverse-probability weighting in the graph walk reliably recovers numerical fate predictions under known random thinning of terminal populations, but clonal noninferiority remains unresolved. Establishing accuracy under physical sorting requires independent unsorted aliquots, recorded per-gate inclusion fractions and separate lineage readouts powered for between-specimen variability.

**Keywords:** cell fate; graph absorption; random walk; sampling design; inverse-probability weighting; cell sorting; lineage tracing; single-cell RNA sequencing

## Background

Graph absorption models cell fate as the probability that a walk through sequenced cells first reaches each terminal population. CellRank uses a cell graph [Lange 2022; Weiler 2024], and Palantir uses an absorbing chain over waypoints [Setty 2019]. The experiment influences which routes the walk can take. In a lineage-tracing study, for example, the harvest profiled approximately 10% of Gr1+ cells and 50% of Ter119+ cells [Weinreb 2020; GEO GSM4185643]. Selective depletion can shift the absorption probabilities of progenitors even when their underlying fates stay fixed.

Design-weighted graph absorption gives each retained cell in a sorted population weight 1/f, where f is its known retention fraction. The weights enter the principal components, the neighbour lists and the transition probabilities. We tested whether this recovers the unthinned graph prediction and how the change affects agreement with clonal outcomes. We evaluated controlled thinning retrospectively on six lineage-traced datasets under a protocol locked before the weighting results. The earlier benchmark of these cohorts was known to the analyst. Later analyses used exact neighbours and varied the gate, weights and kernel.

For a walk that stops on entering an end population, the probability of absorption in fate l equals the expected undiscounted reward of one for reaching that fate (Methods, Eq. 1) [Sutton and Barto 2018]. It is also the harmonic solution of label propagation [Zhu 2003]. Design weights change the graph and the walk that define these probabilities.

The weights are inverse-probability weights [Horvitz 1952]. Corrections of the output instead adjust class probabilities to known class proportions [Saerens 2002], as class mass normalisation does for label propagation [Zhu 2003], and diffusion maps can be reweighted toward a target density [Banisch 2020]. In fate inference, population balance analysis treats a sorting gate as an entry or exit term and uses no weights [Weinreb 2018]. Optimal-transport methods accept a weight per cell in their marginals, documented for growth [Schiebinger 2019; Klein 2025]. CLADES scales counts by one known factor per time point [Gao 2025], LineageFlow gives its model the sorted gate as a feature [Liu 2026], and gate frequencies have weighted density plots [Pellin 2019]. Here the known inclusion fraction of each sorted population weights the graph walk within a time point.

## Results

### Thinning an end population shifts graph absorption far beyond sampling noise

Thinning one end population to a fifth moved the fate probabilities of the scored early cells far more than losing the same number of cells at random (Fig. 1a). On five of the six datasets, one draw of graph absorption (GA) on the thinned sample differed from its answer on the full sample by a mean total variation of 0.033 to 0.232, averaged over the fates thinned. A uniform sample of the same size, the twin, differed by 0.003 to 0.022 (Fig. 2a).

Weights of 1/f aim at the answer of a proportional sample. If a cell's chance of inclusion is a known function of a recorded label, such as its sorting gate, if that chance is above zero for every state that matters, and if cells are included at random within each label, the weights restore the composition of a proportional sample. The weights are relative to the unthinned cells, which carry weight 1. The pipeline is not linear in the weights, so how closely it then returns the proportional sample's answer is an empirical matter.

We average the squared distance from the unthinned prediction over repeated draws (Methods, Eqs. 2–3). This mean squared error is the sum of the squared shift of the expected prediction (C) and the variance between draws (N). Two ratios follow (Eqs. 4–5). e_S is the fraction of the design's excess squared shift above the twin's that remains after weighting. A value of zero indicates complete removal. q is the noise added per unit of shift removed. When weighting removes shift, q below one implies lower mean squared error across draws.

### The protocol-locked retrospective validation met the graph criteria and missed the clonal noninferiority criterion

On five of the six datasets the design passed the protocol's guard, and weighting removed nearly all of the shift (Fig. 2). On CREST the design's shift exceeded the twin's, but the twin's was 43% of it, above the quarter the guard allows, so CREST received no verdict. Across the five datasets, design-weighted graph absorption (GA-w) left 1.8% of the excess squared shift, with a one-sided 95% upper limit of 4.3% (rule S: at most 25%, upper limit below 50%). The noise it added was 13.6% of the shift it removed (upper limit 21.0%; rule P: upper limit below 1). One draw of GA-w had 4% to 29% of the mean squared change of one draw of GA. The noise is small only against the shift it removes: weighting raised the variance between draws 3.6- to 5.4-fold, and the mean squared error of one weighted draw relative to the full graph was 2.6 to 100 times the twin’s. The corresponding root-mean-square distance ratios were 1.60 to 10.03. Rules S and P held, and they held again with the cord-blood source left out; with either of the other two sources left out, fewer than four datasets remained.

Rule K, skill against the clonal outcomes, was not decided. The mean loss of skill was −0.090, a gain, but its upper limit, 0.069, was above the margin of 0.02. Weighting gained 0.371 on iEP and lost 0.069 (95% interval 0.034 to 0.103) on cord blood. Against GA on the same thinned data, GA-w lost skill on 6 of the 39 fates. Against the twin, 15 fates passed the skill criterion and 24 had inconclusive intervals. The joint endpoint required all three rules and was unmet. When the two Weinreb cohorts and the two Jindal cohorts were averaged within study and the cord-blood study counted once, the equally weighted study mean skill loss was −0.064 (one-sided 95% t upper limit 0.180, three studies). Study means for excess shift and added noise were 0.023 and 0.145, with upper limits of 0.061 and 0.229 (Additional file 1, A2 and A7).

Rescaling the output instead of the graph did not suffice. Multiplying GA's share of the thinned fate by 1/f and renormalising gave e_S = 3.17 (upper limit 5.81): it overshot. On the transplant dataset, evaluated separately from the six at three draws per fate, weighting behaved as on the others (e_S 0.081, q 0.048, loss −0.020).

### Exact neighbours as the reference implementation for reproduction

The approximate search in the locked analysis changed individual fate shares by up to 0.25 when the thread count changed. Exact graph absorption changed them by at most 2.1 × 10⁻⁷ in the same thread check. We therefore use single-thread exact neighbours for the reproducible implementation and public example. This comparison was specified after the original weighting results were known.

With exact neighbours all six longitudinal cohorts passed the guard (Fig. 2). The CREST ratio of uniform-sampling shift to design shift fell from 0.432 to 0.109, below the 0.25 cutoff. Across six cohorts, the residual shift was 0.041 (upper limit 0.090), added noise was 0.153 (upper limit 0.225) and clonal skill loss was −0.076 (upper limit 0.051). Restricting exact search to the original five qualifying cohorts gave a residual shift of 0.019 (upper limit 0.046), close to the locked estimate of 0.018. Across the four equally weighted study sources in the six-cohort exact analysis, the skill-loss upper limit was 0.096. The exact runs also changed the thread count from four to one. Neither analysis established clonal noninferiority (Additional file 1, A3 and A7).

#### Sensitivity to errors in the sampling fractions

At a fixed retention of 0.2, fractional weights 0.5, 0.75, 1.25 and 1.5 times the true ones left 0.247, 0.082, 0.032 and 0.056 of the shift. Under-weighting by half left a quarter; over-weighting cost more noise (q 0.209 and 0.280) but left little shift. The components were computed here from the weighted covariance. At the true weight this gave the same reading of every rule as replication, with single shares differing by at most 0.07.

Weights half to one and a half times the true ones also left at most a fifth of the shift when the retention itself varied. The data were thinned to 0.1, 0.15, 0.25 or 0.3 and weighted as if thinned to 0.2. The weights were 0.5, 0.75, 1.25 or 1.5 times the true ones, giving e_S of 0.191, 0.107, 0.022 and 0.068. Under-weighting left more than over-weighting, though the shift to correct also changed with the true fraction. With correct weights, thinning to 0.1 left a share of 0.074 and thinning to 0.5 a share of 0.004. Sorts of 90% and 80% purity, whose contaminants a user would leave unweighted, gave e_S 0.040 and 0.042, against 0.041 for a pure sort. Choosing the 2,000 genes on each sample's kept cells gave e_S 0.023 (upper limit 0.059) and q 0.146. Across the weight, retention, purity and feature-selection analyses, S and P held and K remained inconclusive. The largest mean q was 0.280 (upper limit 0.469), at fixed retention with 1.5 times the true weight.

#### Design weights carry over to CellRank's kernels

Weights inside CellRank 2's connectivity and pseudotime kernels removed the shift as they do in graph absorption (Fig. 4a). For the connectivity kernel, e_S was 0.044 (upper limit 0.083) and q 0.194 (0.392), on six datasets. For the pseudotime kernel at its defaults, e_S was 0.111 (0.170) and q 0.109 (0.197), on five; CREST's guard failed under this kernel. K was not decided for either.

#### The weights act through the walk

Weights in the walk alone removed most of the shift, and without the walk no combination removed any (Fig. 4b). With weights in the components only, e_S was 1.047; in the lists only, 1.763; in both but not the walk, 1.822, a larger shift than with no weights. With weights in the walk only, e_S was 0.184 (upper limit 0.332) and q 0.187. Adding the components or the lists to the walk halved what was left (0.089 and 0.092), and the three together left 0.041. The correction must reach the transition probabilities; weighting the components and the lists completes it.

Weighted GA left 0.041 of its excess squared shift and target-measure diffusion (TMD) [Banisch 2020] left 0.238 (upper limit 0.314, q = 0.082). Each ratio uses its own family’s unthinned graph, unweighted shift and uniform twin (Fig. 4b). With both methods scored against the same full graph, GA was closer on five of six datasets using the GA target and three of six using the TMD target.

The exploratory clonal comparison used six existing cohorts from four studies. The 234 paired thinnings were six repeated draws for each of 39 fates within those cohorts. Weighted GA had lower raw Brier error than weighted TMD on five cohorts (Fig. 4c). The equal-study mean difference was −0.01347 (two-sided 95% t interval −0.02704 to +0.00011), and the equal-cohort mean was −0.01144. Omitting Jindal left this between-method difference at −0.01102 for the remaining cohorts. The separate effect of adding weights within GA changed from −0.02153 to +0.00512 when Jindal was omitted. On cord blood, weights increased error for both methods. Additional file 1 gives each study’s contrast and the uncertainty across studies (A6 and A7).

#### Gates that cut through maturing states leave part of the shift when weights follow labels

When the sorted gate also held maturing cells next to the end population, weights given by label left 10% to 16% of the shift (Fig. 3). The gate held the end population and the intermediate cells nearest to it, a quarter or a half of its size, and the whole gate was thinned. Weights on the kept cells labelled with the fate left e_S 0.097 (upper limit 0.163) with the smaller gate and 0.155 (0.248) with the larger, where rule S failed on two of the six datasets. Weights on every kept cell of the gate, which need a per-cell record of the sort, left 0.041 and 0.028.

#### Skill moves with the accuracy of the unthinned answer

Weighting lowered skill where the unthinned answer was itself biased, and raised it where the thinning had created the bias (Fig. 5a). On cord blood, graph absorption on the unthinned data over-predicts mast cells by about +0.5 against the clones and under-predicts monocytes by about −0.46. Thinning the mast-cell population lowered that error by chance: the mean estimated mast-cell share exceeded the observed one by 0.414, and skill was −0.459. The weights restored the unthinned answer, with an excess of 0.472, and skill fell to −0.715. On iEP, thinning the reprogramming population produced a bias of −0.316 in the reprogramming share; the weights reduced it to −0.071, close to the unthinned answer's −0.016, and skill rose from −0.283 to +0.286. Rule K therefore mixes two questions: whether weighting recovers the unthinned answer, which rule S reads, and whether that answer is right.

#### Re-thinning failed to improve classification at the tested threshold

The proposed diagnostic used the first thinned sample to predict harm (noise ratio at least one). We evaluated it against the other five draws. Among 34 fates with both ratios, it classified 27 correctly, compared with 30 for always predicting benefit (Fig. 5b). Six of its nine alarms were false. Of five measured adverse fates, it detected three, missed one and abstained on one. Across all 39 fates, 35 predictions and 38 measured ratios were defined. The disjoint-draw rank correlation was 0.58 (dataset-bootstrap 95% interval 0.18–0.85). The overlapping-draw correlation was 0.64. These data give no evidence of improved classification accuracy with the diagnostic at this threshold.

**Prospective physical-sort study design.** Because observed between-cohort skill losses varied widely (SD 0.167), we computed the joint probability of passing both clauses of rule K (observed mean loss ≤ 0.01 and one-sided 95% upper limit < 0.02) across specimen sample sizes for independent, normally distributed specimen-level losses (Fig. 5c). Under a true mean loss of zero, reaching 80% (or 90%) joint pass probability requires 8 (11) evaluable specimens at a planning between-specimen SD of 0.020, 41 (56) at SD 0.050, 156 (216) at SD 0.100, and 433 (599) at the historical between-cohort SD of 0.167, rising further when true mean loss is positive (+0.005) and becoming unattainable (capped at ≤ 0.50) once true mean loss meets or exceeds 0.010.

## Discussion

Weights in the graph and walk recovered much of the numerical prediction lost through additional controlled thinning. The unthinned snapshot can already reflect sorting. Rescaling the output overshot, and the component experiments identified the weighted transition probabilities as essential.

The method does not by itself make fate probabilities more accurate. It restores the answer of the unthinned sample, and that answer is as accurate as graph absorption is on those data. On the unthinned data, graph absorption scored below the constant prediction of end-population shares on five of the seven datasets (skill −1.95 to −0.55). On cord blood, restoring the unthinned answer restored its over-prediction of mast cells; on iEP, where the thinning created the error, the weights removed it.

The planning assumed a between-dataset standard deviation of 0.02 for skill loss, estimated on development data. On the five counted datasets the loss ranged from −0.371 to +0.069, with a standard deviation of 0.167. These datasets came from three studies. More independent studies would improve precision for rule K. The absolute accuracy of the recovered predictions also depends on the base method.

The evidence concerns additional random thinning within a terminal population of the observed snapshot, with known positive inclusion fractions. A physical sort can select on tissue, handling, viability and intermediate state as well as terminal identity. The analyses after the confirmation move away from that ideal, but they remain constructed designs on real data. Designs that act on progenitors or intermediate populations are outside the claim. In simulations, weighting a depleted intermediate population that leans to one fate left part of the damage, more as selection grew stronger (Methods). In the in-vivo experiment, thinning the Lin−Kit+ starting population gave q = 3.13 (2.18 to 4.08): the weights added three times more noise than the shift they removed. A state that the experiment excluded cannot be weighted back, such as the GlyA+ erythroid cells that the cord-blood experiment did not sequence at days 10 and 17. Capture rates that were not measured for an experiment are not a known design.

A test under a real sort requires two references. An independently profiled unsorted aliquot supplies the graph target. A separate lineage readout supplies the outcome for scoring clonal accuracy. Both methods would predict on common progenitors or through a projection fixed before scoring. One matched specimen can establish feasibility. Testing noninferiority requires independent biological units and a design sized for both clauses of rule K (Fig. 5c). The in-vivo harvest's stated design acts on the clonal outcomes as well as on the snapshot, so it can show consistency only. With the stated fractions as weights, GA-w was closer than GA to the clonal composition reweighted by the same fractions (Brier difference −0.014, 95% interval −0.019 to −0.008) and farther from the observed composition (+0.016). When the fractions were varied, the heaviest myeloid weights scored best whatever fractions reweighted the composition, so this comparison does not identify the fractions.

Public metadata for mouse IV4 identify six day-9 libraries containing 7,342 cells. Of 2,033 cells in IV4_Neu, 2,023 carried the Neu expression annotation. Of 904 in IV4_Mo, 92 carried the Mono annotation. The two Rest libraries contained 2,983 Neu annotations among 3,610 cells. Published Supplementary Methods §2.6 and GEO describe harvest from marrow and spleen and approximate overall inclusion fractions of 10% for Gr1+, 50% for Ter119+ and 100% for other subsets [Weinreb 2020]. Neither source maps the individual IV4 libraries to sorting gates, tissues and retention fractions. These counts measure concordance between a library name and expression annotations. A quantitative comparison of recorded-gate and annotation-based weights requires that mapping (Additional file 1, A8).

## Conclusions

Design weighting recovered most of the numerical graph prediction after known, random thinning of terminal populations. Clonal noninferiority remains unresolved. Testing the wider biological use requires matched sorted and unsorted aliquots profiled independently, recorded inclusion fractions and independently measured lineage outcomes.

## Methods

### Data and truth

Seven public lineage-tracing datasets were used (Table 1): six in which clones link early cells to later fates, and one non-longitudinal transplant cohort whose clones were sampled at one time, evaluated separately from the six. Processed files came from GEO, figshare and scLTdb [Jiang 2025]. Snapshots contain at most 12,000 cells. The six longitudinal snapshots retain every scored cell. The transplant cap retains 5,998 of 7,352 eligible cells. Other cells are sampled at random (seed 0). Expression is the log1p expression on the snapshot's 2,000 most variable genes, chosen once on the snapshot. A fate is an end state whose end population, the cells annotated with it, holds at least 30 cells in the snapshot; the six datasets hold 39 fates. In the six longitudinal datasets, a scored early cell belongs to a clone with at least two later end-state cells. The transplant cohort uses end-state clone-mates at the same harvest. A quarter of the clones was selected by a deterministic hash and held out for a later one-time test; it never entered the estimates. The truth for a scored cell is the composition over the fates of its clone's end-state cells at the later time points, in the full data; on the transplant dataset it is the composition of its clone-mates in the same sample. A design acts on the snapshot only and never touches the truth.

The score of a scored cell is its Brier score, the sum over fates of the squared differences between estimated and
observed shares, less a plug-in estimate of the sampling variance of the observed composition. The correction is
computed within time point and the dataset’s registered library, replicate, sample or sorting batch. A one-cell
stratum uses the clone's pooled composition with the pooled small-sample factor. Scores are averaged within each clone
first, then over clones. Skill is one minus the ratio of an estimator's mean score to that of the floor, which gives
every scored cell the snapshot's end-population composition. Cells without an estimate take the floor's shares.

### Estimators

Graph absorption (GA) computes 50 principal components of the kept cells, finds 15 nearest neighbours per cell, joins two cells when either lists the other, and lets the walk move to each joined neighbour with equal probability. The cells of the end populations absorb. Let W be the graph's weights, D the diagonal matrix of its row sums, Q the part of D⁻¹W among the cells outside the end populations, and R_l(i) the probability of moving from cell i into E_l in one step. The absorption probabilities h_l solve

(I − Q) h_l = R_l, (1)

by a sparse LU factorisation. Each cell's probabilities are normalised over the fates; a cell that cannot reach an end population has no estimate.

Design-weighted graph absorption (GA-w) gives each kept cell of the thinned population the weight m = 1/f and every other cell the weight 1. (i) In the principal components each weighted cell is replicated m times, and the components are read at one copy of each cell. (ii) Each neighbour list, nearest first, is cut where the summed weight of the listed cells reaches k − 1, with k = 15, and the lists are joined either way. (iii) The walk moves from cell i to a joined neighbour j in proportion to m_j, so W_ij = A_ij m_j, with A the joined graph; this also weights the cells of the end populations. Absorption follows Eq. (1). Confirmation used integer inverse fractions and explicit cell replication. E13 used real-valued weights and a weighted covariance for the components.

Rescaling the output (GA-out) multiplies GA's share of the thinned fate by 1/f and renormalises.

### Designs

Design A thins one end population at a time. For each fate, round(f·n) of the n unscored cells of its end population are kept at random, with f = 0.2, at R = 6 draws per fate (three on the transplant dataset); scored cells are never thinned. Each draw has a uniform twin with the same number of cells, which keeps every scored cell and draws the rest uniformly from the snapshot's other cells. Every draw and twin has its own seed, fixed by dataset, design, fate and draw. The twin sets the floor of the shift: the change that losing the same number of cells at random makes. Beside design A, and deciding nothing, the protocol read a design that thins a starting population of the in-vivo dataset, a control that thins one cohort at a time, the in-vivo harvest's stated design, and the transplant dataset (Additional file 1).

### Estimands

For a scored cell c, an estimator X and draws r = 1, …, R, let p_X^(r)(c) be the estimated fate shares and Δ_r(c) = p_X^(r)(c) − p(c), where p(c) is the answer on the full snapshot: GA's for GA, GA-w and the twin, and the corresponding unweighted full graph for each CellRank kernel and TMD. With inner products and norms taken over the fates,

C_X(c) = [R(R − 1)/2]⁻¹ Σ_{r<s} ⟨Δ_r(c), Δ_s(c)⟩, (2)

N_X(c) = [R(R − 1)/2]⁻¹ Σ_{r<s} ½ ‖p_X^(r)(c) − p_X^(s)(c)‖². (3)

The draws are independent given the snapshot, so C_X(c) estimates the squared change of the expected answer, ‖E Δ(c)‖², without bias, and N_X(c) estimates the variance between draws. The observed mean squared change across draws equals (1/R) Σ_r ‖Δ_r(c)‖² = C_X(c) + N_X(c). Both terms are averaged over the scored cells, then over the fates thinned, each fate equally, to give C(X) and N(X). Then

e_S = [C(GA-w) − C(twin)] / [C(GA) − C(twin)], (4)

q = [N(GA-w) − N(GA)] / [C(GA) − C(GA-w)]. (5)

e_S is the share of the design's shift above the floor that weighting leaves. One draw of GA-w is nearer to the full answer than one draw of GA, in mean squared distance, exactly when q < 1, given C(GA) > C(GA-w).

The loss of skill is

K = (1/L) Σ_l (1/R) Σ_r [S_GA(l, r) − S_GA-w(l, r)], (6)

where S(l, r) is the skill on the scored cells in draw r with fate l thinned, and L is the number of fates. A positive K is a loss. Rule L reads, for each fate, the twin's skill minus GA-w's.

Intervals are normal 95% intervals. Their variance adds a part over clones, from 2,000 bootstrap resamples of the clones (seed 0) with the draws held fixed, and a part between draws, from a delete-one-draw jackknife within each fate in which the twin's draw is left out with the design's. Ratios are linearised. In the six-draw planning simulation, the jackknife inflated the draw component of variance by about 1.8. The inflation in the biological datasets is unknown. For the re-thinning diagnostic a nonpositive estimated shift removed gives an undefined ratio. Fates with missing ratios are excluded from paired agreement and correlation, and a missing prediction for a measured adverse fate is reported as an abstention.

### Protocol-locked retrospective validation

The protocol and code were fixed on 26 November. Before running confirmation, the coordinator saw benchmark results on these datasets (Additional file 1). Code hashes are in `results/protocol/FIXED.md`, the adapter pins are in
`results/protocol/confirmation/harness_pin.json`, and the complete run deviations are in Additional file 1. Each rule
names a point estimate and a limit of its 95% interval.

- **Guard.** The design must leave something to correct: the lower limit of C(GA) − C(twin) is above 0, and C(twin) is at most a quarter of C(GA), a half in amplitude. A dataset whose guard fails gets no verdict.
- **Rule S.** e_S is at most 0.25, and its upper limit is below 0.5.
- **Rule P,** read where S holds. The upper limit of q is below 1.
- **Rule K.** The loss is at most 0.01, and its upper limit is below 0.02.
- **Rule L,** per fate. A loss is shown when the interval of the twin's skill minus GA-w's lies wholly above 0.01. The fate passes when that loss is at most 0.01 with an upper limit below 0.02; otherwise it is undecided.

Across datasets the dataset is the unit. At least four of the six must pass the guard. Rules S, P and K are read on the mean of the counted datasets' values: the point condition on the mean, and the interval condition on the upper limit of the mean's one-sided 95% t-interval with k − 1 degrees of freedom, k being the number of datasets counted. The claim needs all three. The protocol also reports study means and study omissions. For the subsequent study-level sensitivity (A7), we averaged cohorts within study, gave studies equal weight and calculated a one-sided 95% t upper limit for each rule using the sample standard deviation of study means. Between-method Brier differences use a two-sided 95% t interval. With three or four sources these intervals are approximate and highly sensitive to the represented studies.

The protocol was set on data that do not enter the results: the in-vitro LARRY culture [Weinreb 2020], a CellTag reprogramming time course [Biddy 2018], and 20 simulations with known fate probabilities. A planning run on the two datasets set six draws per fate; at their values, the three rules would hold together with probability 0.94 with four datasets and 0.97 with six. A simulation study tested recovery in expectation for design A and for a design that thins intermediate cells committed toward one fate. Recovery held for design A and failed for the other design, where weighting left 3% to 16% of the damage the design added; the claim was therefore restricted to designs on end populations. The run departed from the fixed protocol in four technical points that leave the primary design, its estimators, rules and datasets unchanged, and it was made after other analyses of the same datasets had been seen; Additional file 1 describes both.

### Exploratory analyses after the protocol-locked evaluation

The exploratory analyses used the opened confirmation cohorts with exact neighbours. E1 repeated the weighting. E2–E5 varied retention, weights, purity and gates. E6 used CellRank’s connectivity and pseudotime kernels. E7/E7b assessed re-thinning, E8 the harvest-weight proxy, and E9/E12 the three weighting components. E10/E14 examined skill and absolute error, E11 reselected genes, E13 used fractional weights and E15 evaluated target-measure diffusion. E1, E6, E9 and E11 also included the transplant cohort. Each method-family recovery ratio used its own full graph, unweighted estimate and uniform twin.

For the additional comparison in Fig. 4c, we matched the masks, scored-cell order and fate order on all 234 draws. We averaged raw Brier error over draws, cells within clones, clones within the thinned fate, then equally over thinned fates. The two methods shared the observed clonal composition. Its sampling correction cancels in their paired difference. The 95% intervals resampled the same clones across thinned fates (2,000 resamples, seed 0) conditional on the draws. Additional file 1 gives the crossed full-graph targets, contrasts within each family and averages under study omission.

### Computation

The code is written in Python 3.13.7 and uses NumPy 2.2.6, SciPy 1.16.2, Scanpy 1.11.4 and scikit-learn 1.6.1;
the CellRank comparison uses CellRank 2.3.3 and Pygpcca 1.1.0. Scanpy computes components and neighbours [Wolf 2018]. CellRank’s pseudotime kernel uses diffusion pseudotime [Haghverdi 2016]. The confirmation used Scanpy's approximate neighbour search, as fixed in its protocol, with each unit
at four threads. The analyses after it used an exact search: brute force, Euclidean, 15 neighbours on the same 50
components. Each draw and its twin ran at one thread under a fixed numerical setting that pins the linear-algebra and
compiled kernels to one CPU instruction set; the setting is recorded with the results. Between one and four threads,
the approximate search changed fate shares by up to 0.25. With the exact search the largest differences were
2.1 × 10⁻⁷ for GA and 2.3 × 10⁻⁶ for the connectivity kernel, but 1.3 × 10⁻² for the pseudotime kernel. All runs
were made on one workstation (24 CPU cores, 60 GB memory); the analyses after the confirmation ran as single-thread
processes on 18 cores. The public-input vignette runs one fully specified thinning and checks the cord-blood point in Fig. 4c (Additional file 1, A1).

## Abbreviations

GA, graph absorption. GA-w, design-weighted graph absorption. GA-out, graph absorption with the output rescaled. TMD, target-measure diffusion. iEP, induced endoderm progenitor. LARRY, lineage and RNA recovery. LSK, Lin−Sca1+Kit+ cells. LT-HSC, long-term haematopoietic stem cell.

## Declarations

**Availability of data and materials.** GEO holds the in-vivo and cytokine data (GSM4185643 and GSM4185644). The cord-blood data are available under GEO GSE276896 and Figshare 27908142. The processed LSK, iEP, CREST and transplant datasets are in the scLTdb deposit [Jiang 2025]. [scLTdb data](https://doi.org/10.5281/zenodo.12176634) · Analysis code, frozen protocols, public-input vignette, standalone vector SVGs (`Fig*.svg`) and single-file interactive gallery (`scRL3-figures.html`) are hosted at [GitHub](https://github.com/PeterPonyu/scrl3-design-weighting) and archived on [Zenodo](https://doi.org/10.5281/zenodo.24774349). Derived numerical tables, archived multi-page per-fate TSVs, supporting JSON records (`scRL3-supporting-records.zip`) and `Supplementary_Source_Data.xlsx` are archived as source data on [Figshare](https://doi.org/10.6084/m9.figshare.35203708).

**Ethics approval and consent to participate.** Not applicable. This study reanalyses public single-cell datasets and
does not recruit participants or collect new animal or human specimens.

**Consent for publication.** Not applicable.

**Competing interests.** The author declares no competing interests.

**Funding.** This research received no external funding.

**Authors' contributions.** Zeyu Fu: conceptualization, methodology, software, validation, formal analysis, investigation, data curation, visualization, writing — original draft, and writing — review and editing.

**Acknowledgements.** The author used Claude (Anthropic), GitHub Copilot and OpenAI Codex to assist with analysis code checks, draft editing, supplementary tables, the public-input vignette and figure verification, reviewed all outputs and is responsible for the paper.

## Additional files

**Additional file 1.** The concise supplement (`scRL3-additional-file-1.pdf`, A1–A9, with attached archive `scRL3-supporting-records.zip`) summarises input SHA-256 hashes and the public-input vignette (A1), cohort-level validation and the CREST guard (A2), exploratory robustness checks (A3), absolute errors and calibration mechanism (A4), re-thinning diagnostic summary (A5), common-outcome GA-w versus TMD-w comparisons (A6), study-level uncertainty and search comparisons (A7), day-9 IV4 library annotations (A8), and protocol deviations D1–D4, prior exposure, and the archive index (A9; archiving multi-page per-fate TSVs and verbatim logs). [Supplement](ADDITIONAL_FILE_1.md) · [Public-input vignette](PUBLIC_VIGNETTE.md)

## References

- Banisch R, Trstanova Z, Bittracher A, Klus S, Koltai P. Diffusion maps tailored to arbitrary non-degenerate Itô processes. Applied and Computational Harmonic Analysis. 2020, 48(1), 242–265. [DOI](https://doi.org/10.1016/j.acha.2018.05.001)

- Biddy BA, Kong W, Kamimoto K, Guo C, Waye SE, Sun T, et al. Single-cell mapping of lineage and identity in direct reprogramming. Nature. 2018, 564(7735), 219–224. [DOI](https://doi.org/10.1038/s41586-018-0744-4)

- Gao M, Barile M, Chabra S, Haltalli M, Calderbank EF, Chao Y, et al. CLADES: a hybrid NeuralODE-Gillespie approach for unveiling clonal cell fate and differentiation dynamics. Nature Communications. 2025, 16(1), 8174. [DOI](https://doi.org/10.1038/s41467-025-63150-6)

- Haghverdi L, Büttner M, Wolf FA, Buettner F, Theis FJ. Diffusion pseudotime robustly reconstructs lineage branching. Nature Methods. 2016, 13(10), 845–848. [DOI](https://doi.org/10.1038/nmeth.3971)

- Horvitz DG, Thompson DJ. A Generalization of Sampling Without Replacement from a Finite Universe. Journal of the American Statistical Association. 1952, 47(260), 663–685. [DOI](https://doi.org/10.1080/01621459.1952.10483446)

- Jiang J, Ye X, Kong Y, Guo C, Zhang M, Cao F, et al. scLTdb: a comprehensive single-cell lineage tracing database. Nucleic Acids Research. 2025, 53(D1), D1173–D1185. [DOI](https://doi.org/10.1093/nar/gkae913)

- Jindal K, Adil MT, Yamaguchi N, Yang X, Wang HC, Kamimoto K, et al. Single-cell lineage capture across genomic modalities with CellTag-multi reveals fate-specific gene regulatory changes. Nature Biotechnology. 2024, 42(6), 946–959. [DOI](https://doi.org/10.1038/s41587-023-01931-4)

- Klein D, Palla G, Lange M, Klein M, Piran Z, Gander M, et al. Mapping cells through time and space with moscot. Nature. 2025, 638(8052), 1065–1075. [DOI](https://doi.org/10.1038/s41586-024-08453-2)

- Lange M, Bergen V, Klein M, Setty M, Reuter B, Bakhti M, et al. CellRank for directed single-cell fate mapping. Nature Methods. 2022, 19(2), 159–170. [DOI](https://doi.org/10.1038/s41592-021-01346-6)

- Liu Y, Liu Q, Wang W, Liu J, Wang Y, Zhang W. LineageFlow: growth-corrected state dynamics for probabilistic cell-fate prediction. bioRxiv preprint. 2026. [DOI](https://doi.org/10.64898/2026.10.17.759846)

- Pellin D, Loperfido M, Baricordi C, Wolock SL, Montepeloso A, Weinberg OK, et al. A comprehensive single cell transcriptional landscape of human hematopoietic progenitors. Nature Communications. 2019, 10(1), 2395. [DOI](https://doi.org/10.1038/s41467-019-10291-0)

- Rodriguez-Fraticelli AE, Weinreb C, Wang S-W, Migueles RP, Jankovic M, Usart M, et al. Single-cell lineage tracing unveils a role for TCF15 in haematopoiesis. Nature. 2020, 583(7817), 585–589. [DOI](https://doi.org/10.1038/s41586-020-2503-6)

- Saerens M, Latinne P, Decaestecker C. Adjusting the Outputs of a Classifier to New a Priori Probabilities: A Simple Procedure. Neural Computation. 2002, 14(1), 21–41. [DOI](https://doi.org/10.1162/089976602753284446)

- Schiebinger G, Shu J, Tabaka M, Cleary B, Subramanian V, Solomon A, et al. Optimal-Transport Analysis of Single-Cell Gene Expression Identifies Developmental Trajectories in Reprogramming. Cell. 2019, 176(4), 928–943.e22. [DOI](https://doi.org/10.1016/j.cell.2019.01.006)

- Setty M, Kiseliovas V, Levine J, Gayoso A, Mazutis L, Pe’er D. Characterization of cell fate probabilities in single-cell data with Palantir. Nature Biotechnology. 2019, 37(4), 451–460. [DOI](https://doi.org/10.1038/s41587-019-0068-4)

- Sutton RS, Barto AG. Reinforcement Learning: An Introduction. 2nd ed. MIT Press, 2018. ISBN 9780262039246. [Publisher](https://mitpress.mit.edu/9780262039246/reinforcement-learning/)

- Weiler P, Lange M, Klein M, Pe’er D, Theis F. CellRank 2: unified fate mapping in multiview single-cell data. Nature Methods. 2024, 21(7), 1196–1205. [DOI](https://doi.org/10.1038/s41592-024-02303-9)

- Weinreb C, Rodriguez-Fraticelli A, Camargo FD, Klein AM. Lineage tracing on transcriptional landscapes links state to fate during differentiation. Science. 2020, 367(6479), eaaw3381. [DOI](https://doi.org/10.1126/science.aaw3381)

- Weinreb C, Wolock S, Tusi BK, Socolovsky M, Klein AM. Fundamental limits on dynamic inference from single-cell snapshots. Proceedings of the National Academy of Sciences. 2018, 115(10), E2467–E2476. [DOI](https://doi.org/10.1073/pnas.1714723115)

- Wolf FA, Angerer P, Theis FJ. SCANPY: large-scale single-cell gene expression data analysis. Genome Biology. 2018, 19(1), 15. [DOI](https://doi.org/10.1186/s13059-017-1382-0)

- Xie L, Liu H, You Z, Wang L, Li Y, Zhang X, et al. Comprehensive spatiotemporal mapping of single-cell lineages in developing mouse brain by CRISPR-based barcoding. Nature Methods. 2023, 20(8), 1244–1255. [DOI](https://doi.org/10.1038/s41592-023-01947-3)

- Zhu X, Ghahramani Z, Lafferty J. Semi-supervised learning using Gaussian fields and harmonic functions. Proceedings of the Twentieth International Conference on Machine Learning. AAAI Press, 2003, 912–919. [Proceedings](https://ocs.aaai.org/Library/ICML/2003/icml03-118.php)

## Figure legends

**Figure 1. Design-weighted graph absorption under terminal population thinning.** (a) Controlled random thinning keeps a fraction f = 0.2 of one terminal population (E_1), shifting unweighted graph absorption (GA); design-weighted graph absorption (GA-w) weights retained E_1 cells by m = 1/f = 5 relative to unthinned cells (m = 1), whereas the uniform twin removes the same total cell count at random. (b) Weights enter principal components, weight-cut neighbour lists and transition probabilities; ablation shows that weighting the transition walk is essential (e_S = 0.184 alone; 0.041 combined) and extends to CellRank 2. (c) Over repeated draws (R = 6), mean squared deviation from the full snapshot decomposes into squared shift C and draw variance N, defining e_S and q evaluated alongside clonal skill loss K under joint protocol rules. [Figure 1 HTML viewer](figures/Fig1_schematic_overview.html)

**Figure 2. Thinning distortion, graph recovery and clonal skill across cohorts under exact and protocol-locked approximate neighbour search.** (a) Mean total variation between one thinned draw's fate shares and the full snapshot's across all seven datasets for GA, GA-w and the uniform twin; dots are single thinned fates, and CREST (approximate guard failed) and the non-longitudinal transplant cohort are drawn open. (b–d) Residual excess squared shift (e_S), added noise per unit of shift removed (q) and clonal skill loss (K) with 95% intervals for the single-thread exact reference (orange circles) and protocol-locked four-thread approximate analysis (grey squares). Summary rows give equal-cohort and equal-study means with one-sided 95% upper limits [in brackets]; both clonal-skill upper limits exceed the 0.02 margin (Additional file 1, A7). [All-figure HTML gallery](figures/scRL3-figures.html)

**Figure 3. Residual graph shift and added noise under changes to the thinning design.** Mean over the six datasets and one-sided 95% upper limit of e_S (a) and q (b), for exact neighbours (E1), weights 0.5 to 1.5 times the true ones with the retention varied (E2) and at a fixed retention of 0.2 (E13), f = 0.1 and 0.5 (E3), purities 0.9 and 0.8 (E4), gates with maturing cells weighted by label or by gate (E5), and genes chosen on the kept cells (E11); rule limits dashed.

**Figure 4. Weighting the walk and comparing the weighted methods on a common outcome.** (a) Residual excess squared shift (e_S) and added noise per unit of shift removed (q) for GA and two CellRank 2 kernels. (b) Residual shift for the weighting components, their combinations and TMD. Each family uses its own unweighted graph, twin and unthinned target. The grey line at one indicates that the entire excess shift remains. In (a–b), points and intervals describe datasets. Bars give the counted-dataset mean and hatching extends to its one-sided 95% upper limit. (c) Raw clonal Brier error for weighted GA minus weighted TMD on 234 matched draws (6 cohorts, 4 studies). Negative values favour weighted GA. Lines give pointwise 95% paired clone-bootstrap intervals conditional on the draws, and equal-cohort and equal-study means are shown at the bottom (equal-study interval −0.02704 to +0.00011; Additional file 1, A6 and A7).

**Figure 5. Clonal calibration, the re-thinning diagnostic and prospective physical-sort power requirements.** (a) Calibration in the large per fate (mean estimated minus mean observed share over clones) for GA, GA-w and unthinned GA on cord blood and iEP, annotated with each fit's clonal skill (Additional file 1, A4). (b) Single-sample diagnostic q̂ from re-thinning one sample against q measured on the five held-out draws for the 34 paired fates; dashed lines lie at 1, the bottom strip holds q̂ < 0, and CREST GLUBM2 (q̂ undefined, q = 3.74) is omitted (Additional file 1, A5). (c) Joint probability of meeting both rule K clauses as a function of independent evaluable specimens across assumed between-specimen standard deviations at zero true mean loss (left) and sensitivity to non-zero true mean losses (right).

## Table 1. Datasets

Each dataset enters as a snapshot of at most 12,000 cells. Fates are end states with at least 30 cells in the snapshot. Scored cells are early cells whose clones have later end-state cells, outside the held-out quarter of clones; scored clones are the clones of the scored cells. The non-longitudinal transplant cohort is evaluated separately.

| Dataset | System | Barcoding; early and later times | Data | Fates | Scored cells | Scored clones |
|---|---|---|---|---|---|---|
| In vivo [Weinreb 2020] | Mouse haematopoiesis, transplant | LARRY; day 2 before transplant; days 9 and 16 | GEO GSM4185643 | 8: B, Baso, DC, Ery, Mono, NK, Neu, T | 479 | 338 |
| Cytokine [Weinreb 2020] | Mouse haematopoiesis, culture in four media | LARRY; day 2; days 4 and 6 | GEO GSM4185644 | 8: Ba, Er, Ma, Mk, Mo, Neu, cDC, pDC1 | 933 | 622 |
| LSK [Jindal 2024] | Mouse haematopoiesis, culture | CellTag-multi; day 2.5; day 5 | scLTdb | 7: Baso/Eos, Ccr7_DC, Ery/Meg, Lym, Mono, Neutro, pDC | 395 | 337 |
| iEP [Jindal 2024] | Mouse fibroblast-to-iEP reprogramming | CellTag-multi; day 3; days 12 and 21 | scLTdb | 2: reprogramming, dead-end | 668 | 240 |
| CREST [Xie 2023] | Mouse ventral midbrain | CREST; cells at E11.5; their sisters after 7 days as organoids | scLTdb | 11: DA, five GABAergic and five glutamatergic classes | 900 | 390 |
| Cord blood [Gao 2025] | Human cord-blood CD34+ cells, culture | LARRY at day 0; day 3; days 10 and 17 | GEO GSE276896; figshare 27908142 | 3: Mast cell, Monocyte, DC | 81 | 66 |
| Transplant [Rodriguez-Fraticelli 2020] | Mouse haematopoiesis, LT-HSC transplant | One harvest at 16–24 weeks; clone-mates in the same sample | scLTdb | 6: GM, Mk, Ery, Ba, preDC, preB | 5,998 | 144 |
