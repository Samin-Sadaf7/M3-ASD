# FedSS-ASD (v2): final idea, flaw audit, fixes, novelty and reflection log

Target: ICIICE 2027, Track 1 (Distributed and Federated Learning; Cloud-Edge AI Orchestration), secondary Track 2 (Trustworthy AI). Submission deadline 27 Dec 2026.

---------------------------------------------------------------------------------------------------

## 1. Flaws found in v1 (code, method and paper)

Evidence comes from the v1 Colab run (QUICK settings), the v1 code, and re-analysis of `fl_predictions.csv`.

| # | Flaw | Evidence | Severity |
|---|---|---|---|
| F1 | **Pooled AUC rewards separating sites.** ASD fraction ranges 0.30 to 0.64 across sites, and a site-only probe reaches AUC 0.58, so a model that scores whole sites higher gains pooled AUC without learning anything within a site. | Re-scoring v1 predictions with **site-stratified AUC** changes the conclusions: pooled-trained MLP 0.671 → 0.635, FedAvg 0.686 → 0.697, site-local 0.672 → 0.682. The paper's "FL matches pooled" partly reflected the metric. | High |
| F2 | **The pooled reference was mistuned.** It trained for a fixed 30 epochs with no validation (ECE 0.28, over-confident), while FL ran 20 rounds. A "reference" that underperforms FL is not an upper bound. | Table 2 of the paper | High |
| F3 | **The "site-local" baseline was not local.** It used the globally screened edges and global standardisation, so it already benefited from federation. | `run_fl_experiments`: local models consume `Xs` built from `federated_screening` | Medium |
| F4 | **Statistical power.** One seed, 20 rounds, new-site evaluation on only the 5 largest sites (selected by size), subject-level bootstrap with 200 resamples. Subject bootstrap ignores between-site variance, which is exactly what a new-site claim depends on. | Paper Sec. IV | High |
| F5 | **No model selection rule.** FL reported the last round; pooled used fixed epochs; methods were not tuned the same way. | Code | Medium |
| F6 | **Motion confound unaddressed.** FD differs by group (p = 8e-5), and the motion probe reaches AUC 0.58–0.60. The v1 FL scores correlate with FD *within controls* (Spearman 0.13 for FedAvg, 0.16 for site-local). | Re-analysis of v1 predictions | High |
| F7 | **Privacy claim overstated.** "Federated screening reveals only aggregate statistics" is weak: per-site, per-class means of 19,900 edges from sites with 5–6 subjects per class are close to individual-level disclosure. The DP study was client-level (protects a whole site, not a subject), used 19 clients (huge noise per client), and gave no ε. | CMU: 6 ASD / 5 TD | High |
| F8 | **Explanation-consistency metric had no null.** Gradient×input ranks are driven partly by input magnitudes, and they were computed on test sets of 3–35 subjects. ρ = 0.59 has no reference value. | Paper Fig. 5 | Medium |
| F9 | **PPA-Net compared at a budget where it had not converged.** Conclusions about the transformer depend on the 20-round budget. | Fig. 3(b) | Low (now appendix) |
| F10 | **QUICK-mode outputs were written up as paper results.** | Config | Process |

---------------------------------------------------------------------------------------------------

## 2. Fixes in the evaluation (apply to every method)

1. **Primary metric: site-stratified AUC.** Only (ASD, control) pairs from the same site (and repeat) are compared:
   AUC_strat = Σ_s U_s / Σ_s n1_s n0_s, where U_s is the Mann–Whitney statistic at site s. Pooled AUC is reported as secondary.
2. **Site-cluster bootstrap CIs.** Whole sites are resampled. Because AUC_strat is a ratio of per-site sums, the bootstrap reuses the per-site (U_s, P_s) and runs in milliseconds. The fast path was verified against a direct implementation.
3. **Paired differences** between methods on the same subjects, with site-cluster bootstrap CIs. A claim is made only when the CI excludes 0.
4. **Repeated in-federation splits** (5 repeats) and **all 20 leave-one-site-out folds** for FedSS. QUICK mode limits only the slow neural baselines.
5. **Same selection rule for every neural method:** validation BCE on a 15% split inside each training site. FL picks the round federatedly, using (sum of BCE, n) per site. Pooled and site-local models use early stopping on the same rule.
6. **A truly local baseline:** screening, standardisation and validation all come from the site's own data.
7. **Motion diagnostics:** Spearman(score, FD) within each class after ranking within site, and AUC stratified by site × FD tercile.
8. **Balanced decisions:** a prior-free score with threshold 0 for BAcc. Calibration is reported separately (ECE).

---------------------------------------------------------------------------------------------------

## 3. The method: FedSS (one-shot sufficient-statistic federated learning)

All maps marked *public* are data-independent and cost no privacy budget or communication.

**Step 0: public feature map.**
x ∈ R^19,900 (Fisher-z edges) → z = R^T x / ||R^T x||, where R ∈ {±1/√K}^{E×K} is a Rademacher Johnson–Lindenstrauss matrix from a shared seed (Achlioptas 2003). Public covariates c = [age/65, sex, FD] are clipped to [0, 1].

**Step 1: federated, prevalence-adjusted harmonisation (one upload per site).**
Model z_i = α_{s(i)} + B^T c_i + γ y_i + ε_i, with design d_i = [onehot(s_i), c_i, y_i].
Each site sends A_k = Σ d d^T and C_k = Σ d z^T (only its own non-zero block). The server solves
Θ = (Σ_k A_k + λI)^{-1} Σ_k C_k exactly.

*Why y is in the design (math trick 1).* Without y, the site centre is α̂_s = z̄_s = α_s + γ π_s. It absorbs the site's ASD fraction π_s, so harmonisation erases part of the disease signal by different amounts at different sites. With y in the design, α̂_s estimates α_s itself: the prevalence-adjusted centre. Motion, age and sex effects (B) are likewise estimated conditional on diagnosis, so removing them does not remove the diagnosis-related part of FD. This is the same principle as ComBat with a biological covariate, done here in closed form inside the federated protocol.

The residual is r = (z − α_s − B^T c) / ||·||. Note that γ y is *not* removed.

**Step 2: shrinkage LDA from one more upload.**
Each site sends N_c, S_c = Σ_{y=c} r and Q = Σ r r^T (upper triangle). The server computes μ_c = S_c/N_c and W = Q − Σ_c N_c μ_c μ_c^T.
*Math trick 2:* Oracle-Approximating Shrinkage (Chen et al. 2010) depends only on tr(Σ̂), tr(Σ̂²) and n. The server therefore computes the optimal shrinkage from the aggregated scatter with **zero extra communication**: Σ̃ = (1−ρ)Σ̂ + ρ (tr Σ̂ / K) I, then w = Σ̃^{-1}(μ_1 − μ_0) and b = −w^T(μ_0+μ_1)/2.
*Exactness:* the federated w equals the pooled-data estimator to numerical precision. This is checked on the real data in the notebook (relative difference ~1e-16 in the plumbing test), and the shrinkage is checked against scikit-learn's `oas`.

**Step 3: onboarding an unlabeled new site (math trick 3, joint MAP-EM).**
A new site knows B and γ but has no labels. Its centre and its ASD prevalence are coupled: α_new = E[z − B^T c] − γ π_new. Iterate:
- r_i = unit(z_i − B^T c_i − α_new(π))
- p_i = σ(w^T r_i + b + logit π)
- π ← (Σ p_i + κ π_train) / (n + κ)   (Beta prior with κ = 20 pseudo-subjects)

This is the Saerens–Latinne–Decaestecker (2002) label-shift EM coupled with the harmonisation intercept. The Beta prior keeps a weak classifier or a small batch from driving π to an extreme. Plain EM did exactly that in testing (0.05 and 0.77 on a no-signal check). Onboarding needs no upload and no labels; the site only downloads (w, b, B, γ).

**Step 4: subject-level differential privacy with sensitivity 1 by construction (math trick 4).**
||z|| = ||r|| = 1 by normalisation, and ||d/√5|| ≤ 1 because every design entry lies in [0, 1]. So each of the five released blocks (A, C, N, S, Q) has L2-sensitivity at most 1 under add/remove-one-subject. Nothing has to be tuned on the data to clip. Each site adds N(0, σ²/n_sites) to its upload, so the aggregate behind secure aggregation carries N(0, σ²). The run is ρ = 5/(2σ²)-zCDP and hence (ε, δ)-DP with ε = ρ + 2√(ρ ln(1/δ)) (Bun & Steinke 2016). This is inverted in closed form to get σ for a target ε. Because there are only two rounds, there is no multi-round composition penalty.
*Privacy-utility geometry:* noise in Σ̂ grows like σK/n while the signal does not grow with K. So the best K under DP is small, and the ε × K grid is reported as a result. K = 1000 (no DP) and K_DP = 32 (new-site DP) were fixed before seeing results; the grids are sensitivity analyses, not tuning.

**Step 5: secure aggregation.** Pairwise-mask aggregation in Z_{2^64} with fixed-point encoding (Bonawitz et al. 2017, simulated). The notebook checks that the masked sum equals the plain sum and that a single masked upload is uncorrelated with the truth.

**Step 6: edge package.** For one site: w, b, its own α (a new site estimates its own), B, γ = 6K + 1 parameters (24 KB fp32 at K = 1000; int8 per-tensor quantisation is checked for AUC change), plus the projection, either regenerated from the public seed or shipped bit-packed (E·K/8 bytes = 2.5 MB at K = 1000). The `fedss_screen` variant replaces R with K screened edges (12 KB) but is **not** DP-compatible. Scoring costs one 19,900 × K projection, about a millisecond on a CPU.

---------------------------------------------------------------------------------------------------

## 4. What is new, and what is not (positioning)

Not new, and cited as prior work:
- One-shot federated linear models from sufficient statistics with exact recovery (one-shot federated ridge regression, arXiv 2601.08216, 2026).
- Closed-form one-shot Gaussian heads (NB/LDA/QDA) from per-class moments (GH-OFL, arXiv 2602.01186, 2026).
- Federated site harmonisation from summary statistics (distributed ComBat, Chen et al., NeuroImage 2022; decentralized ComBat, Bostami et al., Front. Neurol. 2022).
- DP one-shot inference from site summaries (Hanada et al., arXiv 2604.00410, 2026, site-level DP).

Claimed contributions (scoped):
1. **Diagnosis-preserving harmonisation of an unlabeled, unseen site**, by joint MAP-EM over the site intercept and the site's ASD prevalence. Distributed ComBat preserves biological covariates for sites whose covariates are known; a new hospital's diagnoses are exactly what is unknown.
2. **Subject-level DP with sensitivity 1 by construction** for a two-round harmonise-then-classify pipeline (public JL + spherical normalisation + bounded public covariates), with closed-form zCDP accounting and an ε × K privacy-utility map.
3. **An evaluation protocol for multi-site FL that cannot be gamed by site prevalence**: site-stratified AUC, site-cluster bootstrap, paired differences, motion diagnostics. Re-scoring the v1 results shows that the protocol changes conclusions.
4. Systems comparison on 20 real non-IID clinical sites: 2 rounds vs 60, bytes, dropout tolerance (an offline site uploads later; nothing has to be synchronised), and edge package size.

---------------------------------------------------------------------------------------------------

## 5. Reflection log (problems found in my own v2 changes, and the fixes)

| Round | Problem in the new design | Fix |
|---|---|---|
| R1 | Claimed the linear model "folds" into one 19,900-vector; false because of the two normalisations | Replaced with an honest edge package (seed or bit-packed R plus 6K+1 params) |
| R1 | QUICK mode still evaluated only 5 largest held-out sites (re-introducing F4) | FedSS always uses all 20 sites; only neural baselines are trimmed in QUICK |
| R1 | Onboarding cannot change within-site AUC (a common shift moves all scores at a site equally, except through normalisation) | Onboarding is evaluated on BAcc, ECE and prevalence error, not AUC |
| R1 | Plain EM unstable with a weak classifier (prevalence driven to 0.05 / 0.77) | MAP-EM with Beta prior (κ = 20) |
| R1 | DP noise swamps a 1000-dim scatter (noise ∝ σK, signal ∝ n) | Separate DP grid over K; pre-specified K_DP = 32 |
| R1 | Gain could come from preprocessing rather than the classifier | Ablation: FedAvg MLP on FedSS-adjusted inputs |
| R2 | Edge size counted every site's intercept | Per-site package counts only its own α |
| R2 | Bootstrap too slow for 60 method groups | Exact per-site-sum bootstrap (verified against direct version) |
| R2 | Novelty overlaps with 2022–2026 prior work | Contributions re-scoped (Sec. 4) with explicit citations |

**Remaining limitations (state them in the paper):**
- γ is assumed common across sites (one diagnosis effect).
- LDA calibration depends on the Gaussian model, so ECE is reported and a federated temperature fit is left for future work.
- Distributed DP assumes honest sites and no dropout during secure aggregation.
- The site-cluster bootstrap with 20 sites can under-cover.
- FIQ is not adjusted (it is part of the phenotype), and ABIDE is 83.5% male.
- A cohort-level AUC near 0.7 is far from clinical use: the system is decision support only.

---------------------------------------------------------------------------------------------------

## 6. Hypotheses (each with its falsifying result)

| H | Claim | Supported only if |
|---|---|---|
| H1 | Prevalence-adjusted harmonisation improves within-site discrimination | Δ AUC_strat (fedss_full − fedss_no_adjust) and (fedss_full − fedss_no_y) have CIs above 0 |
| H2 | One-shot FedSS is at least as good as iterative FL at a fraction of the rounds | Δ AUC_strat (fedss_full − nn_fedavg) CI lower bound > −0.02 (non-inferiority margin, fixed now) |
| H3 | Motion dependence is reduced | \|ρ(score, FD \| TD)\| smaller for fedss_full than nn_fedavg; FD-stratified AUC not lower than site-stratified AUC by more than 0.02 |
| H4 | MAP-EM onboarding improves calibration at unseen sites | ECE(em) < ECE(mean) < ECE(noadapt) and prevalence MAE(EM) < MAE(training prior) |
| H5 | Useful accuracy at a meaningful privacy level | AUC_strat CI at ε = 4 above 0.6 for some K in the pre-registered grid; report the whole grid |

---------------------------------------------------------------------------------------------------

## 7. Paper changes (when the v2 results are in)

- **Title:** *FedSS-ASD: One-Shot, Privacy-Accountable Federated Learning with Label-Shift-Aware Site Onboarding across 20 fMRI Sites*.
- Methods section = Sec. 3 above, with Algorithm 1 replaced by the two-round protocol.
- Main table: in_fed and new_site, site-stratified AUC with site-cluster CIs, plus a paired-difference table.
- **Figures:**
  - (1) protocol diagram
  - (2) forest plots
  - (3) AUC vs uplink MB and rounds
  - (4) ε × K privacy map
  - (5) onboarding (BAcc/ECE + prevalence scatter)
  - (6) motion diagnostics
- Keep v1 neural FL results only as baselines (re-run with the fixed protocol).
- Report the v1 → v2 metric change (F1) in one sentence as motivation for the evaluation protocol.

## 8. References (new in v2)

- Achlioptas D. (2003). Database-friendly random projections. *J. Computer and System Sciences* 66(4).
- Chen Y., Wiesel A., Eldar Y. C., Hero A. O. (2010). Shrinkage algorithms for MMSE covariance estimation. *IEEE Trans. Signal Processing* 58(10). (OAS)
- Saerens M., Latinne P., Decaestecker C. (2002). Adjusting the outputs of a classifier to new a priori probabilities. *Neural Computation* 14(1).
- Bun M., Steinke T. (2016). Concentrated differential privacy: simplifications, extensions, and lower bounds. *TCC*.
- Bonawitz K. et al. (2017). Practical secure aggregation for privacy-preserving machine learning. *ACM CCS*.
- Johnson W. B., Lindenstrauss J. (1984). Extensions of Lipschitz mappings into a Hilbert space. *Contemp. Math.* 26.
- Durrant R. J., Kabán A. (2010). Compressed Fisher linear discriminant analysis. *KDD*.
- Fortin J.-P. et al. (2018). Harmonization of cortical thickness measurements across scanners and sites. *NeuroImage* 167. (ComBat for neuroimaging)
- Chen A. A. et al. (2022). Privacy-preserving harmonization via distributed ComBat. *NeuroImage* 248, 118822.
- Bostami B. et al. (2022). A decentralized ComBat algorithm and applications to functional network connectivity. *Front. Neurol.* 13, 826734.
- Alsulaimawi Z. (2026). One-shot federated ridge regression: exact recovery via sufficient statistic aggregation. arXiv:2601.08216.
- Turazza F., Picone M., Mamei M. (2026). The Gaussian-head OFL family: one-shot federated learning from client global statistics. arXiv:2602.01186.
- Hanada K., Shimokawa T., Maruo K. (2026). Differentially private one-shot federated inference for linear mixed models via lossless likelihood reconstruction. arXiv:2604.00410.
