# ICIICE 2027 paper plan: FedEdge-ASD

**Deadline: 27 Dec 2026 (end of day, PKT).** Conference 27–28 Mar 2027, Dubai. The submission page does not state a page limit or template. The 2026 edition was published by IEEE (catalog CFP264BC-POD), so prepare an **IEEE conference template, 6 pages**, and confirm the limit in the call for papers before formatting.

## 1. Track and topic mapping

| Track | Topic | What in the paper covers it |
|---|---|---|
| **1 (primary)** | Distributed and Federated Learning | 20 real ABIDE sites as non-IID clients; FedAvg / FedProx / FedBN / compressed FedAvg / DP-FedAvg |
| 1 | Cloud-Edge AI Orchestration | cloud aggregator + edge clients; client dropout per round; federated feature screening; int8 ONNX edge model with measured latency |
| 1 | Advanced Signal Processing for Communication and AI | top-k sparsification + 8-bit quantisation of updates with error feedback; accuracy-vs-MB curves |
| 2 (secondary) | Explainable AI; Trustworthy AI | per-site explanation consistency; client-level DP; per-site fairness spread |
| 3 (secondary) | Intelligent Systems in Healthcare | autism screening support on real multi-site fMRI |

Select Track 1 on submission. Put "federated learning", "edge AI", "communication efficiency", "non-IID", "fMRI" in the keywords.

## 2. Working title

**FedEdge-ASD: Communication-Efficient Federated Learning across Real Acquisition Sites with an Int8 Edge Model for Autism Screening Support**

## 3. Positioning against prior work (be explicit in Related Work)

Federated learning on ABIDE is **not new**, so the paper must not claim it is:
* Li et al. (2020), *Medical Image Analysis*: privacy-preserving FL with domain adaptation on ABIDE; code at github.com/xxlya/Fed_ABIDE.
* Zhang et al. (2025), DAFed, arXiv:2502.01885: domain-adversarial FL with feature disentanglement on ABIDE and ADNI.
* FedHNN (2023), *npj Mental Health Research*: multimodal hypergraph FL on ABIDE.

**The gap this paper fills is systems-level, which is what Track 1 rewards:**
1. Accuracy is reported **against bytes communicated**, not only against rounds.
2. Clients **drop out** of rounds (offline edge nodes), as in real deployments.
3. **Onboarding an unseen site** (leave-one-site-out across all 20 sites) is the headline deployment metric.
4. The edge model is **exported, quantised to int8 and measured** (size, latency, AUC change).
5. **Federated feature screening**: edge selection and standardisation from exact pooled sums, with the bytes counted.
6. **Explanation consistency across clients**, a trust measure rarely reported for FL.

Each component is known on its own. The claim is the integrated, measured cloud-edge evaluation on naturally non-IID clinical sites. State that plainly; reviewers respect it.

## 4. Contributions (draft wording)

1. A cloud-edge federated pipeline in which 20 real fMRI sites train a compact screening model without sharing subjects, including exact federated feature screening.
2. A communication-accuracy study of FedAvg, FedProx, FedBN and sparsified-quantised FedAvg under client dropout, with both in-federation and unseen-site evaluation.
3. Measured edge deployment: int8 ONNX model size, CPU latency and AUC change.
4. A trust analysis: privacy-utility under client-level DP, per-site fairness spread, and cross-site explanation consistency.
5. Open, Colab-runnable code using only public data.

## 5. Abstract skeleton (fill numbers only from your runs)

> Multi-site neuroimaging could improve autism screening models, but sites cannot freely share data. We treat the 20 acquisition sites of ABIDE I (N = [__] after quality control) as federated clients with naturally non-IID data and study a cloud-edge pipeline: a compact [__]-parameter model is trained with FedAvg, FedProx, FedBN and a sparsified, 8-bit FedAvg, with clients missing [10]% of rounds. On held-out subjects at participating sites, [best method] reaches AUC [__ ± __] versus [__] for site-local training and [__] for pooled (centralised) training, while compressed updates reduce uplink traffic by [__]×. On sites that never joined training, AUC is [__]. The int8 edge model is [__] KB with [__] ms CPU latency and an AUC change of [__]. We also report client-level differential privacy trade-offs and cross-site explanation consistency. Code runs on free cloud notebooks with public data only.

## 6. Paper structure (6 pages)

| Section | Length | Content |
|---|---|---|
| I. Introduction | 0.75 p | data-sharing barrier, non-IID sites, deployment needs, contributions |
| II. Related work | 0.5 p | FL on ABIDE (3 papers above), communication-efficient FL, FedBN, edge quantisation |
| III. System | 1.25 p | Fig. 1 architecture (cloud aggregator, 20 edge clients, federated screening, compression, int8 export); models; algorithms |
| IV. Setup | 0.5 p | data, clients table (non-IID stats), protocols, metrics, compute |
| V. Results | 2 p | Table I main AUC (in_fed / new_site) + MB/round; Fig. 2 AUC vs MB; Fig. 3 per-site spread; Table II int8 edge; DP sweep (small table or inline) |
| VI. Discussion and limits | 0.5 p | not diagnostic; preprocessing cost excluded from latency; DP epsilon not computed unless accountant run; ABIDE is male-skewed |
| VII. Conclusion | 0.25 p | |

Notebook outputs map directly: `table_main.tex` → Table I, `fig_comm_*.png` → Fig. 2, `fig_sites_*.png` → Fig. 3, `edge_int8.csv` → Table II, `fl_dp_sweep.csv`, `clients_table.csv`.

## 7. 13-day schedule

| Dates (Dec) | Task |
|---|---|
| 14–15 | Run notebook with `QUICK = True`; fix anything environment-specific. Start `QUICK = False` run (keep `USE_DRIVE = True`) |
| 16–17 | Full run finishes; if Colab time is short, set `fl_archs_in = ("student",)` and run PPA in a separate session |
| 18 | Optional: Opacus RDP accountant for the DP sweep to report epsilon |
| 19–21 | Write III (system) and IV (setup); draw Fig. 1 |
| 22–23 | Write V from the CSVs; II related work |
| 24 | Intro, abstract, conclusion |
| 25 | Internal read by your advisor/peer; check every number against the CSVs |
| 26 | Format, page limit, references, PDF check |
| 27 | Submit before end of day PKT (= 1 h later in Dhaka) |

## 8. Risks and fallbacks

* **Results are modest** (ABIDE LOSO is typically around AUC 0.65–0.72). That is fine for Track 1: the contribution is the communication / deployment trade-off, not record accuracy.
* **FL ≈ centralised or ≈ local-only.** Still reportable: it quantifies what collaboration buys per megabyte.
* **Colab runtime limits.** Results are saved to Drive after each part; Part 3 and Part 4 can be skipped.
* **DP hurts a lot with only 20 clients.** Expected (noise is divided by the number of clients). Report it as a finding.

## 9. Datasets to cite

* Di Martino A. et al. (2014). The autism brain imaging data exchange. *Molecular Psychiatry* 19, 659–667.
* Craddock C. et al. (2013). The Neuro Bureau Preprocessing Initiative. *Frontiers in Neuroinformatics*.
* (Optional Part 4) Cilia F. et al. (2022). Eye-Tracking Dataset to Support the Research on ASD. SDAIH workshop, doi:10.5220/0011540900003523.

## 10. Method references

* McMahan B. et al. (2017). Communication-efficient learning of deep networks from decentralized data. *AISTATS*.
* Li T. et al. (2020). Federated optimization in heterogeneous networks (FedProx). *MLSys*.
* Li X. et al. (2021). FedBN: federated learning on non-IID features via local batch normalization. *ICLR*.
* McMahan B. et al. (2018). Learning differentially private recurrent language models (DP-FedAvg). *ICLR*.
* Stich S. et al. (2018). Sparsified SGD with memory. *NeurIPS* (error feedback).
* Li X. et al. (2020). Multi-site fMRI analysis using privacy-preserving federated learning and domain adaptation: ABIDE results. *Medical Image Analysis* 65, 101765.
* Zhang Y. et al. (2025). A privacy-preserving domain adversarial federated learning for multi-site brain functional connectivity analysis. arXiv:2502.01885.
