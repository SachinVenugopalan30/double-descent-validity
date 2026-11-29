# Prior work: conformal prediction under corruption / distribution shift

Annotated bibliography. All arXiv IDs verified via the arXiv API. Grouped by role in our report.

---

## 1. Conformal prediction foundations

| Ref | Venue | Why we cite it |
|---|---|---|
| **Vovk, Gammerman, Shafer (2005)**, *Algorithmic Learning in a Random World* | Springer book | Origin of CP; exchangeability-based marginal coverage. Chapter 2 has the original non-exchangeability discussion we build on. |
| **Angelopoulos & Bates (2021/2023)**, *A Gentle Introduction to Conformal Prediction and Distribution-Free Uncertainty Quantification*, arXiv:2107.07511 | tech report | The notation and split-CP recipe we adopt (score → quantile → set). Section on "exchangeability is the only assumption" is the foil for our whole project. |
| **Angelopoulos, Bates, Malik, Jordan (2021)**, *Uncertainty Sets for Image Classifiers using Conformal Prediction*, arXiv:2009.14193 | ICLR 2021 | **APS** and **RAPS** scores. Our primary score family; the reference implementation we will port. Establishes the ImageNet/ResNet-152 + ImageNet-V2 protocol we mirror. |
| **Sadinle, Lei, Wasserman (2019)**, *Least Ambiguous Set-Valued Classifiers with Bounded Error Levels*, JASA 114(525) | JASA | **THR / LAC** score (1 − p̂(y|x)). Our other score family; gives the smallest sets in-distribution. |
| **Bates, Angelopoulos, Lei, Malik, Jordan (2021)**, *Distribution-Free, Risk-Controlling Prediction Sets*, arXiv:2101.02703 | JACM | Risk control framing; useful language for "coverage is a risk we can certify". |
| **Angelopoulos, Bates, Candès, Romano, Sesia (2022)**, *Learn then Test*, arXiv:2110.01052 | tech report | The multiple-hypothesis framing we use to justify reporting worst-class (group-conditional) coverage honestly rather than cherry-picking. |
| **Barber, Candès, Ramdas, Tibshirani (2021)**, *The limits of distribution-free conditional predictive inference*, arXiv:1903.04684 | Information and Inference | Impossibility of distribution-free *conditional* coverage → motivates why we report marginal + class-conditional + worst-class separately, and why corruption should hurt conditional coverage far more than marginal. |
| **Bian & Barber (2022)**, *Training-conditional coverage for distribution-free predictive inference*, arXiv:2205.03647 | EJS | Gives the correct $O(\sqrt{\log(1/\delta)/n})$ fluctuation of split-CP coverage — the "estimation term" in our decomposition. |

## 2. Conformal prediction without exchangeability (the theory spine)

| Ref | Venue | Why we cite it |
|---|---|---|
| **Tibshirani, Barber, Candès, Ramdas (2019)**, *Conformal Prediction Under Covariate Shift*, arXiv:1904.06019 | NeurIPS 2019 | Weighted CP: exact coverage if the likelihood ratio $w(x)=dP_{te}(x)/dP_{cal}(x)$ is known; approximate via estimated weights on unlabeled test inputs. **This is the theoretically correct repair for our setting**, and the interesting question is why it underperforms in practice (ratio estimation in 150k-d pixel space). |
| **Barber, Candès, Ramdas, Tibshirani (2023)**, *Conformal prediction beyond exchangeability*, arXiv:2202.13415 | Ann. Statistics 51(2) | The coverage-gap bound we test empirically: $\text{gap} \le \frac{\sum_i w_i\, d_{TV}(Z, Z^i)}{1 + \sum_i w_i}$ and its score-level refinement $\text{gap} \le \frac{\sum_i w_i d_{TV}(R(Z), R(Z^i))}{1+\sum_i w_i}$. We will measure both the bound and the realized gap, and show the score-level version is informative while the data-level version is vacuous at ImageNet scale. |
| **Gibbs & Candès (2022)**, *Adaptive Conformal Inference Under Distribution Shift*, arXiv:2106.00170 | ICLR 2022 | **ACI**: $\gamma_{t+1} = \gamma_t + \eta(\alpha - \text{err}_t)$. Valid average coverage under arbitrary shift, but only as a *time average over a stream*. Central contrast for us: ACI is the only method with a no-assumption guarantee, yet it cannot deliver per-batch coverage, which is exactly what an ImageNet-C evaluation measures. |
| **Bhatnagar, Wang, Xiong, Bai, Sra (2023)**, *Improved Online CP via Strongly Adaptive Online Learning*, arXiv:2302.07869 | ICML 2023 | Strongly-adaptive variant; fixes ACI's slow recovery at corruption-severity switches. We can cheaply add it as a "smarter ACI" row. |
| **Xu, Chen, Sun, Venkitasubramaniam (2025)**, *Wasserstein-regularized Conformal Prediction under General Distribution Shift*, arXiv:2501.13430 | preprint | Wasserstein (not TV) coverage-gap bound, with an explicit split of covariate vs. concept shift. Gives us a second, tighter bound family and a principled way to pick the inflation slack $\varepsilon$. |
| **Correia & Louizos (2025)**, *Non-exchangeable CP with Optimal Transport*, arXiv:2507.10425 | preprint | Uses **unlabeled target data** to bound the gap by an OT distance between score distributions. Attractive because ImageNet-C gives us unlimited unlabeled corrupted inputs. Direct competitor for "theory that works without labels". |
| **Joshi, Kiyani, Pappas, Hassani (2025)**, *Conformal Inference under High-Dimensional Covariate Shifts via Likelihood-Ratio Regularization*, arXiv:2502.13030 | preprint | Makes weighted CP workable when the ratio is estimated in high dimension (regularized/energy-based ratio). The state of the art for the repair we care about. |
| **Siahkali, Verma, Gupta (2026)**, *Coverage Guarantees for Pseudo-Calibrated CP under Distribution Shift*, arXiv:2602.14913 | preprint | Label-free ("pseudo-calibration") coverage lower bounds in terms of source loss + Wasserstein shift. This is the formal statement of the "you can't fix it with unlabeled data alone, but here's how close you get" impossibility we want to make precise. |
| **Zhou, Fathony, Nguyen, Sesia (2026)**, *Audited Conformal Prediction for Classification under Unknown Distribution Shift*, arXiv:2606.14909 | preprint | Uses a *small labeled target set* + an audit model for better conditional coverage. Frames the "how many target labels do we need?" axis, which we can measure directly as a curve. |

## 3. Empirical / benchmark work on CP under shift (closest competitors)

| Ref | Venue | Relation to us |
|---|---|---|
| **Kasa & Taylor (2023)**, *Empirically Validating Conformal Prediction on Modern Vision Architectures Under Distribution Shift and Long-tailed Data*, arXiv:2307.01088 | ICML 2023 workshop / preprint | **Closest prior work.** They evaluate CP+THR/APS/RAPS/temp-scaling/ConfTr on ImageNet-V2, ImageNet-A, ImageNet-R, ImageNet-Sketch, and **4 ImageNet-C corruptions only** (gaussian_noise, motion_blur, brightness, contrast — one per corruption family), calibration always on clean ImageNet val, 10 calibration-split trials. Findings: coverage collapses under shift for all methods; set sizes explode; long-tail classes worst. **Our delta:** all 15 corruptions × 5 severities (a severity axis they lack), a theory decomposition that predicts *where* the loss comes from, four repairs tested against their theory, the calibration-size ablation, and the 15×15 corruption-transfer matrix. |
| **Pitfalls of Conformal Predictions for Medical Image Classification**, arXiv:2506.18162 (2025) | preprint | Independent evidence that CP degrades under realistic image shift; supports our "this is systematic, not an artifact of one benchmark" framing. |
| **Wu, Jeong, Liu et al. (2025)**, *Filtering with Confidence: When Data Augmentation Meets Conformal Prediction*, arXiv:2509.21479 | preprint | Augmentation as a CP design choice. Directly relevant to our **augmented-calibration** repair (corrupt your own labeled calibration images with the same operator). |
| **Alijani & Najharan (2025)**, *WQLCP*, arXiv:2505.19587 | preprint | VAE reconstruction loss used both to scale scores and to reweight quantiles. A data-driven score-adaptation baseline we can cite and skip (VAE on ImageNet = out of scope). |
| **Split Conformal Prediction under Data Contamination**, arXiv:2407.07700 (2024) | preprint | Robust CP when a fraction of *calibration* points are outliers. Complementary failure mode (bad calibration vs. shifted test); we mention it to delimit scope. |
| **Conformal Calibration Transfer**, arXiv:2609.10737 (2026) | preprint | The only other paper we found that touches ImageNet-C in a CP context; uses paired source/target data. Different problem (transported calibration), so no overlap in claims. |

## 4. Corruption benchmark and robustness baselines

| Ref | Venue | Why |
|---|---|---|
| **Hendrycks & Dietterich (2019)**, *Benchmarking Neural Network Robustness to Common Corruptions and Perturbations*, arXiv:1903.12261 | ICLR 2019 | Defines the 15 corruptions, 5 severities, and **mCE** / relative mCE. Our data source and the accuracy-side axis we correlate against. |
| **Hendrycks et al. (2021)**, *The Many Faces of Robustness*, arXiv:2006.16241 | CVPR 2021 | ImageNet-R/A/Sketch; optional "natural shift" appendix if we want to show corruption results aren't an artifact of synthetic operators. |
| **Recht, Roelofs, Schmidt, Shlens (2019)**, *Do ImageNet Classifiers Generalize to ImageNet?*, arXiv:1902.10811 | ICML 2019 | ImageNet-V2; the mild-shift reference point. Useful as the "shift severity ≈ 0" anchor of our severity axis. |
| **Schneider, Rusak, Eck, Bringmann, Brendel, Bethge (2020)**, *Improving Robustness Against Common Corruptions by Covariate Shift Adaptation*, NeurIPS 2020 | NeurIPS 2020 | Batch-norm statistics adaptation to corrupted inputs — the standard *model-side* fix. Optional fifth repair: adapt the network instead of the conformal threshold. |
| **Wang, Shelhamer, Liu, Olshausen, Darrell (2021)**, *Tent: Fully Test-Time Adaptation by Entropy Minimization*, ICLR 2021 | ICLR 2021 | Cheap TTA baseline if we want the "adapt the model" arm. |

---

## Gap analysis (what our project adds)

1. **No severity axis in the CP literature.** Kasa & Taylor use one severity per corruption; the question "does the coverage gap grow monotonically with severity, and does it track mCE?" is unanswered. Our Lemma (see `theory-notes.md`) predicts it is *not* monotone in general, and that it decouples from accuracy — both are falsifiable, both are cheap to test with the data we already have to download.
2. **Nobody decomposes the observed gap into its estimation and shift terms** at ImageNet scale, so it is unknown whether the loss is a small-sample artifact (fixable with more calibration data) or structural (not fixable). Our prediction: **more calibration data does not help at all**, which is a sharp, counterintuitive, easily-verified claim.
3. **Repairs are evaluated in isolation, on different benchmarks, with different protocols.** We put weighted CP, corruption-augmented calibration, ACI, pseudo-label calibration, and slack-inflation of the threshold on one benchmark with one protocol, and score each against its own theoretical prediction (including when the prediction is "this should work but won't, because the weights are unestimable").
4. **No corruption-transfer structure.** The 15×15 matrix (calibrate on corruption $i$, test on corruption $j$) is new and cheap, and it directly answers "can I buy robustness by augmenting my calibration set, and do I need to match the corruption family?"
