# Alt A deep-dive — double descent, benign overfitting, and closed-form risk

Research note, 2026-11-28. Companion: `alternatives.md` (pivot assessment), `../prototypes/dd_prototype.py`.

---

## 1. Why this is a natural "statistical learning theory" project

The course catalog literally lists *probability distributions, supervised learning, complexity-regularized
estimation, generalization bounds* and the second half is *recent theoretical developments of deep neural
networks*. Double descent is the cleanest known counterexample to the classical bias–variance story, and — unlike
deep-net theory generally — it comes with **exact, closed-form risk formulas** you can plot against a simulation.
That is the best possible shape for a 10–15 page theory-course report: a theorem that makes a numeric prediction,
and a measurement that confirms or breaks it.

## 2. The four papers that supply the theory

| Ref | Result | What it gives us |
|---|---|---|
| **Hastie, Montanari, Rosset, Tibshirani (2022)**, *Surprises in High-Dimensional Ridgeless Least Squares Interpolation*, arXiv:1903.08560 (Ann. Stat.) | exact asymptotic risk of the min-ℓ2-norm least-squares estimator, isotropic and general Σ | **the formula we verify first** (§3) |
| **Bartlett, Long, Lugosi, Tsigler (2020)**, *Benign Overfitting in Linear Regression*, arXiv:1906.11300 (PNAS) | conditions under which a zero-training-error interpolant still generalizes | the *conditions* to stress-test |
| **Mei & Montanari (2019)**, *The generalization error of random features regression*, arXiv:1908.05355 (CPAM) | precise asymptotics + the double-descent curve for random features | bridges linear theory → feature maps |
| **Canatar, Bordelon, Pehlevan (2021)**, *Spectral bias and task–model alignment…*, arXiv:2006.13198 (Nat. Comm.) | **eigenlearning**: test error of kernel regression predicted from the kernel's Mercer spectrum and the target's alignment | a second, independent closed form — predicts *learning curves*, not just a peak |
| Belkin, Hsu, Ma, Mandal (2019), arXiv:1812.11118 (PNAS) | the original "reconciling" empirical paper | the canonical framing |
| Nakkiran et al. (2021), *Deep Double Descent*, arXiv:1912.02292 (JSTAT) | model-wise / epoch-wise / sample-wise double descent in real nets | the "does the linear theory explain deep nets?" contrast |

## 3. The formula, verified against the paper

Hastie et al. Theorem 1 — model $y = x^\top\beta + \varepsilon$, $x$ isotropic with i.i.d. entries
($\mathbb{E}x_j^2=1$), $\|\beta\|^2=r^2$, noise variance $\sigma^2$, $\gamma = p/n$:

$$B_X \to r^2\Big(1-\tfrac1\gamma\Big),\qquad V_X \to \sigma^2\tfrac{1}{\gamma-1}
\qquad\Longrightarrow\qquad
R(\gamma)=\begin{cases}\sigma^2\dfrac{\gamma}{1-\gamma}, & \gamma<1\\[4pt] r^2\Big(1-\dfrac1\gamma\Big)+\dfrac{\sigma^2}{\gamma-1}, & \gamma>1\end{cases}$$

Three qualitative facts you can read off, all of which are report-worthy:
1. For $\gamma<1$ the risk **does not depend on the signal $r^2$ at all** — only on the noise. (Striking; and the
   first thing that breaks on real features, see §5.)
2. Divergence at $\gamma=1$: the interpolation threshold.
3. As $\gamma\to\infty$, $R\to r^2$ = the null risk, *from below*. More parameters than data is fine, but never
   better than "predict zero" in this model.

Also available in closed form: $\mathbb{E}\|\hat\beta\|^2$ (their Corollary 1), and the optimally-tuned ridge risk
(a theorem we can verify too, since ridge is 5 lines of numpy).

## 4. What the prototype already established (2.2 s of compute)

`prototypes/dd_prototype.py`, figure at `prototypes/dd_figure.png`:

| check | result |
|---|---|
| closed form vs simulation, $n=200$, 14 values of $\gamma$, 40 trials each | **median relative error 1.6%** off-peak; matches the divergence location exactly |
| near-peak behaviour ($\gamma=0.99,1.01$) | theory 24.8 / 25.0, sim 89.6 / 42.3 — the asymptotics **break down within $O(1/n)$ of the peak**, as expected; this is a real, explainable limitation and a good discussion point |
| benign overfitting (D=400, 4 signal directions, $\sigma^2$=0.25) | at $n=100$: **train MSE $=4\times10^{-30}$, test risk $=0.097$, null risk $=1.0$** ⇒ interpolates pure noise yet beats the null model by 10× |
| interpolation threshold | risk spikes to 5.04 at $n=D=400$, then decays back below the null risk |
| total wall clock | **2.2 s** (numpy, CPU, no GPU) |

So the "is this feasible in 9 days" question is settled: the central figure is *seconds* of compute, not hours.

## 5. What the source papers already did — and therefore what we can and cannot claim

Be honest about this, because it decides the project's framing:

- Hastie et al. **already plot** finite-sample points against the asymptotic curve, including a nonlinear
  random-feature model on real data.
- Canatar et al. **already test** eigenlearning on real datasets and kernels.
- Nakkiran et al. **already demonstrated** deep double descent on real nets.

⇒ **Our contribution cannot be "we discovered double descent" or even "we verified the formula."** It has to be a
*stress test with a quantitative verdict*. Three candidate angles, in order of interest:

**(S1) The $\beta$-independence claim is the real assumption.** Theorem 1 says the risk depends on the signal only
through $\|\beta\|^2$ — not on *which* directions $\beta$ occupies. On real feature maps, $\beta$ (the fitted
target) is strongly aligned with the top principal directions, so this should **fail**, and the failure should be
predictable from the spectral alignment $a_\rho = \langle \beta, u_\rho\rangle^2$ (Hastie et al. give the
general-$\Sigma$ formula; we compare it to the isotropic one). Experiment: measure how much of the gap between
observed and predicted risk is explained by alignment, across 6 feature maps.
*This is the sharpest available question: "does the shape survive, or is it the isotropy that breaks?"*

**(S2) Regime boundaries with error bars.** Map out, as a function of $n$, $p$, $\sigma^2$, and spectral decay,
*where* the closed form is accurate to 5% and where it isn't. Deliverable: a phase diagram. Nobody needs this to be
novel to be useful, and it makes a good figure.

**(S3) Does the linear theory predict the *deep* peak?** Train small CNNs/MLPs across widths on MNIST/CIFAR-10
subsets; compare the observed peak location with the prediction from the model's own empirical NTK/feature
eigen-spectrum via eigenlearning. Known prior answer: qualitatively yes, quantitatively no. We would sharpen
"quantitatively no" into a number.

**(S4) Benign overfitting needs label noise — verify the phase transition.** Add label noise at rate $\eta$; the
Bartlett et al. conditions predict a threshold in effective rank; test whether the observed transition sits where
predicted.

## 6. Proposed experiment list (all numpy/CPU except E5)

| ID | Experiment | Compute |
|---|---|---|
| X1 | Verify Thm 1 (isotropic) across $n,\ p,\ \sigma^2,\ r^2$; error-vs-$\gamma$ map | seconds |
| X2 | Ridge: verify the optimally-tuned ridge theorem and LOO-CV equivalence | seconds |
| X3 | Benign overfitting: spike spectrum, sweep $n$ and label-noise rate; locate the phase transition vs the effective-rank condition | minutes |
| X4 | Eigenlearning: implement the (Canatar et al. Eq. 4) fixed point; predict learning curves for a synthetic GP with a known spectrum; then for real kernels | minutes |
| X5 | **Real feature maps**: ResNet-50 / VGG-16 / CLIP / ViT / random-projection / raw-pixel features of CIFAR-10 + MNIST; sweep $n$ through $\gamma=1$; **predicted vs observed peak** | ~1 h (feature extraction on the M4) |
| X6 | Alignment stress test (S1): regress the theory–experiment gap on spectral alignment | free |
| X7 | Deep double descent on small nets; compare to eigenlearning prediction from the empirical NTK spectrum | ~2 h CPU/MPS |

## 7. Head-to-head vs. the conformal-prediction project

| | **Alt A: double descent** | **CP under corruption** |
|---|---|---|
| fit to "statistical learning theory" | **excellent** — closed-form asymptotics, phase transitions, exact NTK predictions | good (distribution-free guarantees) but risks reading as a vision benchmark |
| operational risk (things breaking) | **very low** — numpy, no downloads beyond CIFAR-10 (150 MB), no overnight job | medium — 74 GB download + 2–5 h GPU run, both measured but real |
| intellectual risk (what did you add?) | **medium-high** — the source papers already show these figures; we must frame as stress test | low — 5-severity sweep + the deficit identity are genuinely absent from the literature |
| "analysis" (report element 5) | automatic — comparing theory to experiment *is* analysis | strong, via the Lemma-1 decomposition |
| figures | 2–3 excellent ones already prototyped | 4–5 good ones, after compute |
| code we write | ~600 lines, mostly math | ~1500 lines, mostly infrastructure |
| writing difficulty | simpler (fewer moving parts, cleaner story) | richer (theory + benchmark + 5 repairs) |
| most likely grader objection | "this is a replication of known results" | "this is a vision paper" |
| days needed | **6–7** | 7–8 (compute dependency) |
| what could still kill it | nothing operational; the report just gets thin if S1/S3 don't pan out | a stalled download or a corrupted logits cache at day 6 |

**Verdict.** Alt A is the lower-variance choice; CP is the higher-novelty choice. Alt A's single genuine weakness
(replication) is fixable with framing plus one sharp experiment (S1), and its upside is that there is *no
infrastructure that can fail at 2 a.m.* With 9 days and two 13-page reports to write, that asymmetry matters.

**If we take Alt A, the one thing to decide in the next 24 h** is whether S1 (alignment breaks the theory) or S5
(eigenlearning predicts real learning curves) is the headline. Everything else follows.

---

# 8. Measured: the γ-limit is the wrong object near the threshold (and this is what we can add)

Monte Carlo (n=100, r²=1, σ²=0.25, 3000–4000 trials/point), comparing the asymptotic curve of Thm 1 against the
**exact finite-sample risk** for isotropic Gaussian features. The exact form follows from two classical facts:
the bias term is exactly $\|\beta\|^2(p-n)/p$ (a uniformly random $n$-subspace projection), and the variance term is
$\sigma^2\,\mathbb{E}[\mathrm{tr}((XX^\top)^{-1})]=\sigma^2 n/(p-n-1)$ because $(XX^\top)^{-1}$ is inverse-Wishart.
So

$$R_{\text{exact}}(p,n)=\begin{cases}\sigma^2\dfrac{p}{n-p-1}, & p\le n-2\\[4pt] r^2\dfrac{p-n}{p}+\sigma^2\dfrac{n}{p-n-1}, & p\ge n+2\end{cases}$$

| p | γ | asymptotic | exact | MC (±se) | asym error | exact error |
|---|---|---|---|---|---|---|
| 101 | 1.01 | 25.01 | singular | 178.4 ± 45.0 | 86% | — |
| 102 | 1.02 | 12.52 | 25.02 | 24.6 ± 1.7 | **49.1%** | **1.7%** |
| 105 | 1.05 | 5.05 | 6.30 | 6.39 ± 0.14 | **20.9%** | **1.4%** |
| 120 | 1.20 | 1.42 | 1.48 | 1.47 ± 0.01 | 3.8% | **0.6%** |
| 150 | 1.50 | 0.83 | 0.84 | 0.84 | 0.9% | 0.3% |
| 1000 | 10.0 | 0.93 | 0.93 | 0.93 | 0.0% | 0.0% |

Findings:
1. **The asymptotic curve is accurate only away from the peak** (the region the phenomenon is named after). At
   $\gamma=1.02$ it is wrong by 49%; the exact form is wrong by 1.7%.
2. **The true singularity sits at $p=n+1$, not $\gamma=1$.** At $p=n+1$ there is a single residual degree of
   freedom and the mean risk of the inverse-Wishart term diverges; for $p\ge n+2$ the mean is finite. The
   $\gamma\to1$ "divergence" is an artifact of taking the limit before the finite-sample correction.
3. **Monte Carlo cannot validate the peak** (cv = 12.5% at $\gamma=1.01$, 0.6% at 1.2) — so an empirical paper
   that plots "the peak" is measuring a heavy tail, not a mean. We can say this precisely.
4. **Robustness to the covariate distribution**: re-running with Rademacher (±1) entries, the exact Gaussian
   formula matches MC to **1%** for $p\ge n+5$ — the entry distribution barely matters away from the boundary.

**Honesty constraint (important).** The inverse-Wishart identity is classical, and Hastie et al. explicitly credit
concurrent work (Belkin et al. 2019; Richards et al. 2020; Wu & Xu 2020) with "exact results". So §8.1–8.2 must be
written as *a correction study with a citation*, not as a new theorem — **unless** a week-1 literature check shows
nobody states the $p=n+1$ location. That check is 2 hours and must happen before the abstract is written.

---

# 9. Effort accounting: Alt A vs. the conformal-prediction project

Focused person-days, one person-equivalent. Available budget: 2 people × 9 calendar days at ~50% availability
(other courses) ≈ **9 person-days**, of which ~3 are irreducibly writing (two 13-page reports).

| phase | CP under corruption | Alt A double descent |
|---|---|---|
| env + deps | 0.2 (done) | 0.2 (done) |
| data acquisition | 0.5 dev + **0.7 h download (74 GB)** | 0.2 (**150 MB**) |
| data pipeline (labels, shards, stratified splits) | **1.5 ← silent-failure zone** | 0.5 (feature extraction) |
| core implementation | 2.0 (~1500 LOC, 6 methods) | 1.5 (~600 LOC, 3 closed forms) |
| heavy compute | **2–5 h GPU, single shot** | ~1 h feature extraction |
| correctness verification | 1.0 — invisible, *before* any result exists | 0.3 — **and it is the deliverable** |
| analysis | 2.0 | 1.5 |
| expected debugging | 1.0 (weighted CP likely fails numerically) | 0.5 |
| writing (2 × 13 pp) | 3.0 | 3.0 |
| **total** | **≈ 11.5 person-days** | **≈ 8.7 person-days** |

Three structural differences matter more than the totals:

1. **Re-run penalty.** A mistake in CP costs 2–5 h of GPU before you can see whether the fix worked; a mistake in
   Alt A costs 2 s. Mistakes are certain; only their price differs.
2. **Silent vs. loud failure.** CP's expensive failure is silent: misaligned labels or a shard/class-ordering
   mistake produces plausible-looking coverage numbers that are all wrong, discovered on day 6. Alt A has no
   equivalent — every quantity is checked against an independent Monte Carlo simulation within seconds. Its numbers
   cannot be quietly wrong.
3. **Verification is the deliverable.** Theory-vs-simulation *is* the figure in Alt A, so the 0.3 days of checking
   double as content. In CP, correctness tests are pure overhead that no reader sees.

**Bottom line:** CP does not fit the remaining budget (11.5 > 9); Alt A does, with ~0.3 days of slack. The extra
~2.8 days in CP buys genuine novelty (the severity sweep and the deficit identity are absent from the literature);
that is the *only* argument for it, and it is paid for in schedule risk.

Sunk cost note: the CP research (annotated bibliography, theory sketch) is not wasted — it is a ready-made survey
section, and the course explicitly permits a survey (≥2 papers) as a project.

---

# 10. CORRECTIONS — supersedes §8.1–§8.3 (found by the 3-reviewer panel, verified)

The panel re-ran the measurement and caught two errors in §8. Both are confirmed. **Use this section, not §8.**

## 10.1 §8.2 was wrong: the singular set is a 3-wide window, not `p = n+1`

The inverse-Wishart mean is finite iff `dof − dim − 1 > 0`:

* below threshold, `E tr((X'X)^{-1}) = p/(n−p−1)` → finite iff `p ≤ n−2`
* above threshold, `E tr((XX')^{-1}) = n/(p−n−1)` → finite iff `p ≥ n+2`

⇒ **the mean risk is infinite on `p ∈ {n−1, n, n+1}`** (three points, not one). Verified, n=100:

| p | mean | median | q95 | max |
|---|---|---|---|---|
| 99 | 113 | 17.3 | 264 | 28,037 |
| 100 | **295,850** | 56.2 | 5,178 | **4.9×10⁸** |
| 101 | 147 | 17.3 | 219 | 217,822 |
| 102 | 24.6 | 10.2 | 67 | 2,485 |

**Consequence (this is now claim H3, and it is better than what it replaced):** the "peak height" of a finite-*n*
double-descent plot is *not a measurable quantity*. What any such plot shows near the peak is a heavy tail, and
its apparent height depends on the RNG. The right object there is the **median** (which exists and is smooth:
17.3 at p=n+1, 56.2 at p=n), or the **ridge curve with λ>0** (which is finite everywhere).

## 10.2 §8's starred headline had a fake standard error

§8 reported "p=102: exact 25.02, MC 24.6 ± 1.7". The mean exists there, but the **variance does not**
(needs `p−n−1 > 2`, i.e. `p ≥ n+4`). The reported `±1.7` was an artefact. Panel measured cv = 350–500% at that
point. **Rule now enforced in `sim.summarize`: never emit a mean or an `se` unless `var_exists(p,n)`.**

## 10.3 Re-anchored, clean results (`src/dd/exp1_threshold.py`, 4000 trials)

Comparing **like with like** (mean formula vs sample mean, only where the second moment exists):

| n | p | γ | asymptotic | exact | MC mean ± se | asym err | exact err |
|---|---|---|---|---|---|---|---|
| 100 | 95 | 0.95 | 4.750 | 5.938 | 5.937 ± 0.137 | **20.0%** | **0.0%** |
| 100 | 105 | 1.05 | 5.048 | 6.298 | 6.190 ± 0.083 | **18.5%** | **1.7%** |
| 100 | 120 | 1.20 | 1.417 | 1.482 | 1.488 ± 0.008 | 4.8% | 0.4% |
| 400 | 395 | 0.99 | 19.750 | 24.688 | 25.190 ± 0.358 | **21.6%** | **2.0%** |
| 400 | 405 | 1.01 | 20.012 | 25.012 | 24.898 ± 0.347 | **19.6%** | **0.5%** |
| 400 | 420 | 1.05 | 5.048 | 5.311 | 5.248 ± 0.028 | 3.8% | 1.2% |

## 10.4 New result (H2): the validity law

The bad window has **constant width ≈ 20 in `p−n`**, independent of `n`:

`validity_radius(5%) = {n=100: 19, n=400: 20, n=1600: 20, n=6400: 20}`

⇒ the asymptotic curve is trustworthy only when `|γ−1| ≳ 20/n`. This is a *prediction* (derivable from the
`1/(p−n)` structure), it is ours, and it collapses onto a single curve across four decades of n (Fig 1, right).
It also explains why the phenomenon looks sharper in small-*n* experiments and smoother in large ones.

## 10.5 Claims to soften in the abstract (panel, binding)

| must soften | to |
|---|---|
| "singularity is a one-sample-wide event at p=n+1" | "the mean risk is undefined on `p ∈ {n−1,n,n+1}`" |
| "49% wrong at γ=1.02" | "≈20% wrong at γ=1.05 (variance does not exist at γ=1.02)" |
| "F3 alignment diagnostic is novel" | "a stress test — alignment already enters the general-Σ formula" |
| any novelty claim about the finite-n form | must follow a 2-hour check of Belkin–Hsu–Xu 2020, Richards et al. 2020, Wu & Xu 2020 |

---

# 11. Literature check (decisive) and the inverted X2 result

## 11.1 H1 and H3 are already published — Belkin, Hsu & Xu 2020

arXiv:1903.07571, *Two models of double descent for weak features*, **Theorem 1** states, verbatim:

$$R=\begin{cases}(\|\beta_{T^c}\|^2+\sigma^2)(1+\frac{p}{n-p-1}) & p\le n-2\\ +\infty & n-1\le p\le n+1\\
\|\beta_T\|^2(1-\frac np)+(\|\beta_{T^c}\|^2+\sigma^2)(1+\frac{n}{p-n-1}) & p\ge n+2\end{cases}$$

and says "our analysis gives an **exact** expression for the risk for any finite sample size". So the exact
finite-n form **and** the `{n-1,n,n+1}` singularity window are theirs, not ours. §8/§10 of this document must be
read as *verification of a published theorem*, and the report must cite them. The panel's warning was correct; the
2-hour check paid for itself. What survives as ours is the *quantified* validity law (20/n) and the practical
caveat.

## 11.2 X2: a 2×2 attribution — the result inverts the hypothesis

Whitening the top-$p$ PCs forces Cov=I, so a naive comparison confounds anisotropy with non-Gaussianity (my first
attempt produced absurd +3575% gaps purely from that confound). Design instead:

|  | Gaussian design | real design |
|---|---|---|
| Cov = I | **A** control | **B** non-Gaussianity only |
| Cov = Σ̂ | **C** anisotropy only | **D** both (what a practitioner does) |

Same β\*, same σ², same 78 configs (3 maps × 4 targets × 5 γ). Synthetic conditions regenerate $y$ from their own
design — the control is what catches the error if they don't.

| condition | median gap | range |
|---|---|---|
| **A** Gaussian, Cov=I (control) | **+1.7%** | −7.5% … +11.9% ✅ |
| **B** real x, Cov=I | **+95.7%** | +37% … +475% |
| **C** Gaussian, real Cov | **+2.1%** | −36% … +37% |
| **D** real x, real Cov | **+113.7%** | +38% … +460% |
| D by map | raw +94.7%, randproj +83.5%, **resnet50 +304.8%** | |

**The finding: the isotropic formula is a Gaussian theorem, and what breaks it on real features is the tail of the
feature distribution, not its covariance.** Anisotropy — the assumption everyone worries about — costs ~2%.
Non-Gaussianity costs ~96%.

Mechanism evidence: excess kurtosis of the whitened coordinates is 1.24 (raw), 0.85 (randproj), 0.60 (resnet50
median) but **1361** in resnet50's worst coordinate — and resnet50 has the largest gap. Ordered the same way.

**Consequence for the plan:** the "alignment diagnostic" (former F3) is dead — it was measuring the wrong thing.
Fig 2 is now the 2×2. X5 (spike+bulk closed form) is unnecessary.

**Open question to state honestly in the report:** *why* non-Gaussianity breaks the formula is not established
here. Candidate mechanism: heavy-tail coordinates inflate $\mathbb{E}\,\mathrm{tr}((X^\top X)^{-1})$ above the
inverse-Wishart value. Do not claim a mechanism we have not shown.

---

# 12. RETRACTION of §11.2 — the 2×2 was invalid. What actually survives.

Three independent reviewers broke §11.2, and I reproduced each break myself. **Do not use §11.2's numbers.**

## 12.1 The three defects (all verified in this repo)

1. **The anisotropy axis was a coordinate change, not a factor.** `predicted` is **bit-identical** for A vs C
   (max difference = 0.0, checked in `table2_anisotropy.json`). Below γ=1 OLS is exactly equivariant and the
   prediction already uses $r^2=\beta^\top\Sigma\beta$, which is invariant. So "anisotropy costs +2%" was an
   identity, and arms **B and D are the same experiment**; their +95.7 vs +113.7 split is REPS=40 noise.
2. **σ² was estimated in-sample** on the same pool rows as β\*, then treated as *ground truth* for synthetic arms
   but as an *estimate* for real arms (whose effective σ² is 1.2–1.8× larger because the labels are ±1 and
   heteroscedastic). Since the γ<1 prediction is exactly linear in σ², that bookkeeping alone is worth ≈+66pp.
   With held-out σ², arm B falls from +95.7% to ≈+27%.
3. **Arm B never reached Cov=I.** Whitening by pool eigenvalues leaves the *realized* design condition number at
   8–33 (raw/randproj) and 354–1456 (resnet50, Σ̂ fitted on the 10-class pool but regressing a 2-class subset).
   So arm B was still anisotropic.

## 12.2 The decisive control — tails are exonerated

Real per-coordinate marginals, columns **independently permuted** (keeps every marginal exactly, destroys
dependence), Cov=I, synthetic y, honest held-out σ²:

> **median gap −1.1% (range −4.8% … +5.0%)**

⇒ marginal non-Gaussianity is neither sufficient nor necessary. Also: resnet50 has the *lowest* median kurtosis of
the three maps and the *largest* gap — H6 was backwards. The 1361 kurtosis figure came from an ad-hoc script not in
the repo; the committed script emits max 1.39. **H6 is deleted.**

## 12.3 What actually survives (use these)

| # | claim | status |
|---|---|---|
| **S1** | Verification of **Belkin–Hsu–Xu 2020 Thm 1** (exact finite-$n$ risk, `+∞` on `n−1≤p≤n+1`) against MC: exact form within **0.0–2.0%** where the second moment exists. | solid; **published result**, we verify it |
| **S2** | The popular γ-limit's *relative* error is $1/(p-n-1)$ in the variance term — one line of algebra — which **predicts** the observed 5%-radius of ≈20 in $p-n$ *by construction* ($1/0.05$). | solid, but present as a **derivation/corollary**, not an empirical law |
| **S3** | **Estimator protocol:** at $p\in\{n-1,n,n+1\}$ the mean risk is `+∞`, so empirical "peak heights" are heavy-tail artifacts; report medians or use ridge ($\lambda>0$). | solid, practically useful, cheap to state |
| **S4** | **Stress test done correctly:** on real feature maps the isotropic formula errs by **≈+27% median** (up to +385%, resnet50 worst) once σ² is honest, and the driver is **realized anisotropy from estimating Σ̂**, i.e. *isotropy is load-bearing, tailedness is not* (matched-marginal control −1%). | solid **negative result that contradicts the naive hypothesis** |
| S5 | Bartlett condition check (X4) | **not started**, additive, ~0.4 pd |

## 12.4 Consequences for the project

- The report is **verification + stress test + condition check**, not discovery. That is explicitly permitted
  ("perform experiments with an existing method described in a published paper").
- Delete: "+96% / +113.7% / +305%", the kurtosis mechanism, and the "20/n discovery" framing.
- Fig 2's `zip(axes, order, titles)` silently plotted only 3 of 4 arms — fix before any figure is used.

---

# 13. FINAL verified state (supersedes §11.2 and §12.3's S4 numbers)

## 13.1 The corrected elimination experiment — `src/dd/exp2_stress.py`, Fig `results/fig2_stress.png`

Design obeys every review fix: no per-class re-whitening (one fixed global transform, so anisotropy cannot be
smuggled in), **held-out** σ², prediction from the **exact** finite-sample form, and κ reported per cell.
n=400, 4 CIFAR-10 class pairs, 5 γ values, 40 reps.

| arm | what it isolates | raw pixels | ResNet-50 | κ |
|---|---|---|---|---|
| Gaussian, Cov=I | pipeline sanity | **−1.0%** | **+0.4%** | 1.00 |
| real marginals, columns permuted | **marginal tails only** | **−1.6%** | **−1.2%** | 1.00 |
| Gaussian, real Cov | **covariance anisotropy only** | +4.5% | −0.4% | 0.49–1.06 |
| **real features** | the question | **+25.3%** | **+143.1%** | 1.35–1.55 |

**Reading.** The exact closed form is accurate to ≈1% whenever the design is Gaussian, *regardless of its covariance
spectrum*, and accurate to ≈1% on *real* rows once cross-coordinate dependence is destroyed while every marginal is
preserved. It fails by +25%/+143% only on real, dependent designs.

⇒ **Neither marginal heavy tails (−1.2%) nor the covariance spectrum (+0.4% / +4.5%) explains the failure.** What is
left is *higher-order dependence* between coordinates. That is a sharpening, not an explanation.

## 13.2 The mechanism is still open — and we say so

Hypothesis: the gap is driven by realised Gram conditioning, `κ = E tr((A'A)^{-1}) / [p/(n-p-1)]`. **It is not.**
Predicted gap `(κ−1)·(variance share)` vs observed gap: **r = +0.26, median abs error 8.6%, slope 0.27.** So κ is
correlated with the failure but explains under a third of it. Report this as an open question and a limitation.
**Do not claim a mechanism.**

## 13.3 X4 (Bartlett condition check) — inconclusive in this construction

`src/dd/exp4_bartlett.py`, Fig `results/fig4_bartlett.png`. With the bulk mass held fixed while the tail exponent
varies, the interpolation peak sits at n≈D=600 for every α and the interpolant beats the null risk at every n>D.
The effective rank r₀(Σ) moves 29.5 → 321.8 without changing the curve, so **in this parametrisation the
effective-rank condition does not discriminate**. Either the construction needs the bulk *mass* varied (not the
exponent), or the condition is not predictive here. Report as inconclusive + future work; ~2 lines of code to retry.

## 13.4 Standing caveats for the writers

- BHX Thm 1 states **total** risk; `theory.py` computes **excess** risk. They differ by σ². Annotate tables.
- The 20-in-`p−n` radius is `1/atol` by construction (atol=5% ⇒ 20). It is a **corollary**, not an empirical law.
- `exp2_stress.py` still reports plain means of 40 reps; add bootstrap CIs across class pairs before submission.

---

# 14. Handover — engineering is complete, only writing remains

Everything below is reproducible from the committed scripts; nothing depends on a notebook or a session.

## 14.1 Final Table 2 (cluster-bootstrap 95% CI over the 4 class pairs, 2000 resamples)

| arm | isolates | raw pixels | ResNet-50 |
|---|---|---|---|
| Gaussian, Cov=I | pipeline sanity | −1.0% [−1.6, −0.3] | +0.4% [−1.4, +1.7] |
| real marginals, cols permuted | marginal tails | −1.6% [−3.0, −0.0] | −1.2% [−2.6, +0.4] |
| Gaussian, real Cov | covariance anisotropy | +4.5% [+3.0, +5.9] | −0.4% [−3.4, +0.2] |
| **real features** | the question | **+25.3% [+15.2, +40.2]** | **+143.1% [+101.1, +207.2]** |

The control intervals **exclude +15%**; the real-design intervals sit entirely above it. The elimination is
statistically clean, which is what the report needs.

## 14.2 X4 — negative, and that is the finding

`r_k(Σ)=(Σλ)²/Σλ²` is **scale-invariant**, so varying the bulk *mass* cannot change it (verified: 29.5 for
every bulk mass). Varying the *exponent* moves it 29.5→321.8 without moving the risk curve, because in a
spike-dominated spectrum the bulk barely contributes. Conclusion to write: **in spike-dominated spectra the
effective-rank condition does not discriminate the transition.** The discriminating construction (bulk-dominated
spectra, mass comparable to the spike) is a 5-line change and is honest future work.

## 14.3 `report/shared/derivation.tex` — 5 pages, compiles clean

Contains, in order: setup & risk convention; **BHX Thm 1 restated and explicitly marked as not ours**;
**Lemma 1** (below threshold the risk is independent of the *shape* of Σ, with proof — this is what explains our
own Gaussian-anisotropy control showing ≈0); **Corollary 1** (the γ-limit ratio is *exactly* `1 − 1/(n−p)`, so
its relative error is exactly `1/(n−p)`); **Corollary 2** (hence the τ-tolerance radius is `|p−n| ≥ 1/τ`, and
"20" is just `1/0.05`); **Lemma 2** (inverse-Wishart dof conditions ⇒ exactly which means and standard errors
exist); the reporting protocol; and a closing **"what we do not establish"** section naming the open mechanism.

Aman can `\input` this verbatim. It is the item that was serial-blocking his report.

## 14.4 Do not re-litigate

- Do not claim the exact form or the `{n−1,n,n+1}` window: BHX 2020 Thm 1.
- Do not claim the "20/n law" as empirical: it is `1/τ`.
- Do not claim a mechanism for the real-feature failure: κ explains under a third.
- Do not claim deep-network relevance: two maps, one dataset, linear/kernel regime.

---

# 15. X4, final — a negative result *with a diagnosis*

Three constructions tried; none made Bartlett et al.'s effective-rank condition discriminate. The third attempt
explains why, and that explanation is the deliverable.

## 15.1 What was tried (`src/dd/exp4_bartlett.py`, Fig `results/fig4_bartlett.png`)

| attempt | what varied | outcome |
|---|---|---|
| 1 | tail **exponent** α, tail mass fixed | `r_0` moved 29.5 → 321.8 with **no change** in the risk curve |
| 2 | tail **mass** (0.01 → 100×), shape fixed, n=800 (=2D) | risk flat at 0.247–0.254 — and that equals the OLS value `σ²D/(n−D)`, i.e. **not in the interpolating regime** |
| 3 | tail **mass** again, at n=200 (<D, genuinely interpolating) | risk flat at 0.476–0.496 across four orders of magnitude |

Attempt 3's number is the giveaway: 0.48 ≈ `‖β‖²(p−n)/p = 1·(400−200)/400`. **The excess risk in the interpolating
regime is dominated by the bias term, and that term is Σ-free** — exactly Lemma 1 of `report/shared/derivation.tex`.
The tail therefore has almost nothing to act on.

Also note the shape sweep does move the transition a lot — `n*` (first n where risk < half the null risk) is
8, 8, 11, **660** for `r_0` = 12, 5.2, 2.5, 1.4 — but *non-monotonically in `r_0`*, because a very steep tail is
effectively another spike rather than a spread-out bulk.

## 15.2 What to write

> The effective-rank condition does not, by itself, predict the benign-overfitting transition in these
> constructions. Two reasons, both visible in our own data: (i) in the interpolating regime the excess risk is
> dominated by the Σ-free bias term `‖β‖²(p−n)/p`, so the tail has little leverage; (ii) `r_0` conflates a
> spread-out bulk (large `r_0`, benign immediately) with an effectively low-rank tail (small `r_0`, needs
> `n ≫` its scale), and the two behave in opposite ways. Making the condition bite requires the **signal** to be
> spread across the spectrum — a source condition — rather than confined to a spike of a few directions, which is
> what every construction here assumed.

That is a genuine negative result with an explanation, not an "inconclusive". Cost to do it properly next:
~20 lines (draw `β_i ∝ λ_i^{1/2−δ}` so signal and spectrum overlap) — list as future work.

## 15.3 Effect on the report

X4 becomes a short subsection (§5.4) with one figure and one paragraph, not a section. It supports the paper's
overall posture — *we tested the conditions, and reported honestly what did not work* — which is the same posture
as the elimination experiment. Do **not** upgrade it to a claim.
