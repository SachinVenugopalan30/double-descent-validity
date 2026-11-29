# Report-writing brief

Everything a writer needs, in one place. If a number is not in this file, take it from `results/*.json` or
`research/altA-notes.md` — never from memory, never from `prototypes/`.

Requirements are in `research/course-spec.md` (10–15 pages, seven graded elements, due 2026-12-07).
**One joint report**, submitted individually by both team members — not two variants.

---

## 1. The one-paragraph story

Double descent is almost always drawn with a γ→∞ asymptotic curve that diverges at the interpolation threshold.
That curve is a poor guide exactly where the phenomenon is named: it understates the risk by up to ~22% near the
threshold, and on real feature maps it can be wrong by more than a factor of two. We (i) verify the exact
finite-sample formula against simulation, (ii) give the exact algebraic relation between the curve and the formula,
(iii) show that the "peak height" everyone quotes is not a well-defined quantity at finite *n*, and (iv) run a
matched-control elimination experiment on real CIFAR-10 feature maps that rules out the two obvious explanations
for the formula's breakdown and leaves the mechanism open.

The posture is **verification and elimination**, not discovery. Write it that way.

---

## 2. The four claims, with evidence

### C1 — The exact formula is right; the γ-limit is not, near threshold
> Wherever the risk's second moment exists, the exact finite-sample form (Belkin–Hsu–Xu 2020, Thm 1) matches Monte
> Carlo to **0.0–2.0%**, while the γ-limit errs by **4.9–21.6%** in the same cells.

Evidence: `results/table1_threshold.json`, `src/dd/exp1_threshold.py`, Fig 1 (left).
Liftable rows (n=100): p=95 → asym 4.750, exact 5.938, MC 5.937±0.137 (asym err **20.0%**, exact **0.0%**);
p=105 → 5.048 / 6.298 / 6.190±0.083 (**18.5%** vs **1.7%**). n=400, p=395 → 19.750 / 24.688 / 25.190±0.358
(**21.6%** vs **2.0%**).

### C2 — The gap has a closed form: it is exactly `1/(n−p)`
> For `p ≤ n−2`, `R_γ / R_exact = 1 − 1/(n−p)`. Hence the γ-limit is within relative tolerance τ iff
> `|p−n| ≥ 1/τ`; for τ = 5% that is `|p−n| ≥ 20`, i.e. `|γ−1| ≳ 20/n`.

Evidence: `report/shared/derivation.tex` §D (Corollary 1 and 2, with proofs). Number check: the measured
"validity radius" is 19, 20, 20, 20 for n = 100, 400, 1600, 6400.
**Frame it as a corollary of someone else's theorem, not as an empirical law.** The "20" is `1/0.05` by
construction — saying so is a strength, not a weakness; it explains why the window looks the same at every *n*.

### C3 — At finite `n` the peak is not measurable
> The mean risk is `+∞` for `p ∈ {n−1, n, n+1}` and its standard error does not exist for `|p−n| ≤ 3`. Empirically:
> at n=100, p=n the sample mean was **295,850** with maximum **4.9×10⁸**, while the median was **56.2**.

Evidence: `src/dd/theory.py::mean_exists/var_exists`, `src/dd/sim.py::summarize`, `derivation.tex` §E.
Use this to justify the reporting protocol (medians + 5/95 percentiles where the mean does not exist; ridge λ>0 for
a stable curve). It is the most *practically useful* thing in the report — anyone replicating a double-descent plot
will hit it.

### C4 — On real features, two obvious explanations fail (the elimination)
> The exact isotropic formula is accurate to ~1% on Gaussian designs *whatever their covariance spectrum*, and
> accurate to ~1% on real rows once cross-coordinate dependence is destroyed while every marginal is preserved. It
> fails by **+25.3%** (raw pixels) and **+143.1%** (ResNet-50) only on real, dependent designs.

Evidence: `results/table2_stress.json`, `src/dd/exp2_stress.py`, Fig 2 (right panel is the clearest).

| arm | isolates | raw pixels | ResNet-50 |
|---|---|---|---|
| Gaussian, Cov=I | pipeline sanity | −1.0% [−1.6, −0.3] | +0.4% [−1.4, +1.7] |
| real marginals, cols permuted | **marginal tails** | −1.6% [−3.0, −0.0] | −1.2% [−2.6, +0.4] |
| Gaussian, real Cov | **covariance anisotropy** | +4.5% [+3.0, +5.9] | −0.4% [−3.4, +0.2] |
| **real features** | the question | **+25.3% [+15.2, +40.2]** | **+143.1% [+101.1, +207.2]** |

(95% cluster-bootstrap intervals over the four class pairs, 2000 resamples.)

The **Gaussian-anisotropy ≈ 0** row is not an accident: `derivation.tex` Lemma 1 proves that below threshold the
expected risk is `σ²·tr(Σ)/(n−p−1)`, independent of the *shape* of Σ. Use the lemma to explain the control — that
theory-after-experiment move is exactly the "analysis" element the rubric asks for.

**C4b, the limitation.** The mechanism is **not** established. The natural candidate, realised Gram conditioning
`κ = E tr((A'A)⁻¹)/[p/(n−p−1)]`, correlates with the gap at only **+0.26**, slope **0.27**, median absolute error
**8.6%**. Say so plainly. Do not invent a mechanism.

---

## 3. Four things NOT to write

| don't claim | why | write instead |
|---|---|---|
| the exact finite-`n` formula, or the `{n−1,n,n+1}` window | Belkin–Hsu–Xu 2020 Thm 1 published it | "we verify [BHSX20, Thm 1]" |
| "≈20/n is a discovery / empirical law" | it is `1/τ` by construction | "it is exactly `1/(n−p)`, so the radius is `1/τ`" |
| a mechanism for the real-feature failure | κ explains under a third | "we eliminate two candidates and leave the mechanism open" |
| anything about deep networks | two maps, one dataset, linear/kernel regime | state the scope limit in the title/abstract |

Also: **state the risk convention** (excess vs total — they differ by σ²) on every table; `theory.py` computes
excess, BHX's printed `R` is total.

---

## 4. Figure inventory

| figure | file | what it shows | caption must mention |
|---|---|---|---|
| **Fig 1** | `results/fig1_threshold.png` | left: γ-limit (diverges) vs exact finite-n vs ridge λ=0.05 vs MC (mean where defined, median otherwise) and the capacity curve `E‖β̂‖²/4`; right: relative error vs `p−n`, collapsing across n=100/400/1600 | the +∞ window; that medians are plotted where means do not exist |
| **Fig 2** | `results/fig2_stress.png` | left: gap vs γ per arm; right: **median gap per arm** — the elimination, which is the story | bootstrap CIs; that each arm kills one hypothesis |
| **Fig 4** | `results/fig4_bartlett.png` | benign overfitting vs n for several spectra | **inconclusive**: `r_k(Σ)` is scale-invariant, so bulk mass cannot move it |

Fig 3 does not exist — it was cut. Renumber if you prefer; do **not** add figures beyond these three plus any
schematic you draw by hand.

**X4 belongs in §5.4 as two paragraphs and one figure, not a section.** Write it as a negative result *with a
diagnosis* (see `altA-notes.md` §15.2): the effective rank does not predict the transition here because (i) the
interpolating-regime risk is dominated by the Σ-free bias term and (ii) `r_0` conflates a spread-out bulk with an
effectively low-rank tail. Do not upgrade it into a claim.

---

## 5. Section plan against the graded elements

| element | section | pages | content |
|---|---|---|---|
| 1 Title/authors | — | 0.2 | title states the scope: "when is the double-descent curve trustworthy" |
| 2 Introduction | §1 | 1.5 | phenomenon → the curve → our four questions → contributions list → motivation (practitioners replicate these plots) |
| 3 Problem description | §2 | 2.0 | setup, risk convention, BHX Thm 1, γ-limit, and *precisely* what "trustworthy" means |
| 4 Methodology | §3 | 3.5 | `derivation.tex` §A–F, much of it verbatim; then §4 = experimental protocol (features, targets, arms, estimator protocol, bootstrap) |
| 5 Results | §5 | 4.0 | C1 → C3 → C4 → C4b, each with its figure, ending with the elimination table; then §5.4 X4 as a short negative result |
| 6 Conclusions/future work | §6 | 1.0 | verification+elimination summary; future work = mechanism, bulk-dominated X4, eigenlearning, other feature maps |
| 7 References | §7 | 0.8 | from `research/bibliography.md` |

Total ≈13 pages. The rubric's "add some analysis" is satisfied by §5's Lemma-1 explanation and the
elimination logic — make sure both are explicit, not implied.

---

## 6. Two sentences to reuse verbatim

> "The asymptotic curve is a good description of the phenomenon and a poor predictor of it."

> "We can rule out the two explanations that are usually offered; we cannot yet supply the right one."

---

## 7. Reproducing every number

```bash
uv venv --python 3.11 .venv && source .venv/bin/activate
uv pip install torch torchvision numpy matplotlib
python -m src.dd.exp1_threshold   # ~3.5 min  -> Fig 1, table1
python -m src.dd.exp2_stress      # ~30 s (first run builds the feature cache, ~2 min) -> Fig 2, table2
python -m src.dd.exp4_bartlett    # ~4 s -> Fig 4, table4
```
