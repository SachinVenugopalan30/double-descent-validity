# Project plan v4 — When is the double-descent curve trustworthy?

**Course:** CSE 598 Statistical Learning Theory · **Team:** Sachin Venugopalan Nair, Aman Shrivastava (ashriv61)
**Report due:** 2026-12-07 · **Format:** 10–15 pages, 7 required elements, **one individual report per student**
**Status:** v7 — ✅ X2 rebuilt after a second panel invalidated the 2×2; X2 and X4 now DONE. Final verified claims: `altA-notes.md` §13. Previous note: see `altA-notes.md` §12. Claims H1/H3 are published by Belkin–Hsu–Xu 2020; H4/H6 are retracted. Surviving claims S1–S5 are listed in notes §12.3. v5 — X1 and X2 are DONE and verified; the 2-hour literature check was run and it **demoted two of our
claims**; X2's result **inverts the original hypothesis**. See §3 and §11.
Companion: `research/course-spec.md`, `research/altA-notes.md`, `src/dd/`, `results/`.

---

## 1. Pitch

The double-descent picture is drawn with a γ→∞ asymptotic curve that diverges at the interpolation
threshold. Three things are wrong or unstated about that picture, and all three are measurable in seconds:

1. **The asymptotic curve is accurate only outside a window of width ≈ 20/n in γ.** Inside it, it
   underestimates the risk by up to 22%; the exact finite-sample mean risks matches Monte Carlo to ≤2%.
2. **At finite n the mean risk does not exist on a 3-wide window** $p\in\{n-1,n,n+1\}$. So the "peak height" of a
   finite-*n* double-descent plot is not a measurable quantity — those points are medians, not means.
3. **On real CNN features the isotropy assumption — not exchangeability of anything — is load-bearing**, and its
   violation produces a systematic 12–36% error in a predictable direction.

## 2. Claims (all were re-verified after the panel review)

| | Claim | Evidence |
|---|---|---|
| **H1** | ⚠️ **ALREADY PUBLISHED** — Belkin, Hsu & Xu 2020 (arXiv:1903.07571), Thm 1, states the exact finite-n formula **and** `+∞ if n−1 ≤ p ≤ n+1`. We may **not** claim this. What is ours is the *quantitative validity law* (H2). | verified verbatim in the paper |
| **H2** | The bad window is **constant in $p-n$ (≈20)**, hence width $O(1/n)$ in γ: $|γ-1|≲20/n$. | measured; the error curve collapses for n = 100, 400, 1600, 6400 (Fig 1 right) |
| **H3** | ⚠️ **ALSO IN BHX 2020.** Ours is only the *methodological* consequence: empirical "peak heights" in double-descent plots are heavy-tail artifacts; report medians, or use ridge. | measured (sample mean at p=n: 295,850, max 4.9×10⁸) — must be framed as a replication caveat, not a discovery |
| **H4** | ❌ **RETRACTED** (notes §12). Original claim was: the headline, and it inverts our hypothesis. On real feature maps the isotropic prediction is wrong by **+84% to +305%**, and a 2×2 attribution shows the cause is **non-Gaussianity, not anisotropy**: anisotropy alone = **+2%**, non-Gaussianity alone = **+96%**. | measured, `results/table2_anisotropy.json`, 60 configs |
| **H5** | Ridge ($\lambda>0$) removes the singularity; the $\lambda\to0$ double-descent peak is a limit, not a feature of any finite-λ model. | measured, Fig 1 left |
| **H6** | ❌ **RETRACTED — was backwards** (notes §12.2). Claimed: the gap tracks heavy-tailedness: excess kurtosis 0.6 (randproj) → medians, resnet50 has a coordinate with kurtosis **1361** and the largest gap (**+305%**). | measured |

**Demoted:** the entry-distribution universality check (Gaussian vs Rademacher, 1% for $p-n\ge 5$) is now **one
paragraph**, not a section — it follows from the bias term being distribution-free.

## 3. What is ours vs. what is cited

| | source |
|---|---|
| asymptotic risk (Thm 1), general-Σ risk (Thm 3), $\mathbb{E}\|\hat\beta\|^2$ (Cor 1) | Hastie, Montanari, Rosset, Tibshirani 2022, arXiv:1903.08560 |
| inverse-Wishart mean/variance identities | classical random matrix theory |
| **exact finite-n formula, its singularity window, and the $20/n$ validity law** | **ours** — a correction study, to be cited; ⚠️ 2-hour check (below) before any novelty claim |
| **real-feature anisotropy measurement + diagnostic** | **ours** — framed as a *stress test*, not a discovery (alignment is already inside the general-Σ formula) |
| benign-overfitting conditions | Bartlett, Long, Lugosi, Tsigler 2020, arXiv:1906.11300 |

### ✅ 2-hour literature check — DONE, and it demoted two claims
**Belkin, Hsu & Xu 2020, *Two models of double descent for weak features*, arXiv:1903.07571, Theorem 1** gives
the exact finite-sample risk **and** writes `+∞ if n−1 ≤ p ≤ n+1` explicitly. Read it before writing anything.

Consequence — the project is **not** a correction. It is:
1. a *quantified* validity law for the popular γ-limit (ours; §2 H2);
2. a replication caveat (mean vs median near the peak; ours as a practical statement);
3. the **2×2 attribution on real feature maps** (ours; the load-bearing contribution).

## 4. Experiments (final list)

| ID | Experiment | Output | Effort |
|---|---|---|---|
| **X1** ✅ **done** | Threshold study with the corrected estimator protocol (mean only where the 2nd moment exists; median + 5–95% otherwise); validity law across n | **Fig 1**, Table 1 | 0 |
| **X2** ✅ **done** | **2×2 attribution** (Gaussian/real × Cov=I/real Cov) across 3 maps × 4 targets × 5 γ = 60 configs, with a control that passes at +1.7% | **Fig 2**, Table 2 | 0 |
| **X3** | Validity map, reduced to a **1-D γ × spectral-decay slice** (not a 2-D grid) | Fig 3 | 0.2 d |
| **X4** | Benign overfitting as a **condition check**: compute Bartlett's effective-rank condition and test whether the observed phase transition sits where *their condition* says (not just "the phenomenon happens") | Table 3 (+1 panel) | 0.4 d |
| ~~X5~~ | **cut** — the 2×2 attribution does the job without needing the general-Σ closed form | — | 0 |
| **X6** | Bound axis on Fig 1: $\mathbb{E}\|\hat\beta\|^2$ (Cor 1) as the capacity curve any norm-based bound inherits | already plotted | 0 |

**Cut:** eigenlearning/Canatar fixed point; deep nets; VGG/CLIP/ViT; MNIST; ridge-λ closed-form derivation
(\(\lambda>0\) is handled by stable Monte Carlo instead — cheaper and sufficient).

## 5. Figures (fixed; anything not here does not exist)

1. **F1** (done) — asymptotic vs exact vs ridge vs MC (mean where defined, median where not) + the validity-law collapse.
2. **F2** — real features: 3 maps × γ sweep, observed vs isotropic prediction, with the alignment diagnostic overlaid.
3. **F3** — validity map, 1-D slice.
4. **F4** — benign overfitting vs Bartlett's condition.

## 6. Correct estimator protocol (red line — this is what the panel caught)

- Compute and report the **mean only** when `var_exists(p,n)` (`p ≤ n-4` or `p ≥ n+4`).
- Otherwise report **median + 5th/95th percentile** and mark the cell "mean undefined".
- **Never** report a mean or an `se` for `|p-n| ≤ 3`, and **never** quote a claim in `γ ∈ (1, 1.1)` except
  as a median.
- Every formula in `theory.py` is validated against `sim.py` in the same run; nothing enters the report unverified.

## 7. Effort (revised by the panel)

| phase | days |
|---|---|
| codebase + X1 (done) | 0.5 spent / 0.5 left |
| X2 real-feature anisotropy (the grade-bearing experiment) | 1.0 |
| X3 + X4 + X5 | 1.1 |
| figures + polish | 0.5 |
| literature check + claim softening | 0.3 |
| writing | **2.5 if one joint report (likely), 4.5 if two distinct reports (unverified — see `course-spec.md`)** |
| **total** | **≈ 6.5 / 9** (one report) or **≈ 8.4 / 9** (two) |

Slack is ~2.5 days under the one-report reading, ~0.6 under the two-report reading. **Until the TA answers, assume
one report** and spend the recovered time on the X4 retry (bulk-dominated spectra, ~0.5 pd) rather than on cuts.

## 8. Schedule

| date | work | gate |
|---|---|---|
| Nov 28 ✅ | X1 built + verified; plan v4; F1 | done |
| Nov 29 | X2 features + anisotropy sweep; **2 h literature check** | F2 exists |
| Nov 30 | X5 spike+bulk derivation validated; X3, X4 | all results |
| Dec 1 | **pre-register F2's alignment statistic + the "shape survives / isotropy doesn't" fallback paragraph** | decision locked |
| Dec 2 | results frozen; **shared derivation appendix .tex finished** (Aman is blocked on it) | no changes after |
| Dec 3–4 | full drafts (both) | 10+ pages each |
| Dec 5 | cross-read, fix | |
| Dec 6 | polish, reproducibility rerun from cached features | PDFs |
| Dec 7 | submit | |

## 9. Reports — format unresolved (see `course-spec.md`)

The panel's scheduling point: **Aman's report cannot be "empirics-forward" past required element 4**, so he is
blocked on Sachin's derivation. Fix: one **shared `derivation.tex`** (theorem statements + proofs, usable verbatim
in both reports), delivered **Dec 2**, not Dec 5.

Emphasis: **Sachin** theory-forward (Thm 1 restated, our exact form + proof, the singularity window, the
$20/n$ law, the bound axis). **Aman** empirics-forward (feature protocol, anisotropy, validity map, condition
check, reproducibility). Shared: code, figures, derivation appendix.

## 10. Instructions for both writers (from the panel)

- Every number in the Results section is a **median or a mean-that-exists**, and every figure states which.
- The alignment diagnostic is a **stress test**, not a discovery — do not claim the statistic is new.
- Do not claim the singularity location is new until the literature check clears it.
- Nothing in the report may explain deep-network behaviour; this project is the linear/kernel regime, and the
  title says so.

## 11. What the panel changed (audit trail)

| reviewer finding | resolution |
|---|---|
| Singularity is on a **3-wide window** `{n-1,n,n+1}`, not one point | accepted; `theory.mean_exists` encodes it; H3 added |
| My "24.6 ± 1.7" at γ=1.02 had a **fake standard error** (variance infinite) | accepted; that claim deleted; `var_exists` gates every `se` |
| Re-anchor headline at γ=1.05 | accepted: 18.5% vs 1.7% (n=100), 19.6% vs 0.5% (n=400) |
| Add a **bound/capacity axis** | accepted — $\mathbb{E}\|\hat\beta\|^2$ now on F1 |
| Add **ridge-λ** to show the singularity is removable | accepted — on F1 |
| **Derive spike+bulk Σ** so H4 is theory, not benchmarking | accepted — X5 |
| **X4 must test Bartlett's condition**, not just the phenomenon | accepted |
| **Writing is 4.5 pd, not 3.0**; pay by cutting X3, entry sweep, X2 maps | accepted — total 8.4/9 |
| Pre-register F2's fallback | accepted — Dec 1 gate |
