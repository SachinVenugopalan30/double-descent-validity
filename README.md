# When is the double-descent curve trustworthy?

**CSE 598 — Statistical Learning Theory · final project**
Sachin Venugopalan Nair · Aman Shrivastava (`ashriv61`) · due 2026-12-07

We take the exact finite-sample risk formula for least-squares interpolation, check it against simulation, work out
exactly where the widely-plotted γ→∞ "double descent" curve stops being a good substitute for it, and then run a
matched-control experiment on real CIFAR-10 feature maps to find out which of the formula's assumptions actually
breaks.

The result is a **verification and elimination** study. It is not a new theorem, and the report says so.

---

## Four results

**1. The exact form is right; the popular curve is not, near the threshold.**
Wherever the risk's second moment exists, the exact finite-sample form of
[Belkin–Hsu–Xu 2020, Thm 1](https://arxiv.org/abs/1903.07571) matches Monte Carlo to **0.0–2.0%**, while the
γ-limit errs by **4.9–21.6%** in the same cells.

**2. The gap between them is exactly `1/(n−p)`.**
For `p ≤ n−2`, `R_γ/R_exact = 1 − 1/(n−p)`. So the γ-limit is within tolerance τ exactly when `|p−n| ≥ 1/τ` —
for τ=5%, `|p−n| ≥ 20`, i.e. `|γ−1| ≳ 20/n`. A corollary of their theorem, not a discovery: the "20" is `1/0.05`.

**3. At finite *n*, the "peak height" is not a measurable quantity.**
The mean risk is `+∞` on `p ∈ {n−1, n, n+1}` and its standard error does not exist for `|p−n| ≤ 3`. At n=100, p=n
the sample mean was **295,850** with a maximum of **4.9×10⁸**; the median was **56.2**. Empirical double-descent
peaks are heavy-tail artefacts. Report medians, or use ridge (λ>0).

**4. On real features, the two obvious explanations fail.**

| arm | isolates | raw pixels | ResNet-50 |
|---|---|---|---|
| Gaussian, Cov=I | pipeline sanity | −1.0% [−1.6, −0.3] | +0.4% [−1.4, +1.7] |
| real marginals, columns permuted | **marginal heavy tails** | −1.6% [−3.0, −0.0] | −1.2% [−2.6, +0.4] |
| Gaussian, real Cov | **covariance anisotropy** | +4.5% [+3.0, +5.9] | −0.4% [−3.4, +0.2] |
| **real features** | the question | **+25.3% [+15.2, +40.2]** | **+143.1% [+101.1, +207.2]** |

Median error of the exact isotropic formula at n=400, with 95% cluster-bootstrap intervals over the four class
pairs. Neither marginal tails nor the covariance spectrum is responsible — the Gaussian-anisotropy arm is ≈0 because
below threshold the expected risk does not depend on the *shape* of Σ (Lemma 1 in
[`report/shared/derivation.tex`](report/shared/derivation.tex)). What remains is higher-order dependence between
coordinates. **The mechanism is open**: realised Gram conditioning correlates with the gap at only +0.26.

---

## Start here

| if you want to… | read |
|---|---|
| write the report | **[`report/CONTEXT.md`](report/CONTEXT.md)** — claims, numbers, figure inventory, section plan, four things not to write |
| see the prose version of the theory | [`report/shared/derivation.tex`](report/shared/derivation.tex) (5 pp, compiles clean) |
| see every measurement and every mistake | [`research/altA-notes.md`](research/altA-notes.md) — **§13–§14 are current**; §8, §11 and §12 are retracted, kept deliberately |
| cite correctly | [`research/bibliography.md`](research/bibliography.md) — arXiv IDs verified against the API |
| know the assignment | [`research/course-spec.md`](research/course-spec.md) + [`PLAN.md`](PLAN.md) (plan, effort, audit trail of three review panels) |

> ⚠️ [`prototypes/`](prototypes/) contains **superseded, wrong** early scripts. Do not cite anything from it.

---

## Layout

```
src/dd/
  theory.py          closed forms: γ-limit, exact finite-n, mean/var existence, capacity curve
  sim.py             Monte Carlo with honest estimators (mean gated on existence; median always)
  features.py        CIFAR-10 -> raw pixels / random projection / ResNet-50 features (cached)
  exp1_threshold.py  X1  -> results/fig1_threshold.png, table1_threshold.json
  exp2_stress.py     X2  -> results/fig2_stress.png,    table2_stress.json      (the elimination)
  exp4_bartlett.py   X4  -> results/fig4_bartlett.png,  table4_bartlett.json    (inconclusive)
report/
  CONTEXT.md         the writing brief
  shared/            derivation.tex + derivation.pdf  (shared appendix, both reports)
results/             figures + JSON tables (committed). features.npz is gitignored and rebuilt
research/            notes, bibliography, course spec, and the abandoned conformal-prediction material
```

## Reproducing

```bash
uv venv --python 3.11 .venv && source .venv/bin/activate
uv pip install torch torchvision numpy matplotlib

python -m src.dd.exp1_threshold   # ~3.5 min  -> Fig 1
python -m src.dd.exp2_stress      # ~30 s (first run downloads CIFAR-10 and builds the cache, ~2 min) -> Fig 2
python -m src.dd.exp4_bartlett    # ~4 s -> Fig 4
```

Python 3.11 · torch 2.15 · numpy. Runs on an Apple M4 (MPS); no CUDA required. Every formula is validated against
Monte Carlo in the same script that uses it, so a transcription error cannot pass silently.

## What this is not

Not a new theorem — `{n−1, n, n+1}` and the exact formula are
[Belkin–Hsu–Xu 2020](https://arxiv.org/abs/1903.07571). Not a statement about deep networks — two feature maps, one
dataset, the linear/kernel regime. Not a mechanism for the breakdown in result 4 — that is future work and is
labelled as such.
