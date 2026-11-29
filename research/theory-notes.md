# Theory notes — the deficit identity and the five repairs

Working document for the report's theory section. Everything here is either (i) restated from a cited
paper, (ii) an elementary consequence we derive ourselves (**we must prove it in the appendix**), or
(iii) a claim we are testing empirically. Labels: `[CITE]`, `[PROVE]`, `[TEST]`.

---

## 0. Setup

Model $f:\mathcal{X}\to\Delta^{K}$ (pretrained ResNet-50), logits $z(x)\in\mathbb{R}^{K}$,
$\hat p(y\mid x)=\mathrm{softmax}(z(x)/T)_y$. A **score** $s(x,y)$ with the convention *higher = worse*:

| score | definition | source |
|---|---|---|
| THR / LAC | $s = 1-\hat p(y\mid x)$ | Sadinle et al. 2019 |
| APS | $s = \sum_{y':\hat p(y'\mid x)\ge \hat p(y\mid x)}\hat p(y'\mid x)$ (optionally $+u\cdot\hat p(y\mid x)$) | Angelopoulos et al. 2021 |
| RAPS | APS with a rank penalty $\lambda\,(o_y-k_{\text{reg}})^+$ | Angelopoulos et al. 2021 |

Split CP: calibration scores $S_i = s(X_i,Y_i)$, $i=1..n$, i.i.d. $\sim F_{\text{cal}}$, independent of the
test point. $k=\lceil (n+1)(1-\alpha)\rceil$, $\hat q = S_{(k)}$ (order statistic), and
$\hat C(x)=\{y: s(x,y)\le \hat q\}$, so $|\hat C|=`#\{y:\ldots\}`$.

Notation: $F_{\text{te}}$ is the CDF of $s(X,Y)$ under the **test** distribution (clean or corrupted).
$\text{cov}(\alpha)=\mathbb{P}(Y_{n+1}\in\hat C(X_{n+1}))$.

---

## 1. The deficit identity `[PROVE]` (our Lemma 1)

Conditionally on the calibration set, coverage is a one-line computation:

$$\text{cov}(\alpha)=\mathbb{E}\big[\mathbb{P}(s(X,Y)\le \hat q \mid \hat q)\big]=\mathbb{E}\big[F_{\text{te}}(\hat q)\big].$$

Write $F_{\text{cal}}$, and use $F_{\text{cal}}(\hat q)=U_{(k)}$ where $U_i=F_{\text{cal}}(S_i)\stackrel{iid}{\sim}\mathrm{Unif}(0,1)$
(continuous scores). Since $U_{(k)}\sim\mathrm{Beta}(k,n+1-k)$, $\mathbb{E}[F_{\text{cal}}(\hat q)]=k/(n+1)=1-\alpha_n$
with $\alpha_n := 1-k/(n+1)\le \alpha$ and $\alpha-\alpha_n<1/(n+1)$. Then

$$\boxed{\;\underbrace{\alpha-\text{cov}(\alpha)}_{D(\alpha)\;\text{(deficit)}}=\underbrace{\mathbb{E}\big[F_{\text{cal}}(\hat q)-F_{\text{te}}(\hat q)\big]}_{\Delta(\alpha)\;\text{(shift term)}}\;-\;\underbrace{(\tfrac{k}{n+1}-(1-\alpha))}_{\delta_n\in[0,\frac{1}{n+1})}\;}$$

Equivalently, in words that go straight into the report:

> **The coverage deficit is the excess mass of the corrupted score distribution above the clean
> threshold, minus that $\le 1/(n+1)$ finite-sample slack.**

Three immediate consequences, all of which are experiments:

**(C1) Sanity check (i.i.d. case).** $F_{\text{cal}}=F_{\text{te}}\Rightarrow\Delta=0\Rightarrow D=-\delta_n\in(-1/(n+1),0]$:
over-coverage by at most $1/(n+1)$ — the classical two-sided split-CP bound. A correct implementation must
reproduce this to $10^{-3}$. `[TEST]`

**(C2) More calibration data does not help.** As $n\to\infty$, $\hat q\to F_{\text{cal}}^{-1}(1-\alpha)=:q^\*$ a.s., hence
$D(\alpha)\to (1-\alpha)-F_{\text{te}}(q^\*) =: D_\infty(\alpha)$, a constant that **does not depend on $n$**.
The estimation term is $O(1/n)$; the shift term is $O(1)$. So for corrupted data, the coverage-vs-$n$ curve
must be **flat** for $n\gtrsim 10^3$. This is the sharpest and most counterintuitive claim in the project,
and it costs nothing to check (it is a subsample of the logits we already cache). `[TEST]`

**(C3) Coverage loss is not accuracy loss.** $D(\alpha)$ depends on $F_{\text{te}}$ only through
$\mathbb{P}_{\text{te}}(S>\hat q)$ — the mass of corrupted points whose true-class score is *just above the clean
threshold*. Accuracy depends on the whole score distribution. So the correlation between (mCE / accuracy
drop) and coverage loss is expected to be **positive but weak and non-monotone in severity**; the correlation
between the measured tail-probability difference and coverage loss is $\approx 1$ by construction. If we
observe strong accuracy–coverage coupling instead, C3 is falsified and that is itself a finding. `[TEST]`

**(C3') Non-monotonicity is expected.** $D$ can shrink at high severity if the corrupted score distribution
*compresses* (a badly corrupted ResNet-50 becomes near-uniform, so $\hat p(y\mid x)$ concentrates around
$1/K$ and few scores exceed a threshold set for a confident clean model). Watch `impulse_noise`/`gaussian_noise`
at severity 5 for this. `[TEST]`

**(C4) Bounds.** $|\Delta(\alpha)|\le\sup_q |F_{\text{cal}}(q)-F_{\text{te}}(q)|\le d_{\mathrm{TV}}(F_{\text{cal}},F_{\text{te}})$,
and the score-level TV bound is a *special case* of the Barber et al. bound
$\text{gap}\le \frac{\sum_i w_i\,d_{\mathrm{TV}}(R(Z),R(Z^i))}{1+\sum_i w_i}$ `[CITE 2202.13415]`. At ImageNet scale the
data-level ($\mathbb{R}^{150528}\times[K]$) version will be vacuous; the *score-level* version is computable and
we will report bound-tightness ratio (bound / realized gap) per corruption. This is a figure. `[TEST]`

---

## 2. Why corruption is "only" covariate shift — and where that fails `[PROVE for (a)]`

**(a) Pushforward argument.** Let $T$ be a (randomized, seed-fixed) corruption operator applied to inputs only,
$X_c=T(X)$, $Y$ untouched. If $T$ is deterministic and injective on the support, then
$P_{\text{corr}}(x_c,y)=P_{\text{clean}}(T^{-1}x_c,y)$ and therefore
$P_{\text{corr}}(y\mid x_c)=P_{\text{clean}}(y\mid T^{-1}x_c)$: the conditional is preserved, i.e. corruption is
**pure covariate shift** in the population sense. Consequence: weighted CP `[CITE 1904.06019]` is
*exactly* valid here with the right weights — the guarantee holds, and the failure we observe is 100%
attributable to weight-estimation error.

**(b) Where it stops being covariate shift.** Real corruptions are not injective: clipping, quantization,
JPEG, $\pm$8-bit rounding, and occlusion/snow *destroy* information, many $x$ collapse to one $x_c$, so
$P_{\text{corr}}(y\mid x_c)$ becomes a mixture over preimages — genuine **concept shift / label ambiguity**.
Severity 5 snow/frost/contrast are the interesting cases. So the honest framing is: *corruption is covariate
shift up to information-destroying non-injectivity, and the residual concept shift is measurable* — e.g. by
comparing the corrupted-image conditional entropy proxy on paired clean/corrupt images. `[TEST, optional]`

---

## 3. Five repairs, one object

Every method below is an attempt to estimate the same scalar: the $(1-\alpha)$ quantile $q^\*$ of the **test**
score distribution. This is the unifying thesis of the report.

| # | repair | what it changes | what it needs | guarantee | cost |
|---|---|---|---|---|---|
| R1 | **Weighted CP** `[CITE 1904.06019]` | reweights calibration measure toward $P_{\text{te}}$ | $w(x)=\frac{dP_{\text{te}}}{dP_{\text{cal}}}(x)$, estimated on *unlabeled* corrupted inputs | exact $\ge 1-\alpha$ if $w$ exact | ratio estimation in 2048-d features; weight degeneracy |
| R2 | **Corruption-augmented calibration** | replaces $F_{\text{cal}}$ by the pushforward $T_\#F_{\text{cal}}$ | the operator $T$ (or its family/severity), which we *do* have; labels stay clean | exact if $T$ matched | must guess the corruption family + severity |
| R3 | **ACI** `[CITE 2106.00170]` | moves the threshold online | a test *stream*, no labels | average over the stream, no per-batch guarantee | burn-in; no per-batch control |
| R4 | **Slack inflation** | replaces $\alpha$ by $\alpha-\varepsilon$ | a bound $\varepsilon\ge\sup_q|F_{\text{cal}}-F_{\text{te}}|$ | valid, conservative | set-size blow-up (the price of validity) |
| R5 | **Pseudo-label calibration** `[CITE 2602.14913]` | plugs $\hat p(\cdot\mid x_c)$ into the score expectation | nothing (unlabeled only) | none | inherits target miscalibration |

**R1 error bound `[PROVE]`.** If the estimated weights satisfy $\hat w(x)/w(x)\in[1,1+\varepsilon]$ pointwise,
then the tilted score distribution $\tilde F$ obeys $d_{\mathrm{TV}}(\tilde F,F_{\text{te}})\le \varepsilon/2$,
hence by Lemma 1 the deficit after weighting is at most $\varepsilon/2+\delta_n$. *Prediction:* with a logistic-regression
ratio on penultimate features, $\varepsilon$ stays moderate for mild corruptions (blur/compression) and blows up for
severe ones (better separability of clean vs. corrupted in feature space), so R1 should help most exactly where the
CDF gap is smallest, i.e. R1's benefit is **anti-correlated with need**. That would be a genuinely interesting
negative result. `[TEST]`

**R5 bias `[PROVE/argue]`.** Any label-free estimator of $\mathbb{P}_{\text{te}}(S>\hat q)$ must substitute
$\hat p(y\mid x)$ for $P_{\text{te}}(y\mid x)$, so its bias is controlled by the target calibration error of the
shifted model: label-free calibration is exact **iff** the corrupted model is calibrated on corrupted data, which
is false precisely because of the shift. Test: residual gap after R5 regressed on target ECE. `[TEST]`

**R3's honesty requirement `[CITE]`.** ACI bounds $|\frac1T\sum_t \text{err}_t-\alpha|\lesssim \frac{\text{const}}{\eta T}+\eta$.
It says nothing about $\mathbb{P}(Y\in\hat C(X))$ on a single batch. Since every ImageNet-C number is a *batch*
number, ACI must be run as a stream over the test set and reported as a cumulative-coverage curve, with the
burn-in cost and the final value both shown. This methodological point is worth one paragraph in the report — it is
the most common error in student (and some published) evaluations of ACI.

---

## 4. Efficiency side (don't forget it)

Coverage alone is gameable: `1000-label sets cover 100%`. Every coverage number pairs with

- average set size $|\hat C|$ and the **inefficiency** metric of Angelopoulos et al. `[CITE 2009.14193]`;
- the **coverage–size Pareto curve** obtained by sweeping $\alpha\in[0.01,0.5]$ (free with cached logits);
- **worst-class coverage** and class-conditional coverage spread. Marginal coverage can be restored by any of
  R1–R4, but conditional coverage cannot be restored without exchangeability `[CITE 1903.04684]`. Mondrian
  (per-class) thresholds are the natural fix and cost almost nothing to evaluate — include as R6.

The headline metric for the report should be a single 2-D plot: (coverage gap, set size) per corruption, clean vs.
each repair, with the target corner marked. That one figure carries the whole story.

---

## 5. Scope guard

Out of scope (deliberately, to keep the project finishable): full conformal (compute), cross-conformal /
CV+ (adds nothing here), Conformal Training `[CITE]`-style retraining, VAE-based scores (WQLCP), and
transported calibration (TCC). Mention them in related work, do not implement.
