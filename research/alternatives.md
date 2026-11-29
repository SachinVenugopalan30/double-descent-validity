# Pivot assessment — `List-Of-Possible-Projects.pdf` vs. staying with conformal prediction

Written 2026-11-28, for a 2026-12-07 deadline (9 days), 10–15 page individual reports.

## 1. What that PDF actually is

28 slides of **data-mining project prompts**, of the form "here is a dataset, here are 3 KDD papers, find
patterns". Characters of the deck: `Hanghang Tong`, `Leman Akoglu`, `Christos Faloutsos`, and URLs under
`cs.stonybrook.edu/~leman/courses/13CSE512/` (= CSE 512 Data Mining, Stony Brook) and
`andrew.cmu.edu/user/lakoglu/courses/95828/S17/` (CMU 95-828). The papers cited run 2002–2017. Page 1 also has a
rubric that is **not** your course's rubric (submit source code, credit 3rd-party code, "a certain amount of
coding from each team is expected").

It is a recycled deck from a different course, and it is about *applications of ML*, not *statistical learning
theory*. Only P17 (fairness) has any theory content at all.

## 2. The datasets are partly dead (checked 2026-11-28)

| project | URL | status |
|---|---|---|
| P1 StarPlus fMRI | `cs.cmu.edu/afs/.../theo-81/www/` | **alive** (real `.mat` files, 12 subjects) |
| P5 brain networks | `andrew.cmu.edu/.../brainnetworks.rar` | **alive** (388 KB) |
| P17 UCI adult / german / COMPAS | archive.ics.uci.edu, github | **alive** |
| P12 SNAP, DBLP xml, P4 sensor dir | snap.stanford.edu, dblp, cs.cmu.edu | alive (directory listings) |
| P10 NBA (leman 512) | `cs.stonybrook.edu/~leman/.../databasebasketball2.0.zip` | **404** |
| P16 StreamSpot | `www3.cs.stonybrook.edu/~emanmoor/streamspot/` | **403** |
| P22 TaxiBJ | `github.com/lucktroy/DeepST/.../TaxiBJ` | **404** |
| P6 IMDB (infoChimps) | `infochimps.com/tags/imdb` | **301 → gone** |
| P13 ArnetMiner | `arnetminer.org/citation` | **domain squatted** — now serves a gambling site ("ROYALTOGEL") |

So "easier" is partly false: a third of the suggested datasets need substitution before you can start, and the
project prompts assume a data-mining deliverable (a system + an AUC table), which is the opposite of what an SLT
instructor grades.

## 3. Fit against *your* syllabus

Your catalog description: *probability distributions, statistical decision theory, supervised and unsupervised
learning, complexity-regularized estimation, generalization bounds, VC dimension, Rademacher complexity,
optimization for machine learning, deep neural networks*, plus the objective *"use learning theory to explain the
design of ML algorithms."*

| candidate | theory content | compute | risk that grader sees "not SLT" |
|---|---|---|---|
| 22 data-mining projects | ~none (except P17) | medium–high (graph mining, big data) | **high** |
| **Conformal prediction under corruption** (current) | exchangeability, concentration, TV coverage-gap bounds | 4–6 h measured, one overnight | medium — mitigated by the Lemma-1 theory section |
| Double descent + benign overfitting | closed-form theory to compare against | **minutes** (numpy) | **low** |
| Generalization-bound zoo (Rademacher / PAC-Bayes / norm bounds) | literally the syllabus | hours (small nets, CPU) | **lowest** |
| Implicit bias / max-margin (Soudry et al.) | optimization + generalization | trivial | low |

## 4. Three pivots worth considering, ranked

### Alt A — "When does overfitting not hurt?" double descent + benign overfitting  ← best pivot
- **Theory to reproduce:** Hastie, Montanari, Rosset, Tibshirani (2022) *Surprises in High-Dimensional Ridgeless
  Least Squares* (arXiv:1903.08560); Mei & Montanari (2019) *The generalization error of random features
  regression*; Bartlett, Long, Lugosi, Tsigler (2020) *Benign overfitting in linear regression* (PNAS).
- **What you do:** derive/implement the closed-form risk curve $R(\lambda,\psi)$ for random-feature and ridgeless
  regression as a function of the eigenvalue spectrum; simulate the same thing in numpy; show the double-descent
  peak, the interpolation threshold, and the benign-overfitting regime (label noise + spike spectrum). Then repeat
  on real features (pretrained ResNet-50 features of CIFAR/MNIST) to test whether the theory predicts the observed
  peak location.
- **Why it's strong for SLT:** an *exact* theory that you can plot against experiment. That is the ideal
  theory-course report: "the formula predicts where the peak is, and here is the measurement."
- **Effort:** compute is minutes; the work is the derivation + writing. ~2 days. Very low risk.
- **Weakness:** it is a reproduction plus an extension, so novelty is thin — but your guidelines explicitly allow
  "perform experiments with an existing method described in a published paper."

### Alt B — "Which generalization bounds are actually tight?"
- **Papers:** Neyshabur et al. (2015) *Exploring generalization in deep learning*; Bartlett & Mendelson (2002)
  *Rademacher and Gaussian complexities*; Jiang et al. (2020) *Fantastic generalization measures and where to find
  them*; Dziugaite & Roy (2017) *Computing nonvacuous PAC-Bayes bounds*.
- **What you do:** train small nets (MNIST/Fashion/CIFAR-10 subsets, CPU-feasible) across widths/depths/dataset
  sizes; compute Rademacher complexity (empirical, via random sign flips on the loss class), norm-product bounds,
  and a PAC-Bayes bound; plot bound-vs-test-error across the sweep and quantify tightness/correlation.
- **Why it's strong:** the cleanest possible match to the syllabus (VC, Rademacher, complexity-regularized
  estimation). Also has a guaranteed "interesting" finding: most bounds are vacuous, and Dziugaite–Roy's
  PAC-Bayes trick is the exception — that contrast is a good narrative.
- **Effort:** ~3 days (training sweeps + bound implementations). Highest SLT-signal, more code.
- **Weakness:** the punchline is partly known; needs care to avoid "we confirmed bounds are loose."

### Alt C — Implicit bias of gradient descent on separable data
- **Paper:** Soudry, Hoffer, Nacson, Gunasekar, Srebro (2018) *The implicit bias of gradient descent on separable
  data* (JMLR). Optionally Gunasekar et al. (2018) on matrix factorization.
- **What you do:** verify the $\Theta(1/\log t)$ convergence to the max-margin direction, the effect of
  initialization scale, momentum, and label noise; extend to logistic regression on real linearly-separable-ish
  data and a two-layer net.
- **Effort:** ~1.5 days, lowest risk of all.
- **Weakness:** thinnest report — risks reading as a homework re-implementation. Would need an extension.

## 5. Recommendation

> **Update 2026-11-28 (later same day):** Alt A has now been researched in depth and prototyped — see
> [`altA-notes.md`](altA-notes.md) and `../prototypes/dd_figure.png`. The closed form was verified against
> simulation to 1.6% median error in 2.2 s of compute. The recommendation below is therefore under active
> revision: Alt A is now a genuine contender, and the deciding factor is no longer effort but *novelty risk*
> (Alt A must be framed as a stress test of a known theory) versus *operational risk* (CP depends on a 74 GB
> download and an overnight run).

**Stay with conformal prediction**, for three reasons that have nothing to do with novelty:

1. **The bottleneck is writing, not computing.** Two 13-page reports in 9 days is the binding constraint. Both
   options cost the same to write. Pivoting spends 1–2 of the 9 days re-doing literature and setup to save 4 hours
   of machine time that we have already measured and de-risked.
2. **It is already ~60% done at the design level** — data sources verified, throughput measured, theory sketched
   with a concrete lemma, bibliography annotated.
3. **The data-mining list is a trap**, not a shortcut: a third of the datasets are 404/squatted, and the deliverable
   it implies (a system + AUC) is what an SLT grader is least likely to reward.

**But if the goal is to maximize "obviously statistical learning theory" per hour of work, take Alt A.** It needs
no GPU, no dataset download, and its theory section is a closed-form risk formula — which is exactly the flavor of
the course. It would be my pick if the team's honest worry is "will the instructor think this is a vision project?"

**Do not take Alt C** unless you have a specific extension in mind; the other two dominate it.
