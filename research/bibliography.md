# Bibliography — the papers this project actually uses

Every arXiv ID below was resolved against the arXiv API while writing this project (title, authors and year
confirmed, not recalled). Cite from here rather than from memory.

## The one paper we verify

**[BHSX20] Belkin, Hsu & Xu (2020).** *Two models of double descent for weak features.* SIAM J. Math. Data Sci. 2(4).
[arXiv:1903.07571](https://arxiv.org/abs/1903.07571)

> **Theorem 1 is the formula this project is built on.** It gives the exact finite-sample risk of the
> minimum-ℓ₂-norm least-squares estimator, including the window `+∞ if n−1 ≤ p ≤ n+1`. We verify it against Monte
> Carlo and use it to explain where the popular γ→∞ curve fails. **Anything to do with the exact formula or the
> singularity window must be cited to this paper, not claimed as ours.**

## The curve everyone actually plots

**[HMRT22] Hastie, Montanari, Rosset & Tibshirani (2022).** *Surprises in high-dimensional ridgeless least squares
interpolation.* Annals of Statistics 50(2).
[arXiv:1903.08560](https://arxiv.org/abs/1903.08560)

> Source of the γ-limit we test against: `σ²γ/(1−γ)` below the threshold, `r²(1−1/γ) + σ²/(γ−1)` above. Their
> Theorem 1 is the *asymptotic* statement; Theorem 3 is the general-Σ version (which we cite but do not implement).

## Benign overfitting

**[BLLT20] Bartlett, Long, Lugosi & Tsigler (2020).** *Benign overfitting in linear regression.* PNAS 117(48).
[arXiv:1906.11300](https://arxiv.org/abs/1906.11300)

> Conditions under which a zero-training-error interpolant still generalises (effective rank of the design
> covariance). Experiment X4 tried to test this condition and was inconclusive — see `altA-notes.md` §13.3.

## Framing / the phenomenon

**[BHMM19] Belkin, Hsu, Ma & Mandal (2019).** *Reconciling modern machine learning practice and the bias–variance
trade-off.* PNAS 116(32). [arXiv:1812.11118](https://arxiv.org/abs/1812.11118) — the original "double descent"
empirical paper; cite for the name and the phenomenon, not for theory.

**[NKB+21] Nakkiran, Kaplun, Bansal, Yang, Barak & Sutskever (2021).** *Deep double descent: where bigger models and
more data hurt.* J. Stat. Mech. [arXiv:1912.02292](https://arxiv.org/abs/1912.02292) — model-wise / epoch-wise /
sample-wise double descent in real networks. Cite in related work; **we do not reproduce it** and must not imply
our results explain deep networks.

**[MM19] Mei & Montanari (2019).** *The generalization error of random features regression: precise asymptotics and
double descent curve.* Comm. Pure Appl. Math. [arXiv:1908.05355](https://arxiv.org/abs/1908.05355) — bridges the
linear theory to feature maps; the right citation for "the theory extends to nonlinear features".

**[CBP21] Canatar, Bordelon & Pehlevan (2021).** *Spectral bias and task–model alignment explain generalization in
kernel regression and infinitely wide neural networks.* Nature Communications 12. [arXiv:2006.13198](https://arxiv.org/abs/2006.13198)
— the "eigenlearning" closed form; **cut from scope**, list in future work as "a second closed form that predicts
whole learning curves from the kernel spectrum".

## Methods we rely on

**[DW18] Dobriban & Wager (2018).** *High-dimensional asymptotics of prediction: ridge regression and
classification.* Annals of Statistics 46(1). [arXiv:1507.03003](https://arxiv.org/abs/1507.03003) — ridge
asymptotics; the reference for "λ>0 removes the singularity", which our Fig 1 shows numerically.

**[MP67] Marchenko & Pastur (1967).** *Distribution of eigenvalues for some sets of random matrices.* Mat. Sb. 72(4).
— universality of the spectral distribution; underpins why the third- and fourth-moment assumptions matter.

**[Mui82] Muirhead (1982).** *Aspects of Multivariate Statistical Theory.* Wiley. — the inverse-Wishart moment
identities (`E[W⁻¹] = Ψ/(ν−d−1)`, variance finite iff `ν−d−1>2`) used in `theory.py` and proved in
`report/shared/derivation.tex` §E. Cite the book, not us, for these.

## Optional / related, if a related-work paragraph needs it

**[FCB22] Frei, Chatterji & Bartlett (2022).** *Benign overfitting without linearity: neural network classifiers
trained by gradient descent for noisy linear data.* [arXiv:2202.05928](https://arxiv.org/abs/2202.05928)

**[WTZ22] Wen, Teng & Zhang (2022).** *Benign overfitting in classification: provably counter label noise with larger
models.* [arXiv:2206.00501](https://arxiv.org/abs/2206.00501)

---

## Citation hygiene

- The exact formula and the `{n−1, n, n+1}` window → **[BHSX20]**. Never ours.
- The γ-limit → **[HMRT22]**.
- Inverse-Wishart moments → **[Mui82]**.
- The *significance* of the `1/(p−n)` gap, the estimator protocol, and the real-feature elimination experiment →
  ours, and only as far as `research/altA-notes.md` §13–§14 supports.
