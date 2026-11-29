# prototypes/ — SUPERSEDED, do not cite

⚠️ **Nothing in this directory may be cited in the report.** These are the exploratory scripts from the first
day of the project. They contain claims that were subsequently **shown to be wrong** and are kept only as an
honest record of how the work developed.

| file | what it did | status |
|---|---|---|
| `dd_prototype.py`, `make_figure.py`, `dd_figure.png` | first check that Hastie et al. Thm 1 matches simulation | fine as a sanity check, but superseded by `src/dd/exp1_threshold.py` |
| `exact_finite_n.py` | produced the **retracted** claim that the mean risk is infinite at `p = n+1` only | ❌ **WRONG** — the singular set is `p ∈ {n−1, n, n+1}` (Belkin–Hsu–Xu 2020). Also reported a **standard error that does not exist**. See `research/altA-notes.md` §10. |
| `h3_feasibility.py` | first "real features break the formula" measurement (+12–36%) | ❌ **INVALID** — whitened the top-*p* principal components, which forces `Cov = I` and confounds anisotropy with non-Gaussianity. See §11–§12. |
| `exp2_anisotropy_INVALID.py` | the 2×2 that produced the "+96% non-Gaussianity" headline | ❌ **INVALID, three ways** — (i) the anisotropy axis is a coordinate change, so the `predicted` values are bit-identical across it; (ii) σ² estimated in-sample but used as ground truth for synthetic arms; (iii) the "Cov=I" arm had realised condition numbers up to 1456. With honest σ² the headline falls to +27%; a matched-marginal control gives −1.1%, exonerating tails. Superseded by `src/dd/exp2_stress.py`. See §12. |

The authoritative implementations are `src/dd/theory.py`, `src/dd/sim.py`, `src/dd/exp1_threshold.py`,
`src/dd/exp2_stress.py`, `src/dd/exp4_bartlett.py`. The authoritative claims are `research/altA-notes.md` §13–§14.
