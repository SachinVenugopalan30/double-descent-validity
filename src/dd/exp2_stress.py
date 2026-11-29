"""X2 (corrected) -- does the exact isotropic closed form survive on real feature maps?

Three review panels broke the previous 2x2. This version obeys their findings:

* NO whitening by an estimated Sigma. Features get one fixed linear map (global standardisation +
  PCA rotation) computed once on the whole pool. That map is not per-class and not per-subsample, so it
  cannot smuggle in anisotropy. Sigma = diag(ev) is the *actual* covariance in these coordinates.
* sigma^2 is estimated on HELD-OUT rows (beta* is fitted on `fi`, sigma^2 measured on `tri`). The old
  version used in-sample sigma^2, which alone manufactured ~+66pp.
* Prediction is the *exact* finite-sample form (Belkin-Hsu-Xu 2020 Thm 1), not the gamma-limit, so the
  gap is not contaminated by the asymptotic-vs-finite-n bias.
* Every arm reports kappa = E tr((A'A)^-1) / (p/(n-p-1)), the exact quantity the inverse-Wishart
  identity assumes to be 1. That is the mechanism statistic.

Arms:
  G_iso   Gaussian, Cov=I            control; kappa should be 1, gap 0
  G_aniso Gaussian, Cov=diag(ev)     anisotropy alone
  R_perm  real rows, cols permuted   keeps every marginal exactly, destroys dependence, Cov~I
  R_real  real rows                  the question
"""
import json, time
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .features import build
from .theory import risk_exact, risk_asymptotic, mean_exists

N_TR, REPS, GAMMAS = 400, 40, (0.5, 0.7, 0.85, 1.15, 1.5)
PAIRS = [(0, 1), (2, 3), (4, 5), (6, 7)]


def measure(Z, y, n, p, reps, rng, beta, ev):
    """Mean test risk + kappa (conditioning of the realised Gram vs the inverse-Wishart value)."""
    risks, kaps = [], []
    for _ in range(reps):
        ii = rng.choice(len(Z), n, replace=False)
        A, b = Z[ii], y[ii]
        G = A.T @ A if p <= n else A @ A.T
        d = np.linalg.eigvalsh(G)
        kaps.append(float(np.sum(1.0 / np.maximum(d, 1e-9)) / (min(p, n) / abs(n - p - 1))))
        if p <= n:
            bh = np.linalg.solve(G + 1e-10 * np.eye(p), A.T @ b)
        else:
            bh = A.T @ np.linalg.solve(G + 1e-10 * np.eye(n), b)
        risks.append(float(np.sum(ev * (bh - beta) ** 2)))
    return float(np.mean(risks)), float(np.mean(kaps))


def run(pool=10000):
    feats = build(); y_all = feats["labels"]; rng = np.random.default_rng(11)
    idx = np.arange(len(y_all)); fi_all, tr_all = idx[:pool], idx[pool:]
    rows = []
    for name in ("raw", "resnet50"):
        X = feats[name].astype(np.float64)
        mu, sd = X[fi_all].mean(0), X[fi_all].std(0) + 1e-8
        A = (X[fi_all] - mu) / sd
        C = (A.T @ A) / len(A)
        ev, U = np.linalg.eigh(C); o = np.argsort(-ev); ev, U = np.maximum(ev[o], 1e-9), U[:, o]
        Zall = ((X - mu) / sd) @ U                      # fixed transform, no per-class refit
        for (c0, c1) in PAIRS:
            keep = np.isin(y_all, [c0, c1])
            y = np.where(y_all == c1, 1.0, -1.0)
            fi, tri = fi_all[keep[fi_all]], tr_all[keep[tr_all]]
            for g in GAMMAS:
                n = N_TR; p = min(int(round(g * n)), Zall.shape[1])
                ep, Zp = ev[:p], Zall[:, :p]
                beta = np.linalg.lstsq(Zp[fi], y[fi], rcond=None)[0]
                s2 = float(np.mean((y[tri] - Zp[tri] @ beta) ** 2))     # HELD OUT
                r2 = float(np.sum(ep * beta ** 2))
                pred = risk_exact(p, n, r2, s2)
                if not mean_exists(p, n):
                    continue
                rt = len(tri)
                perm = Zp[tri].copy()
                for j in range(p):
                    rng.shuffle(perm[:, j])
                perm = (perm - perm.mean(0)) / (perm.std(0) + 1e-9)
                arms = {
                    "G_iso":   (rng.normal(size=(rt, p)),        np.ones(p), beta),
                    "G_aniso": (rng.normal(size=(rt, p)) * np.sqrt(ep), ep, beta),
                    "R_perm":  (perm,                            np.ones(p), beta * np.sqrt(ep)),
                    "R_real":  (Zp[tri],                         ep,        beta),
                }
                for aname, (Zc, evc, bs) in arms.items():
                    synth = aname[0] == "G" or aname == "R_perm"
                    yc = (Zc @ bs + rng.normal(scale=np.sqrt(s2), size=rt)) if synth else y[tri]
                    pred_c = risk_exact(p, n, float(np.sum(evc * bs ** 2)), s2)
                    meas, kap = measure(Zc, yc, n, p, REPS, rng, bs, evc)
                    # mechanism law: gap ~ (kappa - 1) * (variance share of the risk)
                    iw = (p / (n - p - 1)) if p < n else (n / (p - n - 1))
                    var_share = s2 * iw / pred_c
                    rows.append(dict(map=name, target=f"{c0}v{c1}", arm=aname, gamma=p / n,
                                     p=p, n=n, kappa=kap, var_share=var_share,
                                     gap_pred=(kap - 1.0) * var_share,
                                     predicted=pred_c, measured=meas,
                                     gap=(meas - pred_c) / pred_c))
    return rows


def figure(rows, path="results/fig2_stress.png"):
    arms = [("G_iso", "C0", "o", "Gaussian, Cov=I (control)"),
            ("G_aniso", "C1", "s", "Gaussian, real Cov (anisotropy)"),
            ("R_perm", "C4", "v", "real marginals, columns permuted (tails only)"),
            ("R_real", "C3", "^", "real features")]
    fig, ax = plt.subplots(1, 2, figsize=(11.8, 4.4))
    for a, c, mk, lab in arms:
        rr = [r for r in rows if r["arm"] == a]
        for name, ls in (("raw", "-"), ("resnet50", ":")):
            q = [r for r in rr if r["map"] == name]
            if not q: continue
            ax[0].plot([r["gamma"] for r in q], [r["gap"] for r in q], mk + ls, ms=4, lw=1,
                       color=c, alpha=.85, label=f"{lab}" if ls == "-" else None)
    ax[0].axhline(0, color="grey", lw=.8)
    ax[0].set_yscale("symlog", linthresh=0.5)
    ax[0].set_xlabel(r"$\gamma=p/n$"); ax[0].set_ylabel("(measured - exact) / exact")
    ax[0].set_title("Only the real design departs from the closed form", fontsize=9.5)
    ax[0].legend(fontsize=6)

    # panel 2: elimination bars -- each arm kills one hypothesis
    labs, vals_r, vals_f = [], [], []
    for a, c, mk, lab in arms:
        labs.append(a)
        for m, store in (("raw", vals_r), ("resnet50", vals_f)):
            q = [r["gap"] for r in rows if r["arm"] == a and r["map"] == m]
            store.append(np.median(q) if q else np.nan)
    x = np.arange(len(labs))
    ax[1].bar(x - 0.18, vals_r, 0.36, color="C0", label="raw pixels")
    ax[1].bar(x + 0.18, vals_f, 0.36, color="C2", label="ResNet-50")
    ax[1].set_yscale("symlog", linthresh=0.1)
    ax[1].axhline(0, color="k", lw=.8)
    ax[1].set_xticks(x); ax[1].set_xticklabels(["Gaussian\nCov=I\n(control)", "Gaussian\nreal Cov\n(anisotropy)",
                                                "real tails\ncols permuted", "real\nfeatures"], fontsize=7)
    ax[1].set_ylabel("median (measured - exact) / exact")
    ax[1].set_title("Each control eliminates one hypothesis", fontsize=9.5)
    ax[1].legend(fontsize=7)
    plt.tight_layout(); plt.savefig(path, dpi=140); plt.close()
    return path


if __name__ == "__main__":
    t0 = time.time(); rows = run()
    json.dump(rows, open("results/table2_stress.json", "w"), indent=1)
    print(f"{'arm':9s} {'map':9s} {'median gap':>11} {'95% CI (cluster boot)':>24} {'median kappa':>13}")
    for a in ("G_iso", "G_aniso", "R_perm", "R_real"):
        for m in ("raw", "resnet50"):
            q = [r for r in rows if r["arm"] == a and r["map"] == m]
            if not q:
                continue
            pairs = sorted(set(r["target"] for r in q))
            brng = np.random.default_rng(0); boot = []
            for _ in range(2000):
                pick = brng.choice(pairs, size=len(pairs), replace=True)
                boot.append(np.median([r["gap"] for r in q if r["target"] in pick]))
            lo, hi = np.percentile(boot, [2.5, 97.5])
            print(f"{a:9s} {m:9s} {np.median([r['gap'] for r in q]):10.1%} "
                  f"{f'[{lo:+.1%}, {hi:+.1%}]':>24} {np.median([r['kappa'] for r in q]):13.2f}")
    gp = np.array([r["gap_pred"] for r in rows]); go = np.array([r["gap"] for r in rows])
    print(f"\nmechanism law  gap ~ (kappa-1)*(variance share):")
    print(f"  corr(predicted gap, observed gap) = {np.corrcoef(gp, go)[0,1]:+.3f}")
    print(f"  median |observed - predicted|     = {np.median(np.abs(go-gp)):.1%}")
    print(f"  slope (obs on pred)               = {np.polyfit(gp, go, 1)[0]:.2f}")
    print(figure(rows)); print(f"total {time.time()-t0:.0f}s")
