"""X2 -- which assumption actually fails on real feature maps: isotropy, or Gaussianity?

The isotropic closed form needs TWO things: x Gaussian, and Cov(x) = I. Real feature maps violate
both. A naive comparison confounds them (and gives absurd gaps). So we run a 2x2:

                     Gaussian x          real x
    Cov = I       (A) control        (B) non-Gaussianity only
    Cov = Sigma   (C) anisotropy     (D) both  (= what a practitioner does)

Every condition uses the SAME target beta* and residual variance sigma^2, estimated on a held-out
pool. Prediction = the isotropic formula with r^2 = beta*'Sigma beta* (what you would plug in if you
never checked isotropy). Measured = risk of the min-norm/OLS fit under that condition's design.
"""
import json, time
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .features import build
from .theory import risk_asymptotic

N_TR, REPS, GAMMAS = 400, 40, (0.5, 0.7, 0.85, 1.15, 1.5)
PAIRS = [(0, 1), (2, 3), (4, 5), (6, 7)]


def fit_measured(Z, y, n, p, reps, rng, beta_star, ev):
    """Mean test risk (db' Sigma db) of the min-norm/OLS fit on n of the pool rows."""
    out = np.empty(reps)
    for t in range(reps):
        ii = rng.choice(len(Z), n, replace=False)
        A, b = Z[ii], y[ii]
        if p <= n:
            bh = np.linalg.solve(A.T @ A + 1e-8 * np.eye(p), A.T @ b)
        else:
            bh = A.T @ np.linalg.solve(A @ A.T + 1e-8 * np.eye(n), b)
        d = bh - beta_star
        out[t] = float(np.sum(ev * d ** 2))       # risk under the true covariance
    return out


def run(pool=10000):
    feats = build()
    y_all = feats["labels"]; rng = np.random.default_rng(7)
    idx = np.arange(len(y_all)); fit_idx, tr_idx = idx[:pool], idx[pool:]
    rows = []
    for name in ("raw", "randproj", "resnet50"):
        X = feats[name].astype(np.float64)
        mu = X[fit_idx].mean(0)
        A = X[fit_idx] - mu
        C = (A.T @ A) / len(A)
        ev, U = np.linalg.eigh(C); o = np.argsort(-ev); ev, U = ev[o], U[:, o]
        ev = np.maximum(ev, 1e-9)
        Zall = (X - mu) @ U                       # PCA basis, Cov = diag(ev)
        for (c0, c1) in PAIRS:
            keep = np.isin(y_all, [c0, c1])
            y = np.where(y_all == c1, 1.0, -1.0)
            fi, tri = fit_idx[keep[fit_idx]], tr_idx[keep[tr_idx]]
            for g in GAMMAS:
                n = N_TR; p = min(int(round(g * n)), Zall.shape[1])
                ep, Zp = ev[:p], Zall[:, :p]
                beta_star = np.linalg.lstsq(Zp[fi], y[fi], rcond=None)[0]
                resid = float(np.mean((y[fi] - Zp[fi] @ beta_star) ** 2))
                r2 = float(np.sum(ep * beta_star ** 2))
                pred = float(risk_asymptotic(p / n, r2, resid))
                sig = np.sqrt(ep)
                rt = len(tri)
                conds = {                    # (design rows, coord variances, beta in those coords)
                    "A_gauss_iso":   (rng.normal(size=(rt, p)),      np.ones(p), beta_star * sig),
                    "B_real_iso":    (Zp[tri] / sig,                 np.ones(p), beta_star * sig),
                    "C_gauss_aniso": (rng.normal(size=(rt, p)) * sig, ep,        beta_star),
                    "D_real_aniso":  (Zp[tri],                        ep,        beta_star),
                }
                for cname, (Zc, ev_c, bs) in conds.items():
                    pred_c = float(risk_asymptotic(p / n, float(np.sum(ev_c * bs ** 2)), resid))
                    # synthetic conditions MUST regenerate the response from the synthetic design,
                    # otherwise y is unrelated to z and the "noise" is the whole signal.
                    yc = (Zc @ bs + rng.normal(scale=np.sqrt(resid), size=len(Zc))
                          if cname[0] in "AC" else y[tri])
                    s = fit_measured(Zc, yc, n, p, REPS, rng, bs, ev_c)
                    rows.append(dict(map=name, target=f"{c0}v{c1}", cond=cname, gamma=p / n,
                                     p=p, r2=float(np.sum(ev_c * bs ** 2)), sigma2=resid,
                                     predicted=pred_c, measured=float(s.mean()),
                                     se=float(s.std(ddof=1) / np.sqrt(len(s))),
                                     gap=(float(s.mean()) - pred_c) / pred_c))
    return rows


def figure(rows, path="results/fig2_anisotropy.png"):
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.0), sharey=True)
    order = ["A_gauss_iso", "B_real_iso", "C_gauss_aniso", "D_real_aniso"]
    titles = ["A: Gaussian, Cov=I\n(control)", "B: real x, Cov=I\n(non-Gaussianity only)",
              "C: Gaussian, real Cov\n(anisotropy only)", "D: real x, real Cov\n(both)"]
    for ax, c, t in zip(axes, order, titles):
        rr = [r for r in rows if r["cond"] == c]
        for name, col in zip(("raw", "randproj", "resnet50"), ("C0", "C1", "C2")):
            q = [r for r in rr if r["map"] == name]
            ax.plot([r["gamma"] for r in q], [r["gap"] for r in q], "o-", ms=4, color=col,
                    lw=1, label=name)
        ax.axhline(0, color="grey", lw=.8)
        ax.set_yscale("symlog", linthresh=1)
        ax.set_title(t, fontsize=9); ax.set_xlabel(r"$\gamma$")
        ax.legend(fontsize=6)
    axes[0].set_ylabel("(measured - isotropic) / isotropic")
    plt.tight_layout(); plt.savefig(path, dpi=140); plt.close()
    return path


if __name__ == "__main__":
    t0 = time.time()
    rows = run()
    json.dump(rows, open("results/table2_anisotropy.json", "w"), indent=1)
    for c in ["A_gauss_iso", "B_real_iso", "C_gauss_aniso", "D_real_aniso"]:
        g = np.array([r["gap"] for r in rows if r["cond"] == c])
        print(f"{c:15s} median gap {np.median(g):+8.1%}   range {g.min():+8.1%} .. {g.max():+8.1%}")
    for name in ("raw", "randproj", "resnet50"):
        g = np.array([r["gap"] for r in rows if r["cond"] == "D_real_aniso" and r["map"] == name])
        print(f"    D[{name:9s}] median {np.median(g):+8.1%}")
    print(figure(rows)); print(f"total {time.time()-t0:.0f}s")
