"""X1 -- the threshold study. Table 1 + Figure 1.

Methodological rule enforced here:
  * where the risk's SECOND moment exists, compare like with like (mean formula vs sample mean);
  * elsewhere report the MEDIAN + 5-95%, and never pretend a sample mean is a measurement.
  * the ridge (lambda>0) curve is shown as a stable reference from which lambda->0 is a limit.
"""
import json, time
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .theory import (risk_asymptotic, risk_exact, norm_sq_cor1, validity_radius,
                     mean_exists, var_exists, risk_ridge_exact)
from .sim import risk_samples, summarize

R2, S2 = 1.0, 0.25
KS = (-20, -10, -5, -3, -2, 2, 3, 5, 10, 20, 40, 80)


def run_table(ns=(100, 400), trials=4000):
    rows = []
    for n in ns:
        for k in KS:
            p = n + k
            if p < 5 or not mean_exists(p, n):
                continue
            s = risk_samples(n, p, R2, S2, trials=trials)
            d = summarize(s, p, n)
            d["asymptotic"] = float(risk_asymptotic(p / n, R2, S2))
            d["exact"] = risk_exact(p, n, R2, S2)
            if d["var_defined"]:
                d["err_asym"] = abs(d["asymptotic"] - d["mean"]) / d["mean"]
                d["err_exact"] = abs(d["exact"] - d["mean"]) / d["mean"]
            rows.append(d)
    return rows


def figure(rows, path="results/fig1_threshold.png"):
    fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.4))
    g = np.linspace(0.05, 4.0, 900)
    ax[0].plot(g, risk_asymptotic(g, R2, S2), "k--", lw=1.3, label=r"asymptotic $\gamma$-limit (Thm 1)")
    ge = np.array([risk_exact(int(round(gg * 200)), 200, R2, S2) for gg in g])
    ax[0].plot(g, ge, "C0-", lw=1.8, label="exact finite-$n$ mean ($n$=200)")
    ax[0].plot(g, norm_sq_cor1(g, R2, S2) / 4, "C1:", lw=1.2, label=r"$E\|\hat\beta\|^2/4$ (Col. 1)")

    rng = np.random.default_rng(3)
    lam = 0.05
    gr = np.array([0.5, 0.8, 0.95, 1.0, 1.05, 1.2, 1.6, 2.5])
    ridge = [risk_ridge_exact(200, int(round(gg * 200)), lam, R2, S2, trials=250, rng=rng).mean()
             for gg in gr]
    ax[0].plot(gr, ridge, "C2^-", ms=5, lw=1.2, label=fr"ridge $\lambda$={lam} (stable)")

    r100 = [r for r in rows if r["n"] == 100]
    m = [r for r in r100 if r["var_defined"]]
    s = [r for r in r100 if not r["var_defined"]]
    ax[0].errorbar([r["gamma"] for r in m], [r["mean"] for r in m],
                   yerr=[np.zeros(len(m)), np.zeros(len(m))], fmt="o", ms=4, color="C3",
                   label=r"MC mean ($n$=100, 2nd moment exists)")
    ax[0].errorbar([r["gamma"] for r in s], [r["median"] for r in s],
                   yerr=[[r["median"] - r["q05"] for r in s], [r["q95"] - r["median"] for r in s]],
                   fmt="o", mfc="none", ms=5, capsize=2, color="C3",
                   label="MC median 5-95% (mean infinite)")
    ax[0].axvline(1, color="grey", ls=":", lw=1)
    ax[0].set_yscale("log"); ax[0].set_ylim(1e-2, 2e2); ax[0].set_xlim(0.05, 4)
    ax[0].set_xlabel(r"$\gamma=p/n$"); ax[0].set_ylabel("excess risk")
    ax[0].set_title("The curve, the exact form, and where the peak is not a number", fontsize=9.5)
    ax[0].legend(fontsize=6.5, loc="upper right")

    for n, mk in [(100, "o"), (400, "s"), (1600, "^")]:
        ks = np.array([k for k in range(-60, 61) if abs(k) > 1])
        ps = n + ks
        ok = np.array([mean_exists(int(p), n) for p in ps])
        ks, ps = ks[ok], ps[ok]
        exact = np.array([risk_exact(int(p), n, R2, S2) for p in ps])
        asym = risk_asymptotic(ps / n, R2, S2)
        ax[1].plot(ks, np.abs(asym - exact) / exact, mk + "-", ms=3, lw=1, label=f"n={n}")
    ax[1].axhline(0.05, color="r", ls=":", lw=1, label="5% tolerance")
    ax[1].set_yscale("log"); ax[1].set_xlim(-60, 60); ax[1].set_ylim(1e-3, 3)
    ax[1].set_xlabel(r"$p-n$    (window has constant width in $p-n$, hence width $O(1/n)$ in $\gamma$)")
    ax[1].set_ylabel("|asymptotic - exact| / exact")
    ax[1].set_title("Validity law: the asymptotic curve fails in a fixed $p-n$ window", fontsize=9.5)
    ax[1].legend(fontsize=7)
    plt.tight_layout(); plt.savefig(path, dpi=140); plt.close()
    return path


if __name__ == "__main__":
    t0 = time.time()
    rows = run_table()
    json.dump(rows, open("results/table1_threshold.json", "w"), indent=1)
    print(f"{'n':>4} {'p':>5} {'gamma':>6} {'asympt':>8} {'exact':>8} {'mean':>9} {'se':>6} "
          f"{'median':>7} {'q95':>8} {'err_asym':>8} {'err_exact':>9}")
    for r in rows:
        mean_s = f"{r['mean']:9.3f}" if r['var_defined'] else "   --    "
        se_s = f"{r['se']:6.3f}" if r['var_defined'] else "  --  "
        ea = f"{r['err_asym']:7.1%}" if 'err_asym' in r else "   --  "
        ee = f"{r['err_exact']:8.1%}" if 'err_exact' in r else "   --  "
        print(f"{r['n']:4d} {r['p']:5d} {r['gamma']:6.2f} {r['asymptotic']:8.3f} {r['exact']:8.3f} "
              f"{mean_s} {se_s} {r['median']:7.3f} {r['q95']:8.1f} {ea} {ee}")
    print(f"\nvalidity radius |p-n| for 5%: {{n: k}} =",
          {n: validity_radius(n) for n in (100, 400, 1600, 6400)})
    print("=> constant in p-n, so the bad window is |gamma-1| <~ k/n  (k ~ %d)" % validity_radius(400))
    print(figure(rows))
    print(f"total {time.time()-t0:.0f}s")
