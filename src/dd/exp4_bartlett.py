"""X4 -- does Bartlett et al.'s effective-rank condition predict WHEN interpolation becomes benign?

Bartlett, Long, Lugosi & Tsigler (2020): the min-norm interpolant generalises when the tail of the
spectrum is spread out relative to n, i.e. the effective rank

    r_k(Sigma) = (sum_{i>k} lam_i)^2 / sum_{i>k} lam_i^2      (Bartlett et al. eq. for the tail)

is small compared with n (and the tail's total mass is small).

The first version of this experiment varied the tail *exponent* with the tail mass held fixed, and got
identical risk curves -- because r_k is scale-invariant, and because a spike-dominated spectrum barely
notices its tail. This version varies the tail *shape* while keeping its total mass a fixed multiple of
the spike, so r_k spans two orders of magnitude, and then asks whether the n at which the interpolant
starts to beat the null model tracks r_0.
"""
import json, time
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R2, S2, D, R_SPIKE = 1.0, 0.25, 400, 4


def spectrum(tail_exp, tail_mass=0.5, D=D, r=R_SPIKE):
    """spike: r directions with lam=1. tail: (D-r) directions with lam ~ i^-(1+tail_exp),
    rescaled so the tail's TOTAL mass is tail_mass (shape varies, mass does not)."""
    idx = np.arange(1, D - r + 1)
    tail = idx ** (-(1.0 + tail_exp)); tail = tail / tail.sum() * tail_mass
    return np.concatenate([np.ones(r), tail])


def eff_rank(ev, k=R_SPIKE):
    t = ev[k:]
    return float(t.sum() ** 2 / np.sum(t ** 2))


def risk(ev, n, trials=60, rng=None):
    rng = np.random.default_rng(0) if rng is None else rng
    s = np.sqrt(ev); out = np.empty(trials)
    for t in range(trials):
        b = np.zeros(D); b[:R_SPIKE] = rng.normal(size=R_SPIKE)
        b *= np.sqrt(R2 / np.sum(b[:R_SPIKE] ** 2))
        X = rng.normal(size=(n, D)) * s
        y = X @ b + rng.normal(scale=np.sqrt(S2), size=n)
        bh = (X.T @ np.linalg.solve(X @ X.T + 1e-12 * np.eye(n), y) if n < D
              else np.linalg.solve(X.T @ X + 1e-12 * np.eye(D), X.T @ y))
        out[t] = float(np.sum(ev * (bh - b) ** 2))
    return float(np.mean(out))


if __name__ == "__main__":
    t0 = time.time(); rng = np.random.default_rng(3)
    ns = np.unique(np.round(np.logspace(np.log10(8), np.log10(6000), 22)).astype(int))
    rows = []
    print(f"{'tail_exp':>8} {'r_0(Sigma)':>11} {'n* (risk<0.5 null)':>20} {'n*/r_0':>8}")
    for te in (0.2, 0.5, 1.0, 2.0):
        ev = spectrum(te); r0 = eff_rank(ev)
        rr = {int(n): risk(ev, int(n), rng=rng) for n in ns}
        beat = [n for n in sorted(rr) if rr[n] < 0.5 * R2]
        nstar = beat[0] if beat else None
        rows.append(dict(tail_exp=te, eff_rank=r0, n_star=nstar, ratio=(nstar / r0) if nstar else None,
                         risk={str(k): v for k, v in rr.items()}))
        print(f"{te:8.2f} {r0:11.1f} {str(nstar):>20} {(nstar/r0 if nstar else float('nan')):8.2f}")
    # --- second factor: hold the tail SHAPE and n fixed, vary the tail's MASS ---
    print(f"\nsecond factor -- tail mass at fixed shape (exp 1.0) and n=200 < D (interpolating):")
    n_fix = 200; mass_rows = []          # 200 < D: interpolating regime, where the tail can matter
    print(f"{'tail_mass':>10} {'r_0(Sigma)':>11} {'risk':>9} {'benign?':>8}")
    for tm in (0.01, 0.1, 1.0, 10.0, 100.0):
        ev = spectrum(1.0, tail_mass=tm); r0 = eff_rank(ev)
        rr = risk(ev, n_fix, rng=rng)
        mass_rows.append(dict(tail_mass=tm, eff_rank=r0, n=n_fix, risk=rr, benign=bool(rr < 0.5*R2)))
        print(f"{tm:10.2f} {r0:11.1f} {rr:9.3f} {str(rr < 0.5*R2):>8}")
    json.dump(dict(shape=rows, mass=mass_rows), open("results/table4_bartlett.json", "w"), indent=1)

    fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.2))
    for row, mk in zip(rows, "os^D"):
        n = [int(k) for k in row["risk"]]; v = list(row["risk"].values())
        ax[0].plot(n, v, mk + "-", ms=4, lw=1,
                   label=f"tail exp {row['tail_exp']}, $r_0$={row['eff_rank']:.0f}")
        if row["n_star"]:
            ax[0].plot([row["n_star"]], [0.5 * R2], mk, ms=11, mfc="none", mew=1.6, color="k")
    ax[0].axhline(R2, color="grey", ls=":", lw=1, label="null risk")
    ax[0].axhline(0.5 * R2, color="k", ls=":", lw=.8, label="half null")
    ax[0].set_xscale("log"); ax[0].set_yscale("log")
    ax[0].set_xlabel("n"); ax[0].set_ylabel("test risk of the interpolant")
    ax[0].set_title("Benign overfitting vs sample size, by tail shape", fontsize=9.5)
    ax[0].legend(fontsize=6)

    m = [r["tail_mass"] for r in mass_rows]; rv = [r["risk"] for r in mass_rows]
    ax[1].plot(m, rv, "o-", ms=6, color="C3")
    ax[1].axhline(0.5 * R2, color="k", ls=":", lw=.8, label="half null (benign)")
    ax[1].set_xscale("log"); ax[1].set_yscale("log")
    ax[1].set_xlabel("tail total mass (shape and n fixed)")
    ax[1].set_ylabel(f"test risk at n={n_fix}")
    ax[1].set_title("Second factor: how much noise energy sits in the tail", fontsize=9.5)
    ax[1].legend(fontsize=7)
    plt.tight_layout(); plt.savefig("results/fig4_bartlett.png", dpi=140); plt.close()
    print("results/fig4_bartlett.png"); print(f"total {time.time()-t0:.0f}s")
