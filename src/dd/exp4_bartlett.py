"""X4 -- do the observed benign-overfitting transition sit where Bartlett et al.'s condition says?

Bartlett, Long, Lugosi, Tsigler (2020): an interpolant generalises when the effective rank is small
relative to n, i.e. r_k(Sigma) = (sum_{i>k} lam_i)^2 / sum_{i>k} lam_i^2  <<  n.
We build spike+bulk spectra with a tunable tail, sweep n through the interpolation threshold, find the
empirical n* where the interpolant finally beats the null model, and compare with the predicted r_0.
"""
import json, time
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R2, S2, D = 1.0, 0.25, 600


def spectrum(alpha, bulk_mass=0.5, r=5, D=D):
    """bulk_mass controls how much noise energy sits in the tail -- the quantity Bartlett's
    condition is actually about. Varying the exponent alone does not change it, which is why the
    first version could not discriminate."""
    bulk = np.arange(1, D - r + 1) ** (-1.0 / alpha)
    bulk = bulk / bulk.sum() * bulk_mass
    return np.concatenate([np.ones(r), bulk])


def eff_rank(ev, k=5):
    tail = ev[k:]
    return float(tail.sum() ** 2 / np.sum(tail ** 2))


def sweep(alpha, ns, r=5, bulk_mass=0.5, trials=40, rng=None):
    rng = np.random.default_rng(0) if rng is None else rng
    ev = spectrum(alpha, bulk_mass, r); s = np.sqrt(ev)
    out = {}
    for n in ns:
        te = []
        for _ in range(trials):
            b = np.zeros(D); b[:r] = rng.normal(size=r); b *= np.sqrt(R2 / np.sum(b[:r] ** 2))
            X = rng.normal(size=(n, D)) * s
            y = X @ b + rng.normal(scale=np.sqrt(S2), size=n)
            bh = (X.T @ np.linalg.solve(X @ X.T + 1e-10 * np.eye(n), y) if D > n
                  else np.linalg.solve(X.T @ X + 1e-10 * np.eye(D), X.T @ y))
            te.append(float(np.sum(ev * (bh - b) ** 2)))
        out[n] = float(np.mean(te))
    return out


if __name__ == "__main__":
    t0 = time.time(); rng = np.random.default_rng(1)
    ns = [50, 100, 200, 400, 800, 1600, 3200]
    rows = []
    for alpha, bm in ((1.0, 0.01), (1.0, 0.1), (1.0, 0.5), (1.0, 2.0)):
        ev = spectrum(alpha, bm); r0 = eff_rank(ev)
        r = sweep(alpha, ns, bulk_mass=bm, rng=rng)
        beat = [n for n in ns if n > D and r[n] < R2]        # interpolant beats null risk
        peak = max(r, key=lambda k: r[k])
        rows.append(dict(alpha=alpha, bulk_mass=bm, eff_rank=r0, peak_n=peak, peak_risk=r[peak],
                         risk={str(k): v for k, v in r.items()},
                         first_n_beating_null=beat[0] if beat else None))
        print(f"bulk_mass={bm:5.2f}  r_0(Sigma)={r0:8.1f}  peak at n={peak:5d} "
              f"(risk {r[peak]:8.2f})  first n>D beating null: {beat[0] if beat else '--'}")
        for n in ns:
            print(f"    n={n:5d}  risk={r[n]:9.3f}  {'< null' if r[n] < R2 else ''}")
    json.dump(rows, open("results/table4_bartlett.json", "w"), indent=1)
    fig, ax = plt.subplots(figsize=(6.2, 4.0))
    for row, mk in zip(rows, "os^"):
        n = [int(k) for k in row["risk"]]; v = list(row["risk"].values())
        ax.plot(n, v, mk + "-", ms=4,
                label=f"bulk mass {row['bulk_mass']}, r₀={row['eff_rank']:.0f}")
    ax.axhline(R2, color="grey", ls=":", lw=1, label="null risk")
    ax.axvline(D, color="r", ls=":", lw=1, label="n = D")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("n"); ax.set_ylabel("test risk of the interpolant")
    ax.set_title("Benign overfitting as a function of tail heaviness", fontsize=9.5)
    ax.legend(fontsize=7)
    plt.tight_layout(); plt.savefig("results/fig4_bartlett.png", dpi=140); plt.close()
    print("results/fig4_bartlett.png")
    print(f"total {time.time()-t0:.0f}s")
