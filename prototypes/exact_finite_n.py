"""Is the double-descent 'divergence' real, or an artifact of the gamma-limit?

Exact finite-sample risk for isotropic Gaussian features (derivation, 2 lines):
  p < n : R = sigma^2 * p / (n - p - 1)                   [since (X'X)^-1 ~ inverse Wishart]
  p > n : R = r^2 (p-n)/p + sigma^2 * n / (p - n - 1)     [since (XX')^-1 ~ inverse Wishart]
Cf. the asymptotic (Hastie+ Thm 1):  sigma^2 g/(1-g)  and  r^2(1-1/g) + sigma^2/(g-1).
"""
import numpy as np
rng = np.random.default_rng(7)
r2, s2 = 1.0, 0.25

def exact(n, p):
    if p < n:
        return s2 * p / max(n-p-1, 1e-9)
    return r2*(p-n)/p + s2*n/max(p-n-1, 1e-9)

def asym(n, p):
    g = p/n
    return s2*g/(1-g) if g < 1 else r2*(1-1/g) + s2/(g-1)

def mc(n, p, trials=4000, entry="gauss"):
    out = np.empty(trials)
    for t in range(trials):
        b = rng.normal(size=p); b *= np.sqrt(r2/np.sum(b**2))
        X = rng.normal(size=(n,p)) if entry=="gauss" else rng.choice([-1.,1.],size=(n,p))
        y = X@b + rng.normal(scale=np.sqrt(s2), size=n)
        bh = np.linalg.lstsq(X,y,rcond=None)[0] if p<=n else X.T@np.linalg.solve(X@X.T,y)
        out[t] = np.sum((bh-b)**2)
    return out.mean(), out.std()/np.sqrt(trials)

n = 100
print(f"n={n}, r^2={r2}, sigma^2={s2}, 4000 MC trials per point\n")
print(f"{'p':>5} {'gamma':>6} {'asymptotic':>11} {'EXACT':>9} {'MC':>10} {'MC+-':>7} {'asym err':>9} {'exact err':>9}")
for p in [101, 102, 105, 120, 150, 200, 400, 1000]:
    m, se = mc(n, p, trials=3000)
    a, e = asym(n,p), exact(n,p)
    print(f"{p:5d} {p/n:6.2f} {a:11.2f} {e:9.2f} {m:10.2f} {se:7.2f} "
          f"{abs(a-m)/m:8.1%} {abs(e-m)/m:8.1%}")

print("\n--- non-Gaussian entries (Rademacher +-1): does the exact formula still hold? ---")
print(f"{'p':>5} {'gamma':>6} {'EXACT(gauss)':>13} {'MC(rademacher)':>15} {'ratio':>7}")
for p in [101, 105, 150, 400]:
    m, se = mc(n, p, trials=2000, entry="radem")
    e = exact(n,p)
    print(f"{p:5d} {p/n:6.2f} {e:13.2f} {m:15.2f} {m/e:7.2f}")

print("\n--- variance of the risk estimate near the threshold (why MC at gamma~1 is untrustworthy) ---")
for p in [101, 120, 400]:
    m, se = mc(n, p, trials=3000)
    print(f"  p={p:4d} (gamma={p/n:.2f}): mean={m:8.2f}  se={se:6.2f}  cv={se/m:6.1%}")
