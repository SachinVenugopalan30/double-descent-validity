"""Monte Carlo for the ridgeless/ridge risk, with honest estimators near the singularity."""
import numpy as np


def _fit(X, y):
    n, p = X.shape
    if p <= n:
        return np.linalg.lstsq(X, y, rcond=None)[0]
    return X.T @ np.linalg.solve(X @ X.T, y)      # minimum-norm interpolant


def risk_samples(n, p, r2=1.0, sigma2=0.25, trials=3000, entry="gauss", rng=None):
    """Excess risk samples E[(x'(bhat-beta))^2] = ||bhat-beta||^2 for isotropic test x."""
    rng = np.random.default_rng(0) if rng is None else rng
    out = np.empty(trials)
    for t in range(trials):
        b = rng.normal(size=p); b *= np.sqrt(r2 / np.sum(b ** 2))
        X = rng.normal(size=(n, p)) if entry == "gauss" else rng.choice([-1.0, 1.0], size=(n, p))
        y = X @ b + rng.normal(scale=np.sqrt(sigma2), size=n)
        out[t] = np.sum((_fit(X, y) - b) ** 2)
    return out


def summarize(samples, p, n):
    """Median is ALWAYS reported (it exists everywhere). Mean/se only where they exist.

    This is the methodological point of the experiment: near the interpolation threshold the
    risk is a ratio of quadratic forms with no finite mean/var, so a bare 'mean +- se' table
    is not a measurement -- it is heavy-tail noise that depends on the RNG seed.
    """
    from .theory import mean_exists, var_exists
    s = np.asarray(samples)
    d = dict(p=p, n=n, gamma=p / n,
             median=float(np.median(s)),
             q05=float(np.percentile(s, 5)), q95=float(np.percentile(s, 95)),
             mean=float(s.mean()) if mean_exists(p, n) else float("nan"),
             se=float(s.std(ddof=1) / np.sqrt(len(s))) if var_exists(p, n) else float("nan"),
             mean_defined=mean_exists(p, n), var_defined=var_exists(p, n))
    return d
