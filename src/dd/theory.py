"""Closed-form risks for ridgeless / ridge least squares with isotropic Gaussian features.

Model: y = x^T beta + eps, x ~ N(0, Sigma) with Sigma = I_p, ||beta||^2 = r2, Var(eps) = s2.
Excess risk on a fresh isotropic test point is exactly E||beta_hat - beta||^2.

Everything here is verified against Monte Carlo in sim.py; nothing is used in the report unless
exp1.py reproduces it.
"""
import numpy as np

# ---------------------------------------------------------------- ridgeless (lambda -> 0)

def risk_asymptotic(gamma, r2, sigma2):
    """Hastie/Montanari/Rosset/Tibshirani 2022, Thm 1 (isotropic). gamma = p/n -> gamma."""
    gamma = np.asarray(gamma, dtype=float)
    out = np.full(gamma.shape, np.nan)
    lo, hi = gamma < 1, gamma > 1
    out[lo] = sigma2 * gamma[lo] / (1 - gamma[lo])
    out[hi] = r2 * (1 - 1 / gamma[hi]) + sigma2 / (gamma[hi] - 1)
    return out


def mean_exists(p, n):
    """Excess-risk MEAN is finite iff the inverse-Wishart term's dof condition holds.

    Below threshold: E tr((X'X)^-1) = p/(n-p-1)  -> finite iff p <= n-2.
    Above threshold: E tr((XX')^-1) = n/(p-n-1)  -> finite iff p >= n+2.
    So p in {n-1, n, n+1} has an INFINITE mean risk. This is why the 'peak height'
    of a double-descent curve is not a well-defined number.
    """
    return bool(p <= n - 2 or p >= n + 2)


def var_exists(p, n):
    """The SECOND moment (hence any standard error, and any reliable sample mean) needs
    dof - dim - 1 > 2 :  n-p-1 > 2 below,  p-n-1 > 2 above."""
    return bool(p <= n - 4 or p >= n + 4)


def risk_exact(p, n, r2, sigma2):
    """Exact finite-sample mean risk (isotropic Gaussian). NaN where the mean does not exist.

    p <= n-2:  sigma^2 * p/(n-p-1)                    [pure variance; bias is 0]
    p >= n+2:  r2*(p-n)/p + sigma^2 * n/(p-n-1)       [bias + variance]
    Derivation: bias term is ||beta||^2(p-n)/p because the fitted subspace is a uniformly
    random n-subspace; variance is sigma^2 E tr((XX')^-1) = sigma^2 n/(p-n-1).
    """
    if not mean_exists(p, n):
        return np.nan
    if p <= n - 2:
        return sigma2 * p / (n - p - 1)
    return r2 * (p - n) / p + sigma2 * n / (p - n - 1)


def norm_sq_cor1(gamma, r2, sigma2):
    """E||beta_hat||^2, Hastie et al. Corollary 1. Diverges at the interpolation threshold --
    this is the capacity curve that any norm-based generalization bound inherits."""
    gamma = np.asarray(gamma, dtype=float)
    out = np.full(gamma.shape, np.nan)
    lo, hi = gamma < 1, gamma > 1
    out[lo] = r2 + sigma2 * gamma[lo] / (1 - gamma[lo])
    out[hi] = r2 / gamma[hi] + sigma2 / (gamma[hi] - 1)
    return out


# ---------------------------------------------------------------- ridge (lambda > 0)

def risk_ridge_exact(n, p, lam, r2, sigma2, trials=1, rng=None):
    """MC for ridge; stable for lam>0, used to show the limit is a removable singularity."""
    rng = np.random.default_rng(0) if rng is None else rng
    out = np.empty(trials)
    for t in range(trials):
        b = rng.normal(size=p); b *= np.sqrt(r2 / np.sum(b ** 2))
        X = rng.normal(size=(n, p)); y = X @ b + rng.normal(scale=np.sqrt(sigma2), size=n)
        bh = np.linalg.solve(X.T @ X + lam * np.eye(p), X.T @ y)
        out[t] = np.sum((bh - b) ** 2)
    return out


# ---------------------------------------------------------------- validity radius

def validity_radius(n, atol=0.05):
    """Predicted width (in |p - n|) of the region where the asymptotic curve is off by > atol.

    The finite-n correction is O(1/(p-n)), so the asymptotic curve is accurate only when
    |p - n| is a sizeable multiple of 1 -- i.e. the bad window has width O(1) in p-n,
    which is O(1/n) in gamma. Returns the smallest k with relative error <= atol."""
    r2, s2 = 1.0, 0.25
    for k in range(2, 4 * n):
        p = n + k
        rel = abs(risk_asymptotic(p / n, r2, s2) - risk_exact(p, n, r2, s2)) / risk_exact(p, n, r2, s2)
        if rel <= atol:
            return k
    return None
