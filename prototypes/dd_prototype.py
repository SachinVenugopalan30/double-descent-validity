"""Prototype: ridgeless double-descent risk, theory vs simulation. Numpy only."""
import numpy as np, time
rng = np.random.default_rng(0)

# --- Theory: Hastie/Montanari/Rosset/Tibshirani (1903.08560) Thm 1, isotropic features ---
# gamma = p/n ; risk -> sigma^2*gamma/(1-gamma)            for gamma<1
#              -> r^2*(1-1/gamma) + sigma^2/(gamma-1)      for gamma>1
def risk_theory(gamma, r2, sigma2):
    out = np.empty_like(gamma, dtype=float)
    u = gamma < 1
    out[u]  = sigma2*gamma[u]/(1-gamma[u])
    out[~u] = r2*(1-1/gamma[~u]) + sigma2/(gamma[~u]-1)
    return out

def risk_sim(n, p, r2, sigma2, trials=40, rng=rng):
    """Excess risk E[(x^T(bhat-beta))^2] = ||bhat-beta||^2 for isotropic features."""
    errs = []
    for _ in range(trials):
        beta = rng.normal(size=p); beta *= np.sqrt(r2/np.sum(beta**2))
        X = rng.normal(size=(n,p))
        y = X@beta + rng.normal(scale=np.sqrt(sigma2), size=n)
        if p <= n:
            bhat = np.linalg.lstsq(X, y, rcond=None)[0]
        else:
            bhat = X.T @ np.linalg.solve(X@X.T, y)      # min-norm interpolant
        errs.append(np.sum((bhat-beta)**2))
    return float(np.mean(errs))

n, r2, sigma2 = 200, 1.0, 0.25
gammas = np.array([0.1,0.25,0.5,0.75,0.9,0.99,1.01,1.1,1.5,2,3,5,8,12])
t0=time.time()
sim = np.array([risk_sim(n, max(1,int(round(g*n))), r2, sigma2) for g in gammas])
theory = risk_theory(gammas, r2, sigma2)
dt=time.time()-t0

print(f"{'gamma':>7} {'p':>6} {'theory':>9} {'sim':>9} {'relerr':>8}")
for g,s,t in zip(gammas, sim, theory):
    print(f"{g:7.2f} {max(1,int(round(g*n))):6d} {t:9.3f} {s:9.3f} {abs(s-t)/max(t,1e-9):8.3f}")
mask = theory < 20
print(f"\nmedian rel.err (excluding gamma within 0.1 of the peak): "
      f"{np.median(np.abs(sim[mask]-theory[mask])/theory[mask]):.3f}")
print(f"peak: theory {risk_theory(np.array([0.99]),r2,sigma2)[0]:.2f} at gamma=0.99, "
      f"sim {sim[5]:.2f} ; at gamma=1.01 theory {risk_theory(np.array([1.01]),r2,sigma2)[0]:.2f} sim {sim[6]:.2f}")
print(f"simulation wall clock: {dt:.1f}s  ({len(gammas)} gammas x 40 trials)")

# --- Benign overfitting: spike spectrum, interpolating solution generalizes ---
def spike_risk(n, r2, sigma2, r=5, D=600, heavy=2.0, trials=30, rng=rng):
    """Sigma = spike(r large eigvals) + bulk with heavy tail. Interpolate (p>n) with noise."""
    p = D
    bulk = np.arange(1, p-r+1)**(-1.0/heavy); bulk *= (1.0/ np.sum(bulk))*(p-r)*0.01
    eigs = np.concatenate([np.ones(r), bulk])
    s = np.sqrt(eigs)
    errs=[]
    for _ in range(trials):
        beta = np.zeros(p); beta[:r] = rng.normal(size=r); beta *= np.sqrt(r2/np.sum(beta**2))
        X = rng.normal(size=(n,p))*s
        y = X@beta + rng.normal(scale=np.sqrt(sigma2), size=n)
        if p>n:
            bhat = (X.T @ np.linalg.solve(X@X.T, y))
        else:
            bhat = np.linalg.lstsq(X,y,rcond=None)[0]
        errs.append(np.sum(eigs*(bhat-beta)**2))     # risk under Sigma: (bhat-beta)^T Sigma (bhat-beta)
    return float(np.mean(errs))

print("\nbenign overfitting (spike spectrum, r=5 signal dirs, D=600 noise dirs, label noise):")
print(f"{'n':>5} {'trainMSE':>9} {'testRisk':>9} {'nullRisk':>9}")
for n_ in [50,100,200,400,550,700,1200]:
    # also report train fit + null risk for context
    tr=[];te=[]
    for _ in range(30):
        r=5;D=600
        beta=np.zeros(D); beta[:r]=rng.normal(size=r); beta*=np.sqrt(r2/np.sum(beta**2))
        s=np.sqrt(np.concatenate([np.ones(r), np.arange(1,D-r+1)**(-0.5)*0.0+0.01*np.sqrt(1.0/np.sum(np.arange(1,D-r+1)**(-1.0)))*np.arange(1,D-r+1)**(-0.5)]))
        X=rng.normal(size=(n_,D))*s; y=X@beta+rng.normal(scale=np.sqrt(sigma2),size=n_)
        bhat = X.T@np.linalg.solve(X@X.T,y) if D>n_ else np.linalg.lstsq(X,y,rcond=None)[0]
        tr.append(np.mean((X@bhat-y)**2)); te.append(np.sum(s**2*(bhat-beta)**2))
    print(f"{n_:5d} {np.mean(tr):9.3f} {np.mean(te):9.3f} {(np.sum(s**2*beta**2)):9.3f}")
