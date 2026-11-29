import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
rng = np.random.default_rng(1)

def risk_theory(g, r2, s2):
    out = np.empty_like(g, float); u = g < 1
    out[u]  = s2*g[u]/(1-g[u]); out[~u] = r2*(1-1/g[~u]) + s2/(g[~u]-1)
    return out
def risk_sim(n, p, r2, s2, trials=200):
    e=[]
    for _ in range(trials):
        b = rng.normal(size=p); b *= np.sqrt(r2/np.sum(b**2))
        X = rng.normal(size=(n,p)); y = X@b + rng.normal(scale=np.sqrt(s2), size=n)
        bh = np.linalg.lstsq(X,y,rcond=None)[0] if p<=n else X.T@np.linalg.solve(X@X.T,y)
        e.append(np.sum((bh-b)**2))
    return float(np.mean(e)), float(np.std(e)/np.sqrt(trials))

n, r2, s2 = 200, 1.0, 0.25
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
gs = np.linspace(0.05, 4.0, 400)
ax[0].plot(gs, risk_theory(gs, r2, s2), 'k-', lw=1.6, label='closed form (Hastie+ Thm 1)')
for nn, mk in [(100,'o'), (200,'s'), (400,'^')]:
    pts = np.array([0.2,0.5,0.8,0.95,1.05,1.2,1.6,2.2,3.0,3.8])
    m, se = zip(*[risk_sim(nn, max(1,int(round(g*nn))), r2, s2) for g in pts])
    ax[0].errorbar(pts, m, yerr=se, fmt=mk, ms=4, capsize=2, alpha=.85, label=f'n={nn}')
ax[0].set_yscale('log'); ax[0].set_xlabel(r'$\gamma=p/n$'); ax[0].set_ylabel('excess risk')
ax[0].set_title('Ridgeless least squares: closed form vs simulation', fontsize=10)
ax[0].axvline(1, color='r', ls=':', lw=1); ax[0].legend(fontsize=7); ax[0].set_ylim(1e-3,1e1)

# benign overfitting: spike spectrum, well-conditioned bulk
D, r = 400, 4
bulk = np.full(D-r, 0.02)                     # small but not vanishing -> benign
eigs = np.concatenate([np.ones(r), bulk]); s = np.sqrt(eigs)
ns = [25,50,100,150,200,300,380,420,500,700,1200,2500]
tr_m, tr_s, te_m, te_s = [],[],[],[]
for n_ in ns:
    ts, vs = [], []
    for _ in range(80):
        b = np.zeros(D); b[:r] = rng.normal(size=r); b *= np.sqrt(r2/np.sum(b[:r]**2))
        X = rng.normal(size=(n_,D))*s; y = X@b + rng.normal(scale=np.sqrt(s2), size=n_)
        bh = X.T@np.linalg.solve(X@X.T,y) if D>n_ else np.linalg.lstsq(X,y,rcond=None)[0]
        vs.append(np.sum(eigs*(bh-b)**2)); ts.append(np.mean((X@bh-y)**2))
    te_m.append(np.mean(vs)); te_s.append(np.std(vs)/np.sqrt(80)); tr_m.append(np.mean(ts)); tr_s.append(0)
ax[1].errorbar(ns, te_m, yerr=te_s, fmt='o-', color='C3', ms=4, capsize=2, label='test risk (excess)')
ax[1].plot(ns, tr_m, 's--', color='C0', ms=4, label='train MSE')
ax[1].axhline(1.0, color='gray', ls=':', lw=1.2, label='null risk = $\\|\\beta\\|^2$')
ax[1].axvline(D, color='r', ls=':', lw=1)
ax[1].annotate('interpolation\nthreshold n=D', xy=(D, 5.04), xytext=(D*1.4, 4.0),
               fontsize=7, color='r', arrowprops=dict(arrowstyle='->', color='r', lw=.8))
ax[1].annotate('train MSE = 0 but risk << null: benign overfitting', xy=(120,0.0), xytext=(30,-0.1) if False else (33, 1.9), fontsize=7, color='C0')
ax[1].set_xscale('log'); ax[1].set_ylim(-0.15, 5.6)
ax[1].set_xlabel(f'n (samples),  D={D} features, {r} signal directions, label noise $\\sigma^2$=0.25')
ax[1].set_ylabel('risk'); ax[1].set_title('Interpolating the noise, yet beating the null model', fontsize=10)
ax[1].legend(fontsize=7, loc='lower left')
plt.tight_layout(); plt.savefig('prototypes/dd_figure.png', dpi=140)
print(f"n=100: trainMSE={tr_m[ns.index(100)]:.2e} test={te_m[ns.index(100)]:.3f} vs null 1.0")
print(f"n={D}: trainMSE={tr_m[ns.index(380)]:.2e} test={te_m[ns.index(380)]:.2f}")
print(f"n=2500: trainMSE={tr_m[-1]:.3f} test={te_m[-1]:.3f}")
