"""H3 feasibility: does ResNet-50-on-CIFAR actually violate the isotropy assumption?
If the spectrum is a spike+bulk AND the target aligns with the spike, the isotropic
double-descent prediction must misfire -> H3 has legs. 10 minutes, one shot."""
import numpy as np, torch, torchvision, time
from torchvision.models import resnet50, ResNet50_Weights
torch.manual_seed(0)

tf = torchvision.transforms.Compose([
    torchvision.transforms.Resize(224), torchvision.transforms.ToTensor(),
    torchvision.transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])])
ds = torchvision.datasets.CIFAR10("data", train=True, download=True, transform=tf)
N = 12000
idx = np.random.default_rng(0).choice(len(ds), N, replace=False)
m = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2); m.fc = torch.nn.Identity(); m.eval()
dev = torch.device("mps"); m = m.to(dev); m = m.half()   # fp16: features are fine to 1e-2

t0=time.time(); F=[]; Y=[]
with torch.no_grad():
    for s in range(0, N, 64):
        xs = torch.stack([ds[i][0] for i in idx[s:s+64]]).to(dev).half()
        F.append(m(xs).float().cpu().numpy())
        Y.append(np.array([ds[i][1] for i in idx[s:s+64]]))
X = np.concatenate(F).astype(np.float32); y_cls = np.concatenate(Y)
print(f"features {X.shape} in {time.time()-t0:.0f}s  ({N/(time.time()-t0):.0f} img/s)")

X = X - X.mean(0); X /= X.std(0) + 1e-8          # standardize so E[x_j^2]=1 (isotropy in scale)
y = np.where(y_cls == 0, 1.0, -1.0)              # binary regression target
Sigma = (X.T @ X)/len(X)
ev, U = np.linalg.eigh(Sigma.astype(np.float64)); ev, U = ev[::-1], U[:, ::-1]
print(f"\nspectrum: top-5 {ev[:5].round(2)}  median {np.median(ev):.3f}  sum {ev.sum():.0f}")
print(f"  effective rank (sum^2/sum sq) = {ev.sum()**2/np.sum(ev**2):.0f} of p={len(ev)}")
print(f"  top-1 share of variance: {ev[0]/ev.sum():.1%}, top-10: {ev[:10].sum()/ev.sum():.1%}")

beta = np.linalg.solve(Sigma.astype(np.float64) + 1e-8*np.eye(len(ev)),
                       (X.T @ y)/len(X))          # population least-squares solution
r2 = float(beta @ Sigma @ beta)
sig_tot = float(np.mean(y**2)) 
align = (ev*(U.T@beta)**2)                        # per-mode signal energy
print(f"\nsignal: r^2 = beta' Sigma beta = {r2:.3f} ; E[y^2] = {sig_tot:.2f} ; SNR = {r2/(sig_tot-r2):.2f}")
print(f"alignment: top-1 mode holds {align[0]/align.sum():.1%} of signal energy, "
      f"top-10 {align[:10].sum()/align.sum():.1%}")

def iso_risk(g, r2, s2):
    return s2*g/(1-g) if g<1 else r2*(1-1/g)+s2/(g-1)

print("\n--- does the ISOTROPIC prediction hold on real features? (PCA-truncated to p dims) ---")
print(f"{'p':>5} {'n':>5} {'gamma':>6} {'r2':>7} {'sigma2':>7} {'isotropic':>10} {'MEASURED':>9} {'err':>7}")
rng = np.random.default_rng(1)
for p in [50, 200, 800]:
    idx_p = np.argsort(-ev)[:p]
    Z = X @ U[:, idx_p]; Z = Z / Z.std(0)          # top-p PCs, unit variance each
    sig_p = np.linalg.lstsq(Z, y, rcond=None)[0]
    r2p = float(np.sum(sig_p**2)); resid = float(np.mean((y - Z@sig_p)**2))
    for g in [0.7, 0.9, 1.1, 1.5]:
        n_ = max(int(round(p/g)), 3)
        errs=[]
        for _ in range(60):
            ii = rng.choice(len(Z), n_, replace=False)
            A, b = Z[ii], y[ii]
            bh = np.linalg.lstsq(A,b,rcond=None)[0] if p<=n_ else A.T@np.linalg.solve(A@A.T,b)
            errs.append(np.sum((bh-sig_p)**2))
        meas=np.mean(errs); pred=iso_risk(p/n_, r2p, resid)
        print(f"{p:5d} {n_:5d} {p/n_:6.2f} {r2p:7.2f} {resid:7.2f} {pred:10.2f} {meas:9.2f} {abs(meas-pred)/meas:7.1%}")
