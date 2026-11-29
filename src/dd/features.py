"""Feature maps for the real-feature anisotropy experiment (X2). Cached to results/features.npz."""
import os
import numpy as np

CACHE = "results/features.npz"
N_IMG = 20000


def build(force=False):
    if os.path.exists(CACHE) and not force:
        return dict(np.load(CACHE))
    import torch, torchvision
    from torchvision.models import resnet50, ResNet50_Weights
    torch.manual_seed(0); np.random.seed(0)
    tf = torchvision.transforms.Compose([
        torchvision.transforms.Resize(224), torchvision.transforms.ToTensor(),
        torchvision.transforms.Normalize([.485, .456, .406], [.229, .224, .225])])
    ds = torchvision.datasets.CIFAR10("data", train=True, download=True, transform=tf)
    raw_ds = torchvision.datasets.CIFAR10("data", train=True, download=True,
                                          transform=torchvision.transforms.ToTensor())
    idx = np.random.default_rng(0).choice(len(ds), N_IMG, replace=False)
    m = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2); m.fc = torch.nn.Identity(); m.eval()
    dev = torch.device("mps"); m = m.to(dev).half()
    F, R, Y = [], [], []
    with torch.no_grad():
        for s in range(0, N_IMG, 64):
            b = idx[s:s + 64]
            F.append(m(torch.stack([ds[i][0] for i in b]).to(dev).half()).float().cpu().numpy())
            R.append(np.stack([raw_ds[i][0].numpy().ravel() for i in b]))
            Y.append(np.array([raw_ds[i][1] for i in b]))
    Xr = np.concatenate(R).astype(np.float32)
    Xf = np.concatenate(F).astype(np.float32)
    y = np.concatenate(Y)
    rng = np.random.default_rng(1)
    P = rng.normal(size=(Xr.shape[1], 512)).astype(np.float32) / np.sqrt(Xr.shape[1])
    out = dict(resnet50=Xf, raw=Xr, randproj=(Xr @ P).astype(np.float32), labels=y)
    np.savez_compressed(CACHE, **out)
    return out


def standardize_pca(X, p, fit_idx, eval_idx=None):
    """Return top-p standardised PCs (unit variance per coordinate), fitted on fit_idx only."""
    A = X[fit_idx].astype(np.float64)
    mu = A.mean(0); A = A - mu
    C = (A.T @ A) / len(A)
    ev, U = np.linalg.eigh(C)
    order = np.argsort(-ev)[:p]
    ev, U = ev[order], U[:, order]
    ev = np.maximum(ev, 1e-10)
    def proj(idx):
        return ((X[idx].astype(np.float64) - mu) @ U) / np.sqrt(ev)   # unit-variance coords
    return proj, (proj(fit_idx) if eval_idx is None else proj(eval_idx)), U, ev
