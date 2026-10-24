"""Data: UCI HAR (30 subjects -> 30 FL clients) or a synthetic stand-in of the same shape.

Real data: downloaded automatically on first use from the UCI repository
(CC BY 4.0; cite Anguita et al., ESANN 2013 and the dataset DOI 10.24432/C54S4K).
"""
import io, os, zipfile, urllib.request
import numpy as np

HAR_URL = "https://archive.ics.uci.edu/static/public/240/human+activity+recognition+using+smartphones.zip"


def _download_har(root):
    os.makedirs(root, exist_ok=True)
    folder = os.path.join(root, "UCI HAR Dataset")
    if os.path.isdir(folder):
        return folder
    print("downloading UCI HAR (58 MB)...")
    outer = zipfile.ZipFile(io.BytesIO(urllib.request.urlopen(HAR_URL).read()))
    inner_name = next(n for n in outer.namelist() if n.endswith(".zip"))
    zipfile.ZipFile(io.BytesIO(outer.read(inner_name))).extractall(root)
    return folder


def load_har(root="./data"):
    cache = os.path.join(root, "har_cache.npz")      # fast reload (text parsing is slow)
    if os.path.exists(cache):
        z = np.load(cache)
        return z["X"], z["y"], z["s"]
    folder = _download_har(root)
    X, y, s = [], [], []
    for part in ["train", "test"]:
        X.append(np.loadtxt(os.path.join(folder, part, f"X_{part}.txt")))
        y.append(np.loadtxt(os.path.join(folder, part, f"y_{part}.txt"), dtype=int) - 1)
        s.append(np.loadtxt(os.path.join(folder, part, f"subject_{part}.txt"), dtype=int))
    X, y, s = np.vstack(X).astype(np.float32), np.concatenate(y), np.concatenate(s)
    tmp = cache + ".tmp.npz"
    np.savez(tmp, X=X, y=y, s=s)
    os.replace(tmp, cache)
    return X, y, s


def load_synthetic(seed=0, n_subjects=30, n_features=561, n_classes=6):
    """Same shape as HAR: subject-specific feature shifts and class mixes (non-IID)."""
    rng = np.random.default_rng(seed)
    means = rng.normal(0, 0.12, (n_classes, n_features))
    X, y, s = [], [], []
    for k in range(1, n_subjects + 1):
        n = rng.integers(280, 410)
        shift = rng.normal(0, 0.15, n_features)
        props = rng.dirichlet([3.0] * n_classes)
        yk = rng.choice(n_classes, n, p=props)
        X.append(means[yk] + shift + rng.normal(0, 1.0, (n, n_features)))
        y.append(yk); s.append(np.full(n, k))
    return np.vstack(X).astype(np.float32), np.concatenate(y), np.concatenate(s)


def make_clients(X, y, s, test_frac=0.2, seed=0):
    """One client per subject; each subject's last test_frac goes to the global test set."""
    rng = np.random.default_rng(seed)
    clients, Xt, yt = [], [], []
    for k in np.unique(s):
        idx = np.where(s == k)[0]
        rng.shuffle(idx)
        cut = int(len(idx) * (1 - test_frac))
        clients.append((X[idx[:cut]], y[idx[:cut]]))
        Xt.append(X[idx[cut:]]); yt.append(y[idx[cut:]])
    return clients, (np.vstack(Xt), np.concatenate(yt))
