"""Malicious-client detectors. Each detector sees, every round, the ids of the
participating clients and their flat updates U (n, d), and returns the set of
client ids it accuses in that round. Accused clients are quarantined (excluded
from all later rounds) by the caller.
"""
import numpy as np


# ---------------------------------------------------------------- scores
def robust_scores(U, eps=1e-12):
    """Per-client anomaly score from update norm and direction, both robustly
    standardized within the round (median / MAD), against a coordinate-wise
    median reference that tolerates a minority of attackers."""
    norms = np.linalg.norm(U, axis=1)
    ref = np.median(U, axis=0)
    cos = U @ ref / (norms * np.linalg.norm(ref) + eps)

    def rz(x):
        m = np.median(x)
        return (x - m) / (1.4826 * np.median(np.abs(x - m)) + eps)

    z_norm = rz(norms)          # too large
    z_dir = -rz(cos)            # too little agreement with the robust reference
    return np.maximum(z_norm, z_dir), z_norm, z_dir


def conformal_pvalues(s, rng, f=0):
    """Attacker-robust randomized conformal p-value of each score against the
    other scores of the round:
        p_k = (#{j != k: s_j > s_k} + U * (#{j != k: s_j = s_k} + 1)) / (n - f).
    If at most f of the n participants are malicious and the honest scores are
    exchangeable, p_k is super-uniform for every honest k, WHATEVER the attackers
    send: dividing by n - f instead of n absorbs the worst case in which all f
    attackers place themselves below the honest client (e.g. ALIE, which makes
    attackers look extra-normal). With f = 0 this is the usual conformal p-value,
    which is only valid when attackers do not sit below honest clients."""
    n = len(s)
    greater = (s[None, :] > s[:, None]).sum(1)
    equal = (s[None, :] == s[:, None]).sum(1) - 1
    return np.minimum(1.0, (greater + rng.uniform(size=n) * (equal + 1)) / max(n - f, 1))


# ---------------------------------------------------------------- proposed
def _rz(x, eps=1e-12):
    m = np.median(x)
    return (x - m) / (1.4826 * np.median(np.abs(x - m)) + eps)


class Wealth:
    """Testing-by-betting wealth for every client, one process per (lam, b):
        W <- W * (1 - lam + lam * 1{p <= b} / b).
    For a super-uniform p, E[1{p <= b} / b] <= 1, so each W is a nonnegative
    supermartingale starting at 1, and so is their average (the evidence)."""

    def __init__(self, lambdas=(0.25, 0.5, 0.75), bs=(0.1, 0.2, 0.3, 0.5)):
        L, B = np.meshgrid(np.asarray(lambdas, float), np.asarray(bs, float))
        self.lam, self.b, self.W = L.ravel(), B.ravel(), {}

    def bet(self, k, p):
        w = self.W.get(k, np.ones_like(self.lam))
        self.W[k] = w * (1 - self.lam + self.lam * (p <= self.b) / self.b)

    def __getitem__(self, k):
        return float(self.W[k].mean()) if k in self.W else 1.0


class EValueDetectorV4:
    """ABLATION (v4): shared-yardstick version kept for comparison.

    Signals (robust median/MAD z-scores across the round's participants):
      - direction:  -cos(u_k, m), with m the coordinate-wise median of this round's
                    updates; a minority of attackers (e.g. 30% sign-flippers) cannot
                    drag the median, unlike the mean or the previous global update;
      - size:       ||u_k||;
      - similarity: -log(distance from u_k to its nearest other update). Honest
                    devices with different data never send (near-)identical
                    updates; colluding attackers such as ALIE do.

    Evidence channels (each a nonnegative supermartingale for an honest client):
      E_dir  : min of a cross-device e-process (attacker-robust p-values) and one
               against the device's own lagged history; the min stays valid if
               EITHER comparison is valid for an honest device (honest devices with
               unusual data disagree with the median persistently, which the self
               comparison absorbs);
      E_size : same construction for size;
      E_sim  : same construction for similarity.
    Evidence = mean of the three channels (a mean of e-processes is an e-process).

    Accuse when evidence >= threshold. By Ville's inequality (under the stated
    assumptions: at most max_frac malicious, honest scores exchangeable):
      threshold 1/alpha  -> P(a given honest device is ever accused) <= alpha;
      threshold N/alpha  -> P(any of N honest devices is ever accused) <= alpha."""

    name = "E-value v4 (ablation: shared yardstick)"

    def __init__(self, alpha=0.05, familywise_n=None, seed=0, warmup=5, window=20, lag=10,
                 max_frac=0.3, n_total=30, layer_sizes=None):
        self.thr = (familywise_n or 1) / alpha
        self.warmup, self.window, self.lag = warmup, window, lag
        self.f = int(np.ceil(max_frac * n_total))
        self.rng = np.random.default_rng(seed)
        self.Wdc, self.Wds, self.Wnc, self.Wns, self.Wsc, self.Wss = (Wealth() for _ in range(6))
        self.hd, self.hn, self.hs, self.history = {}, {}, {}, {}
        self.record_evidence = False   # set True to keep each device's evidence over time (plots only)

    def evidence(self, k):
        return (min(self.Wdc[k], self.Wds[k]) + min(self.Wnc[k], self.Wns[k])
                + min(self.Wsc[k], self.Wss[k])) / 3

    def _self_p(self, h, s):
        end = len(h) - self.lag
        H = np.asarray(h[:self.warmup] if end < self.warmup else h[max(0, end - self.window):end])
        return ((H > s).sum() + self.rng.uniform() * ((H == s).sum() + 1)) / (len(H) + 1)

    def step(self, t, ids, U):
        n = len(ids)
        f = min(self.f, n - 1)
        norms = np.linalg.norm(U, axis=1)
        ref = np.median(U, axis=0)
        cos = U @ ref / (norms * np.linalg.norm(ref) + 1e-12)
        G = U @ U.T
        sq = np.diag(G)
        Dm = np.sqrt(np.maximum(sq[:, None] + sq[None, :] - 2 * G, 0))
        np.fill_diagonal(Dm, np.inf)
        z_dir, z_norm, z_sim = _rz(-cos), _rz(norms), _rz(-np.log(Dm.min(1) + 1e-12))
        p_dir = conformal_pvalues(z_dir, self.rng, f)
        p_norm = conformal_pvalues(z_norm, self.rng, f)
        p_sim = conformal_pvalues(z_sim, self.rng, f)
        out = set()
        self.last = dict(z_dir=z_dir, z_norm=z_norm, z_sim=z_sim, p_dir=p_dir, p_norm=p_norm, p_sim=p_sim,
                         ps_dir=np.full(n, np.nan), ps_norm=np.full(n, np.nan), ps_sim=np.full(n, np.nan),
                         ev=np.full(n, np.nan))
        for i, k in enumerate(ids):
            hd, hn, hs = self.hd.setdefault(k, []), self.hn.setdefault(k, []), self.hs.setdefault(k, [])
            if len(hn) >= self.warmup:
                psd, psn, pss = self._self_p(hd, z_dir[i]), self._self_p(hn, z_norm[i]), self._self_p(hs, z_sim[i])
                self.last["ps_dir"][i], self.last["ps_norm"][i], self.last["ps_sim"][i] = psd, psn, pss
                self.Wdc.bet(k, p_dir[i]); self.Wds.bet(k, psd)
                self.Wnc.bet(k, p_norm[i]); self.Wns.bet(k, psn)
                self.Wsc.bet(k, p_sim[i]); self.Wss.bet(k, pss)
                ev = self.evidence(k)
                self.last["ev"][i] = ev
                if self.record_evidence:
                    self.history.setdefault(k, []).append(ev)
                if ev >= self.thr:
                    out.add(k)
            for h, v in ((hd, z_dir[i]), (hn, z_norm[i]), (hs, z_sim[i])):
                h.append(v)
                if len(h) > self.window + self.lag:   # only the last window + lag values are ever used
                    del h[0]
        return out


def update_profile(U, layer_sizes):
    """Per-device profile of an update: per layer the log size and the cosine with
    that layer's coordinate-wise median update, plus the log distance to the
    nearest other device. Returns (n, 2L+1)."""
    cuts = np.cumsum([0] + list(layer_sizes))
    cols = []
    for a, b in zip(cuts[:-1], cuts[1:]):
        u = U[:, a:b]
        m = np.median(u, axis=0)
        ln = np.linalg.norm(u, axis=1)
        cols.append(np.log(ln + 1e-12))
        cols.append(u @ m / (ln * np.linalg.norm(m) + 1e-12))
    G = U @ U.T
    sq = np.diag(G)
    D = np.sqrt(np.maximum(sq[:, None] + sq[None, :] - 2 * G, 0))
    np.fill_diagonal(D, np.inf)
    cols.append(np.log(D.min(1) + 1e-12))
    return np.stack(cols, axis=1)


class EValueDetector:
    """Anytime-valid malicious-device identification by testing by betting (v6).

    1. Profile. Each round, every device's update is described by a small profile:
       per layer, its log size and its cosine with that layer's median update, plus
       its log distance to the nearest other device (update_profile).
    2. Own yardstick. Each profile feature is compared with the SAME device's own
       history: e = (x - median) / spread, over a window of `window` rounds that
       ends `lag` rounds ago. Persistent differences between honest devices (their
       data differ: non-IID) cancel, and the yardstick does not depend on which
       other devices take part, so attackers switching on/off cannot distort it.
       While a device has little history, its spread is shrunk toward the median
       spread across devices (prior weight `shrink`), so 5-round estimates cannot
       produce extreme residuals.
    3. Common drift. Training moves all devices together; the median residual over
       devices is subtracted per feature.
    4. Atypicality. s = max over features of |e| (two-sided: an attack can make a
       feature too large OR too small, e.g. noise attacks leave the last layer
       almost empty, sign-flips make updates isolated).
    5. Attacker-robust p-value. s is ranked across devices with denominator n - f
       (conformal_pvalues), valid whatever up to f = ceil(max_frac * N) attackers do.
    6. Betting. Wealth W <- W (1 - lam + lam 1{p <= b} / b) for a grid of (lam, b);
       evidence = mean wealth, a nonnegative supermartingale for an honest device
       if P(p <= b | past) <= b. Accuse when evidence >= threshold:
         1/alpha  -> P(a given honest device is ever accused) <= alpha;
         N/alpha  -> P(any of N honest devices is ever accused) <= alpha."""

    name = "E-value (proposed)"

    def __init__(self, alpha=0.05, familywise_n=None, seed=0, warmup=5, window=20, lag=20,
                 shrink=10, max_frac=0.3, n_total=30, layer_sizes=None):
        self.thr = (familywise_n or 1) / alpha
        self.warmup, self.window, self.lag, self.shrink = warmup, window, lag, shrink
        self.f = int(np.ceil(max_frac * n_total))
        self.layer_sizes = layer_sizes
        self.rng = np.random.default_rng(seed)
        self.W = Wealth()
        self.hist, self.history = {}, {}
        self.record_evidence = False   # set True to keep each device's evidence over time (plots only)

    def evidence(self, k):
        return self.W[k]

    def _update(self, k, p):
        """Bet on this round's p-value and return the device's evidence."""
        self.W.bet(k, p)
        return self.evidence(k)

    def _ref(self, h):
        end = len(h) - self.lag
        return np.asarray(h[:self.warmup] if end < self.warmup else h[max(0, end - self.window):end])

    def step(self, t, ids, U):
        n = len(ids)
        X = update_profile(U, self.layer_sizes or [U.shape[1]])
        ready = [i for i, k in enumerate(ids) if len(self.hist.get(k, [])) >= self.warmup]
        out = set()
        self.last = dict(score=np.full(n, np.nan), p=np.full(n, np.nan), ev=np.full(n, np.nan))
        if len(ready) > self.f + 1:
            refs = [self._ref(self.hist[ids[i]]) for i in ready]
            med = np.array([np.median(H, 0) for H in refs])
            mad = np.array([1.4826 * np.median(np.abs(H - m), 0) for H, m in zip(refs, med)])
            m_ = np.array([len(H) for H in refs])[:, None]
            pool = np.median(mad, axis=0, keepdims=True)
            spread = np.sqrt((m_ * mad ** 2 + self.shrink * pool ** 2) / (m_ + self.shrink)) + 1e-9
            E = (X[ready] - med) / spread
            E = E - np.median(E, axis=0, keepdims=True)
            score = np.abs(E).max(axis=1)
            p = conformal_pvalues(score, self.rng, min(self.f, len(ready) - 1))
            for j, i in enumerate(ready):
                k = ids[i]
                ev = self._update(k, p[j])
                self.last["score"][i], self.last["p"][i], self.last["ev"][i] = score[j], p[j], ev
                if self.record_evidence:
                    self.history.setdefault(k, []).append(ev)
                if ev >= self.thr:
                    out.add(k)
        for i, k in enumerate(ids):
            h = self.hist.setdefault(k, [])
            h.append(X[i])
            if len(h) > self.window + self.lag:   # the reference uses only the last window + lag profiles,
                del h[0]                          # so memory per device is bounded by W + lag
        return out


class NoBettingDetector(EValueDetector):
    """Ablation: AVID-FL without betting. Same profile, own-history yardstick,
    shrinkage, two-sided score and attacker-robust p-value as EValueDetector, but
    no memory across rounds: a device is accused in the first round in which its
    p-value is at most alpha / N (a per-round Bonferroni rule over the N devices).
    Internally the 'evidence' of a round is 1 / p, so the threshold N / alpha is
    the same as for the family-wise AVID-FL."""

    name = "No betting (ablation)"

    def __init__(self, **kw):
        super().__init__(**kw)
        self.last_ev = {}

    def evidence(self, k):
        return self.last_ev.get(k, 1.0)

    def _update(self, k, p):
        self.last_ev[k] = 1.0 / max(p, 1e-300)
        return self.last_ev[k]


class PerRoundRobust:
    """Ablation: the same three signals, but each round decided on its own
    (flag if the robust z-score of any signal exceeds z): no accumulation."""

    name = "Per-round robust (ablation)"

    def __init__(self, z=3.0):
        self.z = z

    def step(self, t, ids, U):
        norms = np.linalg.norm(U, axis=1)
        ref = np.median(U, axis=0)
        cos = U @ ref / (norms * np.linalg.norm(ref) + 1e-12)
        G = U @ U.T
        sq = np.diag(G)
        Dm = np.sqrt(np.maximum(sq[:, None] + sq[None, :] - 2 * G, 0))
        np.fill_diagonal(Dm, np.inf)
        z = np.maximum.reduce([_rz(-cos), _rz(norms), _rz(-np.log(Dm.min(1) + 1e-12))])
        return {k for k, zk in zip(ids, z) if zk > self.z}


# ---------------------------------------------------------------- baseline
class RahmanDetector:
    """Norm-cosine detector of Rahman et al. (IEEE EDGE 2026), Sec. IV-F:
    nu = lam * z_norm + (1 - lam) * (1 - mean pairwise cosine), with mean/std
    z-score of the norm, EMA temporal stabilisation (beta), and threshold
    tau = mu + c * sigma of the stabilised benign scores over a clean warm-up
    window. A flagged client is excluded from subsequent rounds."""

    name = "Rahman et al. (2026)"

    def __init__(self, lam=0.5, c=3.0, beta=0.5, warmup=5, eps=1e-12):
        self.lam, self.c, self.beta, self.warmup, self.eps = lam, c, beta, warmup, eps
        self.ema, self.calib, self.tau = {}, [], None

    def step(self, t, ids, U):
        norms = np.linalg.norm(U, axis=1)
        z = (norms - norms.mean()) / (norms.std() + self.eps)
        Un = U / (norms[:, None] + self.eps)
        C = Un @ Un.T
        kappa = (C.sum(1) - 1) / (len(ids) - 1)
        nu = self.lam * z + (1 - self.lam) * (1 - kappa)
        out = set()
        for k, v in zip(ids, nu):
            self.ema[k] = v if k not in self.ema else self.beta * self.ema[k] + (1 - self.beta) * v
        if t < self.warmup:
            self.calib += [self.ema[k] for k in ids]
            return out
        if self.tau is None:
            self.tau = np.mean(self.calib) + self.c * np.std(self.calib)
        return {k for k in ids if self.ema[k] > self.tau}


class NoDefense:
    name = "No defense"

    def step(self, t, ids, U):
        return set()


# ---------------------------------------------------------------- FLDetector
def _kmeans_1d(x, k, rng, n_init=3, iters=50):
    """Plain k-means (k-means++ init, best of n_init) for 1-D data.
    Returns (labels, centers, sum of distances to assigned centers)."""
    best = None
    for _ in range(n_init):
        c = [x[rng.integers(len(x))]]
        while len(c) < k:
            d2 = np.min((x[:, None] - np.array(c)[None, :]) ** 2, axis=1)
            c.append(x[rng.choice(len(x), p=d2 / d2.sum())] if d2.sum() > 0 else x[rng.integers(len(x))])
        c = np.array(c, float)
        for _ in range(iters):
            lab = np.argmin(np.abs(x[:, None] - c[None, :]), axis=1)
            new = np.array([x[lab == j].mean() if np.any(lab == j) else c[j] for j in range(k)])
            if np.allclose(new, c):
                break
            c = new
        lab = np.argmin(np.abs(x[:, None] - c[None, :]), axis=1)
        v = np.abs(x - c[lab]).sum()
        if best is None or v < best[2]:
            best = (lab, c, v)
    return best


def _gap_statistic(x, rng, K_max=10, B=20):
    """Number of clusters by the gap statistic (Tibshirani et al. 2001), as used in
    FLDetector's reference implementation (min-max scaling, uniform references,
    sum of distances as the dispersion)."""
    x = (x - x.min()) / (x.max() - x.min() + 1e-12)
    K_max = min(K_max, len(x) - 1)
    gap, s = [], []
    for k in range(1, K_max + 1):
        vk = _kmeans_1d(x, k, rng)[2]
        vb = np.array([_kmeans_1d(rng.uniform(0, 1, len(x)), k, rng, n_init=1)[2] for _ in range(B)])
        lb = np.log(vb + 1e-12)
        gap.append(lb.mean() - np.log(vk + 1e-12))
        s.append(np.sqrt(1 + 1.0 / B) * lb.std())
    for k in range(1, K_max):
        if gap[k - 1] >= gap[k] - s[k]:
            return k
    return K_max


def _lbfgs_hvp(S, Y, v):
    """L-BFGS compact approximation of a Hessian-vector product H v, from the
    history of model differences S (m, d) and global-update differences Y (m, d);
    same construction as FLDetector's reference code (Byrd et al. 1994)."""
    SY, SS = S @ Y.T, S @ S.T
    R = np.triu(SY)
    L = SY - R
    sigma = (Y[-1] @ S[-1]) / (S[-1] @ S[-1] + 1e-12)
    D = np.diag(np.diag(SY))
    M = np.block([[sigma * SS, L], [L.T, -D]])
    p = np.concatenate([S @ (sigma * v), Y @ v])
    return sigma * v - np.concatenate([sigma * S, Y], axis=0).T @ (np.linalg.pinv(M) @ p)


class FLDetector:
    """FLDetector (Zhang, Cao, Jia & Gong, KDD 2022).
    Each round the server predicts every client's update from its previous update
    and an L-BFGS estimate of the Hessian-vector product,
        u_hat_i(t) = u_i(t-1) + H(t) (w(t) - w(t-1)),
    takes the Euclidean distance to the received update, normalizes the distances
    over clients, and averages them over the last `window` rounds (suspicious
    score). If the gap statistic finds more than one cluster in the scores, k-means
    with k=2 splits them and the cluster with the larger mean is flagged as
    malicious. As in the original, detection happens ONCE: after the first flagging
    the detector stops (the original then restarts training without the flagged
    clients; here they are excluded from then on, like for every detector)."""

    name = "FLDetector (2022)"

    def __init__(self, window=10, K_max=10, B=20, seed=0):
        self.N, self.K_max, self.B = window, K_max, B
        self.rng = np.random.default_rng(seed)
        self.w_prev = self.g_prev = None
        self.S, self.Y = [], []
        self.u_prev, self.dists = {}, {}
        self.done = False

    def observe_model(self, w):
        self.w = w.astype(np.float64)

    def step(self, t, ids, U):
        if self.done:
            return set()
        U = U.astype(np.float64)
        out = set()
        if self.w_prev is not None and len(self.S) >= 2:
            hvp = _lbfgs_hvp(np.array(self.S[-self.N:]), np.array(self.Y[-self.N:]), self.w - self.w_prev)
            have = [i for i, k in enumerate(ids) if k in self.u_prev]
            if have:
                d = np.array([np.linalg.norm(self.u_prev[ids[i]] + hvp - U[i]) for i in have])
                d = d / (d.sum() + 1e-12)
                for i, di in zip(have, d):
                    dk = self.dists.setdefault(ids[i], [])
                    dk.append(di)
                    if len(dk) > self.N:   # only the last N distances are used
                        del dk[0]
            ready = [k for k in ids if len(self.dists.get(k, [])) >= self.N]
            if len(ready) > 2:
                score = np.array([np.mean(self.dists[k][-self.N:]) for k in ready])
                if _gap_statistic(score, self.rng, self.K_max, self.B) > 1:
                    lab, c, _ = _kmeans_1d((score - score.min()) / (score.max() - score.min() + 1e-12), 2, self.rng)
                    bad = int(np.argmax(c))
                    out = {k for k, l in zip(ready, lab) if l == bad}
                    self.done = True
        keep = [i for i, k in enumerate(ids) if k not in out]
        g = U[keep].mean(0) if keep else np.zeros(U.shape[1])
        if self.w_prev is not None:
            self.S.append(self.w - self.w_prev)
            self.Y.append(g - self.g_prev)
            self.S, self.Y = self.S[-self.N:], self.Y[-self.N:]
        self.w_prev, self.g_prev = self.w, g
        for i, k in enumerate(ids):
            self.u_prev[k] = U[i]
        return out
