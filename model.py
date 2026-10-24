"""Small MLP (561 -> 64 -> 6) in plain NumPy; parameters handled as one flat vector."""
import numpy as np


class MLP:
    def __init__(self, d_in=561, d_h=64, d_out=6, seed=0):
        rng = np.random.default_rng(seed)
        self.shapes = [(d_in, d_h), (d_h,), (d_h, d_out), (d_out,)]
        self.sizes = [int(np.prod(s)) for s in self.shapes]
        w = [rng.normal(0, np.sqrt(2 / d_in), (d_in, d_h)), np.zeros(d_h),
             rng.normal(0, np.sqrt(2 / d_h), (d_h, d_out)), np.zeros(d_out)]
        self.init = np.concatenate([a.ravel() for a in w]).astype(np.float32)

    def unpack(self, v):
        out, i = [], 0
        for sh, n in zip(self.shapes, self.sizes):
            out.append(v[i:i + n].reshape(sh)); i += n
        return out

    def forward(self, v, X):
        W1, b1, W2, b2 = self.unpack(v)
        h = np.maximum(X @ W1 + b1, 0)
        z = h @ W2 + b2
        z -= z.max(1, keepdims=True)
        p = np.exp(z); p /= p.sum(1, keepdims=True)
        return h, p

    def grad(self, v, X, y):
        W1, b1, W2, b2 = self.unpack(v)
        h, p = self.forward(v, X)
        n = len(y)
        dz = p.copy(); dz[np.arange(n), y] -= 1; dz /= n
        gW2 = h.T @ dz; gb2 = dz.sum(0)
        dh = (dz @ W2.T) * (h > 0)
        gW1 = X.T @ dh; gb1 = dh.sum(0)
        return np.concatenate([gW1.ravel(), gb1, gW2.ravel(), gb2]).astype(np.float32)

    def train(self, v, X, y, epochs=1, batch=32, lr=0.05, rng=None):
        v = v.copy()
        rng = rng or np.random.default_rng()
        for _ in range(epochs):
            idx = rng.permutation(len(y))
            for i in range(0, len(y), batch):
                b = idx[i:i + batch]
                v -= lr * self.grad(v, X[b], y[b])
        return v

    def accuracy(self, v, X, y):
        return float((self.forward(v, X)[1].argmax(1) == y).mean())
