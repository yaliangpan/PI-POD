"""MLP, Fourier-feature DeepONet, operator inference, and input-noise models.

Neural networks use NumPy arrays and float32 training."""
import copy
import numpy as np

import pipod

GEOMS = pipod.GEOMS
NT = pipod.NT


# ======================================================================= Shared utilities
def _inputs(D, i, nt):
    """Return [V, RHa, RHc, Tin, dT0_channel, dT0_manifold, time, heat] for each frame."""
    c = D.cond[i]
    t = np.arange(nt, dtype=float)
    return np.stack([np.full(nt, c[0]), np.full(nt, c[1]), np.full(nt, c[2]), np.full(nt, c[3]),
                     np.full(nt, D.dT0[i, 0]), np.full(nt, D.dT0[i, 1]), t, D.Q[i, :nt]], 1)


class _Scaler:
    def __init__(self, X):
        self.lo, self.hi = X.min(0), X.max(0)
        self.keep = self.hi - self.lo > 1e-9

    def __call__(self, X):
        return (((X - self.lo) / np.where(self.keep, self.hi - self.lo, 1.0))[:, self.keep] * 2 - 1).astype(np.float32)


class _Adam:
    def __init__(self, params, lr=1e-3, wd=0.0):
        self.p, self.lr, self.wd = params, lr, wd
        self.m = [np.zeros_like(x) for x in params]
        self.v = [np.zeros_like(x) for x in params]
        self.k = 0

    def step(self, grads, lr=None):
        """Update parameters in place to limit temporary array allocation."""
        self.k += 1
        lr = self.lr if lr is None else lr
        b1, b2 = 0.9, 0.999
        c1 = lr / (1 - b1 ** self.k)
        c2 = 1.0 / np.sqrt(1 - b2 ** self.k)
        for j, (p, g) in enumerate(zip(self.p, grads)):
            g = np.asarray(g, np.float32)
            if self.wd and p.ndim == 2:
                g += self.wd * p
            m, v = self.m[j], self.v[j]
            m *= b1
            m += (1 - b1) * g
            v *= b2
            np.multiply(g, g, out=g)
            g *= (1 - b2)
            v += g
            np.sqrt(v, out=g)
            g *= c2
            g += 1e-8
            np.divide(m, g, out=g)
            g *= c1
            p -= g


def _dense(rng, nin, nout):
    return (rng.normal(0, np.sqrt(1.0 / nin), (nin, nout)).astype(np.float32), np.zeros(nout, np.float32))


def _val_split(n_cases, rng, frac=0.15):
    perm = rng.permutation(n_cases)
    nv = max(1, int(round(frac * n_cases)))
    v = np.zeros(n_cases, bool)
    v[perm[:nv]] = True
    return v


# ======================================================================= End-to-end MLP
class MLPField:
    """Map eight inputs through two tanh layers to a full temperature-rise field."""
    name = "MLP"

    def __init__(self, h=128, epochs=400, batch=256, lr=1e-3, wd=1e-5, seed=0):
        self.h, self.epochs, self.batch, self.lr, self.wd, self.seed = h, epochs, batch, lr, wd, seed

    def fit(self, D, tr_idx, tc=NT - 1):
        """Fit tr_idx using observations through tc seconds."""
        self.tc, self.geo = tc, {}
        tr_idx = np.asarray(tr_idx)
        for g in GEOMS:
            idx = tr_idx[D.geom[tr_idx] == g]
            if len(idx) < 3:
                continue
            rng = np.random.default_rng(self.seed)
            X = np.concatenate([_inputs(D, i, tc + 1) for i in idx])
            Y = D.theta(idx, tc + 1).reshape(-1, D.D)
            sc = _Scaler(X)
            Xs = sc(X)
            mu = Y.mean(0).astype(np.float32)
            sd = np.float32((Y - mu).std() + 1e-9)
            Yn = ((Y - mu) / sd).astype(np.float32)
            del Y
            vcase = _val_split(len(idx), rng)
            vrow = np.repeat(vcase, tc + 1)
            Xt, Yt, Xv, Yv = Xs[~vrow], Yn[~vrow], Xs[vrow], Yn[vrow]
            W0, b0 = _dense(rng, Xs.shape[1], self.h)
            W1, b1 = _dense(rng, self.h, self.h)
            W2, b2 = _dense(rng, self.h, D.D)
            params = [W0, b0, W1, b1, W2, b2]
            opt = _Adam(params, self.lr, self.wd)
            best, best_p = np.inf, None
            n = len(Xt)
            for ep in range(self.epochs):
                lr = self.lr * (0.1 + 0.9 * 0.5 * (1 + np.cos(np.pi * ep / self.epochs)))
                perm = rng.permutation(n)
                for s in range(0, n, self.batch):
                    j = perm[s:s + self.batch]
                    x = Xt[j]
                    h1 = np.tanh(x @ W0 + b0)
                    h2 = np.tanh(h1 @ W1 + b1)
                    out = h2 @ W2 + b2
                    gout = (2.0 / out.size) * (out - Yt[j])
                    gW2, gb2 = h2.T @ gout, gout.sum(0)
                    g2 = (gout @ W2.T) * (1 - h2 * h2)
                    gW1, gb1 = h1.T @ g2, g2.sum(0)
                    g1 = (g2 @ W1.T) * (1 - h1 * h1)
                    gW0, gb0 = x.T @ g1, g1.sum(0)
                    opt.step([gW0, gb0, gW1, gb1, gW2, gb2], lr)
                if ep % 10 == 9 or ep == self.epochs - 1:
                    pv = np.tanh(np.tanh(Xv @ W0 + b0) @ W1 + b1) @ W2 + b2
                    ev = float(((pv - Yv) ** 2).mean())
                    if ev < best:
                        best, best_p = ev, [p.copy() for p in params]
            self.geo[g] = dict(sc=sc, mu=mu, sd=sd, P=best_p)
        return self

    def n_params(self):
        """Return the fitted model's trainable parameter count."""
        return int(sum(sum(p.size for p in G["P"]) for G in self.geo.values()))

    def predict(self, D, i):
        """Predict absolute temperature [31, nodes] in K from the case inputs."""
        G = self.geo[D.geom[i]]
        W0, b0, W1, b1, W2, b2 = G["P"]
        x = G["sc"](_inputs(D, i, NT))
        out = np.tanh(np.tanh(x @ W0 + b0) @ W1 + b1) @ W2 + b2
        return D.Tin[i] + G["mu"] + G["sd"] * out.astype(np.float64)


# ======================================================================= DeepONet
class DeepONetFF:
    """Combine an input branch and a Fourier-coordinate trunk, then add the mean field."""
    name = "DeepONet"

    def __init__(self, h=128, p=100, n_ff=64, sigma_ff=8.0, epochs=400, batch=128, n_pts=3000,
                 lr=1e-3, wd=1e-6, seed=0):
        self.h, self.p, self.n_ff, self.sigma_ff = h, p, n_ff, sigma_ff
        self.epochs, self.batch, self.n_pts, self.lr, self.wd, self.seed = epochs, batch, n_pts, lr, wd, seed

    def _trunk_feat(self, D):
        xx, yy = np.meshgrid(D.x / D.x[-1], D.y / D.x[-1], indexing="ij")     # Match C-order indexing of the [150, 100] grid.
        xy = np.c_[xx.ravel(), yy.ravel()]
        z = 2 * np.pi * xy @ self.Bff
        return np.c_[np.sin(z), np.cos(z)].astype(np.float32)

    @staticmethod
    def _mlp(x, P):
        W0, b0, W1, b1, W2, b2 = P
        h1 = np.tanh(x @ W0 + b0)
        h2 = np.tanh(h1 @ W1 + b1)
        return h2 @ W2 + b2, (h1, h2)

    @staticmethod
    def _mlp_back(x, P, cache, gout):
        W0, b0, W1, b1, W2, b2 = P
        h1, h2 = cache
        gW2, gb2 = h2.T @ gout, gout.sum(0)
        g2 = (gout @ W2.T) * (1 - h2 * h2)
        gW1, gb1 = h1.T @ g2, g2.sum(0)
        g1 = (g2 @ W1.T) * (1 - h1 * h1)
        return [x.T @ g1, g1.sum(0), gW1, gb1, gW2, gb2]

    def fit(self, D, tr_idx, tc=NT - 1):
        """Fit tr_idx using observations through tc seconds."""
        self.tc, self.geo = tc, {}
        rng0 = np.random.default_rng(self.seed + 7)
        self.Bff = rng0.normal(0, self.sigma_ff, (2, self.n_ff))
        F = self._trunk_feat(D)
        self.F = F
        tr_idx = np.asarray(tr_idx)
        for g in GEOMS:
            idx = tr_idx[D.geom[tr_idx] == g]
            if len(idx) < 3:
                continue
            rng = np.random.default_rng(self.seed)
            X = np.concatenate([_inputs(D, i, tc + 1) for i in idx])
            Y = D.theta(idx, tc + 1).reshape(-1, D.D)
            sc = _Scaler(X)
            Xs = sc(X)
            mu = Y.mean(0).astype(np.float32)
            sd = np.float32((Y - mu).std() + 1e-9)
            Yn = ((Y - mu) / sd).astype(np.float32)
            del Y
            vcase = _val_split(len(idx), rng)
            vrow = np.repeat(vcase, tc + 1)
            Xt, Yt, Xv, Yv = Xs[~vrow], Yn[~vrow], Xs[vrow], Yn[vrow]
            Pb = [*_dense(rng, Xs.shape[1], self.h), *_dense(rng, self.h, self.h), *_dense(rng, self.h, self.p)]
            Pt = [*_dense(rng, F.shape[1], self.h), *_dense(rng, self.h, self.h), *_dense(rng, self.h, self.p)]
            bias = np.zeros(1, np.float32)
            params = Pb + Pt + [bias]
            opt = _Adam(params, self.lr, self.wd)
            best, best_p = np.inf, None
            n = len(Xt)
            scale = np.float32(1.0 / np.sqrt(self.p))
            for ep in range(self.epochs):
                lr = self.lr * (0.1 + 0.9 * 0.5 * (1 + np.cos(np.pi * ep / self.epochs)))
                perm = rng.permutation(n)
                for s in range(0, n, self.batch):
                    j = perm[s:s + self.batch]
                    pts = rng.choice(D.D, self.n_pts, replace=False)
                    xb = Xt[j]
                    xt = F[pts]
                    Bo, cb = self._mlp(xb, Pb)
                    To, ct = self._mlp(xt, Pt)
                    out = (Bo @ To.T) * scale + bias
                    G = (2.0 / out.size) * (out - Yt[j][:, pts])
                    gB = (G @ To) * scale
                    gT = (G.T @ Bo) * scale
                    grads = self._mlp_back(xb, Pb, cb, gB) + self._mlp_back(xt, Pt, ct, gT) + [np.array([G.sum()], np.float32)]
                    opt.step(grads, lr)
                if ep % 10 == 9 or ep == self.epochs - 1:
                    Bo, _ = self._mlp(Xv, Pb)
                    To, _ = self._mlp(F, Pt)
                    ev = float((((Bo @ To.T) * scale + bias - Yv) ** 2).mean())
                    if ev < best:
                        best, best_p = ev, [p.copy() for p in params]
            Pb, Pt, bias = best_p[:6], best_p[6:12], best_p[12]
            To, _ = self._mlp(F, Pt)
            self.geo[g] = dict(sc=sc, mu=mu, sd=sd, Pb=Pb, Pt=Pt, bias=bias, To=(To * scale).astype(np.float32))
        return self

    def n_params(self):
        """Return the fitted model's trainable parameter count."""
        return int(sum(sum(p.size for p in G["Pb"] + G["Pt"]) + 1 for G in self.geo.values()))

    def predict(self, D, i):
        """Predict absolute temperature [31, nodes] in K from the case inputs."""
        G = self.geo[D.geom[i]]
        Bo, _ = self._mlp(G["sc"](_inputs(D, i, NT)), G["Pb"])
        out = Bo @ G["To"].T + G["bias"]
        return D.Tin[i] + G["mu"] + G["sd"] * out.astype(np.float64)


# ======================================================================= Parametric operator inference
class OpInfROM:
    """Advance global POD coordinates using condition-dependent heat forcing and a stable linear operator."""
    name = "OpInf"

    def __init__(self, r=24, lam=1e-6, rho_max=0.995):
        self.r, self.lam, self.rho_max = r, lam, rho_max

    @staticmethod
    def _psi(c):
        c = np.atleast_2d(c)
        return np.c_[np.ones(len(c)), (c[:, 0] - 0.8) / 0.15, (c[:, 1] - 0.4) / 0.1, (c[:, 2] - 0.5) / 0.2, (c[:, 3] - 65) / 5]

    def fit(self, D, tr_idx, tc=NT - 1):
        """Fit tr_idx using observations through tc seconds."""
        self.tc, self.geo = tc, {}
        tr_idx = np.asarray(tr_idx)
        for g in GEOMS:
            idx = tr_idx[D.geom[tr_idx] == g]
            if len(idx) < 3:
                continue
            th = D.theta(idx, tc + 1)
            X = th.reshape(-1, D.D)
            w, U = np.linalg.eigh(X @ X.T)
            o = np.argsort(w)[::-1][: self.r]
            Phi = (U[:, o].T @ X) / np.sqrt(w[o])[:, None]
            Z = th @ Phi.T                                         # (n, tc+1, r)
            rows, ys = [], []
            for k, i in enumerate(idx):
                p = self._psi(D.cond[i])[0]
                for n in range(tc):
                    rows.append(np.r_[Z[k, n], p * D.qb[i, n]])
                    ys.append(Z[k, n + 1])
            Xr, Yr = np.array(rows), np.array(ys)
            Gm = Xr.T @ Xr
            M = np.linalg.solve(Gm + self.lam * np.trace(Gm) / len(Gm) * np.eye(len(Gm)), Xr.T @ Yr).T
            A = pipod.clip_spectrum(M[:, : self.r], self.rho_max)
            B = M[:, self.r:]
            d0 = D.dT0[idx] / 10.0                                  # Initial state: z0 = Phi * (dT_channel*g_channel + dT_manifold*g_manifold).
            Mi = d0.T @ d0 + 1e-6 * np.eye(2) * max(np.trace(d0.T @ d0), 1e-12)
            g0 = np.linalg.solve(Mi, d0.T @ Z[:, 0]) if np.abs(d0).sum() > 0 else np.zeros((2, self.r))
            self.geo[g] = dict(Phi=Phi, A=A, B=B, g0=g0)
        return self

    def n_params(self):
        """Return the fitted model's trainable parameter count."""
        return int(sum(G["Phi"].size + G["A"].size + G["B"].size + G["g0"].size for G in self.geo.values()))

    def predict(self, D, i):
        """Predict absolute temperature [31, nodes] in K from the case inputs."""
        G = self.geo[D.geom[i]]
        z = (D.dT0[i] / 10.0) @ G["g0"]
        p = self._psi(D.cond[i])[0]
        Zs = [z]
        for n in range(NT - 1):
            z = G["A"] @ z + G["B"] @ (p * D.qb[i, n])
            Zs.append(z)
        return D.Tin[i] + np.array(Zs) @ G["Phi"]


# ======================================================================= Input noise
NOISE = {  # Levels: voltage [V], relative current, RH fraction, and temperature [K].
    0: (0.0, 0.0, 0.0, 0.0),
    1: (0.002, 0.005, 0.01, 0.1),
    2: (0.005, 0.01, 0.02, 0.25),
    3: (0.010, 0.02, 0.05, 0.5),
}


def noisy_copy(D, idx, level, seed):
    """Copy selected case inputs with constant voltage, humidity, and temperature biases and framewise current noise."""
    sV, sI, sRH, sT = NOISE[level]
    E = copy.copy(D)
    E.cond, E.T0r, E.I = D.cond.copy(), D.T0r.copy(), D.I.copy()
    rng = np.random.default_rng(seed)
    idx = np.asarray(idx)
    n = len(idx)
    E.cond[idx, 0] += sV * rng.standard_normal(n)
    E.cond[idx, 1] = np.clip(E.cond[idx, 1] + sRH * rng.standard_normal(n), 0.05, 1.0)
    E.cond[idx, 2] = np.clip(E.cond[idx, 2] + sRH * rng.standard_normal(n), 0.05, 1.0)
    dTin = sT * rng.standard_normal(n)
    E.cond[idx, 3] += dTin
    E.T0r[idx, :2] += sT * rng.standard_normal((n, 2))
    E.I[idx] = D.I[idx] * (1 + sI * rng.standard_normal((n, D.I.shape[1])))
    E.Tin = E.cond[:, 3] + 273.15
    Q = (pipod.ETH - E.cond[:, 0])[:, None] * E.I
    Q[:, 0] = 0.0
    E.Q = Q
    E.qb = 0.5 * (Q[:, :-1] + Q[:, 1:]) / 10.0
    E.dT0 = np.c_[E.T0r[:, 0] - E.cond[:, 3], E.T0r[:, 1] - E.cond[:, 3]]
    return E
