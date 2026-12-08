"""PI-POD and POD regression models for in-plane temperature reconstruction.

Temperature rise is represented as a heat-source response and regional
initial-temperature responses:
    T(x, t) - T_in = S(t) * phi(x, t; c) + sum_r dT0_r * G_r(x, t).
S follows a second-order lumped energy balance driven by Q = (E_th - V) * I.
The normalized field phi is estimated by local weighted POD and regression.
Regional responses G_r describe channel and manifold initial-temperature offsets.
Stable reduced operators advance spatial and initial-condition responses beyond
the training interval. POD-RBF and POD-ANN provide global POD regression models."""
import numpy as np
from scipy.interpolate import RBFInterpolator

import data_cache

ETH = 1.26
NT = 31
GEOMS = ("A", "B", "E")


# ======================================================================= Dataset
class Data:
    """Short-duration dataset with temperatures in K, inlet conditions in degC, and RH fractions."""
    def __init__(self):
        if not data_cache.OUT.is_file():
            raise FileNotFoundError(f"Dataset not found: {data_cache.OUT}. Extract PI-POD-data.zip or set PIPOD_DATA_ROOT.")
        z = np.load(data_cache.OUT, allow_pickle=False)    # Load numeric inputs and Unicode case labels.
        d = {k: z[k] for k in z.files if k != "jn"}
        for k in ("geom", "group", "case_id", "scenario"):
            d[k] = np.array([str(s) for s in d[k]])
        self.T = d["T"]                                   # (N,31,D) float32, K
        self.I = d["I"]
        self.cond = d["cond"]                             # V, RHa, RHc, Tin(°C)
        self.T0r = d["T0r"]                               # Channel, manifold, and rib initial temperatures, degC.
        self.geom, self.group, self.case_id = d["geom"], d["group"], d["case_id"]
        self.scenario = d["scenario"]
        self.x, self.y = d["x_m"], d["y_m"]
        self.masks = {k[5:]: d[k] for k in d if k.startswith("mask_")}
        self.N, _, self.D = self.T.shape
        self.Tin = self.cond[:, 3] + 273.15
        Q = (ETH - self.cond[:, 0])[:, None] * self.I
        Q[:, 0] = 0.0
        self.Q = Q
        self.qb = 0.5 * (Q[:, :-1] + Q[:, 1:]) / 10.0     # Interval-averaged heat generation divided by 10 W.
        self.dT0 = np.c_[self.T0r[:, 0] - self.cond[:, 3], self.T0r[:, 1] - self.cond[:, 3]]
        self.is_base = self.group == "train/base_100"
        self.is_ext = self.group == "train/ic_extension_102"
        self.is_train = self.is_base | self.is_ext

    def theta(self, idx, nt=NT):
        """Return temperature rise relative to the inlet: [cases, nt, nodes], in K."""
        idx = np.atleast_1d(idx)
        return self.T[idx, :nt].astype(np.float64) - self.Tin[idx, None, None]


def phys_coords(cond):
    """Map [V, RHa, RHc, Tin_degC] to heat-generation, humidity, and temperature coordinates."""
    cond = np.atleast_2d(cond)
    u = np.log(ETH - cond[:, 0])
    rh = 0.5 * (cond[:, 1] + cond[:, 2]) - 0.5
    tn = (cond[:, 3] - 65.0) / 5.0
    return u, rh, tn


def psi_amp(cond):
    """Return energy-balance features [1, log-heat coordinate, mean humidity, inlet temperature]."""
    u, rh, tn = phys_coords(cond)
    return np.c_[np.ones_like(u), u - np.log(ETH - 0.8), rh, tn]


def clip_spectrum(A, rho):
    """Limit eigenvalue magnitudes to rho for stable temporal propagation."""
    w, V = np.linalg.eig(A)
    m = np.abs(w)
    if m.max() <= rho:
        return A
    w2 = np.where(m > rho, w * rho / m, w)
    return np.real(V @ np.diag(w2) @ np.linalg.inv(V))


def metrics(Tp, Tt, Tin, n_from=1):
    """Return relative temperature-rise L2 error, RMSE, and maximum absolute error from n_from."""
    e = Tp[n_from:] - Tt[n_from:]
    return dict(rel=float(np.linalg.norm(e) / np.linalg.norm(Tt[n_from:] - Tin)),
                rmse=float(np.sqrt((e ** 2).mean())), maxabs=float(np.abs(e).max()))


# ======================================================================= PI-POD
PI_CFG = dict(su=0.15, srh=0.15, st=1.0, m=12, k=8, ridge=3e-3,
              r_dyn=10, r_ic=4, rho_max=0.98, n0_frac=0.5, use_ic=True, amp="o2c")


class PIPOD:
    """Fit and combine an energy amplitude, local spatial patterns, and regional initial responses."""
    name = "PI-POD"

    def __init__(self, **kw):
        self.cfg = dict(PI_CFG, **kw)

    # ------------------------------------------------------------ Energy balance
    @staticmethod
    def _amp_rows(S, q, p, n):
        return [S[n], S[n - 1] if n > 0 else 0.0, q[n - 1] if n > 0 else 0.0, *(p * q[n])]

    def _fit_amp(self, D, idx, tc):
        X, Y = [], []
        for i in idx:
            S = D.theta(i, tc + 1)[0].mean(1)
            p = psi_amp(D.cond[i])[0] if self.cfg["amp"] == "o2c" else np.r_[1.0, 0, 0, 0]
            for n in range(tc):
                X.append(self._amp_rows(S, D.qb[i], p, n))
                Y.append(S[n + 1])
        return np.linalg.lstsq(np.array(X), np.array(Y), rcond=None)[0]

    def amp(self, D, i, g):
        """Advance the mean heat-source temperature rise using case current and operating conditions."""
        th = self.geo[g]["amp"]
        p = psi_amp(D.cond[i])[0] if self.cfg["amp"] == "o2c" else np.r_[1.0, 0, 0, 0]
        S = np.zeros(NT)
        for n in range(NT - 1):
            S[n + 1] = np.dot(th, self._amp_rows(S, D.qb[i], p, n))
        return S

    # ------------------------------------------------------------ Local spatial patterns
    def shape(self, cond, g):
        """Return normalized temperature-rise patterns for frames 1..tc, with shape [tc, nodes]."""
        c = self.cfg
        G = self.geo[g]
        uq, rq, tq = phys_coords(cond)
        u, rh, tn = G["coords"]
        d2 = ((u - uq) / c["su"]) ** 2 + ((rh - rq) / c["srh"]) ** 2 + ((tn - tq) / c["st"]) ** 2
        sel = np.argsort(d2)[: min(c["m"], len(d2))]
        ws = np.maximum(np.exp(-0.5 * d2[sel]), 1e-12)
        ws /= ws.sum()
        Y = G["phi"][sel].reshape(len(sel), -1).astype(np.float64)
        mu = ws @ Y
        Z = (Y - mu) * np.sqrt(ws)[:, None]
        K = int(min(c["k"], len(sel) - 1))
        if K <= 0:
            return mu.reshape(G["phi"].shape[1:])
        lam, Vv = np.linalg.eigh(Z @ Z.T)
        o = np.argsort(lam)[::-1][:K]
        basis = (Vv[:, o].T @ Z) / np.sqrt(np.maximum(lam[o], 1e-30))[:, None]
        a = (Y - mu) @ basis.T
        F = np.c_[np.ones(len(sel)), u[sel], tn[sel], rh[sel]]
        fq = np.r_[1.0, uq[0], tq[0], rq[0]]
        mf = ws @ F
        sf = np.sqrt(np.maximum(ws @ (F - mf) ** 2, 0))
        act = [0] + [j for j in range(1, 4) if sf[j] > 1e-6]
        F = (F[:, act] - mf[act]) / np.maximum(sf[act], 1e-9)
        fq = (fq[act] - mf[act]) / np.maximum(sf[act], 1e-9)
        F[:, 0] = 1.0
        fq[0] = 1.0
        A2 = F.T @ (ws[:, None] * F)
        pen = np.diag(np.diag(A2)) * c["ridge"] + 1e-10 * np.eye(len(act))
        pen[0, 0] = 1e-10
        beta = np.linalg.solve(A2 + pen, F.T @ (ws[:, None] * a))
        return (mu + (fq @ beta) @ basis).reshape(G["phi"].shape[1:])

    # ------------------------------------------------------------ Training temperature baseline
    @staticmethod
    def rereference(D, idx):
        """Use the initial mean temperature of uniform-start training cases as their inlet baseline."""
        import copy as _copy
        E = _copy.copy(D)
        E.cond, E.Tin, E.dT0 = D.cond.copy(), D.Tin.copy(), D.dT0.copy()
        for i in np.asarray(idx):
            if not D.is_base[i]:          # Uniform-start cases have an initial field equal to the inlet baseline.
                continue
            tin = float(D.T[i, 0].astype(np.float64).mean())
            E.Tin[i] = tin
            E.cond[i, 3] = tin - 273.15
            E.dT0[i] = [0.0, 0.0]
        return E

    # ------------------------------------------------------------ Fitting
    def fit(self, D, tr_idx, tc=NT - 1):
        """Fit tr_idx through tc seconds; base cases identify heat response and extended cases identify initial response."""
        c = self.cfg
        self.tc = tc
        self.geo = {}
        tr_idx = np.asarray(tr_idx)
        if c.get("reref", True):
            D = self.rereference(D, tr_idx)
        for g in GEOMS:
            b = tr_idx[(D.geom[tr_idx] == g) & D.is_base[tr_idx]]
            e = tr_idx[(D.geom[tr_idx] == g) & D.is_ext[tr_idx]]
            if len(b) < 3:
                continue
            G = {}
            self.geo[g] = G
            G["amp"] = self._fit_amp(D, b, tc)
            th = D.theta(b, tc + 1)
            S = th.mean(2)
            G["phi"] = (th[:, 1:] / S[:, 1:, None]).astype(np.float32)          # (nb, tc, D)
            G["coords"] = phys_coords(D.cond[b])
            # Dissipative operator for spatial-pattern increments.
            if tc < NT - 1:
                Pf = G["phi"].reshape(-1, D.D).astype(np.float64)
                w, U = np.linalg.eigh(Pf @ Pf.T)
                o = np.argsort(w)[::-1][: c["r_dyn"]]
                Psi = (U[:, o].T @ Pf) / np.sqrt(w[o])[:, None]
                B = G["phi"].astype(np.float64) @ Psi.T                       # (nb, tc, r)
                dB = np.diff(B, axis=1)                                       # Increments over frames 2..tc.
                n0 = max(1, int(round(c["n0_frac"] * tc)) - 1)
                X = dB[:, n0 - 1:-1].reshape(-1, Psi.shape[0])
                Yd = dB[:, n0:].reshape(-1, Psi.shape[0])
                A = np.linalg.lstsq(X, Yd, rcond=None)[0].T
                G["A_phi"], G["Psi"] = clip_spectrum(A, c["rho_max"]), Psi
            # Initial-temperature response
            if c["use_ic"] and len(e):
                R = np.zeros((len(e), tc + 1, D.D))
                for k, i in enumerate(e):
                    Sp = self.amp(D, i, g)
                    ph = self.shape(D.cond[i], g)
                    R[k] = D.theta(i, tc + 1)[0]
                    R[k, 1:] -= Sp[1:tc + 1, None] * ph
                d = D.dT0[e] / 10.0
                M = d.T @ d
                M += 1e-6 * np.trace(M) * np.eye(2)
                Gr = np.linalg.solve(M, np.tensordot(d.T, R, axes=(1, 0)).reshape(2, -1)).reshape(2, tc + 1, D.D)
                G["G"] = Gr
                if tc < NT - 1:
                    # Build the tail basis from the second half of the interval to retain slowly decaying modes.
                    n0 = max(1, int(round(c["n0_frac"] * tc)))
                    Xg = Gr[:, n0:].reshape(-1, D.D)
                    w, U = np.linalg.eigh(Xg @ Xg.T)
                    o = np.argsort(w)[::-1][: c["r_ic"]]
                    Pg = (U[:, o].T @ Xg) / np.sqrt(w[o])[:, None]
                    Cg = Gr @ Pg.T                                            # (2, tc+1, r)
                    x0 = Cg[:, n0:-1].reshape(-1, Pg.shape[0])
                    x1 = Cg[:, n0 + 1:].reshape(-1, Pg.shape[0])
                    lam = np.clip((x0 * x1).sum(0) / np.maximum((x0 * x0).sum(0), 1e-30), 0.0, c["rho_max"])
                    G["lam_ic"], G["Pg"] = lam, Pg
        return self

    # ------------------------------------------------------------ Prediction
    def predict(self, D, i, parts=False):
        """Return absolute temperature [31, nodes] in K; parts=True also returns S, src, and ic components."""
        g = D.geom[i]
        G = self.geo[g]
        tc = self.tc
        S = self.amp(D, i, g)
        ph = np.zeros((NT, D.D))
        ph[1:tc + 1] = self.shape(D.cond[i], g)
        if tc < NT - 1:
            A, Psi = G["A_phi"], G["Psi"]
            db = Psi @ (ph[tc] - ph[tc - 1])
            for n in range(tc + 1, NT):
                db = A @ db
                ph[n] = ph[n - 1] + db @ Psi
        src = S[:, None] * ph
        ic = np.zeros((NT, D.D))
        if "G" in G:
            d = D.dT0[i] / 10.0
            Gr = G["G"]
            ic[:tc + 1] = d[0] * Gr[0] + d[1] * Gr[1]
            if tc < NT - 1:
                Pg, lam = G["Pg"], G["lam_ic"]
                c0 = Pg @ ic[tc]
                rest = ic[tc] - c0 @ Pg                       # Decay the unresolved residual at the slowest retained modal rate.
                lam_rest = lam[0]
                for n in range(tc + 1, NT):
                    k = n - tc
                    ic[n] = (c0 * lam ** k) @ Pg + rest * lam_rest ** k
        T = D.Tin[i] + src + ic
        if parts:
            return T, dict(S=S, src=src, ic=ic)
        return T


# ======================================================================= POD regression
class _MLP:
    """Two-hidden-layer tanh network trained with Adam and validation-based early stopping."""

    def __init__(self, nin, nout, h=64, seed=0):
        r = np.random.default_rng(seed)
        self.W = [r.normal(0, np.sqrt(1 / nin), (nin, h)), r.normal(0, np.sqrt(1 / h), (h, h)),
                  r.normal(0, np.sqrt(1 / h), (h, nout))]
        self.b = [np.zeros(h), np.zeros(h), np.zeros(nout)]

    def forward(self, X):
        h1 = np.tanh(X @ self.W[0] + self.b[0])
        h2 = np.tanh(h1 @ self.W[1] + self.b[1])
        return h2 @ self.W[2] + self.b[2], (h1, h2)

    def train(self, X, Y, Xv, Yv, epochs=4000, lr=2e-3, wd=1e-5):
        params = self.W + self.b
        m = [np.zeros_like(p) for p in params]
        v = [np.zeros_like(p) for p in params]
        best, best_p = np.inf, None
        b1, b2 = 0.9, 0.999
        for ep in range(1, epochs + 1):
            out, (h1, h2) = self.forward(X)
            gout = 2 * (out - Y) / len(X)
            gW2 = h2.T @ gout
            gb2 = gout.sum(0)
            g2 = (gout @ self.W[2].T) * (1 - h2 ** 2)
            gW1 = h1.T @ g2
            gb1 = g2.sum(0)
            g1 = (g2 @ self.W[1].T) * (1 - h1 ** 2)
            gW0 = X.T @ g1
            gb0 = g1.sum(0)
            grads = [gW0 + wd * self.W[0], gW1 + wd * self.W[1], gW2 + wd * self.W[2], gb0, gb1, gb2]
            for k, (p, gk) in enumerate(zip(params, grads)):
                m[k] = b1 * m[k] + (1 - b1) * gk
                v[k] = b2 * v[k] + (1 - b2) * gk * gk
                p -= lr * (m[k] / (1 - b1 ** ep)) / (np.sqrt(v[k] / (1 - b2 ** ep)) + 1e-8)
            if ep % 50 == 0:
                ev = float(((self.forward(Xv)[0] - Yv) ** 2).mean())
                if ev < best:
                    best, best_p = ev, [p.copy() for p in params]
        for p, bp in zip(params, best_p):
            p[...] = bp
        return self


class PODRegression:
    """Global spatial POD followed by RBF or neural regression of modal coefficients."""

    def __init__(self, kind="rbf", r=20, use_heat=True, smoothing=1e-4, n_ens=5, epochs=4000,
                 kernel="thin_plate_spline", epsilon=1.0, h=64, wd=1e-5):
        self.kind, self.r, self.use_heat = kind, r, use_heat
        self.smoothing, self.n_ens, self.epochs = smoothing, n_ens, epochs
        self.kernel, self.epsilon, self.h, self.wd = kernel, epsilon, h, wd
        self.name = {"rbf": "POD-RBF", "ann": "POD-ANN"}[kind]

    def _inputs(self, D, i, nt):
        t = np.arange(nt, dtype=float)
        c = D.cond[i]
        cols = [np.full(nt, c[0]), np.full(nt, c[1]), np.full(nt, c[2]), np.full(nt, c[3]),
                np.full(nt, D.dT0[i, 0]), np.full(nt, D.dT0[i, 1]), t]
        if self.use_heat:
            cols.append(D.Q[i, :nt])
        return np.stack(cols, 1)

    def fit(self, D, tr_idx, tc=NT - 1):
        """Fit a spatial POD basis and an input-to-coefficient regression using tr_idx."""
        self.tc = tc
        self.geo = {}
        for g in GEOMS:
            idx = np.asarray(tr_idx)[D.geom[tr_idx] == g]
            if len(idx) < 3:
                continue
            th = D.theta(idx, tc + 1).reshape(-1, D.D)
            mu = th.mean(0)
            Z = th - mu
            w, U = np.linalg.eigh(Z @ Z.T)
            o = np.argsort(w)[::-1][: self.r]
            Phi = (U[:, o].T @ Z) / np.sqrt(w[o])[:, None]
            A = Z @ Phi.T
            X = np.concatenate([self._inputs(D, i, tc + 1) for i in idx])
            lo, hi = X.min(0), X.max(0)
            keep = hi - lo > 1e-9
            # Remove collinear input columns to keep the RBF polynomial system nonsingular.
            Xn = (X - lo) / np.where(keep, hi - lo, 1.0)
            cols = []
            for j in np.where(keep)[0]:
                trial = Xn[:, cols + [j]] - Xn[:, cols + [j]].mean(0)
                if np.linalg.matrix_rank(trial, tol=1e-8 * len(X)) == len(cols) + 1:
                    cols.append(j)
            keep = np.zeros_like(keep)
            keep[cols] = True
            sc = lambda Xq, lo=lo, hi=hi, keep=keep: ((Xq - lo) / np.where(keep, hi - lo, 1.0))[:, keep] * 2 - 1
            Xs = sc(X)
            am, asd = A.mean(0), A.std(0) + 1e-12
            G = dict(mu=mu, Phi=Phi, sc=sc, am=am, asd=asd)
            if self.kind == "rbf":
                G["model"] = RBFInterpolator(Xs, (A - am) / asd, kernel=self.kernel, epsilon=self.epsilon,
                                             degree=1, smoothing=self.smoothing)
            else:
                rng = np.random.default_rng(1)
                nets = []
                for k in range(self.n_ens):
                    perm = rng.permutation(len(idx))
                    nv = max(1, int(round(0.15 * len(idx))))
                    vcase = np.zeros(len(idx), bool)
                    vcase[perm[:nv]] = True
                    vrow = np.repeat(vcase, tc + 1)
                    Yn = (A - am) / asd
                    net = _MLP(Xs.shape[1], Yn.shape[1], h=self.h, seed=k).train(
                        Xs[~vrow], Yn[~vrow], Xs[vrow], Yn[vrow], epochs=self.epochs, wd=self.wd)
                    nets.append(net)
                G["model"] = nets
            self.geo[g] = G
        return self

    def predict(self, D, i):
        """Predict absolute temperature [31, nodes] in K from operating conditions and current."""
        G = self.geo[D.geom[i]]
        Xs = G["sc"](self._inputs(D, i, NT))
        if self.kind == "rbf":
            An = G["model"](Xs)
        else:
            An = np.mean([n.forward(Xs)[0] for n in G["model"]], 0)
        A = An * G["asd"] + G["am"]
        return D.Tin[i] + G["mu"] + A @ G["Phi"]
