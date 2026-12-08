"""Evaluate model-component ablations and parameter sensitivity.

Runs seven operating-condition boundary splits and four stress cases. Sweeps
neighborhood sizes and local mode counts. Output: ablation_metrics.json."""
import json
import sys
import time
from pathlib import Path

import numpy as np

PI_POD_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PI_POD_DIR))
import pipod as P

from paths import RESULTS_DIR, BASELINE_DIR
OUT_JSON = RESULTS_DIR / "ablation_metrics.json"


class FastPIPOD(P.PIPOD):
    """Exact PIPOD caching shape(cond, g) across repeated cold-start queries."""

    def shape(self, cond, g):
        G = self.geo[g]
        cache = G.setdefault("_shape_cache", {})
        key = tuple(np.round(np.atleast_1d(cond).ravel(), 6))
        if key not in cache:
            cache[key] = super().shape(cond, g)
        return cache[key]


class FastGlobalPOD(FastPIPOD):
    """Ablation: Global unweighted POD instead of Local POD (same k, energy balance & IC)."""

    def shape(self, cond, g):
        G = self.geo[g]
        cache = G.setdefault("_shape_cache", {})
        key = tuple(np.round(np.atleast_1d(cond).ravel(), 6))
        if key in cache:
            return cache[key]
        c = self.cfg
        uq, rq, tq = P.phys_coords(cond)
        u, rh, tn = G["coords"]
        n = len(u)
        ws = np.full(n, 1.0 / n)
        Y = G["phi"].reshape(n, -1).astype(np.float64)
        mu = ws @ Y
        Z = (Y - mu) * np.sqrt(ws)[:, None]
        K = int(min(c["k"], n - 1))
        lam, Vv = np.linalg.eigh(Z @ Z.T)
        o = np.argsort(lam)[::-1][:K]
        basis = (Vv[:, o].T @ Z) / np.sqrt(np.maximum(lam[o], 1e-30))[:, None]
        a = (Y - mu) @ basis.T
        F = np.c_[np.ones(n), u, tn, rh]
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
        res = (mu + (fq @ beta) @ basis).reshape(G["phi"].shape[1:])
        cache[key] = res
        return res


class FastRawV(FastPIPOD):
    """Ablation: Raw voltage V instead of logarithmic heat-generation coordinate u."""

    def _fit_amp(self, D, idx, tc):
        X, Y = [], []
        for i in idx:
            S = D.theta(i, tc + 1)[0].mean(1)
            c = D.cond[i]
            p = np.r_[1.0, c[0] - 0.8, 0.5 * (c[1] + c[2]) - 0.5, (c[3] - 65.0) / 5.0]
            for n in range(tc):
                X.append(self._amp_rows(S, D.qb[i], p, n))
                Y.append(S[n + 1])
        return np.linalg.lstsq(np.array(X), np.array(Y), rcond=None)[0]

    def amp(self, D, i, g):
        th = self.geo[g]["amp"]
        c = D.cond[i]
        p = np.r_[1.0, c[0] - 0.8, 0.5 * (c[1] + c[2]) - 0.5, (c[3] - 65.0) / 5.0]
        S = np.zeros(P.NT)
        for n in range(P.NT - 1):
            S[n + 1] = np.dot(th, self._amp_rows(S, D.qb[i], p, n))
        return S

    def shape(self, cond, g):
        G = self.geo[g]
        cache = G.setdefault("_shape_cache", {})
        key = tuple(np.round(np.atleast_1d(cond).ravel(), 6))
        if key in cache:
            return cache[key]
        c = self.cfg
        cond2 = np.atleast_2d(cond)
        vq = cond2[:, 0] - 0.8
        rq = 0.5 * (cond2[:, 1] + cond2[:, 2]) - 0.5
        tq = (cond2[:, 3] - 65.0) / 5.0
        u, rh, tn = G["coords"]
        v = (P.ETH - np.exp(u)) - 0.8
        sv = c["su"] * 0.46  # Jacobian-matched tangent scale at V_ref = 0.8 V
        d2 = ((v - vq) / sv) ** 2 + ((rh - rq) / c["srh"]) ** 2 + ((tn - tq) / c["st"]) ** 2
        sel = np.argsort(d2)[: min(c["m"], len(d2))]
        ws = np.maximum(np.exp(-0.5 * d2[sel]), 1e-12)
        ws /= ws.sum()
        Y = G["phi"][sel].reshape(len(sel), -1).astype(np.float64)
        mu = ws @ Y
        Z = (Y - mu) * np.sqrt(ws)[:, None]
        K = int(min(c["k"], len(sel) - 1))
        lam, Vv = np.linalg.eigh(Z @ Z.T)
        o = np.argsort(lam)[::-1][:K]
        basis = (Vv[:, o].T @ Z) / np.sqrt(np.maximum(lam[o], 1e-30))[:, None]
        a = (Y - mu) @ basis.T
        F = np.c_[np.ones(len(sel)), v[sel], tn[sel], rh[sel]]
        fq = np.r_[1.0, vq[0], tq[0], rq[0]]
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
        res = (mu + (fq @ beta) @ basis).reshape(G["phi"].shape[1:])
        cache[key] = res
        return res


class FastJoint(P.PIPOD):
    """Ablation: Joint spatial local POD over base+cold-start without heat/IC decoupling."""

    def fit(self, D, tr_idx, tc=P.NT - 1):
        self.tc = tc
        self.geo = {}
        tr_idx = np.asarray(tr_idx)
        for g in P.GEOMS:
            idx = tr_idx[D.geom[tr_idx] == g]
            if len(idx) < 3:
                continue
            self.geo[g] = dict(
                th=D.theta(idx, tc + 1).astype(np.float32),
                coords=P.phys_coords(D.cond[idx]),
                dT0=D.dT0[idx] / 20.0,
            )
        return self

    def predict(self, D, i, parts=False):
        g = D.geom[i]
        G = self.geo[g]
        c = self.cfg
        uq, rq, tq = P.phys_coords(D.cond[i])
        u, rh, tn = G["coords"]
        dq = D.dT0[i] / 20.0
        d = G["dT0"]
        d2 = (
            ((u - uq) / c["su"]) ** 2
            + ((rh - rq) / c["srh"]) ** 2
            + ((tn - tq) / c["st"]) ** 2
            + ((d[:, 0] - dq[0]) / 0.5) ** 2
            + ((d[:, 1] - dq[1]) / 0.5) ** 2
        )
        sel = np.argsort(d2)[: min(c["m"], len(d2))]
        ws = np.maximum(np.exp(-0.5 * d2[sel]), 1e-12)
        ws /= ws.sum()
        Y = G["th"][sel].reshape(len(sel), -1).astype(np.float64)
        mu = ws @ Y
        Z = (Y - mu) * np.sqrt(ws)[:, None]
        K = int(min(c["k"], len(sel) - 1))
        lam, Vv = np.linalg.eigh(Z @ Z.T)
        o = np.argsort(lam)[::-1][:K]
        basis = (Vv[:, o].T @ Z) / np.sqrt(np.maximum(lam[o], 1e-30))[:, None]
        a = (Y - mu) @ basis.T
        F = np.c_[np.ones(len(sel)), u[sel], tn[sel], rh[sel], d[sel, 0], d[sel, 1]]
        fq = np.r_[1.0, uq[0], tq[0], rq[0], dq[0], dq[1]]
        mf = ws @ F
        sf = np.sqrt(np.maximum(ws @ (F - mf) ** 2, 0))
        act = [0] + [j for j in range(1, 6) if sf[j] > 1e-6]
        F = (F[:, act] - mf[act]) / np.maximum(sf[act], 1e-9)
        fq = (fq[act] - mf[act]) / np.maximum(sf[act], 1e-9)
        F[:, 0] = 1.0
        fq[0] = 1.0
        A2 = F.T @ (ws[:, None] * F)
        pen = np.diag(np.diag(A2)) * c["ridge"] + 1e-10 * np.eye(len(act))
        pen[0, 0] = 1e-10
        beta = np.linalg.solve(A2 + pen, F.T @ (ws[:, None] * a))
        return D.Tin[i] + (mu + (fq @ beta) @ basis).reshape(P.NT, D.D)


def eval_variant(D, splits, stress_idx, make_model):
    tr_mask = D.is_train
    rels, rmses = {}, {}
    for name, te_m in splits.items():
        tr_idx = np.where(tr_mask & (~te_m))[0]
        te_idx = np.where(te_m)[0]
        m = make_model().fit(D, tr_idx)
        r_l, e_l = [], []
        for i in te_idx:
            mt = P.metrics(m.predict(D, i), D.T[i], D.Tin[i], n_from=1)
            r_l.append(mt["rel"] * 100.0)
            e_l.append(mt["rmse"])
        rels[name] = float(np.mean(r_l))
        rmses[name] = float(np.mean(e_l))
    m_all = make_model().fit(D, np.where(tr_mask)[0])
    sr, se, sh, ss = [], [], [], []
    for i in stress_idx:
        Tp = m_all.predict(D, i)
        mt = P.metrics(Tp, D.T[i], D.Tin[i], n_from=1)
        sr.append(mt["rel"] * 100.0)
        se.append(mt["rmse"])
        sh.append(float(np.mean(np.abs(Tp[1:].max(1) - D.T[i, 1:].max(1)))))
        ss.append(float(np.mean(np.abs(Tp[1:].std(1) - D.T[i, 1:].std(1)))))
    return dict(
        dir7_rel=rels,
        dir7_rmse=rmses,
        dir7_avg_rel=float(np.mean(list(rels.values()))),
        dir7_avg_rmse=float(np.mean(list(rmses.values()))),
        stress_rel=float(np.mean(sr)),
        stress_rmse=float(np.mean(se)),
        stress_hot=float(np.mean(sh)),
        stress_std=float(np.mean(ss)),
    )


def main():
    t0 = time.time()
    D = P.Data()
    tr_mask = D.is_train
    V, RHa, RHc, Tin = D.cond[:, 0], D.cond[:, 1], D.cond[:, 2], D.cond[:, 3]
    T0_ch, T0_mf = D.T0r[:, 0], D.T0r[:, 1]
    splits = {
        "V_low": tr_mask & (V <= 0.701),
        "V_high": tr_mask & (V >= 0.899),
        "Tin_low": tr_mask & (Tin <= 60.1),
        "Tin_high": tr_mask & (Tin >= 69.9),
        "RH_low": tr_mask & (RHa <= 0.31) & (RHc <= 0.31),
        "RH_high": tr_mask & (RHc >= 0.69),
        "IC_cold": D.is_ext & (T0_ch <= 25.1) & (T0_mf <= 25.1),
    }
    stress_idx = np.where((~D.is_train) & ((RHa <= 0.25) | (RHc >= 0.75)))[0]

    # Compare RMS temperature-rise scales.
    norm_rms = [float(np.linalg.norm(D.theta(i)[0, 1:]) / np.sqrt(30 * D.D)) for i in np.where(D.is_base)[0]]
    stress_rms = [float(np.linalg.norm(D.theta(i)[0, 1:]) / np.sqrt(30 * D.D)) for i in stress_idx]
    denom_info = dict(
        normal_start_rms_k=float(np.mean(norm_rms)),
        stress_rms_k=float(np.mean(stress_rms)),
        ratio=float(np.mean(stress_rms) / np.mean(norm_rms)),
    )
    print("RMS scale ratio:", denom_info)

    ablation_specs = [
        ("full", "Full PI-POD", lambda: FastPIPOD()),
        ("global_pod", "Global POD", lambda: FastGlobalPOD()),
        ("raw_v", "Raw voltage coordinate", lambda: FastRawV()),
        ("const_gain", "Constant heat gain", lambda: FastPIPOD(amp="o2")),
        ("joint_no_decouple", "Joint heat and initial response", lambda: FastJoint()),
        ("no_ic_term", "No regional initial response", lambda: FastPIPOD(use_ic=False)),
    ]
    ablation_res = {}
    for key, label, fn in ablation_specs:
        r = eval_variant(D, splits, stress_idx, fn)
        r["label"] = label
        ablation_res[key] = r
        print(
            f"[Ablation {key:18s}] avg={r['dir7_avg_rel']:.2f}% (Vlo={r['dir7_rel']['V_low']:.2f}%), "
            f"RMSE={r['dir7_avg_rmse']:.3f}K | Stress={r['stress_rel']:.2f}%, {r['stress_rmse']:.3f}K, hot={r['stress_hot']:.3f}K",
            flush=True,
        )

    sens_res = {"K": {}, "r_loc": {}}
    for mv_k in (6, 8, 12, 16, 20):
        r = eval_variant(D, splits, stress_idx, lambda m=mv_k: FastPIPOD(m=m, k=min(8, m - 1)))
        sens_res["K"][str(mv_k)] = r
        print(f"[Sens K={mv_k:2d}, r_loc=8] avg={r['dir7_avg_rel']:.2f}%, RMSE={r['dir7_avg_rmse']:.3f}K | Stress={r['stress_rel']:.2f}%", flush=True)
    for kv_r in (4, 6, 8, 10):
        r = eval_variant(D, splits, stress_idx, lambda k=kv_r: FastPIPOD(m=12, k=k))
        sens_res["r_loc"][str(kv_r)] = r
        print(f"[Sens K=12, r_loc={kv_r:2d}] avg={r['dir7_avg_rel']:.2f}%, RMSE={r['dir7_avg_rmse']:.3f}K | Stress={r['stress_rel']:.2f}%", flush=True)

    out = dict(
        denom_info=denom_info,
        ablation=ablation_res,
        sensitivity=sens_res,
        elapsed_s=float(time.time() - t0),
    )
    OUT_JSON.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved {OUT_JSON} in {out['elapsed_s']:.1f}s")


if __name__ == "__main__":
    main()
