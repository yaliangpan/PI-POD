"""Evaluate baseline variants and coolant-input robustness.

Includes alternative regression features, initial-condition subtraction,
outlet-temperature bias and lag, flow perturbations, and thermal-prior changes.
Output: robustness_metrics.json."""
import json
import sys
import time
from pathlib import Path

import numpy as np
import scipy.io as sio
from scipy.interpolate import RBFInterpolator
from scipy.linalg import eigh as sp_eigh

PI_POD_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PI_POD_DIR))
sys.path.insert(0, str(PI_POD_DIR / "evaluation"))

import models_v3 as mv
import pipod
import eval_900_dynamic as e9

from paths import RESULTS_DIR
OUT_JSON = RESULTS_DIR / "robustness_metrics.json"


def fast_top_pod(X, r):
    n = X.shape[0]
    G = (X @ X.T).astype(np.float64)
    w, U = sp_eigh(G, subset_by_index=[n - r, n - 1])
    o = np.argsort(w)[::-1]
    return (U[:, o].T @ X) / np.sqrt(np.maximum(w[o], 1e-30))[:, None]


def psi_orig(c):
    return mv.OpInfROM._psi(c)


def psi_rhm(c):
    c = np.atleast_2d(c)
    rh_m = 0.5 * (c[:, 1] + c[:, 2])
    return np.c_[np.ones(len(c)), (c[:, 0] - 0.8) / 0.15, (rh_m - 0.45) / 0.15, (c[:, 3] - 65) / 5]


def fit_scaler_rank(X):
    lo, hi = X.min(0), X.max(0)
    keep = hi - lo > 1e-9
    Xn = (X - lo) / np.where(keep, hi - lo, 1.0)
    cols = []
    for j in np.where(keep)[0]:
        trial = Xn[:, cols + [j]] - Xn[:, cols + [j]].mean(0)
        if np.linalg.matrix_rank(trial, tol=1e-8 * len(X)) == len(cols) + 1:
            cols.append(j)
    k2 = np.zeros_like(keep)
    k2[cols] = True
    return lambda Xq, lo=lo, hi=hi, k2=k2: ((Xq - lo) / np.where(k2, hi - lo, 1.0))[:, k2] * 2 - 1


def part_a_fair_baselines(D):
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

    # Exact rank / collinearity diagnostics
    collinearity = {}
    for sname in ("RH_low", "RH_high"):
        tr_idx = np.where(tr_mask & (~splits[sname]))[0]
        psi = mv.OpInfROM._psi(D.cond[tr_idx])
        u_rh = np.unique(D.cond[tr_idx, 1:3], axis=0)
        svals = np.linalg.svd(psi, compute_uv=False)
        collinearity[sname] = {
            "unique_rh_pairs": [[round(float(a), 3), round(float(b), 3)] for a, b in u_rh],
            "psi_singular_values": [round(float(s), 6) for s in svals],
        }

    all_tasks = [(name, np.where(tr_mask & (~m))[0], np.where(m)[0]) for name, m in splits.items()]
    all_tasks.append(("stress", np.where(tr_mask)[0], stress_idx))

    op_cfgs = [
        ("OpInf_orig_1e-6", psi_orig, 1e-6),
        ("OpInf_orig_1e-3", psi_orig, 1e-3),
        ("OpInf_RHm_1e-6", psi_rhm, 1e-6),
        ("OpInf_RHm_1e-3", psi_rhm, 1e-3),
    ]
    op_res = {lbl: {} for lbl, _, _ in op_cfgs}
    rbf_cfgs = [
        ("POD-RBF_ICsub_lin_0.1", "linear", 0.1),
        ("POD-RBF_ICsub_tps_0.1", "thin_plate_spline", 0.1),
    ]
    rbf_res = {lbl: {} for lbl, _, _ in rbf_cfgs}

    for name, tr_idx, te_idx in all_tasks:
        phi_op, Z_op, g0_op = {}, {}, {}
        for g in pipod.GEOMS:
            idx = tr_idx[D.geom[tr_idx] == g]
            th = D.theta(idx)
            Phi = fast_top_pod(th.reshape(-1, D.D), 24)
            Z = th @ Phi.T
            d0 = D.dT0[idx] / 10.0
            Mi = d0.T @ d0 + 1e-6 * np.eye(2) * max(np.trace(d0.T @ d0), 1e-12)
            g0 = np.linalg.solve(Mi, d0.T @ Z[:, 0]) if np.abs(d0).sum() > 0 else np.zeros((2, 24))
            phi_op[g], Z_op[g], g0_op[g] = Phi, Z, g0

        for lbl, pfn, lam in op_cfgs:
            geo = {}
            for g in pipod.GEOMS:
                idx = tr_idx[D.geom[tr_idx] == g]
                Z = Z_op[g]
                rows, ys = [], []
                for k, i in enumerate(idx):
                    p = pfn(D.cond[i])[0]
                    for n in range(pipod.NT - 1):
                        rows.append(np.r_[Z[k, n], p * D.qb[i, n]])
                        ys.append(Z[k, n + 1])
                Xr, Yr = np.array(rows), np.array(ys)
                Gm = Xr.T @ Xr
                M = np.linalg.solve(Gm + lam * np.trace(Gm) / len(Gm) * np.eye(len(Gm)), Xr.T @ Yr).T
                geo[g] = (pipod.clip_spectrum(M[:, :24], 0.995), M[:, 24:])
            rl, el = [], []
            for i in te_idx:
                g = D.geom[i]
                A, B = geo[g]
                z = (D.dT0[i] / 10.0) @ g0_op[g]
                p = pfn(D.cond[i])[0]
                Zs = [z]
                for n in range(pipod.NT - 1):
                    z = A @ z + B @ (p * D.qb[i, n])
                    Zs.append(z)
                Tp = D.Tin[i] + np.array(Zs) @ phi_op[g]
                mt = pipod.metrics(Tp, D.T[i], D.Tin[i], n_from=1)
                rl.append(mt["rel"] * 100.0)
                el.append(mt["rmse"])
            op_res[lbl][name] = {"rel_pct": float(np.mean(rl)), "rmse": float(np.mean(el))}

        rbf_base = {}
        for g in pipod.GEOMS:
            idx = tr_idx[D.geom[tr_idx] == g]
            th = D.theta(idx)
            dth = th - th[:, :1, :]
            Y = dth[:, 1:, :].reshape(-1, D.D)
            mu = Y.mean(0)
            Yc = Y - mu
            Phi = fast_top_pod(Yc, 20)
            A_c = Yc @ Phi.T
            am, asd = A_c.mean(0), A_c.std(0) + 1e-12
            X = np.concatenate([mv._inputs(D, i, pipod.NT)[1:] for i in idx])
            sc = fit_scaler_rank(X)
            rbf_base[g] = (mu, Phi, am, asd, sc, sc(X), (A_c - am) / asd)

        for lbl, kern, sm in rbf_cfgs:
            models = {
                g: RBFInterpolator(rbf_base[g][5], rbf_base[g][6], kernel=kern, degree=1, smoothing=sm)
                for g in pipod.GEOMS
            }
            rl, el, t0_err = [], [], []
            for i in te_idx:
                g = D.geom[i]
                mu, Phi, am, asd, sc, _, _ = rbf_base[g]
                X = mv._inputs(D, i, pipod.NT)[1:]
                dth_p = mu + (models[g](sc(X)) * asd + am) @ Phi
                Tp = np.empty((pipod.NT, D.D))
                Tp[0] = D.T[i, 0]
                Tp[1:] = D.T[i, 0][None, :] + dth_p
                t0_err.append(float(np.abs(Tp[0] - D.T[i, 0]).max()))
                mt = pipod.metrics(Tp, D.T[i], D.Tin[i], n_from=1)
                rl.append(mt["rel"] * 100.0)
                el.append(mt["rmse"])
            rbf_res[lbl][name] = {
                "rel_pct": float(np.mean(rl)),
                "rmse": float(np.mean(el)),
                "max_t0_err": float(max(t0_err)),
            }

    snames = list(splits.keys())
    summary = {"collinearity": collinearity, "opinf": {}, "pod_rbf_ic_sub": {}}
    for lbl, d in op_res.items():
        summary["opinf"][lbl] = {
            "dir7_avg_rel": float(np.mean([d[s]["rel_pct"] for s in snames])),
            "dir7_avg_rmse": float(np.mean([d[s]["rmse"] for s in snames])),
            "dir7": {s: d[s] for s in snames},
            "stress": d["stress"],
        }
    for lbl, d in rbf_res.items():
        summary["pod_rbf_ic_sub"][lbl] = {
            "dir7_avg_rel": float(np.mean([d[s]["rel_pct"] for s in snames])),
            "dir7_avg_rmse": float(np.mean([d[s]["rmse"] for s in snames])),
            "dir7": {s: d[s] for s in snames},
            "stress": d["stress"],
        }
    return summary


def part_b_coolant_robustness(D):
    tr = np.where(D.is_train)[0]
    m_pi = pipod.PIPOD().fit(D, tr)
    V = np.loadtxt(e9.DATA_900_DIR / "voltage.txt", comments="%")[:, 1].astype(np.float64)
    tc_in, tc_out = e9.load_coolant_temps()

    scale_cell = 24.0 * (220.0 / 150.0)
    mdot_cp_c = (980.0 * (8.0 / 60000.0) * 4180.0) / scale_cell
    cw_c = 6100.0 / scale_cell
    x_norm = np.linspace(0.5 / 150.0, 149.5 / 150.0, 150)
    seg_centers = (np.arange(e9.NSEG) + 0.5) / e9.NSEG

    def tw_lin(Tw):
        out = np.empty((Tw.shape[0], 150), dtype=np.float64)
        for n in range(Tw.shape[0]):
            out[n] = np.interp(x_norm, seg_centers, Tw[n])
        return np.repeat(out, 100, axis=1)

    g = "E"
    mat = sio.loadmat(e9.MAT_FILES[g], squeeze_me=True)
    Tt = mat["T_grid_C"].transpose(2, 1, 0).reshape(e9.NL, 15000).astype(np.float64)
    I = mat["I_cell_A"].astype(np.float64)
    Q = np.maximum(pipod.ETH - V, 0.0) * I
    C0, G0 = e9.fit_solid_prior(D, g)

    phi_10 = np.zeros((e9.NL, 15000), dtype=np.float64)
    for ts in range(0, e9.NL - 1, e9.LOC_STRIDE):
        te = min(ts + e9.LOC_STRIDE, e9.NL - 1)
        ph = e9.shape_last(m_pi, np.array([[float(V[ts]), 0.5, 0.5, float(tc_in[ts])]]), g)
        phi_10[ts : (te + 1 if te == e9.NL - 1 else te)] = ph

    def run_case(eta0=0.842, lam=200.0, tw_bias=0.0, tw_lag=0, flow_fac=1.0, fixed=False):
        A_inv, cs, cw = e9.make_8seg_Ainv(C0, G0, mdot_cp_c * flow_fac, cw_c)
        tc_out_m = np.roll(tc_out, tw_lag) + tw_bias
        if tw_lag > 0:
            tc_out_m[:tw_lag] = tc_out[0] + tw_bias
        Ts = np.full((e9.NL, e9.NSEG), tc_in[0], dtype=np.float64)
        Tw = np.full((e9.NL, e9.NSEG), tc_in[0], dtype=np.float64)
        eta_k = eta0
        etas = []
        for k in range(30):
            t0, t1 = k * e9.WIN, (k + 1) * e9.WIN
            if (not fixed) and k >= 1:
                tw0_s, ts0_s = Tw[t0 - e9.WIN].copy(), Ts[t0 - e9.WIN].copy()
                tw1_s, ts1_s = np.zeros(e9.NSEG), np.zeros(e9.NSEG)
                y_o, x_s = [], []
                for n in range(t0 - e9.WIN, t0):
                    q_raw = 0.5 * (Q[n] + Q[n + 1])
                    r0 = np.zeros(2 * e9.NSEG)
                    r0[: e9.NSEG] = cs * ts0_s
                    r0[e9.NSEG :] = cw * tw0_s
                    r0[e9.NSEG] += mdot_cp_c * flow_fac * tc_in[n + 1]
                    s0 = A_inv @ r0
                    ts0_s, tw0_s = s0[: e9.NSEG], s0[e9.NSEG :]

                    r1 = np.zeros(2 * e9.NSEG)
                    r1[: e9.NSEG] = cs * ts1_s + q_raw / e9.NSEG
                    r1[e9.NSEG :] = cw * tw1_s
                    s1 = A_inv @ r1
                    ts1_s, tw1_s = s1[: e9.NSEG], s1[e9.NSEG :]
                    y_o.append(tc_out_m[n + 1] - tw0_s[-1])
                    x_s.append(tw1_s[-1])
                y_o, x_s = np.array(y_o), np.array(x_s)
                eta_k = float(
                    np.clip((np.mean(x_s * y_o) + lam * eta0) / (np.mean(x_s * x_s) + lam), 0.5, 1.2)
                )
            etas.append(eta_k)
            for n in range(t0, t1):
                q_raw = 0.5 * (Q[n] + Q[n + 1])
                rhs = np.zeros(2 * e9.NSEG)
                rhs[: e9.NSEG] = cs * Ts[n] + (eta_k * q_raw) / e9.NSEG
                rhs[e9.NSEG :] = cw * Tw[n]
                rhs[e9.NSEG] += mdot_cp_c * flow_fac * tc_in[n + 1]
                sol = A_inv @ rhs
                Ts[n + 1], Tw[n + 1] = sol[: e9.NSEG], sol[e9.NSEG :]
        Ss = np.maximum(Ts.mean(1) - Tw.mean(1), 0.0)
        P = tw_lin(Tw) + Ss[:, None] * phi_10
        e = P[1:] - Tt[1:]
        th_t = Tt[1:] - tc_in[1:, None]
        return {
            "rel_pct": float(np.linalg.norm(e) / np.linalg.norm(th_t) * 100.0),
            "rmse": float(np.sqrt(np.mean(e ** 2))),
            "hot_30_900": float(np.abs(P[30:].max(1) - Tt[30:].max(1)).mean()),
            "eta_mean": float(np.mean(etas)),
            "eta_min": float(min(etas)),
            "eta_max": float(max(etas)),
        }

    scenarios = [
        ("nominal", "Nominal", {}),
        ("tw_bias_p05", "Outlet temperature bias +0.5 K", {"tw_bias": 0.5}),
        ("tw_bias_m05", "Outlet temperature bias -0.5 K", {"tw_bias": -0.5}),
        ("tw_bias_p10", "Outlet temperature bias +1.0 K", {"tw_bias": 1.0}),
        ("tw_lag_5s", "Outlet temperature lag 5 s", {"tw_lag": 5}),
        ("tw_lag_10s", "Outlet temperature lag 10 s", {"tw_lag": 10}),
        ("flow_p10", "Coolant flow +10%", {"flow_fac": 1.10}),
        ("flow_m10", "Coolant flow -10%", {"flow_fac": 0.90}),
        ("prior_070", "Heat-share prior 0.70", {"eta0": 0.70}),
        ("prior_100", "Heat-share prior 1.00", {"eta0": 1.00}),
    ]
    out = {}
    for key, label, kw in scenarios:
        out[key] = {
            "label": label,
            "fixed": run_case(fixed=True, **kw),
            "obs_lam200": run_case(lam=200.0, **kw),
            "obs_lam20": run_case(lam=20.0, **kw),
        }
    return out


def part_c_min_s_check(D):
    tr_base = np.where(D.is_train & D.is_base)[0]
    th = D.theta(tr_base)
    S = th.mean(2)
    return {
        "min_abs_S_t_ge_1": float(np.abs(S[:, 1:]).min()),
        "max_abs_S_t_ge_1": float(np.abs(S[:, 1:]).max()),
        "n_normal_train_cases": int(len(tr_base)),
    }


def main():
    t0 = time.time()
    D = pipod.Data()
    res = {
        "part_a_fair_baselines": part_a_fair_baselines(D),
        "part_b_coolant_robustness_wavy": part_b_coolant_robustness(D),
        "part_c_normal_start_S_bounds": part_c_min_s_check(D),
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved {OUT_JSON} in {time.time() - t0:.1f} s", flush=True)
    print("S_bounds:", res["part_c_normal_start_S_bounds"], flush=True)
    print("OpInf RHm_1e-6 7dir:", round(res["part_a_fair_baselines"]["opinf"]["OpInf_RHm_1e-6"]["dir7_avg_rel"], 2),
          "%, RMSE:", round(res["part_a_fair_baselines"]["opinf"]["OpInf_RHm_1e-6"]["dir7_avg_rmse"], 3), flush=True)
    print("POD-RBF ICsub lin 7dir:", round(res["part_a_fair_baselines"]["pod_rbf_ic_sub"]["POD-RBF_ICsub_lin_0.1"]["dir7_avg_rel"], 2),
          "%, RMSE:", round(res["part_a_fair_baselines"]["pod_rbf_ic_sub"]["POD-RBF_ICsub_lin_0.1"]["dir7_avg_rmse"], 3), flush=True)
    for k in ("nominal", "tw_bias_p05", "tw_bias_p10", "tw_lag_10s", "flow_m10", "prior_070", "prior_100"):
        v = res["part_b_coolant_robustness_wavy"][k]
        print(f"  {k:12s} | fix={v['fixed']['rel_pct']:5.2f}% | lam200={v['obs_lam200']['rel_pct']:5.2f}% | lam20={v['obs_lam20']['rel_pct']:5.2f}%", flush=True)


if __name__ == "__main__":
    main()
