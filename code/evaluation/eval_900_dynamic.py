"""Evaluate 900-second variable-load temperature reconstruction.

An eight-segment solid-coolant model supplies the thermal baseline. Local POD
supplies spatial temperature-rise patterns at 10-second intervals. An optional
outlet-temperature observer updates the heat-share parameter every 30 seconds.
Outputs: metrics_900.json and fields_900_t420.npz."""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.io as sio

PI_POD_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PI_POD_DIR))

import models_v3 as mv
import pipod

NL = 901
WIN = 30
LOC_STRIDE = 10
NSEG = 8
ETA_0 = 0.842
LAM_ETA = 200.0

from paths import DYNAMIC_DATA, COOLANT_CSV, RESULTS_DIR, CONFIG_DIR
DATA_900_DIR = DYNAMIC_DATA
OUT_DIR = RESULTS_DIR / "dynamic"
MAT_FILES = {
    "A": DATA_900_DIR / "A_serpentine.mat",
    "B": DATA_900_DIR / "B_parallel.mat",
    "E": DATA_900_DIR / "E_wavy.mat",
}


def load_coolant_temps():
    df = pd.read_csv(COOLANT_CSV)
    dfp = df[df["geometry"] == "parallel"].drop_duplicates("time_s").sort_values("time_s")
    t_raw = dfp["time_s"].to_numpy(dtype=float)
    t_grid = np.arange(NL, dtype=float)
    tc_in = np.interp(t_grid, t_raw, dfp["inlet_temperature_C"].to_numpy(dtype=float))
    tc_out = np.interp(t_grid, t_raw, dfp["outlet_temperature_C"].to_numpy(dtype=float))
    return tc_in, tc_out


def shape_last(pi_model, cond, g):
    """Query quasi-steady (t = 30 s) normalized spatial shape from offline Local POD library."""
    c = pi_model.cfg
    G = pi_model.geo[g]
    uq, rq, tq = pipod.phys_coords(cond)
    u, rh, tn = G["coords"]
    d2 = ((u - uq) / c["su"]) ** 2 + ((rh - rq) / c["srh"]) ** 2 + ((tn - tq) / c["st"]) ** 2
    sel = np.argsort(d2)[: min(c["m"], len(d2))]
    ws = np.maximum(np.exp(-0.5 * d2[sel]), 1e-12)
    ws /= ws.sum()
    Y = G["phi"][sel, -1, :].astype(np.float64)
    mu = ws @ Y
    Z = (Y - mu) * np.sqrt(ws)[:, None]
    K = int(min(c["k"], len(sel) - 1))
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
    ph = mu + (fq @ beta) @ basis
    return ph / np.mean(ph)


def make_8seg_Ainv(C0, G0, mdot_cp_c, Cw_c, nseg=NSEG):
    """Build inverse implicit-Euler matrix (dt = 1 s) for 8-segment solid-water coupled ODE."""
    cs = C0 / nseg
    cw = Cw_c / nseg
    gs = G0 / nseg
    A = np.zeros((2 * nseg, 2 * nseg), dtype=np.float64)
    for j in range(nseg):
        A[j, j] = cs + gs
        A[j, nseg + j] = -gs
        A[nseg + j, j] = -gs
        A[nseg + j, nseg + j] = cw + gs + mdot_cp_c
        if j > 0:
            A[nseg + j, nseg + j - 1] = -mdot_cp_c
    return np.linalg.inv(A), cs, cw


def fit_solid_prior(D, g):
    """Fit offline 0-30 s 1st-order solid thermal prior (C0, G0) from normal-start group."""
    g_base_idx = np.where((D.geom == g) & D.is_base)[0]
    Xg0, Yg0 = [], []
    for idx in g_base_idx:
        Sb = D.theta(idx)[0].mean(1)
        qb_tr = D.qb[idx] * 10.0
        for n in range(30):
            Xg0.append([-Sb[n], qb_tr[n]])
            Yg0.append(Sb[n + 1] - Sb[n])
    th0 = np.linalg.lstsq(np.array(Xg0), np.array(Yg0), rcond=None)[0]
    C0 = float(1.0 / th0[1])
    G0 = float(th0[0] * C0)
    return C0, G0


def tw_lin(Tw, x_norm, seg_centers):
    """Continuous piecewise-linear along-channel coolant temperature Tw(x, t) from 8 segment centers."""
    out = np.empty((Tw.shape[0], len(x_norm)), dtype=np.float64)
    for n in range(Tw.shape[0]):
        out[n] = np.interp(x_norm, seg_centers, Tw[n])
    return np.repeat(out, 100, axis=1)


def compute_metrics(P, Tt, Tc_in, seg_grid, seg_idx, ramp_mask):
    e = P[1:] - Tt[1:]
    th_t = Tt[1:] - Tc_in[1:, None]
    rel_pct = float(np.linalg.norm(e) / np.linalg.norm(th_t) * 100.0)
    rmse = float(np.sqrt(np.mean(e ** 2)))
    maxabs = float(np.abs(e).max())
    hot_30_900 = float(np.abs(P[30:].max(1) - Tt[30:].max(1)).mean())
    hot_1_900 = float(np.abs(P[1:].max(1) - Tt[1:].max(1)).mean())
    span_pred = P[30:].max(1) - P[30:].min(1)
    span_true = Tt[30:].max(1) - Tt[30:].min(1)
    span_30_900 = float(np.abs(span_pred - span_true).mean())
    e_sigma = float(np.abs(P[1:].std(1) - Tt[1:].std(1)).mean())
    eS_pct = float(np.linalg.norm(e.mean(1)) / np.linalg.norm(th_t.mean(1)) * 100.0)

    seg_e_all, seg_e_ramp = [], []
    for s in range(NSEG):
        mk = seg_grid == s
        diff_s = P[1:, mk].mean(1) - Tt[1:, mk].mean(1)
        seg_e_all.append(np.sqrt(np.mean(diff_s ** 2)))
        seg_e_ramp.append(np.sqrt(np.mean(diff_s[ramp_mask[1:]] ** 2)))
    seg_rmse = float(np.mean(seg_e_all))
    ramp_seg_rmse = float(np.mean(seg_e_ramp))
    ramp_rmse = float(np.sqrt(np.mean((P[ramp_mask] - Tt[ramp_mask]) ** 2)))

    hi_mask = (Tt.max(1) - Tt.min(1)) > 2.0
    idx_t = Tt[hi_mask].argmax(1)
    idx_p = P[hi_mask].argmax(1)
    xt, xp = idx_t // 100, idx_p // 100
    hot_dx_mm = float(np.abs(xp - xt).mean())
    err_at_true_hot = float(np.abs(P[hi_mask, idx_t] - Tt[hi_mask, idx_t]).mean())

    P2d = P[420].reshape(150, 100)
    T2d = Tt[420].reshape(150, 100)
    b_edges = [int(np.where(seg_idx == s)[0][-1]) for s in range(NSEG - 1)]
    seg_jump_420 = float(np.mean([np.abs(P2d[b + 1] - P2d[b]).mean() for b in b_edges]))
    ref_jump_420 = float(np.mean([np.abs(T2d[b + 1] - T2d[b]).mean() for b in b_edges]))

    return dict(
        rel_pct=rel_pct,
        rmse=rmse,
        maxabs=maxabs,
        hot_30_900=hot_30_900,
        hot_1_900=hot_1_900,
        span_30_900=span_30_900,
        e_sigma=e_sigma,
        eS_pct=eS_pct,
        seg_rmse=seg_rmse,
        ramp_rmse=ramp_rmse,
        ramp_seg_rmse=ramp_seg_rmse,
        hot_dx_mm=hot_dx_mm,
        err_at_true_hot=err_at_true_hot,
        seg_jump_420=seg_jump_420,
        ref_jump_420=ref_jump_420,
    )


def main():
    t0_wall = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    V = np.loadtxt(DATA_900_DIR / "voltage.txt", comments="%")[:, 1].astype(np.float64)
    assert len(V) == NL, len(V)
    tc_in, tc_out = load_coolant_temps()

    dV = np.abs(np.diff(V))
    ramp_mask = np.zeros(NL, dtype=bool)
    for t_step in np.where(dV > 0.01)[0]:
        ramp_mask[max(1, t_step - 2) : min(NL, t_step + 15)] = True

    # Solid-coolant model parameters.
    scale_cell = 24.0 * (220.0 / 150.0)
    mdot_cp_cell = (980.0 * (8.0 / 60000.0) * 4180.0) / scale_cell
    cw_cell = 6100.0 / scale_cell
    x_norm = np.linspace(0.5 / 150.0, 149.5 / 150.0, 150)
    seg_idx = np.minimum((x_norm * NSEG).astype(int), NSEG - 1)
    seg_grid = np.repeat(seg_idx, 100)  # (15000,) in x-major (150, 100)
    seg_centers = (np.arange(NSEG) + 0.5) / NSEG

    D = pipod.Data()
    tr = np.where(D.is_train)[0]
    hp = json.loads((CONFIG_DIR / "hyperparameters.json").read_text(encoding="utf-8"))

    print("Fitting models strictly on 0-30 s training data...", flush=True)
    m_pi = pipod.PIPOD().fit(D, tr)
    m_op = mv.OpInfROM().fit(D, tr)
    m_rbf = pipod.PODRegression("rbf", **hp["POD-RBF"]).fit(D, tr)
    print(f"PI-POD / OpInf / POD-RBF fit done in {time.time() - t0_wall:.1f}s", flush=True)
    m_ann = pipod.PODRegression("ann", n_ens=5, epochs=3000, **hp["POD-ANN"]).fit(D, tr)
    print(f"POD-ANN fit done in {time.time() - t0_wall:.1f}s", flush=True)

    results = {
        "meta": {
            "protocol": "Zero_internal_sensors_uniform_start_8seg_coupled",
            "V_min": float(V.min()),
            "V_max": float(V.max()),
            "Tc_in_min": float(tc_in.min()),
            "Tc_in_max": float(tc_in.max()),
            "Tc_out_min": float(tc_out.min()),
            "Tc_out_max": float(tc_out.max()),
            "RH_a": 0.50,
            "RH_c": 0.50,
            "E_th": float(pipod.ETH),
            "scale_cell": float(scale_cell),
            "mdot_cp_cell": float(mdot_cp_cell),
            "Cw_cell": float(cw_cell),
            "eta_0": float(ETA_0),
            "lam_eta": float(LAM_ETA),
            "obs_window_s": WIN,
            "loc_stride_s": LOC_STRIDE,
            "n_seg": NSEG,
            "ramp_frames": int(ramp_mask.sum()),
        },
        "geoms": {},
        "solid_priors": {},
        "eta_stats": {},
        "tw8_rmse": {},
        "jump_check_420": {},
        "online_ms": {},
    }

    fields_t420 = {}

    for g in ("A", "B", "E"):
        mat = sio.loadmat(MAT_FILES[g], squeeze_me=True)
        Tt = mat["T_grid_C"].transpose(2, 1, 0).reshape(NL, 15000).astype(np.float64)
        I = mat["I_cell_A"].astype(np.float64)
        Q = np.maximum(pipod.ETH - V, 0.0) * I
        qb = 0.5 * (Q[:-1] + Q[1:]) / 10.0

        C0, G0 = fit_solid_prior(D, g)
        results["solid_priors"][g] = dict(C0=C0, G0=G0, tau0=float(C0 / G0))
        A_inv, cs, cw = make_8seg_Ainv(C0, G0, mdot_cp_cell, cw_cell)

        # Warm numpy BLAS once before timing
        _ = shape_last(m_pi, np.array([[V[0], 0.5, 0.5, tc_in[0]]]), g)

        # ------------------------------------------------------------------
        # 1a. PI-POD_fixed: 8-seg coupled (fixed eta_0) + Tw_lin + Dynamic Local POD
        # ------------------------------------------------------------------
        t_fix0 = time.perf_counter()
        Ts_f = np.full((NL, NSEG), tc_in[0], dtype=np.float64)
        Tw_f = np.full((NL, NSEG), tc_in[0], dtype=np.float64)
        for n in range(NL - 1):
            q_raw = 0.5 * (Q[n] + Q[n + 1])
            rhs = np.zeros(2 * NSEG, dtype=np.float64)
            rhs[:NSEG] = cs * Ts_f[n] + (ETA_0 * q_raw) / NSEG
            rhs[NSEG:] = cw * Tw_f[n]
            rhs[NSEG] += mdot_cp_cell * tc_in[n + 1]
            sol = A_inv @ rhs
            Ts_f[n + 1] = sol[:NSEG]
            Tw_f[n + 1] = sol[NSEG:]
        phi_arr = np.zeros((NL, 15000), dtype=np.float64)
        for ts in range(0, NL - 1, LOC_STRIDE):
            te = min(ts + LOC_STRIDE, NL - 1)
            ph = shape_last(m_pi, np.array([[float(V[ts]), 0.5, 0.5, float(tc_in[ts])]]), g)
            phi_arr[ts : (te + 1 if te == NL - 1 else te)] = ph
        S_f = np.maximum(Ts_f.mean(1) - Tw_f.mean(1), 0.0)
        Tw_lin_f = tw_lin(Tw_f, x_norm, seg_centers)
        P_pi_fixed = Tw_lin_f + S_f[:, None] * phi_arr
        fix_ms = (time.perf_counter() - t_fix0) * 1000.0

        # Compare piecewise-constant and continuous coolant baselines at 420 s.
        P_pi_pw = Tw_f[:, seg_grid] + S_f[:, None] * phi_arr
        m_pw_chk = compute_metrics(P_pi_pw, Tt, tc_in, seg_grid, seg_idx, ramp_mask)

        # ------------------------------------------------------------------
        # 1b. PI-POD_obs: 8-seg coupled + window-start-consistent eta_k + Tw_lin + Dynamic Local POD
        # ------------------------------------------------------------------
        t_obs0 = time.perf_counter()
        Ts_o = np.full((NL, NSEG), tc_in[0], dtype=np.float64)
        Tw_o = np.full((NL, NSEG), tc_in[0], dtype=np.float64)
        eta_k = ETA_0
        eta_trace = []
        phi_arr_o = np.zeros((NL, 15000), dtype=np.float64)

        for k in range(30):
            t0, t1 = k * WIN, (k + 1) * WIN
            if k >= 1:
                ts0_s, tw0_s = Ts_o[t0 - WIN].copy(), Tw_o[t0 - WIN].copy()
                ts1_s, tw1_s = np.zeros(NSEG, dtype=np.float64), np.zeros(NSEG, dtype=np.float64)
                y_obs_l, x_sen_l = [], []
                for n in range(t0 - WIN, t0):
                    q_raw = 0.5 * (Q[n] + Q[n + 1])
                    r0 = np.zeros(2 * NSEG, dtype=np.float64)
                    r0[:NSEG] = cs * ts0_s
                    r0[NSEG:] = cw * tw0_s
                    r0[NSEG] += mdot_cp_cell * tc_in[n + 1]
                    s0 = A_inv @ r0
                    ts0_s, tw0_s = s0[:NSEG], s0[NSEG:]

                    r1 = np.zeros(2 * NSEG, dtype=np.float64)
                    r1[:NSEG] = cs * ts1_s + q_raw / NSEG
                    r1[NSEG:] = cw * tw1_s
                    s1 = A_inv @ r1
                    ts1_s, tw1_s = s1[:NSEG], s1[NSEG:]

                    y_obs_l.append(tc_out[n + 1] - tw0_s[-1])
                    x_sen_l.append(tw1_s[-1])

                y_obs = np.array(y_obs_l, dtype=np.float64)
                x_sen = np.array(x_sen_l, dtype=np.float64)
                eta_k = float(
                    (np.mean(x_sen * y_obs) + LAM_ETA * ETA_0)
                    / (np.mean(x_sen * x_sen) + LAM_ETA)
                )
                eta_k = float(np.clip(eta_k, 0.5, 1.2))
            eta_trace.append(eta_k)

            for n in range(t0, t1):
                q_raw = 0.5 * (Q[n] + Q[n + 1])
                rhs = np.zeros(2 * NSEG, dtype=np.float64)
                rhs[:NSEG] = cs * Ts_o[n] + (eta_k * q_raw) / NSEG
                rhs[NSEG:] = cw * Tw_o[n]
                rhs[NSEG] += mdot_cp_cell * tc_in[n + 1]
                sol = A_inv @ rhs
                Ts_o[n + 1] = sol[:NSEG]
                Tw_o[n + 1] = sol[NSEG:]

            for ts in range(t0, t1, LOC_STRIDE):
                te = min(ts + LOC_STRIDE, t1)
                ph = shape_last(m_pi, np.array([[float(V[ts]), 0.5, 0.5, float(tc_in[ts])]]), g)
                phi_arr_o[ts : (te + 1 if (k == 29 and te == t1) else te)] = ph

        S_o = np.maximum(Ts_o.mean(1) - Tw_o.mean(1), 0.0)
        Tw_lin_o = tw_lin(Tw_o, x_norm, seg_centers)
        P_pi_obs = Tw_lin_o + S_o[:, None] * phi_arr_o
        obs_ms = (time.perf_counter() - t_obs0) * 1000.0

        # ------------------------------------------------------------------
        # 1c. PI-POD_frozen: 8-seg coupled (fixed eta_0) + Tw_lin + Frozen 0.80 V shape
        # ------------------------------------------------------------------
        ph_08 = shape_last(m_pi, np.array([[0.80, 0.5, 0.5, float(tc_in[0])]]), g)
        phi_frozen = np.tile(ph_08[None, :], (NL, 1))
        P_pi_frozen = Tw_lin_f + S_f[:, None] * phi_frozen

        results["online_ms"][g] = {
            "fixed_total_900s_ms": float(fix_ms),
            "fixed_per_second_ms": float(fix_ms / 900.0),
            "obs_total_900s_ms": float(obs_ms),
            "obs_per_second_ms": float(obs_ms / 900.0),
            "obs_per_window_30s_ms": float(obs_ms / 30.0),
        }
        results["eta_stats"][g] = {
            "eta_min": float(min(eta_trace)),
            "eta_max": float(max(eta_trace)),
            "eta_mean": float(np.mean(eta_trace)),
            "eta_trace": [round(float(x), 4) for x in eta_trace],
        }
        results["tw8_rmse"][g] = {
            "fixed_K": float(np.sqrt(np.mean((Tw_f[:, -1] - tc_out) ** 2))),
            "obs_K": float(np.sqrt(np.mean((Tw_o[:, -1] - tc_out) ** 2))),
            "fixed_bias_K": float(np.mean(Tw_f[:, -1] - tc_out)),
            "obs_bias_K": float(np.mean(Tw_o[:, -1] - tc_out)),
        }

        # ------------------------------------------------------------------
        # 2. PI-POD_no8seg (offline 0-30 s PI-POD w/o 8-seg coolant model)
        # ------------------------------------------------------------------
        G_pi = m_pi.geo[g]
        th = G_pi["amp"]
        a1, a2, b2 = th[:3]
        S_off = np.zeros(NL, dtype=np.float64)
        for n in range(NL - 1):
            Vn = 0.5 * (V[n] + V[n + 1])
            p_n = pipod.psi_amp([Vn, 0.5, 0.5, tc_in[n]])[0]
            gain = float(p_n @ th[3:])
            S_off[n + 1] = (
                a1 * S_off[n]
                + (a2 * S_off[n - 1] if n > 0 else 0.0)
                + (b2 * qb[n - 1] if n > 0 else 0.0)
                + gain * qb[n]
            )
        P_pi_no8seg = tc_in[:, None] + np.maximum(S_off, 0.0)[:, None] * phi_arr

        # ------------------------------------------------------------------
        # 3. OpInf (+ OpInf_8seg fair control), POD-RBF, POD-ANN
        # ------------------------------------------------------------------
        G_op = m_op.geo[g]
        Aop, Bop, Phi_op = G_op["A"], G_op["B"], G_op["Phi"]
        z = np.zeros(Aop.shape[0], dtype=np.float64)
        z8 = np.zeros(Aop.shape[0], dtype=np.float64)
        Zs = [z]
        Zs8 = [z8]
        for n in range(NL - 1):
            Vn = 0.5 * (V[n] + V[n + 1])
            p_op = m_op._psi([Vn, 0.5, 0.5, tc_in[n]])[0]
            z = Aop @ z + Bop @ (p_op * qb[n])
            Zs.append(z)
            z8 = Aop @ z8 + Bop @ (p_op * (ETA_0 * qb[n]))
            Zs8.append(z8)
        P_op = tc_in[:, None] + np.array(Zs) @ Phi_op
        P_op_8seg = Tw_lin_f + np.array(Zs8) @ Phi_op

        t_in = np.minimum(np.arange(NL, dtype=float), 30.0)
        X_reg = np.stack(
            [V, np.full(NL, 0.5), np.full(NL, 0.5), tc_in, np.zeros(NL), np.zeros(NL), t_in, Q],
            axis=1,
        )
        G_rbf = m_rbf.geo[g]
        P_rbf = tc_in[:, None] + G_rbf["mu"] + (G_rbf["model"](G_rbf["sc"](X_reg)) * G_rbf["asd"] + G_rbf["am"]) @ G_rbf["Phi"]

        G_ann = m_ann.geo[g]
        An_a = np.mean([net.forward(G_ann["sc"](X_reg))[0] for net in G_ann["model"]], axis=0)
        P_ann = tc_in[:, None] + G_ann["mu"] + (An_a * G_ann["asd"] + G_ann["am"]) @ G_ann["Phi"]

        preds = {
            "PI-POD_fixed": P_pi_fixed,
            "PI-POD_obs": P_pi_obs,
            "PI-POD_frozen": P_pi_frozen,
            "PI-POD_no8seg": P_pi_no8seg,
            "OpInf_8seg": P_op_8seg,
            "OpInf": P_op,
            "POD-RBF": P_rbf,
            "POD-ANN": P_ann,
        }

        g_dict = {}
        print(
            f"\n=== Geom {g} (0-900 s uniform start, ZERO internal sensors | fixed={fix_ms:.1f} ms, obs={obs_ms:.1f} ms) ===",
            flush=True,
        )
        for mname, P in preds.items():
            met = compute_metrics(P, Tt, tc_in, seg_grid, seg_idx, ramp_mask)
            g_dict[mname] = met
            print(
                f"  {mname:15s}: rel={met['rel_pct']:6.2f}%, RMSE={met['rmse']:6.3f} K, "
                f"hot30={met['hot_30_900']:6.3f} K, span30={met['span_30_900']:5.3f} K, "
                f"segRMSE={met['seg_rmse']:5.3f} K, hot_dx={met['hot_dx_mm']:4.1f} mm, maxabs={met['maxabs']:5.2f} K",
                flush=True,
            )
        results["geoms"][g] = g_dict
        results["jump_check_420"][g] = {
            "pw_jump_K": m_pw_chk["seg_jump_420"],
            "lin_jump_K": g_dict["PI-POD_fixed"]["seg_jump_420"],
            "ref_jump_K": g_dict["PI-POD_fixed"]["ref_jump_420"],
        }

        if g == "E":
            wavy_ts = {
                "I": I.tolist(),
                "V": V.tolist(),
                "Tc_in": tc_in.tolist(),
                "Tc_out": tc_out.tolist(),
                "Tw_pred_out_fixed": Tw_f[:, -1].tolist(),
                "Tw_pred_out_obs": Tw_o[:, -1].tolist(),
                "Tmax_true": Tt.max(1).tolist(),
                "Tmean_true": Tt.mean(1).tolist(),
                "I_range": [float(I.min()), float(I.max())],
                "T_t420_max_true": float(Tt[420].max()),
                "T_t420_min_true": float(Tt[420].min()),
                "methods": {},
                "rmse_max": {},
                "t420_maxabs": {},
            }
            fields_t420["T_true"] = Tt[420].reshape(150, 100).T.astype(np.float64)
            key_map = {
                "PI-POD_fixed": "E_PI_POD_fixed",
                "PI-POD_obs": "E_PI_POD_obs",
                "PI-POD_no8seg": "E_PI_POD_no8seg",
                "OpInf_8seg": "E_OpInf_8seg",
                "OpInf": "E_OpInf",
            }
            for mname, P in preds.items():
                e_t = P - Tt
                rmse_t = np.sqrt((e_t ** 2).mean(1))
                wavy_ts["methods"][mname] = {
                    "Tmax_pred": P.max(1).tolist(),
                    "Tmean_pred": P.mean(1).tolist(),
                    "rmse_t": rmse_t.tolist(),
                }
                wavy_ts["rmse_max"][mname] = float(rmse_t.max())
                if mname in key_map:
                    err420 = (P[420] - Tt[420]).reshape(150, 100).T.astype(np.float64)
                    fields_t420[key_map[mname]] = err420
                    wavy_ts["t420_maxabs"][mname] = float(np.abs(err420).max())
            results["wavy_ts"] = wavy_ts

    (OUT_DIR / "metrics_900.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    np.savez_compressed(OUT_DIR / "fields_900_t420.npz", **fields_t420)
    print(f"\nSaved metrics_900.json and fields_900_t420.npz to {OUT_DIR}", flush=True)
    print("Online timing (ms):", json.dumps(results["online_ms"], indent=2), flush=True)
    print("Tw8 RMSE:", json.dumps(results["tw8_rmse"], indent=2), flush=True)
    print("Wavy rmse_max:", json.dumps(results["wavy_ts"]["rmse_max"], indent=2), flush=True)


if __name__ == "__main__":
    main()
