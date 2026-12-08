"""Evaluate field accuracy, regional errors, hotspots, and input-noise sensitivity.

Supported models: PI-POD, POD-RBF, POD-ANN, MLP, DeepONet, and OpInf.
    python eval_v3.py run WORKER_ID N_WORKERS
    python eval_v3.py timing"""
import os
import json, sys, time
import numpy as np
from pathlib import Path

import pipod
import models_v3 as mv

HERE = Path(__file__).resolve().parent
from paths import RESULTS_DIR, BASELINE_DIR, CONFIG_DIR
RES = BASELINE_DIR
(RES / "fields").mkdir(parents=True, exist_ok=True)
HP = json.loads((CONFIG_DIR / "hyperparameters.json").read_text(encoding="utf-8"))
METHODS = ("PI-POD", "POD-RBF", "POD-ANN", "MLP", "DeepONet", "OpInf")
COST = {"PI-POD": 1, "POD-RBF": 1, "OpInf": 1, "POD-ANN": 8, "MLP": 16, "DeepONet": 11}
SPLITS = ("full", "V_low", "V_high", "Tin_low", "Tin_high", "RH_low", "RH_high", "IC_cold")
FIELD_CASES = {
    "full": ["A_V0p9_RHc20_RHa20_T70_ICch20_ICmf20__dryout_risk", "B_V0p9_RHc20_RHa20_T70_ICch20_ICmf20__dryout_risk",
             "E_V0p9_RHc20_RHa20_T70_ICch20_ICmf20__dryout_risk", "E_V0p65_RHc80_RHa80_T55_ICch20_ICmf20__flooding_risk",
             "B_T2_V0.725_RHc40_RHa40_C67.5"],
    "V_low": ["B_V0.60_RHc50_RHa50_T65"],
    "Tin_high": ["B_V0.60_RHc50_RHa50_T70"],
    "Tin_low": ["E_V0.70_RHc50_RHa50_T60"],
    "RH_high": ["B_V0.80_RHc70_RHa50_T65"],
    "IC_cold": ["B_V0p8_RHc50_RHa50_T65_ICch25_ICmf25"],
    "V_high": ["A_V0.90_RHc50_RHa50_T65"],
    "RH_low": ["E_V0.70_RHc30_RHa30_T65"],
}


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def make(name, fast=False):
    if name == "PI-POD":
        return pipod.PIPOD()
    if name == "POD-RBF":
        return pipod.PODRegression("rbf", **HP["POD-RBF"])
    if name == "POD-ANN":
        return pipod.PODRegression("ann", n_ens=5, epochs=3000, **HP["POD-ANN"])
    if name == "MLP":
        return mv.MLPField(epochs=600, batch=64, lr=2e-3)
    if name == "DeepONet":
        return mv.DeepONetFF(epochs=600, batch=64, lr=2e-3)
    if name == "OpInf":
        return mv.OpInfROM()
    raise ValueError(name)


def splits(D):
    V, RHc, Tin = D.cond[:, 0], D.cond[:, 2], D.cond[:, 3]
    tr, base = D.is_train, D.is_base
    cold25 = D.is_ext & (D.T0r[:, 0] < 26) & (D.T0r[:, 1] < 26)
    S = {
        "full": (tr, np.isin(D.group, ["test1_9", "test2_stress_6"])),
        "V_low": (tr & ~(V < 0.705), base & (V < 0.705)),
        "V_high": (tr & ~(V > 0.895), tr & (V > 0.895)),
        "Tin_high": (tr & ~(base & (Tin > 69)), base & (Tin > 69)),
        "Tin_low": (tr & ~(base & (Tin < 61)), base & (Tin < 61)),
        "RH_high": (tr & ~(base & (RHc > 0.69)), base & (RHc > 0.69)),
        "RH_low": (tr & ~(RHc < 0.31), tr & (RHc < 0.31)),
        "IC_cold": (tr & ~cold25, cold25),
    }
    return {k: (np.where(a)[0], np.where(b)[0]) for k, (a, b) in S.items()}


# ------------------------------------------------------------------ Metrics
def fit_CU(S, Q):
    """Fit C*dS/dt + UA*S = Q by least squares; return C [J/K] and UA [W/K]."""
    dS = np.diff(S)
    Sm = 0.5 * (S[1:] + S[:-1])
    Qm = 0.5 * (Q[1:] + Q[:-1])
    th = np.linalg.lstsq(np.c_[dS, Sm], Qm, rcond=None)[0]
    return float(th[0]), float(th[1])


def full_metrics(P, D0, i):
    g = D0.geom[i]
    Tt = D0.T[i].astype(np.float64)
    Tin = D0.Tin[i]
    e = (P - Tt)[1:]
    th = (Tt - Tin)[1:]
    m = {}
    m["rel"] = float(np.linalg.norm(e) / np.linalg.norm(th))
    m["rmse"] = float(np.sqrt((e ** 2).mean()))
    m["maxabs"] = float(np.abs(e).max())
    ch = D0.masks[f"{g}_channel"].astype(bool)
    mf = D0.masks[f"{g}_manifold"].astype(bool)
    rib = ~D0.masks[f"{g}_fluid"].astype(bool)
    for k, msk in (("ch", ch), ("mf", mf), ("rib", rib)):
        m[f"rmse_{k}"] = float(np.sqrt((e[:, msk] ** 2).mean()))
        m[f"rel_{k}"] = float(np.linalg.norm(e[:, msk]) / np.linalg.norm(th[:, msk]))
    Pm, Tm = P[1:].max(1), Tt[1:].max(1)
    m["hot_dT"] = float(np.abs(Pm - Tm).mean())
    ip, it = P[1:].argmax(1), Tt[1:].argmax(1)
    dx = (np.c_[ip // 100, ip % 100] - np.c_[it // 100, it % 100]) * 1.0      # 1 mm grid spacing
    m["hot_dist"] = float(np.sqrt((dx ** 2).sum(1)).mean())
    Sp = (P - Tin).mean(1)
    St = (Tt - Tin).mean(1)
    m["eS"] = float(np.linalg.norm(Sp[1:] - St[1:]) / np.linalg.norm(St[1:]))
    lb = min(Tt[0].min(), Tin) - 0.05
    m["viol"] = float((P[1:] < lb).mean())
    m["viol_true"] = float((Tt[1:] < lb).mean())
    warm = abs(D0.dT0[i]).max() < 0.5
    if warm:
        C, UA = fit_CU(Sp, D0.Q[i])
        Ct, UAt = fit_CU(St, D0.Q[i])
        m.update(C=C, UA=UA, C_true=Ct, UA_true=UAt)
    m["S_pred"] = Sp.tolist()
    m["S_true"] = St.tolist()
    m["rmse_t"] = np.sqrt(((P - Tt) ** 2).mean(1)).tolist()
    m["Tmax_pred"] = (P.max(1) - 273.15).tolist()
    m["Tmax_true"] = (Tt.max(1) - 273.15).tolist()
    m.update(case=str(D0.case_id[i]), geom=str(g), group=str(D0.group[i]), warm=bool(warm))
    return m


# ------------------------------------------------------------------ Evaluation tasks
def task_list():
    T = [(s, m) for s in SPLITS for m in METHODS] + [("noisetrain", m) for m in METHODS]
    return sorted(T, key=lambda x: -COST[x[1]])


def run_task(D, split, name):
    out = RES / f"{split}__{name}.json"
    if out.exists():
        return
    t0 = time.time()
    S = splits(D)
    if split == "noisetrain":
        tr, te = S["full"]
        Dn = mv.noisy_copy(D, np.r_[tr, te], 2, seed=101)        # Apply level-2 input noise to training and test cases.
        m = make(name).fit(Dn, tr)
        tf = time.time() - t0
        rec = [full_metrics(m.predict(Dn, i), D, i) for i in te]
        for r in rec:
            for k in ("S_pred", "S_true", "rmse_t", "Tmax_pred", "Tmax_true"):
                r.pop(k, None)
        out.write_text(json.dumps(dict(fit_s=tf, rec=rec)), encoding="utf-8")
        log(f"[{split}] {name}: rel {100*np.mean([r['rel'] for r in rec]):.2f}% ({tf:.0f}s)")
        return
    tr, te = S[split]
    m = make(name).fit(D, tr)
    tf = time.time() - t0
    rec = []
    for i in te:
        P = m.predict(D, i)
        rec.append(full_metrics(P, D, i))
        if D.case_id[i] in FIELD_CASES.get(split, []):
            np.save(RES / "fields" / f"{split}__{name}__{D.case_id[i]}.npy", P.astype(np.float32))
    res = dict(fit_s=tf, rec=rec)
    if split == "full":
        noise = {}
        for lev in (1, 2, 3):
            vals = []
            for seed in range(5):
                Dn = mv.noisy_copy(D, te, lev, seed=1000 * lev + seed)
                for i in te:
                    P = m.predict(Dn, i)
                    Tt = D.T[i].astype(np.float64)
                    e = (P - Tt)[1:]
                    vals.append(dict(case=str(D.case_id[i]), seed=seed, rel=float(np.linalg.norm(e) / np.linalg.norm((Tt - D.Tin[i])[1:])),
                                     rmse=float(np.sqrt((e ** 2).mean())), maxabs=float(np.abs(e).max())))
            noise[str(lev)] = vals
        res["noise"] = noise
    out.write_text(json.dumps(res), encoding="utf-8")
    log(f"[{split}] {name}: n={len(rec)} rel {100*np.mean([r['rel'] for r in rec]):.2f}% rmse {np.mean([r['rmse'] for r in rec]):.3f} K ({tf:.0f}s)")


def noise_err(P, Dn, D, i):
    """Compute temperature-rise error after accounting for inlet-temperature input bias."""
    Tt = D.T[i].astype(np.float64)
    e = ((P - Dn.Tin[i]) - (Tt - D.Tin[i]))[1:]
    th = (Tt - D.Tin[i])[1:]
    return dict(case=str(D.case_id[i]), rel=float(np.linalg.norm(e) / np.linalg.norm(th)), rmse=float(np.sqrt((e ** 2).mean())),
                maxabs=float(np.abs(e).max()), rmse_abs=float(np.sqrt(((P - Tt)[1:] ** 2).mean())))


def run_noise(name):
    """Evaluate clean and perturbed training inputs with three test-noise levels."""
    out = RES / f"noise__{name}.json"
    if out.exists():
        return
    D = pipod.Data()
    tr, te = splits(D)["full"]
    res = {"clean_train": {}, "noisy_train": {}}
    m = make(name).fit(D, tr)
    res["clean_train"]["0"] = [noise_err(m.predict(D, i), D, D, i) for i in te]
    for lev in (1, 2, 3):
        vals = []
        for seed in range(5):
            Dn = mv.noisy_copy(D, te, lev, seed=1000 * lev + seed)
            vals += [noise_err(m.predict(Dn, i), Dn, D, i) for i in te]
        res["clean_train"][str(lev)] = vals
    log(f"[noise] {name} clean-train: " + "  ".join(f"L{k} {100*np.mean([x['rel'] for x in v]):.2f}%" for k, v in res["clean_train"].items()))
    t0 = time.time()
    Dtr = mv.noisy_copy(D, tr, 2, seed=101)
    m2 = make(name).fit(Dtr, tr)
    vals = []
    for seed in range(5):
        Dn = mv.noisy_copy(Dtr, te, 2, seed=2000 + seed)
        vals += [noise_err(m2.predict(Dn, i), Dn, D, i) for i in te]
    res["noisy_train"]["2"] = vals
    log(f"[noise] {name} noisy-train L2: {100*np.mean([x['rel'] for x in vals]):.2f}% ({time.time()-t0:.0f}s)")
    out.write_text(json.dumps(res), encoding="utf-8")


def worker(wid, nw):
    D = pipod.Data()
    tasks = task_list()
    load = [0.0] * nw
    mine = []
    for t in tasks:                       # Assign longest tasks first using greedy load balancing.
        k = int(np.argmin(load))
        load[k] += COST[t[1]]
        if k == wid:
            mine.append(t)
    log(f"worker {wid}: {len(mine)} tasks, load {load[wid]}")
    for s, mth in mine:
        try:
            run_task(D, s, mth)
        except Exception as ex:
            import traceback
            log(f"[{s}] {mth} FAILED: {ex!r}")
            traceback.print_exc()


def timing():
    """Measure model fitting time, per-case prediction time, and parameter count."""
    D = pipod.Data()
    tr, te = splits(D)["full"]
    out = {}
    for name in METHODS:
        t0 = time.time()
        m = make(name).fit(D, tr)
        tf = time.time() - t0
        for i in te[:2]:
            m.predict(D, i)                # Warm up prediction.
        t0 = time.time()
        rep = 5
        for _ in range(rep):
            for i in te:
                m.predict(D, i)
        tp = (time.time() - t0) / (rep * len(te))
        if hasattr(m, "n_params"):
            npar = m.n_params()
        elif name == "PI-POD":
            npar = int(sum(G["phi"].size + G["amp"].size + (G["G"].size if "G" in G else 0) for G in m.geo.values()))
        else:
            npar = int(sum(G["Phi"].size + G["mu"].size + (G["model"]._coeffs.size if name == "POD-RBF" else
                           sum(sum(w.size for w in n.W) for n in G["model"])) for G in m.geo.values()))
        out[name] = dict(fit_s=tf, pred_s=tp, n_params=npar)
        log(f"[timing] {name}: fit {tf:.1f}s, pred {1000*tp:.1f} ms/case, params {npar}")
        (RES / "timing.json").write_text(json.dumps(out, indent=1), encoding="utf-8")


if __name__ == "__main__":
    if sys.argv[1] == "run":
        worker(int(sys.argv[2]), int(sys.argv[3]))
    elif sys.argv[1] == "noise":
        for nm in sys.argv[2].split(","):
            run_noise(nm)
    elif sys.argv[1] == "timing":
        timing()
