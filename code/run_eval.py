"""Evaluate operating-condition and temporal extrapolation.

Commands: cv, conditions, temporal, and uniform-start."""
import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
import json, sys, time
import numpy as np
from pathlib import Path

import pipod

HERE = Path(__file__).resolve().parent
from paths import RESULTS_DIR, CONFIG_DIR
RES = RESULTS_DIR
RES.mkdir(exist_ok=True)
RBF_GRID = [dict(kernel=k, smoothing=s, epsilon=1.0) for k in ("thin_plate_spline", "multiquadric", "linear")
            for s in (1e-6, 1e-3, 1e-1)]
ANN_GRID = [dict(h=h, wd=w) for h in (32, 64) for w in (1e-5, 1e-3)]


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def make(name, hp=None, tc=30):
    hp = hp or {}
    if name == "PI-POD":
        return pipod.PIPOD()
    if name == "POD-RBF":
        return pipod.PODRegression("rbf", **hp)
    if name == "POD-ANN":
        return pipod.PODRegression("ann", n_ens=5, epochs=3000, **hp)
    raise ValueError(name)


def load_hp():
    f = CONFIG_DIR / "hyperparameters.json"
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else {"POD-RBF": {}, "POD-ANN": {"h": 32}}


# ------------------------------------------------------------------ Hyperparameter cross-validation
def cv():
    D = pipod.Data()
    tr = np.where(D.is_train)[0]
    rng = np.random.default_rng(0)
    folds = np.array_split(rng.permutation(tr), 5)
    out = {}
    for name, grid in (("POD-RBF", RBF_GRID), ("POD-ANN", ANN_GRID)):
        scores = []
        for hp in grid:
            es = []
            for f in folds:
                trf = np.setdiff1d(tr, f)
                m = make(name, hp)
                if name == "POD-ANN":
                    m.n_ens = 1
                m.fit(D, trf)
                for i in f:
                    r = pipod.metrics(m.predict(D, i), D.T[i].astype(float), D.Tin[i])
                    es.append((r["rmse"], r["rel"]))
            es = np.array(es)
            sc = float(es[:, 0].mean())          # Select hyperparameters by RMSE to avoid overweighting small temperature rises.
            scores.append(dict(hp=hp, score=sc, rel_median=float(np.median(es[:, 1]))))
            log(name, hp, f"cv RMSE {sc:.4f} K  rel median {100*np.median(es[:, 1]):.2f}%")
        best = min(scores, key=lambda s: s["score"])
        out[name] = best["hp"]
        out[name + "_cv"] = scores
    (RES / "hyperparameters.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    log("saved", out["POD-RBF"], out["POD-ANN"])


# ------------------------------------------------------------------ Condition splits
def splits(D):
    V, RHc, Tin = D.cond[:, 0], D.cond[:, 2], D.cond[:, 3]
    tr, base = D.is_train, D.is_base
    # Hold out cases with both regions at 25 degC; retain single-region offsets for identifiability.
    # The joint (-40, -40) K offset lies outside the training initial-offset convex hull.
    cold25 = D.is_ext & (D.T0r[:, 0] < 26) & (D.T0r[:, 1] < 26)
    S = {
        "interp": (tr, D.group == "test1_9"),
        "V_low": (tr & ~(V < 0.705), base & (V < 0.705)),
        "V_high": (tr & ~(V > 0.895), tr & (V > 0.895)),
        "Tin_high": (tr & ~(base & (Tin > 69)), base & (Tin > 69)),
        "Tin_low": (tr & ~(base & (Tin < 61)), base & (Tin < 61)),
        "RH_high": (tr & ~(base & (RHc > 0.69)), base & (RHc > 0.69)),
        "RH_low": (tr & ~(RHc < 0.31), tr & (RHc < 0.31)),
        "IC_cold": (tr & ~cold25, cold25),
        "stress": (tr, D.group == "test2_stress_6"),
    }
    return {k: (np.where(a)[0], np.where(b)[0]) for k, (a, b) in S.items()}


def run_uniform_start():
    """Fit regression baselines on uniform-start cases and evaluate uniform-start test cases."""
    D = pipod.Data()
    hp = load_hp()
    out = {}
    for sname, (tr, te) in splits(D).items():
        if sname not in ("interp", "V_low", "Tin_high", "Tin_low", "RH_high"):
            continue
        trb = tr[D.is_base[tr]]
        out[sname] = {}
        for name in ("POD-RBF", "POD-ANN"):
            m = make(name, hp.get(name)).fit(D, trb)
            rec = []
            for i in te:
                r = pipod.metrics(m.predict(D, i), D.T[i].astype(float), D.Tin[i])
                r.update(case=D.case_id[i], geom=D.geom[i])
                rec.append(r)
            out[sname][name] = rec
            log(f"[uniform-start] {sname:8s} {name:8s} uniform-start mean relative error {100*np.mean([r['rel'] for r in rec]):.2f}% "
                f"rmse {np.mean([r['rmse'] for r in rec]):.3f} K")
        (RES / "uniform_start.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")


def run_conditions(only=None, tag="all"):
    D = pipod.Data()
    hp = load_hp()
    out = {}
    keep = {}
    for sname, (tr, te) in splits(D).items():
        if only and sname not in only:
            continue
        out[sname] = {}
        for name in ("PI-POD", "POD-RBF", "POD-ANN"):
            t0 = time.time()
            m = make(name, hp.get(name)).fit(D, tr)
            rec, preds = [], {}
            for i in te:
                if D.geom[i] not in m.geo:
                    continue
                P = m.predict(D, i)
                r = pipod.metrics(P, D.T[i].astype(float), D.Tin[i])
                r.update(case=D.case_id[i], geom=D.geom[i])
                rec.append(r)
                preds[i] = P.astype(np.float32)
            out[sname][name] = rec
            rel = np.array([r["rel"] for r in rec])
            log(f"[condition] {sname:8s} {name:8s} n={len(rec):3d} rel mean {100*rel.mean():7.2f}% median {100*np.median(rel):7.2f}% "
                f"rmse {np.mean([r['rmse'] for r in rec]):.3f} K  ({time.time()-t0:.0f}s)")
            # Save one median-error case per geometry and the largest-error case.
            if name == "PI-POD":
                sel = []
                for g in pipod.GEOMS:
                    gi = [k for k, r in enumerate(rec) if r["geom"] == g]
                    if gi:
                        med = sorted(gi, key=lambda k: rec[k]["rel"])[len(gi) // 2]
                        sel.append(med)
                sel.append(int(np.argmax(rel)))
                keep[sname] = sorted(set(int(te[[D.geom[i] in m.geo for i in te]][k]) for k in sel))
            for i in keep[sname]:
                if i in preds:
                    np.save(RES / "fields" / f"condition_{sname}_{name}_{i}.npy", preds[i])
        (RES / f"conditions_{tag}.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    (RES / f"selected_cases_{tag}.json").write_text(json.dumps(keep), encoding="utf-8")


# ------------------------------------------------------------------ Time extrapolation
def run_temporal():
    D = pipod.Data()
    hp = load_hp()
    tr = np.where(D.is_train)[0]
    te = np.where(np.isin(D.group, ["test1_9", "test2_stress_6"]))[0]
    out = {"ref": {}}
    # Reference model trained through 30 s and evaluated over matching time intervals.
    for name in ("PI-POD", "POD-RBF", "POD-ANN"):
        m = make(name, hp.get(name)).fit(D, tr)
        rec = []
        for i in te:
            P = m.predict(D, i)
            Tt = D.T[i].astype(float)
            r = dict(case=D.case_id[i], group=D.group[i])
            for tc in (10, 15, 20):
                rr = pipod.metrics(P, Tt, D.Tin[i], n_from=tc + 1)
                r[f"rel_out_{tc}"], r[f"rmse_out_{tc}"] = rr["rel"], rr["rmse"]
            r["rmse_t"] = np.sqrt(((P - Tt) ** 2).mean(1)).tolist()
            rec.append(r)
        out["ref"][name] = rec
        log(f"[temporal] ref {name}: " + "  ".join(f"t>{tc}: {100*np.mean([r[f'rel_out_{tc}'] for r in rec]):.2f}%" for tc in (10, 15, 20)))
    for tc in (10, 15, 20):
        out[str(tc)] = {}
        for name in ("PI-POD", "POD-RBF", "POD-ANN"):
            t0 = time.time()
            m = make(name, hp.get(name)).fit(D, tr, tc=tc)
            rec = []
            for i in np.r_[tr, te]:
                P = m.predict(D, i)
                Tt = D.T[i].astype(float)
                r_in = pipod.metrics(P[:tc + 1], Tt[:tc + 1], D.Tin[i])
                r_out = pipod.metrics(P, Tt, D.Tin[i], n_from=tc + 1)
                e_t = np.sqrt(((P - Tt) ** 2).mean(1))                       # Framewise RMSE
                rel_t = np.linalg.norm(P - Tt, axis=1) / np.maximum(np.linalg.norm(Tt - D.Tin[i], axis=1), 1e-12)
                rec.append(dict(case=D.case_id[i], geom=D.geom[i], group=D.group[i],
                                rel_in=r_in["rel"], rel_out=r_out["rel"], rmse_out=r_out["rmse"],
                                max_out=r_out["maxabs"], rmse_t=e_t.tolist(), rel_t=rel_t.tolist()))
                if D.group[i] != "train/base_100" and D.group[i] != "train/ic_extension_102":
                    np.save(RES / "fields" / f"temporal_{tc}_{name}_{i}.npy", P.astype(np.float32))
            out[str(tc)][name] = rec
            for grp, nm in (("train", "training cases"), ("test", "test cases")):
                rr = [r for r in rec if (r["group"].startswith("train")) == (grp == "train")]
                log(f"[temporal] tc={tc} {name:8s} {nm}: training interval {100*np.mean([r['rel_in'] for r in rr]):.2f}%  "
                    f"extrapolation interval {100*np.mean([r['rel_out'] for r in rr]):.2f}% (median {100*np.median([r['rel_out'] for r in rr]):.2f}%) "
                    f"rmse {np.mean([r['rmse_out'] for r in rr]):.3f} K ({time.time()-t0:.0f}s)")
        (RES / "temporal_extrapolation.json").write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    (RES / "fields").mkdir(exist_ok=True)
    if sys.argv[1] == "conditions" and len(sys.argv) > 2:
        run_conditions(sys.argv[2].split(","), sys.argv[3])
    else:
        {"cv": cv, "conditions": run_conditions, "temporal": run_temporal, "uniform-start": run_uniform_start}[sys.argv[1]]()
