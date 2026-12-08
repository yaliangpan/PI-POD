"""Command-line interface for PI-POD temperature reconstruction and evaluation."""
import argparse
import json
import os
from pathlib import Path
import runpy
import sys
import time

ROOT = Path(__file__).resolve().parent


def example(output, selected_case=None):
    """Fit PI-POD on the training split and evaluate interpolation cases."""
    import numpy as np
    import pipod

    data = pipod.Data()
    indices = np.flatnonzero(data.group == "test1_9")
    if selected_case:
        indices = indices[data.case_id[indices] == selected_case]
    if not len(indices):
        raise ValueError("No matching interpolation case was found.")
    print(f"Loaded {data.N} cases: {data.is_train.sum()} training, {len(indices)} evaluation.", flush=True)
    start = time.perf_counter()
    model = pipod.PIPOD().fit(data, np.flatnonzero(data.is_train))
    fit_seconds = time.perf_counter() - start
    records = []
    output.mkdir(parents=True, exist_ok=True)
    for n, i in enumerate(indices):
        start = time.perf_counter()
        field = model.predict(data, i)
        elapsed = time.perf_counter() - start
        metrics = pipod.metrics(field, data.T[i].astype(float), data.Tin[i])
        records.append({"case_id": str(data.case_id[i]), "geometry": str(data.geom[i]),
                        "relative_error_percent": metrics["rel"] * 100,
                        "rmse_K": metrics["rmse"], "max_absolute_error_K": metrics["maxabs"],
                        "prediction_seconds": elapsed})
        print(f"{data.case_id[i]}: relative error {metrics['rel'] * 100:.4f}%, RMSE {metrics['rmse']:.6f} K", flush=True)
        if n == 0:
            np.savez_compressed(output / "temperature.npz", temperature_K=field.reshape(31, 150, 100),
                                reference_temperature_K=data.T[i].reshape(31, 150, 100),
                                times_s=np.arange(31), x_m=data.x, y_m=data.y,
                                case_id=str(data.case_id[i]))
            x, y = np.meshgrid(data.x, data.y, indexing="ij")
            np.savetxt(output / "temperature_30s.csv",
                       np.column_stack([x.ravel(), y.ravel(), field[-1], field[-1] - 273.15]),
                       delimiter=",", header="x_m,y_m,temperature_K,temperature_C", comments="")
    report = {"training_cases": int(data.is_train.sum()), "test_cases": len(records),
              "fit_seconds": fit_seconds, "records": records}
    (output / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Results saved to {output}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", nargs="?", default="example",
                        choices=["example", "benchmark", "extrapolate", "dynamic", "ablation", "robustness"])
    parser.add_argument("--methods", nargs="+", default=["PI-POD"],
                        choices=["PI-POD", "POD-RBF", "POD-ANN", "MLP", "DeepONet", "OpInf"],
                        help="Methods used by the benchmark task (default: PI-POD).")
    parser.add_argument("--case", help="Case identifier for a single interpolation example.")
    parser.add_argument("--data", type=Path, default=ROOT / "data", help="Directory containing the dataset.")
    parser.add_argument("--output", type=Path, default=ROOT / "results", help="Output directory.")
    args = parser.parse_args()
    sys.dont_write_bytecode = True
    for key in ["OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"]:
        os.environ[key] = "1"
    data_root = args.data.resolve()
    if not (data_root / "short/dataset.npz").is_file():
        parser.error("Dataset not found. Extract PI-POD-data.zip here, or use --data PATH.")
    os.environ["PIPOD_DATA_ROOT"] = str(data_root)
    os.environ["PIPOD_CACHE_DIR"] = str(data_root / "short")
    results = args.output.resolve()
    calculation = results / "evaluation"
    calculation.mkdir(parents=True, exist_ok=True)
    (calculation / "fields").mkdir(exist_ok=True)
    os.environ["PIPOD_RESULTS_DIR"] = str(calculation)
    os.environ["PIPOD_BASELINE_DIR"] = str(results / "benchmark")
    sys.path[:0] = [str(ROOT / "code"), str(ROOT / "code/evaluation")]
    if args.task == "example":
        example(results / "example", args.case)
    elif args.task == "benchmark":
        import eval_v3
        import pipod
        data = pipod.Data()
        for split in eval_v3.SPLITS:
            for method in args.methods:
                print(f"Evaluating {split} / {method}", flush=True)
                eval_v3.run_task(data, split, method)
    elif args.task == "extrapolate":
        import run_eval
        run_eval.run_temporal()
    else:
        script = {"dynamic": "eval_900_dynamic.py", "ablation": "ablation.py",
                  "robustness": "robustness.py"}[args.task]
        runpy.run_path(str(ROOT / "code/evaluation" / script), run_name="__main__")


if __name__ == "__main__":
    main()
