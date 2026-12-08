![PI-POD: PEMFC temperature reconstruction, Python code, runnable datasets, and Windows application](assets/pi-pod-overview.png)

# PI-POD Temperature Reconstruction

PI-POD reconstructs in-plane temperature fields from operating conditions, current histories, and regional initial temperatures. Includes POD regression, MLP, DeepONet, and operator-inference models.

## Downloads

The [v1.0.0 release](https://github.com/yaliangpan/PI-POD/releases/tag/v1.0.0) provides the standalone Windows application, [Python source](https://github.com/yaliangpan/PI-POD/releases/download/v1.0.0/PI-POD-code.zip), and [dataset](https://github.com/yaliangpan/PI-POD/releases/download/v1.0.0/PI-POD-data.zip).

The Windows application runs on Windows 10/11 x64 with .NET Framework 4.6.2 or later and Microsoft Edge WebView2 Runtime. Download the executable and open it directly. Python and COMSOL are not required. Third-party notices are available in About.

## Quick start

Python 3.13; dependencies are listed in `requirements.txt`.

1. Extract `PI-POD-code.zip` into a folder.
2. Extract `PI-POD-data.zip` into the same folder so that `run.py` and `data/` are side by side.
3. Run:

```bash
python -m pip install -r requirements.txt
python run.py
```

The default command trains PI-POD on 202 cases and evaluates nine interpolation cases. Outputs in `results/example/`: `metrics.json`, `temperature.npz`, and `temperature_30s.csv`. The field files contain the first evaluated case.

## Commands

| Task | Command |
|---|---|
| Interpolation example | `python run.py` |
| PI-POD condition benchmark | `python run.py benchmark` |
| Six-model condition benchmark | `python run.py benchmark --methods PI-POD POD-RBF POD-ANN MLP DeepONet OpInf` |
| Temporal extrapolation | `python run.py extrapolate` |
| 900-second dynamic evaluation | `python run.py dynamic` |
| Component ablations and sensitivity | `python run.py ablation` |
| Baseline and coolant robustness | `python run.py robustness` |

Use `--data PATH` for a separate dataset location and `--output PATH` for results. Completed benchmark files are skipped; use a new output directory to rerun them. Full evaluations retrain the selected models and take longer than the example.

## Layout and inputs

`code/` contains model and evaluation code; `config/` contains regression hyperparameters. The separate dataset provides `data/short/dataset.npz` and `data/dynamic/`.

| Input | Format |
|---|---|
| Short-duration dataset | 215 cases: 202 training, 9 interpolation, 4 stress cases |
| `T` | Temperature [K], shape `[cases,31,15000]`; each field reshapes to `[150,100]` in x-major order |
| `cond` | `[voltage_V, RH_anode, RH_cathode, inlet_temperature_C]`; RH is a fraction |
| `I`, `T0r` | Current [A]; channel, manifold, and rib initial temperatures [degC] |
| Dynamic MAT files | `T_grid_C` in degC, shape `[100,150,901]`; `I_cell_A` in A; time and grid coordinates |
| `voltage.txt`, `coolant.csv` | Voltage [V] and inlet/outlet coolant temperatures [degC] with time in seconds |

Geometry codes: A = serpentine, B = parallel, E = wavy. Relative error is computed against temperature rise above the inlet, excluding the initial frame. No COMSOL installation or pretrained weights are required.
