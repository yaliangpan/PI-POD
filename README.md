![PI-POD Fuel Cell Temperature Explorer: see how heat spreads through a fuel cell](assets/fuel-cell-overview.png)

# PI-POD | Fuel Cell Temperature Explorer

Fuel cells produce electricity and also release heat. This project helps you see where a fuel cell gets warmer and how its temperature changes over time.

Open the Windows app, choose a load setting, and explore the estimated temperature across a fuel cell plate. You can rotate the 3D view, watch the temperature change, and export images or temperature data.

## Try the app

**[Download the Windows app](https://github.com/yaliangpan/PI-POD/releases/download/v1.0.0/PEMFC.exe)** and open `PEMFC.exe`. Choose a standard, high-load, or low-load setting to get started. You can then adjust the settings and compare three flow-channel designs.

No coding is needed. The app requires Windows 10/11 x64, .NET Framework 4.6.2 or later, and Microsoft Edge WebView2 Runtime. Python and COMSOL are not required. Third-party notices are available in About.

## Run the Python example

The Python code and sample data are also available if you want to run the temperature model yourself.

Python 3.13; dependencies are listed in `requirements.txt`.

1. Download and extract [PI-POD-code.zip](https://github.com/yaliangpan/PI-POD/releases/download/v1.0.0/PI-POD-code.zip) into a folder.
2. Download and extract [PI-POD-data.zip](https://github.com/yaliangpan/PI-POD/releases/download/v1.0.0/PI-POD-data.zip) into the same folder so that `run.py` and `data/` are side by side.
3. Run:

```bash
python -m pip install -r requirements.txt
python run.py
```

This runs a training and prediction example using the included data. Results are saved in `results/example/`, including temperature data and a file summarizing prediction errors.

<details>
<summary>Technical details: evaluation commands and data formats</summary>

## Evaluation commands

PI-POD estimates temperature fields from operating conditions, current histories, and regional initial temperatures. The code also includes POD regression, MLP, DeepONet, and operator-inference models.

The default example trains PI-POD on 202 cases and evaluates nine interpolation cases. Outputs: `metrics.json`, `temperature.npz`, and `temperature_30s.csv`. The field files contain the first evaluated case.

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

</details>
