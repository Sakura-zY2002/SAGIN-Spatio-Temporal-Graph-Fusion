# Running CSTGF

Run these commands from the directory containing `run_sagin.py`. See [Quick start](QUICK_START.md) for installation and [Data sources](DATA.md) for the input files.

| Command | Task | Where to look |
| --- | --- | --- |
| `python run_sagin.py` | Fit the linear predictors and track one trajectory | Terminal |
| `python run_sagin.py clocks` | Replay clock records and publication dates | `results/clock_windows.json` |
| `python run_sagin.py synthetic` | Run the controlled experiments on three test sets | `results/comparisons.csv` |
| `python train_sagin.py` | Train five pairs of temporal and graph predictors | `results/transfer_fits.npz` |
| `python run_sagin.py full` | Run all three sets, clock replay, transfer tests and GPS replay | `results/` |

The example and clock replay use [basic dependencies](requirements/basic.txt). The remaining commands use [the full environment](requirements.txt). Training starts from the included inputs.

After a full run, open `results/comparisons.json`. The graph predictor's mean error for smooth motion on set 3 is 43.04 mm under `repeat.smooth.Gpost`. The six-station GPS replay gives 5.787 m under `calibrated.rms_m.joint` in `results/gps_summary.json`.
