# SAGIN-Spatio-Temporal-Graph-Fusion

Python implementation of **Certified Spatio-Temporal Graph Fusion for Space–Air–Ground IoT**.

CSTGF limits how far a receiver moves toward a prediction when clock and position errors are bounded.

## Run one trajectory

This example runs without a separate data download. Use 64-bit Python 3.10.16 on a CPU. From the repository root, run

```bash
python -m pip install -r CSTGF/requirements/basic.txt
python CSTGF/run_sagin.py
```

The example fits two linear predictors and tracks the same 24 nodes for 120 updates. For the first smooth trajectory in set 1, the RMS errors over the final 40 updates should be

```text
Graph RMS error     47.099 mm
Temporal RMS error  86.703 mm
```

These are scores for one trajectory. The example prints them without saving any files.

## Download the data

Download the [data folder from Baidu Netdisk](https://pan.baidu.com/s/1ndNlBxUqkR7GnJECJdVDsw?pwd=2026) (access code `2026`) before running `--check`, the clock replay or the full experiments.

Place the folder at `CSTGF/data/` and keep the `.gz` files compressed. Verify the [inputs](CSTGF/DATA.md) from the repository root.

```bash
python CSTGF/run_sagin.py --check
```

The command prints `Checksums verified` on success.

## Run the experiments

The full run trains the models and saves the simulation, transfer and replay results under `CSTGF/results/`.

```bash
python -m pip install -r CSTGF/requirements.txt
python CSTGF/run_sagin.py full
```

[Quick start](CSTGF/QUICK_START.md) | [Commands and outputs](CSTGF/README.md)
