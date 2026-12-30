# Quick start

From the repository root, enter `cd CSTGF`. Run the following commands in that directory.

## Create an environment

Use 64-bit Python 3.10.16. A CPU is sufficient.

**Windows PowerShell**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

If activation is blocked, use `.\.venv\Scripts\python.exe` in place of `python` below.

**Linux or macOS**

```sh
python3.10 -m venv .venv
source .venv/bin/activate
```

## Try the example

```bash
python run_sagin.py --check
python -m pip install -r requirements/basic.txt
python run_sagin.py
```

The check prints `Checksums verified` and writes no files. The example uses graph seed 200000 and observation seed 230000. It should print 47.099 mm for the graph predictor and 86.703 mm for the temporal predictor.

To replay the archived clocks with the same dependencies, run `python run_sagin.py clocks`.

## Train and run

```bash
python -m pip install -r requirements.txt
python run_sagin.py full
```

The full run includes training. It reads local data and writes to `results/`. Repeating a task replaces its outputs. Use `python run_sagin.py --list` to see the [individual tasks](README.md).
