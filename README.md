# Flood susceptibility modelling

Python tools for preparing flood observations, screening raster predictors, fitting susceptibility models and comparing predictions across grid sizes and catchments. The main entry point is [tools/run_all.py](tools/run_all.py).

## Installation

Use Python 3.11. Run commands from the repository root with assertions enabled.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-full.txt
```

For XGBoost and raster processing only, use `requirements.txt`. For replay from saved numerical inputs, use `requirements-replay.txt`. The terrain overlap check also requires a C++17 compiler.

## Inspect the execution plan

```bash
python tools/run_all.py --groups main --output runs/main --dry-run
python tools/run_all.py --help
```

A dry run prints the worker commands without opening data. [Input layout](docs/inputs.md) describes the external files and configuration keys.

## Fit models

```bash
python tools/run_all.py --groups main --data-base data/05_experiments --output runs/main --geotiff
python tools/run_all.py --groups full basins hydraulic hydraulic-fit terrain --data-base data/05_experiments --output runs/full --geotiff
```

Each command uses a new output directory. Start with `--preflight-only` to validate dependencies and archive contents. Add `--resume` to an interrupted command with the same options.

| Group | Operation |
| --- | --- |
| `labels` | Aggregate events, rebuild labels and construct point samples |
| `main` | Screen predictors and fit occurrence, frequency and conditional depth models |
| `full` | Run `main` plus alternative sampling, model families, exposure, climate and sensitivity checks |
| `basins` | Refit on spatial holdouts and evaluate predictions by catchment |
| `hydraulic` | Fit the main models and evaluate them against hydraulic grids |
| `hydraulic-fit` | Fit area and volume regressions in spatial folds |
| `terrain` | Check drainage heights, spatial aggregation and polygon overlap |
| `replay` | Recompute metrics from saved numerical inputs in a separate run |

## Replay metrics

```bash
python tools/run_all.py --groups replay --replay-data data/derived_data.zip --output runs/replay
python experiments/sensitivity_checks/verify.py --input data/derived_data.zip --out runs/verify
```

The first command writes location, event and basin summaries to `runs/replay/reanalysis/`. The second verifies sampling ranges, model settings, mask effects and local depth contrasts. Both accept a ZIP or an extracted folder. See [worker and output reference](docs/workflow.md) for file names and additional commands.

## Tests

```bash
python scripts/check_source.py
python -m unittest discover -s tests -v
```

The tests use temporary data. Keep input archives, fitted models, local paths and generated results outside version control.
