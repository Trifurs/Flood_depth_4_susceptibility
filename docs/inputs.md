# Inputs and configuration

Copy [configs/local.example.json](../configs/local.example.json) to `local/settings.json` to set local defaults. Select a different file with `--config`. Command-line options override environment variables, which override the configuration file and built-in defaults. Paths in the configuration and environment resolve from the repository root. Command-line paths resolve from the current directory.

| Option | JSON key | Environment variable | Purpose |
| --- | --- | --- | --- |
| `--data-base` | `data_base` | `FLOOD_DATA_BASE` | Processed input archives |
| `--project` | `project` | `FLOOD_PROJECT` | Original project for event reconstruction |
| `--replay-data` | `replay_data` | `FLOOD_REPLAY_DATA` | Saved numerical inputs for replay |
| `--output` | `output` | `FLOOD_OUTPUT` | Dedicated work directory |
| `--threads` | `threads` | `FLOOD_THREADS` | Thread count for the main and basin fits, from 1 to 8 |

## Processed archives

The launcher resolves the numbered file prefixes below. The text following the underscore can vary. Each pattern must match one ZIP. Preserve the directory structure inside the archives. Paths are relative to `--data-base`.

| File pattern | Contents | Used by |
| --- | --- | --- |
| `01_*.zip` | Grid identifiers, training and evaluation samples, event labels | All refits and label reconstruction |
| `02_*.zip` | Aligned environmental predictor matrices | All refits |
| `03_*.zip` | Alternative climate inputs | `main`, `full`, `hydraulic` |
| `07_*/04_*.zip` | Hydraulic and terrain inputs | `terrain`, `hydraulic`, `hydraulic-fit` |
| `08_*/01_*.zip` | Basin partitions and masks | `basins` |

The loader in [tools/data.py](../tools/data.py) defines the required members. The launcher stages numerical inputs and copies workers from the current source tree. Use the original column order defined in [scripts/screen_predictors.py](../scripts/screen_predictors.py) for each candidate matrix. The project uses fixed row identifiers, a common equal-area grid in EPSG:3035 and fixed event partitions. Arbitrary GeoTIFF folders require preprocessing.

For `labels`, provide the event and point tables under `--project`. The `--raw-depth` option starts from native depth rasters. [project_paths.py](../experiments/preprocessing/project_paths.py) lists the source file patterns. The processed grid definitions are still required.

Optional `--worldclim DIR` reads `wc2.1_30s_bio_{1,4,12,15}.tif`. Optional `--ghsl DIR` reads `tiles.csv` and matching `POP_<tile>.tif` and `BUILT_<tile>.tif` files for exposure calculations.

## Compact inputs

Replay reads a ZIP or a directory with the numerical files at its root or under one enclosing folder. It reads only named inputs and runs the local workers.

- `susceptibility_500m/` contains score contributions, thresholds and event amounts.
- `matched/` contains paired predictions, local amounts and selection thresholds.
- `basin_severity/` contains flooded areas, volumes and reference contrasts.
- `models/`, `sensitivity/`, `local_severity/` and `verification/` supply additional validation inputs for [verify.py](../experiments/sensitivity_checks/verify.py).

The exact input lists are `INPUTS` in [tools/data.py](../tools/data.py) and `REQUIRED` in [verify.py](../experiments/sensitivity_checks/verify.py). Replay does not fit models or require the full raster archives.
