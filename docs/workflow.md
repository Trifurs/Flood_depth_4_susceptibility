# Workers and outputs

## Execution

`--dry-run` shows the plan. `--preflight-only` checks imports and the input catalogue. `--prepare-only` stages inputs in the output tree. The launcher records the run configuration, source signatures, inputs and completed steps. Use a separate output directory if the source, configuration or inputs change. Avoid concurrent writers in the same directory.

```bash
python tools/run_all.py --groups full --output runs/full --prepare-only
python tools/run_all.py --groups full --output runs/full --resume
```

The model-family workers can use PyTorch MPS when available. Hardware, numerical libraries and package builds can affect the fitted values. Run [the tests](../tests) after changing a dependency.

## Predictor screening

The driver screens the candidate matrices before any model fits. It computes Spearman correlations and variance inflation factors for each grid without reading target labels. The search checks subsets in descending order of size. A valid subset must have absolute rank correlations below 0.80 and variance inflation factors below 10 on every grid. The script uses the diagonal of the inverse Pearson matrix for each subset. Equal-size alternatives are ordered by the priority list, the largest variance inflation factor and the field names. [retained.json](../experiments/europe/retained.json) specifies the expected feature order.

```bash
python scripts/screen_predictors.py --cache runs/full/next/cache --out runs/screen
python scripts/audit_screen.py --cache runs/full/next/cache --out runs/all_cells
```

The first command reads `X_candidates_<metres>.npy` or the unprojected `X_<metres>.npy` arrays. It writes correlation matrices, `correlated_pairs.csv`, `maximum_subsets.csv`, `predictor_vif.csv`, `keep.json` and summary files. The second command checks all eligible rows and needs about 8 GiB of temporary disk space for ranks. It requires the original candidate arrays. The modelling matrices in the staged cache contain only the selected columns.

## Output directories

| Relative path | Contents |
| --- | --- |
| `next/cache/` | Candidate arrays, projected predictors, labels and cached predictions |
| `next/models/` | Model weights and background sample indices |
| `next/results/screening/` | Screening decisions and diagnostics |
| `next/results/scores_<metres>.parquet` | Map scores and fractional selections in raster order |
| `next/results/primary/` | Score thresholds and event coverage |
| `next/results/benchmark/` | Model-family predictions and agreement summaries |
| `next/results/maps/` | GeoTIFFs requested with `--geotiff` |
| `next/qa/` | Readback checks and split diagnostics |
| `next/basins/` | Held-out catchment fits and contrasts |
| `next/hydraulic/replay/` | Hydraulic and terrain checks |
| `reanalysis/` | Recomputed point, event and regional summaries |

The main grid exports use three score bands followed by three selection bands and the eligible area fraction. The scores combine occurrence and frequency with either no depth weight, four depth classes or continuous depth. A fractional selection represents a tie at the area cut-off. For `full`, `points_500.tif` contains single-point and multi-patch scores and selections. `additional_500.tif` contains the binary, square-root and two-class scores, predicted conditional depth, a historical mask and the three corresponding selections.

## Standalone checks

Run the following commands after completing the required fit groups. Set `RUN` to the output tree. Use a separate destination for new checks.

```bash
RUN=runs/full
S=experiments/sensitivity_checks
python "$S/ensemble/pooled_area.py" . "$RUN" "$RUN/ensemble"
python "$S/models/hydraulic_tables.py" --cv "$RUN/next/hydraulic/replay/cv" --out "$RUN/cv_metrics" --seeds 17 43 71
```

For local severity checks, use the saved no-climate fits from the European and hydraulic workflow. The extraction step requires the staged hydraulic inputs.

```bash
L="$S/local_severity"
W="$RUN/ablation"
python "$L/from_ablations.py" "$RUN/next" --out "$W"
python "$L/extract_checks.py" "$RUN/next" --depth-no-climate "$W/depth_no_climate_high.npy" --zone-no-climate "$W/zone_no_climate.npz" --out "$W/contributions"
python "$L/summarize_checks.py" --input "$W/contributions" --out "$W/results"
```

The compact verification command writes `model_parameters.csv`, `background_ranges.csv`, `mask_effects.csv` and `local_depth.csv`. It checks each file against the supplied numerical reference and verifies the supporting summaries.
