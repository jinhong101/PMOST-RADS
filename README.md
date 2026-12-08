# PMOST-RADS reproducibility code

PMOST-RADS combines a parameterized Monin–Obukhov similarity theory (MOST)
baseline, residual and direct LightGBM estimates, and sample-level screening
learned from site-held-out sensible heat flux errors. The operational fusion
uses residual/direct weights of 0.35/0.65. The screening model estimates the
conditional 0.80 quantile of absolute error. Scores are transformed by empirical
CDFs within eight predicted flux bins. The 0.85 screening working point is
separate from the quantile regression objective.

## Repository layout

- `reproduce.py`: command-line runner with separate input and output roots.
- `src/`: archived QC0 analysis and its supporting implementations.
- `src/wave2/`: physical sensitivity, predictor ablation, energy closure,
  conformal interval and pooled-ECDF analyses.
- `config/experiment_manifest.json`: study sites, fold membership, feature
  order, model settings, seeds and archived software versions.
- `smoke_test.py`: synthetic check of the actual QC0 fitting and screening
  functions, including strictly site-held-out risk targets.

Some supporting modules retain names from earlier development experiments
because the QC0 analysis imports functions from them. Use the runner for
the archived study sequence.

## Installation and smoke test

Use CPython **3.11.9**. Create an isolated environment, activate it, and run:

```sh
python -m venv .venv
# Windows PowerShell: .venv/Scripts/Activate.ps1
# Linux/macOS: source .venv/bin/activate
python -m pip install -r requirements.txt
python -B smoke_test.py
```

The last line should print a JSON object with `"status": "PASS"`. Synthetic
data exercise dual-path fitting, quantile regression, within-bin ECDFs, the
fixed working point and matched random retention. Tree counts are reduced for
this test. Its RMSE values are synthetic diagnostics.

## Obtain and stage the study inputs

Acquire the source products separately under their providers' terms. Use the
native 30- or 60-minute records and version identifiers listed in the paper.
The public identifiers are:

| Site | Source identifier |
|---|---|
| DE-Geb | https://doi.org/10.18140/FLX/1440146 |
| DE-Kli | https://doi.org/10.18140/FLX/1440149 |
| US-CRT | https://doi.org/10.18140/FLX/1440117 |
| US-Ne1 | https://doi.org/10.18140/FLX/1440084 |
| US-Ne2 | https://doi.org/10.18140/FLX/1440085 |
| US-Ne3 | https://doi.org/10.18140/FLX/1440086 |
| DE-RuS | https://hdl.handle.net/11676/AQkeUlosB336FxC7gNA6_F0I |
| FR-Aur | https://hdl.handle.net/11676/R0Wn1kGceDx6Zq8pJq_typhu |
| FR-EM2 | https://hdl.handle.net/11676/KwxVZfaDJciix2NLnsC3Bxzc |

Satellite products are MOD11A2.061, MOD13Q1.061, HLSL30.002 and
HLSL30_VI.002 from NASA Earthdata/AppEEARS. Obtain the corresponding
BADM/BIF and archive metadata. Use the site heights and matching rules in the
supplement. Preserve timestamps and quality flags when staging inputs.

The full analysis starts from the **prepared study input tables plus raw
quality-flag records**, because the original data acquisition and satellite
export workflow is upstream of this package. Stage the following under
`--data-dir` using the paths expected by the archived readers:

| Relative directory | Inputs |
|---|---|
| `02_raw_downloads/CRO/<site>/` | Extracted source FULLSET HH or HR CSVs |
| `ICOS/<site>/` | Extracted corresponding ICOS archive in its product directory |
| `23_cro6_zero_ec_dataset/` | `pmost_predictions_cro6_v2_features.csv` and legacy solver config if running individual upstream programs |
| `89_cro6_modis_thermal_vegetation_state/` | `simstrong_with_modis_thermal_vegetation_features.csv` |
| `108_external_icos_modis_state/` | `external_icos_mod11a2_point_timeseries.csv` and `external_icos_mod13q1_point_timeseries.csv` |
| `103_icos_de_rus_external_validation/` | `de_rus_external_validation_predictions.csv` |
| `104_icos_four_site_external_validation/` | `fr_aur_external_predictions.csv` |
| `105_fr_em2_archive_height_experiments/` | `fr_em2_archive_dynamic_asof_predictions.csv` |
| `122_external_highres_state_features/` | `train_cro6_highres_state_features_daily.csv` and `external_icos_highres_state_features_daily.csv` |
| `energy_closure/` | For Wave 2, one raw-source CSV per site under the name `<site>.csv`, with timestamps and H/LE/QC/energy columns as listed in `src/wave2/energy_closure.py` |

The table schemas and operations are specified by the archived readers in
`src/`. Downloading provider archives alone does not create these prepared
tables. If you do not have compatible prepared tables, request access
instructions from the corresponding author subject to provider terms. The
software licence applies to the code. The original datasets remain under
their own terms.

## Reproduce from staged inputs

Choose a fresh output directory outside the input root:

```sh
python -B reproduce.py core --data-dir /path/to/staged-inputs --output-dir /path/to/new-results
python -B reproduce.py wave2 --data-dir /path/to/staged-inputs --output-dir /path/to/new-results
```

Use `all` to execute both in sequence. Wave 2 consumes intermediates generated
by `core`. Trusted local checkpoints are produced only during analysis. Use a
fresh results directory when changing inputs and never introduce third-party
pickle files. The optional `baseline` stage runs the CRO baseline solver from
its site-list, BADM metadata and raw inputs. Use the result filenames below
to check the study estimates. Figure styling may differ from the typeset paper.

| Study target | Reported value | Output under the QC0 results directory |
|---|---:|---|
| CRO-6 site-mean RMSE, inner-loop weight selection | 28.70 W m⁻² | `165_strict_ablation_nested_weights/nested_weight_outer_results.csv` |
| CRO-6 site-mean RMSE, fixed fusion | 28.64 W m⁻² | `h_path_ablation_and_sensitivity_metrics.csv` |
| ICOS site-mean RMSE, before screening | 38.13 W m⁻² | `qc0_external_q85_metrics.csv` |
| ICOS site-mean RMSE, fixed screening | 34.14 W m⁻² | `qc0_external_random_retention_summary.csv` |
| ICOS site-mean RMSE, matched random retention | 37.67 W m⁻² | `qc0_external_random_retention_summary.csv` |
| ICOS site-level retention at the fixed working point | 64.44–89.39% | `qc0_external_q85_metrics.csv` |

The synthetic run was verified in a fresh environment. The packaged input
assembly and QC0 filter were also checked against locally staged study inputs.
They returned 304,477 CRO-6 and 170,188 ICOS records and 128 input features.
The table lists archived manuscript targets. A full fresh fit and the Wave 2
outputs were not rerun for this release check.

## Licence

MIT for the code. See `LICENSE`.
