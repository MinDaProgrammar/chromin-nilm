# Chromin oven power model (NILM, Layer 1)

Private working repository for my KE@Work project at Chromin. The goal is to estimate how much power each oven uses from its temperature, so the start advisor can check planned oven starts against the 574 kW limit.

**This repository holds code only.** Meter data, exports, contracts, specifications and all notebook outputs stay on my laptop and are excluded by `.gitignore`. Notebook outputs are removed automatically when committing (see `tools/strip_outputs.py`).

## Order to run

1. **Cleaning pipeline** (writes to `clean_data/`)
   `process_oven.py`, `process_vacumn.py`, `process_hemo.py`, `process_site_energy.py`, then `build_reconciliation_dataset.py` and `detect_anomalies.py`
2. `NILM_LinearRegression.ipynb` is Step 0, loading the data and building the target (site power minus HEMO)
3. `NILM_Steps_1-9.ipynb` is the main model (state rule, ramp and hold features, bounded least squares, week by week cross validation, safety margin)
4. `NILM_clustering_experiment.ipynb` compares the state rule with k means, GMM and HMM
5. `NILM_investigations.ipynb` looks at where the remaining errors come from (soak feature, pre heater 248 with oven 13, shift end). Saves figures and tables to `investigations/`
6. `plasma_cleaning.ipynb` and `plazma_calculation.py` handle the plasma furnace logs (on hold until the EMS data arrives)

`eda_viewer.py` is a Streamlit app for looking at any moment in the data. Run it with `streamlit run eda_viewer.py`.

## Files needed locally but not in git

`clean_data/` (output of the pipeline), `raw_data/`, `Censo/`, `Plazma Furnace/` and `furnace_ratings.csv` (sticker ratings per oven).

## Other folders

`scratch/` has one off check scripts from the data cleaning. `docs_notion/` has the anomaly documentation written for Notion. `tools/` has the git filter that strips notebook outputs.

## Setup after cloning

The output stripping filter has to be switched on once per clone:

```
git config filter.stripoutput.clean "python3 tools/strip_outputs.py"
git config filter.stripoutput.smudge cat
git config filter.stripoutput.required true
```
