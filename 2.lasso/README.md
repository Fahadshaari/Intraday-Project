# Person 2 Lasso — Runnable Package

This folder contains the code, data, notebook, cache, and verified outputs required to reproduce the complete Person 2 Lasso experiment on macOS, Linux, or Google Colab.

## Package Contents

- `run_person2.py`: Recommended entry point. It automatically uses paths relative to this folder.
- `run_person2_lasso.py`: Core experiment code for the individual, ordinary pooled, and asset-normalized pooled Lasso pipelines.
- `intraday_prep_v3.py`: Data cleaning, feature engineering, target construction, and time-split logic.
- `data/intraday.zip`: Raw trade, bid, and ask data for 17 assets.
- `results_verified/`: Previously verified results used in the report. These files are not overwritten by a new run.
- `results_reproduced/`: Output directory for newly reproduced results.
- `cache/`: Stores the cleaned Feather panel created during the first run so that later runs can reuse it.
- `Person2_Lasso_Feature_Selection.ipynb`: Notebook version of the analysis.

## Recommended Setup and Execution

Open Terminal and move to this folder:

```bash
cd "/Users/yanlinlv/Documents/Codex/2026-12-11/zh/outputs/Person2_Lasso_Runnable_Package"
```

Creating a dedicated Python environment is recommended:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

This Mac also has an Anaconda Python installation containing the required dependencies. To use it directly without creating a new environment, run:

```bash
/opt/anaconda3/bin/python3 run_person2.py --check
/opt/anaconda3/bin/python3 run_person2.py
```

Alternatively, double-click `run.command`. It looks for Python in the following order:

1. `.venv/bin/python` in the current folder
2. `/opt/anaconda3/bin/python3`
3. The system `python3`

This prevents the script from accidentally using the Xcode Python installation, which may not include `scikit-learn` or `pyarrow`.

Before running the full experiment, verify that the environment, code, and data are available:

```bash
python run_person2.py --check
```

Run the complete experiment with:

```bash
python run_person2.py
```

New results will be written to:

```text
results_reproduced/
```

The results originally used in the report remain unchanged in:

```text
results_verified/
```

## Runtime and Cache

The full experiment covers three Lasso pipelines, two feature sets, three prediction horizons, and expanding-window alpha tuning from March through June. Depending on the machine, a complete run usually takes approximately 15–30 minutes.

During the first run, the program creates a cleaned panel of approximately 330 MB in `cache/`. Later runs load this cached panel and therefore do not need to clean the raw CSV files again.

To force the program to rebuild the data directly from the raw ZIP file without using the cache, run:

```bash
python run_person2.py --no-cache
```

## Running the Core Script Directly

To specify the data, preprocessing script, output directory, and cache paths manually, run:

```bash
python run_person2_lasso.py \
  --zip data/intraday.zip \
  --prep intraday_prep_v3.py \
  --outdir results_reproduced \
  --cache cache/person2_panel.feather
```

## Opening the Notebook

```bash
jupyter lab Person2_Lasso_Feature_Selection.ipynb
```

The notebook explains the complete methodology and displays the results. The command-line entry point is recommended when the goal is to reproduce all CSV and JSON outputs reliably.

## Main Output Files

- `test_metrics.csv`: Overall performance of the three pipelines at all three prediction horizons.
- `per_asset_metrics.csv`: Performance results for each asset.
- `ablation_summary.csv`: Comparison between the trade-only and trade-plus-quote feature sets.
- `sparsity.csv`: Numbers and proportions of zero and nonzero coefficients.
- `coefficients.csv`: Complete set of estimated Lasso coefficients.
- `cv_results.csv`: Validation results from alpha tuning.
- `summary.json`: Summary of the main experimental results.
- `run_metadata.json`: Configuration and execution metadata for the run.
- `time_of_day_metrics.csv`: Results for the market open, midday, and market close. This diagnostic output is produced by the notebook and is included in `results_verified/`.
- `market_regime_metrics.csv`: Results for low-, medium-, and high-volatility market regimes. This diagnostic output is produced by the notebook and is included in `results_verified/`.
