# Section 4 · Pooled XGBoost regression

Run commands inside this directory. The included tables and predictions are from the original fits. The notebook displays results without retraining.

## Report figures

Run `python -m pip install numpy pandas "matplotlib>=3.5"` and then `python p4_report_figures.py`. The three plots use only the CSVs in p4_outputs/tables. They are written to p4_outputs/report_figures.

| Combined report | Standalone section | Output | Source CSV |
|---|---|---|---|
| Figure 1 | 4.2 | fig1_importance_h15.png | importance_by_group |
| Figure 2 | 4.1 | fig2_loao_h15.png | loao_by_asset |
| Supplement | 4.3 | supplement_rmse_h15.png | test_by_time_of_day and test_by_regime |

The exact embedded copies from the combined report are in p4_outputs/report_embedded. The document resized the plots. Additional diagnostic plots in p4_outputs/figures use independent numbering.

Table 6 uses summary_cv_test.csv. Table 7 uses the test rows for cross-asset feature removal in ablation.csv. The fixed-depth individual_ref comparison is separate from the independently tuned individual models in Section 3. The normalized transfer model uses pre-July history without stock indicators.

## Full reproduction

Place the separately supplied intraday.zip beside the scripts. Run with Python 3.10 or newer.

```sh
python -m pip install -r requirements.txt
python p4_pooled_xgb.py --zip intraday.zip
python p4_report.py
python p4_depth_check.py intraday.zip
python p4_depth2_test.py intraday.zip
python p4_checks.py intraday.zip
```

The training script caches fits locally. Full reproduction recreates the omitted cache, individual reference and ablation predictions. The archive includes the main and leave-one-asset-out predictions and fit metadata in p4_outputs/predictions. The depth checks are sensitivity analyses. The main models use depth 4 from the original 4/6/8 grid.
