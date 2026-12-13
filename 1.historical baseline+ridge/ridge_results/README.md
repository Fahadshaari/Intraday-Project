# Historical Volatility Baseline and Ridge Regression

Individual Ridge achieved the lowest July 2021 log-volatility RMSE at all three horizons. It reduced squared log forecast error relative to the historical-volatility baseline by **41.4% at 5 minutes, 34.1% at 15 minutes, and 35.1% at 30 minutes**. Pooled Ridge with asset IDs and per-asset scaling was within 1.5% of the individual models' RMSE at each horizon. Plain pooling had the highest RMSE of the three Ridge specifications at every horizon.

## Forecast design

The target was `log(future RV + 1e-5)` at 5, 15, and 30 minutes, where RV is the square root of the sum of squared one-minute log returns. The historical forecast used the shared pipeline's same-length trailing RV, including the current minute, on the same log scale. Near the open, the historical window can reach into the prior session, omitting the overnight return. All models used the same evaluation rows at each horizon. The 15 modeled assets exclude TGP and USX, which still contribute to cross-asset features. [Project brief](../intraday_project.pdf) · [Shared preprocessing](../intraday_prep_v3%20%281%29.py)

| Ridge specification | Training and scaling for each horizon |
|---|---|
| Individual | Fit a model per asset. Impute and scale the 77 numeric features within that asset. |
| Pooled | Fit one model across assets. Impute and scale over the pooled training sample. The input omits explicit asset IDs. |
| Pooled + ID and scaling | Fit one model across assets. Impute and scale numeric features within asset and add one-hot asset indicators for asset-level intercept shifts. |

Imputation used training medians. Scaling used the mean and standard deviation after imputation. A feature constant or entirely missing in the training group contributed zero. Training minimized the sum of squared log-RV errors plus `alpha` times the sum of squared coefficients, with an unpenalized shared intercept. The target stayed on the common log-RV scale. Raw activity levels were included in all three specifications and can carry some information about asset identity. The last specification changes scaling and asset IDs together, so its performance difference measures their combined effect.

## Validation and model selection

The four expanding-window validation folds held out March, April, May, and June 2021 in turn. The last training label ended before the start of each validation period, and forward labels ended in the same trading session. Each fold fit its own imputers and scalers. There were 17 candidate `alpha` values from 0.01 to 1,000,000, spaced by half-decades. For each specification and horizon, and for each asset in the individual specification, we selected the lowest RMSE computed from the sum of squared errors divided by total validation rows across eligible folds. COIN met the minimum of 15 training sessions for the June fold, which was its only eligible validation fold.

| Horizon | Individual Ridge alpha range | Pooled alpha | Pooled + ID and scaling alpha |
|---:|---:|---:|---:|
| 5 min | 0.01–10,000 | 100 | 0.01 |
| 15 min | 0.01–10,000 | 316.228 | 0.01 |
| 30 min | 0.01–10,000 | 316.228 | 0.01 |

The asset-aware pooled model selected the smallest grid value at all three horizons. Increasing its `alpha` from 0.01 to 1 raised validation RMSE by less than 0.00015 at each horizon. The selected value establishes a preference for weak regularization within this grid. The individual model's asset-level selections and validation scores are in the [CV summary](cv_summary.csv).

## July holdout results

The final Ridge models were fitted on January through June. The July holdout covered 21 trading sessions and all 15 assets. There were 90,860 eligible observations at 5 minutes, 88,500 at 15 minutes, and 84,960 at 30 minutes.

| Horizon | Model | Log MAE ↓ | Log RMSE ↓ | R² vs. historical ↑ | QLIKE ↓ | Spearman ρ ↑ |
|---:|---|---:|---:|---:|---:|---:|
| 5 min | Historical | 0.4640 | 0.6450 | 0.0000 | 16.86211 | 0.6347 |
| 5 min | Individual | 0.3512 | **0.4936** | **0.4143** | −11.83354 | **0.7499** |
| 5 min | Pooled | 0.3666 | 0.5104 | 0.3738 | −11.78984 | 0.7409 |
| 5 min | Pooled + ID and scaling | 0.3532 | 0.4960 | 0.4087 | **−11.83803** | 0.7480 |
| 15 min | Historical | 0.2767 | 0.3571 | 0.0000 | −10.61247 | 0.8152 |
| 15 min | Individual | 0.2250 | **0.2898** | **0.3415** | **−10.81758** | **0.8579** |
| 15 min | Pooled | 0.2466 | 0.3159 | 0.2174 | −10.77340 | 0.8491 |
| 15 min | Pooled + ID and scaling | 0.2280 | 0.2936 | 0.3238 | −10.81741 | 0.8552 |
| 30 min | Historical | 0.2357 | 0.3007 | 0.0000 | −10.09282 | 0.8676 |
| 30 min | Individual | 0.1883 | **0.2423** | **0.3508** | **−10.14835** | **0.8886** |
| 30 min | Pooled | 0.2117 | 0.2719 | 0.1827 | −10.10894 | 0.8813 |
| 30 min | Pooled + ID and scaling | 0.1909 | 0.2457 | 0.3324 | −10.14801 | 0.8863 |

Relative R² is `1 - SSE(model) / SSE(historical)` on the log target for the same set of rows. Spearman ρ is the correlation between the ranks of the actual and predicted log RV, with an average rank for ties. The metrics file also reports MAE on the native RV scale after applying `max(exp(prediction) - 1e-5, 0)`.

QLIKE averages `log(h) + v/h`, where `v = realized RV²` and `h = max(predicted RV², 1e-10)`. This convention can produce negative scores because `log(h)` is negative for variances below one. The 5-minute historical QLIKE is driven by near-zero forecasts. The 219 predictions with past RV at or below `1e-8` contributed 90.8% of the baseline's `v/h` sum. [Patton (2011), equation 6](https://public.econ.duke.edu/~ap172/Patton_vol_proxies_JoE_2011.pdf#page=3)

![Relative log-volatility MSE reduction in July by horizon and selected groups](july_ridge_comparison.png)

- **By asset.** Individual Ridge beat historical RV for all 15 assets at each horizon. It had the lowest asset-level RMSE for 9, 10, and 10 assets at the 5-, 15-, and 30-minute horizons, respectively. At 30 minutes, plain pooling increased NKE's log MSE by 38.2% relative to the baseline.
- **By time of day.** Open covers forecasts issued from 09:30–10:29, midday from 10:30–14:59, and close from 15:00 onward in Eastern time, subject to the target fitting within the session. At 30 minutes, individual Ridge reduced log MSE by 65.6% at the open, 24.2% at midday, and 20.3% near the close.
- **By market volatility.** At each timestamp, the proxy is the mean trailing 30-minute RV across all available assets. The January–June tercile cutoffs were 0.00410835 and 0.00604032. At 30 minutes, plain pooling increased log MSE by 12.7% in the low-volatility regime. Individual Ridge reduced it by 13.2% in that regime and by 62.5% in the high-volatility regime.

## What the coefficients show

The table gives the median coefficient across the 15 individual fits alongside the two pooled fits. A coefficient refers to a one-standard-deviation increase under its fit's scaling convention, holding other inputs fixed. In the two locally scaled specifications, the standard deviation is asset-specific.

| Feature | Horizon | Median individual | Pooled | Pooled + ID and scaling |
|---|---:|---:|---:|---:|
| Past 30-minute RV | 5 min | +0.0460 | +0.0941 | +0.0870 |
| Past 30-minute RV | 15 min | +0.0398 | +0.0864 | +0.0788 |
| Past 30-minute RV | 30 min | +0.0399 | +0.1019 | +0.0849 |
| Mean spread over 30 minutes | 5 min | +0.0345 | +0.0622 | +0.0318 |
| Mean spread over 30 minutes | 15 min | +0.0417 | +0.0785 | +0.0385 |
| Mean spread over 30 minutes | 30 min | +0.0395 | +0.0818 | +0.0398 |

Past 30-minute RV, previous-session RV, and other assets' past 15-minute RV had positive coefficients in all 45 individual fits. The mean spread over 30 minutes was positive in 44 of 45. The 30-minute high–low range coefficient was positive for all individual and plain pooled fits and negative for all asset-aware pooled fits. Asset-aware pooling also fitted strongly offsetting quote-volume and quote-value imbalance weights, including +21.993 and −21.995 at 5 minutes. These weights illustrate how correlated predictors can make individual coefficients hard to interpret. The project's trade-only ablation addresses the incremental predictive value of quote data.

## Reproduce the experiment

From the project directory, with Python 3.11, NumPy, pandas, SciPy, threadpoolctl, and Matplotlib 3.8 or newer installed, run `python3 run_ridge.py`. The runner reads `intraday.zip` and imports the shared preprocessing script in place. Use `--zip` or `--out` to change the input and output paths. [Experiment runner](../run_ridge.py)

- [Test metrics](test_metrics.csv) contains July results overall and by asset, time of day, and market-volatility regime, with sample sizes for every comparison.
- [Test forecasts](test_predictions.csv.gz) contains the actual target and all four forecasts for each `(horizon, timestamp, asset)`. Model columns are in log-RV units. For exact rank reproducibility in pandas, use `pd.read_csv(..., float_precision='round_trip')`.
- [CV folds](cv_folds.csv) and [CV summary](cv_summary.csv) contain the validation errors and selected `alpha` values.
- [Coefficients](coefficients.csv) contains all January–June Ridge fits, including intercepts and one-hot asset coefficients where applicable.
