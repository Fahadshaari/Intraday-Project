# P4 results summary

Selected max_depth (CV mean RMSE): {'pooled_noid|30': 4, 'pooled_id_norm|30': 4, 'pooled_noid|15': 4, 'pooled_id_norm|15': 4, 'pooled_noid|5': 4, 'pooled_id_norm|5': 4}

## CV and test, identical rows

| pipeline | horizon | cv_RMSE_mean | cv_R2_vs_baseline_mean | cv_R2_vs_baseline_std | test_RMSE | test_R2_vs_baseline | test_QLIKE | test_Spearman_within_asset | test_n |
|---|---|---|---|---|---|---|---|---|---|
| Historical baseline | 5 | 0.619 | 0.000 | 0.000 | 0.645 | 0.000 | 3.453 | 0.522 | 90860.000 |
| Individual (reference) | 5 | 0.474 | 0.412 | 0.031 | 0.488 | 0.428 | 0.377 | 0.658 | 90860.000 |
| Pooled, asset ID + normalisation | 5 | 0.462 | 0.442 | 0.012 | 0.484 | 0.438 | 0.366 | 0.667 | 90860.000 |
| Pooled, no asset ID | 5 | 0.461 | 0.444 | 0.006 | 0.485 | 0.434 | 0.368 | 0.663 | 90860.000 |
| Historical baseline | 15 | 0.347 | 0.000 | 0.000 | 0.357 | 0.000 | 0.360 | 0.715 | 88500.000 |
| Individual (reference) | 15 | 0.297 | 0.263 | 0.105 | 0.283 | 0.373 | 0.175 | 0.771 | 88500.000 |
| Pooled, asset ID + normalisation | 15 | 0.275 | 0.369 | 0.041 | 0.272 | 0.419 | 0.160 | 0.790 | 88500.000 |
| Pooled, no asset ID | 15 | 0.274 | 0.373 | 0.029 | 0.276 | 0.405 | 0.164 | 0.783 | 88500.000 |
| Historical baseline | 30 | 0.298 | 0.000 | 0.000 | 0.301 | 0.000 | 0.198 | 0.781 | 84960.000 |
| Individual (reference) | 30 | 0.264 | 0.207 | 0.182 | 0.239 | 0.369 | 0.129 | 0.801 | 84960.000 |
| Pooled, asset ID + normalisation | 30 | 0.236 | 0.372 | 0.085 | 0.223 | 0.452 | 0.116 | 0.827 | 84960.000 |
| Pooled, no asset ID | 30 | 0.234 | 0.385 | 0.053 | 0.227 | 0.432 | 0.119 | 0.819 | 84960.000 |

## Ablations (positive dRMSE = removing the features hurts)

| base | variant | change | horizon | sample | RMSE_base | RMSE_variant | dRMSE | R2_base | R2_variant | dQLIKE | folds_worse | folds |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| pooled_noid | pooled_noid_nocross | cross-asset features removed | 5 | cv | 0.461 | 0.463 | 0.001 | 0.444 | 0.441 | 0.000 | 4 | 4 |
| pooled_noid | pooled_noid_nocross | cross-asset features removed | 5 | test | 0.485 | 0.486 | 0.001 | 0.434 | 0.433 | 0.001 | 1 | 1 |
| pooled_noid | pooled_noid_nocross | cross-asset features removed | 15 | cv | 0.274 | 0.276 | 0.002 | 0.373 | 0.365 | 0.001 | 4 | 4 |
| pooled_noid | pooled_noid_nocross | cross-asset features removed | 15 | test | 0.276 | 0.277 | 0.002 | 0.405 | 0.397 | 0.001 | 1 | 1 |
| pooled_noid | pooled_noid_nocross | cross-asset features removed | 30 | cv | 0.234 | 0.235 | 0.001 | 0.385 | 0.379 | -0.000 | 4 | 4 |
| pooled_noid | pooled_noid_nocross | cross-asset features removed | 30 | test | 0.227 | 0.229 | 0.003 | 0.432 | 0.419 | 0.001 | 1 | 1 |
| pooled_id_norm | pooled_id_norm_nocross | cross-asset features removed | 5 | cv | 0.462 | 0.464 | 0.002 | 0.442 | 0.438 | 0.002 | 4 | 4 |
| pooled_id_norm | pooled_id_norm_nocross | cross-asset features removed | 5 | test | 0.484 | 0.485 | 0.001 | 0.438 | 0.435 | 0.000 | 1 | 1 |
| pooled_id_norm | pooled_id_norm_nocross | cross-asset features removed | 15 | cv | 0.275 | 0.279 | 0.003 | 0.369 | 0.353 | 0.002 | 4 | 4 |
| pooled_id_norm | pooled_id_norm_nocross | cross-asset features removed | 15 | test | 0.272 | 0.275 | 0.002 | 0.419 | 0.409 | 0.001 | 1 | 1 |
| pooled_id_norm | pooled_id_norm_nocross | cross-asset features removed | 30 | cv | 0.236 | 0.240 | 0.004 | 0.372 | 0.352 | 0.002 | 4 | 4 |
| pooled_id_norm | pooled_id_norm_nocross | cross-asset features removed | 30 | test | 0.223 | 0.227 | 0.004 | 0.452 | 0.432 | 0.002 | 1 | 1 |
| pooled_noid | pooled_noid_noscale | scale-dependent features removed | 5 | cv | 0.461 | 0.462 | 0.001 | 0.444 | 0.442 | 0.001 | 4 | 4 |
| pooled_noid | pooled_noid_noscale | scale-dependent features removed | 5 | test | 0.485 | 0.486 | 0.001 | 0.434 | 0.432 | 0.002 | 1 | 1 |
| pooled_noid | pooled_noid_noscale | scale-dependent features removed | 15 | cv | 0.274 | 0.275 | 0.001 | 0.373 | 0.368 | 0.002 | 3 | 4 |
| pooled_noid | pooled_noid_noscale | scale-dependent features removed | 15 | test | 0.276 | 0.279 | 0.003 | 0.405 | 0.390 | 0.003 | 1 | 1 |
| pooled_noid | pooled_noid_noscale | scale-dependent features removed | 30 | cv | 0.234 | 0.235 | 0.001 | 0.385 | 0.378 | 0.003 | 2 | 4 |
| pooled_noid | pooled_noid_noscale | scale-dependent features removed | 30 | test | 0.227 | 0.231 | 0.005 | 0.432 | 0.408 | 0.004 | 1 | 1 |

## Leave-one-asset-out, median over assets of test R2 vs baseline

| horizon | R2_individual_ref | R2_loao_noid | R2_loao_norm | R2_pooled_id_norm | R2_pooled_noid |
|---|---|---|---|---|---|
| 5 | 0.423 | 0.435 | 0.446 | 0.444 | 0.438 |
| 15 | 0.381 | 0.381 | 0.420 | 0.424 | 0.407 |
| 30 | 0.396 | 0.388 | 0.446 | 0.458 | 0.424 |

## Gain share by feature group

| pipeline | horizon | activity | asset ID | calendar | cross-asset | price / volatility | quote |
|---|---|---|---|---|---|---|---|
| pooled_id_norm | 5 | 0.118 | 0.032 | 0.018 | 0.057 | 0.720 | 0.056 |
| pooled_id_norm | 15 | 0.112 | 0.024 | 0.019 | 0.065 | 0.729 | 0.053 |
| pooled_id_norm | 30 | 0.117 | 0.020 | 0.016 | 0.058 | 0.740 | 0.048 |
| pooled_noid | 5 | 0.046 | nan | 0.018 | 0.013 | 0.893 | 0.030 |
| pooled_noid | 15 | 0.041 | nan | 0.015 | 0.012 | 0.904 | 0.028 |
| pooled_noid | 30 | 0.041 | nan | 0.014 | 0.011 | 0.909 | 0.026 |