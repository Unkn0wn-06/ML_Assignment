# Cooling action validation

Four disjoint balanced test folds. Tree count selected using outlet mean absolute error on the last fifth of each training scenario, then refitted on all training rows. No test outcomes enter selection.

## Historical one-step forecasts

Equal-scenario averages. MAE is mean absolute error, RMSE is root mean squared error and R² is the coefficient of determination. Power is kW and temperature is °C.

| fold | variant | target | MAE | RMSE | R2 |
| --- | --- | --- | --- | --- | --- |
| MB-01 | Monotone boosting (assumption) | Outlet Avg Temp | 0.2297 | 0.2901 | 0.6611 |
| MB-01 | Monotone boosting (assumption) | P_DC | 0.2252 | 0.2501 | -6.1137 |
| MB-01 | Random forest (deltas) | Outlet Avg Temp | 0.2187 | 0.3168 | 0.6008 |
| MB-01 | Random forest (deltas) | P_DC | 0.2554 | 0.2782 | -8.4589 |
| MB-01 | Random forest (levels) | Outlet Avg Temp | 0.2061 | 0.295 | 0.6779 |
| MB-01 | Random forest (levels) | P_DC | 0.1848 | 0.2098 | -4.0562 |
| MB-10 | Monotone boosting (assumption) | Outlet Avg Temp | 0.3619 | 0.4502 | 0.4215 |
| MB-10 | Monotone boosting (assumption) | P_DC | 0.1797 | 0.2093 | -4.1496 |
| MB-10 | Random forest (deltas) | Outlet Avg Temp | 0.2962 | 0.3929 | 0.1423 |
| MB-10 | Random forest (deltas) | P_DC | 0.1616 | 0.1945 | -4.0878 |
| MB-10 | Random forest (levels) | Outlet Avg Temp | 0.3511 | 0.4488 | 0.3959 |
| MB-10 | Random forest (levels) | P_DC | 0.1614 | 0.1835 | -4.5793 |
| MB-17 | Monotone boosting (assumption) | Outlet Avg Temp | 0.3275 | 0.3912 | 0.3549 |
| MB-17 | Monotone boosting (assumption) | P_DC | 0.1751 | 0.1912 | -4.7597 |
| MB-17 | Random forest (deltas) | Outlet Avg Temp | 0.2885 | 0.3695 | 0.5202 |
| MB-17 | Random forest (deltas) | P_DC | 0.2359 | 0.2514 | -9.244 |
| MB-17 | Random forest (levels) | Outlet Avg Temp | 0.3329 | 0.4126 | 0.3926 |
| MB-17 | Random forest (levels) | P_DC | 0.2154 | 0.2355 | -7.9521 |
| MB-19 | Monotone boosting (assumption) | Outlet Avg Temp | 0.9773 | 1.0508 | -2.8215 |
| MB-19 | Monotone boosting (assumption) | P_DC | 0.1536 | 0.1681 | -5.7648 |
| MB-19 | Random forest (deltas) | Outlet Avg Temp | 0.3663 | 0.4986 | 0.2026 |
| MB-19 | Random forest (deltas) | P_DC | 0.1804 | 0.196 | -8.7212 |
| MB-19 | Random forest (levels) | Outlet Avg Temp | 0.7928 | 0.8789 | -1.5465 |
| MB-19 | Random forest (levels) | P_DC | 0.1657 | 0.1807 | -6.6017 |

## Single adjustments and delayed responses

Twelve evenly spaced starts per held-out scenario. One ±0.5 °C supply adjustment followed by maintain, compared with maintain throughout, with identical recorded workload and inlet paths. Diagnostic rollouts continue for 20 steps even above the policy safety limit. Clipping is a fraction of attempted initial adjustments. Sign reversals count colder supply predicting higher outlet or lower facility power (power also includes IT).

| variant | step | abs_response | clipped | wrong_temp | wrong_power |
| --- | --- | --- | --- | --- | --- |
| Monotone boosting (assumption) | 1 | 0.0206 | 0.0417 | 0.0 | 0.0234 |
| Monotone boosting (assumption) | 5 | 0.057 | 0.0417 | 0.0312 | 0.0807 |
| Monotone boosting (assumption) | 10 | 0.0699 | 0.0417 | 0.0339 | 0.1198 |
| Monotone boosting (assumption) | 20 | 0.0646 | 0.0417 | 0.0469 | 0.1198 |
| Random forest (deltas) | 1 | 0.0353 | 0.0417 | 0.375 | 0.4505 |
| Random forest (deltas) | 5 | 0.1159 | 0.0417 | 0.3464 | 0.4219 |
| Random forest (deltas) | 10 | 0.143 | 0.0417 | 0.3516 | 0.4245 |
| Random forest (deltas) | 20 | 0.1874 | 0.0417 | 0.375 | 0.4479 |
| Random forest (levels) | 1 | 0.0341 | 0.0417 | 0.2943 | 0.4062 |
| Random forest (levels) | 5 | 0.0764 | 0.0417 | 0.2943 | 0.3984 |
| Random forest (levels) | 10 | 0.0949 | 0.0417 | 0.3177 | 0.4349 |
| Random forest (levels) | 20 | 0.1015 | 0.0417 | 0.3021 | 0.4766 |

## Recursive historical stability

Using the recorded supply at each step, predictions feed back outlet and return. Error growth measures forecast drift.

| variant | step | outlet_MAE | power_MAE |
| --- | --- | --- | --- |
| Monotone boosting (assumption) | 1 | 0.4722 | 0.1827 |
| Monotone boosting (assumption) | 5 | 0.6502 | 0.1776 |
| Monotone boosting (assumption) | 10 | 0.6331 | 0.1838 |
| Monotone boosting (assumption) | 20 | 0.6795 | 0.1758 |
| Random forest (deltas) | 1 | 0.2852 | 0.2133 |
| Random forest (deltas) | 5 | 0.4468 | 0.2226 |
| Random forest (deltas) | 10 | 0.5294 | 0.2315 |
| Random forest (deltas) | 20 | 0.7225 | 0.2335 |
| Random forest (levels) | 1 | 0.4266 | 0.1823 |
| Random forest (levels) | 5 | 0.6588 | 0.1883 |
| Random forest (levels) | 10 | 0.5986 | 0.1912 |
| Random forest (levels) | 20 | 0.6405 | 0.1935 |

## Source variation and lags

Within-scenario sample variability of supply and correlation of supply increments with future outlet change. Aggregated correlations are descriptive and confounded by demand and feedback.

| lag | supply_min | supply_max | supply_sd | lag_correlation |
| --- | --- | --- | --- | --- |
| 1 | 14.1125 | 24.1312 | 2.7544 | 0.5179 |
| 5 | 14.1125 | 24.1312 | 2.7544 | 0.2938 |
| 10 | 14.1125 | 24.1312 | 2.7544 | 0.328 |
| 20 | 14.1125 | 24.1312 | 2.7544 | 0.324 |

AAU logs no commanded cooling actions. Accurate historical forecasts cannot verify causal responses to hypothetical actions. Full per-start, fold and scenario records are written under artifacts/balanced_experiments/validation.
