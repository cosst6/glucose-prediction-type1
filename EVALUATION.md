# Evaluation: Phase 8 vs a simple baseline

This page checks the Phase 8 model (trained on public HUPA, Shanghai and UCH data) against the simplest possible forecast, **persistence**: "glucose an hour from now will be the same as it is now." A forecasting model is only useful if it clearly beats that.

## Results

Same test set as the notebook's "PHASE 8 OFFICIAL AUDIT": 6,657 windows from 8 patients (the last 20% of the timeline). Error is in mg/dL; lower is better.

| Horizon | Model | MAE | RMSE |
|---|---|---|---|
| 1 h | Persistence (baseline) | 37.65 | 54.76 |
| 1 h | Phase 8 Masked Reactor | 37.62 | 51.09 |
| 2 h | Persistence (baseline) | 54.38 | 73.98 |
| 2 h | Phase 8 Masked Reactor | 50.97 | 65.43 |

- **MAE** (mean absolute error) is the average size of a miss.
- **RMSE** (root mean squared error) punishes big misses more.

**What this shows:**
- At **1 hour**, the model ties the baseline on MAE and is about **7% better on RMSE**. It mostly avoids some of the biggest misses.
- At **2 hours**, it beats the baseline by about **6% on MAE and 12% on RMSE**.
- So the model learned something, but not much. The [personal model](personal-glucose-forecasting/) does better: RMSE 20.5 / 28.3 mg/dL at 1 h / 2 h, about 15% better than persistence on its own data.

Model numbers come from the notebook's audit cell. Baseline numbers come from [`evaluation/persistence_baseline.py`](evaluation/persistence_baseline.py), which rebuilds the same 6,657 test windows from the cleaned CSVs.
