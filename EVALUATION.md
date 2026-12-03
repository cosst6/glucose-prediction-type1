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

## Issues found in review

These affect how far the numbers above can be trusted, and they're the next things to fix:

1. **Mixed time steps.** HUPA and UCH log every 5 minutes; Shanghai logs every 15 minutes (median gap). The pipeline counts rows, not minutes, so "12 steps ahead" means 1 hour for HUPA/UCH but about 3 hours for Shanghai. Resample everything to a 5-minute grid first.
2. **Three inputs are always zero.** The audit reads `fat(g)`, `protein(g)` and `heart_rate`, but the cleaned files name them `fat_g`, `protein_g` and `heart_rate (bpm)`. Missing columns are filled with 0, so the model effectively sees only carbs and insulin.
3. **Missing glucose becomes 0.** UCH has 1,062 rows with glucose 0, which are filled-in gaps, not real readings. They should be dropped, not used as targets.
4. **The split is by time, not by patient.** The test set is the last 20% of each timeline (with one global cutoff, so only 8 of 27 patients appear in it). That tests "the same people, later." A patient-level split would test "new people."
5. **README details that don't match the notebook.** The data used has 27 patients and 35,497 rows (not ~51 and ~145,000). Each model predicts one value at 1 h or 2 h (not a 72-step sequence). The "Clarke zones" in the notebook are a simplified rule (within 20% or under 50 mg/dL off), not the real Clarke Error Grid.

## Next steps

1. Fix issues 1–3, retrain, and re-run this comparison.
2. Add a patient-level split and report both splits.
3. Report every future model next to persistence on the same windows, as the personal project already does.
