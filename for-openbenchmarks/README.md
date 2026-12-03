# For Openbenchmarks: evaluation work by Chirag Sinha

This page collects the parts of my glucose forecasting work that match what Openbenchmarks does: designing fair tests, comparing systems against baselines, catching leakage and drift, and reporting results honestly, including when they're bad.

## In 30 seconds

- I forecast glucose 1–2 hours ahead and built a test setup in which every model is scored on the same windows, against the same baseline, using only information available at forecast time.
- More than 15 model versions went through it. About two thirds gave no real gain, and I kept those out of production.
- I also audited my own earlier model and published what I found: it beats a simple baseline by only 7–12%, and the data pipeline had four bugs.

## How this maps to the role

| What the role asks for | Where I've done it |
|---|---|
| **Benchmark and eval design**: what to measure and how to ground it | Fixed test rules before comparing models: walk-forward and leave-one-day-out splits, planned-meal inputs, finger-prick blood readings as ground truth. [Fair evaluation design](../personal-glucose-forecasting/README.md#fair-evaluation-design) |
| **Baselines and honest scoring** | Persistence ("glucose stays the same") and the current live model scored on the same windows every time. Gains under ~1 mg/dL on a few test days are called "within noise", not wins. Best live model: RMSE 20.5 / 28.3 mg/dL at 1 h / 2 h, about 15% better than persistence. |
| **Time-order effects, leakage and drift** | No test day, or any later day, is ever in training. A low-glucose alarm that scored well on leave-one-day-out failed on a later unseen week (precision 13%), and I reported that instead of hiding it. |
| **Auditing results** | Reviewed my own public-data model against a baseline and found mixed 5- and 15-minute time steps, three inputs silently set to zero, and filled-in zero readings. [EVALUATION.md](../EVALUATION.md) |
| **Checking the ground truth** | Measured my glucose sensor against finger-prick blood tests: 30.2% MARD (average error as a percentage). Much of the "model error" was sensor error, so label noise sets the floor. |
| **Research on model behavior** | Classified 67 big misses by cause, ran permutation importance (how much error rises when one input is scrambled), and used learning curves to project how much more data would help. |
| **Python, ML, statistics** | PyTorch GRU, gradient boosting, logistic regression, bounded least squares, bootstrap ensembles, quantile ranges, confusion matrices, AUC, sample-size planning (Riley 2020). |

## How I'd approach your time-order note

Your web-search page says vendors benchmarked later tend to score higher, for reasons unrelated to quality. Two things I'd try, both of which I've used in my own work:

1. **Anchor re-runs.** Re-score one fixed vendor in every batch. If its score drifts by itself, the drift comes from time (model, judge or web changes), not the vendors, and it can be measured and corrected.
2. **Confidence ranges on every leaderboard.** Bootstrap the question set (re-score on many random re-samples) so each score shows a range, and it's clear which gaps are real and which are noise.

## Links

- [Personal Glucose Forecasting](../personal-glucose-forecasting/README.md): the main project
- [Model experiments](../personal-glucose-forecasting/experiments/): code and a note for every model version
- [Evaluation review of the earlier model](../EVALUATION.md)
- Contact: cas06052005@gmail.com
