# For Openbenchmarks — Chirag Sinha

I build fair tests for models, compare them against baselines, and report what fails.

- **Glucose forecasting:** RMSE 20.5 / 28.3 mg/dL at 1 h / 2 h, about 15% better than a "nothing changes" baseline.
- **Fair testing:** every model is scored on the same windows, with no future data leaking into training.
- **Honest results:** I tested 15+ model versions. About two thirds gave no real gain, and I kept them out of production.

**Idea for your time-order bias:** re-test one fixed "anchor" vendor in every batch to measure drift, and add confidence ranges to each leaderboard so it's clear which gaps are real.

**Confidence ranges for your web-search boards:** [openbenchmarks-confidence-ranges](../openbenchmarks-confidence-ranges/). The top 17 factual-lookup configurations can't be told apart, and the hard-retrieval ± understates uncertainty by about 5x.

**Want more detail?** See [DETAILS.md](DETAILS.md).

Contact: cas06052005@gmail.com
