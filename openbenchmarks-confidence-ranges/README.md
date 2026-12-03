# How sure are the Openbenchmarks web-search rankings?

I added 95% ranges to two published boards on [openbenchmarks.com/web-search](https://openbenchmarks.com/web-search) (numbers as shown on 3 Dec 2026). A range shows where a score would likely land if the board were re-run on a different sample of questions of the same kind.

## Findings

1. **Factual lookup: the top 17 of 26 configurations can't be told apart.** With 300 questions, 100% and 99.0% are 3 questions apart, and the leader's 95% range (98.7–100%) overlaps 17 configurations. The board is close to its ceiling.
2. **Hard retrieval: the published ± understates the uncertainty by about 5x.** The ± is the spread over 3 runs (0–4.9 points). The 100 tasks are themselves a sample, which adds about ±7–10 points. The top 7 vendors (Exa deep down to Parallel basic, 76–83%) all overlap.
3. **The clear signal is the gap between groups.** The 76–83% group is clearly ahead of the 45–60% group on hard retrieval, and on factual lookup the bottom two (91.7%) are clearly behind the top.

![Factual lookup ranges](factual_lookup_ranges.png)

![Hard retrieval ranges](hard_retrieval_ranges.png)

## Method and limits

- Each range is a Wilson 95% interval for a proportion (published score × number of questions or tasks).
- Vendors answer the same questions, so a **paired** bootstrap on per-question results would give tighter comparisons. Per-question results aren't public, so overlapping ranges here mean "not shown to differ", not "proven equal".
- This covers question sampling only. It doesn't correct the time-order bias noted on the factual-lookup board. One way to measure that: re-run one fixed "anchor" vendor in every batch and track how its score drifts.

Files: [`compute_ranges.py`](compute_ranges.py) (ranges), [`plot_ranges.py`](plot_ranges.py) (charts). Python, no API keys needed.

By Chirag Sinha.
