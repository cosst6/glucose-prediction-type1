"""
Persistence baseline for the Phase 8 audit ("glucose stays the same").

It rebuilds the exact test set used in the notebook's "PHASE 8 OFFICIAL AUDIT"
cell and scores the simplest possible forecast: the last known glucose value.
If a model can't clearly beat this, it hasn't learned much yet.

Same steps as the notebook:
  - merge hupa_clean.csv, shanghai_clean.csv, uch_clean.csv
  - time_idx = row number within each patient
  - missing glucose -> 0.0, then a 3-step rolling mean per patient
  - test set = rows with time_idx above the global 80th percentile
  - windows: 30 steps of history, 24 steps ahead, stride 1
  - 1 h = step index 11, 2 h = step index 23

Usage:
    python evaluation/persistence_baseline.py path/to/folder_with_clean_csvs
"""

import sys

import numpy as np
import pandas as pd

ENC_LEN, PRED_LEN = 30, 24
HORIZONS = {"1 h": 11, "2 h": 23}
TARGET = "glucose (mg/dL)"


def load(data_dir):
    frames = []
    for source in ("hupa", "shanghai", "uch"):
        df = pd.read_csv(f"{data_dir}/{source}_clean.csv")
        df["source_dataset"] = source
        df["person_id"] = source + "_" + df["person_id"].astype(str)
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    df = df.loc[:, ~df.columns.str.contains(r"\.")]
    df["time_idx"] = df.groupby("person_id").cumcount()
    df[TARGET] = pd.to_numeric(df[TARGET], errors="coerce").fillna(0.0)
    df[TARGET] = df.groupby("person_id")[TARGET].transform(
        lambda x: x.rolling(window=3, min_periods=1).mean()
    )
    return df


def main(data_dir):
    df = load(data_dir)
    cutoff = df["time_idx"].quantile(0.8)
    test = df[df["time_idx"] > cutoff]

    pairs = {name: [] for name in HORIZONS}
    n_windows, patients = 0, set()
    for pid, g in test.groupby("person_id"):
        y = g.sort_values("time_idx")[TARGET].to_numpy()
        for i in range(len(y) - ENC_LEN - PRED_LEN + 1):
            last = y[i + ENC_LEN - 1]
            n_windows += 1
            patients.add(pid)
            for name, h in HORIZONS.items():
                pairs[name].append((y[i + ENC_LEN + h], last))

    print(f"Patients in data: {df['person_id'].nunique()}, rows: {len(df):,}")
    print(f"Test windows: {n_windows:,} from {len(patients)} patients")
    for name, rows in pairs.items():
        actual, pred = np.array(rows).T
        err = pred - actual
        print(
            f"Persistence {name}: MAE {np.mean(np.abs(err)):.2f} mg/dL, "
            f"RMSE {np.sqrt(np.mean(err ** 2)):.2f} mg/dL"
        )


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
