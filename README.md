# GluPred — Long-Horizon Blood Glucose Prediction for Type 1 Diabetes

> **New (Nov 2026): [Personal Glucose Forecasting](personal-glucose-forecasting/)**: an end-to-end system forecasting my own glucose 1-2 h ahead (live model RMSE 20.5 / 28.3 mg/dL), with 15+ fairly tested model versions, a digital twin, low/spike alarms, and two Android apps. See its [README](personal-glucose-forecasting/README.md).


A deep learning project for predicting blood glucose levels up to **2–6 hours ahead** (72 steps at 5-minute intervals) in Type 1 Diabetes patients, using a Masked Reactor GRU architecture trained on multi-source CGM data.

---

## Project Overview

Accurate long-horizon glucose forecasting is one of the harder open problems in diabetes management. Standard CGM alarms react too late — by the time a hypoglycemic event is detected, the patient has limited time to respond. This project targets the 1–2 hour window with a focus on step-specific accuracy at later horizons, where predictions matter most clinically.

---

## Data Pipeline

### Sources

Data was collected and merged from three publicly available clinical CGM datasets:

| Dataset | Population | Approx. Patients |
|---------|-----------|-----------------|
| HUPA | Type 1 Diabetes, hospital-monitored | ~20 |
| Shanghai T1D | Chinese T1D cohort | ~12 |
| UCH | University Clinical Hospital cohort | ~19 |

**Total: ~51 patients, ~145,000 rows of CGM readings.**

### Cleaning & Combination

Raw CSV files from each source were cleaned and unified into a single canonical dataset. This involved:

- **Standardizing column names and units** across all three sources (glucose values normalized to mg/dL)
- **Removing physiologically impossible glucose readings** (values outside the clinically valid range were filtered out)
- **Handling missing values** — particularly `time_since_carb_meal`, which had ~53.6% NaN in HUPA due to incomplete meal logging; these were imputed or masked appropriately
- **Aligning timestamps** to a consistent 5-minute interval grid across all patients and datasets
- **Adding derived features** at the row level: Insulin-on-Board (IOB), Carbs-on-Board (COB), time-since-meal, and time-of-day encoding
- **Patient-level train/val/test splits** to prevent data leakage across subjects

The result is a single clean, merged dataframe in a canonical format used across all training phases.

---

## Model Architecture — Phase 8: Masked Reactor GRU

The current model is a **dual-encoder GRU** with binary input masking:

- **8 input features**: CGM reading, IOB, COB, time-since-carb-meal, time-since-insulin, time-of-day (sin/cos encoded), binary meal mask
- **Binary masking layer**: Handles missing physiological inputs (e.g. absent meal logs) without imputation artifacts
- **Reactor mechanism**: Weighted recurrent connections that amplify signal at physiologically active timesteps
- **Output**: 72-step forecast sequence (6 hours at 5-min resolution)

### Loss Function

A **weighted step-specific MAE loss** that assigns higher penalty to predictions at later horizons (60–120 min), reflecting their greater clinical importance.

---

## Results Summary

Phase 8 compared with persistence ("glucose stays the same"), on the same 6,657 test windows. Error in mg/dL; lower is better.

| Horizon | Persistence MAE / RMSE | Phase 8 MAE / RMSE | RMSE improvement |
|---------|------------------------|--------------------|------------------|
| 1 h | 37.65 / 54.76 | 37.62 / 51.09 | ~7% |
| 2 h | 54.38 / 73.98 | 50.97 / 65.43 | ~12% |

The model beats the baseline, but only modestly, and most clearly at 2 hours. A review also found data issues (mixed 5- and 15-minute time steps, three inputs that are always zero, a time-based rather than patient-level split) that affect these numbers. Full details, how the baseline was computed, and next steps are in **[EVALUATION.md](EVALUATION.md)**. Some details elsewhere in this README (patient counts, output length) are corrected there too.

---

## Repository Structure

```
glu_pred_project/
│
├── data/
│   ├── raw/                  # Original CSVs from HUPA, Shanghai, UCH
│   └── processed/            # Cleaned, merged canonical dataset
│
├── notebooks/
│   └── glu_pred_phase8.ipynb # Main Colab training notebook
│
├── checkpoints/
│   ├── phase8_masked/        # Best Phase 8 model weights
│   └── earlier_phases/       # Phase 6, 7 checkpoints for reference
│
├── src/
│   ├── data_pipeline.py      # Cleaning, merging, feature engineering
│   ├── model.py              # Masked Reactor GRU definition
│   ├── train.py              # Training loop with weighted loss
│   └── evaluate.py           # Step-specific MAE evaluation
│
└── README.md
```

---

## Requirements

```
torch>=2.0
numpy
pandas
scikit-learn
matplotlib
```

---

## How to Run

1. Clone the repo and place raw CSVs in `data/raw/`
2. Run `src/data_pipeline.py` to generate the cleaned merged dataset
3. Open `notebooks/glu_pred_phase8.ipynb` in Google Colab
4. Mount your Drive, point to the processed data path, and run all cells

---

## Roadmap

- [x] Phase 1–7: Baseline GRU, Transformer, BigBrain, Reactor variants
- [x] Phase 8: Masked Reactor GRU — best performing architecture
- [ ] Phase 9: Add glucose history as 9th encoder feature; dual-output head for simultaneous 1h + 2h prediction
- [ ] MVP deployment: Simple web interface for real-time glucose forecast

---

## Author

**Chirag Sinha**  
[GitHub](https://github.com/) · [Email](mailto:cas06052005@gmail.com)

---

*This project is for research purposes. Not intended as a medical device or clinical decision support tool.*

## Dataset Download

You can download the dataset here:
https://drive.google.com/drive/folders/1jGUor80fR_7Un_Xun2L1cQ1S9VU0js1B?usp=drive_link

hmm, the data set is prepared by combining data from ShangahiT1DM,UCH,HUPA datasets compiled into excelsheets with almost the union of different fetures in columns.


## link to my colab notebook
https://colab.research.google.com/drive/1AXrkmDmouP8ep2N319KO1BW0ZlagNxY2?usp=sharing

it contains models and i have tried diff  types of model towards the end and the notebook is large. 
At the start there is only data cleaning etc code of python 
The notebook also contains analysis of various models on right parameters shown with graphs .
