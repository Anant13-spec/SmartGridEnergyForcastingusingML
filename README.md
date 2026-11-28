# SmartGrid AI: Multi-Zone Electricity Demand Forecasting

[![Streamlit App](https://img.shields.io/badge/Streamlit-Live%20Dashboard-FF4B4B?logo=streamlit&logoColor=white)](https://smartgridenergyforcastingusingml.streamlit.app/)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Tests](https://img.shields.io/badge/Pytest-12%20Passed-2EA44F)](tests/)

**Live Dashboard:** [https://smartgridenergyforcastingusingml.streamlit.app/](https://smartgridenergyforcastingusingml.streamlit.app/)

SmartGrid AI is an end-to-end machine learning electricity load forecasting platform built on a 4-year multi-zone smart grid dataset (2021–2024). It delivers high-frequency (5-minute) interactive scenario predictions and recursive 24-hour day-ahead forecasts across three distribution demand zones and total grid power demand.

---

## 1. Dataset & Forecasting Targets

The system is built on a 4-year meteorological and load dataset (`df_3_zones_final.csv`):
- **Raw Observations:** 393,152 records (January 2021 – December 2024)
- **Clean 5-Minute Dataset:** 392,864 rows (99.7% modal 5-minute sampling interval; zero duplicate timestamps)
- **Continuous Hourly Dataset:** 34,537 gap-free hourly observations (`data/processed/hourly_powerconsumption.csv`)
- **Four Independent Demand Targets:**
  - `demand_zone_1_mw` — Zone 1 Demand (Mean: ~1,538.48 MW)
  - `demand_zone_2_mw` — Zone 2 Demand (Mean: ~1,456.08 MW)
  - `demand_zone_3_mw` — Zone 3 Demand (Mean: ~1,088.39 MW)
  - `Power demand` — Total Grid System Demand (Mean: ~3,962.02 MW)
- **Weather Features:**
  - `temp` — Ambient Temperature (°C)
  - `dwpt` — Dew Point Temperature (°C)
  - `rhum` — Relative Humidity (%)
  - `wdir` — Wind Direction (°)
  - `wspd` — Wind Speed (km/h)
  - `pres` — Atmospheric Pressure (hPa)

### Total Demand vs. Sum of Zones
Empirical analysis confirms that `Power demand` is **not** equal to `demand_zone_1_mw + demand_zone_2_mw + demand_zone_3_mw` (mean zone sum: 4,082.04 MW vs. mean total demand: 3,962.02 MW; mean absolute difference: 428.24 MW; correlation: 0.9471). Because they represent four distinct empirical demand series, each target is modeled and evaluated independently.

---

## 2. Leakage-Free Feature Engineering

All engineered features strictly use information available prior to prediction time:
- **Strictly Past Lags:** Constructed using backward shifts (`.shift(1)`, `.shift(12)`, `.shift(288)`):
  - `lag_1` — 5 minutes prior ($t - 1$)
  - `lag_12` — 1 hour prior ($t - 12$)
  - `lag_288` — 24 hours prior ($t - 288$)
  - `rolling_mean_1h` — Past 1-hour mean computed strictly as `.shift(1).rolling(12).mean()`
- **Contemporaneous Leakage Removal:** The raw dataset's `moving_avg_3` column includes the current timestamp target and is strictly excluded from all training and inference pipelines.
- **Cyclical Time Encodings:** Sine and cosine transforms for hour-of-day, minute, day-of-week, and day-of-year/month.

---

## 3. Model Training & Held-Out Performance

Models are trained using strict **chronological splitting** with zero shuffling:
- **Train Set (70%):** 275,004 rows (`2021-01-03` to `2023-10-08`)
- **Validation Set (15%):** 58,930 rows (`2023-10-08` to `2024-05-12`)
- **Test Set (15%):** 58,930 rows (`2024-05-12` to `2024-12-12`)

### Held-Out Test Set Results (Selected Best Models)

| Target | Selected Model (Auto) | Test MAE | Test RMSE | Test R² | Test MAPE |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Zone 1 Demand** | HistGradientBoosting | 27.23 MW | 87.02 MW | **0.9859** | 1.21% |
| **Zone 2 Demand** | HistGradientBoosting | 21.26 MW | 53.54 MW | **0.9900** | 1.12% |
| **Zone 3 Demand** | HistGradientBoosting | 18.43 MW | 65.43 MW | **0.9839** | 1.19% |
| **Total Power Demand** | Linear Regression (Ridge) | 27.95 MW | 79.98 MW | **0.9966** | 0.63% |

*All four trained model families (**Linear Regression (Ridge)**, **HistGradientBoosting**, **Random Forest**, and **XGBoost**) are saved and selectable inside the dashboard.*

### 24-Hour Recursive Horizon Backtest
Evaluated across **287 non-overlapping 24-hour holdout windows** (6,888 forecast steps per target) where predicted demand is fed back recursively as lags with **zero future actual demand leakage**:
- Outperforms the **Previous-Day Same-Hour Persistence Baseline** ($y_{t-24\text{h}}$) across all four targets and all four 6-hour horizon buckets (Hours 1–6, 7–12, 13–18, 19–24), achieving up to **61.5% MAE reduction** during daytime ramp hours.

---

## 4. Interactive Streamlit Dashboard

Visit the live app at **[smartgridenergyforcastingusingml.streamlit.app](https://smartgridenergyforcastingusingml.streamlit.app/)** or run it locally.

### Dashboard Sections:
1. **🎯 User-Based Prediction:** Adjust Temperature, Humidity, Dew Point, Wind Speed, Wind Direction, and Pressure—or pick operational presets (*Typical Day*, *Extreme Summer Heatwave*, *Monsoon High Humidity*, *Winter Morning Peak*, *High Wind Stiff Breeze*)—to generate simultaneous ML predictions across all four targets and compare models.
2. **⚡ 24-Hour Horizon Forecast:** Generates recursive hourly multi-zone forecasts using live Open-Meteo weather forecasts (with historical fallback when offline), peak-hour detection, 90% empirical error bands, and downloadable CSV output.
3. **📈 Historical Grid Analytics:** Interactive exploration of 4-year hourly demand trends, zone comparisons, and date-range filtering.
4. **🧪 Model Comparison & Benchmarks:** Side-by-side comparison table of MAE, RMSE, R², and MAPE across all models and targets, plus actual vs. predicted evaluation plots.
5. **📝 Actuals Tracking:** Record post-forecast observed readings and track live operational forecast accuracy over time.

---

## 5. Cloud & Memory Architecture

The repository is optimized to run cleanly within **Streamlit Community Cloud's 1 GB RAM limit** (~150 MB peak runtime memory):
- **Tail History Caching:** Inference lag extraction reads `data/processed/recent_5min_tail.csv` (0.54 MB) instead of loading the full 220 MB 5-minute dataset into memory.
- **Singleton Resource Caching:** Uses `@st.cache_resource` for ML model artifacts and `@st.cache_data` for tabular DataFrames to prevent session memory duplication.
- **Compressed Model Artifacts:** `models/smart_grid_forecasters.joblib` is compressed to **7.73 MB**, allowing fast GitHub clones without Git LFS bandwidth bottlenecks.

---

## 6. Project Structure

```text
├── app.py                                      # Streamlit multi-tab dashboard
├── requirements.txt                            # Python dependencies
├── pytest.ini                                  # Pytest configuration
├── data/
│   └── processed/
│       ├── hourly_powerconsumption.csv         # Continuous 34,537-row hourly dataset
│       └── recent_5min_tail.csv                # Lightweight 1,000-row tail for fast inference
├── models/
│   ├── smart_grid_forecasters.joblib           # Compressed multi-target 5-min models (7.73 MB)
│   ├── morocco_hourly_zone_forecasters.joblib  # Hourly recursive models (3.0 MB)
│   └── load_forecaster.joblib                  # Primary total demand model artifact
├── reports/
│   ├── model_comparison.csv                    # Full benchmark metrics across all models
│   ├── evaluation_metrics.csv                  # Held-out test evaluation summary
│   ├── preprocessing_report.md                 # Data quality & leakage audit report
│   ├── training_report.md                      # Chronological split & training summary
│   ├── actual_vs_predicted.png                 # Total demand test window plot
│   └── zone_comparison.png                     # 3-zone comparison plot
├── src/
│   ├── preprocess.py                           # Data cleaning, lag engineering & hourly aggregation
│   ├── train_models.py                         # Chronological training & benchmarking (4 targets x 4 models)
│   ├── train_morocco_hourly.py                 # Recursive hourly model training
│   ├── evaluate.py                             # Held-out evaluation & plot generation
│   ├── predict.py                              # 5-minute inference & weather validation engine
│   ├── morocco_hourly.py                       # 24-hour recursive forecasting & Open-Meteo integration
│   ├── scenarios.py                            # Weather scenario presets
│   └── weather.py                              # Open-Meteo response mapping
└── tests/
    ├── test_prediction_contract.py             # Inference contract & lag integrity tests
    └── test_weather_and_scenarios.py           # Weather validation & preset schema tests
```

---

## 7. Local Setup & Usage

### Installation
```bash
git clone https://github.com/Anant13-spec/SmartGridEnergyForcastingusingML.git
cd SmartGridEnergyForcastingusingML

python -m venv .venv
# Windows:
.\.venv\Scripts\activate
# Linux/macOS:
source .venv/bin/activate

pip install -r requirements.txt
```

### Run the Dashboard
```bash
streamlit run app.py
```

### Run Automated Tests
```bash
pytest
```

### Re-run Training & Evaluation (Requires `data/df_3_zones_final.csv`)
```bash
python src/preprocess.py
python src/train_models.py
python src/train_morocco_hourly.py
python src/evaluate.py
```
