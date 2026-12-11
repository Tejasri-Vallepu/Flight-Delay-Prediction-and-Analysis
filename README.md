# ✈️ Flight Delay Prediction & Analytics

An end-to-end machine learning project on **5.7 million US flights (2015)** that answers two questions:

1. **How many minutes** will a flight be delayed at departure? (regression)
2. **Will it be delayed or not?** (classification)

Both models are served through a **Flask REST API** and **Streamlit apps**.

![Python](https://img.shields.io/badge/Python-3.10+-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-orange)
![Flask](https://img.shields.io/badge/Flask-API-black)
![Streamlit](https://img.shields.io/badge/Streamlit-App-red)

🔗 **Live Demo:** [Try the app](https://flight-delay-prediction-hrlnzzpdfg4tjdfybf4obq.streamlit.app/)

---

## 📌 Problem Statement

Flight delays cost airlines and passengers time and money. This project uses only information that is known **before departure** (schedule, airline, route, distance, date) to estimate departure delay, and checks how far such information can go.

## 🗂️ Dataset

| Item | Details |
|------|---------|
| Source | 2015 US domestic flights (US DOT on-time performance data) |
| Raw size | 5,819,079 rows × 31 columns |
| After cleaning | **5,729,194 rows** × 14 columns |
| Files | `flights.csv`, `airlines.csv`, `airports.csv` |
| Regression target | `DEPARTURE_DELAY` (minutes) |
| Classification target | `DELAYED` = 1 if `DEPARTURE_DELAY > 0`, else 0 (37.1% delayed, 62.9% on-time) |

> The dataset is too large for GitHub, so it is git-ignored. Download it from the source above and place the files in `data/raw/`.

## 🔄 Pipeline

Data Collection → Data Cleaning → EDA → Feature Engineering → Regression → Classification → Model Saving → Flask API → Streamlit Apps

## 🧹 Data Cleaning

- Removed **89,884 cancelled flights** (1.5%).
- Dropped columns with 80%+ missing values (cancellation reason and delay-cause columns).
- Dropped columns only known **after** takeoff (taxi times, wheels on/off, actual departure/arrival, arrival delay) to **avoid data leakage**.
- Dropped `TAIL_NUMBER` and one row with missing `SCHEDULED_TIME`.
- Checked duplicates (0 found) and outliers (734,485 flags with the IQR method, kept because long delays are real events).

## 🔍 Key EDA Insights

- Average departure delay is **9.3 min**, but the median is **−2 min**: most flights leave slightly early, while a few very long delays (up to 1,988 min) pull the average up.
- **Airlines:** Spirit (NK, 15.9 min), United (UA, 14.4) and Frontier (F9, 13.3) have the highest average delays. Hawaiian (HA, 0.5) and Alaska (AS, 1.8) have the lowest.
- **Months:** June is the worst (13.9 min), followed by February (11.8) and December (11.7). September (4.8) and October (5.0) are the best.
- **Day of week:** Monday has the highest average delay (10.8 min), Saturday the lowest (7.8 min).

## 🧠 Feature Engineering

- Departure/arrival **hour and minute** extracted from HHMM times
- **Cyclical encoding** (sin/cos) for hours, so 23:00 and 00:00 are treated as close
- **ROUTE** (origin + destination)
- **ROUTE_FREQUENCY** (how often a route appears in training data, regression only)
- One-hot encoding for airline, origin, destination and route; median/most-frequent imputation inside a `scikit-learn` pipeline

## 📊 Results

### Regression: predict delay in minutes

Time-based split to mimic real use: **train on January–September, test on October–December** (4.31M train / 1.42M test).

| Model | MAE (min) | RMSE (min) | R² |
|-------|-----------|------------|----|
| **Elastic Net (selected)** | 16.91 | **36.04** | 0.0072 |
| Linear Regression | 16.91 | 36.04 | 0.0072 |
| Lasso | 16.88 | 36.04 | 0.0071 |
| Ridge | 17.74 | 36.19 | −0.0011 |
| Decision Tree (depth 20) | 15.77 | 40.27 | −0.2400 |

KNN was excluded because prediction on millions of records was too slow.

**Takeaway:** Predicting the exact number of minutes from schedule information alone is very hard. R² is close to zero, which means schedule, airline and route explain very little of the variation. Delay minutes are driven mostly by things not in this data, such as weather, air-traffic congestion and late incoming aircraft. This is why the project also frames the problem as classification.

### Classification: will the flight be delayed?

Stratified **80/20 split** (4.58M train / 1.15M test).

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|-------|----------|-----------|--------|----|---------|
| **Decision Tree (selected)** | **0.685** | 0.620 | 0.385 | **0.475** | 0.690 |
| Gradient Boosting | 0.678 | 0.631 | 0.319 | 0.423 | **0.697** |
| Logistic Regression | 0.659 | 0.581 | 0.286 | 0.384 | 0.661 |
| Random Forest | 0.633 | 0.825 | 0.011 | 0.021 | 0.671 |

Majority-class baseline (always predicting "on-time") gives 62.9% accuracy, so the selected model improves on it by about 5.5 percentage points.

**Takeaways:**
- The model was selected by **F1 score**, because accuracy alone is misleading on imbalanced data.
- **Random Forest** has high precision but almost never predicts "delayed" (recall 1%), so it is not useful despite looking good on one metric.
- Gradient Boosting has the best ROC-AUC (0.697), while the Decision Tree gives the best balance of precision and recall.

## ✨ Features

- Complete workflow: raw data → cleaned data → models → API → apps
- Leakage-aware feature selection
- Regression and classification models compared with proper metrics
- Full model package (preprocessor + model + features) saved with `joblib`
- Flask API with `/health` and `/predict` endpoints
- Two Streamlit apps: delay minutes (regression) and delay probability (classification)

## 🛠️ Tech Stack

Python, Pandas, NumPy, Scikit-learn, Matplotlib, Seaborn, Joblib, Flask, Streamlit, Requests, python-dotenv

## 📁 Project Structure

```text
Flight_Delay_Prediction/
├── app/
│   ├── flask_api.py            # REST API (regression model)
│   ├── streamlit_app.py        # Streamlit app: delay in minutes
│   └── classification_app.py   # Streamlit app: delayed / on-time
├── data/                       # raw and processed CSVs (git-ignored)
├── models/
│   ├── regression_model.joblib
│   └── classification_model.joblib
├── notebooks/
│   ├── Data_Collection.ipynb   # AviationStack API exploration
│   ├── Data_Cleaning.ipynb     # cleaning + EDA
│   ├── Regression.ipynb
│   └── classification.ipynb
├── src/
│   ├── preprocessing.py        # feature engineering for new inputs
│   └── prediction.py           # loads model and predicts
├── requirements.txt
├── .gitignore
└── README.md
```

## 🚀 Getting Started

### 1. Install

```bash
git clone https://github.com/Tejasri-Vallepu/Flight-Delay-Prediction-and-Analysis.git
cd Flight-Delay-Prediction-and-Analysis
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Run the Streamlit apps (from the project root)

```bash
python -m streamlit run app/streamlit_app.py          # delay in minutes
python -m streamlit run app/classification_app.py     # delayed / on-time
```

### 3. Run the Flask API (from the project root)

```bash
python -m app.flask_api
```

### 4. Retrain the models (optional)

Place the dataset in `data/raw/` and run the notebooks in this order:
`Data_Cleaning` → `Regression` → `classification`.

> `Data_Collection.ipynb` calls the AviationStack API and needs a `.env` file with `AVIATIONSTACK_API_KEY=your_key`. It is only used for exploration and is not required to run the project.

## 🔌 API Example

**Health check**

```bash
curl http://localhost:5000/health
```

**Predict delay**

```bash
curl -X POST http://localhost:5000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "AIRLINE": "AA",
    "ORIGIN_AIRPORT": "JFK",
    "DESTINATION_AIRPORT": "LAX",
    "MONTH": 6,
    "DAY": 15,
    "DAY_OF_WEEK": 3,
    "SCHEDULED_DEPARTURE": 1200,
    "SCHEDULED_ARRIVAL": 1500,
    "SCHEDULED_TIME": 360,
    "DISTANCE": 2475
  }'
```

Response:

```json
{"predicted_departure_delay_minutes": 6.42}
```

*(Value shown is only an example format.)*

## ⚠️ Limitations

- Data covers **one year (2015)** of US domestic flights only.
- No weather, air-traffic or aircraft-rotation data, which are major causes of delay.
- The regression model has very low explanatory power (R² ≈ 0.007), so predicted minutes should be treated as a rough baseline.
- The classification model catches only about 38% of actual delays (recall 0.385).
- For routes not seen in training, `ROUTE_FREQUENCY` defaults to 0 in the regression API.

## 🔮 Future Improvements

- Add **weather data** (for example, METAR or NOAA) per airport and hour
- Add **previous-flight delay** (late incoming aircraft) as a feature
- Try **XGBoost / LightGBM** and tune the decision threshold for better recall
- Handle class imbalance (class weights, threshold tuning)
- Containerize with **Docker** and deploy the API and apps
- Add unit tests for `src/`

## 👩‍💻 Author

**Tejasri Vallepu**
[GitHub](https://github.com/Tejasri-Vallepu) · [LinkedIn](https://www.linkedin.com/in/tejasri-vallepu) · valleputejasri14@gmail.com
