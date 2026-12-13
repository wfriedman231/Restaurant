# 🍽️ Restaurant Demand Planner

Restaurants that misjudge demand overstaff and over-prep (wasted labor and food) or understaff and run out
(slow service, lost sales). This app forecasts a restaurant's daily guests from the calendar, weather and
advance reservations, then turns the forecast into a staffing and prep plan that managers can adjust.

**Live app:** _add your Streamlit Cloud URL here_

## What's in the app
- **Daily planner:** pick a restaurant and date, change temperature, rain, reservations and holiday status,
  and see expected guests, an 80% likely range, and recommended servers, kitchen staff and prep portions.
- **Week ahead:** an editable 7-day table (paste in the weather forecast and bookings) with a weekly plan
  and a CSV download.
- **History:** recent guests and reservations, plus average guests by weekday.
- **Compare scenarios:** save the current inputs and plan, change something, and compare plans side by side.
- **Comparisons with a typical day:** every key figure shows how it differs from this restaurant's usual day or week.
- **Planning assumptions:** grouped in the sidebar with explanations; money can be shown in US$ or ¥.
- **Model performance:** test-period scores against baselines, feature importance, and the cost of errors.

## Data
- [Recruit Restaurant Visitor Forecasting](https://www.kaggle.com/competitions/recruit-restaurant-visitor-forecasting/data)
  (Kaggle): daily visits, reservations, restaurant info and the holiday calendar for ~800 Japanese restaurants,
  Jan 2016 to Apr 2017.
- [RRV Weather Data](https://www.kaggle.com/datasets/huntermcgushion/rrv-weather-data) (Kaggle): daily weather
  from the Japan Meteorological Agency, matched to each restaurant's nearest station.

Raw data is not stored in this repo. The notebook downloads it with the Kaggle API.

## Approach
- **Target:** guests per restaurant per day.
- **Features:** weekday, month, holidays and the days around them, temperature, rain, reservations booked at
  least a day ahead, and each restaurant's typical demand (from the training period only).
- **Models:** two naive baselines (same day last week, weekday average), linear regression, and a
  **random forest** (the model used in the app). Both regressions predict `log(1 + guests)`.
- **Evaluation:** time-based split; train before 2017-03-12, test on the following 6 weeks. Metrics: MAE,
  RMSE, WAPE and bias.
- **Recommendations:** editable rules of thumb (guests per server and cook, prep buffer, wages, spend per guest).

## Using your own restaurant's data
Choose **My restaurant (CSV)** in the sidebar and upload a daily history with these columns:

| Column | Required | Meaning |
|---|---|---|
| `date` | yes | YYYY-MM-DD |
| `visitors` | yes | guests served that day |
| `reservations` | no | guests booked at least a day ahead |
| `avg_temperature` | no | °C |
| `precipitation` | no | rain in mm |

Leave out closed days. With no upload, the app shows the fictional sample restaurant in
`sample_data/sakura_lane_izakaya.csv`. Its History tab also checks the model on that restaurant's
last 6 weeks.

**About the sample restaurant:** *Sakura Lane Izakaya* is invented. Its 608 days of data
(Jan 2025 – Nov 2026) were simulated with busy Fridays and Saturdays, a December year-end-party peak,
a quiet August, holiday and holiday-eve boosts, fewer guests on rainy days, and slow growth. It closes
on Mondays except public holidays, and over the New Year break.

## Repository layout
```
app.py                       Streamlit app
features.py                  Feature engineering shared by the notebook and the app
requirements.txt             Python packages (pinned scikit-learn, written by the notebook)
notebooks/train_model.ipynb  Download data, train, evaluate, export the model
sample_data/                 Fictional restaurant history for testing the upload feature
model/                       Trained model + lookup tables (produced by the notebook)
```

## How to rebuild
1. Open `notebooks/train_model.ipynb` in Google Colab and choose **Runtime → Run all**.
   You'll need a Kaggle account that has accepted the competition rules, and a Kaggle API token.
2. The notebook downloads `model_artifacts.zip`. Unzip it and upload `model/`, `requirements.txt` and
   `features.py` to this repo.
3. Deploy on [share.streamlit.io](https://share.streamlit.io) with `app.py` as the main file, using the same
   Python version the notebook printed.

Run locally with `pip install -r requirements.txt` then `streamlit run app.py`.

## Limitations
- Data is from Japanese restaurants in 2016–17; a real deployment would retrain on the restaurant's own
  point-of-sale data.
- The model learned from observed weather but planning uses forecasts, which are less accurate further out.
- Only reservations from two booking systems are counted.
- New restaurants with no history (cold start) can't be forecast well.
- Forecasts are daily, not by shift; staffing ratios are assumptions, not learned.
