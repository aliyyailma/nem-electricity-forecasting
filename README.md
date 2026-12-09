# Forecasting NSW electricity demand and price

> Group project for QBUS6840 Predictive Analytics, University of Sydney, 2026 (4 members).
> **My contribution:** I did the data cleaning and exploratory analysis (notebook 01) and wrote the experimental setup section. I also peer-reviewed every model and edited and finalised the report.

## The problem

The task was to forecast NSW total electricity demand (MW) and the regional reference price ($/MWh) one hour ahead. Each forecast covers four 15-minute intervals, using 40 days of data from the National Electricity Market (3,840 observations). The best model's forecast went into an inter-group competition.

## Approach

1. **Cleaning and EDA (notebook 01).**
   - Removed off-grid timestamps and replaced extreme demand and price spikes.
   - Studied the daily seasonality, the autocorrelation and the link between demand and price.
   - Set up the train / validation / test split that all the models share.
2. **Classical models (notebook 02).** Naive, seasonal naive, decomposition, ridge regression with calendar and lag features, Holt-Winters, and SARIMA.
3. **Deep learning (notebooks 03 and 04).** MLP and LSTM networks in TensorFlow/Keras. The direct versions forecast all four steps at once, and the recursive versions feed each forecast back in.
4. **Evaluation.** RMSE over 192 rolling forecast windows. The combined score averages each series' RMSE scaled by its standard deviation.

![Cleaned demand and price series](figures/cleaned_series.png)

## Results

| Model | RMSE demand (MW) | RMSE price ($/MWh) | Combined score |
| --- | --- | --- | --- |
| Naive | 130.8 | 21.2 | **0.207** |
| SARIMA | 183.0 | 25.4 | 0.258 |
| Ridge regression (calendar + lags) | 186.8 | 25.5 | 0.260 |
| Decomposition | 277.1 | 30.8 | 0.333 |
| LSTM (direct) | 319.2 | 32.2 | 0.359 |
| MLP (direct) | 545.2 | 29.8 | 0.421 |
| Holt-Winters | 628.7 | 36.6 | 0.503 |
| Seasonal naive (daily) | 1,119.2 | 43.0 | 0.728 |

- Over the full hour, simple and classical models beat deep learning when there are only 24 days of training data.
- The direct LSTM gave the best one-step-ahead (t+1) demand forecast, with an RMSE of about 145 MW. That makes it the best fit for immediate dispatch decisions.
- Demand follows a stable daily cycle. Price spikes driven by bidding were close to impossible to predict from history alone.

![Validation forecasts, SARIMA vs LSTM](figures/validation_sarima_vs_lstm.png)

## Repository contents

```
notebooks/01_data_cleaning_and_eda.ipynb
notebooks/02_classical_models.ipynb
notebooks/03_deep_learning_direct.ipynb
notebooks/04_deep_learning_recursive.ipynb
report/forecasting_report.pdf        full report with code appendix
figures/
```

## Data

The data is public 15-minute price and demand data for NSW, 1 January to 9 February 2026, from the [AEMO aggregated price and demand data](https://aemo.com.au/energy-systems/electricity/national-electricity-market-nem/data-nem/aggregated-data). To run the notebooks, save it as `PRICE_AND_DEMAND_train_15min.csv` next to notebook 01.

## Tools

Python, pandas, statsmodels, scikit-learn, TensorFlow/Keras, Matplotlib
