# Stock Price Prediction using Linear Regression

## Overview
This project predicts Tesla (TSLA) stock prices using Linear Regression based on historical data from Yahoo Finance (Jan 2020 - Jan 2023).

## Objective
Predict next-day stock prices using the current day's adjusted closing price.

## Dataset
- **Source**: Yahoo Finance
- **Symbol**: TSLA
- **Period**: 2020-01-01 to 2023-01-01
- **Feature**: Adjusted Close price

## Methodology
1. Fetch historical stock data using `yfinance`
2. Create target variable by shifting Adj Close by 1 day
3. Split data (80% training, 20% testing)
4. Train Linear Regression model
5. Evaluate using R² score
6. Visualize predictions vs actual prices

## Requirements
```
yfinance
pandas
numpy
scikit-learn
matplotlib
```

## Installation
```bash
pip install yfinance pandas numpy scikit-learn matplotlib
```

## Usage
```bash
python stock_predictor.py
```

## Results
The model provides reasonable predictions for short-term price movements, with accuracy displayed after execution.

## Limitations
- Linear Regression is simplistic for complex stock movements
- Doesn't account for market sentiment, news, or external factors
- Historical performance doesn't guarantee future results

## Future Improvements
- Add technical indicators (moving averages, RSI, MACD)
- Implement LSTM or ARIMA for time-series forecasting
- Use ensemble methods (Random Forest, XGBoost)
- Incorporate sentiment analysis from news/social media

## Disclaimer
This is an educational project. Do not use for actual trading decisions.
