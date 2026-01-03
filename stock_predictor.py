import yfinance as yf
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
import matplotlib.pyplot as plt
from datetime import datetime

# Fetch Tesla stock data (last 5 years)
stock_data = yf.download('TSLA', start='2021-01-01', end='2026-01-03')

# Handle multi-index columns from yfinance
if isinstance(stock_data.columns, pd.MultiIndex):
    stock_data.columns = stock_data.columns.get_level_values(0)

# Use the correct column name
if 'Adj Close' in stock_data.columns:
    price_col = 'Adj Close'
elif 'Close' in stock_data.columns:
    price_col = 'Close'
else:
    stock_data.columns = [' '.join(col).strip() if isinstance(col, tuple) else col for col in stock_data.columns]
    price_col = [col for col in stock_data.columns if 'Close' in col][0]

stock_data = stock_data[[price_col]]
stock_data.columns = ['Adj Close']
stock_data['Prediction'] = stock_data['Adj Close'].shift(-1)
stock_data.dropna(inplace=True)

# Prepare features and target
X = np.array(stock_data[['Adj Close']])
y = np.array(stock_data['Prediction'])

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train model
model = LinearRegression()
model.fit(X_train, y_train)

# Evaluate
accuracy = model.score(X_test, y_test)
print(f"\n{'='*60}")
print(f"Model Accuracy: {accuracy * 100:.2f}%")
print(f"{'='*60}\n")

# Get yearly predictions
print("YEARLY STOCK PRICE PREDICTIONS:")
print(f"{'='*60}")

# Get last known price for each year
years = [2021, 2022, 2023, 2024, 2025]
for year in years:
    year_data = stock_data[stock_data.index.year == year]
    if not year_data.empty:
        last_price = year_data['Adj Close'].iloc[-1]
        predicted_next = model.predict([[last_price]])[0]
        print(f"Year {year}:")
        print(f"  Last Price: ${last_price:.2f}")
        print(f"  Predicted Next Day: ${predicted_next:.2f}")
        print(f"  Year-End Average: ${year_data['Adj Close'].mean():.2f}")
        print()

# Predict for end of 2026
current_price = stock_data['Adj Close'].iloc[-1]
predicted_2026 = model.predict([[current_price]])[0]

print(f"{'='*60}")
print(f"2026 PREDICTION:")
print(f"  Current Price (Jan 2026): ${current_price:.2f}")
print(f"  Predicted Next Day: ${predicted_2026:.2f}")
print(f"{'='*60}\n")

# Predict future prices for rest of 2026
future_predictions = []
last_price = current_price
for i in range(365):  # Predict daily for rest of 2026
    next_price = model.predict([[last_price]])[0]
    future_predictions.append(next_price)
    last_price = next_price

predicted_end_2026 = future_predictions[-1]
print(f"EXTENDED FORECAST:")
print(f"  Predicted Price by End of 2026: ${predicted_end_2026:.2f}")
print(f"  Predicted Change: {((predicted_end_2026 - current_price) / current_price * 100):.2f}%")
print(f"{'='*60}\n")

# Visualize historical and predictions
plt.figure(figsize=(14, 7))

# Plot historical data
historical_dates = stock_data.index
plt.plot(historical_dates, stock_data['Adj Close'], label='Historical Prices', color='blue', linewidth=2)

# Plot 2026 predictions
future_dates = pd.date_range(start=stock_data.index[-1], periods=len(future_predictions)+1, freq='D')[1:]
plt.plot(future_dates, future_predictions, label='2026 Predictions', color='red', linewidth=2, linestyle='--')

# Mark current price and end of 2026 prediction
plt.scatter([stock_data.index[-1]], [current_price], color='green', s=100, zorder=5, label=f'Current: ${current_price:.2f}')
plt.scatter([future_dates[-1]], [predicted_end_2026], color='orange', s=100, zorder=5, label=f'End 2026: ${predicted_end_2026:.2f}')

plt.title('TSLA Stock Price: Historical Data & 2026 Predictions', fontsize=14, fontweight='bold')
plt.xlabel('Date', fontsize=12)
plt.ylabel('Price (USD)', fontsize=12)
plt.legend(loc='best')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()
