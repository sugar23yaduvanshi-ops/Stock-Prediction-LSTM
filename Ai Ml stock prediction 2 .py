"""
Future Stock Price Prediction (LSTM)

New Features:
•⁠  ⁠Predicts NEXT N FUTURE DAYS beyond existing data.
•⁠  ⁠Uses last sequence_len values to forecast future prices.
"""

import os
import math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import MinMaxScaler

try:
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import Dense, LSTM
except:
    raise ImportError("Install tensorflow using: pip install tensorflow")

try:
    import yfinance as yf
except:
    yf = None


def load_stock_data(csv_path=None, ticker="AAPL", period="3y"):
    """Loads CSV or downloads from Yahoo Finance."""
    candidates = []
    if csv_path:
        candidates.append(csv_path)
    else:
        candidates.append("stock.csv")

    for path in candidates:
        if os.path.exists(path):
            print(f"Loading local file: {path}")
            df = pd.read_csv(path)

            col_map = {c.lower(): c for c in df.columns}
            if "close" in col_map:
                df = df.rename(columns={col_map["close"]: "Close"})

            return df

    # Download data
    if yf is None:
        raise ImportError("Install yfinance: pip install yfinance")

    print(f"Downloading {ticker} data...")
    df = yf.download(ticker, period=period)
    df = df.reset_index()

    return df[["Date", "Close"]]


def create_sequences(data, seq_length=60):
    x, y = [], []
    for i in range(seq_length, len(data)):
        x.append(data[i-seq_length:i, 0])
        y.append(data[i, 0])

    x = np.array(x)
    y = np.array(y)
    x = np.reshape(x, (x.shape[0], x.shape[1], 1))

    return x, y


def predict_future(model, last_sequence, days, scaler):
    """Generates future predictions step-by-step."""
    future_predictions = []

    seq = last_sequence.copy()  # shape = (60, 1)

    for _ in range(days):
        pred = model.predict(seq.reshape(1, 60, 1), verbose=0)
        future_predictions.append(pred[0][0])

        # update sequence
        seq = np.append(seq[1:], pred)   # remove first, add prediction
        seq = seq.reshape(-1, 1)

    return scaler.inverse_transform(np.array(future_predictions).reshape(-1, 1))


def main():
    # Settings
    csv_path = None
    ticker = "AAPL"
    period = "3y"
    sequence_len = 60
    epochs = 15
    batch_size = 32
    future_days = 30    # <<< PREDICT NEXT 30 DAYS >>>

    # Load data
    df = load_stock_data(csv_path, ticker, period)
    close_df = df[["Close"]].astype(float)

    scaler = MinMaxScaler(feature_range=(0, 1))
    scaled = scaler.fit_transform(close_df)

    # Train/test split
    train_len = math.ceil(len(scaled) * 0.8)
    train = scaled[:train_len]
    test = scaled[train_len-sequence_len:]

    x_train, y_train = create_sequences(train, sequence_len)
    x_test, y_test_scaled = create_sequences(test, sequence_len)

    # Build model
    model = Sequential()
    model.add(LSTM(50, return_sequences=True, input_shape=(60, 1)))
    model.add(LSTM(50, return_sequences=False))
    model.add(Dense(25))
    model.add(Dense(1))
    model.compile(optimizer="adam", loss="mean_squared_error")

    # Train
    print("Training model...")
    model.fit(x_train, y_train, batch_size=batch_size, epochs=epochs)

    # Predict Test Data
    scaled_preds = model.predict(x_test)
    preds = scaler.inverse_transform(scaled_preds)

    # Actual values
    y_test = scaler.inverse_transform(y_test_scaled.reshape(-1, 1))

    # FUTURE PREDICTION
    last_sequence = scaled[-sequence_len:]
    future_prices = predict_future(model, last_sequence, future_days, scaler)

    # Display future predicted values
    print("\nFuture Predictions:")
    print(future_prices)

    # Plot results
    plt.figure(figsize=(14, 8))

    # Actual Data
    plt.plot(close_df.values, label="Actual Price")

    # Model Predictions
    pred_index = range(train_len, train_len + len(preds))
    plt.plot(pred_index, preds, label="Model Predictions")

    # Future Predictions
    future_index = range(len(close_df), len(close_df) + future_days)
    plt.plot(future_index, future_prices, label="Future Forecast (Next 30 days)", linestyle="--")

    plt.title("Stock Price Prediction (LSTM)")
    plt.xlabel("Time")
    plt.ylabel("Price")
    plt.legend()
    plt.grid(True)
    plt.show()

    print("\nNext Day Prediction:", future_prices[0][0])
    print("Last Day Prediction:", future_prices[-1][0])


if __name__== "__main__":
    main()