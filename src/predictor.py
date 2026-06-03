import pandas as pd
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from datetime import timedelta


def _make_features(df: pd.DataFrame) -> pd.DataFrame:
    """Build feature matrix from OHLCV + rolling stats."""
    feat = pd.DataFrame(index=df.index)
    close = df["Close"]

    for w in [5, 10, 20, 60]:
        feat[f"ma{w}"] = close.rolling(w).mean()
        feat[f"std{w}"] = close.rolling(w).std()

    feat["ret1"] = close.pct_change(1)
    feat["ret5"] = close.pct_change(5)
    feat["ret20"] = close.pct_change(20)
    feat["volume_ma10"] = df["Volume"].rolling(10).mean()
    feat["high_low"] = df["High"] - df["Low"]
    feat["close_open"] = close - df["Open"]
    return feat


def predict_linear(df: pd.DataFrame, days: int = 30) -> pd.DataFrame:
    """Ridge regression on rolling features, predicts `days` ahead."""
    feat = _make_features(df)
    target = df["Close"].shift(-days)

    combined = pd.concat([feat, target.rename("target")], axis=1).dropna()
    X = combined.drop(columns=["target"]).values
    y = combined["target"].values

    if len(X) < 60:
        raise ValueError("データが不足しています（最低60営業日必要）")

    # Time-series split: last 20% as validation
    split = int(len(X) * 0.8)
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X[:split])
    y_train = y[:split]

    model = Ridge(alpha=1.0)
    model.fit(X_train, y_train)

    # Predict future using the most recent feature row
    last_feat = scaler.transform(feat.dropna().iloc[[-1]].values)
    prediction_price = float(model.predict(last_feat)[0])

    # Build a future date index (business days)
    last_date = df.index[-1]
    future_dates = pd.bdate_range(start=last_date + timedelta(days=1), periods=days)

    # Interpolate a smooth path from current close to predicted price
    current_price = float(df["Close"].iloc[-1])
    prices = np.linspace(current_price, prediction_price, days)

    return pd.DataFrame({"predicted_close": prices}, index=future_dates)


def predict_moving_average(df: pd.DataFrame, days: int = 30) -> pd.DataFrame:
    """Weighted moving-average extrapolation with slight mean reversion."""
    close = df["Close"]
    ma20 = float(close.rolling(20).mean().iloc[-1])
    ma60 = float(close.rolling(60).mean().iloc[-1])
    current = float(close.iloc[-1])
    last_ret = float(close.pct_change(5).iloc[-1])

    last_date = df.index[-1]
    future_dates = pd.bdate_range(start=last_date + timedelta(days=1), periods=days)

    prices = []
    price = current
    # Daily drift decays toward the long-term MA
    drift = last_ret / 5
    for i in range(days):
        reversion = (ma60 - price) * 0.005
        drift = drift * 0.95 + reversion
        price = price * (1 + drift)
        prices.append(price)

    return pd.DataFrame({"predicted_close": prices}, index=future_dates)


def predict_prophet(df: pd.DataFrame, days: int = 30) -> pd.DataFrame:
    """Facebook Prophet time-series forecast."""
    from prophet import Prophet  # imported lazily to avoid slow startup

    prophet_df = df[["Close"]].reset_index()
    prophet_df.columns = ["ds", "y"]
    prophet_df["ds"] = pd.to_datetime(prophet_df["ds"])

    model = Prophet(
        daily_seasonality=False,
        weekly_seasonality=True,
        yearly_seasonality=True,
        changepoint_prior_scale=0.05,
    )
    model.fit(prophet_df)

    future = model.make_future_dataframe(periods=days, freq="B")
    forecast = model.predict(future)

    result = forecast[["ds", "yhat", "yhat_lower", "yhat_upper"]].tail(days).copy()
    result = result.set_index("ds")
    result.index = pd.to_datetime(result.index)
    result.columns = ["predicted_close", "lower_bound", "upper_bound"]
    return result
