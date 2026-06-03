import yfinance as yf
import pandas as pd
from datetime import datetime, timedelta


POPULAR_STOCKS = {
    "日本株": {
        "トヨタ自動車": "7203.T",
        "ソニーグループ": "6758.T",
        "ソフトバンクグループ": "9984.T",
        "任天堂": "7974.T",
        "キーエンス": "6861.T",
        "三菱UFJフィナンシャル": "8306.T",
        "NTT": "9432.T",
        "日立製作所": "6501.T",
        "ファナック": "6954.T",
        "リクルートHD": "6098.T",
    },
    "米国株": {
        "Apple": "AAPL",
        "Microsoft": "MSFT",
        "NVIDIA": "NVDA",
        "Alphabet (Google)": "GOOGL",
        "Amazon": "AMZN",
        "Meta Platforms": "META",
        "Tesla": "TSLA",
        "Berkshire Hathaway": "BRK-B",
        "JPMorgan Chase": "JPM",
        "Johnson & Johnson": "JNJ",
    },
}


def fetch_stock_data(ticker: str, period_years: int = 2) -> pd.DataFrame:
    end = datetime.today()
    start = end - timedelta(days=365 * period_years)

    stock = yf.Ticker(ticker)
    df = stock.history(start=start, end=end)

    if df.empty:
        raise ValueError(f"データが取得できませんでした: {ticker}")

    df = df[["Open", "High", "Low", "Close", "Volume"]].copy()
    df.index = pd.to_datetime(df.index).tz_localize(None)
    df = df.sort_index()
    return df


def get_stock_info(ticker: str) -> dict:
    try:
        stock = yf.Ticker(ticker)
        info = stock.info
        return {
            "name": info.get("longName") or info.get("shortName", ticker),
            "currency": info.get("currency", "JPY" if ticker.endswith(".T") else "USD"),
            "sector": info.get("sector", "N/A"),
            "market_cap": info.get("marketCap"),
        }
    except Exception:
        return {"name": ticker, "currency": "JPY" if ticker.endswith(".T") else "USD", "sector": "N/A", "market_cap": None}
