import streamlit as st
import pandas as pd

from src.data_fetcher import fetch_stock_data, get_stock_info, POPULAR_STOCKS
from src.indicators import add_technical_indicators
from src.charts import candlestick_chart, prediction_chart, macd_chart
from src.predictor import predict_linear, predict_moving_average, predict_prophet

st.set_page_config(
    page_title="株価予測システム",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.title("📈 株価予測システム")
st.markdown("日本・米国の株価をリアルタイムで取得し、複数モデルで将来価格を予測します。")

# ── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("設定")

    market = st.selectbox("市場", list(POPULAR_STOCKS.keys()))
    stocks = POPULAR_STOCKS[market]

    input_mode = st.radio("銘柄指定", ["リストから選択", "ティッカー直接入力"])

    if input_mode == "リストから選択":
        stock_name = st.selectbox("銘柄", list(stocks.keys()))
        ticker = stocks[stock_name]
        st.caption(f"ティッカー: `{ticker}`")
    else:
        ticker = st.text_input("ティッカーシンボル", placeholder="例: 7203.T / AAPL")
        ticker = ticker.strip().upper()

    st.divider()

    period = st.slider("取得期間 (年)", 1, 5, 2)
    forecast_days = st.slider("予測日数 (営業日)", 5, 90, 30)

    model_name = st.selectbox(
        "予測モデル",
        ["移動平均 (高速)", "線形回帰 (Ridge)", "Prophet (高精度)"],
    )

    show_ma = st.checkbox("移動平均線を表示", value=True)
    show_bb = st.checkbox("ボリンジャーバンドを表示", value=False)
    show_macd = st.checkbox("MACDを表示", value=False)

    run_btn = st.button("実行", type="primary", use_container_width=True)

# ── Main ─────────────────────────────────────────────────────────────────────
if not run_btn:
    st.info("左のサイドバーで銘柄・設定を選択し、「実行」ボタンを押してください。")
    st.stop()

if not ticker:
    st.error("ティッカーシンボルを入力してください。")
    st.stop()

# Data fetch
with st.spinner(f"{ticker} のデータを取得中..."):
    try:
        df_raw = fetch_stock_data(ticker, period_years=period)
        info = get_stock_info(ticker)
    except Exception as e:
        st.error(f"データ取得エラー: {e}")
        st.stop()

df = add_technical_indicators(df_raw)
currency = info["currency"]
current_price = df["Close"].iloc[-1]
prev_price = df["Close"].iloc[-2]
change = current_price - prev_price
change_pct = change / prev_price * 100

# ── KPI Row ──────────────────────────────────────────────────────────────────
st.subheader(f"{info['name']}  ({ticker})")
c1, c2, c3, c4 = st.columns(4)
c1.metric("現在値", f"{current_price:,.2f} {currency}", f"{change:+.2f} ({change_pct:+.2f}%)")
c2.metric("52週高値", f"{df['High'].tail(252).max():,.2f}")
c3.metric("52週安値", f"{df['Low'].tail(252).min():,.2f}")
c4.metric("セクター", info["sector"])

st.divider()

# ── Chart ─────────────────────────────────────────────────────────────────────
st.subheader("株価チャート")
fig_candle = candlestick_chart(df, ticker, show_ma=show_ma, show_bb=show_bb)
st.plotly_chart(fig_candle, use_container_width=True)

if show_macd and "MACD" in df.columns:
    st.plotly_chart(macd_chart(df), use_container_width=True)

# ── Prediction ────────────────────────────────────────────────────────────────
st.divider()
st.subheader(f"株価予測 ({forecast_days} 営業日)")

MODEL_MAP = {
    "移動平均 (高速)": ("移動平均", predict_moving_average),
    "線形回帰 (Ridge)": ("線形回帰", predict_linear),
    "Prophet (高精度)": ("Prophet", predict_prophet),
}

label, predict_fn = MODEL_MAP[model_name]

with st.spinner(f"{label} モデルで予測中..."):
    try:
        pred_df = predict_fn(df_raw, days=forecast_days)
    except Exception as e:
        st.error(f"予測エラー: {e}")
        st.stop()

fig_pred = prediction_chart(df_raw, pred_df, ticker, label)
st.plotly_chart(fig_pred, use_container_width=True)

# ── Prediction Summary ───────────────────────────────────────────────────────
pred_end = pred_df["predicted_close"].iloc[-1]
pred_change = pred_end - current_price
pred_change_pct = pred_change / current_price * 100

cols = st.columns(3)
cols[0].metric("現在値", f"{current_price:,.2f} {currency}")
cols[1].metric(f"{forecast_days}日後の予測値", f"{pred_end:,.2f} {currency}", f"{pred_change:+.2f} ({pred_change_pct:+.2f}%)")
cols[2].metric("モデル", label)

if "lower_bound" in pred_df.columns:
    lo = pred_df["lower_bound"].iloc[-1]
    hi = pred_df["upper_bound"].iloc[-1]
    st.caption(f"予測範囲 (95% CI): {lo:,.2f} ～ {hi:,.2f} {currency}")

# ── Raw Data ─────────────────────────────────────────────────────────────────
with st.expander("直近データを表示"):
    st.dataframe(df_raw.tail(30).sort_index(ascending=False).style.format("{:,.2f}"), use_container_width=True)

st.divider()
st.caption(
    "免責事項: このシステムは教育・研究目的のプロトタイプです。"
    "本システムの予測結果を投資判断の根拠として使用しないでください。"
)
