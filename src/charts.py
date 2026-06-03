import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots


def candlestick_chart(df: pd.DataFrame, ticker: str, show_ma: bool = True, show_bb: bool = False) -> go.Figure:
    fig = make_subplots(
        rows=3, cols=1, shared_xaxes=True,
        row_heights=[0.6, 0.2, 0.2],
        vertical_spacing=0.03,
        subplot_titles=("株価", "出来高", "RSI"),
    )

    # Candlestick
    fig.add_trace(go.Candlestick(
        x=df.index, open=df["Open"], high=df["High"],
        low=df["Low"], close=df["Close"],
        name="株価", increasing_line_color="#26a69a", decreasing_line_color="#ef5350",
    ), row=1, col=1)

    colors = {"MA5": "#ff9800", "MA25": "#2196F3", "MA75": "#9c27b0"}
    if show_ma:
        for ma, color in colors.items():
            if ma in df.columns:
                fig.add_trace(go.Scatter(x=df.index, y=df[ma], name=ma, line=dict(color=color, width=1)), row=1, col=1)

    if show_bb and "BB_upper" in df.columns:
        fig.add_trace(go.Scatter(x=df.index, y=df["BB_upper"], name="BB上限", line=dict(color="gray", dash="dot", width=1)), row=1, col=1)
        fig.add_trace(go.Scatter(x=df.index, y=df["BB_lower"], name="BB下限", line=dict(color="gray", dash="dot", width=1), fill="tonexty", fillcolor="rgba(128,128,128,0.1)"), row=1, col=1)

    # Volume
    bar_colors = ["#26a69a" if c >= o else "#ef5350" for c, o in zip(df["Close"], df["Open"])]
    fig.add_trace(go.Bar(x=df.index, y=df["Volume"], name="出来高", marker_color=bar_colors, showlegend=False), row=2, col=1)

    # RSI
    if "RSI" in df.columns:
        fig.add_trace(go.Scatter(x=df.index, y=df["RSI"], name="RSI", line=dict(color="#ff5722", width=1.5)), row=3, col=1)
        fig.add_hline(y=70, line_dash="dot", line_color="red", row=3, col=1)
        fig.add_hline(y=30, line_dash="dot", line_color="green", row=3, col=1)

    fig.update_layout(
        title=f"{ticker} 株価チャート",
        xaxis_rangeslider_visible=False,
        height=700,
        template="plotly_dark",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    fig.update_yaxes(title_text="価格", row=1, col=1)
    fig.update_yaxes(title_text="RSI", row=3, col=1)
    return fig


def prediction_chart(
    df: pd.DataFrame,
    pred_df: pd.DataFrame,
    ticker: str,
    model_name: str,
) -> go.Figure:
    fig = go.Figure()

    # Historical (last 90 days for readability)
    hist = df["Close"].iloc[-90:]
    fig.add_trace(go.Scatter(
        x=hist.index, y=hist,
        name="実績", line=dict(color="#2196F3", width=2),
    ))

    # Confidence band (if available)
    if "lower_bound" in pred_df.columns:
        fig.add_trace(go.Scatter(
            x=list(pred_df.index) + list(pred_df.index[::-1]),
            y=list(pred_df["upper_bound"]) + list(pred_df["lower_bound"][::-1]),
            fill="toself", fillcolor="rgba(255,152,0,0.15)",
            line=dict(color="rgba(255,255,255,0)"),
            name="予測範囲 (95%CI)",
        ))

    fig.add_trace(go.Scatter(
        x=pred_df.index, y=pred_df["predicted_close"],
        name=f"予測 ({model_name})",
        line=dict(color="#ff9800", width=2, dash="dash"),
    ))

    # Divider line
    fig.add_vline(x=df.index[-1], line_dash="dot", line_color="white", annotation_text="現在", annotation_position="top right")

    fig.update_layout(
        title=f"{ticker} 株価予測 — {model_name}",
        xaxis_title="日付",
        yaxis_title="価格",
        template="plotly_dark",
        height=500,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig


def macd_chart(df: pd.DataFrame) -> go.Figure:
    fig = make_subplots(rows=1, cols=1)
    fig.add_trace(go.Scatter(x=df.index, y=df["MACD"], name="MACD", line=dict(color="#2196F3")))
    fig.add_trace(go.Scatter(x=df.index, y=df["MACD_signal"], name="シグナル", line=dict(color="#ff9800")))
    colors = ["#26a69a" if v >= 0 else "#ef5350" for v in df["MACD_hist"]]
    fig.add_trace(go.Bar(x=df.index, y=df["MACD_hist"], name="ヒストグラム", marker_color=colors))
    fig.update_layout(title="MACD", template="plotly_dark", height=300)
    return fig
