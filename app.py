# Gold Price Forecast — 3-Month Outlook (StatWise AI)
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import statwise_ai as ai
from statwise_theme import NAVY, ORANGE, apply_skin, footer, kpi_row, note, style_fig

apply_skin("Gold Market — 3-Month Forecast", "🥇")

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
import engine  # noqa: E402

EXAMPLE = Path(__file__).parent / "data" / "GoldPrices1993to2024.csv"
HORIZON = 90


def load_data():
    if st.session_state.get("df") is not None:
        return st.session_state.df, "your uploaded file"
    return engine.normalise(pd.read_csv(EXAMPLE)), "the bundled example dataset (gold, 1993–Apr 2024)"


with st.sidebar:
    st.subheader("Data source")
    src = st.radio("Choose", ["Example dataset", "Upload my own data"], horizontal=True)
    if src == "Upload my own data":
        up = st.file_uploader("CSV or Excel with date + close columns", type=["csv", "xlsx"])
        if up is not None:
            try:
                st.session_state.df = engine.normalise(engine.read_any(up, up.name))
                st.success(f"Loaded {len(st.session_state.df):,} rows.")
            except engine.DataError as e:
                st.session_state.df = None
                st.error(str(e), icon="⚠️")
        if st.button("↩ Back to example data"):
            st.session_state.df = None
            st.rerun()
    if st.session_state.get("df") is None:
        st.download_button("⬇ Download data template (CSV)", engine.normalise(pd.read_csv(EXAMPLE)).head(6).to_csv(index=False).encode(),
                           "gold_template.csv", "text/csv")

df, source_label = load_data()

t1, t2, t3, t4, t5 = st.tabs(["📈 Market overview", "🔮 3-month forecast", "🧠 Model quality",
                              "🤖 AI assistant", "📖 Data structure"])

with t1:
    latest = df.iloc[-1]
    y_ago = df[df["date"] <= latest["date"] - pd.Timedelta(days=365)].iloc[-1]
    yr_ret = (latest["close"] / y_ago["close"] - 1) * 100
    vol30 = df["close"].pct_change().tail(30).std() * np.sqrt(252) * 100
    ath = df["close"].max()
    kpi_row([("Latest close", f"${latest['close']:,.0f}", latest["date"].strftime("%d %b %Y")),
             ("1-year return", f"{yr_ret:+.1f}%", "trailing 12 months"),
             ("30-day volatility", f"{vol30:.1f}%", "annualised, daily returns"),
             ("All-time high", f"${ath:,.0f}", "in the active dataset")])
    note(f"Active dataset: <b>{source_label}</b>.")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df["date"], y=df["close"], name="Gold close (USD/oz)",
                             line=dict(color=NAVY, width=1.6)))
    st.plotly_chart(style_fig(fig, 420, legend_h=False), use_container_width=True)
    yr = engine.yearly_returns(df).tail(25)
    fig2 = px.bar(x=yr.index.strftime("%Y"), y=yr.values,
                  labels={"x": "", "y": "Annual return %"},
                  color=yr.values, color_continuous_scale=[NAVY, ORANGE])
    st.plotly_chart(style_fig(fig2, 300, legend_h=False), use_container_width=True)
    st.caption("Annual returns over the last 25 years — gold's regime shifts are clearly visible.")

with t2:
    st.subheader(f"Recursive {HORIZON}-trading-day forecast (~3 months)")
    note("A random forest is trained to predict the <b>next-day log-return</b> from lags, "
         "rolling means and calendar features. The forecast then walks itself forward "
         f"{HORIZON} trading days. The band is ±1.96 × the model's historical error — "
         "a 95% uncertainty range, <b>not a promise</b>: recursive models converge to "
         "smooth paths, so treat the direction and band, not single points, as the result.")
    fp = f"{len(df)}-{int(df['close'].iloc[-1] * 10)}"

    @st.cache_resource(show_spinner="Training and forecasting…")
    def fit_forecast(_df, _fp):
        res = engine.train(_df)
        fc = engine.forecast(_df, res["model"], HORIZON, res["resid_std"])
        return res, fc
    res, fc = fit_forecast(df, fp)
    fig = go.Figure()
    hist = df.tail(180)
    fig.add_trace(go.Scatter(x=hist["date"], y=hist["close"], name="History (last 180d)",
                             line=dict(color=NAVY, width=2)))
    fig.add_trace(go.Scatter(x=fc["date"], y=fc["upper"], name="95% band", line=dict(width=0),
                             fillcolor="rgba(228,103,38,0.15)"))
    fig.add_trace(go.Scatter(x=fc["date"], y=fc["lower"], line=dict(width=0), fill="tonexty",
                             fillcolor="rgba(228,103,38,0.15)", showlegend=False))
    fig.add_trace(go.Scatter(x=fc["date"], y=fc["close"], name=f"{HORIZON}-day forecast",
                             line=dict(color=ORANGE, dash="dash", width=2.5)))
    st.plotly_chart(style_fig(fig, 440), use_container_width=True)
    chg = (fc["close"].iloc[-1] / df["close"].iloc[-1] - 1) * 100
    kpi_row([("Last actual", f"${df['close'].iloc[-1]:,.0f}", ""),
             (f"Forecast ({HORIZON}d)", f"${fc['close'].iloc[-1]:,.0f}", f"{chg:+.1f}% vs today"),
             ("95% range", f"${fc['lower'].iloc[-1]:,.0f}–${fc['upper'].iloc[-1]:,.0f}", "uncertainty band"),
             ("Direction", "▲ up" if chg >= 0 else "▼ down", "model-implied, not advice")])
    st.download_button("⬇ Download forecast (CSV)", fc.to_csv(index=False).encode(),
                       "gold_forecast_90d.csv", "text/csv")

with t3:
    st.subheader("Model quality on held-out history")
    kpi_row([("Directional accuracy", f"{res['directional']:.1%}", "up/down days called correctly"),
             ("Return MAE", f"{res['mae']:.4f}", "avg |error| in daily log-return"),
             ("R² (returns)", f"{res['r2']:.3f}", "returns are hard — low R² is normal"),
             ("Test rows", f"{res['n_test']:,}", f"of {res['n_test'] + res['n_train']:,}")])
    note("Honesty note: next-day return R² near zero is <b>expected</b> in liquid markets — "
         "the value here is the disciplined pipeline and the directional skill, not oracle-like precision. "
         "This tool is for orientation, not automated trading.", warn=True)
    imp = res["importance"].sort_values()[-10:]
    fig = px.bar(x=imp.values, y=imp.index, orientation="h",
                 labels={"x": "Importance", "y": ""}, color_discrete_sequence=[NAVY])
    st.plotly_chart(style_fig(fig, 340, legend_h=False), use_container_width=True)

with t4:
    yr10 = engine.yearly_returns(df).tail(10)
    ctx = (f"Gold daily closes {df['date'].min():%Y}–{df['date'].max():%Y}, {len(df):,} rows. "
           f"Latest ${df['close'].iloc[-1]:,.0f}; 1y return {yr_ret:+.1f}%; 30d annualised vol {vol30:.1f}%. "
           f"Yearly returns last 10 years: " + ", ".join(f"{y:%Y}: {v:+.1f}%" for y, v in yr10.items())
           + f". Model 90-day path: {chg:+.1f}% with 95% band ${fc['lower'].iloc[-1]:,.0f}–${fc['upper'].iloc[-1]:,.0f}.")
    fb = ("<b>Built-in summary:</b><br>"
          + " · ".join((f"latest ${df['close'].iloc[-1]:,.0f}", f"1y return {yr_ret:+.1f}%",
                        f"annualised 30d vol {vol30:.1f}%",
                        f"best recent year: {yr10.idxmax():%Y} at {yr10.max():+.1f}%")))
    ai.ai_tab(ctx, fb, "gold")

with t5:
    st.subheader("Required data structure")
    note("Minimum: one <b>date</b> column and one <b>close</b> price column. The bundled example "
         "file (Brazilian brokerage export) is mapped automatically: Data→date, Último→close, "
         "Abertura→open, Máxima→high, Mínima→low, Vol.→volume, Var%→change_pct.")
    spec = pd.DataFrame({
        "Column (any spelling below)": ["date / Data", "close / Último", "open / Abertura",
                                        "high / Máxima", "low / Mínima", "volume / Vol.", "change_pct / Var%"],
        "Type": ["date", "number"] + ["number (optional)"] * 5,
        "Description": ["Trading day", "Daily closing price (required, the analysis target)",
                        "Daily open", "Daily high", "Daily low",
                        "Volume (strings like '277,2K' are cleaned)", "Daily % change (comma decimals accepted)"],
    })
    st.dataframe(spec, use_container_width=True, hide_index=True)
    st.caption("Pipeline: normalise headers → clean numerics → lag/rolling features → random forest on "
               "next-day log-returns (80/20 chronological split) → recursive 90-day forecast with "
               "uncertainty band from historical residuals. Retrains on every upload.")

footer()
