"""
Stock Trend Analysis and Portfolio Performance Dashboard
FIN 330 Final Project

Run locally:
    pip install -r requirements.txt
    streamlit run app.py
"""

import numpy as np
import pandas as pd
import streamlit as st
import altair as alt
import yfinance as yf

TRADING_DAYS = 252  # trading days in one year, used to annualize results

st.set_page_config(
    page_title="Stock Trend & Portfolio Dashboard",
    page_icon=":material/show_chart:",
    layout="wide",
)

# ---------------------------------------------------------------------------
# DESIGN SYSTEM
# Part 1 uses an indigo accent, Part 2 uses a teal accent, so the two tabs
# feel different. Dark panels hold the headline, white cards hold details.
# ---------------------------------------------------------------------------

NAVY = "#1E1B4B"
INDIGO = "#5B5BD6"
TEAL = "#0F9D8A"
AMBER = "#E9A23B"
CORAL = "#F0705A"
MIX_COLORS = ["#5B5BD6", "#0F9D8A", "#E9A23B", "#F0705A", "#C55EA0"]

st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Serif+Display&family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

:root {
  --ink: #1F1D36; --muted: #6E6B85; --line: #ECE9F5; --bg: #FAF9FD;
  --indigo: #5B5BD6; --teal: #0F9D8A; --amber: #E9A23B; --coral: #F0705A;
}

/* ---------- base ---------- */
.stApp { background: var(--bg); }
.stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp p, .stApp li, .stApp label,
.stApp input, .stApp table, .stApp .ds { font-family: 'Plus Jakarta Sans', sans-serif; }
.block-container { padding-top: 2.2rem; max-width: 1280px; }

/* ---------- sidebar: dark control panel ---------- */
[data-testid="stSidebar"] { background: #1E1B4B; }
[data-testid="stSidebar"] h1, [data-testid="stSidebar"] h2, [data-testid="stSidebar"] h3,
[data-testid="stSidebar"] label, [data-testid="stSidebar"] label p { color: #EEF0FF !important; }
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p { color: #A9ADE0 !important; }
[data-testid="stSidebar"] [data-baseweb="input"],
[data-testid="stSidebar"] [data-baseweb="base-input"],
[data-testid="stSidebar"] input { background: #2B2763 !important; color: #FFFFFF !important; border-color: #3B3680 !important; }
[data-testid="stSidebar"] button { color: #EEF0FF; }
[data-testid="stSidebar"] [data-testid="stNumberInput"] button { background: #2B2763; }

/* ---------- tabs as a segmented control ---------- */
.stTabs [data-baseweb="tab-list"] { gap: 6px; background: #EFEDF8; padding: 6px; border-radius: 14px; width: fit-content; }
.stTabs [data-baseweb="tab"] { border-radius: 10px; padding: 8px 20px; height: auto; background: transparent; }
.stTabs [data-baseweb="tab"] p { font-weight: 700; font-size: .95rem; color: var(--muted); }
.stTabs [aria-selected="true"] { background: #FFFFFF; box-shadow: 0 2px 8px rgba(30,27,75,.10); }
.stTabs [aria-selected="true"] p { color: var(--ink); }
.stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"] { display: none; }
/* newer Streamlit versions use role-based tab markup */
.stTabs [role="tablist"] { gap: 6px; background: #EFEDF8; padding: 6px; border-radius: 14px; width: fit-content; border: none !important; box-shadow: none !important; }
.stTabs [role="tablist"]::before, .stTabs [role="tablist"]::after,
.stTabs [role="tab"]::before, .stTabs [role="tab"]::after { display: none !important; }
.stTabs [role="tab"] { border-radius: 10px; padding: 8px 20px !important; border: none !important; box-shadow: none; }
.stTabs [role="tab"] p { font-weight: 700; font-size: .95rem; color: var(--muted); }
.stTabs [role="tab"][aria-selected="true"] { background: #FFFFFF; box-shadow: 0 2px 8px rgba(30,27,75,.10); }
.stTabs [role="tab"][aria-selected="true"] p { color: var(--ink); }
.stTabs .react-aria-SelectionIndicator { display: none !important; }
.stTabs [role="tab"], .stTabs [role="tab"] * { border-bottom: none !important; text-decoration: none; }
.stTabs [role="tablist"] + div, .stTabs [role="tablist"] ~ div[class] { border: none; }

/* ---------- charts sit in white frames ---------- */
[data-testid="stVegaLiteChart"], [data-testid="stArrowVegaLiteChart"] {
  background: #FFFFFF; border: 1px solid var(--line); border-radius: 20px; padding: 0; overflow: hidden;
}
[data-testid="stDataFrame"] { border: 1px solid var(--line); border-radius: 16px; overflow: hidden; }

/* ---------- masthead ---------- */
.masthead { padding: 4px 0 18px; border-bottom: 1px solid var(--line); margin-bottom: 18px; }
.masthead .kicker { font-size: .75rem; font-weight: 800; letter-spacing: .16em; text-transform: uppercase; color: var(--indigo); }
.masthead .title { font-family: 'DM Serif Display', serif; font-size: 2.7rem; color: var(--ink); line-height: 1.1; margin-top: 6px; }
.masthead .sub { color: var(--muted); margin-top: 6px; font-size: 1rem; }

/* ---------- section headers with numbered markers ---------- */
.section { display: flex; align-items: center; gap: 14px; margin: 30px 0 14px; }
.section .num { color: #FFFFFF; font-weight: 800; font-size: .8rem; border-radius: 10px; padding: 6px 9px; letter-spacing: .04em; }
.section .s-title { font-size: 1.25rem; font-weight: 800; color: var(--ink); line-height: 1.2; }
.section .s-sub { font-size: .88rem; color: var(--muted); }

/* ---------- dark headline panel ---------- */
.panel { border-radius: 26px; padding: 28px 32px; color: #FFFFFF; display: flex; flex-wrap: wrap;
         gap: 26px; justify-content: space-between; align-items: center; margin-top: 18px; }
.panel.indigo { background: linear-gradient(135deg, #1E1B4B 0%, #3730A3 100%); }
.panel.teal   { background: linear-gradient(135deg, #073B37 0%, #0F766E 100%); }
.panel .p-kicker { font-size: .78rem; font-weight: 700; letter-spacing: .14em; text-transform: uppercase; opacity: .75; }
.panel .p-big { font-family: 'DM Serif Display', serif; font-size: 3.6rem; line-height: 1; margin: 8px 0 12px; }
.panel .p-desc { display: flex; align-items: center; gap: 10px; flex-wrap: wrap; font-size: .95rem; opacity: .92; }
.panel .p-stats { display: flex; gap: 14px; flex-wrap: wrap; }
.panel .p-stat { background: rgba(255,255,255,.09); border: 1px solid rgba(255,255,255,.14);
                 border-radius: 18px; padding: 14px 20px; min-width: 200px; }
.panel .p-stat .k { font-size: .78rem; opacity: .75; font-weight: 600; }
.panel .p-stat .v { font-size: 1.6rem; font-weight: 800; margin-top: 2px; }
.panel .p-stat .d { font-size: .82rem; opacity: .8; margin-top: 2px; }

/* ---------- pills ---------- */
.badge { display: inline-flex; align-items: center; gap: 7px; padding: 4px 12px; border-radius: 999px;
         font-size: .8rem; font-weight: 800; white-space: nowrap; }
.badge::before { content: ""; width: 8px; height: 8px; border-radius: 50%; background: currentColor; }
.badge.good { background: #DDF6F1; color: #0B6B60; }
.badge.bad  { background: #FDE3DD; color: #A8321F; }
.badge.warn { background: #FCEFD3; color: #8A5A05; }
.badge.info { background: #E9E8FD; color: #3F3FB0; }

/* ---------- gauge cards ---------- */
.gauge-card { background: #FFFFFF; border: 1px solid var(--line); border-radius: 22px; padding: 22px 24px; }
.gauge-card .g-head { display: flex; justify-content: space-between; align-items: flex-start; gap: 10px; }
.gauge-card .g-label { font-size: .85rem; font-weight: 700; color: var(--muted); }
.gauge-card .g-value { font-size: 2.4rem; font-weight: 800; color: var(--ink); line-height: 1.1; margin-top: 4px; }
.track { position: relative; height: 12px; margin: 22px 0 6px; }
.track .bands { position: absolute; inset: 0; border-radius: 999px; overflow: hidden; display: flex; }
.track .marker { position: absolute; top: -7px; width: 6px; height: 26px; background: var(--ink);
                 border: 2px solid #FFFFFF; border-radius: 6px; transform: translateX(-50%); box-shadow: 0 1px 4px rgba(0,0,0,.25); }
.scale { position: relative; height: 34px; font-size: .74rem; color: var(--muted); }
.scale .tick { position: absolute; top: 0; transform: translateX(-50%); font-weight: 700; }
.scale .zone { position: absolute; top: 16px; transform: translateX(-50%); white-space: nowrap; }

/* ---------- verdict block ---------- */
.verdict { border-radius: 26px; padding: 26px 30px; color: #FFFFFF; display: flex; flex-wrap: wrap; gap: 22px 30px; align-items: center; }
.verdict.good { background: #0F766E; }
.verdict.bad  { background: #B4232C; }
.verdict.warn { background: #B7791F; }
.verdict .v-k { font-size: .78rem; font-weight: 700; letter-spacing: .14em; text-transform: uppercase; opacity: .8; }
.verdict .v-call { font-family: 'DM Serif Display', serif; font-size: 4rem; line-height: 1; margin-top: 4px; }
.verdict .v-rows { flex: 1; display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 12px; }
.verdict .v-row { background: rgba(255,255,255,.15); border-radius: 16px; padding: 12px 16px; }
.verdict .v-row .k { font-size: .72rem; font-weight: 700; letter-spacing: .1em; text-transform: uppercase; opacity: .8; }
.verdict .v-row .v { font-size: 1.1rem; font-weight: 800; margin-top: 2px; }
.verdict .v-reason { flex-basis: 100%; border-top: 1px solid rgba(255,255,255,.25); padding-top: 14px; font-size: .95rem; }

/* ---------- head-to-head scorecard ---------- */
.h2h { width: 100%; border-collapse: separate; border-spacing: 0; background: #FFFFFF;
       border: 1px solid var(--line); border-radius: 22px; overflow: hidden; }
.h2h th { text-align: left; font-size: .74rem; font-weight: 800; letter-spacing: .12em; text-transform: uppercase;
          color: var(--muted); padding: 14px 22px; background: #F6F5FB; border: none; }
.h2h td { padding: 16px 22px; border: none; border-top: 1px solid var(--line); font-size: 1.25rem; font-weight: 800; color: var(--ink); }
.h2h td.metric { font-size: .95rem; font-weight: 700; }
.h2h td.metric span { display: block; font-size: .78rem; font-weight: 500; color: var(--muted); }
.h2h td.win { background: #E6F6F2; color: #0B6B60; }
.h2h .tag { font-size: .68rem; font-weight: 800; background: #0F9D8A; color: #FFFFFF; border-radius: 999px;
            padding: 3px 9px; margin-left: 10px; vertical-align: middle; letter-spacing: .04em; }

/* ---------- portfolio mix bar ---------- */
.mix-wrap { background: #FFFFFF; border: 1px solid var(--line); border-radius: 22px; padding: 20px 22px; }
.mix { display: flex; height: 46px; border-radius: 14px; overflow: hidden; }
.mix .seg { display: flex; align-items: center; justify-content: center; color: #FFFFFF; font-weight: 800; font-size: .85rem; }
.mix-legend { display: flex; flex-wrap: wrap; gap: 8px 22px; margin-top: 14px; font-size: .85rem; color: var(--muted); }
.mix-legend b { color: var(--ink); }
.mix-legend .dot { display: inline-block; width: 10px; height: 10px; border-radius: 3px; margin-right: 7px; vertical-align: middle; }

/* ---------- insight cards ---------- */
.insight { background: #FFFFFF; border: 1px solid var(--line); border-top: 6px solid; border-radius: 20px; padding: 18px 20px; min-height: 150px; }
.insight.good { border-top-color: #0F9D8A; }
.insight.bad  { border-top-color: #F0705A; }
.insight.warn { border-top-color: #E9A23B; }
.insight .i-k { font-size: .74rem; font-weight: 800; letter-spacing: .12em; text-transform: uppercase; color: var(--muted); }
.insight .i-head { font-size: 1.2rem; font-weight: 800; color: var(--ink); margin: 6px 0; }
.insight .i-body { font-size: .92rem; color: #46435E; }
.overall { border-radius: 18px; padding: 18px 22px; font-weight: 700; font-size: 1rem; margin-top: 16px; }
.overall.good { background: #E6F6F2; color: #0B6B60; }
.overall.warn { background: #FCF1DA; color: #8A5A05; }
.overall.bad  { background: #FDE6E1; color: #A8321F; }
</style>
""",
    unsafe_allow_html=True,
)


def show(html: str, where=st):
    """Render a block of HTML (used for the custom design pieces)."""
    where.markdown(html, unsafe_allow_html=True)


def badge(text: str, kind: str) -> str:
    """Small colored pill. kind is good, bad, warn or info."""
    return f'<span class="badge {kind}">{text}</span>'


def section(num: str, title: str, subtitle: str, accent: str) -> str:
    """Numbered section header."""
    return (f'<div class="section"><span class="num" style="background:{accent}">{num}</span>'
            f'<div><div class="s-title">{title}</div><div class="s-sub">{subtitle}</div></div></div>')


def gauge_card(label, value_text, status_html, value, max_value, bands, ticks):
    """Card with a big number and a colored scale showing where the value sits.

    bands: list of (start, end, color, zone name)
    ticks: list of numbers to print under the scale
    """
    pos = min(max(value / max_value, 0), 1) * 100
    band_html = "".join(
        f'<div style="width:{(end - start) / max_value * 100}%;background:{color}"></div>'
        for start, end, color, _ in bands
    )
    tick_html = "".join(
        f'<span class="tick" style="left:{t / max_value * 100}%">{t}</span>' for t in ticks
    )
    zone_html = "".join(
        f'<span class="zone" style="left:{(start + end) / 2 / max_value * 100}%">{name}</span>'
        for start, end, _, name in bands
    )
    return f"""
<div class="gauge-card">
  <div class="g-head">
    <div><div class="g-label">{label}</div><div class="g-value">{value_text}</div></div>
    {status_html}
  </div>
  <div class="track"><div class="bands">{band_html}</div><div class="marker" style="left:{pos}%"></div></div>
  <div class="scale">{tick_html}{zone_html}</div>
</div>"""


def finish(chart):
    """Shared chart styling: soft grid, muted labels, no outer border."""
    font = "Plus Jakarta Sans"
    return (
        chart.configure(background="#FFFFFF", padding={"left": 16, "right": 22, "top": 14, "bottom": 10})
        .configure_axis(labelColor="#6E6B85", titleColor="#6E6B85", gridColor="#EFEDF5",
                             domain=False, tickColor="#EFEDF5", labelFont=font, titleFont=font)
        .configure_legend(labelFont=font, labelColor="#1F1D36", symbolType="circle")
        .configure_view(strokeWidth=0)
    )


TREND_KIND = {"Strong Uptrend": "good", "Strong Downtrend": "bad", "Mixed Trend": "warn"}
TREND_TEXT = {
    "Strong Uptrend": "Price is above both averages, and the short-term average leads.",
    "Strong Downtrend": "Price is below both averages, and the short-term average trails.",
    "Mixed Trend": "Price and the two averages are not lined up in one direction.",
}
RSI_KIND = {"Overbought": "warn", "Oversold": "warn", "Neutral": "info"}
VOL_KIND = {"High": "bad", "Medium": "warn", "Low": "good"}
CALL_KIND = {"Buy": "good", "Sell": "bad", "Hold": "warn"}

# ---------------------------------------------------------------------------
# DATA DOWNLOAD
# ---------------------------------------------------------------------------

@st.cache_data(ttl=3600, show_spinner=False)
def download_closes(tickers: tuple, period: str) -> pd.DataFrame:
    """Download daily closing prices from Yahoo Finance.

    Returns a table with one column per ticker and one row per trading day.
    """
    raw = yf.download(list(tickers), period=period, auto_adjust=True, progress=False)
    if raw is None or raw.empty:
        return pd.DataFrame()
    closes = raw["Close"]
    if isinstance(closes, pd.Series):  # a single ticker can come back as a Series
        closes = closes.to_frame(name=tickers[0])
    return closes


def get_closes(tickers: list, period: str):
    """Return (prices, failed). 'failed' lists tickers with no usable data."""
    closes = download_closes(tuple(tickers), period)
    failed = [
        t for t in tickers
        if t not in closes.columns or closes[t].dropna().empty
    ]
    return closes, failed


def line_chart(data: pd.DataFrame, y_title: str, y_format: str, colors: list):
    """Line chart with hover tooltips. Each column of 'data' becomes one line."""
    long = (
        data.reset_index(names="Date")
        .melt("Date", var_name="Series", value_name="Value")
        .dropna()
    )
    chart = (
        alt.Chart(long)
        .mark_line(strokeWidth=2.5)
        .encode(
            x=alt.X("Date:T", title=None),
            y=alt.Y("Value:Q", title=y_title, scale=alt.Scale(zero=False),
                    axis=alt.Axis(format=y_format)),
            color=alt.Color("Series:N",
                            scale=alt.Scale(domain=list(data.columns), range=colors),
                            legend=alt.Legend(orient="top", title=None)),
            tooltip=[alt.Tooltip("Date:T"), "Series:N",
                     alt.Tooltip("Value:Q", format=y_format)],
        )
        .properties(height=330)
    )
    return finish(chart)


# ---------------------------------------------------------------------------
# PART 1 CALCULATIONS: single stock
# ---------------------------------------------------------------------------

def rsi(prices: pd.Series, window: int = 14) -> pd.Series:
    """14-day Relative Strength Index (0 to 100).

    Uses the simple average of up-moves and down-moves over the window.
    """
    change = prices.diff()
    gain = change.clip(lower=0)      # keep only the up-days
    loss = -change.clip(upper=0)     # keep only the down-days, as positive numbers
    avg_gain = gain.rolling(window).mean()
    avg_loss = loss.rolling(window).mean()
    strength = avg_gain / avg_loss   # ratio of average up-move to average down-move
    return 100 - 100 / (1 + strength)


def trend_label(price: float, ma20: float, ma50: float) -> str:
    """Trend rules from the project instructions."""
    if price > ma20 > ma50:
        return "Strong Uptrend"
    if price < ma20 < ma50:
        return "Strong Downtrend"
    return "Mixed Trend"


def rsi_label(value: float) -> str:
    if value > 70:
        return "Overbought"
    if value < 30:
        return "Oversold"
    return "Neutral"


def vol_label(value: float) -> str:
    """value is annualized volatility as a decimal (0.30 means 30%)."""
    if value > 0.40:
        return "High"
    if value > 0.25:
        return "Medium"
    return "Low"


def recommend(trend: str, rsi_result: str, vol_result: str):
    """Combine the signals into Buy, Sell, or Hold. Returns (call, reason)."""
    if trend == "Strong Uptrend" and rsi_result != "Overbought":
        call, reason = "Buy", "the stock is in a strong uptrend and RSI is not overbought"
    elif trend == "Strong Downtrend" and rsi_result != "Oversold":
        call, reason = "Sell", "the stock is in a strong downtrend and RSI is not oversold"
    else:
        call, reason = "Hold", "the trend and RSI do not give a clear buy or sell signal"

    # Rule: high volatility downgrades a Buy to a Hold (risk control)
    if call == "Buy" and vol_result == "High":
        call = "Hold"
        reason = "the trend is up, but volatility is high, so the Buy is downgraded to Hold"
    return call, reason


def vs_average(price: float, average: float) -> str:
    """Plain-English distance between price and a moving average."""
    gap = price / average - 1
    return f"Price {abs(gap):.1%} {'above' if gap >= 0 else 'below'}"


def stock_tab(ticker: str):
    # Step 1-2: download 6 months of data and use the closing prices
    closes, failed = get_closes([ticker], "6mo")
    if failed:
        st.error(f"No price data found for {ticker}. Check the ticker symbol.")
        return
    price = closes[ticker].dropna()
    if len(price) < 51:
        st.error("Not enough price history to calculate a 50-day moving average.")
        return

    # Step 3: current price and moving averages
    current = price.iloc[-1]
    ma20 = price.rolling(20).mean()          # 20-day moving average
    ma50 = price.rolling(50).mean()          # 50-day moving average
    ma20_now, ma50_now = ma20.iloc[-1], ma50.iloc[-1]

    # Step 4: trend
    trend = trend_label(current, ma20_now, ma50_now)

    # Step 5-6: RSI
    rsi_series = rsi(price, 14)
    rsi_now = rsi_series.iloc[-1]
    rsi_result = rsi_label(rsi_now)

    # Step 7-8: 20-day annualized volatility from daily returns
    daily_returns = price.pct_change().dropna()
    vol_now = daily_returns.tail(20).std() * np.sqrt(TRADING_DAYS)
    vol_result = vol_label(vol_now)

    # Step 9: recommendation
    call, reason = recommend(trend, rsi_result, vol_result)

    # Headline panel
    show(f"""
<div class="panel indigo">
  <div>
    <div class="p-kicker">{ticker} &middot; latest close</div>
    <div class="p-big">${current:,.2f}</div>
    <div class="p-desc">{badge(trend, TREND_KIND[trend])}<span>{TREND_TEXT[trend]}</span></div>
  </div>
  <div class="p-stats">
    <div class="p-stat"><div class="k">20-day moving average</div><div class="v">${ma20_now:,.2f}</div>
      <div class="d">{vs_average(current, ma20_now)}</div></div>
    <div class="p-stat"><div class="k">50-day moving average</div><div class="v">${ma50_now:,.2f}</div>
      <div class="d">{vs_average(current, ma50_now)}</div></div>
  </div>
</div>""")

    # 01 Trend chart
    show(section("01", "Trend", "Closing price with the 20-day and 50-day moving averages, last 6 months", INDIGO))
    chart_data = pd.DataFrame({"Close": price, "20-day MA": ma20, "50-day MA": ma50})
    st.altair_chart(line_chart(chart_data, "Price ($)", "$,.0f", [NAVY, AMBER, TEAL]))

    # 02 Momentum and risk gauges
    show(section("02", "Momentum and risk", "How stretched the price is, and how much it swings", INDIGO))
    g1, g2 = st.columns(2, gap="medium")
    show(gauge_card(
        "RSI (14-day momentum)", f"{rsi_now:.1f}", badge(rsi_result, RSI_KIND[rsi_result]),
        rsi_now, 100,
        [(0, 30, "#BFE8DF", "Oversold"), (30, 70, "#DCDAF7", "Neutral"), (70, 100, "#F9C9BE", "Overbought")],
        [0, 30, 70, 100],
    ), g1)
    show(gauge_card(
        "Volatility (20-day, annualized)", f"{vol_now:.1%}", badge(f"{vol_result} risk", VOL_KIND[vol_result]),
        vol_now * 100, 60,
        [(0, 25, "#BFE8DF", "Low"), (25, 40, "#F7DFA9", "Medium"), (40, 60, "#F9C9BE", "High")],
        [0, 25, 40, 60],
    ), g2)

    # 03 Verdict
    show(section("03", "Verdict", "Buy, Sell or Hold from the combined signals", INDIGO))
    show(f"""
<div class="verdict {CALL_KIND[call]}">
  <div><div class="v-k">Recommendation</div><div class="v-call">{call}</div></div>
  <div class="v-rows">
    <div class="v-row"><div class="k">Trend</div><div class="v">{trend}</div></div>
    <div class="v-row"><div class="k">RSI</div><div class="v">{rsi_now:.1f} &middot; {rsi_result}</div></div>
    <div class="v-row"><div class="k">Volatility</div><div class="v">{vol_now:.1%} &middot; {vol_result}</div></div>
  </div>
  <div class="v-reason">The signals point to <b>{call.lower()}</b> because {reason}.</div>
</div>""")

    st.write("")
    with st.expander("How each number is calculated"):
        st.markdown(
            """
- **Current price:** the most recent closing price.
- **Moving average:** the average closing price over the last 20 or 50 trading days.
- **Trend:** Strong Uptrend if price > 20-day MA > 50-day MA; Strong Downtrend if price < 20-day MA < 50-day MA; otherwise Mixed.
- **RSI:** 100 − 100 / (1 + average gain ÷ average loss) over 14 days. Above 70 is Overbought, below 30 is Oversold.
- **Volatility:** standard deviation of the last 20 daily returns × √252. Above 40% is High, above 25% is Medium, otherwise Low.
- **Recommendation:** Buy in a strong uptrend unless RSI is overbought; Sell in a strong downtrend unless RSI is oversold; otherwise Hold. High volatility downgrades a Buy to Hold.
            """
        )


# ---------------------------------------------------------------------------
# PART 2 CALCULATIONS: portfolio
# ---------------------------------------------------------------------------

def performance(daily: pd.Series, risk_free: float) -> dict:
    """Summary statistics for one daily return series."""
    total_return = (1 + daily).prod() - 1                  # growth over the whole year
    annual_return = daily.mean() * TRADING_DAYS            # average daily return × 252
    annual_vol = daily.std() * np.sqrt(TRADING_DAYS)       # daily risk scaled to a year
    sharpe = (annual_return - risk_free) / annual_vol if annual_vol > 0 else np.nan
    return {
        "Total return": total_return,
        "Annualized return": annual_return,
        "Annualized volatility": annual_vol,
        "Sharpe ratio": sharpe,
    }


def portfolio_tab(tickers: list, weights: list, benchmark: str, risk_free: float, total_weight: float):
    # Input checks
    problems = []
    if any(not t for t in tickers):
        problems.append("Every portfolio slot needs a ticker.")
    if len(set(tickers)) < len(tickers):
        problems.append("Portfolio tickers must all be different.")
    if abs(total_weight - 1) > 0.001:
        problems.append(f"The weights total {total_weight:.2f}. They must total 1.00.")
    if not benchmark:
        problems.append("Enter a benchmark ticker in the sidebar.")
    if problems:
        for p in problems:
            st.error(p)
        return

    # Step 1: download 1 year of prices for the stocks and the benchmark
    all_tickers = list(dict.fromkeys(tickers + [benchmark]))
    closes, failed = get_closes(all_tickers, "1y")
    if failed:
        st.error(f"No price data found for: {', '.join(failed)}. Check the ticker symbols.")
        return

    # Step 2: daily returns for each stock, the portfolio, and the benchmark
    returns = closes.pct_change().dropna()
    if len(returns) < 30:
        st.error("Not enough price history to analyze this portfolio.")
        return

    bench_label = f"Benchmark ({benchmark})"
    stock_returns = returns[tickers]
    w = np.array(weights)
    # Portfolio daily return = weighted sum of each stock's daily return
    port_returns = pd.Series(stock_returns.values @ w, index=returns.index, name="Portfolio")
    bench_returns = returns[benchmark]

    # Step 3-5: total return, volatility, and Sharpe ratio for every line
    rows = {t: performance(stock_returns[t], risk_free) for t in tickers}
    rows["Portfolio"] = performance(port_returns, risk_free)
    rows[bench_label] = performance(bench_returns, risk_free)
    table = pd.DataFrame(rows).T

    port = rows["Portfolio"]
    bench = rows[bench_label]
    relative = port["Total return"] - bench["Total return"]
    beat = relative > 0
    more_risky = port["Annualized volatility"] > bench["Annualized volatility"]
    more_efficient = port["Sharpe ratio"] > bench["Sharpe ratio"]

    # Headline panel
    show(f"""
<div class="panel teal">
  <div>
    <div class="p-kicker">Portfolio vs. {benchmark} &middot; past 12 months</div>
    <div class="p-big">{relative:+.2%}</div>
    <div class="p-desc">{badge("Beat the market", "good") if beat else badge("Trailed the market", "bad")}
      <span>Difference in total return between the portfolio and {benchmark}.</span></div>
  </div>
  <div class="p-stats">
    <div class="p-stat"><div class="k">Portfolio total return</div><div class="v">{port['Total return']:.2%}</div>
      <div class="d">Five stocks, weighted</div></div>
    <div class="p-stat"><div class="k">{benchmark} total return</div><div class="v">{bench['Total return']:.2%}</div>
      <div class="d">The market benchmark</div></div>
  </div>
</div>""")

    # 01 Portfolio mix (shows the inputs)
    show(section("01", "Portfolio mix", f"Weights used for each stock. Benchmark: {benchmark}. Risk-free rate: {risk_free:.2%}.", TEAL))
    segs = "".join(
        f'<div class="seg" style="width:{wt * 100}%;background:{MIX_COLORS[i]}">{f"{wt:.0%}" if wt >= 0.08 else ""}</div>'
        for i, wt in enumerate(weights) if wt > 0
    )
    legend = "".join(
        f'<span><span class="dot" style="background:{MIX_COLORS[i]}"></span><b>{t}</b> {wt:.0%}</span>'
        for i, (t, wt) in enumerate(zip(tickers, weights))
    )
    show(f'<div class="mix-wrap"><div class="mix">{segs}</div><div class="mix-legend">{legend}</div></div>')

    # 02 Head-to-head scorecard
    show(section("02", "Head-to-head", "The portfolio against the benchmark on return, risk and risk-adjusted return", TEAL))

    def cell(text, wins):
        return f'<td class="win">{text}<span class="tag">BETTER</span></td>' if wins else f"<td>{text}</td>"

    port_ret_better = port["Total return"] > bench["Total return"]
    port_vol_better = port["Annualized volatility"] < bench["Annualized volatility"]
    port_sharpe_better = port["Sharpe ratio"] > bench["Sharpe ratio"]
    show(f"""
<table class="h2h">
  <tr><th>Measure</th><th>Portfolio</th><th>{benchmark}</th></tr>
  <tr><td class="metric">Total return<span>Higher is better</span></td>
      {cell(f"{port['Total return']:.2%}", port_ret_better)}{cell(f"{bench['Total return']:.2%}", not port_ret_better)}</tr>
  <tr><td class="metric">Annualized volatility<span>Lower is better (less risk)</span></td>
      {cell(f"{port['Annualized volatility']:.2%}", port_vol_better)}{cell(f"{bench['Annualized volatility']:.2%}", not port_vol_better)}</tr>
  <tr><td class="metric">Sharpe ratio<span>Higher is better (return per unit of risk)</span></td>
      {cell(f"{port['Sharpe ratio']:.2f}", port_sharpe_better)}{cell(f"{bench['Sharpe ratio']:.2f}", not port_sharpe_better)}</tr>
</table>""")

    # 03 Charts
    show(section("03", "Performance over time", "How $1 grew, and how each holding did over the year", TEAL))
    left, right = st.columns([3, 2], gap="medium")
    with left:
        growth = pd.DataFrame({
            "Portfolio": (1 + port_returns).cumprod(),
            bench_label: (1 + bench_returns).cumprod(),
        })
        st.altair_chart(line_chart(growth, "Value of $1", "$.2f", [TEAL, CORAL]))
    with right:
        bar_data = table["Total return"].rename_axis("Holding").reset_index()
        bar_data["Type"] = ["Stock"] * len(tickers) + ["Portfolio", "Benchmark"]
        bars = (
            alt.Chart(bar_data)
            .mark_bar(cornerRadiusEnd=6)
            .encode(
                y=alt.Y("Holding:N", sort=list(bar_data["Holding"]), title=None),
                x=alt.X("Total return:Q", title="Total return", axis=alt.Axis(format="%")),
                color=alt.Color("Type:N",
                                scale=alt.Scale(domain=["Stock", "Portfolio", "Benchmark"],
                                                range=["#B9DED7", TEAL, CORAL]),
                                legend=alt.Legend(orient="top", title=None)),
                tooltip=["Holding", alt.Tooltip("Total return:Q", format=".2%")],
            )
            .properties(height=330)
        )
        st.altair_chart(finish(bars))

    # 04 Holdings table
    show(section("04", "Holding by holding", "Return, risk and Sharpe ratio for every stock, the portfolio and the benchmark", TEAL))
    display = table.rename_axis("Holding").reset_index()

    def highlight(row):
        if row["Holding"] == "Portfolio":
            return ["background-color: #E6F6F2; font-weight: 700"] * len(row)
        if row["Holding"] == bench_label:
            return ["background-color: #FDECE7; font-weight: 700"] * len(row)
        return [""] * len(row)

    def red_if_negative(value):
        return "color: #A8321F" if isinstance(value, float) and value < 0 else ""

    styled = (
        display.style
        .apply(highlight, axis=1)
        .map(red_if_negative, subset=["Total return", "Annualized return", "Sharpe ratio"])
        .format({
            "Total return": "{:.2%}",
            "Annualized return": "{:.2%}",
            "Annualized volatility": "{:.2%}",
            "Sharpe ratio": "{:.2f}",
        })
    )
    st.dataframe(styled, hide_index=True)

    # 05 Interpretation
    show(section("05", "What it means", "Plain-English reading of the results", TEAL))
    i1, i2, i3 = st.columns(3, gap="medium")
    show(f"""<div class="insight {'good' if beat else 'bad'}"><div class="i-k">Return</div>
<div class="i-head">{'Beat' if beat else 'Trailed'} the market</div>
<div class="i-body">The portfolio {'beat' if beat else 'trailed'} {benchmark} by {abs(relative):.2%}
({port['Total return']:.2%} vs. {bench['Total return']:.2%}).</div></div>""", i1)
    show(f"""<div class="insight {'warn' if more_risky else 'good'}"><div class="i-k">Risk</div>
<div class="i-head">{'More' if more_risky else 'Less'} risky</div>
<div class="i-body">The portfolio's volatility was {port['Annualized volatility']:.2%}
vs. {bench['Annualized volatility']:.2%} for {benchmark}.</div></div>""", i2)
    show(f"""<div class="insight {'good' if more_efficient else 'bad'}"><div class="i-k">Risk-adjusted</div>
<div class="i-head">{'More' if more_efficient else 'Less'} efficient</div>
<div class="i-body">Sharpe ratio of {port['Sharpe ratio']:.2f} vs. {bench['Sharpe ratio']:.2f}:
the portfolio earned {'more' if more_efficient else 'less'} return for each unit of risk.</div></div>""", i3)

    if beat and more_efficient:
        show('<div class="overall good">Overall: the portfolio performed well relative to the market.</div>')
    elif beat or more_efficient:
        show('<div class="overall warn">Overall: mixed result. The portfolio did well on one measure but not both.</div>')
    else:
        show('<div class="overall bad">Overall: the portfolio did not perform well relative to the market.</div>')

    st.write("")
    with st.expander("Assumptions and formulas"):
        st.markdown(
            f"""
- **Portfolio returns:** weighted sum of each stock's daily return, with weights held constant (rebalanced daily).
- **Total return:** growth over the year, calculated as the product of (1 + daily return) − 1.
- **Annualized return:** average daily return × 252.
- **Annualized volatility:** standard deviation of daily returns × √252.
- **Sharpe ratio:** (annualized return − risk-free rate) ÷ annualized volatility.
- **Risk-free rate used:** {risk_free:.2%}.
            """
        )


# ---------------------------------------------------------------------------
# SIDEBAR INPUTS AND PAGE LAYOUT
# ---------------------------------------------------------------------------

def clean_ticker(text: str) -> str:
    return text.strip().upper()


show("""
<div class="masthead">
  <div class="kicker">FIN 330 &middot; Final Project</div>
  <div class="title">Stock Trend &amp; Portfolio Dashboard</div>
  <div class="sub">Trend, momentum and risk for one stock, plus a five-stock portfolio measured against the market.</div>
</div>
""")

default_portfolio = [("AAPL", 0.20), ("MSFT", 0.20), ("JPM", 0.20), ("JNJ", 0.20), ("XOM", 0.20)]

with st.sidebar:
    st.header("Controls")
    st.caption("Change any input and the dashboard updates.")
    stock_ticker = clean_ticker(st.text_input("Stock ticker (Part 1)", "AAPL"))
    benchmark = clean_ticker(st.text_input("Benchmark ticker", "SPY"))

    st.subheader("Portfolio (Part 2)")
    st.caption("Five stocks and their weights. Weights must add up to 1.00.")
    tickers, weights = [], []
    for i, (default_ticker, default_weight) in enumerate(default_portfolio, start=1):
        col_t, col_w = st.columns([2, 1])
        tickers.append(clean_ticker(col_t.text_input(f"Stock {i}", default_ticker, key=f"ticker_{i}")))
        weights.append(col_w.number_input(
            "Weight", min_value=0.0, max_value=1.0, value=default_weight,
            step=0.05, format="%.2f", key=f"weight_{i}",
        ))

    total_weight = sum(weights)
    if abs(total_weight - 1) <= 0.001:
        st.success(f"Total weight: {total_weight:.2f}")
    else:
        st.error(f"Total weight: {total_weight:.2f} (must be 1.00)")

    risk_free = st.number_input(
        "Annual risk-free rate", min_value=0.0, max_value=0.20,
        value=0.04, step=0.005, format="%.3f",
        help="Used in the Sharpe ratio. 0.04 means 4% per year.",
    )

tab1, tab2 = st.tabs(["Part 1 · Stock Analysis", "Part 2 · Portfolio Dashboard"])

with tab1:
    if not stock_ticker:
        st.error("Enter a stock ticker in the sidebar.")
    else:
        stock_tab(stock_ticker)

with tab2:
    portfolio_tab(tickers, weights, benchmark, risk_free, total_weight)

st.write("")
st.caption("Data from Yahoo Finance via yfinance. Built for class use. Not investment advice.")
