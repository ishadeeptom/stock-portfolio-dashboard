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
# DESIGN SYSTEM: "Cream and forest"
# Cream paper, serif headlines, forest green as the main color,
# burgundy and gold as supporting accents.
# ---------------------------------------------------------------------------

INK = "#1E2A24"
FOREST = "#2F5D50"
BURGUNDY = "#8C2F39"
GOLD = "#C99A3B"
SLATE = "#4F6D8A"
# Company names for common tickers, shown on the holding cards.
# Tickers not in this list simply show without a name.
COMPANY_NAMES = {
    "AAPL": "Apple", "MSFT": "Microsoft", "GOOGL": "Alphabet", "GOOG": "Alphabet", "AMZN": "Amazon",
    "META": "Meta Platforms", "NVDA": "NVIDIA", "TSLA": "Tesla", "NFLX": "Netflix", "AMD": "AMD",
    "INTC": "Intel", "ORCL": "Oracle", "CRM": "Salesforce", "ADBE": "Adobe", "IBM": "IBM",
    "PLTR": "Palantir", "AVGO": "Broadcom", "CSCO": "Cisco", "QCOM": "Qualcomm",
    "JPM": "JPMorgan Chase", "BAC": "Bank of America", "WFC": "Wells Fargo", "GS": "Goldman Sachs",
    "MS": "Morgan Stanley", "C": "Citigroup", "V": "Visa", "MA": "Mastercard", "AXP": "American Express",
    "BRK-B": "Berkshire Hathaway", "JNJ": "Johnson & Johnson", "PFE": "Pfizer", "MRK": "Merck",
    "UNH": "UnitedHealth", "ABBV": "AbbVie", "LLY": "Eli Lilly", "XOM": "Exxon Mobil", "CVX": "Chevron",
    "KO": "Coca-Cola", "PEP": "PepsiCo", "WMT": "Walmart", "COST": "Costco", "TGT": "Target",
    "HD": "Home Depot", "MCD": "McDonald's", "NKE": "Nike", "SBUX": "Starbucks", "DIS": "Disney",
    "PG": "Procter & Gamble", "BA": "Boeing", "CAT": "Caterpillar", "GE": "GE Aerospace",
    "T": "AT&T", "VZ": "Verizon", "SPY": "S&P 500 ETF", "QQQ": "Nasdaq-100 ETF", "DIA": "Dow Jones ETF",
    "IWM": "Russell 2000 ETF", "VTI": "Total Stock Market ETF", "TLT": "20+ Year Treasury ETF",
    "GLD": "Gold ETF", "AGG": "US Bond ETF",
}

st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Source+Serif+4:opsz,wght@8..60,400;8..60,600;8..60,700&family=Inter:wght@400;500;600;700;800&display=swap');

:root {
  --ink: #1E2A24; --muted: #55544D; --line: #DDD5C6; --bg: #FCFAF6; --paper: #FFFFFF;
  --forest: #2F5D50; --burgundy: #8C2F39; --gold: #C99A3B;
  --serif: 'Source Serif 4', Georgia, serif; --sans: 'Inter', sans-serif;
}

/* ---------- base ---------- */
.stApp { background: var(--bg); }
.stApp p, .stApp li, .stApp label, .stApp input, .stApp table { font-family: var(--sans); }
.stApp h1, .stApp h2, .stApp h3 { font-family: var(--serif); font-weight: 600; color: var(--ink); }
.block-container { padding-top: 2.2rem; max-width: 1280px; }

/* ---------- always light: keep the design readable even if the viewer uses dark mode ---------- */
.stApp, [data-testid="stHeader"] { background: var(--bg) !important; color: var(--ink); }
.stApp p, .stApp li, .stApp label, .stApp h1, .stApp h2, .stApp h3, .stApp h4 { color: var(--ink); }
.stApp [data-testid="stCaptionContainer"], .stApp [data-testid="stCaptionContainer"] p { color: var(--muted) !important; opacity: 1 !important; }
.stApp [data-testid="stWidgetLabel"] p { color: var(--ink) !important; }
.stApp [data-baseweb="input"], .stApp [data-baseweb="base-input"], .stApp input {
  background: #FFFFFF !important; color: var(--ink) !important; -webkit-text-fill-color: var(--ink) !important;
  border-color: #C9D8CE !important; }
.stApp [data-testid="stNumberInput"] button { background: #FFFFFF !important; color: var(--ink) !important; }
.stApp [data-testid="stExpander"] details { background: var(--paper); border-color: var(--line); }
.stApp [data-testid="stExpander"] summary p { color: var(--ink) !important; }
[data-testid="stHeader"] button, [data-testid="stHeader"] a, [data-testid="stHeader"] span { color: var(--ink) !important; }

.stApp [data-baseweb="input"] { border: 1px solid #C9D8CE !important; border-radius: 8px; }

/* ---------- sidebar: deep forest with a gold rule across the top ---------- */
[data-testid="stSidebar"] { background: #1F3A33 !important; border-top: 6px solid #C99A3B; border-right: none; }
[data-testid="stSidebar"] h1, [data-testid="stSidebar"] h2, [data-testid="stSidebar"] h3 {
  font-family: var(--serif); font-weight: 700; color: #FFFFFF !important; }
[data-testid="stSidebar"] [data-testid="stWidgetLabel"] p { color: #D9E2DC !important; font-weight: 600; }
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p { color: #C4D3CC !important; }
[data-testid="stSidebar"] [data-baseweb="input"], [data-testid="stSidebar"] [data-baseweb="base-input"],
[data-testid="stSidebar"] input {
  background: #2A4A42 !important; color: #FFFFFF !important; -webkit-text-fill-color: #FFFFFF !important;
  border-color: #3A5F55 !important; font-weight: 600; }
[data-testid="stSidebar"] [data-testid="stNumberInput"] button { background: #2A4A42 !important; color: #FFFFFF !important; }
[data-testid="stSidebar"] [data-baseweb="input"],
[data-testid="stSidebar"] [data-testid="stTextInputRootElement"],
[data-testid="stSidebar"] [data-testid="stNumberInputContainer"] {
  background: #2A4A42 !important; border: 1px solid #3A5F55 !important; }
[data-testid="stSidebar"] [data-baseweb="input"] *, [data-testid="stSidebar"] [data-testid="stNumberInputContainer"] {
  border-color: #3A5F55 !important; }
[data-testid="stSidebar"] button, [data-testid="stSidebar"] svg { color: #D9E2DC !important; }
.side-kicker { font-family: var(--sans); font-size: .68rem; font-weight: 800; letter-spacing: .18em; text-transform: uppercase; color: #E3C27A; }
.side-title { font-family: var(--serif); font-size: 1.9rem; font-weight: 700; color: #FFFFFF; line-height: 1.1; margin-top: 2px; }
.side-rule { height: 2px; width: 40px; background: #E3C27A; margin: 10px 0 6px; }
.wt { border-radius: 8px; padding: 11px 14px; font-family: var(--sans); font-weight: 800; font-size: .9rem; margin: 10px 0 12px; }
.wt.ok { background: #E3C27A; color: #1F3A33; }
.wt.bad { background: #F5D0D0; color: #7A2630; }

/* ---------- tabs: underline in forest green ---------- */
.stTabs [data-baseweb="tab"] p, .stTabs [role="tab"] p { font-weight: 700; font-size: .95rem; color: var(--muted) !important; }
.stTabs [aria-selected="true"] p { color: var(--ink) !important; }
.stTabs [data-baseweb="tab-highlight"] { background-color: var(--forest) !important; }
.stTabs .react-aria-SelectionIndicator { background-color: var(--forest) !important; }

/* ---------- charts and tables sit in white frames ---------- */
[data-testid="stVegaLiteChart"], [data-testid="stArrowVegaLiteChart"] {
  background: var(--paper); border: 1px solid var(--line); border-radius: 8px; padding: 0; overflow: hidden;
}
[data-testid="stDataFrame"] { border: 1px solid var(--line); border-radius: 8px; overflow: hidden; }

/* ---------- masthead ---------- */
.masthead { padding: 4px 0 16px; margin-bottom: 8px; }
.masthead .kicker { font-family: var(--sans); font-size: .74rem; font-weight: 800; letter-spacing: .16em; text-transform: uppercase; color: var(--burgundy); }
.masthead .title { font-family: var(--serif); font-size: 2.9rem; font-weight: 700; color: var(--ink); line-height: 1.1; margin-top: 6px; }
.masthead .sub { font-family: var(--sans); color: var(--muted); margin-top: 6px; font-size: 1rem; }
.masthead .rule { height: 3px; width: 64px; background: var(--gold); margin-top: 14px; border-radius: 2px; }
.asof { display: inline-flex; align-items: center; gap: 8px; font-family: var(--sans); font-size: .78rem; font-weight: 600;
        color: var(--muted); background: var(--paper); border: 1px solid var(--line); border-radius: 999px; padding: 4px 12px; margin-top: 12px; }
.asof::before { content: ""; width: 7px; height: 7px; border-radius: 50%; background: var(--forest); }

/* ---------- section headers with numbered circles ---------- */
.section { display: flex; align-items: center; gap: 14px; margin: 32px 0 12px; flex-wrap: wrap; }
.section .num { background: var(--forest); color: #FFFFFF; font-family: var(--sans); font-weight: 800; font-size: .78rem;
                width: 32px; height: 32px; border-radius: 50%; display: inline-flex; align-items: center; justify-content: center; }
.section .s-title { font-family: var(--serif); font-size: 1.65rem; font-weight: 700; color: var(--ink); line-height: 1.1; }
.section .s-sub { font-family: var(--sans); font-size: .88rem; color: var(--muted); }

/* ---------- headline panel ---------- */
.panel { background: #F1F4EE; border: 1px solid #E1E8DD; border-radius: 8px; padding: 28px 32px; color: var(--ink);
         display: flex; flex-wrap: wrap; gap: 26px; justify-content: space-between; align-items: center; margin-top: 18px; }
.panel.alt { background: #F7F1E4; border-color: #EDE3CC; }
.panel .p-kicker { font-family: var(--sans); font-size: .76rem; font-weight: 700; letter-spacing: .14em; text-transform: uppercase; color: var(--muted); }
.panel .p-big { font-family: var(--serif); font-size: 3.7rem; font-weight: 700; line-height: 1; margin: 8px 0 12px; }
.panel .p-desc { display: flex; align-items: center; gap: 10px; flex-wrap: wrap; font-family: var(--sans); font-size: .95rem; color: #2F3631; }
.panel .p-stats { display: flex; gap: 14px; flex-wrap: wrap; }
.panel .p-stat { background: var(--paper); border: 1px solid var(--line); border-radius: 8px; padding: 14px 20px; min-width: 200px; font-family: var(--sans); }
.panel .p-stat .k { font-size: .8rem; color: var(--muted); }
.panel .p-stat .v { font-family: var(--serif); font-size: 1.6rem; font-weight: 700; margin-top: 2px; color: var(--ink); }
.panel .p-stat .d { font-size: .8rem; color: var(--muted); margin-top: 2px; }

/* ---------- pills ---------- */
.badge { display: inline-flex; align-items: center; gap: 7px; padding: 4px 12px; border-radius: 999px;
         font-family: var(--sans); font-size: .8rem; font-weight: 700; white-space: nowrap; }
.badge::before { content: ""; width: 7px; height: 7px; border-radius: 50%; background: currentColor; }
.badge.good { background: #E3EEE6; color: #24493F; }
.badge.bad  { background: #F5E1E3; color: #7A2630; }
.badge.warn { background: #F5E8C8; color: #6B4A0C; }
.badge.info { background: #E6EBF0; color: #3E5670; }

/* ---------- gauge cards ---------- */
.gauge-card { background: var(--paper); border: 1px solid var(--line); border-top: 3px solid var(--forest); border-radius: 8px; padding: 20px 24px; }
.gauge-card.alt { border-top-color: var(--burgundy); }
.gauge-card .g-head { display: flex; justify-content: space-between; align-items: flex-start; gap: 10px; }
.gauge-card .g-label { font-family: var(--sans); font-size: .85rem; font-weight: 600; color: var(--muted); }
.gauge-card .g-value { font-family: var(--serif); font-size: 2.6rem; font-weight: 700; color: var(--ink); line-height: 1.1; margin-top: 4px; }
.track { position: relative; height: 12px; margin: 22px 0 6px; }
.track .bands { position: absolute; inset: 0; border-radius: 999px; overflow: hidden; display: flex; }
.track .marker { position: absolute; top: -7px; width: 6px; height: 26px; background: var(--ink);
                 border: 2px solid #FFFFFF; border-radius: 5px; transform: translateX(-50%); }
.scale { position: relative; height: 34px; font-family: var(--sans); font-size: .74rem; color: var(--muted); }
.scale .tick { position: absolute; top: 0; transform: translateX(-50%); font-weight: 600; }
.scale .zone { position: absolute; top: 16px; transform: translateX(-50%); white-space: nowrap; }

/* ---------- verdict scoreboard (Option B) ---------- */
.verdict { border: 1px solid var(--line); border-radius: 8px; overflow: hidden; background: var(--tint); }
.verdict.good { --tint: #EEF5EF; --stripe: #2F5D50; --call: #2F5D50; }
.verdict.bad  { --tint: #F8ECEC; --stripe: #8C2F39; --call: #8C2F39; }
.verdict.warn { --tint: #FDF8EC; --stripe: #C99A3B; --call: #6B4A0C; }
.verdict .v-top { display: flex; flex-wrap: wrap; border-left: 8px solid var(--stripe); }
.verdict .v-left { padding: 20px 26px; min-width: 200px; border-right: 1px solid var(--line); }
.verdict .v-col { flex: 1; min-width: 150px; padding: 20px 22px; border-right: 1px solid var(--line); }
.verdict .v-col:last-child { border-right: none; }
.verdict .kk { font-family: var(--sans); font-size: .7rem; font-weight: 800; letter-spacing: .12em; text-transform: uppercase; color: var(--muted); }
.verdict .v-call { font-family: var(--serif); font-size: 2rem; font-weight: 600; color: var(--call); margin-top: 4px; }
.verdict .v { font-family: var(--serif); font-size: 1.2rem; font-weight: 700; color: var(--ink); margin-top: 6px; }
.verdict .v-foot { border-left: 8px solid var(--stripe); border-top: 1px solid var(--line); padding: 13px 26px;
                   font-family: var(--sans); font-size: .92rem; color: var(--muted); }
.verdict .v-foot b { color: var(--ink); }

/* ---------- head-to-head scorecard ---------- */
.h2h { width: 100%; border-collapse: separate; border-spacing: 0; background: var(--paper);
       border: 1px solid var(--line); border-radius: 8px; overflow: hidden; }
.h2h th { text-align: left; font-family: var(--sans); font-size: .72rem; font-weight: 800; letter-spacing: .12em; text-transform: uppercase;
          color: var(--muted); padding: 13px 22px; background: #F7F4EC; border: none; }
.h2h td { padding: 15px 22px; border: none; border-top: 1px solid var(--line); font-family: var(--serif); font-size: 1.3rem; font-weight: 700; color: var(--ink); }
.h2h td.metric { font-family: var(--sans); font-size: .95rem; font-weight: 600; }
.h2h td.metric span { display: block; font-size: .78rem; font-weight: 400; color: var(--muted); }
.h2h td.win { background: #EEF5EF; color: #24493F; }
.h2h .tag { font-family: var(--sans); font-size: .66rem; font-weight: 800; background: var(--forest); color: #FFFFFF; border-radius: 999px;
            padding: 3px 9px; margin-left: 10px; vertical-align: middle; letter-spacing: .06em; }

/* ---------- portfolio mix: one card per holding ---------- */
.holdings { display: grid; grid-template-columns: repeat(auto-fit, minmax(160px, 1fr)); gap: 12px; }
.holding { background: var(--paper); border: 1px solid var(--line); border-radius: 8px; padding: 16px 18px; }
.holding .h-k { font-family: var(--sans); font-size: .7rem; font-weight: 800; letter-spacing: .12em; text-transform: uppercase; color: var(--muted); }
.holding .h-t { font-family: var(--serif); font-size: 1.45rem; font-weight: 700; color: var(--ink); margin-top: 6px; line-height: 1.1; }
.holding .h-n { font-family: var(--sans); font-size: .78rem; color: var(--muted); min-height: 1.1em; }
.holding .h-w { display: flex; justify-content: space-between; align-items: baseline; margin-top: 14px; font-family: var(--sans); font-size: .78rem; color: var(--muted); }
.holding .h-w b { font-family: var(--serif); font-size: 1.45rem; font-weight: 700; color: var(--forest); }
.holding .h-bar { height: 6px; background: #DDD5C6; border-radius: 9px; margin-top: 6px; overflow: hidden; }
.holding .h-bar div { height: 100%; background: var(--forest); border-radius: 9px; }

/* ---------- insight cards ---------- */
.insight { background: var(--paper); border: 1px solid var(--line); border-top: 3px solid; border-radius: 8px; padding: 18px 20px; min-height: 150px; }
.insight.good { border-top-color: var(--forest); }
.insight.bad  { border-top-color: var(--burgundy); }
.insight.warn { border-top-color: var(--gold); }
.insight .i-k { font-family: var(--sans); font-size: .72rem; font-weight: 800; letter-spacing: .12em; text-transform: uppercase; color: var(--muted); }
.insight .i-head { font-family: var(--serif); font-size: 1.35rem; font-weight: 600; color: var(--ink); margin: 6px 0; }
.insight .i-body { font-family: var(--sans); font-size: .95rem; color: #3A3D37; }
.overall { border-radius: 8px; padding: 16px 22px; font-family: var(--sans); font-weight: 600; font-size: 1rem; margin-top: 16px; border: 1px solid; }
.overall.good { background: #EEF5EF; color: #24493F; border-color: #D3E4D8; }
.overall.warn { background: #FDF8EC; color: #6B4A0C; border-color: #F0E2BE; }
.overall.bad  { background: #F8ECEC; color: #7A2630; border-color: #EDD3D3; }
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


def section(num: str, title: str, subtitle: str) -> str:
    """Numbered section header."""
    return (f'<div class="section"><span class="num">{num}</span>'
            f'<span class="s-title">{title}</span><span class="s-sub">{subtitle}</span></div>')


def gauge_card(label, value_text, status_html, value, max_value, bands, ticks, alt_color=False):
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
<div class="gauge-card{' alt' if alt_color else ''}">
  <div class="g-head">
    <div><div class="g-label">{label}</div><div class="g-value">{value_text}</div></div>
    {status_html}
  </div>
  <div class="track"><div class="bands">{band_html}</div><div class="marker" style="left:{pos}%"></div></div>
  <div class="scale">{tick_html}{zone_html}</div>
</div>"""


def finish(chart):
    """Shared chart styling: white background, soft grid, muted labels."""
    font = "Inter"
    return (
        chart.configure(background="#FFFFFF", padding={"left": 16, "right": 22, "top": 14, "bottom": 10})
        .configure_axis(labelColor="#55544D", titleColor="#55544D", gridColor="#E4DED2",
                        domain=False, tickColor="#E4DED2", labelFont=font, titleFont=font)
        .configure_legend(labelFont=font, labelColor=INK, symbolType="circle")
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
GAUGE_BANDS = ("#A9CBB5", "#DCD4C3", "#E3AFAF")  # calm, neutral, caution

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


def line_chart(data: pd.DataFrame, y_title: str, y_format: str, colors: list, shade_first: bool = False):
    """Line chart with hover tooltips. Each column of 'data' becomes one line.

    shade_first adds a soft shaded area under the first line.
    """
    long = (
        data.reset_index(names="Date")
        .melt("Date", var_name="Series", value_name="Value")
        .dropna()
    )
    # Fix the y-axis range to the data so the shaded area does not stretch the chart down to zero
    low, high = long["Value"].min(), long["Value"].max()
    pad = (high - low) * 0.06
    y_scale = alt.Scale(domain=[low - pad, high + pad], nice=False)
    base = alt.Chart(long).encode(x=alt.X("Date:T", title=None))
    lines = base.mark_line(strokeWidth=2.4).encode(
        y=alt.Y("Value:Q", title=y_title, scale=y_scale, axis=alt.Axis(format=y_format)),
        color=alt.Color("Series:N", scale=alt.Scale(domain=list(data.columns), range=colors),
                        legend=alt.Legend(orient="top", title=None)),
        tooltip=[alt.Tooltip("Date:T"), "Series:N", alt.Tooltip("Value:Q", format=y_format)],
    )
    chart = lines
    if shade_first:
        first = data.columns[0]
        area = (
            base.transform_filter(alt.datum.Series == first)
            .mark_area(
                clip=True, opacity=0.9,
                color=alt.Gradient(gradient="linear", x1=1, x2=1, y1=1, y2=0,
                                   stops=[alt.GradientStop(color="#FFFFFF", offset=0),
                                          alt.GradientStop(color="#D3E4D8", offset=1)]),
            )
            .transform_calculate(floor=str(low - pad))
            .encode(y=alt.Y("Value:Q", scale=y_scale), y2="floor:Q", tooltip=alt.value(None))
        )
        chart = alt.layer(area, lines)
    return finish(chart.properties(height=330))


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
    with st.spinner(f"Loading 6 months of prices for {ticker}..."):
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
<div class="panel">
  <div>
    <div class="p-kicker">{ticker} &middot; latest close</div>
    <div class="p-big">${current:,.2f}</div>
    <div class="p-desc">{badge(trend, TREND_KIND[trend])}<span>{TREND_TEXT[trend]}</span></div>
    <div class="asof">Data as of {price.index[-1]:%b %d, %Y} &middot; {len(price)} trading days</div>
  </div>
  <div class="p-stats">
    <div class="p-stat"><div class="k">20-day moving average</div><div class="v">${ma20_now:,.2f}</div>
      <div class="d">{vs_average(current, ma20_now)}</div></div>
    <div class="p-stat"><div class="k">50-day moving average</div><div class="v">${ma50_now:,.2f}</div>
      <div class="d">{vs_average(current, ma50_now)}</div></div>
  </div>
</div>""")

    # 01 Trend chart
    show(section("01", "Trend", "Closing price with the 20-day and 50-day moving averages, last 6 months"))
    chart_data = pd.DataFrame({"Close": price, "20-day MA": ma20, "50-day MA": ma50})
    st.altair_chart(line_chart(chart_data, "Price ($)", "$,.0f", [INK, BURGUNDY, FOREST], shade_first=True))

    # 02 Momentum and risk gauges
    show(section("02", "Momentum and risk", "How stretched the price is, and how much it swings"))
    g1, g2 = st.columns(2, gap="medium")
    show(gauge_card(
        "RSI (14-day momentum)", f"{rsi_now:.1f}", badge(rsi_result, RSI_KIND[rsi_result]),
        rsi_now, 100,
        [(0, 30, GAUGE_BANDS[0], "Oversold"), (30, 70, GAUGE_BANDS[1], "Neutral"), (70, 100, GAUGE_BANDS[2], "Overbought")],
        [0, 30, 70, 100],
    ), g1)
    show(gauge_card(
        "Volatility (20-day, annualized)", f"{vol_now:.1%}", badge(f"{vol_result} risk", VOL_KIND[vol_result]),
        vol_now * 100, 60,
        [(0, 25, GAUGE_BANDS[0], "Low"), (25, 40, GAUGE_BANDS[1], "Medium"), (40, 60, GAUGE_BANDS[2], "High")],
        [0, 25, 40, 60], alt_color=True,
    ), g2)

    # 03 Verdict scoreboard
    show(section("03", "Verdict", "Buy, Sell or Hold from the combined signals"))
    show(f"""
<div class="verdict {CALL_KIND[call]}">
  <div class="v-top">
    <div class="v-left"><div class="kk">Recommendation</div><div class="v-call">{call}</div></div>
    <div class="v-col"><div class="kk">Trend</div><div class="v">{trend}</div></div>
    <div class="v-col"><div class="kk">RSI</div><div class="v">{rsi_now:.1f} &middot; {rsi_result}</div></div>
    <div class="v-col"><div class="kk">Volatility</div><div class="v">{vol_now:.1%} &middot; {vol_result}</div></div>
  </div>
  <div class="v-foot">The signals point to <b>{call.lower()}</b> because {reason}.</div>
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
    with st.spinner("Loading 1 year of prices for the portfolio and benchmark..."):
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
<div class="panel alt">
  <div>
    <div class="p-kicker">Portfolio vs. {benchmark} &middot; past 12 months</div>
    <div class="p-big" style="color:{FOREST if beat else BURGUNDY}">{relative:+.2%}</div>
    <div class="p-desc">{badge("Beat the market", "good") if beat else badge("Trailed the market", "bad")}
      <span>Difference in total return between the portfolio and {benchmark}.</span></div>
    <div class="asof">{returns.index[0]:%b %d, %Y} to {returns.index[-1]:%b %d, %Y} &middot; {len(returns)} trading days</div>
  </div>
  <div class="p-stats">
    <div class="p-stat"><div class="k">Portfolio total return</div><div class="v">{port['Total return']:.2%}</div>
      <div class="d">Five stocks, weighted</div></div>
    <div class="p-stat"><div class="k">{benchmark} total return</div><div class="v">{bench['Total return']:.2%}</div>
      <div class="d">The market benchmark</div></div>
  </div>
</div>""")

    # 01 Portfolio mix (shows the inputs)
    show(section("01", "Portfolio mix", f"Weights used for each stock. Benchmark: {benchmark}. Risk-free rate: {risk_free:.2%}."))
    cards = "".join(
        f"""<div class="holding"><div class="h-k">Holding {i}</div><div class="h-t">{t}</div>
<div class="h-n">{COMPANY_NAMES.get(t, "")}</div>
<div class="h-w"><span>Weight</span><b>{wt:.0%}</b></div>
<div class="h-bar"><div style="width:{wt * 100}%"></div></div></div>"""
        for i, (t, wt) in enumerate(zip(tickers, weights), start=1)
    )
    show(f'<div class="holdings">{cards}</div>')

    # 02 Head-to-head scorecard
    show(section("02", "Head-to-head", "The portfolio against the benchmark on return, risk and risk-adjusted return"))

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
    show(section("03", "Performance over time", "How $1 grew, and how each holding did over the year"))
    left, right = st.columns([3, 2], gap="medium")
    with left:
        growth = pd.DataFrame({
            "Portfolio": (1 + port_returns).cumprod(),
            bench_label: (1 + bench_returns).cumprod(),
        })
        st.altair_chart(line_chart(growth, "Value of $1", "$.2f", [FOREST, BURGUNDY]))
    with right:
        bar_data = table["Total return"].rename_axis("Holding").reset_index()
        bar_data["Type"] = ["Stock"] * len(tickers) + ["Portfolio", "Benchmark"]
        bars = (
            alt.Chart(bar_data)
            .mark_bar(cornerRadiusEnd=3)
            .encode(
                y=alt.Y("Holding:N", sort=list(bar_data["Holding"]), title=None),
                x=alt.X("Total return:Q", title="Total return", axis=alt.Axis(format="%")),
                color=alt.Color("Type:N",
                                scale=alt.Scale(domain=["Stock", "Portfolio", "Benchmark"],
                                                range=["#8FAE9F", FOREST, BURGUNDY]),
                                legend=alt.Legend(orient="top", title=None)),
                tooltip=["Holding", alt.Tooltip("Total return:Q", format=".2%")],
            )
            .properties(height=330)
        )
        st.altair_chart(finish(bars))

    # 04 Holdings table
    show(section("04", "Holding by holding", "Return, risk and Sharpe ratio for every stock, the portfolio and the benchmark"))
    display = table.rename_axis("Holding").reset_index()

    def highlight(row):
        if row["Holding"] == "Portfolio":
            return ["background-color: #EEF5EF; font-weight: 700"] * len(row)
        if row["Holding"] == bench_label:
            return ["background-color: #F8ECEC; font-weight: 700"] * len(row)
        return [""] * len(row)

    def red_if_negative(value):
        return f"color: {BURGUNDY}" if isinstance(value, float) and value < 0 else ""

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

    # 05 Daily returns (rubric: display daily returns for stocks, portfolio and benchmark)
    show(section("05", "Daily returns", "Percent change from one trading day to the next, most recent 10 days first"))
    daily = stock_returns.copy()
    daily["Portfolio"] = port_returns
    daily[bench_label] = bench_returns
    recent = daily.tail(10).iloc[::-1]
    recent.index = recent.index.strftime("%a %b %d")
    recent = recent.rename_axis("Date").reset_index()

    def red_green(value):
        if not isinstance(value, float):
            return ""
        return f"color: {BURGUNDY}" if value < 0 else f"color: {FOREST}"

    st.dataframe(
        recent.style.map(red_green, subset=list(daily.columns)).format({c: "{:+.2%}" for c in daily.columns}),
        hide_index=True,
    )
    d_left, d_right = st.columns([3, 2], gap="medium")
    with d_left:
        # Bars for the portfolio's last 60 trading days: green for up days, burgundy for down days
        last = port_returns.tail(60).rename("Return").rename_axis("Date").reset_index()
        last["Day"] = np.where(last["Return"] >= 0, "Up day", "Down day")
        day_bars = (
            alt.Chart(last)
            .mark_bar(width={"band": 0.75})
            .encode(
                x=alt.X("Date:T", title=None),
                y=alt.Y("Return:Q", title="Portfolio daily return", axis=alt.Axis(format=".1%")),
                color=alt.Color("Day:N", scale=alt.Scale(domain=["Up day", "Down day"], range=[FOREST, BURGUNDY]),
                                legend=alt.Legend(orient="top", title=None)),
                tooltip=[alt.Tooltip("Date:T"), alt.Tooltip("Return:Q", format="+.2%")],
            )
            .properties(height=330)
        )
        st.altair_chart(finish(day_bars))
        st.caption("Portfolio daily returns, last 60 trading days.")
    with d_right:
        summary = pd.DataFrame({
            "Average day": daily.mean(),
            "Best day": daily.max(),
            "Worst day": daily.min(),
            "Up days": (daily > 0).mean(),
        }).rename(index={bench_label: benchmark}).rename_axis("Holding").reset_index()
        st.dataframe(
            summary.style.format({"Average day": "{:+.2%}", "Best day": "{:+.2%}", "Worst day": "{:+.2%}", "Up days": "{:.0%}"}),
            hide_index=True,
        )
        st.caption("Up days: share of trading days with a positive return.")

    # 06 Interpretation
    show(section("06", "What it means", "Plain-English reading of the results"))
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
  <div class="rule"></div>
</div>
""")

default_portfolio = [("AAPL", 0.20), ("MSFT", 0.20), ("JPM", 0.20), ("JNJ", 0.20), ("XOM", 0.20)]

with st.sidebar:
    show('<div class="side-kicker">Dashboard inputs</div><div class="side-title">Controls</div><div class="side-rule"></div>')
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
        show(f'<div class="wt ok">Total weight: {total_weight:.2f}</div>')
    else:
        show(f'<div class="wt bad">Total weight: {total_weight:.2f} (must be 1.00)</div>')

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
