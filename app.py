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
[data-testid="stSidebar"] { background: #1F3A33 !important; border-right: none; }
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
.panel .p-stat .v { font-family: var(--sans); font-size: 1.6rem; font-weight: 700; margin-top: 2px; color: var(--ink); }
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
.gauge-card .g-value { font-family: var(--sans); font-size: 2.4rem; letter-spacing: -.02em; font-weight: 700; color: var(--ink); line-height: 1.1; margin-top: 4px; }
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
.verdict .v { font-family: var(--sans); font-size: 1.2rem; font-weight: 700; color: var(--ink); margin-top: 6px; }
.verdict .v-foot { border-left: 8px solid var(--stripe); border-top: 1px solid var(--line); padding: 13px 26px;
                   font-family: var(--sans); font-size: .92rem; color: var(--muted); }
.verdict .v-foot b { color: var(--ink); }

/* ---------- head-to-head scorecard ---------- */
.h2h { width: 100%; border-collapse: separate; border-spacing: 0; background: var(--paper);
       border: 1px solid var(--line); border-radius: 8px; overflow: hidden; }
.h2h th { text-align: left; font-family: var(--sans); font-size: .72rem; font-weight: 800; letter-spacing: .12em; text-transform: uppercase;
          color: var(--muted); padding: 13px 22px; background: #F7F4EC; border: none; }
.h2h td { padding: 15px 22px; border: none; border-top: 1px solid var(--line); font-family: var(--sans); font-size: 1.2rem; font-weight: 700; color: var(--ink); }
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

/* ---------- navigation (segmented control) ---------- */
.st-key-page [data-testid="stButtonGroup"] { width: 100%; margin: 10px 0 8px; }
.st-key-page [data-testid="stButtonGroup"] > div { display: flex; gap: 12px; width: 100%; }
.st-key-page [data-testid="stButtonGroup"] button { flex: 1 1 0; min-height: 58px; border-radius: 10px !important; padding: 14px 24px !important; border: 1px solid var(--line) !important;
  background: var(--paper) !important; color: var(--ink) !important; font-family: var(--sans); font-weight: 700; }
.st-key-page [data-testid="stButtonGroup"] button p { color: var(--ink) !important; font-weight: 700; font-size: 1.1rem; }
.st-key-page [data-testid="stButtonGroup"] button [data-testid="stIconMaterial"] { font-size: 1.3rem; }
.st-key-page [data-testid="stButtonGroup"] button:not([kind$="Active"]):not([aria-checked="true"]):hover { background: #F4F1E8 !important; }
.st-key-page [data-testid="stButtonGroup"] button[kind$="Active"]:hover, .st-key-page [data-testid="stButtonGroup"] button[aria-checked="true"]:hover { background: #2A4A42 !important; }
.st-key-page [data-testid="stButtonGroup"] button p { white-space: nowrap; overflow: visible; text-overflow: clip; }
.st-key-page [data-testid="stButtonGroup"] button[kind$="Active"], .st-key-page [data-testid="stButtonGroup"] button[aria-checked="true"] {
  background: #1F3A33 !important; border-color: #1F3A33 !important; }
.st-key-page [data-testid="stButtonGroup"] button[kind$="Active"] *, .st-key-page [data-testid="stButtonGroup"] button[aria-checked="true"] * { color: #FFFFFF !important; }
.st-key-page [data-testid="stButtonGroup"] button * { color: var(--ink); }

/* ---------- sidebar form and analyze button ---------- */
[data-testid="stSidebar"] [data-testid="stForm"] { border: none; padding: 0; }
[data-testid="stSidebar"] [data-testid="stFormSubmitButton"] button {
  width: 100%; background: #E3C27A !important; color: #1F3A33 !important; border: none !important; border-radius: 8px;
  padding: 12px 0; font-weight: 800; }
[data-testid="stSidebar"] [data-testid="stFormSubmitButton"] button p { color: #1F3A33 !important; font-weight: 800; font-size: 1rem; }
[data-testid="stSidebar"] [data-testid="stFormSubmitButton"] button {
  transition: background-color .15s ease, transform .08s ease, box-shadow .15s ease; box-shadow: 0 2px 0 #B8964F; }
[data-testid="stSidebar"] [data-testid="stFormSubmitButton"] button:hover { background: #EDCF8E !important; }
[data-testid="stSidebar"] [data-testid="stFormSubmitButton"] button:active {
  background: #C9A55A !important; transform: translateY(2px); box-shadow: 0 0 0 #B8964F; }
[data-testid="stSidebar"] [data-testid="stFormSubmitButton"] button:focus-visible { outline: 3px solid #FFFFFF !important; outline-offset: 2px; }
.side-status { display: flex; align-items: center; gap: 8px; font-family: var(--sans); font-size: .82rem; color: #8FD3B0;
  margin-top: 10px; }
.side-status::before { content: ""; width: 8px; height: 8px; border-radius: 50%; background: #8FD3B0; }
[data-testid="stSidebar"] [data-testid="stNumberInput"] label p { color: #D9E2DC !important; }
.side-row { display: flex; justify-content: space-between; font-family: var(--sans); font-size: .9rem; color: #D9E2DC;
  padding: 8px 0; border-top: 1px solid #3A5F55; }
.side-row b { color: #FFFFFF; }
.side-row b.gold { color: #E3C27A; }

/* ---------- overview cards ---------- */
.overview { background: var(--paper); border: 1px solid var(--line); border-radius: 12px; padding: 24px 28px; margin-top: 18px; }
.ov-head { display: flex; justify-content: space-between; align-items: center; gap: 16px; flex-wrap: wrap;
  padding-bottom: 18px; border-bottom: 1px solid var(--line); }
.ov-id { display: flex; align-items: center; gap: 14px; }
.mono { min-width: 52px; padding: 0 8px; height: 52px; border-radius: 12px; background: #1F3A33; color: #E3C27A; display: flex; align-items: center;
  justify-content: center; font-family: var(--serif); font-weight: 700; font-size: 1.15rem; letter-spacing: .02em; }
.ov-name { font-family: var(--serif); font-size: 1.7rem; font-weight: 700; color: var(--ink); line-height: 1.1; }
.ov-sub { font-family: var(--sans); font-size: .88rem; color: var(--muted); margin-top: 2px; }
.ov-grid { display: grid; grid-template-columns: repeat(3, 1fr); }
.ov-grid.four { grid-template-columns: repeat(2, 1fr); }
.ov-cell { padding: 18px 4px 16px 0; border-bottom: 1px solid var(--line); }
.ov-grid .ov-cell:nth-last-child(-n+3) { border-bottom: none; }
.ov-grid.four .ov-cell:nth-last-child(-n+3) { border-bottom: 1px solid var(--line); }
.ov-grid.four .ov-cell:nth-last-child(-n+2) { border-bottom: none; }
.ov-k { font-family: var(--sans); font-size: .85rem; color: var(--muted); font-weight: 600; }
.ov-v { font-family: var(--sans); font-size: 1.85rem; letter-spacing: -.02em; font-weight: 700; color: var(--ink); margin: 4px 0 2px; line-height: 1.15; }
.ov-v.good { color: var(--forest); } .ov-v.bad { color: var(--burgundy); } .ov-v.warn { color: #8A6420; }
.ov-d { font-family: var(--sans); font-size: .85rem; color: var(--muted); }
.ov-d.good { color: var(--forest); font-weight: 600; } .ov-d.bad { color: var(--burgundy); font-weight: 600; }
.alloc { font-family: var(--sans); }
.alloc .a-title { font-family: var(--serif); font-size: 1.25rem; font-weight: 700; color: var(--ink); margin-bottom: 8px; }
.alloc .a-row { display: flex; justify-content: space-between; align-items: center; padding: 9px 0; border-bottom: 1px solid var(--line); font-size: .95rem; }
.alloc .a-row:last-child { border-bottom: none; }
.alloc .a-row .dot { display: inline-block; width: 11px; height: 11px; border-radius: 50%; margin-right: 10px; vertical-align: middle; }
.alloc .a-row b { color: var(--ink); } .alloc .a-row span.n { color: var(--muted); margin-left: 8px; font-size: .85rem; }
.alloc .a-row .w { font-family: var(--sans); font-weight: 700; color: var(--ink); font-size: 1.05rem; }
.alloc .a-total { display: flex; justify-content: space-between; padding: 10px 0 0; border-top: 2px solid var(--ink); font-weight: 800; margin-top: 4px; }

.metric-wrap { background: #F4F1E8; border: 1px solid var(--line); border-radius: 12px; padding: 22px 24px; margin-top: 18px; }
.metric-wrap .ov-head { border-bottom: none; padding-bottom: 14px; }
.metric-grid { display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; }
@media (max-width: 1100px) { .metric-grid { grid-template-columns: repeat(2, 1fr); } }
.metric { background: var(--paper); border: 1px solid var(--line); border-radius: 10px; padding: 16px 18px; }
.metric .ov-v { font-size: 1.7rem; }
.insights { display: grid; grid-template-columns: repeat(3, 1fr); gap: 14px; align-items: stretch; }
@media (max-width: 900px) { .insights { grid-template-columns: 1fr; } }
.insights .insight { min-height: 0; height: 100%; display: flex; flex-direction: column; }
.insight .i-icon { width: 34px; height: 34px; border-radius: 8px; display: flex; align-items: center; justify-content: center; margin-bottom: 10px; }
.insight.good .i-icon { background: #E3EEE6; color: #24493F; }
.insight.bad .i-icon { background: #F5E1E3; color: #7A2630; }
.insight.warn .i-icon { background: #F5E8C8; color: #6B4A0C; }
.method { font-family: var(--sans); font-size: .82rem; color: var(--muted); margin-top: 10px; }

/* sidebar details */
.side-hint { font-family: var(--sans); font-size: .8rem; color: #B9CBC3; margin: -6px 0 12px; }
.side-cols { display: flex; justify-content: space-between; font-family: var(--sans); font-size: .8rem; font-weight: 600;
  color: #D9E2DC; margin: 4px 2px 6px; }
.side-cols span:last-child { width: 33%; }
.side-total { display: flex; justify-content: space-between; align-items: center; font-family: var(--sans); font-size: .92rem;
  padding: 10px 2px 14px; margin-bottom: 6px; border-bottom: 1px solid #3A5F55; color: #D9E2DC; }
.side-total.ok b { color: #8FD3B0; }
.side-total.bad b { color: #F5A3A3; }
.side-foot { font-family: var(--sans); font-size: .78rem; color: #B9CBC3; border-top: 1px solid #3A5F55; margin-top: 22px; padding-top: 14px; }

/* trading signal checklist */
.signal { background: var(--paper); border: 1px solid var(--line); border-left: 8px solid var(--stripe); border-radius: 10px; padding: 22px 26px; }
.signal.good { --stripe: #2F5D50; --call: #2F5D50; }
.signal.bad  { --stripe: #8C2F39; --call: #8C2F39; }
.signal.warn { --stripe: #C99A3B; --call: #8A6420; }
.sg-k { font-family: var(--sans); font-size: .72rem; font-weight: 800; letter-spacing: .14em; text-transform: uppercase; color: var(--muted); }
.sg-call { font-family: var(--sans); font-size: 2.1rem; font-weight: 800; color: var(--call); letter-spacing: -.01em; margin: 4px 0 12px; }
.ck { border-top: 1px solid var(--line); border-bottom: 1px solid var(--line); padding: 6px 0; }
.ck-row { display: flex; align-items: flex-start; gap: 14px; padding: 12px 0; }
.ck-icon { flex: none; margin-top: 1px; }
.ck-icon.good, .ck-val.good { color: #2F5D50; }
.ck-icon.bad, .ck-val.bad { color: #8C2F39; }
.ck-icon.warn, .ck-val.warn { color: #8A6420; }
.ck-icon.neutral, .ck-val.neutral { color: #55544D; }
.ck-text { flex: 1; }
.ck-title { font-family: var(--sans); font-weight: 700; font-size: 1rem; color: var(--ink); }
.ck-desc { font-family: var(--sans); font-size: .9rem; color: var(--muted); margin-top: 2px; }
.ck-val { font-family: var(--sans); font-weight: 700; font-size: .95rem; white-space: nowrap; }
.sg-sum { font-family: var(--sans); font-size: .95rem; color: var(--ink); margin-top: 14px; }
.sg-note { font-family: var(--sans); font-size: .82rem; color: var(--muted); margin-top: 6px; }

/* shared allocation card */
.st-key-alloc_card { background: var(--paper); border-color: var(--line) !important; border-radius: 12px !important; padding: 8px 18px 20px; }
[data-testid="stSidebar"] [data-testid="stTextInputRootElement"] span[data-testid="stIconMaterial"],
[data-testid="stSidebar"] [data-baseweb="input"] [data-testid="stIconMaterial"] { color: #E3C27A !important; }
.st-key-alloc_card [data-testid="stVegaLiteChart"], .st-key-alloc_card [data-testid="stArrowVegaLiteChart"] { border: none; }

[data-testid="stSidebar"] [data-testid="stTooltipIcon"], [data-testid="stSidebar"] [data-testid="stTooltipHoverTarget"] { opacity: 1 !important; }
[data-testid="stSidebar"] [data-testid="stTooltipIcon"] svg, [data-testid="stSidebar"] [data-testid="stTooltipHoverTarget"] svg {
  color: #E3C27A !important; stroke: #E3C27A !important; opacity: 1 !important; }
[data-testid="stSidebar"] [data-testid="stTooltipHoverTarget"] button, [data-testid="stSidebar"] [data-testid="stTooltipIcon"] button { background: transparent !important; }
.h2h td.adv { font-size: 1.05rem; }
.h2h td.adv.good { color: #2F5D50; } .h2h td.adv.bad { color: #8C2F39; }

[data-testid="stSidebar"] [data-baseweb="select"] > div { background: #2A4A42 !important; border-color: #3A5F55 !important; color: #FFFFFF !important; }
[data-testid="stSidebar"] [data-baseweb="select"] * { color: #FFFFFF !important; fill: #E3C27A; }
[data-testid="stSidebar"] [data-baseweb="select"] div { background-color: #2A4A42 !important; }
[data-testid="stSidebar"] [data-baseweb="select"] svg { color: #E3C27A !important; fill: #E3C27A !important; }

[data-testid="stSidebar"] [data-testid="stSelectbox"] .react-aria-ComboBox div,
[data-testid="stSidebar"] [data-testid="stSelectbox"] input { background-color: #2A4A42 !important; color: #FFFFFF !important;
  -webkit-text-fill-color: #FFFFFF !important; border-color: #3A5F55 !important; }
[data-testid="stSidebar"] [data-testid="stSelectbox"] button svg { color: #E3C27A !important; }

/* chart toolbar: when a chart is switched to its data table, keep "Show chart" visible so you can switch back */
[data-testid="stElementToolbar"]:has(button[aria-label="Show chart"]) { opacity: 1 !important; visibility: visible !important; z-index: 5; }
[data-testid="stElementToolbar"] button[aria-label="Show chart"] { background: #1F3A33 !important; color: #FFFFFF !important; border-radius: 6px; }
[data-testid="stElementToolbar"] button[aria-label="Show chart"] * { color: #FFFFFF !important; }
[data-testid="stElementContainer"]:has([data-testid="stVegaLiteChart"]), [data-testid="stElementContainer"]:has([data-testid="stArrowVegaLiteChart"]) { overflow: visible !important; }

[data-testid="stSidebar"] [data-testid="stButton"] button[kind="primary"] {
  width: 100%; background: #E3C27A !important; color: #1F3A33 !important; border: none !important; border-radius: 8px;
  padding: 12px 0; font-weight: 800; box-shadow: 0 2px 0 #B8964F; transition: background-color .15s ease, transform .08s ease; }
[data-testid="stSidebar"] [data-testid="stButton"] button[kind="primary"] p { color: #1F3A33 !important; font-weight: 800; font-size: 1rem; }
[data-testid="stSidebar"] [data-testid="stButton"] button[kind="primary"]:hover { background: #EDCF8E !important; }
[data-testid="stSidebar"] [data-testid="stButton"] button[kind="primary"]:active { background: #C9A55A !important; transform: translateY(2px); box-shadow: none; }
[data-testid="stSidebar"] [data-testid="stButton"] button[kind="secondary"] {
  background: transparent !important; border: 1px solid #3A5F55 !important; color: #E3C27A !important; border-radius: 8px; }
[data-testid="stSidebar"] [data-testid="stButton"] button[kind="secondary"] p { color: #E3C27A !important; font-weight: 700; }
[data-testid="stSidebar"] [data-testid="stButton"] button[kind="secondary"]:hover { background: #2A4A42 !important; }
[data-testid="stSidebar"] [data-testid="stMultiSelect"] .react-aria-ComboBox div,
[data-testid="stSidebar"] [data-testid="stMultiSelect"] [data-baseweb="select"] div,
[data-testid="stSidebar"] [data-testid="stMultiSelect"] input { background-color: #2A4A42 !important; color: #FFFFFF !important;
  -webkit-text-fill-color: #FFFFFF !important; border-color: #3A5F55 !important; }
[data-testid="stSidebar"] [data-testid="stMultiSelect"] [data-baseweb="tag"], [data-testid="stSidebar"] [data-testid="stMultiSelect"] [role="row"] span[class*="Tag"] {
  background-color: #E3C27A !important; color: #1F3A33 !important; }
[data-testid="stSidebar"] [data-testid="stMultiSelect"] [data-baseweb="tag"] * { color: #1F3A33 !important; background: transparent !important; }
.side-hold { font-family: var(--sans); line-height: 1.15; }
.side-hold b { color: #FFFFFF; font-size: .95rem; display: block; }
.side-hold span { color: #B9CBC3; font-size: .75rem; }

[data-testid="stSidebar"] [data-testid="stMultiSelect"] [role="group"] > span { background-color: #E3C27A !important; color: #1F3A33 !important; border-radius: 6px;
  padding: 2px 8px !important; margin: 3px 4px 3px 0 !important; font-size: .82rem !important; height: auto !important; }
[data-testid="stSidebar"] [data-testid="stMultiSelect"] .react-aria-ComboBox > [role="group"] { flex-wrap: nowrap !important; align-items: flex-start; }
[data-testid="stSidebar"] [data-testid="stMultiSelect"] .react-aria-ComboBox > [role="group"] > div { flex: 1 1 auto; min-width: 0; }
[data-testid="stSidebar"] [data-testid="stMultiSelect"] .react-aria-ComboBox > [role="group"] > button { margin-top: 6px; flex: 0 0 auto; }
[data-testid="stSidebar"] [data-testid="stMultiSelect"] [role="group"] > span * { color: #1F3A33 !important; background: transparent !important;
  -webkit-text-fill-color: #1F3A33 !important; font-weight: 700; }
[data-testid="stSidebar"] [data-testid="stMultiSelect"] .react-aria-ComboBox > div,
[data-testid="stSidebar"] [data-testid="stMultiSelect"] .react-aria-ComboBox > div > div { max-height: none !important; }

[data-testid="stElementToolbar"] button[aria-label="Show data"] { display: none !important; }
/* Tables, buttons and expanders keep the light look even if the viewer switches Streamlit to dark mode */
.dtable { overflow: auto; border: 1px solid #E4DED2; border-radius: 10px; background: #FFFFFF; margin: 4px 0 10px; }
.dtable table { width: 100%; border-collapse: collapse; font-family: var(--sans); font-size: .85rem; color: #1E2A24; }
.dtable thead th { position: sticky; top: 0; background: #F3F0E8; color: #5B675F; font-weight: 600; text-align: left;
  padding: 8px 10px; border-bottom: 1px solid #E4DED2; white-space: nowrap; font-size: .78rem; }
.dtable td { padding: 7px 10px; border-bottom: 1px solid #F0ECE3; white-space: nowrap; color: #1E2A24; background: #FFFFFF; }
.dtable td.num { text-align: right; font-variant-numeric: tabular-nums; }
.dtable th.num { text-align: right; }
.dtable td.pos { color: #2F5D50; } .dtable td.neg { color: #8C2F39; }
.dtable tr:hover td { background: #FAF7F0; }
.dtable tr.row-port td { background: #EEF5EF; font-weight: 700; }
.dtable tr.row-bench td { background: #F8ECEC; font-weight: 700; }
.dtable tr:last-child td { border-bottom: none; }
[data-testid="stDownloadButton"] button { background: #FFFFFF !important; color: #2F5D50 !important;
  border: 1px solid #2F5D50 !important; border-radius: 8px; }
[data-testid="stDownloadButton"] button * { color: #2F5D50 !important; }
[data-testid="stDownloadButton"] button:hover { background: #2F5D50 !important; }
[data-testid="stDownloadButton"] button:hover * { color: #FFFFFF !important; }
[data-testid="stMain"] [data-testid="stExpander"] details { background: #FFFFFF !important; border: 1px solid #E4DED2 !important; border-radius: 10px; }
[data-testid="stMain"] [data-testid="stExpander"] summary { background: #FFFFFF !important; color: #1E2A24 !important; }
[data-testid="stMain"] [data-testid="stExpander"] summary * { color: #1E2A24 !important; }
[data-testid="stMain"] [data-testid="stExpander"] [data-testid="stExpanderDetails"] { background: #FFFFFF !important; color: #1E2A24 !important; }
[data-testid="stMain"] [data-testid="stSelectbox"] .react-aria-ComboBox div,
[data-testid="stMain"] [data-testid="stSelectbox"] [data-baseweb="select"] > div,
[data-testid="stMain"] [data-testid="stSelectbox"] input { background-color: #FFFFFF !important; color: #1E2A24 !important;
  -webkit-text-fill-color: #1E2A24 !important; border-color: #D8D1C2 !important; }
[data-testid="stMain"] [data-testid="stSelectbox"] svg { fill: #1E2A24 !important; color: #1E2A24 !important; }
[data-testid="stMain"] [data-testid="stWidgetLabel"] p, [data-testid="stMain"] [data-testid="stCaptionContainer"] { color: #5B675F !important; }

[class*="st-key-view_"] [data-testid="stButtonGroup"] { margin-bottom: -6px; }
[class*="st-key-view_"] [data-testid="stButtonGroup"] button { min-height: 30px; padding: 4px 16px !important; border-radius: 999px !important;
  border: 1px solid var(--line) !important; background: var(--paper) !important; }
[class*="st-key-view_"] [data-testid="stButtonGroup"] button p { font-size: .85rem; font-weight: 700; color: var(--muted) !important; }
[class*="st-key-view_"] [data-testid="stButtonGroup"] button[kind$="Active"],
[class*="st-key-view_"] [data-testid="stButtonGroup"] button[aria-checked="true"] { background: #1F3A33 !important; border-color: #1F3A33 !important; }
[class*="st-key-view_"] [data-testid="stButtonGroup"] button[kind$="Active"] p,
[class*="st-key-view_"] [data-testid="stButtonGroup"] button[aria-checked="true"] p { color: #FFFFFF !important; }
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


def gauge_card(label, value_text, status_html, value, max_value, bands, ticks, alt_color=False, accent=None):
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
<div class="gauge-card{' alt' if alt_color else ''}" style="{f'border-top-color:{accent}' if accent else ''}">
  <div class="g-head">
    <div><div class="g-label">{label}</div><div class="g-value">{value_text}</div></div>
    {status_html}
  </div>
  <div class="track"><div class="bands">{band_html}</div><div class="marker" style="left:{pos}%"></div></div>
  <div class="scale">{tick_html}{zone_html}</div>
</div>"""


def finish(chart, right_pad: int = 22):
    """Shared chart styling: white background, soft grid, muted labels."""
    font = "Inter"
    return (
        chart.configure(background="#FFFFFF", padding={"left": 16, "right": right_pad, "top": 14, "bottom": 10})
        .configure_axis(labelColor="#55544D", titleColor="#55544D", gridColor="#E4DED2",
                        domain=False, tickColor="#E4DED2", labelFont=font, titleFont=font)
        .configure_legend(labelFont=font, labelColor=INK, labelFontSize=13, symbolSize=160)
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

def data_cutoff() -> pd.Timestamp:
    """Today's date in U.S. market time. Downloads stop the day before it, so
    both pages always end on the same last completed trading day."""
    from datetime import datetime
    from zoneinfo import ZoneInfo
    return pd.Timestamp(datetime.now(ZoneInfo("America/New_York")).date())


@st.cache_data(ttl=6 * 3600, show_spinner=False)
def download_closes(tickers: tuple, start: str, end: str) -> pd.DataFrame:
    """Download daily closing prices (adjusted for splits and dividends) from Yahoo Finance.

    'end' is not included, so the data stops at the last completed trading day.
    Returns a table with one column per ticker and one row per trading day.
    """
    raw = yf.download(list(tickers), start=start, end=end, auto_adjust=True, progress=False)
    if raw is None or raw.empty:
        return pd.DataFrame()
    closes = raw["Close"]
    if isinstance(closes, pd.Series):  # a single ticker can come back as a Series
        closes = closes.to_frame(name=tickers[0])
    return closes


# Selectable analysis periods. The assignment uses 6 months (stock) and 1 year (portfolio).
PERIODS = {
    "3 months": pd.DateOffset(months=3), "6 months": pd.DateOffset(months=6),
    "1 year": pd.DateOffset(years=1), "2 years": pd.DateOffset(years=2),
    "3 years": pd.DateOffset(years=3), "5 years": pd.DateOffset(years=5),
}
YTD = "Year to date"   # from January 1 of the current year
STOCK_PERIODS = ["3 months", "6 months", YTD, "1 year", "2 years", "5 years"]
PORTFOLIO_PERIODS = ["6 months", YTD, "1 year", "2 years", "3 years", "5 years"]


def get_closes(tickers: list, period: str):
    """Return (prices, failed) for a period such as '6 months'. 'failed' lists tickers with no usable data."""
    end = data_cutoff()
    if period == YTD:
        start = pd.Timestamp(year=end.year, month=1, day=1)
        if start >= end:                      # on January 1 there is no data yet this year
            start = end - pd.Timedelta(days=1)
    else:
        start = end - PERIODS[period]
    closes = download_closes(tuple(tickers), start.strftime("%Y-%m-%d"), end.strftime("%Y-%m-%d"))
    failed = [
        t for t in tickers
        if t not in closes.columns or closes[t].dropna().empty
    ]
    return closes, failed


def html_table(df: pd.DataFrame, formats: dict, color_cols=(), row_class=None, height=None) -> None:
    """Render a table as styled HTML so it looks the same in light and dark mode.

    formats: column -> format string; color_cols: columns colored green/red by sign;
    row_class: optional function(row) -> CSS class for the whole row; height: scroll height in px.
    """
    head = "".join(f'<th class="{"num" if pd.api.types.is_numeric_dtype(df[c]) else "txt"}">{c}</th>' for c in df.columns)
    rows = []
    for _, row in df.iterrows():
        cls = row_class(row) if row_class else ""
        cells = []
        for c in df.columns:
            v = row[c]
            num = isinstance(v, (int, float, np.floating)) and not isinstance(v, bool)
            if num and pd.isna(v):
                text = "–"
            elif c in formats and num:
                text = formats[c].format(v)
            else:
                text = str(v)
            tone = ""
            if num and not pd.isna(v) and c in color_cols:
                tone = " neg" if v < 0 else " pos"
            cells.append(f'<td class="{"num" if num else "txt"}{tone}">{text}</td>')
        rows.append(f'<tr class="{cls}">{"".join(cells)}</tr>')
    style = f' style="max-height:{height}px"' if height else ""
    show(f'<div class="dtable"{style}><table><thead><tr>{head}</tr></thead><tbody>{"".join(rows)}</tbody></table></div>')


def chart_or_table(chart, table: pd.DataFrame, key: str, formats: dict):
    """Show a chart with a one-click Chart / Table switch above it.

    table: wide data (one row per date or holding); formats: column -> format string.
    """
    view = st.segmented_control("View", ["Chart", "Table"], default="Chart", key=f"view_{key}",
                                label_visibility="collapsed") or "Chart"
    if view == "Chart":
        st.altair_chart(chart)
    else:
        shown = table.copy()
        if isinstance(shown.index, pd.DatetimeIndex):
            shown = shown.iloc[::-1]  # newest first
            shown.index = shown.index.strftime("%b %d, %Y")
            shown = shown.rename_axis("Date").reset_index()
        html_table(shown, formats, color_cols=[c for c, f in formats.items() if "+" in f], height=360)


def line_chart(data: pd.DataFrame, y_title: str, y_format: str, colors: list, shade_first: bool = False,
               end_labels: bool = False, label_format: str = "$.4f"):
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
                        legend=alt.Legend(orient="top", title=None, symbolType="stroke", symbolStrokeWidth=4, symbolSize=300)),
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
    if end_labels:
        # Final value of each line, written at the right edge. The date axis is
        # extended a little past the last day so the labels fit inside the chart.
        first_day, last_day = long["Date"].min(), long["Date"].max()
        x_scale = alt.Scale(domain=[first_day.isoformat(), (last_day + (last_day - first_day) * 0.11).isoformat()])
        last_ms = int(pd.Timestamp(last_day).timestamp() * 1000)
        hide_future = alt.Axis(labelExpr=f"datum.value > {last_ms} ? '' : datum.label")
        chart = chart.encode(x=alt.X("Date:T", title=None, scale=x_scale, axis=hide_future))
        ends = long.sort_values("Date").groupby("Series", as_index=False).last()
        ends["Text"] = ends["Value"].map(lambda v: format(v, label_format.lstrip("$")))
        if label_format.startswith("$"):
            ends["Text"] = "$" + ends["Text"]
        end_base = alt.Chart(ends).encode(
            x=alt.X("Date:T", scale=x_scale), y=alt.Y("Value:Q", scale=y_scale),
            color=alt.Color("Series:N", scale=alt.Scale(domain=list(data.columns), range=colors), legend=None),
        )
        dots = end_base.mark_point(filled=True, size=80, opacity=1)
        tags = end_base.mark_text(align="left", dx=10, font="Inter", fontSize=15, fontWeight="bold").encode(text="Text:N")
        chart = alt.layer(chart, dots, tags)
        return finish(chart.properties(height=330))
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


def initials(ticker: str) -> str:
    """Two-letter badge text, e.g. AAPL -> AA."""
    return ticker.replace("-", "")[:2]


def stock_tab(ticker: str, period: str = "6 months"):
    # Step 1-2: download the selected period (6 months for the assignment) and use the closing prices
    with st.spinner(f"Loading {period} of prices for {ticker}..."):
        closes, failed = get_closes([ticker], period)
    if failed:
        st.error(f"No price data found for {ticker}. Check the ticker symbol.")
        return
    price = closes[ticker].dropna()
    if len(price) < 51:
        st.error("Not enough price history to calculate a 50-day moving average. Choose a longer analysis period.")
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
    call_note = "Combined technical indicators"

    def gap_note(avg):
        gap = current / avg - 1
        return f'<div class="ov-d {"good" if gap >= 0 else "bad"}">Price {abs(gap):.1%} {"above" if gap >= 0 else "below"}</div>'

    name = COMPANY_NAMES.get(ticker, ticker)
    show(f"""
<div class="overview">
  <div class="ov-head">
    <div class="ov-id"><div class="mono" style="font-size:{1.15 if len(ticker) <= 3 else 0.9}rem">{ticker}</div>
      <div><div class="ov-name">{name}</div><div class="ov-sub">{ticker} &middot; {period} analysis &middot; Latest trading date: {price.index[-1]:%b %d, %Y}</div></div></div>
    {badge(trend, TREND_KIND[trend])}
  </div>
  <div class="ov-grid">
    <div class="ov-cell"><div class="ov-k">Latest closing price</div><div class="ov-v">${current:,.2f}</div><div class="ov-d">{len(price)} trading days</div></div>
    <div class="ov-cell"><div class="ov-k">20-day MA</div><div class="ov-v">${ma20_now:,.2f}</div>{gap_note(ma20_now)}</div>
    <div class="ov-cell"><div class="ov-k">50-day MA</div><div class="ov-v">${ma50_now:,.2f}</div>{gap_note(ma50_now)}</div>
    <div class="ov-cell"><div class="ov-k">RSI (14-day)</div><div class="ov-v">{rsi_now:.1f}</div><div class="ov-d">{rsi_result}</div></div>
    <div class="ov-cell"><div class="ov-k">Annualized volatility</div><div class="ov-v">{vol_now:.1%}</div><div class="ov-d {VOL_KIND[vol_result] if vol_result != 'Medium' else ''}">{vol_result} historical volatility</div></div>
    <div class="ov-cell"><div class="ov-k">Trading signal</div><div class="ov-v {CALL_KIND[call]}">{call.upper()}</div><div class="ov-d">{call_note}</div></div>
  </div>
</div>""")

    # 01 Price & Trend Analysis
    show(section("01", "Price &amp; Trend Analysis", f"Adjusted closing price with 20-day and 50-day moving averages over {period}"))
    chart_data = pd.DataFrame({"Closing price": price, "20-day MA": ma20, "50-day MA": ma50})
    chart_or_table(line_chart(chart_data, "Price ($)", "$,.0f", ["#1F3A33", "#C09A45", "#4F79A8"], shade_first=True),
                   chart_data, "price", {c: "${:,.2f}" for c in chart_data.columns})

    # 02 Momentum & Risk Indicators
    show(section("02", "Momentum &amp; Risk Indicators", "14-day RSI momentum and 20-day annualized volatility"))
    g1, g2 = st.columns(2, gap="medium")
    # The volatility scale is at least 0-60% and grows in steps of 20 if volatility is higher
    vol_max = max(60, int(np.ceil(vol_now * 100 / 20) * 20) + 20)
    show(gauge_card(
        "RSI (14-day momentum)", f"{rsi_now:.1f}", badge(rsi_result, RSI_KIND[rsi_result]),
        rsi_now, 100,
        [(0, 30, GAUGE_BANDS[0], "Oversold"), (30, 70, GAUGE_BANDS[1], "Neutral"), (70, 100, GAUGE_BANDS[2], "Overbought")],
        [0, 30, 70, 100],
    ), g1)
    show(gauge_card(
        "Volatility (20-day, annualized)", f"{vol_now:.1%}", badge(f"{vol_result} historical volatility", VOL_KIND[vol_result]),
        vol_now * 100, vol_max,
        [(0, 25, GAUGE_BANDS[0], "Low"), (25, 40, GAUGE_BANDS[1], "Medium"), (40, vol_max, GAUGE_BANDS[2], "High")],
        [0, 25, 40, vol_max], accent={'Low': FOREST, 'Medium': GOLD, 'High': BURGUNDY}[vol_result],
    ), g2)

    # 03 Trading Signal
    show(section("03", "Trading Signal", "Rule-based Buy, Sell or Hold signal from trend, momentum and volatility"))
    ok = '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="9"/><path d="M8 12l3 3 5-6"/></svg>'
    caution = '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="9"/><path d="M12 7v6"/><path d="M12 16.5v.5"/></svg>'
    neutral = '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round"><circle cx="12" cy="12" r="9"/><path d="M8 12h8"/></svg>'
    trend_row = {
        "Strong Uptrend": ("good", ok, "Price is above both moving averages, and the 20-day is above the 50-day."),
        "Strong Downtrend": ("bad", caution, "Price is below both moving averages, and the 20-day is below the 50-day."),
        "Mixed Trend": ("neutral", neutral, "Price and the two moving averages do not line up in one direction."),
    }[trend]
    rsi_row = {
        "Neutral": ("good", ok, "RSI is between 30 and 70, so the price is neither overbought nor oversold."),
        "Overbought": ("warn", caution, "RSI is above 70, so the recent rise may be overstretched."),
        "Oversold": ("warn", caution, "RSI is below 30, so the recent fall may be overstretched."),
    }[rsi_result]
    vol_row = {
        "Low": ("good", ok, "Historical volatility is below 25%."),
        "Medium": ("neutral", neutral, "Historical volatility is between 25% and 40%."),
        "High": ("bad", caution, "Historical volatility is above 40%, so price swings are large."),
    }[vol_result]

    def check_row(kind, icon, title, desc, value):
        return (f'<div class="ck-row"><span class="ck-icon {kind}">{icon}</span>'
                f'<div class="ck-text"><div class="ck-title">{title}</div><div class="ck-desc">{desc}</div></div>'
                f'<div class="ck-val {kind}">{value}</div></div>')

    show(f"""
<div class="signal {CALL_KIND[call]}">
  <div class="sg-k">Rule-based trading signal</div>
  <div class="sg-call">{call.upper()}</div>
  <div class="ck">
    {check_row(trend_row[0], trend_row[1], "Trend", trend_row[2], trend)}
    {check_row(rsi_row[0], rsi_row[1], "Momentum", rsi_row[2], f"{rsi_result} &middot; {rsi_now:.1f}")}
    {check_row(vol_row[0], vol_row[1], "Volatility", vol_row[2], f"{vol_result} &middot; {vol_now:.1%}")}
  </div>
  <div class="sg-sum">The combined indicators support a <b>{call}</b> signal under the defined analytical model: {reason}.</div>
  <div class="sg-note">For educational purposes. Not investment advice.</div>
</div>""")

    st.write("")
    with st.expander("Methodology & Calculations"):
        st.markdown(
            """
- **Prices:** latest available daily closes from Yahoo Finance, adjusted for stock splits and dividends.
- **Current price:** the most recent adjusted closing price.
- **Moving average:** the average closing price over the last 20 or 50 trading days.
- **Trend:** Strong Uptrend if price > 20-day MA > 50-day MA; Strong Downtrend if price < 20-day MA < 50-day MA; otherwise Mixed.
- **RSI:** 100 − 100 / (1 + average gain ÷ average loss) over 14 days. Above 70 is Overbought, below 30 is Oversold.
- **Volatility:** standard deviation of the last 20 daily returns × √252. Above 40% is High, above 25% is Medium, otherwise Low.
- **Recommendation (rule-based model):** Buy in a strong uptrend unless RSI is overbought; Sell in a strong downtrend unless RSI is oversold; otherwise Hold. High volatility downgrades a Buy to Hold.
            """
        )

    export = pd.DataFrame({"Close": price, "MA20": ma20, "MA50": ma50, "RSI14": rsi_series, "Daily return": price.pct_change()})
    st.download_button(f"Download {ticker} analysis (CSV)", export.to_csv().encode(), f"{ticker}_analysis.csv", "text/csv", icon=":material/download:")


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
        "Annualized return (arithmetic)": annual_return,
        "Annualized volatility": annual_vol,
        "Sharpe ratio": sharpe,
    }


DONUT_COLORS = ["#24493F", "#4A7A68", "#8FA89D", "#C4A464", "#94565B", "#4F79A8", "#B9824A", "#6E8B5A", "#7A5C7E", "#A3A39B"]


def pp(diff: float) -> str:
    """Difference between two returns in percentage points, e.g. +14.38 pp."""
    return f"{diff * 100:+.2f} pp"


def portfolio_tab(tickers: list, weights: list, benchmark: str, risk_free: float, total_weight: float,
                  period: str = "6 months"):
    # Input checks
    problems = []
    if any(not t for t in tickers):
        problems.append("Every portfolio slot needs a ticker.")
    if len(set(tickers)) < len(tickers):
        problems.append("Portfolio tickers must all be different.")
    if abs(total_weight - 1) > 0.001:
        problems.append(f"The weights total {total_weight:.0%}. They must total 100%.")
    if not benchmark:
        problems.append("Enter a benchmark ticker in the sidebar.")
    if problems:
        for p in problems:
            st.error(p)
        return

    # Step 1: download the selected period (1 year for the assignment) for the stocks and the benchmark
    all_tickers = list(dict.fromkeys(tickers + [benchmark]))
    with st.spinner(f"Loading {period} of prices for the portfolio and benchmark..."):
        closes, failed = get_closes(all_tickers, period)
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

    # Portfolio Overview: key metrics on the left, allocation donut on the right
    show(f"""
<div class="metric-wrap">
  <div class="ov-head">
    <div><div class="ov-name">Portfolio Overview</div>
      <div class="ov-sub">{period} analysis &middot; Latest trading date: {returns.index[-1]:%b %d, %Y} &middot; Benchmark: {benchmark} &middot; Risk-free rate: {risk_free:.2%} &middot; Daily rebalanced</div></div>
    {badge("Outperformed benchmark", "good") if beat else badge("Underperformed benchmark", "bad")}
  </div>
  <div class="metric-grid">
    <div class="metric"><div class="ov-k">Total return</div><div class="ov-v {'good' if port['Total return'] >= 0 else 'bad'}">{port['Total return']:+.2%}</div>
      <div class="ov-d">{benchmark}: {bench['Total return']:+.2%}</div></div>
    <div class="metric"><div class="ov-k">{'Outperformance' if beat else 'Underperformance'}</div><div class="ov-v {'good' if beat else 'bad'}">{pp(relative)}</div>
      <div class="ov-d">Relative to {benchmark}</div></div>
    <div class="metric"><div class="ov-k">Annualized volatility</div><div class="ov-v">{port['Annualized volatility']:.2%}</div>
      <div class="ov-d">{benchmark}: {bench['Annualized volatility']:.2%}</div></div>
    <div class="metric"><div class="ov-k">Sharpe ratio</div><div class="ov-v">{port['Sharpe ratio']:.2f}</div>
      <div class="ov-d">{benchmark}: {bench['Sharpe ratio']:.2f}</div></div>
  </div>
</div>""")

    st.write("")
    alloc_card = st.container(border=True, key="alloc_card")
    donut_col, alloc_col = alloc_card.columns([2, 3], gap="large", vertical_alignment="center")
    with donut_col:
        mix = pd.DataFrame({"Ticker": tickers, "Weight": weights})
        arcs = alt.Chart(mix).mark_arc(innerRadius=78, outerRadius=130, stroke="#FFFFFF", strokeWidth=3).encode(
            theta=alt.Theta("Weight:Q", stack=True),
            color=alt.Color("Ticker:N", scale=alt.Scale(domain=tickers, range=DONUT_COLORS), legend=None),
            order=alt.Order("order:Q"),
            tooltip=["Ticker", alt.Tooltip("Weight:Q", format=".0%")],
        ).transform_calculate(order="indexof(" + str(tickers) + ", datum.Ticker)")
        center = alt.Chart(pd.DataFrame({"t": [str(len(tickers))], "s": ["Holdings"]}))
        big = center.mark_text(fontSize=40, fontWeight="bold", font="Source Serif 4", color=INK, dy=-8).encode(text="t:N")
        small = center.mark_text(fontSize=14, font="Inter", color="#55544D", dy=24).encode(text="s:N")
        st.altair_chart(finish(alt.layer(arcs, big, small).properties(height=300)))
    with alloc_col:
        rows_html = "".join(
            f'<div class="a-row"><span><span class="dot" style="background:{DONUT_COLORS[i]}"></span><b>{t}</b>'
            f'<span class="n">{COMPANY_NAMES.get(t, "")}</span></span><span class="w">{wt:.0%}</span></div>'
            for i, (t, wt) in enumerate(zip(tickers, weights))
        )
        show(f'<div class="alloc"><div class="a-title">Portfolio Allocation</div>{rows_html}'
             f'<div class="a-total"><span>Total</span><span>{sum(weights):.0%}</span></div></div>')

    # 01 Benchmark Comparison
    show(section("01", "Benchmark Comparison", "Portfolio versus benchmark on return, volatility and Sharpe ratio"))

    # Advantage = how much the portfolio leads (or trails) the benchmark, from unrounded values
    ret_gap = port["Total return"] - bench["Total return"]
    vol_gap = port["Annualized volatility"] - bench["Annualized volatility"]
    sharpe_gap = port["Sharpe ratio"] - bench["Sharpe ratio"]

    def adv(text, good):
        return f'<td class="adv {"good" if good else "bad"}">{text}</td>'

    show(f"""
<table class="h2h">
  <tr><th>Measure</th><th>Portfolio</th><th>{benchmark}</th><th>Portfolio advantage</th></tr>
  <tr><td class="metric">Total return<span>Higher is better</span></td>
      <td>{port['Total return']:+.2%}</td><td>{bench['Total return']:+.2%}</td>
      {adv(f"{ret_gap * 100:+.2f} pp", ret_gap > 0)}</tr>
  <tr><td class="metric">Annualized volatility<span>Lower historical volatility is better</span></td>
      <td>{port['Annualized volatility']:.2%}</td><td>{bench['Annualized volatility']:.2%}</td>
      {adv(f"{abs(vol_gap) * 100:.2f} pp {'lower' if vol_gap < 0 else 'higher'}", vol_gap < 0)}</tr>
  <tr><td class="metric">Sharpe ratio<span>Higher risk-adjusted return is better</span></td>
      <td>{port['Sharpe ratio']:.2f}</td><td>{bench['Sharpe ratio']:.2f}</td>
      {adv(f"{sharpe_gap:+.2f}", sharpe_gap > 0)}</tr>
</table>""")

    # 02 Historical Performance: growth of $1 is the largest chart on the page
    show(section("02", "Historical Performance", f"Growth of $1 invested in the portfolio and the benchmark over {period}"))
    growth = pd.DataFrame({
        "Portfolio": (1 + port_returns).cumprod(),
        bench_label: (1 + bench_returns).cumprod(),
    })
    chart_or_table(line_chart(growth, "Value of $1", "$.2f", [FOREST, BURGUNDY], end_labels=True).properties(height=420),
                   growth, "growth", {c: "${:,.4f}" for c in growth.columns})

    # 03 Individual Asset Performance
    show(section("03", "Individual Asset Performance", "Total return, volatility and Sharpe ratio by holding"))
    bar_data = table["Total return"].rename(index={bench_label: benchmark}).rename_axis("Holding").reset_index()
    bar_data["Type"] = ["Stock"] * len(tickers) + ["Portfolio", "Benchmark"]
    bar_data["Label"] = bar_data["Total return"].map(lambda v: f"{v:+.2%}")
    bar_data["Pos"] = np.where(bar_data["Total return"] >= 0, "right", "left")
    # Leave room on both sides so value labels never collide with the ticker names
    lo_v, hi_v = min(0.0, bar_data["Total return"].min()), max(0.0, bar_data["Total return"].max())
    span = max(hi_v - lo_v, 0.05)
    lo_x = lo_v - span * 0.22 if lo_v < 0 else 0.0
    hi_x = hi_v + span * 0.22 if hi_v > 0 else 0.0
    base = alt.Chart(bar_data).encode(
        y=alt.Y("Holding:N", sort=list(bar_data["Holding"]), title=None,
                axis=alt.Axis(labelOverlap=False, labelLimit=220, labelFontSize=13, labelColor=INK, ticks=False)),
        x=alt.X("Total return:Q", title=None, scale=alt.Scale(domain=[lo_x, hi_x], nice=False),
                axis=alt.Axis(format="%", tickCount=5)),
    )
    bar_marks = base.mark_bar(cornerRadiusEnd=4, height=26).encode(
        color=alt.Color("Type:N",
                        scale=alt.Scale(domain=["Stock", "Portfolio", "Benchmark"], range=["#8FAE9F", FOREST, BURGUNDY]),
                        legend=alt.Legend(orient="top", title=None, symbolType="square", symbolSize=180)),
        tooltip=["Holding", alt.Tooltip("Total return:Q", format="+.2%")],
    )
    pos_labels = base.transform_filter(alt.datum["Total return"] >= 0).mark_text(
        align="left", dx=8, font="Inter", fontSize=13, fontWeight="bold", color=INK).encode(text="Label:N")
    neg_labels = base.transform_filter(alt.datum["Total return"] < 0).mark_text(
        align="right", dx=-8, font="Inter", fontSize=13, fontWeight="bold", color=BURGUNDY).encode(text="Label:N")
    zero_line = alt.Chart(pd.DataFrame({"x": [0.0]})).mark_rule(color="#8A8678", strokeWidth=1.5).encode(x="x:Q")
    bars = alt.layer(bar_marks, zero_line, pos_labels, neg_labels).properties(height=340)
    st.caption("Total return over the analysis period.")
    chart_or_table(finish(bars), bar_data[["Holding", "Type", "Total return"]], "assets", {"Total return": "{:+.2%}"})

    display = table.rename_axis("Holding").reset_index()
    display.insert(1, "Company", [COMPANY_NAMES.get(t, "") for t in tickers] + ["Weighted portfolio", COMPANY_NAMES.get(benchmark, "Benchmark")])

    html_table(display, {"Total return": "{:.2%}", "Annualized return (arithmetic)": "{:.2%}",
                         "Annualized volatility": "{:.2%}", "Sharpe ratio": "{:.2f}"},
               row_class=lambda r: "row-port" if r["Holding"] == "Portfolio" else ("row-bench" if r["Holding"] == bench_label else ""))
    st.download_button("Download performance table (CSV)", display.to_csv(index=False).encode(),
                       "portfolio_performance.csv", "text/csv", icon=":material/download:")

    # 04 Daily Returns (rubric: display daily returns for stocks, portfolio and benchmark)
    show(section("04", "Daily Returns", "Day-over-day percentage change for each holding, the portfolio and the benchmark"))
    daily = stock_returns.copy()
    daily["Portfolio"] = port_returns
    daily[bench_label] = bench_returns

    d_left, d_right = st.columns([3, 2], gap="medium")
    with d_left:
        # Pick any holding, the portfolio or the benchmark; bars show its last 60 trading days
        choices = ["Portfolio", bench_label] + tickers
        pick = st.selectbox("Show daily returns for", choices, key="daily_pick",
                            format_func=lambda c: f"{c} ({COMPANY_NAMES[c]})" if c in COMPANY_NAMES else c)
        last = daily[pick].tail(60).rename("Return").rename_axis("Date").reset_index()
        last["Day"] = np.where(last["Return"] >= 0, "Up day", "Down day")
        day_bars = (
            alt.Chart(last)
            .mark_bar(width={"band": 0.75})
            .encode(
                x=alt.X("Date:T", title=None),
                y=alt.Y("Return:Q", title="Daily return", axis=alt.Axis(format=".1%")),
                color=alt.Color("Day:N", scale=alt.Scale(domain=["Up day", "Down day"], range=[FOREST, BURGUNDY]),
                                legend=alt.Legend(orient="top", title=None, symbolType="square", symbolSize=180)),
                tooltip=[alt.Tooltip("Date:T"), alt.Tooltip("Return:Q", format="+.2%")],
            )
            .properties(height=330)
        )
        chart_or_table(finish(day_bars), daily[[pick]].tail(60).rename(columns={pick: "Daily return"}),
                       "daily", {"Daily return": "{:+.2%}"})
        st.caption(f"{pick} daily returns, last 60 trading days.")
    with d_right:
        summary = pd.DataFrame({
            "Average day": daily.mean(),
            "Best day": daily.max(),
            "Worst day": daily.min(),
            "Up days": (daily > 0).mean(),
        }).rename(index={bench_label: benchmark}).rename_axis("Holding").reset_index()
        html_table(summary, {"Average day": "{:+.2%}", "Best day": "{:+.2%}", "Worst day": "{:+.2%}", "Up days": "{:.0%}"},
                   row_class=lambda r: "row-port" if r["Holding"] == "Portfolio" else ("row-bench" if r["Holding"] == benchmark else ""))
        st.caption("Up days: share of trading days with a positive return.")

    with st.expander(f"Daily returns table: every stock, the portfolio and {benchmark} ({len(daily)} trading days)", expanded=True):
        full = daily.iloc[::-1].copy()
        full.index = full.index.strftime("%a %b %d, %Y")
        full = full.rename_axis("Date").reset_index()
        html_table(full, {c: "{:+.2%}" for c in daily.columns}, color_cols=list(daily.columns), height=360)
        st.download_button("Download daily returns (CSV)", daily.to_csv().encode(), "daily_returns.csv", "text/csv", icon=":material/download:")

    # 05 Financial Interpretation
    show(section("05", "Financial Interpretation", "Summary of performance, risk and risk-adjusted return"))
    icons = {'up': '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><path d="M3 17l6-6 4 4 8-8"/><path d="M15 7h6v6"/></svg>', 'down': '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><path d="M3 7l6 6 4-4 8 8"/><path d="M15 17h6v-6"/></svg>', 'shield': '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 3l8 3v6c0 5-3.5 8-8 9-4.5-1-8-4-8-9V6z"/><path d="M9 12l2 2 4-4"/></svg>', 'gauge': '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><rect x="3" y="3" width="18" height="18" rx="3"/><path d="M7 15l3-4 3 2 4-6"/></svg>'}

    def insight(kind, icon, label, head, body):
        return (f'<div class="insight {kind}"><div class="i-icon">{icons[icon]}</div><div class="i-k">{label}</div>'
                f'<div class="i-head">{head}</div><div class="i-body">{body}</div></div>')

    cards = [
        insight("good" if beat else "bad", "up" if beat else "down", "Return",
                "Outperformed" if beat else "Underperformed",
                f"{'Exceeded' if beat else 'Trailed'} {benchmark} by {abs(relative) * 100:.2f} percentage points."),
        insight("warn" if more_risky else "good", "shield", "Risk",
                "Higher historical volatility" if more_risky else "Lower historical volatility",
                f"{port['Annualized volatility']:.2%} compared with {benchmark}'s {bench['Annualized volatility']:.2%}."),
        insight("good" if more_efficient else "bad", "gauge", "Risk-adjusted",
                "Higher risk-adjusted return" if more_efficient else "Lower risk-adjusted return",
                f"Sharpe ratio of {port['Sharpe ratio']:.2f} compared with {bench['Sharpe ratio']:.2f}."),
    ]
    show('<div class="insights">' + "".join(cards) + '</div>')

    if beat and more_efficient:
        show('<div class="overall good">Overall: the portfolio performed well relative to the market.</div>')
    elif beat or more_efficient:
        show('<div class="overall warn">Overall: mixed result. The portfolio did well on one measure but not both.</div>')
    else:
        show('<div class="overall bad">Overall: the portfolio did not perform well relative to the market.</div>')

    st.write("")
    with st.expander("Methodology & Assumptions"):
        st.markdown(
            f"""
- **Prices:** latest available daily closes from Yahoo Finance, adjusted for stock splits and dividends.
- **Portfolio returns:** weighted sum of each stock's daily return. Weights are held constant, which assumes the portfolio is rebalanced back to its target weights every day (not buy-and-hold).
- **Total return:** growth over the year, calculated as the product of (1 + daily return) − 1.
- **Outperformance:** portfolio total return minus benchmark total return, in percentage points (pp).
- **Annualized return (arithmetic):** average daily return × 252. This is not the compounded (geometric) annual return.
- **Annualized volatility:** standard deviation of daily returns × √252.
- **Sharpe ratio:** (annualized arithmetic return − annual risk-free rate) ÷ annualized volatility. Return and risk-free rate are both annual, so no conversion to a daily rate is needed.
- **Volatility as risk:** volatility measures historical price swings only. It does not capture every form of investment risk.
- **Risk-free rate used:** {risk_free:.2%}.
            """
        )


# ---------------------------------------------------------------------------
# PAGE LAYOUT: header, navigation, and a sidebar that matches the selected page
# ---------------------------------------------------------------------------

def clean_ticker(text: str) -> str:
    return text.strip().upper()


show("""
<div class="masthead">
  <div class="kicker">FIN 330 &middot; Data Analytics in Finance</div>
  <div class="title">Investment Analytics</div>
  <div class="sub">Stock Trend Analysis and Portfolio Performance Dashboard, using the latest available Yahoo Finance data.</div>
  <div class="rule"></div>
</div>
""")

PAGES = {"stock": ":material/candlestick_chart: Stock Analysis", "portfolio": ":material/donut_large: Portfolio Performance"}

# ---------------------------------------------------------------------------
# REMEMBERED SETTINGS
# Every choice is kept in "saved" (survives switching pages) and in the page
# address (survives a browser refresh), so the app never snaps back to defaults.
# ---------------------------------------------------------------------------

DEFAULTS = {
    "page": "stock", "ticker": "AAPL", "stock_period": "6 months",
    "holdings": ["AAPL", "MSFT", "JPM", "JNJ", "XOM"], "weights": {"AAPL": 20, "MSFT": 20, "JPM": 20, "JNJ": 20, "XOM": 20},
    "benchmark": "SPY", "risk_free": 4.25, "portfolio_period": "1 year",
}
BENCHMARKS = ["SPY", "QQQ", "DIA", "IWM", "VTI", "AGG", "TLT", "GLD"]
MIN_HOLDINGS, MAX_HOLDINGS = 2, 10
TICKER_CHOICES = sorted(COMPANY_NAMES)


def equal_weights(n: int) -> list:
    """Whole-number weights that add up to exactly 100, e.g. 3 -> [34, 33, 33]."""
    base, extra = divmod(100, n)
    return [base + 1 if i < extra else base for i in range(n)]


def load_saved() -> dict:
    """Start from the defaults, then apply anything stored in the page address."""
    saved = {k: (v.copy() if isinstance(v, (list, dict)) else v) for k, v in DEFAULTS.items()}
    q = st.query_params
    try:
        if q.get("page") in PAGES:
            saved["page"] = q["page"]
        if q.get("t"):
            saved["ticker"] = clean_ticker(q["t"])
        if q.get("sp") in PERIODS:
            saved["stock_period"] = q["sp"]
        if q.get("pp") in PERIODS:
            saved["portfolio_period"] = q["pp"]
        if q.get("b"):
            saved["benchmark"] = clean_ticker(q["b"])
        if q.get("rf"):
            saved["risk_free"] = float(q["rf"])
        if q.get("h"):
            pairs = [item.split(":") for item in q["h"].split(",") if item]
            holdings = [clean_ticker(t) for t, _ in pairs][:MAX_HOLDINGS]
            if len(holdings) >= 1:
                saved["holdings"] = holdings
                saved["weights"] = {clean_ticker(t): int(w) for t, w in pairs}
    except (ValueError, KeyError):
        pass  # a damaged address just falls back to the defaults
    return saved


def save_to_address(saved: dict):
    st.query_params.update({
        "page": saved["page"], "t": saved["ticker"], "sp": saved["stock_period"],
        "pp": saved["portfolio_period"], "b": saved["benchmark"], "rf": f"{saved['risk_free']:g}",
        "h": ",".join(f"{t}:{saved['weights'].get(t, 0)}" for t in saved["holdings"]),
    })


def now_central() -> str:
    from datetime import datetime
    from zoneinfo import ZoneInfo
    return datetime.now(ZoneInfo("America/Chicago")).strftime("%I:%M:%S %p CT").lstrip("0")


def label_for(ticker: str) -> str:
    name = COMPANY_NAMES.get(ticker)
    return f"{ticker} · {name}" if name else ticker


def ticker_picker(label, current, key, options, help_text=None):
    """Searchable dropdown of popular tickers that also accepts any typed ticker."""
    choices = options if current in options else [current] + options
    try:
        value = st.selectbox(label, choices, index=choices.index(current), key=key, format_func=label_for,
                             accept_new_options=True, help=help_text, placeholder="Search or type a ticker")
    except TypeError:  # older Streamlit: fall back to a text box
        value = st.text_input(label, current, key=key, help=help_text)
    return clean_ticker(value or current)


saved = st.session_state.setdefault("saved", load_saved())

# Navigation (remembers the last page)
st.session_state.setdefault("page", saved["page"])
nav_args = dict(options=list(PAGES), format_func=PAGES.get, key="page", label_visibility="collapsed")
try:
    page = st.segmented_control("Dashboard", width="stretch", **nav_args) or saved["page"]
except TypeError:  # older Streamlit versions without the width option
    page = st.segmented_control("Dashboard", **nav_args) or saved["page"]
saved["page"] = page

with st.sidebar:
    if page == "stock":
        show('<div class="side-kicker">Analysis settings</div><div class="side-title">Stock Analysis</div><div class="side-rule"></div>')
        saved["ticker"] = ticker_picker("Stock ticker", saved["ticker"], "w_ticker", TICKER_CHOICES,
                                        "Search the list, or type any Yahoo Finance ticker and press Enter.")
        show('<div class="side-hint">Search by ticker or company name, or type any other ticker.</div>')
        saved["stock_period"] = st.selectbox(
            "Analysis period", STOCK_PERIODS, index=STOCK_PERIODS.index(saved["stock_period"]) if saved["stock_period"] in STOCK_PERIODS else 1,
            key="w_stock_period",
            help="6 months is the assignment's period. 3 months is the shortest, because a 50-day moving average needs 50 trading days.")
        if st.button("Analyze Stock", type="primary", use_container_width=True, key="go_stock"):
            st.cache_data.clear()  # fetch fresh prices
            st.session_state["stock_run"] = now_central()
            st.toast(f"Analysis refreshed for {saved['ticker']} ({saved['stock_period']})", icon=":material/check_circle:")
        last = st.session_state.get("stock_run")
        show(f'<div class="side-status">Showing {saved["ticker"]} &middot; {saved["stock_period"]}'
             f'{" &middot; refreshed " + last if last else ""}</div>')
    else:
        show('<div class="side-kicker">Analysis settings</div><div class="side-title">Portfolio Setup</div><div class="side-rule"></div>')
        options = sorted(set(TICKER_CHOICES) | set(saved["holdings"]))
        try:
            picked = st.multiselect(
                "Holdings", options, default=saved["holdings"], key="w_holdings",
                accept_new_options=True, max_selections=MAX_HOLDINGS, placeholder="Search or type tickers",
                help="Pick 2 to 10 holdings. The assignment uses 5. Type any ticker that is not in the list.")
        except TypeError:
            picked = st.multiselect("Holdings", options, default=saved["holdings"], key="w_holdings",
                                    max_selections=MAX_HOLDINGS)
        picked = list(dict.fromkeys(clean_ticker(t) for t in picked if t and t.strip()))

        # When the list of holdings changes, split the weights evenly; otherwise keep the user's weights
        if picked != saved["holdings"]:
            saved["weights"] = {t: w for t, w in zip(picked, equal_weights(len(picked)))} if picked else {}
            for t in picked:
                st.session_state[f"w_weight_{t}"] = saved["weights"][t]
            saved["holdings"] = picked

        if picked:
            show('<div class="side-cols"><span>Holding</span><span>Weight (%)</span></div>')
            for t in picked:
                col_t, col_w = st.columns([2, 1], vertical_alignment="center")
                col_t.markdown(f'<div class="side-hold"><b>{t}</b><span>{COMPANY_NAMES.get(t, "")}</span></div>',
                               unsafe_allow_html=True)
                st.session_state.setdefault(f"w_weight_{t}", saved["weights"].get(t, 0))
                saved["weights"][t] = col_w.number_input(f"Weight for {t} (%)", min_value=0, max_value=100, step=1,
                                                        key=f"w_weight_{t}", label_visibility="collapsed")
            def split_evenly(names=tuple(picked)):
                for t, w in zip(names, equal_weights(len(names))):
                    st.session_state[f"w_weight_{t}"] = w
                    saved["weights"][t] = w

            st.button("Equal weights", use_container_width=True, key="equal", on_click=split_evenly)

        tickers = picked
        weights = [saved["weights"].get(t, 0) / 100 for t in picked]
        total_weight = sum(weights)
        if not picked:
            show('<div class="side-total bad"><span>Total allocation</span><b>Pick at least 2 holdings</b></div>')
        elif abs(total_weight - 1) <= 0.001:
            show(f'<div class="side-total ok"><span>Total allocation</span><b>&#10003; {total_weight:.0%}</b></div>')
        else:
            show(f'<div class="side-total bad"><span>Total allocation</span><b>{total_weight:.0%} &middot; must be 100%</b></div>')

        saved["benchmark"] = ticker_picker("Benchmark", saved["benchmark"], "w_benchmark", BENCHMARKS,
                                           "SPY tracks the S&P 500. Type any other ETF ticker if you prefer.")
        st.session_state.setdefault("w_risk_free", float(saved["risk_free"]))
        saved["risk_free"] = st.number_input(
            "Risk-free rate (%)", min_value=0.0, max_value=20.0, step=0.25, format="%.2f", key="w_risk_free",
            help="Annual rate used in the Sharpe ratio, for example a U.S. Treasury yield.")
        saved["portfolio_period"] = st.selectbox(
            "Analysis period", PORTFOLIO_PERIODS,
            index=PORTFOLIO_PERIODS.index(saved["portfolio_period"]) if saved["portfolio_period"] in PORTFOLIO_PERIODS else 0,
            key="w_portfolio_period", help="The assignment's Part 2 uses 1 year. Pick it here for the graded results.")
        benchmark, risk_free, portfolio_period = saved["benchmark"], saved["risk_free"] / 100, saved["portfolio_period"]

        if st.button("Analyze Portfolio", type="primary", use_container_width=True, key="go_portfolio"):
            st.cache_data.clear()
            st.session_state["portfolio_run"] = now_central()
            st.toast(f"Portfolio refreshed ({len(picked)} holdings, {portfolio_period})", icon=":material/check_circle:")
        last = st.session_state.get("portfolio_run")
        show(f'<div class="side-status">Showing {len(picked)} holdings &middot; {portfolio_period}'
             f'{" &middot; refreshed " + last if last else ""}</div>')
    show('<div class="side-foot">Market data by Yahoo Finance</div>')

save_to_address(saved)

if page == "stock":
    if not saved["ticker"]:
        st.error("Enter a stock ticker in the sidebar.")
    else:
        stock_tab(saved["ticker"], saved["stock_period"])
else:
    if len(tickers) < MIN_HOLDINGS:
        st.info(f"Pick at least {MIN_HOLDINGS} holdings in the sidebar to analyze a portfolio.")
    else:
        portfolio_tab(tickers, weights, benchmark, risk_free, total_weight, portfolio_period)

st.write("")
st.caption("Data from Yahoo Finance via yfinance. Not investment advice.")
