# Stock Trend Analysis and Portfolio Performance Dashboard Using Python

FIN 330: Data Analytics in Finance, Final Project

**Live app:** [Open the dashboard](https://stock-portfolio-dashboard-kijqcgvro82dcvdmbnajtl.streamlit.app/)

**Group members:** Isha Tom, Brayden Bloms

This Streamlit app has two parts:

1. **Stock Analysis (Part 1)**: trend, momentum, risk and a Buy / Sell / Hold call for any single stock.
2. **Portfolio Dashboard (Part 2)**: return, risk and Sharpe ratio for a weighted portfolio compared with a benchmark ETF.

All prices come from Yahoo Finance through the `yfinance` library and update each time the app runs.

---

## How to run the app

### Option 1: Online (no setup)

Open the live app link above. It runs on Streamlit Community Cloud.

### Option 2: On your own computer

You need Python 3.10 or newer.

```bash
# 1. Download the code
git clone https://github.com/ishadeeptom/stock-portfolio-dashboard.git
cd stock-portfolio-dashboard

# 2. Install the required packages
pip install -r requirements.txt

# 3. Start the app
streamlit run app.py
```

The app opens in your browser at `http://localhost:8501`.

---

## How to use it

Use the buttons at the top of the page to switch between **Stock Analysis** and **Portfolio Dashboard**. All inputs are in the left sidebar and apply as soon as you change them. The **Analyze** button downloads fresh prices.

**Stock Analysis**
- Pick a ticker from the list, or type any ticker Yahoo Finance supports.
- The period defaults to **6 months**, as the assignment requires. Other periods, including year to date, are available.

**Portfolio Dashboard**
- Choose 2 to 10 holdings. The default is 5, as the assignment requires.
- Enter a weight for each holding. The weights must add up to 100%. **Equal weights** splits them evenly.
- Choose a benchmark ETF. The default is SPY.
- Set the risk-free rate. The default is 4.25%.
- The period defaults to **1 year**, as the assignment requires. Other periods, including year to date, are available.

Every chart has a **Chart | Table** switch, and the main tables can be downloaded as CSV files.

---

## What the app calculates

### Part 1: Individual Stock Analysis

| Measure | Method | Rule used |
|---|---|---|
| Current price | Latest daily closing price | |
| 20-day and 50-day moving averages | Average of the last 20 and 50 closes | **Strong Uptrend:** Price > 20-day MA > 50-day MA<br>**Strong Downtrend:** Price < 20-day MA < 50-day MA<br>**Mixed Trend:** otherwise |
| 14-day RSI | 100 − 100 / (1 + average gain / average loss) over 14 days | **Overbought:** RSI > 70<br>**Oversold:** RSI < 30<br>**Neutral:** otherwise |
| 20-day annualized volatility | Standard deviation of the last 20 daily returns × √252 | **High:** > 40%<br>**Medium:** > 25%<br>**Low:** otherwise |

**Trading recommendation**
- **Buy:** Strong Uptrend and RSI is not Overbought.
- **Sell:** Strong Downtrend and RSI is not Oversold.
- **Hold:** all other cases.
- Risk control: if volatility is High, a Buy is lowered to a Hold.

The app shows the reason for each recommendation.

### Part 2: Portfolio Performance

| Measure | Formula |
|---|---|
| Daily return | Today's close ÷ yesterday's close − 1 |
| Portfolio daily return | Sum of (weight × stock daily return), rebalanced daily |
| Total return | (1 + r₁)(1 + r₂)…(1 + rₙ) − 1 |
| Outperformance | Portfolio total return − benchmark total return, in percentage points |
| Annualized return | Average daily return × 252 |
| Annualized volatility | Standard deviation of daily returns × √252 |
| Sharpe ratio | (Annualized return − risk-free rate) ÷ annualized volatility |

The dashboard covers:
- Daily and total returns for each stock, the portfolio and the benchmark.
- A side-by-side benchmark comparison.
- Growth of $1 over time.
- A written interpretation that answers whether the portfolio outperformed, whether it was more or less risky, and whether it was efficient by the Sharpe ratio.

---

## Files in this repository

| File | Purpose |
|---|---|
| `app.py` | The complete Streamlit app, with commented code |
| `FIN330_Final_Project.ipynb` | Supporting Google Colab notebook: the same analysis step by step, with charts and the written interpretation |
| `requirements.txt` | Python packages needed to run the app |
| `.streamlit/config.toml` | App color theme |
| `README.md` | This file |

## Notes and assumptions

- Data comes from Yahoo Finance and uses split- and dividend-adjusted closing prices.
- There are 252 trading days in a year.
- The default risk-free rate of 4.25% reflects the Federal Reserve's most recent interest rate update (December 2026). It can be changed in the sidebar.
- This project is for educational purposes only. It is not investment advice.
