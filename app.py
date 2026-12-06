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
    page_icon="📈",
    layout="wide",
)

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


def line_chart(data: pd.DataFrame, y_title: str, y_format: str, colors: list):
    """Clean line chart with hover tooltips. Each column of 'data' becomes one line."""
    long = (
        data.reset_index(names="Date")
        .melt("Date", var_name="Series", value_name="Value")
        .dropna()
    )
    return (
        alt.Chart(long)
        .mark_line(strokeWidth=2)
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
        .properties(height=320)
    )


def get_closes(tickers: list, period: str):
    """Return (prices, failed). 'failed' lists tickers with no usable data."""
    closes = download_closes(tuple(tickers), period)
    failed = [
        t for t in tickers
        if t not in closes.columns or closes[t].dropna().empty
    ]
    return closes, failed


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


def stock_tab(ticker: str):
    st.subheader(f"Stock analysis: {ticker}")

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

    # Key numbers
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Current price", f"${current:,.2f}")
    c2.metric("20-day moving average", f"${ma20_now:,.2f}")
    c3.metric("50-day moving average", f"${ma50_now:,.2f}")
    c4.caption("Trend")
    c4.markdown(f"#### {trend}")  # plain text so long labels are not cut off

    # Price chart with both moving averages
    st.markdown(f"#### {ticker}: 6-month price with moving averages")
    chart_data = pd.DataFrame({"Close": price, "20-day MA": ma20, "50-day MA": ma50})
    st.altair_chart(line_chart(chart_data, "Price ($)", "$,.2f",
                               ["#1f4e79", "#f0a202", "#2e8b57"]))

    # Momentum and risk
    r1, r2 = st.columns(2)
    r1.metric("RSI (14-day)", f"{rsi_now:.1f}")
    r1.caption(f"Signal: **{rsi_result}**")
    r2.metric("Volatility (20-day, annualized)", f"{vol_now:.1%}")
    r2.caption(f"Risk level: **{vol_result}**")

    # Recommendation
    st.markdown("### Trading recommendation")
    st.markdown(
        f"**{call}**. The signals point to {call.lower()} because {reason}."
    )
    st.markdown(
        f"{ticker} is in a **{trend.lower()}**. Its RSI of {rsi_now:.1f} is "
        f"**{rsi_result.lower()}**, and its volatility of {vol_now:.1%} is "
        f"**{vol_result.lower()} risk**."
    )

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
    st.subheader("Portfolio performance vs. benchmark")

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

    # Headline numbers
    c1, c2, c3 = st.columns(3)
    c1.metric("Portfolio total return", f"{port['Total return']:.2%}")
    c2.metric(f"{benchmark} total return", f"{bench['Total return']:.2%}")
    c3.metric("Portfolio minus benchmark", f"{relative:+.2%}")

    st.markdown("#### Results table")
    styled = table.rename_axis("Holding").reset_index().style.format({
        "Total return": "{:.2%}",
        "Annualized return": "{:.2%}",
        "Annualized volatility": "{:.2%}",
        "Sharpe ratio": "{:.2f}",
    })
    st.dataframe(styled, hide_index=True)

    # Charts
    left, right = st.columns(2)
    with left:
        st.markdown("#### Growth of $1 invested")
        growth = pd.DataFrame({
            "Portfolio": (1 + port_returns).cumprod(),
            bench_label: (1 + bench_returns).cumprod(),
        })
        st.altair_chart(line_chart(growth, "Value of $1", "$.2f", ["#1f4e79", "#e07b39"]))
    with right:
        st.markdown("#### Total return by holding")
        bar_data = table["Total return"].rename_axis("Holding").reset_index()
        bar_data["Type"] = ["Stock"] * len(tickers) + ["Portfolio", "Benchmark"]
        bars = (
            alt.Chart(bar_data)
            .mark_bar()
            .encode(
                x=alt.X("Holding:N", sort=list(bar_data["Holding"]), title=None,
                        axis=alt.Axis(labelAngle=-35, labelOverlap=False, labelLimit=200)),
                y=alt.Y("Total return:Q", title="Total return", axis=alt.Axis(format="%")),
                color=alt.Color("Type:N",
                                scale=alt.Scale(domain=["Stock", "Portfolio", "Benchmark"],
                                                range=["#9db4cc", "#1f4e79", "#e07b39"]),
                                legend=alt.Legend(orient="top", title=None)),
                tooltip=["Holding", alt.Tooltip("Total return:Q", format=".2%")],
            )
            .properties(height=320)
        )
        st.altair_chart(bars)

    # Step 6-7: interpretation
    beat = relative > 0
    more_risky = port["Annualized volatility"] > bench["Annualized volatility"]
    more_efficient = port["Sharpe ratio"] > bench["Sharpe ratio"]

    st.markdown("#### Interpretation")
    st.markdown(
        f"- **Return:** The portfolio {'beat' if beat else 'trailed'} {benchmark} by "
        f"{abs(relative):.2%} over the year "
        f"({port['Total return']:.2%} vs. {bench['Total return']:.2%})."
    )
    st.markdown(
        f"- **Risk:** The portfolio was {'more' if more_risky else 'less'} volatile than {benchmark} "
        f"({port['Annualized volatility']:.2%} vs. {bench['Annualized volatility']:.2%})."
    )
    st.markdown(
        f"- **Risk-adjusted return:** The Sharpe ratio was {port['Sharpe ratio']:.2f} for the portfolio "
        f"and {bench['Sharpe ratio']:.2f} for {benchmark}, so the portfolio was "
        f"{'more' if more_efficient else 'less'} efficient per unit of risk."
    )
    if beat and more_efficient:
        st.success("Overall: the portfolio performed well relative to the market.")
    elif beat or more_efficient:
        st.info("Overall: mixed result. The portfolio did well on one measure but not both.")
    else:
        st.warning("Overall: the portfolio did not perform well relative to the market.")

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


st.title("Stock Trend Analysis & Portfolio Performance Dashboard")
st.caption("Data from Yahoo Finance (yfinance). Built for class use. Not investment advice.")

default_portfolio = [("AAPL", 0.20), ("MSFT", 0.20), ("JPM", 0.20), ("JNJ", 0.20), ("XOM", 0.20)]

with st.sidebar:
    st.header("Inputs")
    stock_ticker = clean_ticker(st.text_input("Stock ticker (Part 1)", "AAPL"))
    benchmark = clean_ticker(st.text_input("Benchmark ticker", "SPY"))

    st.subheader("Portfolio (Part 2)")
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

tab1, tab2 = st.tabs(["Part 1: Stock Analysis", "Part 2: Portfolio Dashboard"])

with tab1:
    if not stock_ticker:
        st.error("Enter a stock ticker in the sidebar.")
    else:
        stock_tab(stock_ticker)

with tab2:
    portfolio_tab(tickers, weights, benchmark, risk_free, total_weight)
