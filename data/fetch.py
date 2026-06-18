from __future__ import annotations

import numpy as np
import pandas as pd
import yfinance as yf
from datetime import datetime, timedelta


def get_available_expiries(ticker: str) -> list[str]:
    """Return all available option expiry dates for a ticker."""
    return list(yf.Ticker(ticker).options)


def get_options_chain(
    ticker: str, expiry: str | None = None
) -> tuple[pd.DataFrame, pd.DataFrame, float, float, str]:
    """
    Fetch a full options chain and return cleaned calls and puts DataFrames.

    Returns: (calls, puts, spot_price, risk_free_rate, expiry_used)

    Each DataFrame has columns:
        strike, bid, ask, lastPrice, midPrice, impliedVolatility,
        volume, openInterest, T, spot, r
    """
    tkr = yf.Ticker(ticker)

    hist = tkr.history(period="2d")
    if hist.empty:
        raise ValueError(f"No price data found for '{ticker}'")
    spot = float(hist["Close"].iloc[-1])

    expiries = tkr.options
    if not expiries:
        raise ValueError(f"No options data available for '{ticker}'")

    if expiry is None:
        expiry = expiries[0]
    elif expiry not in expiries:
        raise ValueError(f"Expiry '{expiry}' not listed. Available: {list(expiries)}")

    chain = tkr.option_chain(expiry)
    r = _risk_free_rate()
    T = _time_to_expiry(expiry)

    calls = _clean(chain.calls, spot, T, r)
    puts = _clean(chain.puts, spot, T, r)

    return calls, puts, spot, r, expiry


def get_historical_vol(ticker: str, window: int = 30) -> float:
    """Annualised volatility estimated from the last `window` daily log returns."""
    closes = yf.Ticker(ticker).history(period="1y")["Close"]
    log_ret = np.log(closes / closes.shift(1)).dropna()
    return float(log_ret.rolling(window).std().iloc[-1] * np.sqrt(252))


def _clean(df: pd.DataFrame, spot: float, T: float, r: float) -> pd.DataFrame:
    df = df[
        ["strike", "bid", "ask", "lastPrice", "impliedVolatility", "volume", "openInterest"]
    ].copy()

    df["midPrice"] = ((df["bid"] + df["ask"]) / 2).where(
        (df["bid"] > 0) & (df["ask"] > 0), df["lastPrice"]
    )
    df["T"] = T
    df["spot"] = spot
    df["r"] = r

    # Keep strikes between 70% and 130% of spot with some trading activity
    in_range = (df["strike"] >= 0.7 * spot) & (df["strike"] <= 1.3 * spot)
    liquid = (df["volume"].fillna(0) > 0) | (df["openInterest"].fillna(0) > 0)
    df = df[in_range & liquid].dropna(subset=["midPrice"]).reset_index(drop=True)

    return df


def _time_to_expiry(expiry: str) -> float:
    # Options expire at market close (~4 pm ET), not midnight — avoid T=0 on expiry day
    expiry_close = datetime.strptime(expiry, "%Y-%m-%d") + timedelta(hours=16)
    seconds = (expiry_close - datetime.now()).total_seconds()
    return max(seconds / (365.25 * 24 * 3600), 0.0)


def _risk_free_rate() -> float:
    """3-month T-bill rate from yfinance, falling back to 5%."""
    try:
        rate = yf.Ticker("^IRX").history(period="5d")["Close"].dropna().iloc[-1]
        return float(rate) / 100
    except Exception:
        return 0.05
