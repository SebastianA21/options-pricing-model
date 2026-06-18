from __future__ import annotations

import numpy as np
import pandas as pd

from models.black_scholes import black_scholes, greeks
from models.monte_carlo import monte_carlo
from models.implied_vol import implied_vol


def build_comparison(
    chain: pd.DataFrame,
    option_type: str,
    hist_vol: float,
    n_sims: int = 10_000,
) -> pd.DataFrame:
    """
    For each contract in the chain, compute BS price, MC price, and implied vol,
    all using historical volatility as the model input.

    The gap between hist_vol and implied_vol for each strike is the vol risk premium
    / skew — the economically interesting part.
    """
    rows = []
    for _, row in chain.iterrows():
        S, K, T, r = row["spot"], row["strike"], row["T"], row["r"]
        mkt = row["midPrice"]

        bs = black_scholes(S, K, T, r, hist_vol, option_type)
        mc, mc_se = monte_carlo(S, K, T, r, hist_vol, option_type, n_sims=n_sims)
        iv = implied_vol(mkt, S, K, T, r, option_type)
        g = greeks(S, K, T, r, hist_vol, option_type)

        rows.append(
            {
                "strike": K,
                "moneyness": round(K / S, 4),
                "T_years": round(T, 4),
                "market_price": round(mkt, 4),
                "bs_price": round(bs, 4),
                "mc_price": round(mc, 4),
                "mc_std_err": round(mc_se, 4),
                "implied_vol_pct": round(iv * 100, 2) if not np.isnan(iv) else np.nan,
                "hist_vol_pct": round(hist_vol * 100, 2),
                "vol_premium_pct": round((iv - hist_vol) * 100, 2) if not np.isnan(iv) else np.nan,
                "bs_error": round(bs - mkt, 4),
                "mc_error": round(mc - mkt, 4),
                "delta": round(g["delta"], 4),
                "gamma": round(g["gamma"], 6),
                "vega": round(g["vega"], 4),
                "theta": round(g["theta"], 4),
            }
        )

    return pd.DataFrame(rows)


def vol_smile(chain: pd.DataFrame, option_type: str) -> pd.DataFrame:
    """Build the volatility smile: implied vol (%) vs strike and moneyness."""
    rows = []
    for _, row in chain.iterrows():
        S, K, T, r = row["spot"], row["strike"], row["T"], row["r"]
        iv = implied_vol(row["midPrice"], S, K, T, r, option_type)
        rows.append(
            {
                "strike": K,
                "moneyness": K / S,
                "implied_vol_pct": iv * 100 if not np.isnan(iv) else np.nan,
            }
        )
    return pd.DataFrame(rows).dropna(subset=["implied_vol_pct"]).reset_index(drop=True)


def summary_stats(df: pd.DataFrame) -> dict:
    valid = df.dropna(subset=["bs_error", "mc_error"])
    return {
        "n": len(valid),
        "bs_mae": round(valid["bs_error"].abs().mean(), 4),
        "mc_mae": round(valid["mc_error"].abs().mean(), 4),
        "bs_rmse": round(float(np.sqrt((valid["bs_error"] ** 2).mean())), 4),
        "mc_rmse": round(float(np.sqrt((valid["mc_error"] ** 2).mean())), 4),
        "bs_bias": round(valid["bs_error"].mean(), 4),
        "mc_bias": round(valid["mc_error"].mean(), 4),
    }
