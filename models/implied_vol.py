import numpy as np
from scipy.stats import norm
from .black_scholes import black_scholes


def implied_vol(
    market_price: float,
    S: float,
    K: float,
    T: float,
    r: float,
    option_type: str = "call",
    tol: float = 1e-6,
    max_iter: int = 200,
) -> float:
    """
    Recover implied volatility from a market price via Newton-Raphson,
    falling back to bisection if Newton diverges.

    Returns NaN if the price is outside no-arbitrage bounds.
    """
    if T <= 0:
        return float("nan")

    # No-arbitrage bounds
    disc = np.exp(-r * T)
    lower = max(S - K * disc, 0) if option_type == "call" else max(K * disc - S, 0)
    upper = S if option_type == "call" else K * disc

    if market_price <= lower + 1e-8 or market_price >= upper - 1e-8:
        return float("nan")

    sigma = 0.3  # initial guess

    for _ in range(max_iter):
        price = black_scholes(S, K, T, r, sigma, option_type)
        d1 = (np.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
        vega = S * norm.pdf(d1) * np.sqrt(T)

        diff = market_price - price
        if abs(diff) < tol:
            return float(sigma)
        if abs(vega) < 1e-12:
            break

        sigma += diff / vega
        sigma = np.clip(sigma, 1e-5, 10.0)

    # Bisection fallback — guaranteed to converge
    lo, hi = 1e-5, 5.0
    for _ in range(100):
        mid = (lo + hi) / 2.0
        diff = black_scholes(S, K, T, r, mid, option_type) - market_price
        if abs(diff) < tol:
            return float(mid)
        if diff < 0:
            lo = mid
        else:
            hi = mid

    return float((lo + hi) / 2.0)
