import numpy as np
from scipy.stats import norm


def black_scholes(S: float, K: float, T: float, r: float, sigma: float, option_type: str = "call") -> float:
    """
    Price a European option using the closed-form Black-Scholes formula.

    S: current stock price
    K: strike price
    T: time to expiration in years
    r: risk-free rate (annual, decimal)
    sigma: volatility (annual, decimal)
    option_type: "call" or "put"
    """
    if T <= 0:
        return max(S - K, 0.0) if option_type == "call" else max(K - S, 0.0)

    d1 = (np.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)

    if option_type == "call":
        return S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
    elif option_type == "put":
        return K * np.exp(-r * T) * norm.cdf(-d2) - S * norm.cdf(-d1)
    else:
        raise ValueError("option_type must be 'call' or 'put'")


def greeks(S: float, K: float, T: float, r: float, sigma: float, option_type: str = "call") -> dict:
    """Return a dict of first-order Black-Scholes Greeks."""
    nan = float("nan")
    if T <= 0 or sigma <= 0:
        return {"delta": nan, "gamma": nan, "vega": nan, "theta": nan, "rho": nan}

    d1 = (np.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    phi = norm.pdf(d1)

    gamma = phi / (S * sigma * np.sqrt(T))
    vega = S * phi * np.sqrt(T) / 100          # per 1% move in vol

    if option_type == "call":
        delta = norm.cdf(d1)
        theta = (
            -S * phi * sigma / (2 * np.sqrt(T))
            - r * K * np.exp(-r * T) * norm.cdf(d2)
        ) / 365
        rho = K * T * np.exp(-r * T) * norm.cdf(d2) / 100
    else:
        delta = norm.cdf(d1) - 1
        theta = (
            -S * phi * sigma / (2 * np.sqrt(T))
            + r * K * np.exp(-r * T) * norm.cdf(-d2)
        ) / 365
        rho = -K * T * np.exp(-r * T) * norm.cdf(-d2) / 100

    return {"delta": delta, "gamma": gamma, "vega": vega, "theta": theta, "rho": rho}
