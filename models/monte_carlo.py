import numpy as np


def monte_carlo(
    S: float,
    K: float,
    T: float,
    r: float,
    sigma: float,
    option_type: str = "call",
    n_sims: int = 100_000,
    seed: int | None = None,
) -> tuple[float, float]:
    """
    Price a European option via Monte Carlo simulation of GBM terminal prices.
    Uses antithetic variates for variance reduction.

    Returns (price, standard_error).
    """
    if T <= 0:
        intrinsic = max(S - K, 0.0) if option_type == "call" else max(K - S, 0.0)
        return intrinsic, 0.0

    rng = np.random.default_rng(seed)
    half = n_sims // 2
    Z = rng.standard_normal(half)
    Z_full = np.concatenate([Z, -Z])           # antithetic pairs

    ST = S * np.exp((r - 0.5 * sigma ** 2) * T + sigma * np.sqrt(T) * Z_full)

    if option_type == "call":
        payoffs = np.maximum(ST - K, 0.0)
    elif option_type == "put":
        payoffs = np.maximum(K - ST, 0.0)
    else:
        raise ValueError("option_type must be 'call' or 'put'")

    discounted = np.exp(-r * T) * payoffs
    price = discounted.mean()
    std_err = discounted.std(ddof=1) / np.sqrt(len(discounted))

    return float(price), float(std_err)
