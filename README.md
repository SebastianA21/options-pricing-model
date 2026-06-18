# Options Pricing Model

A from-scratch implementation of two canonical options pricing models — Black-Scholes and Monte Carlo — benchmarked in real time against live market data from yfinance. The project covers the full stack: mathematical derivation → Python implementation → data pipeline → interactive dashboard.

---

## Table of Contents

1. [Overview](#overview)
2. [Quick Start](#quick-start)
3. [Project Structure](#project-structure)
4. [The Models](#the-models)
   - [Black-Scholes](#black-scholes)
   - [Monte Carlo Simulation](#monte-carlo-simulation)
   - [Implied Volatility](#implied-volatility)
5. [Data Pipeline](#data-pipeline)
6. [Analysis: Model vs Market](#analysis-model-vs-market)
7. [The Volatility Smile](#the-volatility-smile)
8. [The Greeks](#the-greeks)
9. [Dashboard](#dashboard)
10. [Design Decisions](#design-decisions)
11. [Limitations and Extensions](#limitations-and-extensions)

---

## Overview

An option is a financial contract giving the buyer the right — but not the obligation — to buy (call) or sell (put) an underlying asset at a fixed price (the strike) before or on a given date (the expiry). Pricing these contracts correctly is one of the central problems in quantitative finance.

This project implements two fundamentally different approaches to solving that problem and measures how well each holds up against prices that real options markets produce. The comparison is instructive because the two models share the same assumptions but arrive at the same answer via completely different routes — one analytical, one computational — and their shared gap from market prices reveals something economically meaningful about how markets price risk.

---

## Quick Start

```bash
pip install -r requirements.txt

# Interactive dashboard
streamlit run dashboard/app.py

# Jupyter walkthrough
jupyter notebook examples/demo.ipynb
```

---

## Project Structure

```
options-pricing-model/
├── models/
│   ├── black_scholes.py    # Closed-form pricing formula + Greeks
│   ├── monte_carlo.py      # GBM path simulation with antithetic variates
│   └── implied_vol.py      # Newton-Raphson IV recovery with bisection fallback
├── data/
│   └── fetch.py            # yfinance wrapper: chains, spot, hist vol, risk-free rate
├── analysis/
│   └── compare.py          # Model vs market comparison, vol smile, error metrics
├── dashboard/
│   └── app.py              # Streamlit UI
├── examples/
│   └── demo.ipynb          # Step-by-step Jupyter notebook
├── .streamlit/
│   └── config.toml         # Dark theme configuration
└── requirements.txt
```

---

## The Models

### Black-Scholes

Black-Scholes (1973) is a closed-form solution for the fair price of a European option. It rests on five assumptions:

1. The stock price follows **Geometric Brownian Motion** — continuous trading, log-normally distributed returns.
2. Volatility σ is **constant** over the life of the option.
3. Markets are **frictionless** — no taxes, transaction costs, or restrictions on short selling.
4. The **risk-free rate** r is constant and known.
5. The option is **European** — it can only be exercised at expiry, not before.

Under these assumptions, the no-arbitrage price of a European call is:

```
C = S·N(d₁) − K·e^(−rT)·N(d₂)

        ln(S/K) + (r + σ²/2)·T
d₁ = ─────────────────────────────
              σ·√T

d₂ = d₁ − σ·√T
```

And a put via put-call parity:

```
P = K·e^(−rT)·N(−d₂) − S·N(−d₁)
```

Where:
- `S` — current stock price
- `K` — strike price
- `T` — time to expiry in years
- `r` — continuously compounded risk-free rate
- `σ` — annualised volatility of the underlying
- `N(·)` — cumulative standard normal distribution

The formula is implemented from scratch in [`models/black_scholes.py`](models/black_scholes.py) using `scipy.stats.norm` for the normal CDF. Put-call parity holds exactly (verified in the notebook).

**What d₁ and d₂ represent intuitively:**
- `N(d₂)` is the risk-neutral probability that the call expires in-the-money.
- `N(d₁)` is the delta — the sensitivity of the option price to the stock price.
- The term `K·e^(−rT)·N(d₂)` is the present value of paying the strike, weighted by the probability you'll want to.

### Monte Carlo Simulation

Monte Carlo prices an option by simulating many possible futures for the stock price and averaging the resulting payoffs. No closed-form solution is needed — only the ability to simulate the process and discount payoffs.

Under the risk-neutral measure, the stock follows GBM with drift equal to the risk-free rate:

```
dS = r·S·dt + σ·S·dW
```

For a European option we only need the terminal price at expiry T, not the full path. The exact solution to the GBM SDE gives:

```
S(T) = S(0) · exp[(r − σ²/2)·T + σ·√T·Z],    Z ~ N(0,1)
```

The simulation then proceeds:

1. Draw N standard normal random variables Z₁, Z₂, ..., Zₙ
2. Compute N terminal stock prices S(T)ᵢ
3. Compute the payoff for each: `max(S(T)ᵢ − K, 0)` for a call
4. Discount the average payoff back to today: `e^(−rT) · mean(payoffs)`

**Variance reduction — antithetic variates:**
For every Z drawn, we also use −Z. Since N(0,1) is symmetric, −Z is also a valid draw from the same distribution. The two payoffs are negatively correlated — when one is high the other tends to be low — so averaging them reduces variance by ~50% with no additional computation. This roughly doubles the accuracy for a given number of paths.

The implementation is in [`models/monte_carlo.py`](models/monte_carlo.py). At 100,000 paths the price converges to within ~$0.01 of Black-Scholes for typical at-the-money contracts, confirming both implementations are correct.

**Why both models converge:** Monte Carlo and Black-Scholes price under the same risk-neutral GBM assumptions. As the number of MC paths approaches infinity, the law of large numbers guarantees MC → BS. The residual difference at finite path counts is purely sampling noise, quantified by the standard error returned alongside the price.

### Implied Volatility

Black-Scholes takes volatility as an input and produces a price. Implied volatility (IV) reverses this: given a market price, what volatility must you plug into BS to reproduce it?

There is no closed-form inverse — IV must be solved numerically. This project uses **Newton-Raphson** with a **bisection fallback**:

**Newton-Raphson:**
Starting from an initial guess σ₀ = 0.3, iteratively refine:

```
σₙ₊₁ = σₙ + (market_price − BS(σₙ)) / vega(σₙ)
```

Vega — the sensitivity of the option price to volatility — is analytic under BS:

```
vega = S · φ(d₁) · √T
```

where φ is the standard normal PDF. Because vega is smooth and well-defined, Newton-Raphson converges in 5–15 iterations for liquid near-the-money options.

**Bisection fallback:** For deep out-of-the-money options, vega approaches zero and Newton-Raphson can diverge. In that case, bisection is guaranteed to converge at the cost of more iterations. Both methods are implemented in [`models/implied_vol.py`](models/implied_vol.py).

**No-arbitrage bounds check:** Before attempting any root-finding, the code verifies the market price lies within the no-arbitrage bounds (intrinsic value as lower bound, spot price as upper bound for calls). Prices outside these bounds produce NaN — they imply either a data quality issue or a genuine arbitrage opportunity.

---

## Data Pipeline

All market data is fetched via `yfinance` in [`data/fetch.py`](data/fetch.py) with no API key required.

**Options chain:** `yf.Ticker(ticker).option_chain(expiry)` returns a DataFrame of all listed contracts. Each row contains: strike, bid, ask, last price, yfinance's implied volatility estimate, volume, and open interest. The mid-price `(bid + ask) / 2` is used as the market price where both quotes are valid.

**Filtering:** Only contracts within ±30% of the spot price with non-zero volume or open interest are kept. Deep OTM and deep ITM strikes are illiquid and produce unreliable implied volatility estimates.

**Risk-free rate:** Fetched from the 3-month T-bill rate (`^IRX` on yfinance). Defaults to 5% if the fetch fails.

**Historical volatility:** Computed as the annualised standard deviation of 30-day rolling daily log returns:

```
σ_hist = std(ln(Sₜ / Sₜ₋₁)) · √252
```

This is used as the model input for both BS and MC, intentionally different from the market's implied vol. That difference is the point of the comparison.

**Time to expiry:** Options expire at approximately 4:00 pm ET on the expiry date, not at midnight. The time calculation uses that close time to avoid T = 0 on same-day expiries, which would collapse all time value to zero and make implied vol calculations impossible.

---

## Analysis: Model vs Market

[`analysis/compare.py`](analysis/compare.py) runs both models with historical vol as the σ input and computes:

| Column | Meaning |
|---|---|
| `market_price` | Mid-price from the live options chain |
| `bs_price` | Black-Scholes price using 30-day hist vol |
| `mc_price` | Monte Carlo price using 30-day hist vol |
| `implied_vol_pct` | The vol the market is actually pricing in (recovered via IV solver) |
| `hist_vol_pct` | The 30-day realised vol used as model input |
| `vol_premium_pct` | `implied_vol − hist_vol` — the variance risk premium |
| `bs_error` | `bs_price − market_price` |
| `mc_error` | `mc_price − market_price` |

**Why the errors exist:** The models use historical vol; the market prices implied vol. When implied vol > historical vol (the typical case for equity options), both models will underprice relative to the market. The magnitude of this systematic bias equals, roughly, the variance risk premium — the extra return option sellers extract for bearing volatility exposure.

This design is intentional: it separates what the models can do (price correctly given a vol input) from what the market is doing (pricing in a vol risk premium the models don't know about).

**Error metrics** — MAE, RMSE, and signed bias are computed for both models. BS and MC should produce nearly identical errors at ≥10k paths; the residual difference is MC sampling noise.

---

## The Volatility Smile

Under Black-Scholes, implied volatility should be constant across all strikes — the model has only one σ parameter. In real markets it isn't. Plotting market-implied vol against strike (or moneyness K/S) reveals a characteristic shape.

**For equity options — the skew:** OTM puts consistently trade at higher implied vol than OTM calls at the same distance from the money. This reflects two things:

1. **Crash risk (negative skewness):** Stocks can fall sharply in a short time (crashes, news events). OTM puts protect against this and command a premium.
2. **Leverage effect:** As a stock falls, its volatility tends to rise (equity acts as a call on firm assets; falling stock → rising leverage → rising vol). This correlation is negative, so down-moves are more volatile than up-moves.

**Smile vs smirk:** A symmetric "smile" (both wings elevated) implies fat tails in both directions. A one-sided "smirk" (put wing only elevated, as is typical for equities) implies the market is pricing in left-tail risk specifically.

**Term structure:** Implied vol typically decreases with time to expiry for most underlyings, because short-term options are more sensitive to near-term event risk (earnings, Fed meetings) while longer-dated vol reverts toward a long-run average.

**What it means for the models:** The smile is proof that constant-σ Black-Scholes is misspecified. Every strike implies a different volatility, which a single-parameter model cannot simultaneously fit. Production pricing desks use the smile as an input — interpolating an implied vol surface and pricing each contract against it — rather than pricing off a single historical vol. Extensions like **Heston** (stochastic vol), **SABR**, and **Dupire local vol** are all attempts to build a model whose implied vol surface naturally replicates the observed smile.

---

## The Greeks

The Greeks measure sensitivities of option prices to their inputs. They are implemented analytically in [`models/black_scholes.py`](models/black_scholes.py) for all five first-order sensitivities.

| Greek | Formula | Interpretation |
|---|---|---|
| **Delta (Δ)** | `∂C/∂S = N(d₁)` | Dollar change in option price per $1 move in the stock. Ranges 0→1 for calls, −1→0 for puts. ATM ≈ 0.5. |
| **Gamma (Γ)** | `∂Δ/∂S = φ(d₁) / (S·σ·√T)` | Rate of change of delta. Highest for ATM options near expiry — these options are most sensitive to the stock moving through the strike. |
| **Vega (ν)** | `∂C/∂σ · (1/100) = S·φ(d₁)·√T / 100` | Dollar change per 1% increase in volatility. Peaks at ATM and decays toward zero for deep ITM/OTM contracts. Reported per 1% vol move. |
| **Theta (Θ)** | `∂C/∂t / 365` | Time decay per calendar day. Negative for long options — you lose money each day as expiry approaches, all else equal. Accelerates near expiry. |
| **Rho (ρ)** | `∂C/∂r · (1/100) = K·T·e^(−rT)·N(d₂) / 100` | Sensitivity to the risk-free rate per 1% move. Less important than the other Greeks for short-dated options. |

**Delta as a probability:** Under risk-neutral measure, `N(d₂)` is the probability of expiring in-the-money. Delta `N(d₁)` is close to but not exactly this probability — the difference is an adjustment for the fact that the payoff is in a risky asset, not cash. Traders often use delta loosely as a probability proxy.

**Delta hedging:** A market maker who sells a call with delta 0.6 can hedge instantaneously by buying 0.6 shares. The resulting portfolio is delta-neutral — insensitive to small moves in the stock. But gamma means delta changes as the stock moves, requiring continuous rebalancing (the cost of which is related to realized vol, creating the link between options and volatility trading).

---

## Dashboard

```bash
streamlit run dashboard/app.py
```

The dashboard is built in Streamlit with custom CSS for the dark theme. Features:

**Sidebar:**
- Searchable ticker selector — type a symbol (AAPL) or company name (nvidia, goldman) and the dropdown filters live. 90 tickers pre-loaded.
- Option type toggle (call / put)
- Expiry date selector — populated from the live options chain for the selected ticker
- Monte Carlo path count selector (1k → 100k)
- Model error summary (MAE, RMSE, contract count) updates after each run

**Volatility Smile tab:**
- Implied vol curve across moneyness (K/S) with the historical vol as a reference line
- Insight card interpreting the skew magnitude and variance risk premium

**Price Comparison tab:**
- Market price vs BS vs MC across strikes, with MC ±1 standard error confidence band
- Pricing error bar chart (model − market) showing the systematic bias direction and magnitude

**Greeks tab:**
- Delta and vega profiles across strikes with a spot price marker
- ATM Greeks summary cards

**Options Chain tab:**
- Full sortable table with market price, BS, MC, IV%, hist vol%, IV−HV spread (heat-mapped), and all Greeks

---

## Design Decisions

**Historical vol as model input, not implied vol:**
Using the market's own implied vol as input would make BS reproduce the market price by construction — a circular comparison that tells you nothing. Using historical vol deliberately introduces a gap, and that gap is the variance risk premium — the central economic signal the project is designed to measure.

**Antithetic variates in Monte Carlo:**
Pairing each normal draw Z with its mirror −Z introduces negative correlation between pairs of payoffs. For a standard GBM payoff, this approximately halves the simulation variance (variance reduction factor ≈ (1 + ρ)/2, where ρ ≈ −1). The result is that 10k antithetic paths gives roughly the same accuracy as 20k independent paths.

**Newton-Raphson + bisection for implied vol:**
Newton-Raphson converges quadratically near the root and requires only a few iterations for liquid contracts. The fallback to bisection handles edge cases where vega is near zero (deep OTM options near expiry) — bisection is slower (linear convergence) but guaranteed. No iterative IV solver will succeed when the market price violates no-arbitrage bounds, so those cases are filtered first.

**4 pm expiry time:**
Options on US equities expire at market close (approximately 4:00 pm ET) on the expiry date, not at midnight. Computing time-to-expiry against midnight would give T = 0 for same-day options when the market is still open, collapsing all time value and making IV calculations fail. The fetch layer uses 4 pm as the target to preserve intraday time value.

**Mid-price as market price:**
Using the bid-ask midpoint rather than the last trade price is standard practice. Last trade prices can be stale, especially for low-volume OTM contracts. Where both bid and ask are zero (i.e., no market), the last trade is used as a fallback.

---

## Limitations and Extensions

**Current limitations:**
- **European options only.** American options (which allow early exercise) cannot be priced by BS in closed form. They require numerical methods — binomial trees or finite difference PDE solvers.
- **Constant volatility.** The vol smile is evidence that constant-σ BS is misspecified. The model is a baseline, not a production pricer.
- **No dividends.** The implementation assumes a non-dividend-paying stock. For dividend-paying stocks, either a continuous dividend yield (Black-Scholes-Merton) or discrete dividend adjustment is needed.
- **Data latency.** yfinance is not a real-time feed. Quotes may be delayed; mid-prices may not be tradeable.

**Natural extensions:**
- **Heston model** — models volatility as a mean-reverting stochastic process (CIR dynamics), which naturally produces a vol smile without requiring a different σ per strike.
- **Local volatility (Dupire)** — extracts a deterministic volatility surface σ(S, t) from the observed smile so that the model exactly replicates all market prices simultaneously.
- **American options** — least-squares Monte Carlo (Longstaff-Schwartz) or binomial tree pricing.
- **Exotic options** — Monte Carlo generalises naturally to path-dependent payoffs (Asian, barrier, lookback) that have no closed-form solution.
- **Calibration** — fitting model parameters (e.g., Heston κ, θ, ξ, ρ) by minimising the sum of squared errors between model and market prices across the entire options chain.
