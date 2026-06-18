"""Streamlit dashboard — Options Pricing Model."""

from __future__ import annotations

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from datetime import datetime

import streamlit as st
import plotly.graph_objects as go
import pandas as pd

from streamlit_searchbox import st_searchbox

from data.fetch import get_available_expiries, get_options_chain, get_historical_vol
from analysis.compare import build_comparison, vol_smile, summary_stats

# ── tokens ────────────────────────────────────────────────────────────────────

C_INDIGO = "#7c83f5"
C_GREEN  = "#10b981"
C_AMBER  = "#f59e0b"
C_RED    = "#ef4444"
C_SLATE  = "#475569"
C_CARD   = "#0d1320"
C_BORDER = "rgba(255,255,255,0.06)"

# ── searchable ticker list ─────────────────────────────────────────────────────
# Options are shown as "AAPL — Apple Inc." so the user can search by symbol OR name.

_TICKERS: dict[str, str] = {
    # ── mega-cap tech ──
    "AAPL":  "Apple Inc.",
    "MSFT":  "Microsoft Corp.",
    "NVDA":  "NVIDIA Corp.",
    "GOOGL": "Alphabet Inc. (A)",
    "GOOG":  "Alphabet Inc. (C)",
    "AMZN":  "Amazon.com Inc.",
    "META":  "Meta Platforms Inc.",
    "TSLA":  "Tesla Inc.",
    "AVGO":  "Broadcom Inc.",
    "ORCL":  "Oracle Corp.",
    "CRM":   "Salesforce Inc.",
    "ADBE":  "Adobe Inc.",
    "AMD":   "Advanced Micro Devices",
    "INTC":  "Intel Corp.",
    "QCOM":  "Qualcomm Inc.",
    "NOW":   "ServiceNow Inc.",
    "UBER":  "Uber Technologies",
    "NFLX":  "Netflix Inc.",
    "SNOW":  "Snowflake Inc.",
    "PLTR":  "Palantir Technologies",
    # ── financials ──
    "JPM":   "JPMorgan Chase & Co.",
    "BAC":   "Bank of America Corp.",
    "WFC":   "Wells Fargo & Co.",
    "GS":    "Goldman Sachs Group",
    "MS":    "Morgan Stanley",
    "BLK":   "BlackRock Inc.",
    "V":     "Visa Inc.",
    "MA":    "Mastercard Inc.",
    "AXP":   "American Express Co.",
    "C":     "Citigroup Inc.",
    "SCHW":  "Charles Schwab Corp.",
    "COF":   "Capital One Financial",
    # ── healthcare ──
    "LLY":   "Eli Lilly & Co.",
    "UNH":   "UnitedHealth Group",
    "JNJ":   "Johnson & Johnson",
    "ABBV":  "AbbVie Inc.",
    "MRK":   "Merck & Co.",
    "PFE":   "Pfizer Inc.",
    "TMO":   "Thermo Fisher Scientific",
    "ABT":   "Abbott Laboratories",
    "AMGN":  "Amgen Inc.",
    "GILD":  "Gilead Sciences",
    "MRNA":  "Moderna Inc.",
    # ── consumer ──
    "WMT":   "Walmart Inc.",
    "COST":  "Costco Wholesale Corp.",
    "HD":    "Home Depot Inc.",
    "MCD":   "McDonald's Corp.",
    "SBUX":  "Starbucks Corp.",
    "NKE":   "Nike Inc.",
    "TGT":   "Target Corp.",
    "LOW":   "Lowe's Companies",
    "KO":    "Coca-Cola Co.",
    "PEP":   "PepsiCo Inc.",
    "PM":    "Philip Morris Int'l",
    "SHOP":  "Shopify Inc.",
    # ── energy ──
    "XOM":   "Exxon Mobil Corp.",
    "CVX":   "Chevron Corp.",
    "COP":   "ConocoPhillips",
    "SLB":   "SLB (Schlumberger)",
    "EOG":   "EOG Resources",
    # ── industrials ──
    "CAT":   "Caterpillar Inc.",
    "DE":    "Deere & Co.",
    "BA":    "Boeing Co.",
    "GE":    "GE Aerospace",
    "HON":   "Honeywell Int'l",
    "UPS":   "United Parcel Service",
    "FDX":   "FedEx Corp.",
    "LMT":   "Lockheed Martin Corp.",
    "RTX":   "RTX Corp.",
    # ── conglomerates ──
    "BRK-B": "Berkshire Hathaway B",
    "MMM":   "3M Co.",
    # ── ETFs ──
    "SPY":   "SPDR S&P 500 ETF",
    "QQQ":   "Invesco QQQ (Nasdaq-100)",
    "IWM":   "iShares Russell 2000 ETF",
    "DIA":   "SPDR Dow Jones ETF",
    "VTI":   "Vanguard Total Market ETF",
    "VOO":   "Vanguard S&P 500 ETF",
    "GLD":   "SPDR Gold Shares",
    "SLV":   "iShares Silver Trust",
    "TLT":   "iShares 20+ Year Treasury",
    "HYG":   "iShares HY Corp Bond ETF",
    "XLF":   "Financial Select Sector SPDR",
    "XLK":   "Technology Select Sector SPDR",
    "XLE":   "Energy Select Sector SPDR",
    "ARKK":  "ARK Innovation ETF",
    "VXX":   "iPath Series B VIX ETF",
}

# Build the display list; AAPL goes first for default selection
_DEFAULT = "AAPL"
_SORTED  = [_DEFAULT] + sorted(k for k in _TICKERS if k != _DEFAULT)
TICKER_OPTIONS = [f"{sym}  —  {_TICKERS[sym]}" for sym in _SORTED]


def _parse_ticker(opt: str) -> str:
    return opt.split("  —  ")[0].strip()


def _search_tickers(query: str) -> list[str]:
    """Return matching ticker options for the searchbox dropdown."""
    if not query:
        return [f"{s}  —  {_TICKERS[s]}" for s in _SORTED[:10]]

    q_sym  = query.strip().upper()
    q_name = query.strip().lower()

    exact    = [s for s in _TICKERS if s == q_sym]
    prefix   = [s for s in _TICKERS if s.startswith(q_sym) and s not in exact]
    sym_sub  = [s for s in _TICKERS if q_sym in s and s not in exact and s not in prefix]
    name_sub = [
        s for s in _TICKERS
        if q_name in _TICKERS[s].lower()
        and s not in exact and s not in prefix and s not in sym_sub
    ]

    ranked = exact + prefix + sym_sub + name_sub
    return [f"{s}  —  {_TICKERS[s]}" for s in ranked]

# ── page config ───────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="Options Pricer",
    page_icon="↗",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── CSS ───────────────────────────────────────────────────────────────────────

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600&family=JetBrains+Mono:wght@400;500&display=swap');

/* ── base ── */
html, body, .stApp,
[data-testid="stAppViewContainer"],
[data-testid="stHeader"] {
    background: #07090f !important;
    font-family: 'Inter', system-ui, sans-serif;
}
.block-container { padding: 1.75rem 2.5rem 3rem !important; }
#MainMenu, footer, header { visibility: hidden; }

/* ── sidebar ── */
[data-testid="stSidebar"],
[data-testid="stSidebarContent"],
section[data-testid="stSidebar"] > div:first-child {
    background: #030508 !important;
    border-right: 1px solid rgba(255,255,255,0.05) !important;
}

/* ── inputs ── */
.stTextInput input {
    background: #0d1320 !important;
    border: 1px solid rgba(255,255,255,0.09) !important;
    border-radius: 5px !important;
    color: #f1f5f9 !important;
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 14px !important;
    letter-spacing: 0.05em !important;
}
.stTextInput input:focus {
    border-color: #7c83f5 !important;
    box-shadow: 0 0 0 3px rgba(124,131,245,0.12) !important;
}
.stSelectbox div[data-baseweb="select"] > div {
    background: #0d1320 !important;
    border: 1px solid rgba(255,255,255,0.09) !important;
    border-radius: 5px !important;
    color: #f1f5f9 !important;
    font-size: 13px !important;
}

/* ── radio ── */
.stRadio label span { color: #64748b !important; font-size: 13px !important; }
.stRadio label[data-checked="true"] span { color: #f1f5f9 !important; }

/* ── slider ── */
[data-testid="stSlider"] [role="slider"] { background: #7c83f5 !important; }
[data-testid="stTrackActiveBar"] { background: #7c83f5 !important; }
.stSlider p { color: #64748b !important; font-size: 12px !important; }

/* ── primary button ── */
.stButton > button[kind="primary"] {
    background: #7c83f5 !important;
    border: none !important;
    border-radius: 5px !important;
    font-weight: 600 !important;
    font-size: 13px !important;
    letter-spacing: 0.03em !important;
    color: #fff !important;
    transition: opacity 0.15s;
}
.stButton > button[kind="primary"]:hover { opacity: 0.82 !important; }

/* ── tabs ── */
[data-testid="stTabs"] [role="tablist"] {
    border-bottom: 1px solid rgba(255,255,255,0.07) !important;
    background: transparent !important;
    gap: 0 !important;
    margin-bottom: 1.25rem;
}
[data-testid="stTabs"] button[role="tab"] {
    font-family: 'Inter', sans-serif !important;
    font-size: 12px !important;
    font-weight: 500 !important;
    letter-spacing: 0.04em !important;
    text-transform: uppercase !important;
    color: #64748b !important;
    padding: 10px 22px !important;
    background: transparent !important;
    border: none !important;
    border-radius: 0 !important;
    transition: color 0.15s;
}
[data-testid="stTabs"] button[role="tab"][aria-selected="true"] {
    color: #f1f5f9 !important;
    box-shadow: inset 0 -2px 0 #7c83f5 !important;
}
[data-testid="stTabs"] button[role="tab"]:hover { color: #94a3b8 !important; }

/* ── KPI cards ── */
.kpi-row { display: flex; gap: 10px; margin: 0 0 1.75rem; }
.kpi {
    flex: 1;
    background: #0d1320;
    border: 1px solid rgba(255,255,255,0.05);
    border-radius: 7px;
    padding: 18px 20px 16px;
    position: relative;
    overflow: hidden;
}
.kpi::before {
    content: '';
    position: absolute;
    left: 0; top: 0; bottom: 0;
    width: 2px;
    background: var(--a, #7c83f5);
    opacity: 0.9;
}
.kpi-label {
    font-size: 11px;
    font-weight: 600;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    color: #94a3b8;
    margin-bottom: 8px;
}
.kpi-value {
    font-family: 'JetBrains Mono', 'Courier New', monospace;
    font-size: 22px;
    font-weight: 500;
    color: #f8fafc;
    line-height: 1;
    letter-spacing: -0.02em;
}
.kpi-sub {
    font-size: 12px;
    color: #64748b;
    margin-top: 6px;
}

/* ── hero ── */
.hero {
    display: flex;
    align-items: center;
    gap: 12px;
    margin-bottom: 1.75rem;
    border-bottom: 1px solid rgba(255,255,255,0.05);
    padding-bottom: 1.25rem;
}
.hero-ticker {
    font-family: 'JetBrains Mono', monospace;
    font-size: 22px;
    font-weight: 500;
    letter-spacing: 0.02em;
    color: #f8fafc;
}
.chip {
    display: inline-flex;
    align-items: center;
    padding: 3px 9px;
    border-radius: 4px;
    font-size: 10px;
    font-weight: 700;
    letter-spacing: 0.1em;
    text-transform: uppercase;
}
.chip-call { background: rgba(124,131,245,0.1); color: #7c83f5; border: 1px solid rgba(124,131,245,0.2); }
.chip-put  { background: rgba(245,158,11,0.1);  color: #f59e0b; border: 1px solid rgba(245,158,11,0.2); }
.hero-meta {
    font-size: 12px;
    color: #64748b;
    margin-left: auto;
    font-family: 'JetBrains Mono', monospace;
    letter-spacing: 0.02em;
}

/* ── insight note ── */
.note {
    background: #0d1320;
    border: 1px solid rgba(255,255,255,0.05);
    border-radius: 7px;
    padding: 16px 20px;
    font-size: 13px;
    color: #94a3b8;
    line-height: 1.75;
    margin-top: 8px;
}
.note b { color: #cbd5e1; font-weight: 500; }

/* ── sidebar labels and stats ── */
.s-section {
    font-size: 11px;
    font-weight: 600;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    color: #475569;
    margin: 20px 0 8px;
}
.s-row { display: flex; justify-content: space-between; margin: 5px 0; }
.s-key { font-size: 12px; color: #64748b; }
.s-val { font-size: 12px; font-family: 'JetBrains Mono', monospace; color: #94a3b8; }
.s-div { height: 1px; background: rgba(255,255,255,0.04); margin: 12px 0; }

/* ── sidebar logo ── */
.logo {
    padding: 4px 0 20px;
    border-bottom: 1px solid rgba(255,255,255,0.04);
    margin-bottom: 4px;
}
.logo-name {
    font-size: 13px;
    font-weight: 600;
    letter-spacing: 0.04em;
    color: #f1f5f9;
}
.logo-sub {
    font-size: 11px;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: #475569;
    margin-top: 3px;
}

/* ── dataframe ── */
[data-testid="stDataFrame"] {
    border-radius: 7px !important;
    border: 1px solid rgba(255,255,255,0.05) !important;
}
[data-testid="stDataFrame"] table { background: #0d1320 !important; }

/* ── warning / info ── */
[data-testid="stAlert"] {
    background: #0d1320 !important;
    border: 1px solid rgba(245,158,11,0.2) !important;
    border-radius: 6px !important;
    color: #94a3b8 !important;
    font-size: 13px !important;
}
</style>
""", unsafe_allow_html=True)

# ── chart helper ──────────────────────────────────────────────────────────────

PLOT_CFG = {"displayModeBar": False, "scrollZoom": False}


def fig_layout(title: str = "", height: int = 380, **kw) -> dict:
    return dict(
        title=dict(
            text=title.upper(),
            font=dict(size=11, color="#64748b", family="Inter, system-ui"),
            x=0,
            pad=dict(b=12),
        ),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#0d1320",
        font=dict(family="Inter, system-ui", size=12, color="#64748b"),
        xaxis=dict(
            gridcolor="rgba(255,255,255,0.04)",
            linecolor="rgba(255,255,255,0.06)",
            zeroline=False,
            tickfont=dict(size=11, color="#64748b", family="JetBrains Mono, monospace"),
        ),
        yaxis=dict(
            gridcolor="rgba(255,255,255,0.04)",
            linecolor="rgba(255,255,255,0.06)",
            zeroline=False,
            tickfont=dict(size=11, color="#64748b", family="JetBrains Mono, monospace"),
        ),
        legend=dict(
            bgcolor="rgba(0,0,0,0)",
            borderwidth=0,
            orientation="h",
            y=1.14, x=0,
            font=dict(size=12, color="#94a3b8"),
        ),
        margin=dict(t=52, b=48, l=58, r=20),
        height=height,
        hovermode="x unified",
        hoverlabel=dict(
            bgcolor="#0d1320",
            bordercolor="rgba(255,255,255,0.08)",
            font=dict(size=12, color="#f1f5f9", family="JetBrains Mono, monospace"),
        ),
        **kw,
    )


def kpi(label: str, value: str, sub: str, accent: str) -> str:
    return (
        f"<div class='kpi' style='--a:{accent}'>"
        f"<div class='kpi-label'>{label}</div>"
        f"<div class='kpi-value'>{value}</div>"
        f"<div class='kpi-sub'>{sub}</div>"
        f"</div>"
    )


# ── cached fetchers ───────────────────────────────────────────────────────────

@st.cache_data(ttl=300)
def cached_expiries(ticker: str) -> list[str]:
    return get_available_expiries(ticker)


@st.cache_data(ttl=300)
def cached_chain(ticker: str, expiry: str):
    return get_options_chain(ticker, expiry)


@st.cache_data(ttl=3600)
def cached_hist_vol(ticker: str) -> float:
    return get_historical_vol(ticker)


# ── sidebar ───────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown(
        "<div class='logo'>"
        "<div class='logo-name'>Options Pricer</div>"
        "<div class='logo-sub'>BS · Monte Carlo · Live data</div>"
        "</div>",
        unsafe_allow_html=True,
    )

    st.markdown("<div class='s-section'>Instrument</div>", unsafe_allow_html=True)
    raw = st_searchbox(
        _search_tickers,
        placeholder="Search ticker or company…",
        default=f"AAPL  —  {_TICKERS['AAPL']}",
        key="ticker_search",
        clear_on_submit=False,
    )
    ticker = _parse_ticker(raw) if raw else "AAPL"

    option_type = st.radio("Type", ["call", "put"], horizontal=True, label_visibility="collapsed")

    expiry = None
    if ticker:
        try:
            expiries = cached_expiries(ticker)
            expiry = st.selectbox("Expiry", expiries, label_visibility="collapsed")
        except Exception as e:
            st.error(f"Invalid ticker: {e}")

    st.markdown("<div class='s-section'>Model</div>", unsafe_allow_html=True)
    n_sims = st.select_slider(
        "Monte Carlo paths",
        options=[1_000, 5_000, 10_000, 50_000, 100_000],
        value=10_000,
        format_func=lambda x: f"{x:,}",
    )

    st.markdown("<div style='margin-top:20px'></div>", unsafe_allow_html=True)
    run = st.button("Price options", type="primary", use_container_width=True)

    if "stats" in st.session_state:
        s = st.session_state["stats"]
        st.markdown("<div class='s-div'></div>", unsafe_allow_html=True)
        st.markdown("<div class='s-section'>Last run</div>", unsafe_allow_html=True)
        st.markdown(
            f"<div class='s-row'><span class='s-key'>BS MAE</span><span class='s-val'>${s['bs_mae']:.4f}</span></div>"
            f"<div class='s-row'><span class='s-key'>MC MAE</span><span class='s-val'>${s['mc_mae']:.4f}</span></div>"
            f"<div class='s-row'><span class='s-key'>BS bias</span><span class='s-val'>{s['bs_bias']:+.4f}</span></div>"
            f"<div class='s-row'><span class='s-key'>n contracts</span><span class='s-val'>{s['n']}</span></div>",
            unsafe_allow_html=True,
        )

# ── empty state ───────────────────────────────────────────────────────────────

if not ticker or expiry is None:
    st.markdown(
        "<div style='display:flex;flex-direction:column;align-items:center;"
        "justify-content:center;height:72vh;gap:10px'>"
        "<div style='font-family:JetBrains Mono,monospace;font-size:32px;"
        "color:#1e293b;letter-spacing:0.04em'>OPTIONS PRICER</div>"
        "<div style='font-size:13px;color:#1e293b'>Enter a ticker in the sidebar to begin.</div>"
        "</div>",
        unsafe_allow_html=True,
    )
    st.stop()

# ── load & compute ────────────────────────────────────────────────────────────

params = (ticker, expiry, option_type, n_sims)
if run or st.session_state.get("_params") != params:
    st.session_state["_params"] = params

    with st.spinner("Fetching chain…"):
        try:
            calls, puts, spot, r, _ = cached_chain(ticker, expiry)
            hist_vol = cached_hist_vol(ticker)
        except Exception as e:
            st.error(str(e))
            st.stop()

    chain = calls if option_type == "call" else puts
    if chain.empty:
        st.warning("No liquid contracts within ±30% of spot for this expiry.")
        st.stop()

    with st.spinner(f"Monte Carlo  {n_sims:,} paths…"):
        df = build_comparison(chain, option_type, hist_vol, n_sims=n_sims)

    smile_df = vol_smile(chain, option_type)
    stats = summary_stats(df)

    st.session_state.update(
        df=df, smile=smile_df, stats=stats,
        spot=spot, r=r, hist_vol=hist_vol, chain=chain,
        at=datetime.now().strftime("%H:%M:%S"),
    )

df: pd.DataFrame = st.session_state.get("df", pd.DataFrame())
if df.empty:
    st.info("Click **Price options** to load data.")
    st.stop()

spot     = st.session_state["spot"]
r        = st.session_state["r"]
hist_vol = st.session_state["hist_vol"]
smile_df = st.session_state["smile"]
stats    = st.session_state["stats"]
at       = st.session_state.get("at", "")

T_days = int(df["T_years"].iloc[0] * 365) if "T_years" in df.columns else 0

if T_days < 1:
    st.warning("Expiry is today — time value near zero, smile will be empty. Pick a future date.")

# ── hero ──────────────────────────────────────────────────────────────────────

chip_cls = "chip-call" if option_type == "call" else "chip-put"
st.markdown(
    f"<div class='hero'>"
    f"  <span class='hero-ticker'>{ticker}</span>"
    f"  <span class='chip {chip_cls}'>{option_type}</span>"
    f"  <span class='hero-meta'>{expiry} · {T_days}d · {at}</span>"
    f"</div>",
    unsafe_allow_html=True,
)

# ── KPI strip ─────────────────────────────────────────────────────────────────

atm_row = (
    smile_df.iloc[(smile_df["moneyness"] - 1).abs().argsort().iloc[:1]]
    if not smile_df.empty else pd.DataFrame()
)
atm_iv  = atm_row["implied_vol_pct"].values[0] if not atm_row.empty else None
atm_str = f"{atm_iv:.1f}%" if atm_iv else "—"
prem    = f"{atm_iv - hist_vol*100:+.1f}pp" if atm_iv else "—"

st.markdown(
    "<div class='kpi-row'>"
    + kpi("Spot price",     f"${spot:,.2f}",          ticker,                    C_GREEN)
    + kpi("ATM implied vol", atm_str,                  f"vs hist {prem}",         C_INDIGO)
    + kpi("30d hist vol",   f"{hist_vol*100:.1f}%",   "annualised",              C_AMBER)
    + kpi("Risk-free rate", f"{r*100:.2f}%",           "3-month T-bill",          C_SLATE)
    + "</div>",
    unsafe_allow_html=True,
)

# ── tabs ──────────────────────────────────────────────────────────────────────

t_smile, t_price, t_greeks, t_chain = st.tabs(
    ["Volatility Smile", "Price Comparison", "Greeks", "Options Chain"]
)

# ──────────────────────────────────────────────────────────────────────────────
# TAB 1 — Volatility Smile
# ──────────────────────────────────────────────────────────────────────────────

with t_smile:
    fig = go.Figure()

    if not smile_df.empty:
        x_lo = max(smile_df["moneyness"].min() - 0.03, 0.6)
        x_hi = min(smile_df["moneyness"].max() + 0.03, 1.4)

        # shaded area
        fig.add_trace(go.Scatter(
            x=smile_df["moneyness"], y=smile_df["implied_vol_pct"],
            fill="tozeroy",
            fillcolor="rgba(124,131,245,0.05)",
            line=dict(width=0), showlegend=False, hoverinfo="skip",
        ))
        # IV curve
        fig.add_trace(go.Scatter(
            x=smile_df["moneyness"], y=smile_df["implied_vol_pct"],
            mode="lines+markers",
            name="Implied vol",
            line=dict(color=C_INDIGO, width=2),
            marker=dict(size=4, color=C_INDIGO),
            hovertemplate="%{x:.3f}  →  %{y:.2f}%<extra></extra>",
        ))
        fig.update_layout(xaxis_range=[x_lo, x_hi])
    else:
        fig.add_annotation(
            text="No implied vol data — pick a future expiry",
            xref="paper", yref="paper", x=0.5, y=0.5,
            showarrow=False, font=dict(color="#334155", size=13),
        )

    fig.add_hline(
        y=hist_vol * 100, line_dash="dot", line_color=C_GREEN, line_width=1,
        annotation_text=f"hist  {hist_vol*100:.1f}%",
        annotation_font=dict(color=C_GREEN, size=10),
        annotation_position="top right",
    )
    if not smile_df.empty:
        fig.add_vline(
            x=1.0, line_dash="dot", line_color=C_SLATE, line_width=1,
            annotation_text="ATM",
            annotation_font=dict(color=C_SLATE, size=10),
        )

    fig.update_layout(
        **fig_layout("Implied volatility  ·  moneyness", height=400),
        xaxis_title="K / S",
        yaxis_title="Implied vol (%)",
    )
    st.plotly_chart(fig, use_container_width=True, config=PLOT_CFG)

    # insight
    if not smile_df.empty and len(smile_df) >= 4:
        otm_p = smile_df[smile_df["moneyness"] < 0.97]["implied_vol_pct"].mean()
        otm_c = smile_df[smile_df["moneyness"] > 1.03]["implied_vol_pct"].mean()
        if not (pd.isna(otm_p) or pd.isna(otm_c)):
            skew = otm_p - otm_c
            skew_txt = (
                f"Put wing trades <b>{skew:.1f}pp</b> above call wing — "
                "markets price in negative skewness (crash risk)."
                if skew > 0.5
                else "Smile is roughly symmetric — low skew environment."
            )
            gap = (atm_iv - hist_vol * 100) if atm_iv else 0
            gap_txt = (
                f"ATM IV is <b>{gap:+.1f}pp</b> above 30-day realised vol — "
                "the variance risk premium option sellers collect."
                if gap > 0
                else f"ATM IV is near realised vol — compressed variance premium."
            )
            st.markdown(
                f"<div class='note'>{skew_txt}<br>{gap_txt}</div>",
                unsafe_allow_html=True,
            )

# ──────────────────────────────────────────────────────────────────────────────
# TAB 2 — Price Comparison
# ──────────────────────────────────────────────────────────────────────────────

with t_price:
    col_l, col_r = st.columns(2, gap="medium")

    with col_l:
        fig_p = go.Figure()

        # MC confidence band
        if "mc_std_err" in df.columns:
            hi = df["mc_price"] + df["mc_std_err"]
            lo = (df["mc_price"] - df["mc_std_err"]).clip(lower=0)
            fig_p.add_trace(go.Scatter(
                x=pd.concat([df["strike"], df["strike"].iloc[::-1]]),
                y=pd.concat([hi, lo.iloc[::-1]]),
                fill="toself",
                fillcolor=f"rgba(245,158,11,0.07)",
                line=dict(width=0),
                showlegend=False, hoverinfo="skip",
            ))

        fig_p.add_trace(go.Scatter(
            x=df["strike"], y=df["market_price"], mode="lines+markers",
            name="Market",
            line=dict(color=C_GREEN, width=2),
            marker=dict(size=4),
            hovertemplate="$%{x:.0f}  →  $%{y:.3f}<extra>Market</extra>",
        ))
        fig_p.add_trace(go.Scatter(
            x=df["strike"], y=df["bs_price"], mode="lines",
            name="Black-Scholes",
            line=dict(color=C_INDIGO, width=1.5, dash="dash"),
            hovertemplate="$%{x:.0f}  →  $%{y:.3f}<extra>BS</extra>",
        ))
        fig_p.add_trace(go.Scatter(
            x=df["strike"], y=df["mc_price"], mode="lines",
            name="Monte Carlo",
            line=dict(color=C_AMBER, width=1.5, dash="dot"),
            hovertemplate="$%{x:.0f}  →  $%{y:.3f}<extra>MC</extra>",
        ))
        fig_p.update_layout(
            **fig_layout("Price  ·  model vs market", height=380),
            xaxis_title="Strike ($)",
            yaxis_title="Price ($)",
        )
        st.plotly_chart(fig_p, use_container_width=True, config=PLOT_CFG)

    with col_r:
        # Pricing error by strike
        colors_bs = [C_INDIGO if v >= 0 else C_RED for v in df["bs_error"]]
        colors_mc = [C_AMBER  if v >= 0 else C_RED for v in df["mc_error"]]

        fig_e = go.Figure()
        fig_e.add_trace(go.Bar(
            x=df["strike"], y=df["bs_error"],
            name="BS error",
            marker_color=colors_bs,
            opacity=0.85,
            hovertemplate="$%{x:.0f}  →  %{y:+.4f}<extra>BS</extra>",
        ))
        fig_e.add_trace(go.Bar(
            x=df["strike"], y=df["mc_error"],
            name="MC error",
            marker_color=colors_mc,
            opacity=0.6,
            hovertemplate="$%{x:.0f}  →  %{y:+.4f}<extra>MC</extra>",
        ))
        fig_e.add_hline(y=0, line_color="rgba(255,255,255,0.08)", line_width=1)
        fig_e.update_layout(
            **fig_layout("Error  ·  model − market", height=380),
            xaxis_title="Strike ($)",
            yaxis_title="Error ($)",
            barmode="group",
            bargap=0.18,
        )
        st.plotly_chart(fig_e, use_container_width=True, config=PLOT_CFG)

    # error summary cards
    s = stats
    st.markdown(
        "<div class='kpi-row' style='margin-top:0'>"
        + kpi("BS MAE",  f"${s['bs_mae']:.4f}",  f"bias {s['bs_bias']:+.4f}", C_INDIGO)
        + kpi("MC MAE",  f"${s['mc_mae']:.4f}",  f"bias {s['mc_bias']:+.4f}", C_AMBER)
        + kpi("BS RMSE", f"${s['bs_rmse']:.4f}", "",                          C_INDIGO)
        + kpi("MC RMSE", f"${s['mc_rmse']:.4f}", "",                          C_AMBER)
        + "</div>",
        unsafe_allow_html=True,
    )
    st.markdown(
        "<div class='note'>Both models use <b>30-day hist vol</b> as σ — "
        "error reflects the spread between hist vol and the market's implied vol. "
        "Positive bias = model overprices. At ≥10k MC paths, residual MC error ≈ BS error.</div>",
        unsafe_allow_html=True,
    )

# ──────────────────────────────────────────────────────────────────────────────
# TAB 3 — Greeks
# ──────────────────────────────────────────────────────────────────────────────

with t_greeks:
    col_a, col_b = st.columns(2, gap="medium")
    spot_val = spot

    with col_a:
        fig_d = go.Figure()
        fig_d.add_trace(go.Scatter(
            x=df["strike"], y=df["delta"],
            fill="tozeroy", fillcolor="rgba(16,185,129,0.05)",
            line=dict(color=C_GREEN, width=2),
            mode="lines+markers", marker=dict(size=4),
            name="Delta",
            hovertemplate="$%{x:.0f}  →  %{y:.4f}<extra>Δ</extra>",
        ))
        fig_d.add_vline(
            x=spot_val, line_dash="dot", line_color=C_SLATE, line_width=1,
            annotation_text=f"${spot_val:.0f}",
            annotation_font=dict(color=C_SLATE, size=10),
        )
        fig_d.add_hline(y=0.5, line_dash="dot", line_color=C_SLATE, line_width=1)
        fig_d.update_layout(
            **fig_layout("Delta  ·  ∂price/∂spot", height=360),
            xaxis_title="Strike ($)", yaxis_title="Δ",
        )
        st.plotly_chart(fig_d, use_container_width=True, config=PLOT_CFG)

    with col_b:
        fig_v = go.Figure()
        fig_v.add_trace(go.Scatter(
            x=df["strike"], y=df["vega"],
            fill="tozeroy", fillcolor="rgba(124,131,245,0.05)",
            line=dict(color=C_INDIGO, width=2),
            mode="lines+markers", marker=dict(size=4),
            name="Vega",
            hovertemplate="$%{x:.0f}  →  $%{y:.4f}<extra>ν per 1%</extra>",
        ))
        fig_v.add_vline(
            x=spot_val, line_dash="dot", line_color=C_SLATE, line_width=1,
            annotation_text=f"${spot_val:.0f}",
            annotation_font=dict(color=C_SLATE, size=10),
        )
        fig_v.update_layout(
            **fig_layout("Vega  ·  ∂price/∂σ per 1%", height=360),
            xaxis_title="Strike ($)", yaxis_title="ν ($ per 1% vol)",
        )
        st.plotly_chart(fig_v, use_container_width=True, config=PLOT_CFG)

    # ATM greeks
    atm_i = (df["strike"] - spot_val).abs().argsort().iloc[0]
    atm   = df.iloc[atm_i]

    st.markdown(
        "<div class='kpi-row' style='margin-top:4px'>"
        + kpi("Delta  Δ",  f"{atm['delta']:.4f}", "∂price / ∂spot",    C_GREEN)
        + kpi("Gamma  Γ",  f"{atm['gamma']:.5f}", "∂Δ / ∂spot",        C_INDIGO)
        + kpi("Vega  ν",   f"${atm['vega']:.4f}", "∂price / ∂σ (1%)",  C_AMBER)
        + kpi("Theta  Θ",  f"${atm['theta']:.4f}","∂price / ∂day",     C_RED)
        + kpi("ATM strike", f"${atm['strike']:.0f}", f"K/S {atm['moneyness']:.3f}", C_SLATE)
        + "</div>",
        unsafe_allow_html=True,
    )

# ──────────────────────────────────────────────────────────────────────────────
# TAB 4 — Options Chain
# ──────────────────────────────────────────────────────────────────────────────

with t_chain:
    display = (
        df[[
            "strike", "moneyness", "market_price", "bs_price", "mc_price",
            "implied_vol_pct", "hist_vol_pct", "vol_premium_pct",
            "delta", "gamma", "vega", "theta",
        ]]
        .rename(columns={
            "strike": "Strike",
            "moneyness": "K/S",
            "market_price": "Market",
            "bs_price": "BS",
            "mc_price": "MC",
            "implied_vol_pct": "IV %",
            "hist_vol_pct": "HV %",
            "vol_premium_pct": "IV−HV",
            "delta": "Δ",
            "gamma": "Γ",
            "vega": "ν",
            "theta": "Θ",
        })
    )

    st.dataframe(
        display.style
        .format({
            "Strike": "${:.2f}", "K/S": "{:.3f}",
            "Market": "${:.3f}", "BS":  "${:.3f}", "MC": "${:.3f}",
            "IV %": "{:.1f}", "HV %": "{:.1f}", "IV−HV": "{:+.1f}",
            "Δ": "{:.4f}", "Γ": "{:.6f}", "ν": "{:.4f}", "Θ": "{:.4f}",
        })
        .background_gradient(subset=["IV−HV"], cmap="RdYlGn_r")
        .background_gradient(subset=["Δ"], cmap="Greens"),
        use_container_width=True,
        height=520,
    )
