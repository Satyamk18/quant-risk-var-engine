"""UI-agnostic adapter bridging UI inputs to the existing Quant Risk backend.

Contains NO Streamlit imports so it remains cleanly segregated from presentation
code and directly testable with pytest. Reuses ``config``, ``data``, ``risk``,
``scenarios``, and ``reporting`` without duplicating any financial math.
"""

from __future__ import annotations

import re
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import pandas as pd

from config import Config
from data import compute_returns, fetch_prices
from reporting import (
    build_corr_table,
    build_scenario_table,
    build_var_table,
    plot_backtest,
    plot_corr_spike,
    plot_distribution_with_var,
    save_csvs,
)
from risk import (
    historical_es,
    historical_var,
    monte_carlo_var,
    parametric_es,
    parametric_var,
    portfolio_returns,
)
from scenarios import (
    BacktestResult,
    correlation_spike_var,
    kupiec_pof,
    rolling_backtest,
    shock_pnl,
)


@dataclass(frozen=True)
class RiskReport:
    """Computed risk report container consumed by the UI layer."""

    config: Config
    data_source: str
    first_date: str
    last_date: str
    n_returns: int
    var_table: pd.DataFrame
    scenario_table: pd.DataFrame
    corr_table: pd.DataFrame
    baseline_corr: pd.DataFrame
    backtests: dict[float, tuple[BacktestResult, tuple[float, float]]]
    port_ret: pd.Series
    var_results: dict[str, dict[float, float]]


POPULAR_TICKERS: dict[str, str] = {
    # Mega-cap Tech
    "AAPL": "Apple Inc.",
    "GOOGL": "Alphabet Inc. (Class A)",
    "GOOG": "Alphabet Inc. (Class C)",
    "MSFT": "Microsoft Corp.",
    "AMZN": "Amazon.com Inc.",
    "META": "Meta Platforms Inc.",
    "NVDA": "NVIDIA Corp.",
    "TSLA": "Tesla Inc.",
    "AVGO": "Broadcom Inc.",
    "ORCL": "Oracle Corp.",
    "CRM": "Salesforce Inc.",
    "ADBE": "Adobe Inc.",
    "INTC": "Intel Corp.",
    "AMD": "Advanced Micro Devices Inc.",
    "NFLX": "Netflix Inc.",
    "CSCO": "Cisco Systems Inc.",
    "IBM": "IBM Corp.",
    "QCOM": "Qualcomm Inc.",
    # Financials
    "JPM": "JPMorgan Chase & Co.",
    "BAC": "Bank of America Corp.",
    "GS": "Goldman Sachs Group Inc.",
    "MS": "Morgan Stanley",
    "WFC": "Wells Fargo & Co.",
    "BRK-B": "Berkshire Hathaway Inc. (B)",
    "V": "Visa Inc.",
    "MA": "Mastercard Inc.",
    # Healthcare & Consumer
    "JNJ": "Johnson & Johnson",
    "UNH": "UnitedHealth Group Inc.",
    "PFE": "Pfizer Inc.",
    "LLY": "Eli Lilly and Co.",
    "PG": "Procter & Gamble Co.",
    "KO": "Coca-Cola Co.",
    "PEP": "PepsiCo Inc.",
    "WMT": "Walmart Inc.",
    "COST": "Costco Wholesale Corp.",
    "HD": "Home Depot Inc.",
    "DIS": "Walt Disney Co.",
    # Energy & Industrials
    "XOM": "Exxon Mobil Corp.",
    "CVX": "Chevron Corp.",
    "CAT": "Caterpillar Inc.",
    "BA": "Boeing Co.",
    # Broad ETFs
    "SPY": "SPDR S&P 500 ETF Trust",
    "QQQ": "Invesco QQQ Trust (Nasdaq-100)",
    "IWM": "iShares Russell 2000 ETF",
    "TLT": "iShares 20+ Year Treasury Bond ETF",
    "GLD": "SPDR Gold Shares",
}


def ticker_option_label(ticker: str) -> str:
    """Format a ticker symbol as ``'TICKER — Company Name'`` when known."""
    t = ticker.strip().upper()
    name = POPULAR_TICKERS.get(t)
    return f"{t} — {name}" if name else t


_TICKER_RE = re.compile(r"^[A-Z0-9][A-Z0-9.\-]{0,14}$")


def _validate_ticker_symbol(symbol: str) -> str:
    """Validate basic ticker syntax (letters, digits, dot, or hyphen; max 15 chars)."""
    s = symbol.strip().upper()
    if not _TICKER_RE.match(s):
        raise ValueError(
            f"Invalid ticker symbol '{symbol}'. Use letters/digits (e.g. AAPL, BRK-B)."
        )
    return s


def extract_tickers_from_selection(
    selected_labels: Sequence[str],
    custom_raw: str = "",
    min_count: int = 2,
) -> tuple[str, ...]:
    """Combine multiselect labels and optional custom tickers into a unique tuple.

    Raises:
        ValueError: If invalid symbols, no tickers, or fewer than ``min_count`` remain.
    """
    combined: list[str] = []
    seen: set[str] = set()

    for label in selected_labels:
        symbol = _validate_ticker_symbol(label.split("—", 1)[0])
        if symbol not in seen:
            seen.add(symbol)
            combined.append(symbol)

    if custom_raw.strip():
        for raw_tok in custom_raw.split(","):
            if not raw_tok.strip():
                continue
            symbol = _validate_ticker_symbol(raw_tok)
            if symbol not in seen:
                seen.add(symbol)
                combined.append(symbol)

    if not combined:
        raise ValueError("Please select at least one stock from the list or add a custom ticker.")
    if len(combined) < min_count:
        raise ValueError(
            f"Please select at least {min_count} tickers for portfolio risk & correlation analysis."
        )
    return tuple(combined)


def parse_tickers(raw: str, min_count: int = 2) -> tuple[str, ...]:
    """Parse and validate a comma-separated string of equity ticker symbols.

    Args:
        raw: Comma-separated tickers, e.g. ``"AAPL, GOOGL, MSFT"``.
        min_count: Minimum number of distinct tickers required (default 2).

    Returns:
        Tuple of uppercase, deduplicated ticker symbols.

    Raises:
        ValueError: If empty, fewer than ``min_count``, or duplicates are found.
    """
    tokens = [t.strip().upper() for t in raw.split(",") if t.strip()]
    if not tokens:
        raise ValueError("Please enter at least one ticker symbol (e.g. AAPL, GOOGL, MSFT).")
    seen: set[str] = set()
    dups: list[str] = []
    for t in tokens:
        if t in seen and t not in dups:
            dups.append(t)
        seen.add(t)
    if dups:
        raise ValueError(f"Duplicate ticker(s) not allowed: {', '.join(dups)}.")
    if len(tokens) < min_count:
        raise ValueError(
            f"Please enter at least {min_count} tickers for portfolio risk & correlation analysis."
        )
    return tuple(tokens)


def default_shocks_for_tickers(tickers: Sequence[str]) -> dict[str, tuple[float, ...]]:
    """Return sensible default stress scenarios sized to ``len(tickers)``."""
    defaults = Config().scenario_shocks
    if len(tickers) == len(Config().tickers):
        return dict(defaults)
    return {"Tech drawdown": tuple(-0.10 for _ in tickers)}


def normalize_weights(raw_weights: Sequence[float]) -> tuple[float, ...]:
    """Normalize non-negative slider values so they sum exactly to 1.0.

    Raises:
        ValueError: If any weight is negative, the vector is empty, or total is 0.
    """
    if not raw_weights:
        raise ValueError("At least one weight value is required.")
    if any(w < 0 for w in raw_weights):
        raise ValueError("Weights must be non-negative.")
    total = float(sum(raw_weights))
    if total <= 0.0:
        raise ValueError("At least one stock weight must be greater than 0.")
    scaled = [float(w) / total for w in raw_weights]
    # Ensure exact float sum == 1.0 within Config.validate tolerance (1e-8).
    scaled[-1] += 1.0 - sum(scaled)
    return tuple(scaled)


def load_market_data(
    tickers: tuple[str, ...],
    start: str,
    end: str,
    snapshot_path: str,
    offline: bool,
) -> tuple[pd.DataFrame, pd.DataFrame, str]:
    """Load cleaned prices and simple daily returns using ``data.py``."""
    prices, source = fetch_prices(
        tickers=tickers,
        start=start,
        end=end,
        snapshot_path=snapshot_path,
        offline=offline,
        save_snapshot=False,
    )
    returns = compute_returns(prices)
    return prices, returns, source


def run_risk_analysis(
    config: Config,
    prices: pd.DataFrame,
    returns: pd.DataFrame,
    data_source: str,
) -> RiskReport:
    """Execute the full VaR, ES, stress, correlation-spike, and backtest pipeline."""
    del prices  # reserved if future UI panels display price series directly
    config.validate()

    w = list(config.weights)
    v = config.portfolio_value
    port = portfolio_returns(returns, w)
    cov = returns.cov().to_numpy(dtype=float)
    mu = returns.mean().to_numpy(dtype=float)
    baseline_corr = returns.corr()

    var_results: dict[str, dict[float, float]] = {
        "Historical": {},
        "Parametric": {},
        "Monte Carlo": {},
        "Parametric ES": {},
        "Historical ES": {},
    }
    for conf in config.conf_levels:
        var_results["Historical"][conf] = historical_var(port, conf, v)
        var_results["Parametric"][conf] = parametric_var(w, cov, conf, v)
        var_results["Monte Carlo"][conf] = monte_carlo_var(
            mu=mu,
            cov=cov,
            weights=w,
            conf=conf,
            value=v,
            n=config.mc_simulations,
            seed=config.seed,
        )
        var_results["Parametric ES"][conf] = parametric_es(w, cov, conf, v)
        var_results["Historical ES"][conf] = historical_es(port, conf, v)

    scenario_pnls: dict[str, tuple[tuple[float, ...], float]] = {
        name: (shocks, shock_pnl(w, shocks, v))
        for name, shocks in config.scenario_shocks.items()
    }

    corr_baseline = {conf: var_results["Parametric"][conf] for conf in config.conf_levels}
    corr_stressed = {
        conf: correlation_spike_var(
            cov=cov,
            weights=w,
            rho=config.corr_spike_rho,
            conf=conf,
            value=v,
        )
        for conf in config.conf_levels
    }

    backtests: dict[float, tuple[BacktestResult, tuple[float, float]]] = {}
    for conf in config.conf_levels:
        bt = rolling_backtest(
            port_ret=port,
            conf=conf,
            value=v,
            window=config.backtest_window,
        )
        kupiec = kupiec_pof(bt.n_breaches, bt.n_tested, bt.expected_rate)
        backtests[conf] = (bt, kupiec)

    var_table = build_var_table(var_results)
    scenario_table = build_scenario_table(scenario_pnls, v)
    corr_table = build_corr_table(corr_baseline, corr_stressed)

    return RiskReport(
        config=config,
        data_source=data_source,
        first_date=returns.index.min().strftime("%Y-%m-%d"),
        last_date=returns.index.max().strftime("%Y-%m-%d"),
        n_returns=len(returns),
        var_table=var_table,
        scenario_table=scenario_table,
        corr_table=corr_table,
        baseline_corr=baseline_corr,
        backtests=backtests,
        port_ret=port,
        var_results=var_results,
    )


def render_plots(report: RiskReport, out_dir: str | Path) -> dict[str, Path]:
    """Generate the three existing matplotlib plots in ``out_dir`` and return paths."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    dist_path = out / "var_distribution.png"
    bt_path = out / "rolling_backtest.png"
    corr_path = out / "corr_spike.png"

    plot_distribution_with_var(
        report.port_ret,
        report.config.portfolio_value,
        report.var_results,
        dist_path,
    )
    primary_conf = 0.95 if 0.95 in report.backtests else sorted(report.backtests.keys())[0]
    plot_backtest(report.backtests[primary_conf][0], primary_conf, bt_path)
    plot_corr_spike(report.corr_table, report.config.corr_spike_rho, corr_path)

    return {
        "distribution": dist_path,
        "backtest": bt_path,
        "corr_spike": corr_path,
    }


def summary_csv_bytes(report: RiskReport) -> bytes:
    """Serialize the summary report CSV via ``reporting.save_csvs`` for browser download."""
    with tempfile.TemporaryDirectory() as tmp:
        save_csvs(
            output_dir=tmp,
            var_table=report.var_table,
            scenario_table=report.scenario_table,
            corr_table=report.corr_table,
            backtests=report.backtests,
        )
        return (Path(tmp) / "summary.csv").read_bytes()
