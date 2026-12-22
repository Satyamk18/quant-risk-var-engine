"""Unit tests for ui_adapter.py (no Streamlit server, no network)."""

from __future__ import annotations

import io
from pathlib import Path

import pandas as pd
import pytest

from config import Config
from ui_adapter import (
    default_shocks_for_tickers,
    extract_tickers_from_selection,
    normalize_weights,
    parse_tickers,
    render_plots,
    run_risk_analysis,
    summary_csv_bytes,
    ticker_option_label,
)


def test_ticker_option_label_and_extract() -> None:
    assert ticker_option_label("aapl") == "AAPL — Apple Inc."
    assert ticker_option_label("PLTR") == "PLTR"
    selected = [ticker_option_label("AAPL"), ticker_option_label("NVDA")]
    assert extract_tickers_from_selection(selected, "pltr, nvda") == ("AAPL", "NVDA", "PLTR")
    with pytest.raises(ValueError, match="at least one"):
        extract_tickers_from_selection([], "")
    with pytest.raises(ValueError, match="at least 2"):
        extract_tickers_from_selection([ticker_option_label("AAPL")], "")
    with pytest.raises(ValueError, match="Invalid ticker symbol"):
        extract_tickers_from_selection([ticker_option_label("AAPL")], "!!!")


def test_parse_tickers_valid_and_invalid() -> None:
    assert parse_tickers(" aapl , googl, msft ") == ("AAPL", "GOOGL", "MSFT")
    with pytest.raises(ValueError, match="at least one"):
        parse_tickers(" , , ")
    with pytest.raises(ValueError, match="Duplicate"):
        parse_tickers("AAPL, MSFT, aapl")
    with pytest.raises(ValueError, match="at least 2"):
        parse_tickers("AAPL")


def test_default_shocks_for_tickers_scales_with_count() -> None:
    assert len(default_shocks_for_tickers(("AAPL", "GOOGL", "MSFT"))["2008-style equity shock"]) == 3
    two = default_shocks_for_tickers(("AAPL", "MSFT"))
    assert len(next(iter(two.values()))) == 2


def test_normalize_weights_scales_to_one() -> None:
    w = normalize_weights([40, 35, 25])
    assert sum(w) == pytest.approx(1.0, abs=1e-12)
    assert w == pytest.approx((0.40, 0.35, 0.25))


@pytest.mark.parametrize("bad", [[], [0, 0, 0], [-1, 2, 1]])
def test_normalize_weights_rejects_invalid(bad: list[float]) -> None:
    with pytest.raises(ValueError):
        normalize_weights(bad)


def test_run_risk_analysis_reproduces_exact_shocks(synthetic_returns: pd.DataFrame) -> None:
    cfg = Config(mc_simulations=5_000, backtest_window=100)
    dummy_prices = pd.DataFrame()
    report = run_risk_analysis(cfg, dummy_prices, synthetic_returns, "Synthetic (test)")

    assert report.n_returns == len(synthetic_returns)
    pnl_map = dict(zip(report.scenario_table["Scenario"], report.scenario_table["PnL ($)"]))
    assert pnl_map["2008-style equity shock"] == pytest.approx(-71_500.0, abs=1e-6)
    assert pnl_map["Tech drawdown"] == pytest.approx(-100_000.0, abs=1e-6)
    assert list(report.var_table.columns) == ["95%", "99%"]
    assert 0.95 in report.backtests and 0.99 in report.backtests


def test_render_plots_and_csv_bytes(synthetic_returns: pd.DataFrame, tmp_path: Path) -> None:
    cfg = Config(mc_simulations=5_000, backtest_window=100)
    report = run_risk_analysis(cfg, pd.DataFrame(), synthetic_returns, "Synthetic (test)")

    paths = render_plots(report, tmp_path)
    assert set(paths.keys()) == {"distribution", "backtest", "corr_spike"}
    for p in paths.values():
        assert p.exists() and p.stat().st_size > 0

    raw_csv = summary_csv_bytes(report)
    df = pd.read_csv(io.BytesIO(raw_csv))
    assert not df.empty
    assert set(df.columns) == {"Section", "Metric", "Value"}
