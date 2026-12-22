"""Unit tests for data.py (all network calls mocked)."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from data import DataError, _extract_price_frame, clean_prices, compute_returns, fetch_prices


def _make_sample_prices(tickers: tuple[str, ...] = ("AAPL", "GOOGL", "MSFT")) -> pd.DataFrame:
    dates = pd.bdate_range("2024-01-02", periods=5)
    data = {t: np.linspace(100.0, 104.0, 5) + i * 10.0 for i, t in enumerate(tickers)}
    return pd.DataFrame(data, index=dates)


def test_extract_multiindex_close() -> None:
    tickers = ("AAPL", "GOOGL", "MSFT")
    base = _make_sample_prices(tickers)
    cols = pd.MultiIndex.from_product([["Close", "Volume"], list(tickers)])
    raw = pd.DataFrame(index=base.index, columns=cols, dtype=float)
    for t in tickers:
        raw[("Close", t)] = base[t]
        raw[("Volume", t)] = 1_000_000.0

    extracted = _extract_price_frame(raw, tickers)
    assert list(extracted.columns) == list(tickers)
    pd.testing.assert_frame_equal(extracted, base)


def test_extract_multiindex_adj_close_preferred() -> None:
    tickers = ("AAPL", "GOOGL", "MSFT")
    base = _make_sample_prices(tickers)
    cols = pd.MultiIndex.from_product([["Adj Close", "Close"], list(tickers)])
    raw = pd.DataFrame(index=base.index, columns=cols, dtype=float)
    for t in tickers:
        raw[("Adj Close", t)] = base[t] * 0.99
        raw[("Close", t)] = base[t]

    extracted = _extract_price_frame(raw, tickers)
    pd.testing.assert_frame_equal(extracted, base * 0.99)


def test_empty_download_falls_back_to_snapshot(tmp_path: Path) -> None:
    tickers = ("AAPL", "GOOGL", "MSFT")
    snap = tmp_path / "prices.csv"
    base = _make_sample_prices(tickers)
    base.to_csv(snap)

    with patch("yfinance.download", return_value=pd.DataFrame()):
        prices, source = fetch_prices(
            tickers=tickers,
            start="2024-01-01",
            end="2024-12-31",
            snapshot_path=snap,
            offline=False,
        )
    assert source == "Local snapshot (fallback)"
    assert list(prices.columns) == list(tickers)
    assert len(prices) == 5


def test_missing_snapshot_offline_raises_data_error(tmp_path: Path) -> None:
    missing = tmp_path / "does_not_exist.csv"
    with pytest.raises(DataError, match="snapshot not found"):
        fetch_prices(
            tickers=("AAPL", "GOOGL", "MSFT"),
            start="2024-01-01",
            end="2024-12-31",
            snapshot_path=missing,
            offline=True,
        )


def test_clean_prices_drops_nans_and_rejects_nonpositive() -> None:
    tickers = ("AAPL", "GOOGL", "MSFT")
    df = _make_sample_prices(tickers)
    df.iloc[2, 1] = np.nan
    cleaned = clean_prices(df, tickers)
    assert len(cleaned) == 4
    assert not cleaned.isna().any().any()

    bad = _make_sample_prices(tickers)
    bad.iloc[1, 0] = 0.0
    with pytest.raises(DataError, match="Non-positive"):
        clean_prices(bad, tickers)


def test_compute_returns_length() -> None:
    prices = _make_sample_prices()
    returns = compute_returns(prices)
    assert len(returns) == len(prices) - 1


def test_clean_prices_deduplicates_dates() -> None:
    tickers = ("AAPL", "GOOGL", "MSFT")
    df = _make_sample_prices(tickers)
    dup = pd.concat([df, df.iloc[[1]]])
    cleaned = clean_prices(dup, tickers)
    assert len(cleaned) == len(df)
    assert not cleaned.index.duplicated().any()


def test_load_snapshot_slices_date_range(tmp_path: Path) -> None:
    from data import load_snapshot

    tickers = ("AAPL", "GOOGL", "MSFT")
    base = _make_sample_prices(tickers)
    snap = tmp_path / "prices.csv"
    base.to_csv(snap)

    start_s = base.index[1].strftime("%Y-%m-%d")
    end_s = base.index[3].strftime("%Y-%m-%d")
    sliced = load_snapshot(snap, tickers, start_s, end_s)
    assert len(sliced) == 3
    assert sliced.index.min() == base.index[1]
    assert sliced.index.max() == base.index[3]


def test_fetch_prices_save_snapshot_false_preserves_disk(tmp_path: Path) -> None:
    tickers = ("AAPL", "GOOGL", "MSFT")
    base = _make_sample_prices(tickers)
    cols = pd.MultiIndex.from_product([["Close"], list(tickers)])
    raw = pd.DataFrame(index=base.index, columns=cols, dtype=float)
    for t in tickers:
        raw[("Close", t)] = base[t]

    snap = tmp_path / "should_not_exist.csv"
    with patch("yfinance.download", return_value=raw):
        _, source = fetch_prices(
            tickers=tickers,
            start="2024-01-01",
            end="2024-12-31",
            snapshot_path=snap,
            offline=False,
            save_snapshot=False,
        )
    assert source == "Yahoo Finance (live)"
    assert not snap.exists()
