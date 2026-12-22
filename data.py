"""Market data fetching, snapshot caching, cleaning, and return calculation."""

from __future__ import annotations

import logging
from datetime import date, timedelta
from pathlib import Path
from typing import Sequence

import pandas as pd

logger = logging.getLogger(__name__)


class DataError(Exception):
    """Raised when market data cannot be fetched, loaded, or validated."""


def _extract_price_frame(raw: pd.DataFrame, tickers: Sequence[str]) -> pd.DataFrame:
    """Extract adjusted close (or close) prices for ``tickers`` from yfinance output.

    Handles both MultiIndex columns (multi-ticker downloads in old/new yfinance)
    and single-level columns (single-ticker downloads or flat frames).
    """
    if raw is None or raw.empty:
        raise DataError("Downloaded DataFrame is empty.")

    if isinstance(raw.columns, pd.MultiIndex):
        level0 = raw.columns.get_level_values(0)
        level1 = raw.columns.get_level_values(1)

        # Standard yfinance layout: level 0 is field ('Adj Close' / 'Close'), level 1 is ticker.
        for field in ("Adj Close", "Close"):
            if field in level0:
                prices = raw[field].copy()
                break
        else:
            # Alternative layout (group_by='ticker'): level 1 is field.
            for field in ("Adj Close", "Close"):
                if field in level1:
                    prices = raw.xs(field, axis=1, level=1).copy()
                    break
            else:
                raise DataError(
                    "Neither 'Adj Close' nor 'Close' column found in downloaded data."
                )
    else:
        if "Adj Close" in raw.columns and len(tickers) == 1:
            prices = raw[["Adj Close"]].rename(columns={"Adj Close": tickers[0]}).copy()
        elif "Close" in raw.columns and len(tickers) == 1:
            prices = raw[["Close"]].rename(columns={"Close": tickers[0]}).copy()
        elif all(t in raw.columns for t in tickers):
            prices = raw[list(tickers)].copy()
        else:
            raise DataError(
                f"Expected ticker columns {list(tickers)} or 'Adj Close'/'Close', "
                f"got {list(raw.columns)}."
            )

    missing = [t for t in tickers if t not in prices.columns]
    if missing:
        raise DataError(f"Missing required ticker(s) in data: {', '.join(missing)}.")

    return prices[list(tickers)].copy()


def clean_prices(prices: pd.DataFrame, tickers: Sequence[str]) -> pd.DataFrame:
    """Clean and validate an aligned price DataFrame.

    Operations:
        - Ensure all requested tickers are present and ordered consistently.
        - Convert index to datetime, sort ascending, and drop duplicate dates.
        - Drop rows containing any NaN values (logging the count removed).
        - Verify all remaining prices are strictly positive and >= 2 rows remain.

    Args:
        prices: Raw price DataFrame indexed by date.
        tickers: Required ticker symbols defining column order.

    Returns:
        Cleaned price DataFrame with columns ordered as ``tickers``.

    Raises:
        DataError: If tickers are missing, prices are non-positive, or < 2 rows remain.
    """
    if prices is None or prices.empty:
        raise DataError("Price DataFrame is empty.")

    missing = [t for t in tickers if t not in prices.columns]
    if missing:
        raise DataError(f"Missing required ticker(s): {', '.join(missing)}.")

    df = prices[list(tickers)].copy()
    df.index = pd.to_datetime(df.index)
    if getattr(df.index, "tz", None) is not None:
        df.index = df.index.tz_localize(None)
    df.index.name = "Date"

    df = df.sort_index()
    dup_count = int(df.index.duplicated(keep="last").sum())
    if dup_count > 0:
        logger.warning("Dropped %d duplicate date row(s).", dup_count)
        df = df[~df.index.duplicated(keep="last")]

    df = df.apply(pd.to_numeric, errors="coerce")
    nan_rows = int(df.isna().any(axis=1).sum())
    if nan_rows > 0:
        logger.info("Dropped %d row(s) containing NaN prices.", nan_rows)
        df = df.dropna(how="any")

    if len(df) < 2:
        raise DataError(
            f"At least 2 valid price rows are required to compute returns, got {len(df)}."
        )

    if (df <= 0).any().any():
        bad_cols = [col for col in df.columns if (df[col] <= 0).any()]
        raise DataError(
            f"Non-positive prices detected for ticker(s): {', '.join(bad_cols)}."
        )

    return df


def load_snapshot(
    snapshot_path: str | Path,
    tickers: Sequence[str],
    start: str,
    end: str,
) -> pd.DataFrame:
    """Load, slice, and clean cached prices from a local CSV snapshot.

    Args:
        snapshot_path: Path to the cached CSV file.
        tickers: Required ticker symbols.
        start: Inclusive start date (YYYY-MM-DD).
        end: Inclusive end date (YYYY-MM-DD).

    Returns:
        Cleaned price DataFrame filtered to ``[start, end]``.

    Raises:
        DataError: If the snapshot file is missing or invalid.
    """
    path = Path(snapshot_path)
    if not path.exists():
        raise DataError(
            f"Price snapshot not found at '{path}'. "
            "Internet access is required once to download data from Yahoo Finance "
            "and create the snapshot."
        )

    try:
        raw = pd.read_csv(path, index_col=0, parse_dates=True)
    except Exception as exc:
        raise DataError(f"Failed to read snapshot '{path}': {exc}") from exc

    prices = _extract_price_frame(raw, tickers)
    prices.index = pd.to_datetime(prices.index)
    if getattr(prices.index, "tz", None) is not None:
        prices.index = prices.index.tz_localize(None)

    start_ts = pd.Timestamp(start)
    end_ts = pd.Timestamp(end)
    sliced = prices.loc[(prices.index >= start_ts) & (prices.index <= end_ts)]
    return clean_prices(sliced, tickers)


def fetch_prices(
    tickers: Sequence[str],
    start: str,
    end: str,
    snapshot_path: str | Path,
    offline: bool = False,
    save_snapshot: bool = True,
) -> tuple[pd.DataFrame, str]:
    """Fetch daily adjusted close prices from Yahoo Finance, with snapshot fallback.

    Args:
        tickers: Sequence of equity ticker symbols.
        start: Inclusive start date (YYYY-MM-DD).
        end: Inclusive end date (YYYY-MM-DD). Note: yfinance's ``end`` is exclusive,
            so one day is added automatically.
        snapshot_path: Local CSV path used to cache live downloads and serve fallbacks.
        offline: If True, skip the network call and load directly from ``snapshot_path``.
        save_snapshot: If True (default), overwrite ``snapshot_path`` after a live fetch.
            Set to False when fetching ad-hoc custom tickers so the default snapshot is preserved.

    Returns:
        A tuple ``(prices, source_label)`` where ``prices`` is the cleaned DataFrame
        and ``source_label`` indicates ``"Yahoo Finance (live)"`` or
        ``"Local snapshot (offline)"`` / ``"Local snapshot (fallback)"``.

    Raises:
        DataError: If neither live download nor snapshot loading succeeds.
    """
    if offline:
        logger.info("Offline mode enabled; loading snapshot from '%s'.", snapshot_path)
        return load_snapshot(snapshot_path, tickers, start, end), "Local snapshot (offline)"

    end_exclusive = (date.fromisoformat(end) + timedelta(days=1)).isoformat()
    try:
        import yfinance as yf

        logger.info(
            "Downloading adjusted prices for %s (%s -> %s) from Yahoo Finance.",
            list(tickers),
            start,
            end,
        )
        raw = yf.download(
            list(tickers),
            start=start,
            end=end_exclusive,
            auto_adjust=True,
            progress=False,
        )
        extracted = _extract_price_frame(raw, tickers)
        cleaned = clean_prices(extracted, tickers)

        if save_snapshot:
            out_path = Path(snapshot_path)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            cleaned.to_csv(out_path)
            logger.info("Saved %d price rows to snapshot '%s'.", len(cleaned), out_path)
        return cleaned, "Yahoo Finance (live)"
    except Exception as exc:
        logger.warning(
            "Live Yahoo Finance fetch failed (%s). Falling back to snapshot '%s'.",
            exc,
            snapshot_path,
        )
        return (
            load_snapshot(snapshot_path, tickers, start, end),
            "Local snapshot (fallback)",
        )


def compute_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """Compute daily simple percentage returns: ``r_t = P_t / P_{t-1} - 1``.

    Args:
        prices: Cleaned price DataFrame indexed by date.

    Returns:
        DataFrame of simple daily returns with length ``len(prices) - 1``.

    Raises:
        DataError: If prices has fewer than 2 rows or returns are empty.
    """
    if prices is None or len(prices) < 2:
        raise DataError("At least 2 price rows are required to compute returns.")
    returns = prices.pct_change().dropna(how="any")
    if returns.empty:
        raise DataError("Computed returns DataFrame is empty.")
    return returns
