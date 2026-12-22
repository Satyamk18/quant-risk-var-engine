"""Configuration dataclass, validation, and CLI argument parsing."""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass, field
from datetime import date
from typing import Sequence


@dataclass(frozen=True)
class Config:
    """Immutable configuration for the portfolio VaR and stress-testing engine.

    Attributes:
        tickers: Equity ticker symbols ordered consistently with ``weights``.
        weights: Portfolio weights summing to 1.0 (daily rebalancing assumed).
        portfolio_value: Portfolio notional value in USD (positive).
        start: Inclusive start date in ISO format (YYYY-MM-DD).
        end: Inclusive end date in ISO format (YYYY-MM-DD).
        conf_levels: Confidence levels in (0, 1), e.g. (0.95, 0.99).
        backtest_window: Rolling window length in trading days for backtesting.
        mc_simulations: Number of Monte Carlo scenarios to simulate.
        seed: Random seed for reproducible Monte Carlo simulations.
        corr_spike_rho: Target off-diagonal pairwise correlation for stress test.
        scenario_shocks: Mapping of scenario name to per-ticker shock tuple
            (fractional simple returns, e.g. -0.08 means -8%).
        snapshot_path: Local CSV cache path for cleaned adjusted close prices.
        output_dir: Directory where CSV summaries and PNG plots are written.
        offline: If True, skip live Yahoo Finance download and load snapshot.
    """

    tickers: tuple[str, ...] = ("AAPL", "GOOGL", "MSFT")
    weights: tuple[float, ...] = (0.40, 0.35, 0.25)
    portfolio_value: float = 1_000_000.0
    start: str = "2019-01-01"
    end: str = "2024-12-31"
    conf_levels: tuple[float, ...] = (0.95, 0.99)
    backtest_window: int = 250
    mc_simulations: int = 500_000
    seed: int = 42
    corr_spike_rho: float = 0.85
    scenario_shocks: dict[str, tuple[float, ...]] = field(
        default_factory=lambda: {
            "2008-style equity shock": (-0.08, -0.07, -0.06),
            "Tech drawdown": (-0.10, -0.10, -0.10),
        }
    )
    snapshot_path: str = "data/prices_snapshot.csv"
    output_dir: str = "outputs"
    offline: bool = False

    def validate(self) -> None:
        """Validate all configuration invariants.

        Raises:
            ValueError: If any parameter violates its domain constraint.
        """
        k = len(self.tickers)
        if k == 0:
            raise ValueError("At least one ticker must be provided.")
        if len(set(self.tickers)) != k:
            raise ValueError(f"Tickers must be unique, got: {self.tickers}")
        if len(self.weights) != k:
            raise ValueError(
                f"Number of weights ({len(self.weights)}) must match "
                f"number of tickers ({k})."
            )
        if any(not math.isfinite(w) for w in self.weights):
            raise ValueError("All weights must be finite numbers.")
        if abs(sum(self.weights) - 1.0) > 1e-8:
            raise ValueError(
                f"Weights must sum to 1.0 (tolerance 1e-8), got {sum(self.weights):.10f}."
            )
        if not math.isfinite(self.portfolio_value) or self.portfolio_value <= 0:
            raise ValueError(
                f"portfolio_value must be finite and positive, got {self.portfolio_value}."
            )
        if not self.conf_levels:
            raise ValueError("At least one confidence level must be provided.")
        for conf in self.conf_levels:
            if not math.isfinite(conf) or not (0.0 < conf < 1.0):
                raise ValueError(
                    f"Confidence level must lie in (0, 1), got {conf}."
                )

        try:
            start_dt = date.fromisoformat(self.start)
            end_dt = date.fromisoformat(self.end)
        except ValueError as exc:
            raise ValueError(
                f"start ({self.start!r}) and end ({self.end!r}) must be YYYY-MM-DD."
            ) from exc
        if start_dt >= end_dt:
            raise ValueError(
                f"start date ({self.start}) must be strictly before end date ({self.end})."
            )

        if self.backtest_window < 30:
            raise ValueError(
                f"backtest_window must be >= 30, got {self.backtest_window}."
            )
        if self.mc_simulations < 1000:
            raise ValueError(
                f"mc_simulations must be >= 1000, got {self.mc_simulations}."
            )

        if not math.isfinite(self.corr_spike_rho):
            raise ValueError(
                f"corr_spike_rho must be finite, got {self.corr_spike_rho}."
            )
        if k >= 2:
            lower = -1.0 / (k - 1)
            if not (lower < self.corr_spike_rho <= 1.0):
                raise ValueError(
                    f"corr_spike_rho must be in ({lower:.4f}, 1.0] for {k} assets "
                    f"to keep the correlation matrix positive semi-definite, "
                    f"got {self.corr_spike_rho}."
                )
        elif not (-1.0 <= self.corr_spike_rho <= 1.0):
            raise ValueError(
                f"corr_spike_rho must be in [-1, 1], got {self.corr_spike_rho}."
            )

        for name, shocks in self.scenario_shocks.items():
            if len(shocks) != k:
                raise ValueError(
                    f"Scenario '{name}' has {len(shocks)} shocks, expected {k} "
                    f"to match tickers {self.tickers}. Pass matching shocks with --shocks."
                )
            if any(not math.isfinite(s) for s in shocks):
                raise ValueError(
                    f"Scenario '{name}' contains non-finite shock value(s): {shocks}."
                )


def _parse_float_tuple(raw: str) -> tuple[float, ...]:
    """Parse a comma-separated string of floats."""
    return tuple(float(x.strip()) for x in raw.split(",") if x.strip())


def _parse_str_tuple(raw: str) -> tuple[str, ...]:
    """Parse a comma-separated string of uppercase ticker symbols."""
    return tuple(x.strip().upper() for x in raw.split(",") if x.strip())


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser."""
    defaults = Config()
    parser = argparse.ArgumentParser(
        description="Portfolio Value-at-Risk (VaR) & Stress Testing Engine"
    )
    parser.add_argument(
        "--tickers",
        type=_parse_str_tuple,
        default=defaults.tickers,
        help="Comma-separated ticker symbols (default: AAPL,GOOGL,MSFT)",
    )
    parser.add_argument(
        "--weights",
        type=_parse_float_tuple,
        default=defaults.weights,
        help="Comma-separated portfolio weights summing to 1 (default: 0.40,0.35,0.25)",
    )
    parser.add_argument(
        "--value",
        type=float,
        default=defaults.portfolio_value,
        help="Portfolio value in USD (default: 1000000)",
    )
    parser.add_argument(
        "--start",
        type=str,
        default=defaults.start,
        help="Inclusive start date YYYY-MM-DD (default: 2019-01-01)",
    )
    parser.add_argument(
        "--end",
        type=str,
        default=defaults.end,
        help="Inclusive end date YYYY-MM-DD (default: 2024-12-31)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=defaults.seed,
        help="Random seed for Monte Carlo simulation (default: 42)",
    )
    parser.add_argument(
        "--simulations",
        type=int,
        default=defaults.mc_simulations,
        help="Number of Monte Carlo simulations (default: 500000)",
    )
    parser.add_argument(
        "--window",
        type=int,
        default=defaults.backtest_window,
        help="Rolling historical VaR backtest window in trading days (default: 250)",
    )
    parser.add_argument(
        "--rho",
        type=float,
        default=defaults.corr_spike_rho,
        help="Pairwise correlation for correlation spike scenario (default: 0.85)",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        default=defaults.offline,
        help="Load cached prices snapshot instead of downloading from Yahoo Finance",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=defaults.output_dir,
        help="Directory to save CSV summaries and plots (default: outputs)",
    )
    parser.add_argument(
        "--snapshot-path",
        type=str,
        default=defaults.snapshot_path,
        help="Path to CSV price snapshot cache (default: data/prices_snapshot.csv)",
    )
    parser.add_argument(
        "--shocks",
        type=_parse_float_tuple,
        default=None,
        help="Optional comma-separated fractional 1-day shocks aligned to --tickers (use '=' for negative values, e.g. --shocks=-0.08,-0.06)",
    )
    return parser


def parse_args(argv: Sequence[str] | None = None) -> Config:
    """Parse CLI arguments into a validated ``Config`` object.

    Args:
        argv: Argument list (defaults to ``sys.argv[1:]`` when None).

    Returns:
        A validated ``Config`` instance.
    """
    args = build_parser().parse_args(argv)
    defaults = Config()
    scenario_shocks = (
        {"Custom shock": args.shocks}
        if args.shocks is not None
        else dict(defaults.scenario_shocks)
    )
    config = Config(
        tickers=args.tickers,
        weights=args.weights,
        portfolio_value=args.value,
        start=args.start,
        end=args.end,
        backtest_window=args.window,
        mc_simulations=args.simulations,
        seed=args.seed,
        corr_spike_rho=args.rho,
        scenario_shocks=scenario_shocks,
        snapshot_path=args.snapshot_path,
        output_dir=args.output_dir,
        offline=args.offline,
    )
    config.validate()
    return config
