"""Unit tests for config.py validation and CLI parsing."""

from __future__ import annotations

import pytest

from config import Config, parse_args


def test_default_config_validates() -> None:
    cfg = Config()
    cfg.validate()
    assert cfg.tickers == ("AAPL", "GOOGL", "MSFT")
    assert sum(cfg.weights) == pytest.approx(1.0)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"weights": (0.5, 0.5)},  # length mismatch
        {"weights": (0.4, 0.4, 0.4)},  # does not sum to 1
        {"conf_levels": (0.95, 1.0)},  # conf == 1
        {"conf_levels": (0.0, 0.95)},  # conf == 0
        {"portfolio_value": 0.0},
        {"portfolio_value": -1000.0},
        {"start": "2024-01-01", "end": "2024-01-01"},
        {"start": "2025-01-01", "end": "2024-01-01"},
        {"backtest_window": 29},
        {"mc_simulations": 500},
        {"corr_spike_rho": 1.2},
        {"corr_spike_rho": -0.5},  # boundary -1/(3-1) is excluded
        {"corr_spike_rho": float("nan")},
        {"portfolio_value": float("inf")},
        {"weights": (float("nan"), 0.5, 0.5)},
        {"scenario_shocks": {"bad": (-0.1, -0.1)}},  # shock length mismatch
        {"scenario_shocks": {"bad_nan": (-0.1, float("nan"), -0.1)}},
    ],
)
def test_invalid_config_raises(kwargs: dict) -> None:
    cfg = Config(**kwargs)
    with pytest.raises(ValueError):
        cfg.validate()


def test_cli_overrides_parse() -> None:
    cfg = parse_args(
        [
            "--weights",
            "0.5,0.3,0.2",
            "--value",
            "2000000",
            "--seed",
            "99",
            "--simulations",
            "2000",
            "--window",
            "100",
            "--rho",
            "0.9",
            "--offline",
            "--output-dir",
            "custom_out",
        ]
    )
    assert cfg.weights == (0.5, 0.3, 0.2)
    assert cfg.portfolio_value == 2_000_000.0
    assert cfg.seed == 99
    assert cfg.mc_simulations == 2000
    assert cfg.backtest_window == 100
    assert cfg.corr_spike_rho == 0.9
    assert cfg.offline is True
    assert cfg.output_dir == "custom_out"


def test_cli_custom_tickers_mismatched_default_shocks_raises() -> None:
    with pytest.raises(ValueError, match="--shocks"):
        parse_args(["--tickers", "AAPL,MSFT", "--weights", "0.5,0.5"])


def test_cli_custom_tickers_with_matching_shocks() -> None:
    cfg = parse_args(
        [
            "--tickers",
            "AAPL,MSFT",
            "--weights",
            "0.6,0.4",
            "--shocks=-0.08,-0.06",
        ]
    )
    assert cfg.tickers == ("AAPL", "MSFT")
    assert cfg.weights == (0.6, 0.4)
    assert cfg.scenario_shocks == {"Custom shock": (-0.08, -0.06)}
