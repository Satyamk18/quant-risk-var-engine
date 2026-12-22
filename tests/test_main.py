"""End-to-end smoke tests for main.py CLI entry point (offline, no network)."""

from __future__ import annotations

from pathlib import Path

from main import main


def test_main_offline_generates_all_outputs(tmp_path: Path) -> None:
    rc = main(
        [
            "--offline",
            "--simulations",
            "5000",
            "--output-dir",
            str(tmp_path),
        ]
    )
    assert rc == 0
    expected_files = {
        "summary.csv",
        "backtest.csv",
        "var_distribution.png",
        "rolling_backtest.png",
        "corr_spike.png",
    }
    produced = {p.name for p in tmp_path.iterdir()}
    assert expected_files.issubset(produced)


def test_main_invalid_weights_returns_nonzero(tmp_path: Path) -> None:
    rc = main(
        [
            "--offline",
            "--weights",
            "0.5,0.5,0.5",
            "--output-dir",
            str(tmp_path),
        ]
    )
    assert rc == 1
