"""Console reporting, CSV exports, and headless matplotlib plots."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd

from config import Config
from scenarios import BacktestResult


def build_var_table(results: dict[str, dict[float, float]]) -> pd.DataFrame:
    """Build a tidy DataFrame of VaR/ES metrics (rows = methods, cols = confidence levels)."""
    df = pd.DataFrame.from_dict(results, orient="index")
    df = df.reindex(sorted(df.columns), axis=1)
    df.columns = [f"{c * 100:.0f}%" for c in df.columns]
    df.index.name = "Metric"
    return df


def build_scenario_table(
    scenario_pnls: dict[str, tuple[tuple[float, ...], float]],
    portfolio_value: float,
) -> pd.DataFrame:
    """Build a DataFrame of stress scenario P&Ls in USD and percentage of portfolio value."""
    rows = []
    for name, (shocks, pnl) in scenario_pnls.items():
        shock_str = "/".join(f"{s * 100:+.0f}%" for s in shocks)
        if all(s == shocks[0] for s in shocks):
            shock_str = f"all {shocks[0] * 100:+.0f}%"
        rows.append(
            {
                "Scenario": name,
                "Shocks": shock_str,
                "PnL ($)": float(pnl),
                "PnL (%)": float(pnl / portfolio_value * 100.0),
            }
        )
    return pd.DataFrame(rows)


def build_corr_table(
    baseline: dict[float, float],
    stressed: dict[float, float],
) -> pd.DataFrame:
    """Build a comparison table for baseline vs correlation-spike Parametric VaR."""
    confs = sorted(baseline.keys())
    data = {
        f"{c * 100:.0f}%": [
            baseline[c],
            stressed[c],
            (stressed[c] - baseline[c]) / baseline[c] * 100.0 if baseline[c] > 0 else 0.0,
        ]
        for c in confs
    }
    df = pd.DataFrame(data, index=["Baseline VaR ($)", "Stressed VaR ($)", "Increase (%)"])
    df.index.name = "Metric"
    return df


def print_summary(
    config: Config,
    data_source: str,
    first_date: str,
    last_date: str,
    n_returns: int,
    var_table: pd.DataFrame,
    scenario_table: pd.DataFrame,
    corr_table: pd.DataFrame,
    backtests: dict[float, tuple[BacktestResult, tuple[float, float]]],
    baseline_corr: pd.DataFrame,
) -> None:
    """Print an easy-to-interpret summary report to stdout."""
    weights_str = " ".join(f"{t} {w * 100:.0f}%" for t, w in zip(config.tickers, config.weights))
    sep = "=" * 68
    print(sep)
    print("QUANT RISK REPORT")
    print(f"Portfolio: ${config.portfolio_value:,.0f} | {weights_str}")
    print(f"Data: {data_source} | {first_date} -> {last_date} | {n_returns:,} daily returns")
    print(
        f"Horizon: 1 day | Seed: {config.seed} | MC simulations: {config.mc_simulations:,}"
    )
    print("Convention: VaR/ES are positive $ losses; scenario P&L is signed.")
    print(sep)

    print("\n1-DAY VALUE-AT-RISK ($ loss)")
    formatted_var = var_table.map(lambda x: f"{x:,.0f}")
    print(formatted_var.to_string())

    print("\nSTRESS SCENARIOS (P&L, $)")
    for _, row in scenario_table.iterrows():
        label = f"{row['Scenario']} ({row['Shocks']})"
        print(f"{label:<42} {row['PnL ($)']:>12,.0f}   ({row['PnL (%)']:+.2f}%)")

    print(f"\nCORRELATION SPIKE (rho = {config.corr_spike_rho:.2f}, vols unchanged)")
    corr_display = corr_table.copy()
    for col in corr_display.columns:
        corr_display[col] = [
            f"{corr_table.loc['Baseline VaR ($)', col]:,.0f}",
            f"{corr_table.loc['Stressed VaR ($)', col]:,.0f}",
            f"{corr_table.loc['Increase (%)', col]:+.2f}%",
        ]
    print(corr_display.to_string())

    print("\nBASELINE SAMPLE CORRELATION MATRIX")
    print(baseline_corr.round(4).to_string())

    print(f"\nROLLING BACKTEST ({config.backtest_window}d historical VaR, no look-ahead)")
    for conf in sorted(backtests.keys()):
        bt, (lr_stat, p_val) = backtests[conf]
        expected_days = bt.n_tested * bt.expected_rate
        print(
            f"{conf * 100:.0f}%: tested {bt.n_tested:,} days | breaches {bt.n_breaches} | "
            f"rate {bt.breach_rate * 100:.2f}% (expected {bt.expected_rate * 100:.2f}%, "
            f"~{expected_days:.1f} days) | Kupiec LR = {lr_stat:.3f}, p = {p_val:.3f}"
        )
    print(sep)


def save_csvs(
    output_dir: str | Path,
    var_table: pd.DataFrame,
    scenario_table: pd.DataFrame,
    corr_table: pd.DataFrame,
    backtests: dict[float, tuple[BacktestResult, tuple[float, float]]],
) -> None:
    """Persist summary metrics and rolling backtest time series as CSV files."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    summary_rows: list[dict[str, object]] = []
    for metric, row in var_table.iterrows():
        for col, val in row.items():
            summary_rows.append({"Section": "VaR/ES", "Metric": f"{metric} ({col})", "Value": float(val)})
    for _, row in scenario_table.iterrows():
        summary_rows.append(
            {"Section": "Stress Scenario", "Metric": f"{row['Scenario']} ($)", "Value": float(row["PnL ($)"])}
        )
    for metric, row in corr_table.iterrows():
        for col, val in row.items():
            summary_rows.append(
                {"Section": "Correlation Spike", "Metric": f"{metric} ({col})", "Value": float(val)}
            )
    for conf, (bt, (lr_stat, p_val)) in sorted(backtests.items()):
        pct = f"{conf * 100:.0f}%"
        summary_rows.extend(
            [
                {"Section": "Backtest", "Metric": f"Tested days ({pct})", "Value": bt.n_tested},
                {"Section": "Backtest", "Metric": f"Breaches ({pct})", "Value": bt.n_breaches},
                {"Section": "Backtest", "Metric": f"Breach rate ({pct})", "Value": bt.breach_rate},
                {"Section": "Backtest", "Metric": f"Kupiec LR ({pct})", "Value": lr_stat},
                {"Section": "Backtest", "Metric": f"Kupiec p-value ({pct})", "Value": p_val},
            ]
        )

    pd.DataFrame(summary_rows).to_csv(out / "summary.csv", index=False)

    # Save primary backtest series (95% if available, else lowest conf) plus any others
    bt_frames: list[pd.DataFrame] = []
    for conf in sorted(backtests.keys()):
        bt, _ = backtests[conf]
        pct = f"{conf * 100:.0f}"
        if not bt_frames:
            bt_frames.append(bt.loss.rename("daily_loss_usd").to_frame())
        bt_frames.append(
            pd.DataFrame(
                {
                    f"var_{pct}_usd": bt.var,
                    f"breach_{pct}": bt.breaches,
                }
            )
        )
    if bt_frames:
        pd.concat(bt_frames, axis=1).to_csv(out / "backtest.csv")


def plot_distribution_with_var(
    port_ret: pd.Series,
    value: float,
    var_by_method: dict[str, dict[float, float]],
    path: str | Path,
) -> None:
    """Plot histogram of daily portfolio P&L ($) with VaR threshold lines."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    pnl = port_ret.to_numpy(dtype=float) * value

    fig, ax = plt.subplots(figsize=(10, 5.5))
    ax.hist(pnl, bins=60, color="#4C78A8", alpha=0.65, edgecolor="white", linewidth=0.4, label="Daily P&L")

    styles = [
        ("Historical", 0.95, "#E45756", "--", "Hist 95% VaR"),
        ("Historical", 0.99, "#B22222", "-", "Hist 99% VaR"),
        ("Parametric", 0.95, "#F58518", "--", "Param 95% VaR"),
        ("Parametric", 0.99, "#8B4513", ":", "Param 99% VaR"),
    ]
    for method, conf, color, ls, label in styles:
        if method in var_by_method and conf in var_by_method[method]:
            val = var_by_method[method][conf]
            ax.axvline(-val, color=color, linestyle=ls, linewidth=1.8, label=f"{label}: -${val:,.0f}")

    ax.set_title("Daily Portfolio P&L Distribution with 1-Day VaR Thresholds")
    ax.set_xlabel("Daily Portfolio P&L (USD)")
    ax.set_ylabel("Frequency (Trading Days)")
    ax.xaxis.set_major_formatter(mticker.StrMethodFormatter("${x:,.0f}"))
    ax.legend(loc="upper left", fontsize=8.5, framealpha=0.92)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def plot_backtest(
    bt: BacktestResult,
    conf: float,
    path: str | Path,
) -> None:
    """Plot daily portfolio loss, rolling historical VaR, and exceedance markers."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)

    tested = bt.var.notna()
    dates = bt.loss.index[tested]
    loss = bt.loss[tested]
    var_line = bt.var[tested]
    breach_mask = bt.breaches[tested]

    fig, ax = plt.subplots(figsize=(11, 5.5))
    ax.plot(dates, loss, color="#6E7F91", linewidth=0.75, alpha=0.85, label="Daily Loss ($)")
    ax.plot(dates, var_line, color="#1F77B4", linewidth=1.6, label=f"Rolling {conf * 100:.0f}% Historical VaR ($)")
    ax.scatter(
        dates[breach_mask],
        loss[breach_mask],
        color="#D62728",
        s=22,
        zorder=5,
        label=f"Breaches ({bt.n_breaches})",
    )

    ax.axhline(0.0, color="black", linewidth=0.6, alpha=0.4)
    ax.set_title(
        f"Rolling {conf * 100:.0f}% Historical VaR Backtest — "
        f"{bt.n_breaches} Breaches / {bt.n_tested} Days ({bt.breach_rate * 100:.2f}%, "
        f"Expected {bt.expected_rate * 100:.2f}%)"
    )
    ax.set_xlabel("Date")
    ax.set_ylabel("Loss / VaR (USD)")
    ax.yaxis.set_major_formatter(mticker.StrMethodFormatter("${x:,.0f}"))
    ax.legend(loc="upper left", fontsize=9, framealpha=0.92)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def plot_corr_spike(
    corr_table: pd.DataFrame,
    rho: float,
    path: str | Path,
) -> None:
    """Plot grouped bar chart comparing baseline vs correlation-spike Parametric VaR."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)

    labels = list(corr_table.columns)
    baseline = [float(corr_table.loc["Baseline VaR ($)", c]) for c in labels]
    stressed = [float(corr_table.loc["Stressed VaR ($)", c]) for c in labels]

    x = np.arange(len(labels))
    width = 0.34

    fig, ax = plt.subplots(figsize=(7.5, 5))
    bars1 = ax.bar(x - width / 2, baseline, width, label="Baseline Parametric VaR", color="#4C78A8")
    bars2 = ax.bar(x + width / 2, stressed, width, label=f"Stressed VaR (rho = {rho:.2f})", color="#E45756")

    for bars in (bars1, bars2):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"${h:,.0f}",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 4),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=9,
            )

    ax.set_title(f"Parametric VaR: Baseline vs Correlation Spike (rho = {rho:.2f})")
    ax.set_xlabel("Confidence Level")
    ax.set_ylabel("1-Day VaR Loss (USD)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.yaxis.set_major_formatter(mticker.StrMethodFormatter("${x:,.0f}"))
    ax.legend(loc="upper left", fontsize=9)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
