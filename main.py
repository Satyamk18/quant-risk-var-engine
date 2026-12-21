"""CLI entry point wiring data, risk, scenarios, and reporting modules."""

from __future__ import annotations

import logging
import sys
from pathlib import Path

from config import parse_args
from data import DataError, compute_returns, fetch_prices
from reporting import (
    build_corr_table,
    build_scenario_table,
    build_var_table,
    plot_backtest,
    plot_corr_spike,
    plot_distribution_with_var,
    print_summary,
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
    correlation_spike_var,
    kupiec_pof,
    rolling_backtest,
    shock_pnl,
)


def main(argv: list[str] | None = None) -> int:
    """Run the portfolio VaR and stress-testing pipeline end-to-end."""
    logging.basicConfig(
        level=logging.WARNING,
        format="%(levelname)s [%(name)s]: %(message)s",
    )

    try:
        config = parse_args(argv)
        prices, data_source = fetch_prices(
            tickers=config.tickers,
            start=config.start,
            end=config.end,
            snapshot_path=config.snapshot_path,
            offline=config.offline,
        )
        returns = compute_returns(prices)

        w = list(config.weights)
        v = config.portfolio_value
        port = portfolio_returns(returns, w)
        cov = returns.cov().to_numpy(dtype=float)
        mu = returns.mean().to_numpy(dtype=float)
        baseline_corr = returns.corr()

        # Part A: VaR and Expected Shortfall across confidence levels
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

        # Part B: Stress scenarios
        scenario_pnls: dict[str, tuple[tuple[float, ...], float]] = {}
        for name, shocks in config.scenario_shocks.items():
            pnl = shock_pnl(w, shocks, v)
            scenario_pnls[name] = (shocks, pnl)

        corr_baseline: dict[float, float] = {}
        corr_stressed: dict[float, float] = {}
        for conf in config.conf_levels:
            corr_baseline[conf] = var_results["Parametric"][conf]
            corr_stressed[conf] = correlation_spike_var(
                cov=cov,
                weights=w,
                rho=config.corr_spike_rho,
                conf=conf,
                value=v,
            )

        # Scenario 4 (Bonus): Rolling historical VaR backtest + Kupiec POF test
        backtests = {}
        for conf in config.conf_levels:
            bt = rolling_backtest(
                port_ret=port,
                conf=conf,
                value=v,
                window=config.backtest_window,
            )
            kupiec = kupiec_pof(bt.n_breaches, bt.n_tested, bt.expected_rate)
            backtests[conf] = (bt, kupiec)

        # Reporting and artifacts
        var_table = build_var_table(var_results)
        scenario_table = build_scenario_table(scenario_pnls, v)
        corr_table = build_corr_table(corr_baseline, corr_stressed)

        first_date = returns.index.min().strftime("%Y-%m-%d")
        last_date = returns.index.max().strftime("%Y-%m-%d")

        print_summary(
            config=config,
            data_source=data_source,
            first_date=first_date,
            last_date=last_date,
            n_returns=len(returns),
            var_table=var_table,
            scenario_table=scenario_table,
            corr_table=corr_table,
            backtests=backtests,
            baseline_corr=baseline_corr,
        )

        out_dir = Path(config.output_dir)
        save_csvs(out_dir, var_table, scenario_table, corr_table, backtests)
        plot_distribution_with_var(port, v, var_results, out_dir / "var_distribution.png")

        primary_conf = 0.95 if 0.95 in backtests else sorted(backtests.keys())[0]
        plot_backtest(backtests[primary_conf][0], primary_conf, out_dir / "rolling_backtest.png")
        plot_corr_spike(corr_table, config.corr_spike_rho, out_dir / "corr_spike.png")

        print(f"Outputs saved to: {out_dir.resolve()}")
        return 0
    except (DataError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
