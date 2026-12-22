"""Minimal, optional Streamlit dashboard for the Quant Risk Mini-Project.

Presentation layer only: delegates all calculations and chart generation to
``ui_adapter.py``, which reuses the unchanged backend modules.

Run locally:
    pip install -r requirements-ui.txt
    streamlit run app.py
"""

from __future__ import annotations

import math
import tempfile

import pandas as pd
import streamlit as st

from config import Config
from data import DataError
from ui_adapter import (
    POPULAR_TICKERS,
    default_shocks_for_tickers,
    extract_tickers_from_selection,
    load_market_data,
    normalize_weights,
    render_plots,
    run_risk_analysis,
    summary_csv_bytes,
    ticker_option_label,
)

st.set_page_config(
    page_title="Quant Risk — Portfolio VaR & Stress Testing",
    layout="wide",
)


@st.cache_data(show_spinner="Loading market data...")
def _cached_load_data(
    tickers: tuple[str, ...],
    start: str,
    end: str,
    snapshot_path: str,
    offline: bool,
) -> tuple[pd.DataFrame, pd.DataFrame, str]:
    return load_market_data(tickers, start, end, snapshot_path, offline)


def _initial_int_weights(tickers: tuple[str, ...], defaults: Config) -> list[int]:
    """Return default integer percent weights summing to exactly 100."""
    if tickers == defaults.tickers:
        return [int(round(w * 100)) for w in defaults.weights]
    n = len(tickers)
    base = 100 // n
    rem = 100 - base * n
    return [base + (1 if i < rem else 0) for i in range(n)]


def _auto_balance_state(tickers: tuple[str, ...]) -> None:
    """Scale current slider weights in session_state to sum to exactly 100."""
    raw = [int(st.session_state.get(f"w_{t}", 0)) for t in tickers]
    norm = normalize_weights(raw)
    rounded = [int(round(w * 100)) for w in norm]
    rounded[-1] += 100 - sum(rounded)
    for t, val in zip(tickers, rounded):
        st.session_state[f"w_{t}"] = max(0, min(100, val))


def main() -> None:
    defaults = Config()

    st.title("Portfolio VaR & Stress Testing Dashboard")
    st.caption(
        "Interactive 1-day Value-at-Risk (VaR), Expected Shortfall, and stress-testing engine "
        "for US equity portfolios. VaR/ES are reported as positive USD losses; scenario P&L is signed."
    )

    with st.sidebar:
        st.header("Portfolio Settings")
        source_choice = st.radio(
            "Market Data Source",
            options=["Offline snapshot", "Live Yahoo Finance"],
            index=0,
            help="Offline snapshot loads data/prices_snapshot.csv instantaneously.",
        )
        offline = source_choice == "Offline snapshot"

        all_options = [ticker_option_label(t) for t in POPULAR_TICKERS]
        default_labels = [ticker_option_label(t) for t in defaults.tickers]
        selected_labels = st.multiselect(
            "Select Stocks (search by ticker or company)",
            options=all_options,
            default=default_labels,
            placeholder="Type e.g. NVDA, Apple, JPM, SPY...",
            help="Type a ticker or company name to filter. Custom tickers require Live Yahoo Finance mode.",
        )
        custom_tickers_raw = st.text_input(
            "Add other ticker(s) (optional)",
            value="",
            placeholder="e.g. PLTR, SNOW",
            help="Comma-separated symbols not listed above.",
        )
        try:
            tickers = extract_tickers_from_selection(
                selected_labels, custom_tickers_raw, min_count=2
            )
        except ValueError as exc:
            st.error(str(exc))
            return

        if offline and not set(tickers).issubset(set(defaults.tickers)):
            st.warning(
                "Offline snapshot only contains AAPL, GOOGL, MSFT. "
                "Switch Market Data Source to **Live Yahoo Finance** to load custom tickers."
            )
            return

        portfolio_value = st.number_input(
            "Portfolio Value ($)",
            min_value=100_000.0,
            max_value=50_000_000.0,
            value=float(defaults.portfolio_value),
            step=100_000.0,
            format="%.0f",
        )

        st.subheader("Weights (must sum to 100%)")
        init_weights = _initial_int_weights(tickers, defaults)
        if st.session_state.get("last_tickers") != tickers:
            for t, init_val in zip(tickers, init_weights):
                st.session_state[f"w_{t}"] = init_val
            st.session_state["last_tickers"] = tickers

        raw_w = [
            st.slider(t, min_value=0, max_value=100, step=1, key=f"w_{t}")
            for t in tickers
        ]
        total_pct = int(sum(raw_w))

        if total_pct == 100:
            st.success(f"Total weight: {total_pct}%")
        else:
            st.error(f"Weights must sum to 100% (currently {total_pct}%).")
            st.button(
                "Auto-balance to 100%",
                on_click=_auto_balance_state,
                args=(tickers,),
                disabled=(total_pct == 0),
                use_container_width=True,
            )
            return

        weights = tuple(w / 100.0 for w in raw_w)

        st.divider()
        st.subheader("Stress Scenarios & Parameters")
        k = len(tickers)
        rho_min = math.ceil((-1.0 / (k - 1) + 0.01) * 100.0) / 100.0
        rho = st.slider(
            "Correlation Spike (rho)",
            min_value=float(rho_min),
            max_value=1.00,
            value=float(max(rho_min, min(1.0, defaults.corr_spike_rho))),
            step=0.05,
        )

        base_shocks = default_shocks_for_tickers(tickers)
        shock_options = list(base_shocks.keys())
        preset_options = ["Default scenarios"] + (
            ["Tech drawdown (-10%)"] if "Tech drawdown" in shock_options else []
        ) + ["Custom"]
        shock_preset = st.selectbox("Shock Preset", options=preset_options)

        if shock_preset == "Custom":
            custom_shocks = tuple(
                st.slider(
                    f"{t} 1-day shock (%)",
                    min_value=-30.0,
                    max_value=10.0,
                    value=-8.0,
                    step=0.5,
                    key=f"shock_{t}",
                )
                / 100.0
                for t in tickers
            )
            scenario_shocks = {
                **base_shocks,
                "Custom shock": custom_shocks,
            }
        elif shock_preset == "Tech drawdown (-10%)":
            scenario_shocks = {"Tech drawdown": tuple(-0.10 for _ in tickers)}
        else:
            scenario_shocks = base_shocks

        backtest_window = st.slider(
            "Rolling Backtest Window (days)",
            min_value=60,
            max_value=500,
            value=int(defaults.backtest_window),
            step=10,
        )

        mc_sims = st.selectbox(
            "Monte Carlo Simulations",
            options=[50_000, 100_000, 500_000],
            index=1,
            format_func=lambda x: f"{x:,}",
            help="500,000 matches the CLI default exactly; 100,000 updates faster.",
        )
        seed = int(
            st.number_input(
                "Random Seed", min_value=0, max_value=100_000, value=defaults.seed, step=1
            )
        )

    config = Config(
        tickers=tickers,
        weights=weights,
        portfolio_value=float(portfolio_value),
        start=defaults.start,
        end=defaults.end,
        conf_levels=defaults.conf_levels,
        backtest_window=int(backtest_window),
        mc_simulations=int(mc_sims),
        seed=seed,
        corr_spike_rho=float(rho),
        scenario_shocks=scenario_shocks,
        snapshot_path=defaults.snapshot_path,
        offline=offline,
    )

    try:
        prices, returns, data_source = _cached_load_data(
            config.tickers,
            config.start,
            config.end,
            config.snapshot_path,
            config.offline,
        )
        report = run_risk_analysis(config, prices, returns, data_source)
    except (DataError, ValueError) as exc:
        st.error(f"Error: {exc}")
        return

    if report.data_source == "Local snapshot (fallback)":
        st.warning(
            "Live Yahoo Finance fetch failed — displaying cached snapshot data instead."
        )

    st.caption(
        f"Portfolio: **{' / '.join(f'{t} {w*100:.0f}%' for t, w in zip(config.tickers, config.weights))}** "
        f"| Data: **{report.data_source}** | {report.first_date} → {report.last_date} "
        f"| {report.n_returns:,} daily returns | Seed: `{config.seed}` "
        f"| MC Simulations: `{config.mc_simulations:,}`"
    )

    # Top KPI Strip
    bt_95, (_, p_95) = report.backtests[0.95]
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("1-Day 95% Hist VaR", f"${report.var_table.loc['Historical', '95%']:,.0f}")
    k2.metric("1-Day 95% Param VaR", f"${report.var_table.loc['Parametric', '95%']:,.0f}")
    k3.metric("1-Day 99% Hist VaR", f"${report.var_table.loc['Historical', '99%']:,.0f}")
    k4.metric(
        "95% Backtest Breaches",
        f"{bt_95.n_breaches} / {bt_95.n_tested}",
        delta=f"{bt_95.breach_rate * 100:.2f}% (Kupiec p={p_95:.3f})",
        delta_color="off",
    )

    with tempfile.TemporaryDirectory() as tmp_dir:
        plot_paths = render_plots(report, tmp_dir)

        tab_var, tab_stress, tab_bt = st.tabs(
            ["VaR & ES Overview", "Stress Tests & Correlation", "Rolling Backtest"]
        )

        with tab_var:
            st.subheader("1-Day Value-at-Risk & Expected Shortfall ($ loss)")
            st.dataframe(
                report.var_table.style.format("${:,.0f}"),
                use_container_width=True,
            )
            st.image(str(plot_paths["distribution"]), use_container_width=True)
            st.download_button(
                label="Download summary.csv",
                data=summary_csv_bytes(report),
                file_name="summary.csv",
                mime="text/csv",
            )

        with tab_stress:
            st.subheader("Deterministic Stress Scenarios (Signed P&L)")
            st.dataframe(
                report.scenario_table.style.format(
                    {"PnL ($)": "${:,.0f}", "PnL (%)": "{:+.2f}%"}
                ),
                use_container_width=True,
                hide_index=True,
            )

            col_left, col_right = st.columns(2)
            with col_left:
                st.subheader(f"Correlation Spike (rho = {config.corr_spike_rho:.2f})")
                formatted_corr = report.corr_table.copy()
                for col in formatted_corr.columns:
                    formatted_corr[col] = [
                        f"${report.corr_table.loc['Baseline VaR ($)', col]:,.0f}",
                        f"${report.corr_table.loc['Stressed VaR ($)', col]:,.0f}",
                        f"{report.corr_table.loc['Increase (%)', col]:+.2f}%",
                    ]
                st.dataframe(formatted_corr, use_container_width=True)

            with col_right:
                st.subheader("Baseline Sample Correlation Matrix")
                st.dataframe(
                    report.baseline_corr.style.format("{:.4f}"),
                    use_container_width=True,
                )

            st.image(str(plot_paths["corr_spike"]), use_container_width=True)

        with tab_bt:
            st.subheader(
                f"Rolling {config.backtest_window}-Day Historical VaR Backtest (No Look-Ahead)"
            )
            rows = []
            for conf in sorted(report.backtests.keys()):
                bt, (lr_stat, p_val) = report.backtests[conf]
                rows.append(
                    {
                        "Confidence": f"{conf * 100:.0f}%",
                        "Tested Days": bt.n_tested,
                        "Breaches": bt.n_breaches,
                        "Breach Rate": f"{bt.breach_rate * 100:.2f}%",
                        "Expected Rate": f"{bt.expected_rate * 100:.2f}%",
                        "Kupiec LR": f"{lr_stat:.3f}",
                        "Kupiec p-value": f"{p_val:.3f}",
                    }
                )
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
            st.image(str(plot_paths["backtest"]), use_container_width=True)


if __name__ == "__main__":
    main()
