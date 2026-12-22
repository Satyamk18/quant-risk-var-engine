# Quant Risk Mini-Project: Portfolio VaR + Stress Testing

> **Live Interactive App:** https://quant-risk-var-engine.streamlit.app/ *(wakes up in ~15–20s if idle)*
> **GitHub Repository:** https://github.com/Satyamk18/quant-risk-var-engine
> **Quick Run (no internet needed):** `python main.py --offline` | `pytest -v tests` *(64/64 passing)*

## 1. Overview

This project implements a modular, reproducible risk engine for a 3-stock US equity portfolio (`AAPL`, `GOOGL`, `MSFT`, default notional `$1,000,000`, weights `40% / 35% / 25%`) using daily adjusted close prices from Yahoo Finance. It estimates 1-day Portfolio Value-at-Risk (VaR) and Expected Shortfall (ES / CVaR) at 95% and 99% confidence using Historical Simulation, Parametric (Variance–Covariance), and Monte Carlo methods. It also evaluates deterministic stress scenarios, a correlation-spike scenario (`rho = 0.85`), and a rolling 250-day Historical VaR breach backtest with Kupiec's POF test.

---

## 2. Quick Start

### Environment setup

```bash
python -m venv .venv
# Windows (PowerShell):
.\.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

pip install -r requirements.txt
```

### Run the risk engine end-to-end

```bash
python main.py
```

By default, `main.py` downloads daily adjusted close prices (`2019-01-01` to `2024-12-31` inclusive) from Yahoo Finance, caches them to `data/prices_snapshot.csv`, prints the summary report, and writes all CSVs and plots to `outputs/`.

### Run offline (using the cached snapshot)

```bash
python main.py --offline
```

### Run the unit test suite (no network required)

```bash
pytest -v tests
```

All **64 unit and smoke tests** pass offline (including an end-to-end CLI smoke test in `tests/test_main.py`).

### Optional: Interactive Dashboard (UI)

A minimal Streamlit dashboard (`app.py`) is included as a **separate, optional layer** over the CLI backend via `ui_adapter.py`. Core CLI runs and tests do not require Streamlit.

- **Live demo:** https://quant-risk-var-engine.streamlit.app/ *(deployed from the `deploy` branch, which adds `streamlit==1.69.0` to `requirements.txt`; `main` stays pure for core grading)*

```bash
pip install -r requirements-ui.txt
streamlit run app.py
```

The dashboard starts in **Offline snapshot** mode by default and includes:
- A searchable **ticker / company selector** (46 liquid US stocks & ETFs) plus an optional custom ticker input (live fetches never overwrite the cached default `AAPL, GOOGL, MSFT` snapshot).
- Dynamic weight sliders with **strict sum-to-100% validation** and a one-click **Auto-balance to 100%** button (weights automatically reset to balanced defaults whenever the selected tickers change).
- Interactive controls for portfolio value, correlation spike (`rho`), stress shock presets/sliders, rolling backtest window, Monte Carlo simulations, and random seed, plus a `summary.csv` download button.

### Optional CLI flags

| Flag | Default | Description |
|---|---|---|
| `--tickers` | `AAPL,GOOGL,MSFT` | Comma-separated ticker symbols |
| `--weights` | `0.40,0.35,0.25` | Comma-separated weights summing to 1.0 |
| `--value` | `1000000` | Portfolio notional value in USD |
| `--start` | `2019-01-01` | Inclusive start date (`YYYY-MM-DD`) |
| `--end` | `2024-12-31` | Inclusive end date (`YYYY-MM-DD`) |
| `--seed` | `42` | Random seed for Monte Carlo simulation |
| `--simulations` | `500000` | Number of Monte Carlo scenarios |
| `--window` | `250` | Rolling backtest window (trading days) |
| `--rho` | `0.85` | Pairwise correlation for correlation spike |
| `--shocks` | *(defaults)* | Optional fractional 1-day shocks aligned to `--tickers` (use `=` for negatives, e.g. `--shocks=-0.08,-0.06`) |
| `--offline` | `False` | Skip live Yahoo Finance fetch and use snapshot |
| `--output-dir` | `outputs` | Directory for CSVs and PNG plots |
| `--snapshot-path` | `data/prices_snapshot.csv` | Path to cached price snapshot |

### Generated outputs (`outputs/`)

- `summary.csv` — all VaR/ES figures, stress scenario P&Ls, correlation-spike comparison, and backtest / Kupiec statistics.
- `backtest.csv` — daily realized portfolio loss ($), rolling 95% & 99% Historical VaR ($), and breach flags.
- `var_distribution.png` — histogram of daily portfolio P&L ($) with Historical and Parametric VaR threshold lines.
- `rolling_backtest.png` — daily portfolio loss ($), rolling 250-day 95% Historical VaR, and breach markers.
- `corr_spike.png` — grouped bar chart comparing baseline vs correlation-spike (`rho = 0.85`) Parametric VaR.

---

## 3. Project Structure

```text
quant_risk_project/
├── main.py                  # Entry point: parses CLI config, wires modules, handles errors
├── config.py                # Frozen Config dataclass, validation rules, argparse CLI
├── data.py                  # Yahoo Finance download, snapshot cache, cleaning, returns
├── risk.py                  # Pure VaR and ES functions (no I/O or plotting)
├── scenarios.py             # Pure stress tests, correlation spike, backtest, Kupiec POF
├── reporting.py             # Console report, CSV export, headless matplotlib plots
├── ui_adapter.py            # Optional UI-agnostic adapter (no Streamlit imports)
├── app.py                   # Optional Streamlit dashboard (presentation only)
├── data/
│   └── prices_snapshot.csv  # Cached Yahoo Finance adjusted close prices (real data)
├── outputs/                 # Generated CSVs and PNG charts from the latest run
├── tests/
│   ├── conftest.py          # Seeded synthetic fixtures (tests only)
│   ├── test_config.py       # Config validation and CLI tests
│   ├── test_data.py         # Extraction, fallback, cleaning, return length tests
│   ├── test_main.py         # End-to-end CLI smoke tests (offline, error exit codes)
│   ├── test_risk.py         # VaR, ES, diversification, MC vs parametric, seed tests
│   ├── test_scenarios.py    # Exact shocks, corr spike, no-look-ahead backtest, Kupiec
│   └── test_ui_adapter.py   # UI adapter tests (no Streamlit server, no network)
├── requirements.txt         # Pinned core dependencies
├── requirements-ui.txt      # Optional Streamlit UI dependency
└── README.md                # Documentation, results, interpretation, limitations
```

---

## 4. Assumptions and Conventions

- **Simple returns:** Daily returns are computed as $r_t = P_t / P_{t-1} - 1$ (`prices.pct_change().dropna()`). Log returns are **not** used because they do not aggregate linearly across assets.
- **Portfolio aggregation & daily rebalancing:** Portfolio return is $r_p = w^T r$, assuming weights are rebalanced back to target (`40% / 35% / 25%`) at the end of every trading day.
- **Adjusted prices:** Daily prices are pulled with `auto_adjust=True` from Yahoo Finance so splits and dividends are reflected.
- **Pinned date range:** `2019-01-01` to `2024-12-31` inclusive (first price observation `2019-01-02`, giving `1,509` daily returns from `2019-01-03` to `2024-12-31`).
- **Sign convention:** VaR and Expected Shortfall are reported as **positive** dollar losses (e.g., `28,265` means a `$28,265` loss). Scenario **P&L** is **signed** (a loss is negative, e.g., `-71,500`).
- **Weights convention:** The core CLI engine accepts any finite weights summing to `1.0` (including signed long/short books), whereas the interactive UI sliders restrict weights to long-only (`0–100%`) for simplicity.
- **Mean handling:**
  - **Parametric VaR** uses the standard **zero-mean** formula ($z \cdot \sigma_p \cdot V$) by default.
  - **Monte Carlo VaR** uses the **sample mean vector** $\mu$ plus the sample covariance matrix $\Sigma$, matching the assignment specification directly. (An optional `mu` parameter is exposed on `parametric_var` so both can be compared on identical assumptions.)
- **Reproducibility:** Monte Carlo draws use `numpy.random.default_rng(42)` with `N = 500,000` simulations.
- **Backtest window:** Rolling `250` trading days (~1 year) using `.shift(1)` so day $t$'s VaR depends strictly on returns from days $t - 250$ through $t - 1$ (no look-ahead bias).

---

## 5. Methodology

Let $V = \$1{,}000{,}000$, $w = [0.40, 0.35, 0.25]^T$, $\Sigma$ be the sample covariance matrix of daily simple returns (`ddof=1`), $\mu$ be the sample mean vector, $\alpha \in \{0.95, 0.99\}$, and $z = \Phi^{-1}(\alpha)$ (`1.6449` at 95%, `2.3263` at 99%).

- **Historical Simulation VaR:** Uses the empirical $(1 - \alpha)$ quantile of historical daily portfolio returns $r_p = w^T r$ with no distributional assumption:
  $$\text{VaR}_{\alpha}^{\text{Hist}} = -Q_{1-\alpha}(r_p) \cdot V$$
- **Historical ES (CVaR):** Average dollar loss across days with return at or below the empirical quantile $q = Q_{1-\alpha}(r_p)$:
  $$\text{ES}_{\alpha}^{\text{Hist}} = -\mathbb{E}[r_p \mid r_p \le q] \cdot V$$
- **Parametric (Variance–Covariance) VaR:** Assumes multivariate normal daily returns with portfolio volatility $\sigma_p = \sqrt{w^T \Sigma w}$:
  $$\text{VaR}_{\alpha}^{\text{Param}} = z \cdot \sigma_p \cdot V$$
- **Parametric ES (CVaR, bonus):** Conditional expectation of loss beyond VaR under normality:
  $$\text{ES}_{\alpha}^{\text{Param}} = V \cdot \sigma_p \cdot \frac{\phi(z)}{1 - \alpha}$$
- **Monte Carlo VaR:** Simulates $N = 500{,}000$ 1-day return vectors $r^{(i)} \sim \mathcal{N}(\mu, \Sigma)$, computes simulated P&L $V \cdot (r^{(i)T} w)$, and takes the negated $(1 - \alpha)$ quantile:
  $$\text{VaR}_{\alpha}^{\text{MC}} = -Q_{1-\alpha}(\text{P\&L}_{\text{sim}})$$
- **Stress Scenarios:** Instantaneous 1-day percentage shocks applied to the portfolio:
  $$\text{P\&L} = V \cdot (w^T s)$$
- **Correlation Spike:** Holds individual daily volatilities $D = \operatorname{diag}(\sqrt{\operatorname{diag}(\Sigma)})$ fixed, replaces all off-diagonal correlations with $\rho = 0.85$ in $C'$, rebuilds $\Sigma' = D C' D$, and recomputes zero-mean Parametric VaR.
- **Kupiec POF Backtest Test:** Tests whether observed breach count $x$ out of $n$ tested days is consistent with expected failure probability $p = 1 - \alpha$:
  $$\text{LR}_{\text{POF}} = -2\left[\ell(p) - \ell(x/n)\right] \sim \chi^2_1, \quad \ell(q) = (n - x)\ln(1 - q) + x\ln(q)$$

---

## 6. Results

Output from an actual run of `python main.py` (live Yahoo Finance data):

```text
====================================================================
QUANT RISK REPORT
Portfolio: $1,000,000 | AAPL 40% GOOGL 35% MSFT 25%
Data: Yahoo Finance (live) | 2019-01-03 -> 2024-12-31 | 1,509 daily returns
Horizon: 1 day | Seed: 42 | MC simulations: 500,000
Convention: VaR/ES are positive $ losses; scenario P&L is signed.
====================================================================

1-DAY VALUE-AT-RISK ($ loss)
                  95%     99%
Metric
Historical     26,595  44,695
Parametric     28,265  39,976
Monte Carlo    27,029  38,742
Parametric ES  35,446  45,799
Historical ES  39,522  61,539

STRESS SCENARIOS (P&L, $)
2008-style equity shock (-8%/-7%/-6%)           -71,500   (-7.15%)
Tech drawdown (all -10%)                       -100,000   (-10.00%)

CORRELATION SPIKE (rho = 0.85, vols unchanged)
                     95%     99%
Metric
Baseline VaR ($)  28,265  39,976
Stressed VaR ($)  30,025  42,465
Increase (%)      +6.23%  +6.23%

BASELINE SAMPLE CORRELATION MATRIX
Ticker    AAPL   GOOGL    MSFT
Ticker
AAPL    1.0000  0.6387  0.7345
GOOGL   0.6387  1.0000  0.7365
MSFT    0.7345  0.7365  1.0000

ROLLING BACKTEST (250d historical VaR, no look-ahead)
95%: tested 1,259 days | breaches 72 | rate 5.72% (expected 5.00%, ~63.0 days) | Kupiec LR = 1.312, p = 0.252
99%: tested 1,259 days | breaches 22 | rate 1.75% (expected 1.00%, ~12.6 days) | Kupiec LR = 5.809, p = 0.016
====================================================================
```

Cross-checks verified on the same dataset:
- Portfolio daily volatility from $\sqrt{w^T \Sigma w}$ equals `port.std(ddof=1)` = **1.7184%**.
- Sample mean daily portfolio P&L = **+$1,230.79**.
- No-diversification 95% bound $z \cdot (w^T \sigma) \cdot V$ = **$31,610.26** (strictly above both baseline `$28,265` and stressed `$30,025`).
- In-sample Historical 95% exceedance rate = **5.04%**.

### Plots

![Daily Portfolio P&L Distribution with VaR Thresholds](outputs/var_distribution.png)

![Rolling 95% Historical VaR Backtest](outputs/rolling_backtest.png)

![Parametric VaR: Baseline vs Correlation Spike](outputs/corr_spike.png)

---

## 7. Interpretation of VaR Results

- **Plain-language meaning:** A 1-day 95% Parametric VaR of `$28,265` means that under the model, there is a **5% probability** (about 1 trading day in 20) that the portfolio loses *more* than `$28,265` over the next trading day. It is **not** the maximum possible loss, and it says nothing about *how large* the loss is when that threshold is breached.
- **Why the three methods differ:**
  - **Parametric vs. Monte Carlo:** Both assume multivariate normality. The ~$1,235 gap at both 95% (`$28,265` vs `$27,029`) and 99% (`$39,976` vs `$38,742`) is almost entirely explained by the sample mean daily P&L (`+$1,230.79`), which Monte Carlo includes and zero-mean Parametric excludes. With zero mean for both, they agree to well under 1%.
  - **Historical vs. Parametric (fat tails):** At 95%, Historical VaR (`$26,595`) is slightly below Parametric (`$28,265`), because the body of the empirical return distribution is slightly tighter than a Gaussian with the same sample standard deviation. At **99%**, the ranking reverses sharply: Historical VaR (`$44,695`) exceeds Parametric VaR (`$39,976`) by `$4,719` (**+11.8%**). This is the classic signature of **fat left tails (leptokurtosis)** in equity returns—extreme selloffs occur more often and run deeper than a normal distribution predicts.
- **Why ES > VaR:** Expected Shortfall averages losses *conditional on exceeding VaR*, so $\text{ES} \ge \text{VaR}$ always holds. At 99%, Historical ES (`$61,539`) is 37.7% higher than Historical VaR (`$44,695`) and `$15,740` above Parametric ES (`$45,799`), highlighting how severely normality underestimates tail-loss severity.

---

## 8. Stress Tests

Unlike VaR, deterministic stress tests **carry no probability**—they answer *"what would the portfolio lose today if this specific move happened?"*

- **Scenario 1 — 2008-style equity shock (`AAPL -8%`, `GOOGL -7%`, `MSFT -6%`):**
  $$0.40 \cdot (-8\%) + 0.35 \cdot (-7\%) + 0.25 \cdot (-6\%) = -3.20\% - 2.45\% - 1.50\% = -7.15\%$$
  $$\$1{,}000{,}000 \times (-0.0715) = \mathbf{-\$71{,}500}$$
- **Scenario 2 — Tech drawdown (all three `-10%`):**
  $$(0.40 + 0.35 + 0.25) \times (-10\%) = -10.00\% \implies \mathbf{-\$100{,}000}$$
  Because every asset suffers the same fractional shock and $\sum w_i = 1$, this loss is **independent of portfolio weights**.
- **Scenario 3 — Correlation spike ($\rho = 0.85$, individual vols unchanged):**
  Baseline pairwise correlations are already moderately high (`0.6387` to `0.7365`) because all three are mega-cap US tech stocks. Increasing every off-diagonal correlation to `0.85` enlarges the cross-asset covariance terms in $w^T \Sigma w$ while holding individual volatilities fixed, eroding diversification benefits and raising Parametric VaR by **+6.23%** at both 95% (`$28,265` → `$30,025`) and 99% (`$39,976` → `$42,465`).

---

## 9. Backtest Commentary

Using a rolling 250-day Historical VaR window with `.shift(1)` (strictly no look-ahead bias) across `1,259` out-of-sample trading days (2020–2024):

- **95% VaR:** `72` breaches (`5.72%` vs. `5.00%` expected, or `~63.0` days). Kupiec $\text{LR} = 1.312$, $p = 0.252$ — we **do not reject** correct unconditional coverage at the 5% level.
- **99% VaR:** `22` breaches (`1.75%` vs. `1.00%` expected, or `~12.6` days). Kupiec $\text{LR} = 5.809$, $p = 0.016$ — we **reject** correct unconditional coverage at the 5% level, showing the model under-estimates extreme tail frequency.

**Breach clustering by year:**

| Year | 95% Breaches | 99% Breaches | Market Regime Note |
|---|---:|---:|---|
| 2020 | 20 | 5 | COVID-19 shock & rapid volatility spike |
| 2021 | 5 | 1 | Calm bull market (volatility subsides) |
| 2022 | 29 | 13 | Fed tightening & broad tech drawdown |
| 2023 | 3 | 0 | Low-volatility AI/tech rally |
| 2024 | 15 | 3 | Periodic megacap pullbacks |
| **Total** | **72** | **22** | |

Because an equally weighted 250-day historical window reacts slowly when volatility abruptly jumps (2020, 2022), breaches cluster in stress regimes and dry up during calm years (2021, 2023). Kupiec's POF test checks only the *total* breach count, not whether breaches are independent over time—so even when 95% passes Kupiec, clustering reveals that static historical VaR adapts too slowly to changing market volatility.

---

## 10. Limitations

1. **Normality & fat tails:** Parametric and Gaussian Monte Carlo assume normal returns and systematically underestimate tail risk—most visibly at 99% confidence.
2. **Constant volatility and correlation:** Static sample $\Sigma$ ignores volatility clustering and the tendency of correlations to spike during selloffs.
3. **Historical window dependence:** A 250-day rolling window blends calm and turbulent regimes with equal weight, reacting sluggishly to sudden shocks.
4. **Small tail sample:** Only ~15 days sit in the worst 1% of a 1,509-day sample, making Historical 99% VaR and especially Historical 99% ES noisy.
5. **Sector concentration:** Three mega-cap US tech stocks (`AAPL`, `GOOGL`, `MSFT`) share high baseline correlation (`0.64–0.74`) and limited diversification.
6. **1-day horizon only:** Does not capture multi-day compounding losses or path dependency.
7. **No liquidity or transaction costs:** Assumes frictionless liquidation at closing prices.
8. **VaR is not a worst case:** It only marks a quantile threshold; it gives no cap on tail losses.
9. **Fixed weights:** Assumes daily rebalancing back to `40% / 35% / 25%` with zero slippage or taxes.
10. **Model risk:** Parameter estimation error and historical non-stationarity apply to all backward-looking risk metrics.

---

## 11. Possible Extensions (Not Implemented)

- **EWMA / GARCH volatility:** Weight recent returns more heavily so VaR reacts quickly to volatility regime shifts.
- **Student-t Monte Carlo:** Capture fat tails and excess kurtosis in simulated P&L.
- **Component & Marginal VaR:** Decompose total portfolio VaR into each stock's dollar risk contribution.
- **Multi-day horizon VaR:** Compare $\sqrt{h}$ scaling against overlapping multi-day returns and bootstrapped paths (and document why $\sqrt{h}$ breaks down under serial correlation and volatility clustering).
