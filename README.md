# Sovereign & Multi-Asset Risk Regime Engine

An institutional quantitative risk framework designed to detect cross-asset macro regime shifts, clean noisy correlation structures, forecast conditional volatility clustering, and validate tail-risk capital limits across global equities, sovereign duration, G10 currencies, gold, and crude oil.

---

## 1. Executive Summary & Empirical Results

Traditional risk models rely on static historical variance and normal bell-curve assumptions, causing severe risk underestimation during cross-asset regime shifts (such as the March 2020 COVID liquidity shock and the 2022 inflation/rate-hike cycle where equities and sovereign bonds sold off simultaneously).

Evaluated across **2,496 out-of-sample trading days** (~10 years of walk-forward testing on a risk-balanced multi-asset macro portfolio), this engine demonstrates measurable tail-risk protection over a standard static benchmark:

| Risk Model Architecture (99% Confidence Level) | Expected Breaches (~1.00%) | Actual VaR Breaches | Breach Rate (%) | Regulatory Calibration Assessment |
| :--- | :---: | :---: | :---: | :--- |
| **Naive Static Normal VaR** *(500-Day Rolling Window)* | 25.0 days | **43 days** | **1.72%** | **Under-calibrated (+72% excess tail failures)** |
| **Dynamic Student-t GARCH(1,1) VaR & ES** | 25.0 days | **33 days** | **1.32%** | **Well-calibrated (cuts excess breaches by >50%)** |

---

## 2. Multi-Asset Macro Universe

To eliminate non-synchronous global trading-clock bias while spanning core macroeconomic shock channels, the engine ingests daily closing prices (2015–Present) across **9 liquid institutional benchmark ETFs**:

* **Global Equities (Growth & Earnings Risk):** `SPY` (US S&P 500), `VGK` (FTSE Developed Europe), `EWJ` (MSCI Japan)
* **Sovereign Duration (Interest-Rate & Yield-Curve Risk):** `IEF` (7–10Y US Treasuries), `TLT` (20Y+ US Treasuries)
* **G10 Currencies (Central Bank Divergence & Safe-Haven Flows):** `FXE` (EUR/USD), `FXY` (JPY/USD)
* **Real Assets & Energy (Inflation & Supply-Shock Hedges):** `GLD` (Physical Gold), `USO` (WTI Crude Oil)

---

## 3. Quantitative Methodology

1. **Log-Return & Fat-Tail Diagnostics:** Computes time-additive daily log returns \(r_t = \ln(P_t / P_{t-1})\) and quantifies non-normality via skewness and excess kurtosis, confirming heavy tail behavior across macro asset classes.
2. **Macro Factor Decomposition (PCA):** Standardizes asset returns to unit variance and applies Principal Component Analysis to extract orthogonal latent macro drivers (Global Risk-On/Off, Sovereign Duration/Rates, and Commodity/FX shocks).
3. **Covariance Denoising (Ledoit-Wolf Shrinkage):** Applies analytical Ledoit-Wolf shrinkage to the sample covariance matrix to strip out finite-sample estimation noise before portfolio risk aggregation.
4. **Volatility Clustering & Regime Detection (`GARCH(1,1)`):** Fits a Student-t GARCH(1,1) process to a risk-balanced multi-asset portfolio (40% Global Equities, 35% Sovereign Bonds, 15% Commodities/Gold, 10% G10 FX) to capture asymmetric fat tails and classify high-volatility crisis regimes above the 85th percentile.
5. **Walk-Forward 99% VaR & Expected Shortfall (ES) Backtesting:** Generates one-step-ahead 99% Value-at-Risk and analytical Student-t Expected Shortfall forecasts over a 2,496-day out-of-sample window, benchmarking breach frequency against a 500-day rolling static normal model.

---

## 4. Repository Structure

```text
Macro-Risk-Regime-Engine/
├── macro_risk_regime_engine.ipynb   # End-to-end Python implementation, diagnostics & visualizations
└── README.md                        # Project overview, methodology & empirical backtest summary
```

---

## 5. Quickstart & Tech Stack

* **Core Libraries:** `Python 3`, `pandas`, `numpy`, `yfinance`, `arch`, `scikit-learn`, `scipy`, `matplotlib`, `seaborn`
* **Run Interactively:** Open `macro_risk_regime_engine.ipynb` directly via the **Open in Colab** badge at the top of the notebook, or run locally:
  ```bash
  pip install yfinance arch scikit-learn scipy pandas numpy matplotlib seaborn
  ```
