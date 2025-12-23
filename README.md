# Temporal Risk Prophet

Advanced risk forecasting system combining Meta's Prophet with deep learning for multi-horizon volatility prediction, Value-at-Risk estimation, and dynamic portfolio risk management.

## Overview

Temporal Risk Prophet provides institutional-grade risk forecasting with:
- Hybrid Prophet-Neural Network architecture for volatility forecasting
- Real-time VaR and Expected Shortfall estimation
- Regime-switching models for tail risk detection
- Monte Carlo simulation with factor models
- Stress testing and scenario analysis
- Dynamic hedging recommendation engine

## Key Features

### Volatility Forecasting
- **Prophet-GARCH Hybrid**: Combines Prophet's decomposition with GARCH residuals
- **Neural Prophet**: Deep learning enhanced Prophet for non-linear patterns
- **Realized Volatility Models**: HAR-RV and roughness estimation
- **Implied Volatility Surface**: SABR and SVI parameterization

### Risk Metrics
- **Value-at-Risk**: Historical, parametric, and Monte Carlo VaR
- **Expected Shortfall**: Conditional VaR with confidence intervals
- **Marginal VaR**: Component risk contribution analysis
- **Incremental VaR**: Trade impact analysis

### Regime Detection
- **Hidden Markov Models**: Multi-regime volatility states
- **Change Point Detection**: Structural break identification
- **Tail Risk Indicators**: Jump detection and extreme event forecasting

## Installation

```bash
pip install temporal-risk-prophet

# Development installation
git clone https://github.com/drmysore/temporal-risk-prophet.git
cd temporal-risk-prophet
pip install -e ".[dev]"
```

## Quick Start

```python
from temporal_risk import RiskProphet, VaREstimator, StressTest
import pandas as pd

# Load portfolio data
returns = pd.read_parquet("portfolio_returns.parquet")

# Initialize risk prophet
prophet = RiskProphet(
    volatility_model="prophet_garch",
    regime_detection=True,
    forecast_horizon=22  # 1 month
)

# Fit and forecast
prophet.fit(returns)
vol_forecast = prophet.predict()

# VaR estimation
var_estimator = VaREstimator(
    method="monte_carlo",
    n_simulations=100_000,
    confidence_levels=[0.95, 0.99]
)
var_results = var_estimator.estimate(returns, vol_forecast)

print(f"1-day 99% VaR: {var_results.var_99:.2%}")
print(f"1-day 99% ES:  {var_results.es_99:.2%}")

# Stress testing
stress_test = StressTest(scenarios=[
    "2008_financial_crisis",
    "2020_covid_crash",
    "rates_shock_200bp",
    "equity_crash_20pct"
])
stress_results = stress_test.run(returns, vol_forecast)
stress_results.summary()
```

## Architecture

```
temporal_risk/
    models/         # Volatility forecasting models
    risk/           # VaR, ES, and risk attribution
    forecasting/    # Prophet integration and neural models
    data/           # Data loaders and processors
    utils/          # Helper functions and metrics
```

## Model Components

### Prophet-GARCH Hybrid

Combines Prophet's trend-seasonality decomposition with GARCH for residual volatility:

```python
from temporal_risk.models import ProphetGARCH

model = ProphetGARCH(
    prophet_params={
        "yearly_seasonality": True,
        "weekly_seasonality": True,
        "changepoint_prior_scale": 0.05
    },
    garch_params={
        "p": 1,
        "q": 1,
        "dist": "t"
    }
)
model.fit(returns)
forecast = model.predict(horizon=22)
```

### Neural Prophet

Deep learning enhanced Prophet with attention mechanisms:

```python
from temporal_risk.models import NeuralProphet

model = NeuralProphet(
    hidden_dim=128,
    num_heads=4,
    num_layers=2,
    ar_sparsity=0.1
)
model.fit(returns, epochs=100)
```

### Regime-Switching Volatility

Hidden Markov Model for volatility regime detection:

```python
from temporal_risk.models import RegimeSwitchingVol

model = RegimeSwitchingVol(n_regimes=3)
model.fit(returns)

current_regime = model.current_regime()
regime_probs = model.regime_probabilities()
transition_matrix = model.transition_matrix()
```

## Risk Metrics

### Portfolio VaR

```python
from temporal_risk.risk import PortfolioVaR

portfolio = {
    "weights": {"AAPL": 0.3, "MSFT": 0.3, "GOOG": 0.4},
    "positions": 10_000_000
}

var_model = PortfolioVaR(
    method="factor_model",
    factors=["market", "size", "value", "momentum"],
    decay_factor=0.94
)

risk_report = var_model.full_report(returns, portfolio)
print(risk_report)
```

### Marginal Risk Contribution

```python
from temporal_risk.risk import RiskAttribution

attribution = RiskAttribution(portfolio, returns)
marginal_var = attribution.marginal_var()
component_var = attribution.component_var()
risk_budget = attribution.risk_budgeting()
```

## Stress Testing

```python
from temporal_risk.risk import ScenarioAnalysis

scenario = ScenarioAnalysis()

# Historical scenarios
historical_stress = scenario.historical_stress(
    returns,
    scenarios=["2008_crisis", "2020_covid", "2022_rates"]
)

# Hypothetical scenarios
custom_stress = scenario.custom_stress(
    returns,
    shocks={
        "SPY": -0.15,
        "TLT": 0.05,
        "VIX": 0.50
    }
)

# Reverse stress testing
reverse_stress = scenario.reverse_stress(
    returns,
    target_loss=-0.10,
    constraints={"max_correlation": 0.8}
)
```

## Performance

Benchmarked on S&P 500 daily returns (1990-2023):

| Model | VaR Violation Rate | ES Backtest | Computation Time |
|-------|-------------------|-------------|------------------|
| Prophet-GARCH | 1.02% | Passed | 2.3s |
| Neural Prophet | 0.98% | Passed | 4.1s |
| Regime-Switching | 0.95% | Passed | 1.8s |
| Ensemble | 0.89% | Passed | 8.5s |

## License

MIT License

## Author

Dr. Supreeth Mysore

## Citation

```bibtex
@software{mysore2024temporal_risk,
  author = {Mysore, Supreeth},
  title = {Temporal Risk Prophet: Advanced Risk Forecasting System},
  year = {2024},
  publisher = {GitHub},
  url = {https://github.com/drmysore/temporal-risk-prophet}
}
```
