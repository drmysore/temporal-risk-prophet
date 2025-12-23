"""
Temporal Risk Prophet - Risk Metrics

Value-at-Risk, Expected Shortfall, and risk attribution tools.

Author: Dr. Supreeth Mysore
"""

from typing import Dict, List, Optional, Tuple, Union
from dataclasses import dataclass
import numpy as np
import pandas as pd
from scipy import stats


@dataclass
class VaRResult:
    """Container for VaR calculation results."""
    var_95: float
    var_99: float
    es_95: float
    es_99: float
    confidence_intervals: Dict[str, Tuple[float, float]]
    method: str
    horizon: int = 1


class VaREstimator:
    """Value-at-Risk estimator supporting multiple methods."""

    METHODS = ["historical", "parametric", "monte_carlo", "cornish_fisher"]

    def __init__(
        self,
        method: str = "historical",
        n_simulations: int = 10_000,
        confidence_levels: List[float] = None,
        decay_factor: float = 0.94
    ):
        if method not in self.METHODS:
            raise ValueError(f"Method must be one of {self.METHODS}")

        self.method = method
        self.n_simulations = n_simulations
        self.confidence_levels = confidence_levels or [0.95, 0.99]
        self.decay_factor = decay_factor

    def estimate(
        self,
        returns: pd.Series,
        volatility_forecast: Optional[np.ndarray] = None,
        horizon: int = 1
    ) -> VaRResult:
        """Estimate VaR and ES.

        Args:
            returns: Historical return series
            volatility_forecast: Optional volatility forecast
            horizon: Forecast horizon in days

        Returns:
            VaRResult with VaR and ES estimates
        """
        if self.method == "historical":
            var_95, var_99, es_95, es_99 = self._historical_var(returns, horizon)
        elif self.method == "parametric":
            var_95, var_99, es_95, es_99 = self._parametric_var(returns, volatility_forecast, horizon)
        elif self.method == "monte_carlo":
            var_95, var_99, es_95, es_99 = self._monte_carlo_var(returns, volatility_forecast, horizon)
        elif self.method == "cornish_fisher":
            var_95, var_99, es_95, es_99 = self._cornish_fisher_var(returns, horizon)

        ci_95 = self._bootstrap_ci(returns, 0.95)
        ci_99 = self._bootstrap_ci(returns, 0.99)

        return VaRResult(
            var_95=var_95,
            var_99=var_99,
            es_95=es_95,
            es_99=es_99,
            confidence_intervals={"95%": ci_95, "99%": ci_99},
            method=self.method,
            horizon=horizon
        )

    def _historical_var(
        self,
        returns: pd.Series,
        horizon: int
    ) -> Tuple[float, float, float, float]:
        """Historical simulation VaR."""
        if horizon > 1:
            returns = returns.rolling(horizon).sum().dropna()

        var_95 = np.percentile(returns, 5)
        var_99 = np.percentile(returns, 1)

        es_95 = returns[returns <= var_95].mean()
        es_99 = returns[returns <= var_99].mean()

        return var_95, var_99, es_95, es_99

    def _parametric_var(
        self,
        returns: pd.Series,
        volatility_forecast: Optional[np.ndarray],
        horizon: int
    ) -> Tuple[float, float, float, float]:
        """Parametric (variance-covariance) VaR."""
        mu = returns.mean()

        if volatility_forecast is not None:
            sigma = volatility_forecast[0] if len(volatility_forecast) > 0 else returns.std()
        else:
            weights = self.decay_factor ** np.arange(len(returns))[::-1]
            sigma = np.sqrt(np.average((returns - mu)**2, weights=weights))

        sigma_h = sigma * np.sqrt(horizon)
        mu_h = mu * horizon

        var_95 = mu_h - stats.norm.ppf(0.95) * sigma_h
        var_99 = mu_h - stats.norm.ppf(0.99) * sigma_h

        es_95 = mu_h - sigma_h * stats.norm.pdf(stats.norm.ppf(0.95)) / 0.05
        es_99 = mu_h - sigma_h * stats.norm.pdf(stats.norm.ppf(0.99)) / 0.01

        return var_95, var_99, es_95, es_99

    def _monte_carlo_var(
        self,
        returns: pd.Series,
        volatility_forecast: Optional[np.ndarray],
        horizon: int
    ) -> Tuple[float, float, float, float]:
        """Monte Carlo simulation VaR."""
        mu = returns.mean()
        sigma = volatility_forecast[0] if volatility_forecast is not None else returns.std()

        simulated_returns = np.random.normal(
            mu * horizon,
            sigma * np.sqrt(horizon),
            self.n_simulations
        )

        var_95 = np.percentile(simulated_returns, 5)
        var_99 = np.percentile(simulated_returns, 1)

        es_95 = simulated_returns[simulated_returns <= var_95].mean()
        es_99 = simulated_returns[simulated_returns <= var_99].mean()

        return var_95, var_99, es_95, es_99

    def _cornish_fisher_var(
        self,
        returns: pd.Series,
        horizon: int
    ) -> Tuple[float, float, float, float]:
        """Cornish-Fisher expansion for non-normal VaR."""
        mu = returns.mean() * horizon
        sigma = returns.std() * np.sqrt(horizon)
        skew = stats.skew(returns)
        kurt = stats.kurtosis(returns)

        def cf_quantile(alpha):
            z = stats.norm.ppf(alpha)
            z_cf = z + (z**2 - 1) * skew / 6 + (z**3 - 3*z) * (kurt - 3) / 24 - (2*z**3 - 5*z) * skew**2 / 36
            return mu + sigma * z_cf

        var_95 = cf_quantile(0.05)
        var_99 = cf_quantile(0.01)

        es_95 = returns[returns <= var_95].mean() if any(returns <= var_95) else var_95
        es_99 = returns[returns <= var_99].mean() if any(returns <= var_99) else var_99

        return var_95, var_99, es_95, es_99

    def _bootstrap_ci(
        self,
        returns: pd.Series,
        confidence: float,
        n_bootstrap: int = 1000
    ) -> Tuple[float, float]:
        """Bootstrap confidence interval for VaR."""
        var_samples = []
        for _ in range(n_bootstrap):
            sample = returns.sample(frac=1, replace=True)
            var_samples.append(np.percentile(sample, (1 - confidence) * 100))

        return np.percentile(var_samples, 2.5), np.percentile(var_samples, 97.5)


class PortfolioVaR:
    """Portfolio-level VaR with factor models."""

    def __init__(
        self,
        method: str = "factor_model",
        factors: Optional[List[str]] = None,
        decay_factor: float = 0.94
    ):
        self.method = method
        self.factors = factors or ["market"]
        self.decay_factor = decay_factor

    def estimate(
        self,
        returns: pd.DataFrame,
        weights: np.ndarray,
        horizon: int = 1
    ) -> VaRResult:
        """Estimate portfolio VaR."""
        portfolio_returns = (returns * weights).sum(axis=1)

        estimator = VaREstimator(method="parametric", decay_factor=self.decay_factor)
        return estimator.estimate(portfolio_returns, horizon=horizon)

    def marginal_var(
        self,
        returns: pd.DataFrame,
        weights: np.ndarray,
        confidence: float = 0.99
    ) -> np.ndarray:
        """Calculate marginal VaR for each position."""
        cov = returns.cov()
        portfolio_var = np.sqrt(weights @ cov @ weights)

        marginal = (cov @ weights) / portfolio_var
        z = stats.norm.ppf(confidence)

        return marginal * z

    def component_var(
        self,
        returns: pd.DataFrame,
        weights: np.ndarray,
        confidence: float = 0.99
    ) -> np.ndarray:
        """Calculate component VaR for each position."""
        marginal = self.marginal_var(returns, weights, confidence)
        return weights * marginal

    def full_report(
        self,
        returns: pd.DataFrame,
        portfolio: Dict
    ) -> Dict:
        """Generate full VaR report."""
        weights = np.array(list(portfolio["weights"].values()))
        positions = portfolio["positions"]

        var_result = self.estimate(returns, weights)
        marginal = self.marginal_var(returns, weights)
        component = self.component_var(returns, weights)

        return {
            "portfolio_var_99": var_result.var_99 * positions,
            "portfolio_es_99": var_result.es_99 * positions,
            "marginal_var": dict(zip(portfolio["weights"].keys(), marginal * positions)),
            "component_var": dict(zip(portfolio["weights"].keys(), component * positions))
        }


class RiskAttribution:
    """Risk attribution and budgeting."""

    def __init__(self, portfolio: Dict, returns: pd.DataFrame):
        self.portfolio = portfolio
        self.returns = returns
        self.weights = np.array(list(portfolio["weights"].values()))
        self.symbols = list(portfolio["weights"].keys())

    def marginal_var(self, confidence: float = 0.99) -> Dict[str, float]:
        """Calculate marginal VaR."""
        cov = self.returns[self.symbols].cov()
        portfolio_vol = np.sqrt(self.weights @ cov @ self.weights)
        marginal = (cov @ self.weights) / portfolio_vol
        z = stats.norm.ppf(confidence)

        return dict(zip(self.symbols, marginal * z))

    def component_var(self, confidence: float = 0.99) -> Dict[str, float]:
        """Calculate component VaR."""
        marginal = self.marginal_var(confidence)
        component = {sym: self.portfolio["weights"][sym] * marginal[sym] for sym in self.symbols}
        return component

    def risk_budgeting(
        self,
        target_contributions: Optional[Dict[str, float]] = None
    ) -> Dict[str, float]:
        """Calculate risk budget weights."""
        if target_contributions is None:
            target_contributions = {sym: 1/len(self.symbols) for sym in self.symbols}

        from scipy.optimize import minimize

        cov = self.returns[self.symbols].cov().values

        def objective(w):
            portfolio_vol = np.sqrt(w @ cov @ w)
            marginal_contrib = (cov @ w) / portfolio_vol
            risk_contrib = w * marginal_contrib
            risk_contrib_pct = risk_contrib / risk_contrib.sum()

            target = np.array([target_contributions[sym] for sym in self.symbols])
            return np.sum((risk_contrib_pct - target) ** 2)

        constraints = [
            {"type": "eq", "fun": lambda w: np.sum(w) - 1},
        ]
        bounds = [(0, 1) for _ in self.symbols]

        result = minimize(
            objective,
            x0=np.ones(len(self.symbols)) / len(self.symbols),
            method="SLSQP",
            bounds=bounds,
            constraints=constraints
        )

        return dict(zip(self.symbols, result.x))


class ExpectedShortfall:
    """Expected Shortfall (CVaR) calculator."""

    def __init__(self, confidence: float = 0.99):
        self.confidence = confidence

    def estimate(self, returns: pd.Series) -> float:
        """Estimate Expected Shortfall."""
        var = np.percentile(returns, (1 - self.confidence) * 100)
        return returns[returns <= var].mean()

    def decompose(
        self,
        returns: pd.DataFrame,
        weights: np.ndarray
    ) -> Dict[str, float]:
        """Decompose ES by contribution."""
        portfolio_returns = (returns * weights).sum(axis=1)
        var = np.percentile(portfolio_returns, (1 - self.confidence) * 100)
        tail_mask = portfolio_returns <= var

        contributions = {}
        for i, col in enumerate(returns.columns):
            contributions[col] = (returns[col][tail_mask] * weights[i]).mean()

        return contributions


from temporal_risk.risk.stress_test import StressTest, ScenarioAnalysis

__all__ = [
    "VaREstimator",
    "VaRResult",
    "PortfolioVaR",
    "RiskAttribution",
    "ExpectedShortfall",
    "StressTest",
    "ScenarioAnalysis"
]
