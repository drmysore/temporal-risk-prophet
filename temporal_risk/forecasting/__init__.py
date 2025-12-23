"""
Temporal Risk Prophet - Risk Forecasting

Unified interface for risk forecasting models.

Author: Dr. Supreeth Mysore
"""

from typing import Dict, List, Optional, Union
from dataclasses import dataclass
import numpy as np
import pandas as pd

from temporal_risk.models import (
    ProphetGARCH,
    NeuralProphet,
    RegimeSwitchingVol,
    HAR_RV,
    RoughVol,
    VolatilityForecast
)


@dataclass
class RiskForecast:
    """Combined risk forecast results."""
    volatility: VolatilityForecast
    var_1d: float
    var_10d: float
    es_1d: float
    es_10d: float
    regime: Optional[int] = None
    regime_probabilities: Optional[np.ndarray] = None
    model_confidence: float = 0.0


class RiskProphet:
    """Unified risk forecasting interface.

    Combines multiple volatility models with VaR estimation
    for comprehensive risk forecasting.
    """

    MODEL_MAP = {
        "prophet_garch": ProphetGARCH,
        "neural_prophet": NeuralProphet,
        "regime_switching": RegimeSwitchingVol,
        "har_rv": HAR_RV,
        "rough_vol": RoughVol
    }

    def __init__(
        self,
        volatility_model: str = "prophet_garch",
        regime_detection: bool = True,
        forecast_horizon: int = 22,
        confidence_level: float = 0.99,
        model_params: Optional[Dict] = None
    ):
        if volatility_model not in self.MODEL_MAP:
            raise ValueError(f"Model must be one of {list(self.MODEL_MAP.keys())}")

        self.volatility_model_name = volatility_model
        self.regime_detection = regime_detection
        self.forecast_horizon = forecast_horizon
        self.confidence_level = confidence_level

        model_class = self.MODEL_MAP[volatility_model]
        self.volatility_model = model_class(**(model_params or {}))

        if regime_detection:
            self.regime_model = RegimeSwitchingVol(n_regimes=3)
        else:
            self.regime_model = None

        self._is_fitted = False
        self._returns: Optional[pd.Series] = None

    def fit(self, returns: pd.Series) -> "RiskProphet":
        """Fit all models to return data.

        Args:
            returns: Historical return series

        Returns:
            Self for method chaining
        """
        self._returns = returns

        self.volatility_model.fit(returns)

        if self.regime_model:
            self.regime_model.fit(returns)

        self._is_fitted = True
        return self

    def predict(self, horizon: Optional[int] = None) -> RiskForecast:
        """Generate risk forecast.

        Args:
            horizon: Forecast horizon (defaults to init value)

        Returns:
            RiskForecast with volatility and VaR estimates
        """
        if not self._is_fitted:
            raise ValueError("Model must be fitted before prediction")

        horizon = horizon or self.forecast_horizon

        vol_forecast = self.volatility_model.predict(horizon)

        var_1d = self._calculate_var(vol_forecast.point_forecast[0], 1)
        var_10d = self._calculate_var(vol_forecast.point_forecast[:10].mean(), 10)

        es_1d = self._calculate_es(vol_forecast.point_forecast[0], 1)
        es_10d = self._calculate_es(vol_forecast.point_forecast[:10].mean(), 10)

        regime = None
        regime_probs = None
        if self.regime_model:
            regime = self.regime_model.current_regime()
            regime_probs = self.regime_model.regime_probabilities()

        confidence = self._assess_model_confidence(vol_forecast)

        return RiskForecast(
            volatility=vol_forecast,
            var_1d=var_1d,
            var_10d=var_10d,
            es_1d=es_1d,
            es_10d=es_10d,
            regime=regime,
            regime_probabilities=regime_probs,
            model_confidence=confidence
        )

    def _calculate_var(self, volatility: float, horizon: int) -> float:
        """Calculate Value-at-Risk."""
        from scipy import stats
        z = stats.norm.ppf(self.confidence_level)
        return -z * volatility * np.sqrt(horizon)

    def _calculate_es(self, volatility: float, horizon: int) -> float:
        """Calculate Expected Shortfall."""
        from scipy import stats
        z = stats.norm.ppf(self.confidence_level)
        es_factor = stats.norm.pdf(z) / (1 - self.confidence_level)
        return -es_factor * volatility * np.sqrt(horizon)

    def _assess_model_confidence(self, forecast: VolatilityForecast) -> float:
        """Assess model forecast confidence."""
        width = forecast.upper_bound - forecast.lower_bound
        relative_width = width / (forecast.point_forecast + 1e-10)
        avg_uncertainty = np.mean(relative_width)
        confidence = max(0, min(1, 1 - avg_uncertainty))
        return confidence

    def backtest(
        self,
        returns: pd.Series,
        window: int = 252,
        step: int = 1
    ) -> Dict[str, float]:
        """Backtest VaR model.

        Args:
            returns: Historical returns
            window: Rolling window for fitting
            step: Step size for rolling

        Returns:
            Backtest metrics including violation rate
        """
        violations_95 = 0
        violations_99 = 0
        total_days = 0

        for i in range(window, len(returns) - 1, step):
            train = returns.iloc[i-window:i]
            actual = returns.iloc[i]

            self.fit(train)
            forecast = self.predict(horizon=1)

            var_95 = self._calculate_var(forecast.volatility.point_forecast[0], 1) * 0.95 / 0.99
            var_99 = forecast.var_1d

            if actual < var_95:
                violations_95 += 1
            if actual < var_99:
                violations_99 += 1

            total_days += 1

        violation_rate_95 = violations_95 / total_days if total_days > 0 else 0
        violation_rate_99 = violations_99 / total_days if total_days > 0 else 0

        return {
            "violation_rate_95": violation_rate_95,
            "violation_rate_99": violation_rate_99,
            "expected_rate_95": 0.05,
            "expected_rate_99": 0.01,
            "kupiec_test_passed": 0.03 < violation_rate_99 < 0.02,
            "total_observations": total_days
        }


class EnsembleRiskProphet:
    """Ensemble of multiple risk models."""

    def __init__(
        self,
        models: Optional[List[str]] = None,
        weights: Optional[List[float]] = None
    ):
        models = models or ["prophet_garch", "regime_switching", "har_rv"]
        self.prophets = [RiskProphet(model) for model in models]

        if weights:
            self.weights = np.array(weights)
        else:
            self.weights = np.ones(len(models)) / len(models)

    def fit(self, returns: pd.Series) -> "EnsembleRiskProphet":
        """Fit all ensemble models."""
        for prophet in self.prophets:
            prophet.fit(returns)
        return self

    def predict(self, horizon: int = 22) -> RiskForecast:
        """Generate ensemble forecast."""
        forecasts = [p.predict(horizon) for p in self.prophets]

        ensemble_vol = np.zeros(horizon)
        for i, (forecast, weight) in enumerate(zip(forecasts, self.weights)):
            ensemble_vol += weight * forecast.volatility.point_forecast

        var_1d = sum(w * f.var_1d for w, f in zip(self.weights, forecasts))
        var_10d = sum(w * f.var_10d for w, f in zip(self.weights, forecasts))
        es_1d = sum(w * f.es_1d for w, f in zip(self.weights, forecasts))
        es_10d = sum(w * f.es_10d for w, f in zip(self.weights, forecasts))

        return RiskForecast(
            volatility=VolatilityForecast(
                point_forecast=ensemble_vol,
                lower_bound=ensemble_vol * 0.7,
                upper_bound=ensemble_vol * 1.3,
                confidence_level=0.95,
                horizon=horizon,
                model_name="Ensemble"
            ),
            var_1d=var_1d,
            var_10d=var_10d,
            es_1d=es_1d,
            es_10d=es_10d,
            model_confidence=np.mean([f.model_confidence for f in forecasts])
        )


__all__ = ["RiskProphet", "EnsembleRiskProphet", "RiskForecast"]
