"""
Temporal Risk Prophet - Volatility Models

Volatility forecasting models including Prophet hybrids,
regime-switching, and realized volatility estimators.

Author: Dr. Supreeth Mysore
"""

from typing import Dict, List, Optional, Tuple, Union
from dataclasses import dataclass, field
from abc import ABC, abstractmethod
import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import minimize


@dataclass
class VolatilityForecast:
    """Container for volatility forecast results."""
    point_forecast: np.ndarray
    lower_bound: np.ndarray
    upper_bound: np.ndarray
    confidence_level: float
    horizon: int
    model_name: str
    decomposition: Optional[Dict[str, np.ndarray]] = None


class BaseVolatilityModel(ABC):
    """Abstract base class for volatility models."""

    def __init__(self, name: str = "BaseModel"):
        self.name = name
        self._is_fitted = False
        self._residuals: Optional[np.ndarray] = None

    @abstractmethod
    def fit(self, returns: pd.Series) -> "BaseVolatilityModel":
        """Fit the model to return data."""
        pass

    @abstractmethod
    def predict(self, horizon: int = 1) -> VolatilityForecast:
        """Forecast volatility for given horizon."""
        pass

    @property
    def is_fitted(self) -> bool:
        return self._is_fitted


class GARCH:
    """Standard GARCH(p,q) model."""

    def __init__(self, p: int = 1, q: int = 1, dist: str = "normal"):
        self.p = p
        self.q = q
        self.dist = dist
        self.omega: float = 0.0
        self.alpha: np.ndarray = np.zeros(q)
        self.beta: np.ndarray = np.zeros(p)
        self.nu: float = 10.0  # degrees of freedom for t-dist

    def fit(self, returns: np.ndarray) -> "GARCH":
        """Fit GARCH model using MLE."""
        T = len(returns)
        eps = returns - np.mean(returns)

        def neg_log_likelihood(params):
            omega = params[0]
            alpha = params[1:1+self.q]
            beta = params[1+self.q:1+self.q+self.p]

            sigma2 = np.zeros(T)
            sigma2[0] = np.var(eps)

            for t in range(1, T):
                sigma2[t] = omega
                for i in range(self.q):
                    if t - i - 1 >= 0:
                        sigma2[t] += alpha[i] * eps[t-i-1]**2
                for j in range(self.p):
                    if t - j - 1 >= 0:
                        sigma2[t] += beta[j] * sigma2[t-j-1]

            sigma2 = np.maximum(sigma2, 1e-10)

            if self.dist == "normal":
                ll = -0.5 * np.sum(np.log(sigma2) + eps**2 / sigma2)
            else:
                ll = np.sum(stats.t.logpdf(eps / np.sqrt(sigma2), self.nu) - 0.5 * np.log(sigma2))

            return -ll

        x0 = np.concatenate([
            [np.var(eps) * 0.1],
            np.ones(self.q) * 0.05,
            np.ones(self.p) * 0.85
        ])

        bounds = [(1e-10, None)] + [(0, 1)] * (self.p + self.q)
        constraints = {"type": "ineq", "fun": lambda x: 1 - np.sum(x[1:])}

        result = minimize(neg_log_likelihood, x0, method="SLSQP",
                         bounds=bounds, constraints=constraints)

        self.omega = result.x[0]
        self.alpha = result.x[1:1+self.q]
        self.beta = result.x[1+self.q:1+self.q+self.p]
        self._residuals = eps
        self._sigma2 = self._compute_variance(eps)

        return self

    def _compute_variance(self, eps: np.ndarray) -> np.ndarray:
        T = len(eps)
        sigma2 = np.zeros(T)
        sigma2[0] = np.var(eps)

        for t in range(1, T):
            sigma2[t] = self.omega
            for i in range(self.q):
                if t - i - 1 >= 0:
                    sigma2[t] += self.alpha[i] * eps[t-i-1]**2
            for j in range(self.p):
                if t - j - 1 >= 0:
                    sigma2[t] += beta * sigma2[t-j-1] for j, beta in enumerate(self.beta)

        return sigma2

    def forecast(self, horizon: int = 1) -> np.ndarray:
        """Forecast variance for given horizon."""
        forecasts = np.zeros(horizon)
        last_sigma2 = self._sigma2[-1]
        last_eps2 = self._residuals[-1]**2

        for h in range(horizon):
            if h == 0:
                forecasts[h] = self.omega + self.alpha[0] * last_eps2 + self.beta[0] * last_sigma2
            else:
                forecasts[h] = self.omega + (self.alpha[0] + self.beta[0]) * forecasts[h-1]

        return forecasts


class ProphetGARCH(BaseVolatilityModel):
    """Prophet-GARCH hybrid for volatility forecasting.

    Combines Prophet's trend-seasonality decomposition with
    GARCH modeling of residual volatility.
    """

    def __init__(
        self,
        prophet_params: Optional[Dict] = None,
        garch_params: Optional[Dict] = None
    ):
        super().__init__(name="ProphetGARCH")
        self.prophet_params = prophet_params or {
            "yearly_seasonality": True,
            "weekly_seasonality": True,
            "daily_seasonality": False,
            "changepoint_prior_scale": 0.05
        }
        self.garch_params = garch_params or {"p": 1, "q": 1, "dist": "t"}

        self._prophet = None
        self._garch = GARCH(**self.garch_params)
        self._decomposition: Dict[str, np.ndarray] = {}

    def fit(self, returns: pd.Series) -> "ProphetGARCH":
        """Fit Prophet-GARCH hybrid model."""
        vol = np.abs(returns)

        prophet_df = pd.DataFrame({
            "ds": returns.index,
            "y": vol.values
        })

        try:
            from prophet import Prophet
            self._prophet = Prophet(**self.prophet_params)
            self._prophet.fit(prophet_df)
            fitted = self._prophet.predict(prophet_df)

            self._decomposition = {
                "trend": fitted["trend"].values,
                "weekly": fitted.get("weekly", np.zeros(len(returns))).values if "weekly" in fitted else np.zeros(len(returns)),
                "yearly": fitted.get("yearly", np.zeros(len(returns))).values if "yearly" in fitted else np.zeros(len(returns)),
                "yhat": fitted["yhat"].values
            }

            residuals = vol.values - fitted["yhat"].values
        except ImportError:
            trend = pd.Series(vol.values).rolling(22).mean().fillna(vol.values[0]).values
            self._decomposition = {
                "trend": trend,
                "weekly": np.zeros(len(returns)),
                "yearly": np.zeros(len(returns)),
                "yhat": trend
            }
            residuals = vol.values - trend

        self._garch.fit(residuals)
        self._is_fitted = True
        self._returns = returns

        return self

    def predict(self, horizon: int = 22) -> VolatilityForecast:
        """Forecast volatility."""
        if not self._is_fitted:
            raise ValueError("Model must be fitted before prediction")

        try:
            future = self._prophet.make_future_dataframe(periods=horizon)
            prophet_forecast = self._prophet.predict(future)
            prophet_vol = prophet_forecast["yhat"].values[-horizon:]
        except:
            prophet_vol = np.full(horizon, self._decomposition["yhat"][-1])

        garch_var = self._garch.forecast(horizon)
        garch_vol = np.sqrt(garch_var)

        total_vol = prophet_vol + garch_vol

        std_err = np.std(self._returns) * np.sqrt(np.arange(1, horizon + 1))

        return VolatilityForecast(
            point_forecast=total_vol,
            lower_bound=total_vol - 1.96 * std_err,
            upper_bound=total_vol + 1.96 * std_err,
            confidence_level=0.95,
            horizon=horizon,
            model_name=self.name,
            decomposition=self._decomposition
        )


class NeuralProphet(BaseVolatilityModel):
    """Neural network enhanced Prophet for volatility forecasting."""

    def __init__(
        self,
        hidden_dim: int = 128,
        num_heads: int = 4,
        num_layers: int = 2,
        ar_sparsity: float = 0.1,
        learning_rate: float = 1e-3
    ):
        super().__init__(name="NeuralProphet")
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.num_layers = num_layers
        self.ar_sparsity = ar_sparsity
        self.learning_rate = learning_rate

    def fit(self, returns: pd.Series, epochs: int = 100) -> "NeuralProphet":
        """Fit Neural Prophet model."""
        import torch
        import torch.nn as nn

        vol = np.abs(returns.values)
        X = self._create_features(returns)
        y = vol[22:]

        X_tensor = torch.from_numpy(X).float()
        y_tensor = torch.from_numpy(y).float()

        self._model = self._build_model(X.shape[1])
        optimizer = torch.optim.Adam(self._model.parameters(), lr=self.learning_rate)
        criterion = nn.MSELoss()

        self._model.train()
        for epoch in range(epochs):
            optimizer.zero_grad()
            predictions = self._model(X_tensor).squeeze()
            loss = criterion(predictions, y_tensor)
            loss.backward()
            optimizer.step()

        self._is_fitted = True
        self._returns = returns
        self._last_features = X[-1:]

        return self

    def _create_features(self, returns: pd.Series) -> np.ndarray:
        """Create features for neural network."""
        vol = np.abs(returns.values)
        features = []

        for lag in [1, 5, 10, 22]:
            features.append(pd.Series(vol).shift(lag).fillna(0).values)

        features.append(pd.Series(vol).rolling(5).mean().fillna(vol[0]).values)
        features.append(pd.Series(vol).rolling(22).mean().fillna(vol[0]).values)

        day_of_week = returns.index.dayofweek.values / 6.0
        month = returns.index.month.values / 12.0
        features.extend([day_of_week, month])

        X = np.column_stack(features)[22:]
        return X

    def _build_model(self, input_dim: int):
        """Build neural network model."""
        import torch.nn as nn

        return nn.Sequential(
            nn.Linear(input_dim, self.hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(self.hidden_dim, 1)
        )

    def predict(self, horizon: int = 22) -> VolatilityForecast:
        """Forecast volatility."""
        import torch

        self._model.eval()
        forecasts = []

        with torch.no_grad():
            features = torch.from_numpy(self._last_features).float()
            for _ in range(horizon):
                pred = self._model(features).item()
                forecasts.append(pred)

        forecasts = np.array(forecasts)

        return VolatilityForecast(
            point_forecast=forecasts,
            lower_bound=forecasts * 0.7,
            upper_bound=forecasts * 1.3,
            confidence_level=0.95,
            horizon=horizon,
            model_name=self.name
        )


class RegimeSwitchingVol(BaseVolatilityModel):
    """Hidden Markov Model for regime-switching volatility."""

    def __init__(self, n_regimes: int = 2):
        super().__init__(name="RegimeSwitching")
        self.n_regimes = n_regimes
        self._transition_matrix: Optional[np.ndarray] = None
        self._regime_means: Optional[np.ndarray] = None
        self._regime_vars: Optional[np.ndarray] = None
        self._smoothed_probs: Optional[np.ndarray] = None

    def fit(self, returns: pd.Series, max_iter: int = 100) -> "RegimeSwitchingVol":
        """Fit regime-switching model using EM algorithm."""
        vol = np.abs(returns.values)
        T = len(vol)

        np.random.seed(42)
        self._regime_means = np.percentile(vol, np.linspace(20, 80, self.n_regimes))
        self._regime_vars = np.ones(self.n_regimes) * np.var(vol)
        self._transition_matrix = np.ones((self.n_regimes, self.n_regimes)) / self.n_regimes

        for _ in range(max_iter):
            gamma = self._e_step(vol)
            self._m_step(vol, gamma)

        self._smoothed_probs = gamma
        self._is_fitted = True
        self._returns = returns

        return self

    def _e_step(self, vol: np.ndarray) -> np.ndarray:
        """E-step: compute smoothed probabilities."""
        T = len(vol)
        gamma = np.zeros((T, self.n_regimes))

        for t in range(T):
            for k in range(self.n_regimes):
                gamma[t, k] = stats.norm.pdf(
                    vol[t], self._regime_means[k], np.sqrt(self._regime_vars[k])
                )

        gamma = gamma / gamma.sum(axis=1, keepdims=True)
        return gamma

    def _m_step(self, vol: np.ndarray, gamma: np.ndarray) -> None:
        """M-step: update parameters."""
        for k in range(self.n_regimes):
            weights = gamma[:, k]
            self._regime_means[k] = np.average(vol, weights=weights)
            self._regime_vars[k] = np.average((vol - self._regime_means[k])**2, weights=weights)

        for i in range(self.n_regimes):
            for j in range(self.n_regimes):
                self._transition_matrix[i, j] = np.sum(gamma[:-1, i] * gamma[1:, j])
            self._transition_matrix[i] /= self._transition_matrix[i].sum()

    def current_regime(self) -> int:
        """Get current most likely regime."""
        return np.argmax(self._smoothed_probs[-1])

    def regime_probabilities(self) -> np.ndarray:
        """Get current regime probabilities."""
        return self._smoothed_probs[-1]

    def transition_matrix(self) -> np.ndarray:
        """Get estimated transition matrix."""
        return self._transition_matrix

    def predict(self, horizon: int = 22) -> VolatilityForecast:
        """Forecast volatility with regime uncertainty."""
        probs = self._smoothed_probs[-1]
        forecasts = np.zeros(horizon)

        for h in range(horizon):
            probs = probs @ self._transition_matrix
            forecasts[h] = np.dot(probs, self._regime_means)

        return VolatilityForecast(
            point_forecast=forecasts,
            lower_bound=forecasts * 0.5,
            upper_bound=forecasts * 2.0,
            confidence_level=0.95,
            horizon=horizon,
            model_name=self.name
        )


class HAR_RV(BaseVolatilityModel):
    """Heterogeneous Autoregressive model for Realized Volatility."""

    def __init__(self):
        super().__init__(name="HAR_RV")
        self._betas: Optional[np.ndarray] = None

    def fit(self, returns: pd.Series) -> "HAR_RV":
        """Fit HAR-RV model."""
        rv = returns**2

        rv_d = rv.values
        rv_w = rv.rolling(5).mean().values
        rv_m = rv.rolling(22).mean().values

        valid = ~(np.isnan(rv_w) | np.isnan(rv_m))
        X = np.column_stack([
            np.ones(valid.sum()),
            rv_d[valid],
            rv_w[valid],
            rv_m[valid]
        ])[:-1]
        y = rv_d[valid][1:]

        self._betas = np.linalg.lstsq(X, y, rcond=None)[0]
        self._is_fitted = True
        self._rv = rv

        return self

    def predict(self, horizon: int = 22) -> VolatilityForecast:
        """Forecast realized volatility."""
        forecasts = np.zeros(horizon)
        rv = self._rv.values

        rv_d = rv[-1]
        rv_w = np.mean(rv[-5:])
        rv_m = np.mean(rv[-22:])

        for h in range(horizon):
            forecasts[h] = self._betas[0] + self._betas[1]*rv_d + self._betas[2]*rv_w + self._betas[3]*rv_m
            rv_d = forecasts[h]

        return VolatilityForecast(
            point_forecast=np.sqrt(forecasts),
            lower_bound=np.sqrt(forecasts) * 0.7,
            upper_bound=np.sqrt(forecasts) * 1.3,
            confidence_level=0.95,
            horizon=horizon,
            model_name=self.name
        )


class RoughVol(BaseVolatilityModel):
    """Rough volatility model based on fractional Brownian motion."""

    def __init__(self, hurst: float = 0.1):
        super().__init__(name="RoughVol")
        self.hurst = hurst

    def fit(self, returns: pd.Series) -> "RoughVol":
        """Estimate rough volatility parameters."""
        vol = np.abs(returns.values)

        lags = np.arange(1, 100)
        m_values = []
        for lag in lags:
            m = np.mean(np.abs(np.diff(np.log(vol + 1e-10), n=lag)))
            m_values.append(m)

        log_lags = np.log(lags)
        log_m = np.log(m_values)
        slope, _ = np.polyfit(log_lags, log_m, 1)
        self.hurst = slope

        self._is_fitted = True
        self._vol = vol

        return self

    def predict(self, horizon: int = 22) -> VolatilityForecast:
        """Forecast using rough volatility."""
        last_vol = self._vol[-1]
        forecasts = np.zeros(horizon)

        for h in range(horizon):
            forecasts[h] = last_vol * ((h + 1) ** (self.hurst - 0.5))

        return VolatilityForecast(
            point_forecast=forecasts,
            lower_bound=forecasts * 0.5,
            upper_bound=forecasts * 2.0,
            confidence_level=0.95,
            horizon=horizon,
            model_name=self.name
        )


__all__ = [
    "ProphetGARCH",
    "NeuralProphet",
    "RegimeSwitchingVol",
    "HAR_RV",
    "RoughVol",
    "GARCH",
    "VolatilityForecast"
]
