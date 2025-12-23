"""
Temporal Risk Prophet - Stress Testing

Scenario analysis and stress testing for portfolio risk.

Author: Dr. Supreeth Mysore
"""

from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
import numpy as np
import pandas as pd


@dataclass
class StressScenario:
    """Definition of a stress scenario."""
    name: str
    description: str
    shocks: Dict[str, float]
    correlation_shift: float = 0.0
    volatility_multiplier: float = 1.0


@dataclass
class StressResult:
    """Results from stress test."""
    scenario_name: str
    portfolio_loss: float
    asset_losses: Dict[str, float]
    var_impact: float
    probability: Optional[float] = None


HISTORICAL_SCENARIOS = {
    "2008_financial_crisis": StressScenario(
        name="2008 Financial Crisis",
        description="September-October 2008 market crash",
        shocks={
            "SPY": -0.35,
            "QQQ": -0.42,
            "IWM": -0.38,
            "TLT": 0.15,
            "GLD": 0.08,
            "VIX": 2.50
        },
        correlation_shift=0.3,
        volatility_multiplier=4.0
    ),
    "2020_covid_crash": StressScenario(
        name="COVID-19 Crash",
        description="February-March 2020 pandemic crash",
        shocks={
            "SPY": -0.34,
            "QQQ": -0.28,
            "IWM": -0.41,
            "TLT": 0.20,
            "GLD": 0.05,
            "VIX": 4.00
        },
        correlation_shift=0.4,
        volatility_multiplier=5.0
    ),
    "2022_rates": StressScenario(
        name="2022 Rate Shock",
        description="2022 aggressive rate hiking cycle",
        shocks={
            "SPY": -0.25,
            "QQQ": -0.33,
            "TLT": -0.30,
            "GLD": -0.05,
            "VIX": 1.50
        },
        correlation_shift=0.2,
        volatility_multiplier=2.0
    ),
    "rates_shock_200bp": StressScenario(
        name="200bp Rate Shock",
        description="Sudden 200bp increase in rates",
        shocks={
            "SPY": -0.08,
            "QQQ": -0.12,
            "TLT": -0.15,
            "IEF": -0.10,
            "VIX": 0.50
        },
        correlation_shift=0.1,
        volatility_multiplier=1.5
    ),
    "equity_crash_20pct": StressScenario(
        name="20% Equity Crash",
        description="Sudden 20% equity market decline",
        shocks={
            "SPY": -0.20,
            "QQQ": -0.25,
            "IWM": -0.22,
            "TLT": 0.08,
            "GLD": 0.05,
            "VIX": 2.00
        },
        correlation_shift=0.25,
        volatility_multiplier=3.0
    )
}


class StressTest:
    """Stress testing framework for portfolios."""

    def __init__(
        self,
        scenarios: Optional[List[str]] = None,
        custom_scenarios: Optional[List[StressScenario]] = None
    ):
        self.scenarios: List[StressScenario] = []

        if scenarios:
            for scenario_name in scenarios:
                if scenario_name in HISTORICAL_SCENARIOS:
                    self.scenarios.append(HISTORICAL_SCENARIOS[scenario_name])

        if custom_scenarios:
            self.scenarios.extend(custom_scenarios)

    def run(
        self,
        returns: pd.DataFrame,
        weights: Dict[str, float],
        positions: float = 1_000_000
    ) -> List[StressResult]:
        """Run stress tests on portfolio.

        Args:
            returns: Historical returns DataFrame
            weights: Portfolio weights by symbol
            positions: Total portfolio value

        Returns:
            List of StressResult for each scenario
        """
        results = []

        for scenario in self.scenarios:
            asset_losses = {}
            portfolio_loss = 0.0

            for symbol, weight in weights.items():
                if symbol in scenario.shocks:
                    shock = scenario.shocks[symbol]
                else:
                    shock = self._estimate_shock(returns, symbol, scenario)

                asset_loss = positions * weight * shock
                asset_losses[symbol] = asset_loss
                portfolio_loss += asset_loss

            base_var = self._calculate_var(returns, weights, positions)
            stressed_var = base_var * scenario.volatility_multiplier
            var_impact = stressed_var - base_var

            results.append(StressResult(
                scenario_name=scenario.name,
                portfolio_loss=portfolio_loss,
                asset_losses=asset_losses,
                var_impact=var_impact
            ))

        return results

    def _estimate_shock(
        self,
        returns: pd.DataFrame,
        symbol: str,
        scenario: StressScenario
    ) -> float:
        """Estimate shock for assets not in scenario definition."""
        if symbol not in returns.columns:
            return 0.0

        if "SPY" in scenario.shocks and "SPY" in returns.columns:
            beta = returns[symbol].cov(returns["SPY"]) / returns["SPY"].var()
            return beta * scenario.shocks["SPY"]

        return returns[symbol].quantile(0.01) * scenario.volatility_multiplier

    def _calculate_var(
        self,
        returns: pd.DataFrame,
        weights: Dict[str, float],
        positions: float,
        confidence: float = 0.99
    ) -> float:
        """Calculate portfolio VaR."""
        symbols = list(weights.keys())
        w = np.array([weights[s] for s in symbols])

        available = [s for s in symbols if s in returns.columns]
        if not available:
            return 0.0

        cov = returns[available].cov()
        w_available = np.array([weights[s] for s in available])

        portfolio_vol = np.sqrt(w_available @ cov @ w_available)
        from scipy import stats
        return positions * portfolio_vol * stats.norm.ppf(confidence)

    def summary(self, results: List[StressResult]) -> pd.DataFrame:
        """Generate summary DataFrame of stress test results."""
        data = []
        for r in results:
            data.append({
                "Scenario": r.scenario_name,
                "Portfolio Loss": r.portfolio_loss,
                "VaR Impact": r.var_impact,
                "Loss %": r.portfolio_loss / sum(abs(v) for v in r.asset_losses.values()) * 100 if r.asset_losses else 0
            })
        return pd.DataFrame(data)


class ScenarioAnalysis:
    """Advanced scenario analysis tools."""

    def __init__(self):
        pass

    def historical_stress(
        self,
        returns: pd.DataFrame,
        scenarios: List[str],
        weights: Optional[Dict[str, float]] = None
    ) -> Dict[str, float]:
        """Apply historical stress scenarios."""
        if weights is None:
            weights = {col: 1/len(returns.columns) for col in returns.columns}

        results = {}
        stress_test = StressTest(scenarios=scenarios)

        for result in stress_test.run(returns, weights):
            results[result.scenario_name] = result.portfolio_loss

        return results

    def custom_stress(
        self,
        returns: pd.DataFrame,
        shocks: Dict[str, float],
        weights: Optional[Dict[str, float]] = None,
        positions: float = 1_000_000
    ) -> Dict[str, float]:
        """Apply custom shock scenario."""
        if weights is None:
            weights = {col: 1/len(returns.columns) for col in returns.columns}

        scenario = StressScenario(
            name="Custom",
            description="User-defined scenario",
            shocks=shocks
        )

        stress_test = StressTest(custom_scenarios=[scenario])
        results = stress_test.run(returns, weights, positions)

        return {
            "portfolio_loss": results[0].portfolio_loss,
            "asset_losses": results[0].asset_losses
        }

    def reverse_stress(
        self,
        returns: pd.DataFrame,
        target_loss: float,
        weights: Dict[str, float],
        constraints: Optional[Dict] = None
    ) -> Dict[str, float]:
        """Find scenarios that produce target loss.

        Reverse stress testing identifies what market conditions
        would cause a specific loss level.
        """
        from scipy.optimize import minimize

        symbols = list(weights.keys())
        available = [s for s in symbols if s in returns.columns]

        def objective(shocks):
            portfolio_loss = sum(
                weights[s] * shocks[i] for i, s in enumerate(available)
            )
            return (portfolio_loss - target_loss) ** 2

        bounds = [(-0.5, 0.5) for _ in available]

        if constraints and "max_correlation" in constraints:
            corr = returns[available].corr()
            cons = [{
                "type": "ineq",
                "fun": lambda x: constraints["max_correlation"] - np.corrcoef(x, returns[available].mean())[0, 1]
            }]
        else:
            cons = []

        result = minimize(
            objective,
            x0=np.zeros(len(available)),
            method="SLSQP",
            bounds=bounds,
            constraints=cons
        )

        return dict(zip(available, result.x))

    def sensitivity_analysis(
        self,
        returns: pd.DataFrame,
        weights: Dict[str, float],
        shock_range: Tuple[float, float] = (-0.2, 0.2),
        n_points: int = 20
    ) -> pd.DataFrame:
        """Analyze portfolio sensitivity to market shocks."""
        shocks = np.linspace(shock_range[0], shock_range[1], n_points)
        results = []

        for shock in shocks:
            portfolio_impact = sum(
                weights.get(col, 0) * shock for col in returns.columns
            )
            results.append({
                "shock": shock,
                "portfolio_impact": portfolio_impact
            })

        return pd.DataFrame(results)


__all__ = ["StressTest", "ScenarioAnalysis", "StressScenario", "StressResult", "HISTORICAL_SCENARIOS"]
