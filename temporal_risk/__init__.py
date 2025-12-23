"""
Temporal Risk Prophet

Advanced risk forecasting system combining Prophet with deep learning
for volatility prediction and Value-at-Risk estimation.

Author: Dr. Supreeth Mysore
License: MIT
"""

__version__ = "1.0.0"
__author__ = "Dr. Supreeth Mysore"

from temporal_risk.models import (
    ProphetGARCH,
    NeuralProphet,
    RegimeSwitchingVol,
    HAR_RV,
    RoughVol
)
from temporal_risk.risk import (
    VaREstimator,
    PortfolioVaR,
    RiskAttribution,
    ExpectedShortfall
)
from temporal_risk.forecasting import RiskProphet
from temporal_risk.risk.stress_test import StressTest, ScenarioAnalysis

__all__ = [
    "ProphetGARCH",
    "NeuralProphet",
    "RegimeSwitchingVol",
    "HAR_RV",
    "RoughVol",
    "VaREstimator",
    "PortfolioVaR",
    "RiskAttribution",
    "ExpectedShortfall",
    "RiskProphet",
    "StressTest",
    "ScenarioAnalysis"
]
