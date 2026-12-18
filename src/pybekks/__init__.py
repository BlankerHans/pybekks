"""pybekks: Native Python multivariate BEKK-GARCH modeling with a C++20/Eigen core."""

from pybekks import _core
from pybekks.analysis import (
    BacktestResult,
    ForecastResult,
    PortmanteauResult,
    SimulationResult,
    VaRResult,
    VIRFResult,
    backtest_bekk,
    forecast_bekk,
    portmanteau_test,
    simulate_bekk,
    virf_bekk,
)
from pybekks.model import BEKKModel, BEKKResult, bekk_fit
from pybekks.spec import BEKKSpec

__all__ = [
    "BEKKModel",
    "BEKKResult",
    "BEKKSpec",
    "BacktestResult",
    "ForecastResult",
    "PortmanteauResult",
    "SimulationResult",
    "VIRFResult",
    "VaRResult",
    "backtest_bekk",
    "bekk_fit",
    "forecast_bekk",
    "portmanteau_test",
    "simulate_bekk",
    "virf_bekk",
    "_core",
]

__version__ = "0.1.1"
