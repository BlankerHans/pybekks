<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/BlankerHans/pybekks/main/assets/pybekks-matrix-dark.png">
    <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/BlankerHans/pybekks/main/assets/pybekks-matrix.png">
    <img alt="pybekks" src="https://raw.githubusercontent.com/BlankerHans/pybekks/main/assets/pybekks-matrix.png" width="420">
  </picture>
</p>

<p align="center">
  <strong>Multivariate volatility and covariance forecasting with BEKK-GARCH in Python.</strong>
</p>

<p align="center">
  <a href="https://pypi.org/project/pybekks/"><img src="https://img.shields.io/pypi/v/pybekks.svg" alt="PyPI version"></a>
  <a href="https://pypi.org/project/pybekks/"><img src="https://img.shields.io/pypi/pyversions/pybekks.svg" alt="Python versions"></a>
  <a href="https://github.com/BlankerHans/pybekks/actions/workflows/ci.yml"><img src="https://github.com/BlankerHans/pybekks/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="https://github.com/BlankerHans/pybekks/blob/main/LICENSE"><img src="https://img.shields.io/badge/license-MIT-green.svg" alt="License: MIT"></a>
</p>

---

`pybekks` fits full (`bekk`), diagonal (`dbekk`) and scalar (`sbekk`) BEKK(1,1) models, each with optional asymmetry. Inspired by the R package [BEKKs](https://github.com/alexanderlange53/BEKKs), it uses a C++20/Eigen core and runs without R.

## BEKK(1,1)

The symmetric full BEKK model updates the conditional covariance matrix **Σ**<sub>t</sub> using the previous innovation **ε**<sub>t−1</sub> and covariance **Σ**<sub>t−1</sub>.

<p align="center">
  <strong>Σ</strong><sub>t</sub> = <strong>CC</strong><sup>⊤</sup> + <strong>A</strong><sup>⊤</sup><strong>ε</strong><sub>t−1</sub><strong>ε</strong><sub>t−1</sub><sup>⊤</sup><strong>A</strong> + <strong>G</strong><sup>⊤</sup><strong>Σ</strong><sub>t−1</sub><strong>G</strong>
</p>

**C** is lower triangular. **A** governs how shocks affect volatility, and **G** controls persistence. Their off-diagonal entries allow volatility spillovers across assets.

## Installation

Requires Python 3.11 or later. Install with `pip install pybekks` or `uv add pybekks`.

## Quickstart

Pass a NumPy array or pandas DataFrame with one row per observation and one column per return series.

```python
import numpy as np
from pybekks import BEKKSpec, bekk_fit

returns = np.random.default_rng(42).standard_normal((2000, 2))
fit = bekk_fit(returns, BEKKSpec("bekk"), qml_se=True)

print(fit.summary())
print(fit.H_t[-1])                  # Last fitted covariance matrix Σₜ
print(fit.forecast(horizon=5).H_t)  # Next five covariance matrices
```

Estimation uses Gaussian quasi-maximum likelihood with analytical scores and BHHH optimization. Set `qml_se=True` for robust standard errors based on the analytical Hessian.

Fitted models also support simulation, volatility impulse responses, portfolio Value-at-Risk, rolling backtests and residual diagnostics.

## Development

```bash
git clone https://github.com/BlankerHans/pybekks.git
cd pybekks
uv sync
uv run pytest
```

## References

Fülle, M. J., Lange, A., Hafner, C. M., & Herwartz, H. (2024). BEKKs: An R Package for Estimation of Conditional Volatility of Multivariate Time Series. *Journal of Statistical Software*, 111(4), 1–34. [https://doi.org/10.18637/jss.v111.i04](https://doi.org/10.18637/jss.v111.i04)

## License

[MIT](https://github.com/BlankerHans/pybekks/blob/main/LICENSE).
