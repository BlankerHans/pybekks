<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/BlankerHans/pybekks/main/assets/pybekks-matrix-dark.png">
    <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/BlankerHans/pybekks/main/assets/pybekks-matrix.png">
    <img alt="pybekks" src="https://raw.githubusercontent.com/BlankerHans/pybekks/main/assets/pybekks-matrix.png" width="420">
  </picture>
</p>

<p align="center">
  <strong>Native Python multivariate BEKK-GARCH modeling powered by a C++20 / Eigen / nanobind core.</strong>
</p>

<p align="center">
  <a href="https://pypi.org/project/pybekks/"><img src="https://img.shields.io/pypi/v/pybekks.svg" alt="PyPI version"></a>
  <a href="https://pypi.org/project/pybekks/"><img src="https://img.shields.io/pypi/pyversions/pybekks.svg" alt="Python versions"></a>
  <a href="https://github.com/BlankerHans/pybekks/actions/workflows/ci.yml"><img src="https://github.com/BlankerHans/pybekks/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="https://github.com/BlankerHans/pybekks/blob/main/LICENSE"><img src="https://img.shields.io/badge/license-MIT-green.svg" alt="License: MIT"></a>
</p>

---

`pybekks` brings the full modeling and inference toolkit of the R package [`BEKKs`](https://github.com/alexanderlange53/BEKKs) (Fülle, Lange, Hafner, and Herwartz, 2024, *Journal of Statistical Software*) natively to Python — with **no R runtime, no `rpy2`, and no external BLAS/LAPACK linking required**.

## Features

- **All 6 BEKK(1,1) specifications** in a unified, high-performance C++20/Eigen core:
  - Full BEKK (`"bekk"`), symmetric & asymmetric
  - Diagonal BEKK (`"dbekk"`), symmetric & asymmetric
  - Scalar BEKK (`"sbekk"`), symmetric & asymmetric
- **Fast analytical estimation & exact QML inference:**
  - Analytical observation-level score vectors with BHHH optimization
  - Exact analytical second derivatives (Hessian) for robust **QML sandwich standard errors** (`qml_se=True`), verified against central finite differences across all 6 models
  - GIL-free C++ execution (`nb::gil_scoped_release`) enabling true multi-core threading in Python
- **Complete econometric & risk toolkit:**
  - Multi-step-ahead conditional covariance & volatility forecasting (`forecast()` / `predict()`) with delta-method confidence bands
  - Volatility Impulse Response Functions (`virf()`, Hafner & Herwartz, 2006) with delta-method confidence intervals
  - Reproducible process simulation (`simulate()`, `simulate_bekk()`)
  - Univariate & portfolio Value-at-Risk (`var()`) under `"empirical"`, `"normal"`, and kurtosis-matched `"t"` distributions
  - Multi-threaded rolling-window VaR backtesting (`backtest()`) with **Kupiec (1995)** unconditional coverage and **Christoffersen (1998)** independence & conditional coverage tests
  - **Hosking (1980)** multivariate Portmanteau residual test (`portmanteau_test()`)
- **NumPy & pandas friendly:** Accepts 2D NumPy arrays or pandas DataFrames (preserving column names) without requiring pandas as a hard dependency.

## Installation

```bash
pip install pybekks
```

or with [`uv`](https://docs.astral.sh/uv/):

```bash
uv add pybekks
```

### Development install with `uv`

```bash
git clone https://github.com/BlankerHans/pybekks.git
cd pybekks
uv sync
uv run pytest
```

> **Note:** `CMakeLists.txt` uses local Eigen headers if available (system `Eigen3` or `third_party/eigen`) and otherwise automatically fetches header-only Eigen 3.4.0 via CMake `FetchContent`.

## Quickstart

```python
import numpy as np
from pybekks import BEKKModel, BEKKSpec, bekk_fit

# Example: returns of shape (T, N) — NumPy array or pandas DataFrame
rng = np.random.default_rng(42)
returns = rng.standard_normal((2000, 2))

# 1. Fit a symmetric Full BEKK(1,1) with robust QML sandwich standard errors
res = BEKKModel(returns, BEKKSpec("bekk", asymmetric=False)).fit(qml_se=True)
print(res.summary())

# 2. Fit an asymmetric Diagonal BEKK(1,1)
res_asym = bekk_fit(returns, BEKKSpec("dbekk", asymmetric=True), qml_se=True)

# 3. 10-step-ahead covariance & volatility forecast with 95% delta-method CIs
fc = res.forecast(horizon=10, ci=0.95)
print(fc.volatility)       # shape (10, 2)
print(fc.correlations)     # shape (10, 2, 2)

# 4. Volatility Impulse Response Function (Hafner & Herwartz, 2006)
virf = res.virf(time=500, q=0.05, index_series=0, horizon=20, ci=0.90)

# 5. Portfolio Value-at-Risk & multi-threaded rolling backtest
var_port = res.var(p=0.99, portfolio_weights=[0.5, 0.5], distribution="empirical")
bt = res.backtest(
    window_length=1500,
    p=0.99,
    portfolio_weights=[0.5, 0.5],
    horizon=5,
    distribution="normal",
    max_workers=4,
)
print(bt.summary())

# 6. Diagnostic Hosking (1980) Portmanteau test
pm = res.portmanteau_test(lags=5)
print(f"Portmanteau Q={pm.statistic:.2f}, df={pm.df}, p-value={pm.pvalue:.4f}")
```

## Performance & Numerical Verification

All 6 models are verified against the reference datasets (`StocksBonds` 6,073 × 2 and `GoldStocksBonds` 7,346 × 3) from `BEKKs` as well as against central finite differences for both scores and Hessians:

| Dataset | Shape (T × N) | Model | Params (p) | Fit time (Apple Silicon) | Log-Likelihood |
|---|---|---|---|---|---|
| `StocksBonds` | 6,073 × 2 | Full BEKK (sym.) | 11 | ~115 ms (15 iters) | `-7382.26` |
| `GoldStocksBonds` | 7,346 × 3 | Full BEKK (sym.) | 24 | ~838 ms (50 iters) | `75249.35` |

### Key Algorithmic Improvements over R's `BEKKs`

- **Cholesky-based likelihood & triangular residual solves:** Avoids redundant matrix inversions, determinant overflow/underflow, and accidental SVD fallbacks on lower-triangular Cholesky factors.
- **Fast analytical score evaluation:** Hoists constant derivatives out of the time loop, assembles symmetrized Kronecker forcing blocks in O(N³) (avoiding O(N⁶) dense duplication/elimination products), and computes scores via single matrix-vector products.
- **Exact analytical Hessian:** Derived directly in N × N matrix form for all 6 models (fixing copy-paste, shift, and Kronecker-transpose bugs in `BEKKs`'s `hesse_*` routines).
- **Delta-method forecast confidence bands:** Uses the full parameter covariance matrix (`vcov`) instead of naive corner perturbations θ ± z · se that can violate covariance stationarity on high-persistence series.
- **Corrected diagnostics:** Implements proper Hosking (1980) finite-sample scaling and single χ² p-value evaluation, plus unit-variance standardized portfolio residuals for portfolio VaR.

## References

- Baba, Y., Engle, R. F., Kraft, D. F., & Kroner, K. F. (1990). *Multivariate simultaneous generalized ARCH*. Working Paper, University of California, San Diego.
- Engle, R. F., & Kroner, K. F. (1995). Multivariate simultaneous generalized ARCH. *Econometric Theory*, 11(1), 122–150.
- Fülle, M. J., Lange, A., Hafner, C. M., & Herwartz, H. (2024). BEKKs: An R Package for Estimation of Conditional Volatility of Multivariate Time Series. *Journal of Statistical Software*, 111(4), 1–34. https://doi.org/10.18637/jss.v111.i04
- Hafner, C. M., & Herwartz, H. (2006). Volatility impulse responses for multivariate GARCH models: An exchange rate illustration. *Journal of International Money and Finance*, 25(5), 719–740.
- Hafner, C. M., & Herwartz, H. (2008). Analytical quasi maximum likelihood inference in multivariate volatility models. *Metrika*, 67(2), 219–239.
- Hosking, J. R. M. (1980). The multivariate portmanteau statistic. *Journal of the American Statistical Association*, 75(371), 602–608.
- Kupiec, P. H. (1995). Techniques for verifying the accuracy of risk measurement models. *Journal of Derivatives*, 3(2), 73–84.
- Christoffersen, P. F. (1998). Evaluating interval forecasts. *International Economic Review*, 39(4), 841–862.

## License

MIT License — see [LICENSE](https://github.com/BlankerHans/pybekks/blob/main/LICENSE).
