from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray

from pybekks import _core
from pybekks.analysis import (
    BacktestResult,
    ForecastResult,
    PortmanteauResult,
    SimulationResult,
    VaRDistribution,
    VaRResult,
    VIRFResult,
    _companion_matrix,
    backtest_bekk,
    compute_var,
    forecast_bekk,
    portmanteau_test,
    simulate_bekk,
    virf_bekk,
)
from pybekks.spec import BEKKSpec
from pybekks.starting_values import default_starting_values, simple_starting_values


class _SingularDataError(ValueError):
    """The initial second moment of the returns is singular."""


def _extract_array_and_names(data: ArrayLike) -> tuple[NDArray[np.float64], tuple[str, ...]]:
    names: tuple[str, ...] | None = None
    if hasattr(data, "columns"):
        cols = getattr(data, "columns")
        names = tuple(str(c) for c in cols)

    arr = np.asarray(data, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"Expected a 2D array of shape (T, N), got shape {arr.shape}.")
    if arr.shape[0] < 2:
        raise ValueError("Data must contain at least 2 observations (rows).")
    if arr.shape[1] < 2:
        raise ValueError("Data must contain at least 2 series (columns).")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Data contains NaN or infinite values.")
    if np.linalg.matrix_rank(arr) < arr.shape[1]:
        raise _SingularDataError(
            "Returns must have full column rank for the initial covariance. "
            "Check for zero or linearly dependent series and too few observations."
        )

    if names is None:
        names = tuple(f"y{i + 1}" for i in range(arr.shape[1]))

    return np.ascontiguousarray(arr, dtype=np.float64), names


def _fit_mean(
    data: NDArray[np.float64], spec: BEKKSpec
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Return intercept, lag matrices (lag, response, predictor) and fitted means."""
    t, n = data.shape
    p = int(spec.lags or 0)
    if not p:
        intercept = data.mean(axis=0) if spec.mean == "constant" else np.zeros(n)
        return intercept, np.empty((0, n, n)), np.broadcast_to(intercept, data.shape)

    # Leave enough residual degrees of freedom for a full-rank innovation covariance.
    if t - p < 1 + p * n + n:
        raise ValueError(f"Too few observations for {p} lags and {n} series.")
    design = np.column_stack([np.ones(t - p)] + [data[p - i:t - i] for i in range(1, p + 1)])
    beta, _, rank, _ = np.linalg.lstsq(design, data[p:], rcond=None)
    if rank < design.shape[1]:
        raise _SingularDataError("The vector autoregression design must have full column rank.")
    return beta[0], beta[1:].reshape(p, n, n).transpose(0, 2, 1), design @ beta


def _format_matrix(title: str, mat: NDArray[np.float64], names: Sequence[str]) -> str:
    col_w = max(10, *(len(n) + 2 for n in names))
    header = f"{'':>{col_w}}" + "".join(f"{n:>{col_w}}" for n in names)
    lines = [title, header]
    for name, row in zip(names, mat):
        row_str = "".join(f"{val:>{col_w}.4f}" for val in row)
        lines.append(f"{name:>{col_w}}{row_str}")
    return "\n".join(lines)


@dataclass
class BEKKResult:
    """Fitted BEKK(1,1) with conditional covariances ``Sig_t`` of shape (T, N, N).

    Fitted returns ``data``, means ``mu_t`` and innovations ``eps_t`` exclude
    initial lag rows. The lag matrices in ``mean_coefficients`` are indexed by
    lag, response and predictor. BEKK standard errors condition on this fit.
    The suffix ``_tstat`` denotes coefficient t-statistics, not a time index.
    """

    spec: BEKKSpec
    series_names: tuple[str, ...]
    data: NDArray[np.float64]
    signs: NDArray[np.float64]
    expected_indicator: float
    C: NDArray[np.float64]
    A: NDArray[np.float64]
    B: NDArray[np.float64] | None
    G: NDArray[np.float64]
    C_se: NDArray[np.float64]
    A_se: NDArray[np.float64]
    B_se: NDArray[np.float64] | None
    G_se: NDArray[np.float64]
    C_tstat: NDArray[np.float64]
    A_tstat: NDArray[np.float64]
    B_tstat: NDArray[np.float64] | None
    G_tstat: NDArray[np.float64]
    theta: NDArray[np.float64]
    se: NDArray[np.float64]
    t_values: NDArray[np.float64]
    vcov: NDArray[np.float64]
    qml_se: bool
    log_likelihood: float
    aic: float
    bic: float
    n_obs: int
    n_series: int
    n_params: int
    n_iter: int
    converged: bool
    valid: bool
    likelihood_history: NDArray[np.float64]
    Sig_t: NDArray[np.float64]
    residuals: NDArray[np.float64]

    mean_intercept: NDArray[np.float64]
    mean_coefficients: NDArray[np.float64]
    mu_t: NDArray[np.float64]
    eps_t: NDArray[np.float64]

    @property
    def z_t(self) -> NDArray[np.float64]:
        """Standardized innovations zₜ = Lₜ⁻¹ εₜ with Σₜ = Lₜ Lₜᵀ (Cholesky)."""
        return self.residuals

    # Read aliases for results from the 0.1.0 API.
    @property
    def H_t(self) -> NDArray[np.float64]:
        return self.Sig_t

    @property
    def C_t(self) -> NDArray[np.float64]:
        return self.C_tstat

    @property
    def A_t(self) -> NDArray[np.float64]:
        return self.A_tstat

    @property
    def B_t(self) -> NDArray[np.float64] | None:
        return self.B_tstat

    @property
    def G_t(self) -> NDArray[np.float64]:
        return self.G_tstat

    @property
    def conditional_volatility(self) -> NDArray[np.float64]:
        """Conditional standard deviations of shape (T, N)."""
        diag = np.diagonal(self.Sig_t, axis1=1, axis2=2)
        return np.sqrt(np.maximum(diag, 0.0))

    @property
    def conditional_correlations(self) -> NDArray[np.float64]:
        """Conditional correlation matrices of shape (T, N, N)."""
        vol = self.conditional_volatility
        denom = vol[:, :, None] * vol[:, None, :]
        with np.errstate(divide="ignore", invalid="ignore"):
            corr = np.where(denom > 0.0, self.Sig_t / denom, 0.0)
        return corr

    def forecast(self, horizon: int = 1, ci: float = 0.95, *, compute_ci: bool = True) -> ForecastResult:
        """Forecast conditional covariances and volatilities ``horizon`` steps ahead."""
        return forecast_bekk(self, horizon=horizon, ci=ci, compute_ci=compute_ci)

    predict = forecast

    def simulate(self, n_obs: int = 1000, seed: int = 42) -> SimulationResult:
        """Simulate synthetic returns and covariances from this fitted model."""
        return simulate_bekk(
            self.spec,
            self.theta,
            n_obs=n_obs,
            n_series=self.n_series,
            expected_signs=self.expected_indicator if self.spec.asymmetric else None,
            seed=seed,
            mean_intercept=self.mean_intercept,
            mean_coefficients=self.mean_coefficients,
        )

    def virf(
        self,
        time: int = 0,
        q: float = 0.05,
        index_series: int = 0,
        horizon: int = 10,
        ci: float = 0.90,
        time_shock: bool = False,
    ) -> VIRFResult:
        """Compute Volatility Impulse Response Functions (Hafner & Herwartz, 2006)."""
        return virf_bekk(
            self,
            time=time,
            q=q,
            index_series=index_series,
            horizon=horizon,
            ci=ci,
            time_shock=time_shock,
        )

    def var(
        self,
        p: float = 0.99,
        portfolio_weights: ArrayLike | None = None,
        distribution: VaRDistribution = "empirical",
        *,
        window: int | None = None,
        df: float | None = None,
    ) -> VaRResult:
        """Compute in-sample VaR and ES per series or for fixed portfolio weights.

        Use p=0.99 for the 1% lower tail. The default empirical method uses
        all fitted standardized returns. FHS and historical simulation use
        the preceding window (default 1000), with NaN during warm-up.
        Student-t uses df > 2 or estimates it from excess kurtosis.

        The result stores signed returns in var and es, losses in var_loss and es_loss.
        """
        return compute_var(
            Sig_t=self.Sig_t,
            data=self.data if distribution == "historical" else self.eps_t,
            mu_t=self.mu_t,
            Sig_t_in_sample=self.Sig_t,
            series_names=self.series_names,
            p=p,
            portfolio_weights=portfolio_weights,
            distribution=distribution,
            window=window,
            df=df,
        )

    es = var

    def portmanteau_test(self, lags: int = 5) -> PortmanteauResult:
        """Hosking (1980) multivariate Portmanteau diagnostic test on residuals."""
        return portmanteau_test(self, lags=lags)

    def summary(self) -> str:
        """Return a formatted econometrics summary table."""
        sep = "=" * 68
        sym_label = "asymmetric" if self.spec.asymmetric else "symmetric"
        se_label = "QML Sandwich (exact Hessian)" if self.qml_se else "BHHH (OPG)"
        lines = [
            sep,
            f"BEKK(1,1) Estimation Summary ({self.spec.model_type.upper()}, {sym_label})",
            sep,
            f"Observations (T):   {self.n_obs}",
            f"Series (N):         {self.n_series} ({', '.join(self.series_names)})",
            f"Conditional mean:   {self.spec.mean}" + (f"({self.spec.lags})" if self.spec.lags else ""),
            f"Parameters (p):     {self.n_params}",
            f"Standard Errors:    {se_label}",
            f"Log-Likelihood:     {self.log_likelihood:.4f}",
            f"AIC:                {self.aic:.4f}",
            f"BIC:                {self.bic:.4f}",
            f"Iterations:         {self.n_iter} (converged={self.converged})",
            f"Stationary & Valid: {self.valid}",
            "-" * 68,
            _format_matrix("C (lower-triangular):", self.C, self.series_names),
        ]

        if self.spec.model_type == "sbekk":
            nc = self.n_series * (self.n_series + 1) // 2
            lines.append("")
            lines.append("Scalar parameters:")
            if self.spec.asymmetric:
                names_s = ("a (ARCH)", "b (Asym)", "g (GARCH)")
                vals_s = self.theta[nc : nc + 3]
                ses_s = self.se[nc : nc + 3]
                ts_s = self.t_values[nc : nc + 3]
            else:
                names_s = ("a (ARCH)", "g (GARCH)")
                vals_s = self.theta[nc : nc + 2]
                ses_s = self.se[nc : nc + 2]
                ts_s = self.t_values[nc : nc + 2]
            lines.append(f"  {'Param':<12} {'Estimate':>10} {'Std.Err':>10} {'t-stat':>10}")
            for nm, v, s, t in zip(names_s, vals_s, ses_s, ts_s):
                lines.append(f"  {nm:<12} {v:>10.4f} {s:>10.4f} {t:>10.2f}")
        else:
            lines.extend(["", _format_matrix("A (ARCH):", self.A, self.series_names)])
            if self.B is not None:
                lines.extend(["", _format_matrix("B (Asymmetry):", self.B, self.series_names)])
            lines.extend(["", _format_matrix("G (GARCH):", self.G, self.series_names)])

        lines.append(sep)
        return "\n".join(lines)

    def __str__(self) -> str:
        return self.summary()


class BEKKModel:
    """Multivariate BEKK(1,1) conditional volatility model.

    Supports Full (``"bekk"``), Diagonal (``"dbekk"``), and Scalar (``"sbekk"``)
    models in both symmetric and asymmetric variants.
    """

    def __init__(self, data: ArrayLike, spec: BEKKSpec | None = None) -> None:
        self.data, self.series_names = _extract_array_and_names(data)
        self.spec = spec if spec is not None else BEKKSpec()

    def _resolve_starting_values(self, eps_t: NDArray[np.float64]) -> NDArray[np.float64]:
        init = self.spec.init_values
        if init is None or (isinstance(init, str) and init == "grid"):
            return default_starting_values(eps_t, self.spec)
        if isinstance(init, str) and init == "simple":
            return simple_starting_values(eps_t, self.spec)
        theta = np.asarray(init, dtype=np.float64).ravel()
        expected = _core.num_params(self.spec.cpp_model_type, self.spec.asymmetric, self.data.shape[1])
        if theta.shape != (expected,):
            raise ValueError(f"Expected init_values of length {expected}, got shape {theta.shape}.")
        return np.ascontiguousarray(theta, dtype=np.float64)

    def fit(
        self,
        *,
        qml_se: bool = False,
        max_iter: int = 50,
        crit: float = 1e-9,
        legacy_t0_c_deriv: bool = False,
        warn_on_failure: bool = True,
    ) -> BEKKResult:
        """Estimate the BEKK(1,1) model using the BHHH algorithm.

        Parameters
        ----------
        qml_se : bool, default=False
            If ``True``, computes robust QML sandwich standard errors using the
            exact analytical Hessian ``H^{-1} (S^T S) H^{-1}``. Otherwise uses BHHH
            outer-product-of-gradients standard errors ``(S^T S)^{-1}``.
        max_iter : int, default=50
            Maximum number of BHHH iterations.
        crit : float, default=1e-9
            Both observed and BHHH-predicted gains must be below
            ``sqrt(crit * abs(log_likelihood))`` for convergence.
        legacy_t0_c_deriv : bool, default=False
            Replicates R ``BEKKs``'s non-zero ``dSig/dC`` at ``t=0`` for exact comparison.
        warn_on_failure : bool, default=True
            Emit a warning for invalid or unconverged fits. Rolling backtests
            aggregate these failures across windows instead.
        """
        intercept, coefficients, mu_t = _fit_mean(self.data, self.spec)
        data = self.data[len(coefficients):]
        n_obs, n_series = data.shape
        eps_t = data if self.spec.mean == "zero" else data - mu_t
        if self.spec.mean != "zero" and np.linalg.matrix_rank(eps_t) < n_series:
            raise _SingularDataError("Mean-adjusted innovations must have full column rank.")
        signs = self.spec.resolve_signs(n_series)
        exp_ind = float(_core.expected_indicator(eps_t, signs)) if self.spec.asymmetric else 0.0
        theta_init = self._resolve_starting_values(eps_t)

        bhh = _core.bhh(
            eps_t,
            theta_init,
            self.spec.cpp_model_type,
            self.spec.asymmetric,
            signs,
            max_iter=max_iter,
            crit=crit,
            qml_se=qml_se,
            legacy_t0_c_deriv=legacy_t0_c_deriv,
        )

        theta = np.asarray(bhh.theta, dtype=np.float64)
        se = np.asarray(bhh.se, dtype=np.float64)
        t_values = np.asarray(bhh.t_values, dtype=np.float64)
        vcov = np.asarray(bhh.vcov, dtype=np.float64)

        mats = _core.unpack_theta(theta, n_series, self.spec.cpp_model_type, self.spec.asymmetric)
        se_mats = _core.unpack_theta(se, n_series, self.spec.cpp_model_type, self.spec.asymmetric)
        t_mats = _core.unpack_theta(t_values, n_series, self.spec.cpp_model_type, self.spec.asymmetric)

        C = np.asarray(mats.C, dtype=np.float64)
        A = np.asarray(mats.A, dtype=np.float64)
        B = np.asarray(mats.B, dtype=np.float64) if self.spec.asymmetric else None
        G = np.asarray(mats.G, dtype=np.float64)

        filt = _core.filter(eps_t, theta, self.spec.cpp_model_type, self.spec.asymmetric, signs)
        Sig_t = np.asarray(filt.Sig_flat, dtype=np.float64).reshape(n_obs, n_series, n_series)
        residuals = np.asarray(filt.residuals, dtype=np.float64)

        n_params = int(theta.size + coefficients.size + (n_series if self.spec.mean != "zero" else 0))
        ll = float(bhh.log_likelihood)
        aic = 2.0 * n_params - 2.0 * ll
        bic = np.log(n_obs) * n_params - 2.0 * ll
        valid = bool(
            _core.valid_model(theta, n_series, self.spec.cpp_model_type, self.spec.asymmetric, exp_ind)
        )
        converged = bool(bhh.converged)

        if len(coefficients) and np.max(np.abs(np.linalg.eigvals(_companion_matrix(coefficients)))) >= 1:
            valid = False
            if warn_on_failure:
                warnings.warn("Estimated vector autoregression is unstable (valid=False).", UserWarning, stacklevel=2)
        elif warn_on_failure and not valid:
            warnings.warn(
                "Estimated BEKK parameters violate stationarity or sign constraints "
                "(valid=False). Consider adjusting init_values or max_iter.",
                UserWarning,
                stacklevel=2,
            )
        elif warn_on_failure and not converged:
            warnings.warn(
                f"BHHH optimizer did not converge after {bhh.n_iter} iterations (max_iter={max_iter}). "
                "Consider increasing max_iter or adjusting init_values.",
                UserWarning,
                stacklevel=2,
            )

        return BEKKResult(
            spec=self.spec,
            series_names=self.series_names,
            data=data,
            mean_intercept=intercept,
            mean_coefficients=coefficients,
            mu_t=mu_t,
            eps_t=eps_t,
            signs=signs,
            expected_indicator=exp_ind,
            C=C,
            A=A,
            B=B,
            G=G,
            C_se=np.asarray(se_mats.C, dtype=np.float64),
            A_se=np.asarray(se_mats.A, dtype=np.float64),
            B_se=np.asarray(se_mats.B, dtype=np.float64) if self.spec.asymmetric else None,
            G_se=np.asarray(se_mats.G, dtype=np.float64),
            C_tstat=np.asarray(t_mats.C, dtype=np.float64),
            A_tstat=np.asarray(t_mats.A, dtype=np.float64),
            B_tstat=np.asarray(t_mats.B, dtype=np.float64) if self.spec.asymmetric else None,
            G_tstat=np.asarray(t_mats.G, dtype=np.float64),
            theta=theta,
            se=se,
            t_values=t_values,
            vcov=vcov,
            qml_se=qml_se,
            log_likelihood=ll,
            aic=float(aic),
            bic=float(bic),
            n_obs=n_obs,
            n_series=n_series,
            n_params=n_params,
            n_iter=int(bhh.n_iter),
            converged=bool(bhh.converged),
            valid=valid,
            likelihood_history=np.asarray(bhh.likelihood_history, dtype=np.float64),
            Sig_t=Sig_t,
            residuals=residuals,
        )

    def backtest(
        self,
        window_length: int = 1000,
        p: float = 0.99,
        portfolio_weights: ArrayLike | None = None,
        horizon: int = 1,
        distribution: VaRDistribution = "empirical",
        max_workers: int = 1,
        max_iter: int = 50,
        crit: float = 1e-9,
    ) -> BacktestResult:
        """Run a rolling-window VaR backtest with Kupiec and Christoffersen tests.

        Fit each window of ``window_length`` observations and forecast the next
        ``horizon`` observations without fitting the full sample.
        """
        return backtest_bekk(
            self,
            window_length=window_length,
            p=p,
            portfolio_weights=portfolio_weights,
            horizon=horizon,
            distribution=distribution,
            max_workers=max_workers,
            max_iter=max_iter,
            crit=crit,
        )


def bekk_fit(
    data: ArrayLike,
    spec: BEKKSpec | None = None,
    *,
    qml_se: bool = False,
    max_iter: int = 50,
    crit: float = 1e-9,
    legacy_t0_c_deriv: bool = False,
) -> BEKKResult:
    """Functional convenience wrapper around ``BEKKModel(data, spec).fit(...)``."""
    return BEKKModel(data, spec=spec).fit(
        qml_se=qml_se,
        max_iter=max_iter,
        crit=crit,
        legacy_t0_c_deriv=legacy_t0_c_deriv,
    )
