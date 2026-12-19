from __future__ import annotations

import warnings
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy import stats

from pybekks import _core
from pybekks.spec import BEKKSpec

if TYPE_CHECKING:
    from pybekks.model import BEKKModel, BEKKResult

VaRDistribution = Literal["empirical", "normal", "t", "fhs", "historical"]


def _cov_to_vol_and_corr(Sig_t: NDArray[np.float64]) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Extract conditional standard deviations (T, N) and correlations (T, N, N) from Sig_t (T, N, N)."""
    diag = np.diagonal(Sig_t, axis1=1, axis2=2)
    vol = np.sqrt(np.maximum(diag, 0.0))
    denom = vol[:, :, None] * vol[:, None, :]
    with np.errstate(divide="ignore", invalid="ignore"):
        corr = np.where(denom > 0.0, Sig_t / denom, 0.0)
    return vol, corr


def _forecast_path(
    Sig_last: NDArray[np.float64],
    eps_last: NDArray[np.float64],
    theta: NDArray[np.float64],
    spec: BEKKSpec,
    signs: NDArray[np.float64],
    expected_ind: float,
    horizon: int,
) -> NDArray[np.float64]:
    """Compute exact multi-step-ahead conditional expectation E_T[Sig_{T+h}] for h = 1..horizon."""
    n = Sig_last.shape[0]
    mats = _core.unpack_theta(theta, n, spec.cpp_model_type, spec.asymmetric)
    C = np.asarray(mats.C, dtype=np.float64)
    A = np.asarray(mats.A, dtype=np.float64)
    B = np.asarray(mats.B, dtype=np.float64)
    G = np.asarray(mats.G, dtype=np.float64)
    CC = C @ C.T

    Sig_out = np.empty((horizon, n, n), dtype=np.float64)
    eps_outer = np.outer(eps_last, eps_last)

    ind_last = 0
    if spec.asymmetric:
        ind_last = 1 if np.all(signs * eps_last >= 0.0) else 0

    # Step h = 1 uses realized eps_T and Sig_T
    if spec.model_type == "sbekk":
        a_s, b_s, g_s = float(mats.a_scalar), float(mats.b_scalar), float(mats.g_scalar)
        arch_w = a_s + (b_s if ind_last else 0.0)
        Sig_cur = CC + arch_w * eps_outer + g_s * Sig_last
        Sig_out[0] = Sig_cur
        # Steps h >= 2 use E_T[eps_{T+h-1} eps_{T+h-1}^T] = Sig_{T+h-1}
        pers = a_s + (expected_ind * b_s if spec.asymmetric else 0.0) + g_s
        for h in range(1, horizon):
            Sig_cur = CC + pers * Sig_cur
            Sig_out[h] = Sig_cur
    else:
        Sig_cur = CC + A.T @ eps_outer @ A + G.T @ Sig_last @ G
        if spec.asymmetric and ind_last:
            Sig_cur = Sig_cur + B.T @ eps_outer @ B
        Sig_out[0] = 0.5 * (Sig_cur + Sig_cur.T)
        for h in range(1, horizon):
            Sig_next = CC + A.T @ Sig_cur @ A + G.T @ Sig_cur @ G
            if spec.asymmetric:
                Sig_next = Sig_next + expected_ind * (B.T @ Sig_cur @ B)
            Sig_cur = 0.5 * (Sig_next + Sig_next.T)
            Sig_out[h] = Sig_cur

    return Sig_out


def _return_path(
    intercept: NDArray[np.float64],
    coefficients: NDArray[np.float64],
    history: NDArray[np.float64],
    innovations: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Recurse on past returns, using zero future innovations for forecasts."""
    p = len(coefficients)
    if not p:
        return intercept + innovations
    path = np.vstack((history[-p:], innovations + intercept))
    for t in range(p, len(path)):
        path[t] += np.einsum("lij,lj->i", coefficients, path[t-p:t][::-1])
    return path[p:]


def _companion_matrix(coefficients: NDArray[np.float64]) -> NDArray[np.float64]:
    p, n, _ = coefficients.shape
    transition = np.eye(p * n, k=-n)
    transition[:n] = np.hstack(coefficients)
    return transition


def _return_covariances(
    innovations: NDArray[np.float64], coefficients: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Propagate innovation covariances through the autoregression in companion form."""
    p, n, _ = coefficients.shape
    if not p or len(innovations) == 1:
        return innovations
    transition = _companion_matrix(coefficients)
    state = np.zeros_like(transition)
    cov = np.empty_like(innovations)
    for h, sigma in enumerate(innovations):
        state = transition @ state @ transition.T
        state[:n, :n] += sigma
        cov[h] = state[:n, :n]
    return cov


@dataclass
class ForecastResult:
    """Multi-step-ahead conditional covariance & volatility forecast."""

    Sig_t: NDArray[np.float64]
    volatility: NDArray[np.float64]
    correlations: NDArray[np.float64]
    Sig_t_lower: NDArray[np.float64] | None
    Sig_t_upper: NDArray[np.float64] | None
    volatility_lower: NDArray[np.float64] | None
    volatility_upper: NDArray[np.float64] | None
    horizon: int
    ci: float
    series_names: tuple[str, ...]
    _fit_result: BEKKResult
    mu_t: NDArray[np.float64]

    @property
    def H_t(self) -> NDArray[np.float64]:
        return self.Sig_t

    @property
    def H_t_lower(self) -> NDArray[np.float64] | None:
        return self.Sig_t_lower

    @property
    def H_t_upper(self) -> NDArray[np.float64] | None:
        return self.Sig_t_upper

    def var(
        self,
        p: float = 0.99,
        portfolio_weights: ArrayLike | None = None,
        distribution: VaRDistribution = "empirical",
        *,
        window: int | None = None,
        df: float | None = None,
    ) -> VaRResult:
        """Compute VaR and ES per forecast step using the fitted history.

        FHS and historical simulation use the last window (default 1000)
        at the forecast origin, capped by the available fitted observations
        when lags are used. Student-t accepts fixed df > 2.

        The result stores signed returns in var and es, losses in var_loss and es_loss.
        """
        if window is None and self._fit_result.spec.lags and distribution in ("fhs", "historical"):
            window = min(1000, self._fit_result.n_obs)
        return compute_var(
            Sig_t=self.Sig_t,
            data=self._fit_result.data if distribution == "historical" else self._fit_result.eps_t,
            mu_t=self.mu_t,
            Sig_t_in_sample=self._fit_result.Sig_t,
            series_names=self.series_names,
            p=p,
            portfolio_weights=portfolio_weights,
            distribution=distribution,
            window=window,
            df=df,
            forecast=True,
        )

    es = var


def forecast_bekk(
    result: BEKKResult,
    horizon: int = 1,
    ci: float = 0.95,
    *,
    compute_ci: bool = True,
) -> ForecastResult:
    """Forecast conditional covariances, volatilities, and correlations ``horizon`` steps ahead.

    Forecast covariances include propagation through the conditional mean.
    Delta-method bands account for BEKK filtering and estimation uncertainty
    conditional on the fitted mean coefficients.
    """
    if horizon < 1:
        raise ValueError("horizon must be >= 1.")
    if not (0.0 < ci < 1.0):
        raise ValueError("ci must lie in (0, 1).")

    eps_last = result.eps_t[-1]
    mu_fc = _return_path(
        result.mean_intercept, result.mean_coefficients, result.data, np.zeros((horizon, result.n_series))
    )

    def path(last: NDArray[np.float64], theta: NDArray[np.float64]) -> NDArray[np.float64]:
        innovation_cov = _forecast_path(
            last, eps_last, theta, result.spec, result.signs, result.expected_indicator, horizon
        )
        return _return_covariances(innovation_cov, result.mean_coefficients)

    Sig_fc = path(result.Sig_t[-1], result.theta)
    vol, corr = _cov_to_vol_and_corr(Sig_fc)

    if not compute_ci:
        return ForecastResult(
            mu_t=mu_fc,
            Sig_t=Sig_fc,
            volatility=vol,
            correlations=corr,
            Sig_t_lower=None,
            Sig_t_upper=None,
            volatility_lower=None,
            volatility_upper=None,
            horizon=horizon,
            ci=ci,
            series_names=result.series_names,
            _fit_result=result,
        )

    # Delta-method confidence bands using full parameter vcov (BHHH or QML sandwich)
    # Re-filter Sig_T(theta +/- step) so dSig_T / dtheta is properly accounted for.
    p = result.theta.size
    n = result.n_series
    eps = 1e-6
    jac_Sig = np.empty((Sig_fc.size, p), dtype=np.float64)
    jac_vol = np.empty((vol.size, p), dtype=np.float64)

    for k in range(p):
        step = np.zeros(p, dtype=np.float64)
        h_k = eps * max(1.0, abs(float(result.theta[k])))
        step[k] = h_k

        th_p = result.theta + step
        th_m = result.theta - step

        filt_p = _core.filter(result.eps_t, th_p, result.spec.cpp_model_type, result.spec.asymmetric, result.signs)
        filt_m = _core.filter(result.eps_t, th_m, result.spec.cpp_model_type, result.spec.asymmetric, result.signs)
        Sig_last_p = np.asarray(filt_p.Sig_flat[-1], dtype=np.float64).reshape(n, n)
        Sig_last_m = np.asarray(filt_m.Sig_flat[-1], dtype=np.float64).reshape(n, n)

        Sig_p = path(Sig_last_p, th_p)
        Sig_m = path(Sig_last_m, th_m)
        vol_p, _ = _cov_to_vol_and_corr(Sig_p)
        vol_m, _ = _cov_to_vol_and_corr(Sig_m)

        jac_Sig[:, k] = (Sig_p.ravel() - Sig_m.ravel()) / (2.0 * h_k)
        jac_vol[:, k] = (vol_p.ravel() - vol_m.ravel()) / (2.0 * h_k)

    z = float(stats.norm.ppf(0.5 + 0.5 * ci))

    se_Sig = np.sqrt(np.maximum(np.sum((jac_Sig @ result.vcov) * jac_Sig, axis=1), 0.0)).reshape(Sig_fc.shape)
    se_vol = np.sqrt(np.maximum(np.sum((jac_vol @ result.vcov) * jac_vol, axis=1), 0.0)).reshape(vol.shape)

    Sig_lo = Sig_fc - z * se_Sig
    Sig_hi = Sig_fc + z * se_Sig
    vol_lo = np.maximum(vol - z * se_vol, 0.0)
    vol_hi = vol + z * se_vol

    return ForecastResult(
        mu_t=mu_fc,
        Sig_t=Sig_fc,
        volatility=vol,
        correlations=corr,
        Sig_t_lower=Sig_lo,
        Sig_t_upper=Sig_hi,
        volatility_lower=vol_lo,
        volatility_upper=vol_hi,
        horizon=horizon,
        ci=ci,
        series_names=result.series_names,
        _fit_result=result,
    )


@dataclass
class SimulationResult:
    """Simulated multivariate returns and conditional covariance path."""

    returns: NDArray[np.float64]
    Sig_t: NDArray[np.float64]
    _innovations: NDArray[np.float64] | None = None

    @property
    def eps_t(self) -> NDArray[np.float64]:
        """Simulated innovations εₜ before applying the mean equation."""
        return self.returns if self._innovations is None else self._innovations

    @property
    def H_t(self) -> NDArray[np.float64]:
        return self.Sig_t

    @property
    def conditional_volatility(self) -> NDArray[np.float64]:
        vol, _ = _cov_to_vol_and_corr(self.Sig_t)
        return vol

    @property
    def conditional_correlations(self) -> NDArray[np.float64]:
        _, corr = _cov_to_vol_and_corr(self.Sig_t)
        return corr


def simulate_bekk(
    spec: BEKKSpec,
    theta: ArrayLike,
    n_obs: int,
    n_series: int,
    *,
    expected_signs: float | None = None,
    seed: int = 42,
    mean_intercept: ArrayLike | None = None,
    mean_coefficients: ArrayLike | None = None,
) -> SimulationResult:
    """Simulate BEKK with zero initial return lags and optional mean parameters."""
    theta_arr = np.ascontiguousarray(np.asarray(theta, dtype=np.float64).ravel())
    signs = spec.resolve_signs(n_series)
    exp_s = float(expected_signs) if expected_signs is not None else (0.5**n_series if spec.asymmetric else 0.0)

    sim = _core.simulate(
        theta_arr,
        n_obs,
        n_series,
        spec.cpp_model_type,
        spec.asymmetric,
        signs,
        exp_s,
        int(seed),
    )
    returns = np.asarray(sim.returns, dtype=np.float64)
    Sig_t = np.asarray(sim.Sig_flat, dtype=np.float64).reshape(n_obs, n_series, n_series)
    if spec.mean == "zero":
        return SimulationResult(returns=returns, Sig_t=Sig_t)
    intercept = np.asarray(mean_intercept, dtype=np.float64)
    if intercept.shape != (n_series,):
        raise ValueError("mean_intercept must have one entry per series.")
    p = spec.lags or 0
    coefficients = np.asarray(mean_coefficients, dtype=np.float64) if p else np.empty((0, n_series, n_series))
    if coefficients.shape != (p, n_series, n_series):
        raise ValueError("mean_coefficients must have shape (lags, n_series, n_series).")
    path = _return_path(intercept, coefficients, np.zeros((p, n_series)), returns)
    return SimulationResult(returns=path, Sig_t=Sig_t, _innovations=returns)


@dataclass
class VIRFResult:
    """Volatility Impulse Response Function (Hafner & Herwartz, 2006)."""

    virf: NDArray[np.float64]
    lower: NDArray[np.float64]
    upper: NDArray[np.float64]
    se: NDArray[np.float64]
    shock: NDArray[np.float64]
    labels: tuple[str, ...]
    time: int
    q: float
    index_series: int
    ci: float


def _symmetric_inv_sqrt_residuals(
    data: NDArray[np.float64], Sig_t: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Compute order-invariant standardized residuals xi_t = Sig_t^{-1/2} eps_t via symmetric eigendecomposition."""
    evals, evecs = np.linalg.eigh(Sig_t)  # (T, N), (T, N, N)
    inv_sqrt_evals = 1.0 / np.sqrt(np.maximum(evals, 1e-18))
    # Sig_t^{-1/2} eps_t = Q diag(lambda^{-1/2}) Q^T eps_t
    proj = np.einsum("tji,tj->ti", evecs, data)
    return np.einsum("tij,tj->ti", evecs, inv_sqrt_evals * proj)


def virf_bekk(
    result: BEKKResult,
    time: int = 0,
    q: float = 0.05,
    index_series: int = 0,
    horizon: int = 10,
    ci: float = 0.90,
    time_shock: bool = False,
) -> VIRFResult:
    """Compute Volatility Impulse Response Functions (VIRF) with delta-method confidence bands.

    Uses the symmetric matrix square root ``Sig_t^{1/2}`` consistently for both
    residual standardization ``xi_t = Sig_t^{-1/2} eps_t`` and shock propagation
    (Hafner & Herwartz, 2006), ensuring order invariance and exact recovery of
    ``eps_t eps_t^T - Sig_t`` when ``time_shock=True``.

    Parameters
    ----------
    result : BEKKResult
        Fitted symmetric BEKK model.
    time : int, default=0
        0-based observation index at which the shock occurs.
    q : float, default=0.05
        Residual quantile used to construct the shock when ``time_shock=False``.
    index_series : int, default=0
        0-based index of the shocked series when ``time_shock=False``.
    horizon : int, default=10
        Number of forecast periods for the impulse response.
    ci : float, default=0.90
        Two-sided confidence level in ``(0, 1)``.
    time_shock : bool, default=False
        If ``True``, uses the realized symmetric-root standardized residual ``Sig_t^{-1/2} eps_t`` at ``time``.
    """
    if result.spec.asymmetric:
        raise NotImplementedError("VIRFs are currently implemented only for symmetric BEKK models.")
    if not (0 <= time < result.n_obs):
        raise ValueError(f"time ({time}) must be in [0, {result.n_obs - 1}].")
    if not (0 <= index_series < result.n_series):
        raise ValueError(f"index_series ({index_series}) must be in [0, {result.n_series - 1}].")
    if horizon < 1:
        raise ValueError("horizon must be >= 1.")
    if not (0.0 < ci < 1.0):
        raise ValueError("ci must lie in (0, 1).")

    n = result.n_series
    Sig_t0 = result.Sig_t[time]

    if time_shock:
        evals, evecs = np.linalg.eigh(Sig_t0)
        inv_sqrt = evecs @ np.diag(1.0 / np.sqrt(np.maximum(evals, 1e-18))) @ evecs.T
        shock = inv_sqrt @ result.eps_t[time]
    else:
        sym_resid = _symmetric_inv_sqrt_residuals(result.eps_t, result.Sig_t)
        shock = np.zeros(n, dtype=np.float64)
        shock[index_series] = float(np.quantile(sym_resid[:, index_series], q))

    virf_mat = np.asarray(
        _core.virf_symmetric(Sig_t0, result.theta, shock, horizon, result.spec.cpp_model_type),
        dtype=np.float64,
    )

    # Central finite-difference Jacobian of vec(VIRF) w.r.t. theta for delta-method SEs
    p = result.theta.size
    m_out = virf_mat.size
    jac = np.empty((m_out, p), dtype=np.float64)
    eps = 1e-6
    for k in range(p):
        step = np.zeros(p, dtype=np.float64)
        h_k = eps * max(1.0, abs(float(result.theta[k])))
        step[k] = h_k
        v_plus = np.asarray(
            _core.virf_symmetric(Sig_t0, result.theta + step, shock, horizon, result.spec.cpp_model_type),
            dtype=np.float64,
        ).ravel()
        v_minus = np.asarray(
            _core.virf_symmetric(Sig_t0, result.theta - step, shock, horizon, result.spec.cpp_model_type),
            dtype=np.float64,
        ).ravel()
        jac[:, k] = (v_plus - v_minus) / (2.0 * h_k)

    # Delta-method variances: diag(J @ vcov @ J.T) = sum((J @ vcov) * J, axis=1)
    jv = jac @ result.vcov
    var_virf = np.maximum(np.sum(jv * jac, axis=1), 0.0)
    se_mat = np.sqrt(var_virf).reshape(virf_mat.shape)

    z = float(stats.norm.ppf(0.5 + 0.5 * ci))
    lower = virf_mat - z * se_mat
    upper = virf_mat + z * se_mat

    labels: list[str] = []
    for col in range(n):
        for row in range(col, n):
            if row == col:
                labels.append(f"Var({result.series_names[row]})")
            else:
                labels.append(f"Cov({result.series_names[col]}, {result.series_names[row]})")

    return VIRFResult(
        virf=virf_mat,
        lower=lower,
        upper=upper,
        se=se_mat,
        shock=shock,
        labels=tuple(labels),
        time=time,
        q=q,
        index_series=index_series,
        ci=ci,
    )


@dataclass
class VaRResult:
    """Signed return quantiles (var) and lower-tail means (es) for assets or a portfolio.

    Use var_loss and es_loss for the loss convention. Quantiles are on the
    innovation scale except for unfiltered historical simulation.
    """

    var: NDArray[np.float64]
    es: NDArray[np.float64]
    p: float
    distribution: VaRDistribution
    portfolio_weights: NDArray[np.float64] | None
    quantiles: NDArray[np.float64]
    series_names: tuple[str, ...]

    @property
    def var_loss(self) -> NDArray[np.float64]:
        return -self.var

    @property
    def es_loss(self) -> NDArray[np.float64]:
        return -self.es


def _empirical_tail(samples: NDArray[np.float64], alpha: float) -> tuple[NDArray, NDArray]:
    q = np.quantile(samples, alpha, axis=0)
    return q, np.mean(samples, axis=0, where=samples <= q)


def _parametric_tail(alpha: float, df: float | None) -> tuple[float, float]:
    if df is None:
        q = stats.norm.ppf(alpha)
        return q, -stats.norm.pdf(q) / alpha
    # Both the quantile and the conditional tail mean need unit-variance scaling.
    scale = np.sqrt((df - 2) / df)
    q = stats.t.ppf(alpha, df)
    return scale * q, -scale * (df + q**2) / (df - 1) * stats.t.pdf(q, df) / alpha


def compute_var(
    Sig_t: NDArray[np.float64],
    data: NDArray[np.float64],
    Sig_t_in_sample: NDArray[np.float64],
    series_names: tuple[str, ...],
    *,
    p: float = 0.99,
    portfolio_weights: ArrayLike | None = None,
    distribution: VaRDistribution = "empirical",
    window: int | None = None,
    df: float | None = None,
    forecast: bool = False,
    mu_t: NDArray[np.float64] | None = None,
) -> VaRResult:
    """Estimate signed return thresholds and tail means at confidence level p."""
    if not (0.0 < p < 1.0):
        raise ValueError("p must lie in (0, 1).")
    if distribution not in ("empirical", "normal", "t", "fhs", "historical"):
        raise ValueError(f"Unsupported distribution: {distribution!r}.")
    if df is not None and (distribution != "t" or not np.isfinite(df) or df <= 2):
        raise ValueError("df must be finite, greater than 2 and used with distribution='t'.")
    if distribution in ("fhs", "historical"):
        window = 1000 if window is None else window
        available = len(data) if forecast else len(data) - 1
        if not isinstance(window, (int, np.integer)) or not 1 <= window <= available:
            raise ValueError(f"window must be an integer between 1 and {available}.")
    elif window is not None:
        raise ValueError("window requires distribution='fhs' or 'historical'.")

    alpha = 1.0 - p
    w = None if portfolio_weights is None else np.asarray(portfolio_weights, dtype=np.float64).ravel()
    if w is not None:
        if w.size != data.shape[1] or not np.isfinite(w).all():
            raise ValueError("portfolio_weights must have one finite entry per series.")
        data = (data @ w)[:, None]
        series_names = ("Portfolio",)

    def volatility(cov: NDArray[np.float64]) -> NDArray[np.float64]:
        variance = cov.diagonal(axis1=1, axis2=2) if w is None else (w @ cov @ w)[:, None]
        return np.sqrt(np.maximum(variance, 0.0))

    if distribution == "historical":
        samples = data
        vol = np.ones((len(Sig_t), data.shape[1]))
    else:
        vol = volatility(Sig_t)
        vol_in = volatility(Sig_t_in_sample) if forecast else vol
        samples = data / np.maximum(vol_in, 1e-9)

    if window is not None and not forecast:
        # The target return at i is never part of its own calibration window.
        q = np.full_like(vol, np.nan)
        e = np.full_like(vol, np.nan)
        for i in range(window, len(data)):
            q[i], e[i] = _empirical_tail(samples[i - window:i], alpha)
    elif distribution in ("empirical", "fhs", "historical"):
        q, e = _empirical_tail(samples if window is None else samples[-window:], alpha)
    elif distribution == "t" and df is None:
        # Preserve the BEKKs-style kurtosis match and Gaussian fallback.
        kurt = stats.kurtosis(samples, axis=0, fisher=True, bias=True)
        tails = [_parametric_tail(alpha, max(6 / k + 4, 4.001) if k > 1e-6 else None) for k in kurt]
        q, e = np.asarray(tails).T
    else:
        q0, e0 = _parametric_tail(alpha, df)
        q, e = np.full(data.shape[1], q0), np.full(data.shape[1], e0)

    var, es = vol * q, vol * e
    if mu_t is not None and distribution != "historical":
        location = mu_t if w is None else (mu_t @ w)[:, None]
        var += location
        es += location
    if w is not None:
        var, es = var[:, 0], es[:, 0]
    return VaRResult(var, es, p, distribution, w, q, series_names)


def _kupiec_uc_test(hits: NDArray[np.bool_], alpha: float) -> tuple[float, float]:
    """Kupiec (1995) unconditional coverage likelihood-ratio test."""
    n = int(hits.size)
    x = int(hits.sum())
    if n == 0:
        return float("nan"), float("nan")
    p_hat = x / n
    ll_null = (n - x) * np.log(max(1.0 - alpha, 1e-15)) + x * np.log(max(alpha, 1e-15))
    ll_alt = 0.0
    if x > 0:
        ll_alt += x * np.log(p_hat)
    if x < n:
        ll_alt += (n - x) * np.log(1.0 - p_hat)
    lr = max(0.0, float(-2.0 * (ll_null - ll_alt)))
    pval = float(stats.chi2.sf(lr, df=1))
    return lr, pval


def _christoffersen_tests(
    hits: NDArray[np.bool_], observed: NDArray[np.bool_], lr_uc: float
) -> tuple[float, float, float, float]:
    """Christoffersen (1998) independence and conditional coverage LR tests."""
    # A missing forecast breaks the chain. Never join hits across a gap.
    adjacent = observed[:-1] & observed[1:]
    if not adjacent.any():
        return float("nan"), float("nan"), float("nan"), float("nan")

    prev, curr = hits[:-1][adjacent], hits[1:][adjacent]
    n00 = int(np.sum(~prev & ~curr))
    n01 = int(np.sum(~prev & curr))
    n10 = int(np.sum(prev & ~curr))
    n11 = int(np.sum(prev & curr))

    n0 = n00 + n01
    n1 = n10 + n11
    n_trans = n0 + n1

    def _safe_term(count: int, prob: float) -> float:
        return count * np.log(prob) if (count > 0 and prob > 0.0) else 0.0

    pi_hat = (n01 + n11) / n_trans if n_trans > 0 else 0.0
    pi_01 = n01 / n0 if n0 > 0 else 0.0
    pi_11 = n11 / n1 if n1 > 0 else 0.0

    ll_ind = _safe_term(n00 + n10, 1.0 - pi_hat) + _safe_term(n01 + n11, pi_hat)
    ll_markov = (
        _safe_term(n00, 1.0 - pi_01)
        + _safe_term(n01, pi_01)
        + _safe_term(n10, 1.0 - pi_11)
        + _safe_term(n11, pi_11)
    )
    lr_ind = max(0.0, float(-2.0 * (ll_ind - ll_markov)))
    p_ind = float(stats.chi2.sf(lr_ind, df=1))

    lr_cc = lr_uc + lr_ind
    p_cc = float(stats.chi2.sf(lr_cc, df=2))
    return lr_ind, p_ind, lr_cc, p_cc


@dataclass
class BacktestResult:
    """Rolling VaR backtest with NaN forecasts and masked exceedances for failed windows."""

    var: NDArray[np.float64]
    out_of_sample_returns: NDArray[np.float64]
    exceedances: NDArray[np.bool_]
    hit_rate: NDArray[np.float64]
    expected_rate: float
    kupiec_stat: NDArray[np.float64]
    kupiec_pvalue: NDArray[np.float64]
    christoffersen_ind_stat: NDArray[np.float64]
    christoffersen_ind_pvalue: NDArray[np.float64]
    christoffersen_cc_stat: NDArray[np.float64]
    christoffersen_cc_pvalue: NDArray[np.float64]
    p: float
    window_length: int
    horizon: int
    distribution: VaRDistribution
    series_names: tuple[str, ...]
    n_windows: int
    n_converged: int

    @property
    def n_failed(self) -> int:
        return self.n_windows - self.n_converged

    @property
    def convergence_rate(self) -> float:
        return self.n_converged / self.n_windows

    def summary(self) -> str:
        sep = "=" * 72
        n_scored = np.isfinite(self.var).sum() // len(self.series_names)
        lines = [
            sep,
            f"VaR Backtest Summary (p={self.p:.3f}, window={self.window_length}, "
            f"horizon={self.horizon}, dist={self.distribution})",
            sep,
            f"Converged windows: {self.n_converged}/{self.n_windows} ({self.convergence_rate:.1%})",
            f"Scored observations: {n_scored}/{len(self.var)} "
            f"(expected hit rate: {self.expected_rate:.4f})",
            "-" * 72,
            f"{'Series':<18} {'HitRate':>9} {'Kupiec p':>11} {'Indep p':>11} {'CondCov p':>11}",
        ]
        for idx, name in enumerate(self.series_names):
            lines.append(
                f"{name:<18} {self.hit_rate[idx]:>9.4f} {self.kupiec_pvalue[idx]:>11.4f} "
                f"{self.christoffersen_ind_pvalue[idx]:>11.4f} {self.christoffersen_cc_pvalue[idx]:>11.4f}"
            )
        lines.append(sep)
        return "\n".join(lines)

    def __str__(self) -> str:
        return self.summary()


def backtest_bekk(
    model: BEKKModel,
    window_length: int = 1000,
    p: float = 0.99,
    portfolio_weights: ArrayLike | None = None,
    horizon: int = 1,
    distribution: VaRDistribution = "empirical",
    max_workers: int = 1,
    max_iter: int = 50,
    crit: float = 1e-9,
) -> BacktestResult:
    """Backtest a BEKK model by fitting each rolling window independently.

    Exclude failed fits from coverage tests and raise RuntimeError if all windows fail.
    """
    from pybekks.model import BEKKModel, _SingularDataError

    if not isinstance(model, BEKKModel):
        raise TypeError("backtest_bekk requires a BEKKModel.")
    data = model.data
    n_obs, n_series = data.shape
    if window_length < 50:
        raise ValueError("window_length must be at least 50.")
    if window_length >= n_obs:
        raise ValueError(f"window_length ({window_length}) must be smaller than n_obs ({n_obs}).")
    n_out = n_obs - window_length
    if horizon < 1 or horizon > n_out:
        raise ValueError(f"horizon ({horizon}) must be in [1, {n_out}].")

    w_arr: NDArray[np.float64] | None = None
    if portfolio_weights is not None:
        w_arr = np.asarray(portfolio_weights, dtype=np.float64).ravel()
        if w_arr.size != n_series:
            raise ValueError(f"portfolio_weights length ({w_arr.size}) does not match n_series ({n_series}).")

    starts = list(range(0, n_out, horizon))

    def _run_step(offset: int) -> NDArray[np.float64] | None:
        step_h = min(horizon, n_out - offset)
        window_data = data[offset : offset + window_length]
        try:
            fit_w = BEKKModel(window_data, spec=model.spec).fit(
                max_iter=max_iter, crit=crit, warn_on_failure=False
            )
        except _SingularDataError:
            return None
        if not fit_w.valid or not fit_w.converged:
            return None
        fc_w = forecast_bekk(fit_w, horizon=step_h, compute_ci=False)
        var_w = fc_w.var(p=p, portfolio_weights=w_arr, distribution=distribution)
        if not np.isfinite(var_w.var).all():
            raise ValueError(f"Non-finite VaR forecast in rolling window at offset {offset}.")
        return var_w.var

    if max_workers > 1:
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            step_results = list(pool.map(_run_step, starts))
    else:
        step_results = [_run_step(s) for s in starts]

    n_failed = sum(chunk is None for chunk in step_results)
    if n_failed == len(starts):
        raise RuntimeError(f"No valid fit converged in any of the {n_failed} rolling backtest windows.")
    if n_failed:
        warnings.warn(
            f"{n_failed} of {len(starts)} rolling backtest windows failed or did not converge "
            "and were excluded from coverage tests.",
            UserWarning,
            stacklevel=2,
        )

    var_oos = np.full((n_out, n_series) if w_arr is None else (n_out,), np.nan)
    for offset, chunk in zip(starts, step_results):
        if chunk is not None:
            var_oos[offset : offset + horizon] = chunk
    if w_arr is None:
        ret_oos = data[window_length:]
        names = model.series_names
        var_2d = var_oos
        ret_2d = ret_oos
    else:
        ret_oos = data[window_length:] @ w_arr
        names = ("Portfolio",)
        var_2d = var_oos[:, None]
        ret_2d = ret_oos[:, None]

    exceedances_2d = ret_2d < var_2d
    observed = np.isfinite(var_2d).all(axis=1)
    alpha = 1.0 - p
    k_cols = exceedances_2d.shape[1]

    hit_rate = exceedances_2d[observed].mean(axis=0)
    k_stat = np.empty(k_cols, dtype=np.float64)
    k_pval = np.empty(k_cols, dtype=np.float64)
    c_ind_s = np.empty(k_cols, dtype=np.float64)
    c_ind_p = np.empty(k_cols, dtype=np.float64)
    c_cc_s = np.empty(k_cols, dtype=np.float64)
    c_cc_p = np.empty(k_cols, dtype=np.float64)

    for j in range(k_cols):
        hits = exceedances_2d[:, j]
        k_stat[j], k_pval[j] = _kupiec_uc_test(hits[observed], alpha)
        c_ind_s[j], c_ind_p[j], c_cc_s[j], c_cc_p[j] = _christoffersen_tests(hits, observed, k_stat[j])

    if not observed.all():
        exceedances_2d = np.ma.array(exceedances_2d, mask=~np.isfinite(var_2d))

    return BacktestResult(
        var=var_oos,
        out_of_sample_returns=ret_oos,
        exceedances=exceedances_2d if w_arr is None else exceedances_2d[:, 0],
        hit_rate=hit_rate,
        expected_rate=alpha,
        kupiec_stat=k_stat,
        kupiec_pvalue=k_pval,
        christoffersen_ind_stat=c_ind_s,
        christoffersen_ind_pvalue=c_ind_p,
        christoffersen_cc_stat=c_cc_s,
        christoffersen_cc_pvalue=c_cc_p,
        p=p,
        window_length=window_length,
        horizon=horizon,
        distribution=distribution,
        series_names=names,
        n_windows=len(starts),
        n_converged=len(starts) - n_failed,
    )


@dataclass
class PortmanteauResult:
    """Hosking (1980) multivariate Portmanteau test on squared standardized residuals."""

    statistic: float
    df: int
    pvalue: float
    lags: int


def portmanteau_test(result: BEKKResult, lags: int = 5) -> PortmanteauResult:
    """Hosking (1980) multivariate Portmanteau test for remaining conditional heteroskedasticity.

    Tests ``vech(z_t z_t^T - I_N)`` for autocorrelation up to ``lags``.
    Fixes the double-p-value and missing sample-size scaling bugs in R's ``BEKKs``.
    """
    if lags < 1:
        raise ValueError("lags must be >= 1.")

    z_t = result.z_t
    t_len, n = z_t.shape
    if lags >= t_len:
        raise ValueError("lags must be smaller than the number of observations.")

    # Build centered vech(z_t z_t^T) of shape (T, m) with m = N*(N+1)/2
    tril_r, tril_c = np.tril_indices(n)
    y = z_t[:, tril_r] * z_t[:, tril_c]
    y = y - y.mean(axis=0, keepdims=True)
    m = y.shape[1]

    c0 = (y.T @ y) / float(t_len)
    c0_inv = np.linalg.pinv(c0)

    q_stat = 0.0
    for k in range(1, lags + 1):
        ck = (y[k:].T @ y[:-k]) / float(t_len)
        # Hosking (1980) finite-sample adjusted term: T^2 / (T - k) * tr(C_k^T C_0^{-1} C_k C_0^{-1})
        term = float(np.trace(ck.T @ c0_inv @ ck @ c0_inv))
        q_stat += (t_len * t_len / float(t_len - k)) * term

    df = lags * m * m
    pval = float(stats.chi2.sf(q_stat, df=df))
    return PortmanteauResult(statistic=q_stat, df=df, pvalue=pval, lags=lags)
