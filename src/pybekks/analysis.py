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
    from pybekks.model import BEKKResult

VaRDistribution = Literal["empirical", "normal", "t"]


def _cov_to_vol_and_corr(H_t: NDArray[np.float64]) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Extract conditional standard deviations (T, N) and correlations (T, N, N) from H_t (T, N, N)."""
    diag = np.diagonal(H_t, axis1=1, axis2=2)
    vol = np.sqrt(np.maximum(diag, 0.0))
    denom = vol[:, :, None] * vol[:, None, :]
    with np.errstate(divide="ignore", invalid="ignore"):
        corr = np.where(denom > 0.0, H_t / denom, 0.0)
    return vol, corr


def _forecast_path(
    H_last: NDArray[np.float64],
    r_last: NDArray[np.float64],
    theta: NDArray[np.float64],
    spec: BEKKSpec,
    signs: NDArray[np.float64],
    expected_ind: float,
    horizon: int,
) -> NDArray[np.float64]:
    """Compute exact multi-step-ahead conditional expectation E_T[H_{T+h}] for h = 1..horizon."""
    n = H_last.shape[0]
    mats = _core.unpack_theta(theta, n, spec.cpp_model_type, spec.asymmetric)
    C = np.asarray(mats.C, dtype=np.float64)
    A = np.asarray(mats.A, dtype=np.float64)
    B = np.asarray(mats.B, dtype=np.float64)
    G = np.asarray(mats.G, dtype=np.float64)
    CC = C @ C.T

    H_out = np.empty((horizon, n, n), dtype=np.float64)
    r_outer = np.outer(r_last, r_last)

    ind_last = 0
    if spec.asymmetric:
        ind_last = 1 if np.all(signs * r_last >= 0.0) else 0

    # Step h = 1 uses realized r_T and H_T
    if spec.model_type == "sbekk":
        a_s, b_s, g_s = float(mats.a_scalar), float(mats.b_scalar), float(mats.g_scalar)
        arch_w = a_s + (b_s if ind_last else 0.0)
        H_cur = CC + arch_w * r_outer + g_s * H_last
        H_out[0] = H_cur
        # Steps h >= 2 use E_T[r_{T+h-1} r_{T+h-1}^T] = H_{T+h-1}
        pers = a_s + (expected_ind * b_s if spec.asymmetric else 0.0) + g_s
        for h in range(1, horizon):
            H_cur = CC + pers * H_cur
            H_out[h] = H_cur
    else:
        H_cur = CC + A.T @ r_outer @ A + G.T @ H_last @ G
        if spec.asymmetric and ind_last:
            H_cur = H_cur + B.T @ r_outer @ B
        H_out[0] = 0.5 * (H_cur + H_cur.T)
        for h in range(1, horizon):
            H_next = CC + A.T @ H_cur @ A + G.T @ H_cur @ G
            if spec.asymmetric:
                H_next = H_next + expected_ind * (B.T @ H_cur @ B)
            H_cur = 0.5 * (H_next + H_next.T)
            H_out[h] = H_cur

    return H_out


@dataclass
class ForecastResult:
    """Multi-step-ahead conditional covariance & volatility forecast."""

    H_t: NDArray[np.float64]
    volatility: NDArray[np.float64]
    correlations: NDArray[np.float64]
    H_t_lower: NDArray[np.float64] | None
    H_t_upper: NDArray[np.float64] | None
    volatility_lower: NDArray[np.float64] | None
    volatility_upper: NDArray[np.float64] | None
    horizon: int
    ci: float
    series_names: tuple[str, ...]
    _fit_result: BEKKResult

    def var(
        self,
        p: float = 0.99,
        portfolio_weights: ArrayLike | None = None,
        distribution: VaRDistribution = "empirical",
    ) -> VaRResult:
        """Compute Value-at-Risk over the forecasted horizon."""
        return compute_var(
            H_t=self.H_t,
            data=self._fit_result.data,
            residuals=self._fit_result.residuals,
            H_t_in_sample=self._fit_result.H_t,
            series_names=self.series_names,
            p=p,
            portfolio_weights=portfolio_weights,
            distribution=distribution,
        )


def forecast_bekk(
    result: BEKKResult,
    horizon: int = 1,
    ci: float = 0.95,
    *,
    compute_ci: bool = True,
) -> ForecastResult:
    """Forecast conditional covariances, volatilities, and correlations ``horizon`` steps ahead.

    Uses exact recursive conditional expectations ``E_T[H_{T+h}]`` and computes
    two-sided confidence bands via the delta method using the full parameter
    covariance matrix ``result.vcov``, re-filtering ``H_T(theta)`` for each
    finite-difference perturbation so total parameter estimation uncertainty
    (including filtering sensitivity) is captured.
    """
    if horizon < 1:
        raise ValueError("horizon must be >= 1.")
    if not (0.0 < ci < 1.0):
        raise ValueError("ci must lie in (0, 1).")

    H_last = result.H_t[-1]
    r_last = result.data[-1]
    H_fc = _forecast_path(
        H_last=H_last,
        r_last=r_last,
        theta=result.theta,
        spec=result.spec,
        signs=result.signs,
        expected_ind=result.expected_indicator,
        horizon=horizon,
    )
    vol, corr = _cov_to_vol_and_corr(H_fc)

    if not compute_ci:
        return ForecastResult(
            H_t=H_fc,
            volatility=vol,
            correlations=corr,
            H_t_lower=None,
            H_t_upper=None,
            volatility_lower=None,
            volatility_upper=None,
            horizon=horizon,
            ci=ci,
            series_names=result.series_names,
            _fit_result=result,
        )

    # Delta-method confidence bands using full parameter vcov (BHHH or QML sandwich)
    # Re-filter H_T(theta +/- step) so dH_T / dtheta is properly accounted for.
    p = result.theta.size
    n = result.n_series
    eps = 1e-6
    jac_H = np.empty((H_fc.size, p), dtype=np.float64)
    jac_vol = np.empty((vol.size, p), dtype=np.float64)

    for k in range(p):
        step = np.zeros(p, dtype=np.float64)
        h_k = eps * max(1.0, abs(float(result.theta[k])))
        step[k] = h_k

        th_p = result.theta + step
        th_m = result.theta - step

        filt_p = _core.filter(result.data, th_p, result.spec.cpp_model_type, result.spec.asymmetric, result.signs)
        filt_m = _core.filter(result.data, th_m, result.spec.cpp_model_type, result.spec.asymmetric, result.signs)
        H_last_p = np.asarray(filt_p.H_flat[-1], dtype=np.float64).reshape(n, n)
        H_last_m = np.asarray(filt_m.H_flat[-1], dtype=np.float64).reshape(n, n)

        H_p = _forecast_path(H_last_p, r_last, th_p, result.spec, result.signs, result.expected_indicator, horizon)
        H_m = _forecast_path(H_last_m, r_last, th_m, result.spec, result.signs, result.expected_indicator, horizon)
        vol_p, _ = _cov_to_vol_and_corr(H_p)
        vol_m, _ = _cov_to_vol_and_corr(H_m)

        jac_H[:, k] = (H_p.ravel() - H_m.ravel()) / (2.0 * h_k)
        jac_vol[:, k] = (vol_p.ravel() - vol_m.ravel()) / (2.0 * h_k)

    z = float(stats.norm.ppf(0.5 + 0.5 * ci))

    se_H = np.sqrt(np.maximum(np.sum((jac_H @ result.vcov) * jac_H, axis=1), 0.0)).reshape(H_fc.shape)
    se_vol = np.sqrt(np.maximum(np.sum((jac_vol @ result.vcov) * jac_vol, axis=1), 0.0)).reshape(vol.shape)

    H_lo = H_fc - z * se_H
    H_hi = H_fc + z * se_H
    vol_lo = np.maximum(vol - z * se_vol, 0.0)
    vol_hi = vol + z * se_vol

    return ForecastResult(
        H_t=H_fc,
        volatility=vol,
        correlations=corr,
        H_t_lower=H_lo,
        H_t_upper=H_hi,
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
    H_t: NDArray[np.float64]

    @property
    def conditional_volatility(self) -> NDArray[np.float64]:
        vol, _ = _cov_to_vol_and_corr(self.H_t)
        return vol

    @property
    def conditional_correlations(self) -> NDArray[np.float64]:
        _, corr = _cov_to_vol_and_corr(self.H_t)
        return corr


def simulate_bekk(
    spec: BEKKSpec,
    theta: ArrayLike,
    n_obs: int,
    n_series: int,
    *,
    expected_signs: float | None = None,
    seed: int = 42,
) -> SimulationResult:
    """Simulate a multivariate BEKK(1,1) process from a specification and parameter vector."""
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
    H_t = np.asarray(sim.H_flat, dtype=np.float64).reshape(n_obs, n_series, n_series)
    return SimulationResult(returns=returns, H_t=H_t)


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
    data: NDArray[np.float64], H_t: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Compute order-invariant standardized residuals xi_t = H_t^{-1/2} r_t via symmetric eigendecomposition."""
    evals, evecs = np.linalg.eigh(H_t)  # (T, N), (T, N, N)
    inv_sqrt_evals = 1.0 / np.sqrt(np.maximum(evals, 1e-18))
    # H_t^{-1/2} r_t = Q diag(lambda^{-1/2}) Q^T r_t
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

    Uses the symmetric matrix square root ``H_t^{1/2}`` consistently for both
    residual standardization ``xi_t = H_t^{-1/2} r_t`` and shock propagation
    (Hafner & Herwartz, 2006), ensuring order invariance and exact recovery of
    ``r_t r_t^T - H_t`` when ``time_shock=True``.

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
        If ``True``, uses the realized symmetric-root standardized residual ``H_t^{-1/2} r_t`` at ``time``.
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
    H_t0 = result.H_t[time]

    if time_shock:
        evals, evecs = np.linalg.eigh(H_t0)
        inv_sqrt = evecs @ np.diag(1.0 / np.sqrt(np.maximum(evals, 1e-18))) @ evecs.T
        shock = inv_sqrt @ result.data[time]
    else:
        sym_resid = _symmetric_inv_sqrt_residuals(result.data, result.H_t)
        shock = np.zeros(n, dtype=np.float64)
        shock[index_series] = float(np.quantile(sym_resid[:, index_series], q))

    virf_mat = np.asarray(
        _core.virf_symmetric(H_t0, result.theta, shock, horizon, result.spec.cpp_model_type),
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
            _core.virf_symmetric(H_t0, result.theta + step, shock, horizon, result.spec.cpp_model_type),
            dtype=np.float64,
        ).ravel()
        v_minus = np.asarray(
            _core.virf_symmetric(H_t0, result.theta - step, shock, horizon, result.spec.cpp_model_type),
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
    """Value-at-Risk estimates (univariate per series or portfolio)."""

    var: NDArray[np.float64]
    p: float
    distribution: VaRDistribution
    portfolio_weights: NDArray[np.float64] | None
    quantiles: NDArray[np.float64]
    series_names: tuple[str, ...]


def _student_t_unit_quantile(samples: NDArray[np.float64], alpha_tail: float) -> float:
    """Unit-variance Student-t quantile matched to sample excess kurtosis."""
    excess_kurt = float(stats.kurtosis(samples, fisher=True, bias=True))
    if excess_kurt <= 1e-6:
        return float(stats.norm.ppf(alpha_tail))
    df = max(6.0 / excess_kurt + 4.0, 4.001)
    return float(stats.t.ppf(alpha_tail, df=df) / np.sqrt(df / (df - 2.0)))


def compute_var(
    H_t: NDArray[np.float64],
    data: NDArray[np.float64],
    residuals: NDArray[np.float64],
    H_t_in_sample: NDArray[np.float64],
    series_names: tuple[str, ...],
    *,
    p: float = 0.99,
    portfolio_weights: ArrayLike | None = None,
    distribution: VaRDistribution = "empirical",
) -> VaRResult:
    """Compute univariate or portfolio Value-at-Risk at confidence level ``p``."""
    if not (0.0 < p < 1.0):
        raise ValueError("p must lie in (0, 1).")
    if distribution not in ("empirical", "normal", "t"):
        raise ValueError(f"Unsupported distribution: {distribution!r}. Choose 'empirical', 'normal', or 't'.")

    alpha_tail = 1.0 - p
    n = H_t.shape[1]

    if portfolio_weights is None:
        # Marginal standardized returns z_{t,j} = r_{t,j} / sqrt(H_{t,jj}),
        # consistent with single-asset portfolio VaR (e.g. portfolio_weights=[0, 1]).
        vol_in = np.sqrt(np.maximum(np.diagonal(H_t_in_sample, axis1=1, axis2=2), 1e-18))
        z_marginal = data / vol_in

        if distribution == "normal":
            qtls = np.full(n, float(stats.norm.ppf(alpha_tail)), dtype=np.float64)
        elif distribution == "empirical":
            qtls = np.quantile(z_marginal, alpha_tail, axis=0)
        else:
            qtls = np.array(
                [_student_t_unit_quantile(z_marginal[:, j], alpha_tail) for j in range(n)],
                dtype=np.float64,
            )
        vol = np.sqrt(np.maximum(np.diagonal(H_t, axis1=1, axis2=2), 0.0))
        var_vals = vol * qtls[None, :]
        return VaRResult(
            var=var_vals,
            p=p,
            distribution=distribution,
            portfolio_weights=None,
            quantiles=qtls,
            series_names=series_names,
        )

    w = np.asarray(portfolio_weights, dtype=np.float64).ravel()
    if w.size != n:
        raise ValueError(f"portfolio_weights length ({w.size}) does not match number of series ({n}).")

    # Portfolio conditional standard deviation: sqrt(w^T H_t w)
    port_var_target = np.einsum("i,tij,j->t", w, H_t, w)
    port_vol_target = np.sqrt(np.maximum(port_var_target, 0.0))

    if distribution == "normal":
        qtl = float(stats.norm.ppf(alpha_tail))
    else:
        # True unit-variance standardized portfolio residuals: (r_t^T w) / sqrt(w^T H_t w)
        port_ret_in = data @ w
        port_vol_in = np.sqrt(np.maximum(np.einsum("i,tij,j->t", w, H_t_in_sample, w), 1e-18))
        z_port = port_ret_in / port_vol_in
        if distribution == "empirical":
            qtl = float(np.quantile(z_port, alpha_tail))
        else:
            qtl = _student_t_unit_quantile(z_port, alpha_tail)

    var_vals = port_vol_target * qtl
    return VaRResult(
        var=var_vals,
        p=p,
        distribution=distribution,
        portfolio_weights=w,
        quantiles=np.array([qtl], dtype=np.float64),
        series_names=("Portfolio",),
    )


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


def _christoffersen_tests(hits: NDArray[np.bool_], alpha: float) -> tuple[float, float, float, float]:
    """Christoffersen (1998) independence and conditional coverage LR tests."""
    h = hits.astype(np.int64)
    if h.size < 2:
        return float("nan"), float("nan"), float("nan"), float("nan")

    n00 = int(np.sum((h[:-1] == 0) & (h[1:] == 0)))
    n01 = int(np.sum((h[:-1] == 0) & (h[1:] == 1)))
    n10 = int(np.sum((h[:-1] == 1) & (h[1:] == 0)))
    n11 = int(np.sum((h[:-1] == 1) & (h[1:] == 1)))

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

    lr_uc, _ = _kupiec_uc_test(hits, alpha)
    lr_cc = lr_uc + lr_ind
    p_cc = float(stats.chi2.sf(lr_cc, df=2))
    return lr_ind, p_ind, lr_cc, p_cc


@dataclass
class BacktestResult:
    """Rolling-window Value-at-Risk backtesting results with Kupiec & Christoffersen tests."""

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

    def summary(self) -> str:
        sep = "=" * 72
        lines = [
            sep,
            f"VaR Backtest Summary (p={self.p:.3f}, window={self.window_length}, "
            f"horizon={self.horizon}, dist={self.distribution})",
            sep,
            f"Out-of-sample observations: {self.out_of_sample_returns.shape[0]} "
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
    result: BEKKResult,
    window_length: int = 1000,
    p: float = 0.99,
    portfolio_weights: ArrayLike | None = None,
    horizon: int = 1,
    distribution: VaRDistribution = "empirical",
    max_workers: int = 1,
    max_iter: int = 50,
    crit: float = 1e-9,
) -> BacktestResult:
    """Rolling-window VaR backtest using multi-threaded C++ estimation (GIL-free)."""
    from pybekks.model import BEKKModel

    data = result.data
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

    def _run_step(offset: int) -> tuple[NDArray[np.float64], bool]:
        step_h = min(horizon, n_out - offset)
        window_data = data[offset : offset + window_length]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            fit_w = BEKKModel(window_data, spec=result.spec).fit(max_iter=max_iter, crit=crit)
        fc_w = forecast_bekk(fit_w, horizon=step_h, compute_ci=False)
        var_w = fc_w.var(p=p, portfolio_weights=w_arr, distribution=distribution)
        return var_w.var, fit_w.valid

    if max_workers > 1:
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            step_results = list(pool.map(_run_step, starts))
    else:
        step_results = [_run_step(s) for s in starts]

    chunks = [r[0] for r in step_results]
    n_invalid = sum(1 for _, ok in step_results if not ok)
    if n_invalid > 0:
        warnings.warn(
            f"{n_invalid} of {len(step_results)} rolling backtest windows failed to produce "
            "a valid stationary BEKK fit.",
            UserWarning,
            stacklevel=2,
        )

    var_oos = np.concatenate(chunks, axis=0)
    if w_arr is None:
        ret_oos = data[window_length:]
        names = result.series_names
        var_2d = var_oos
        ret_2d = ret_oos
    else:
        ret_oos = data[window_length:] @ w_arr
        names = ("Portfolio",)
        var_2d = var_oos[:, None]
        ret_2d = ret_oos[:, None]

    exceedances_2d = ret_2d < var_2d
    alpha = 1.0 - p
    k_cols = exceedances_2d.shape[1]

    hit_rate = exceedances_2d.mean(axis=0)
    k_stat = np.empty(k_cols, dtype=np.float64)
    k_pval = np.empty(k_cols, dtype=np.float64)
    c_ind_s = np.empty(k_cols, dtype=np.float64)
    c_ind_p = np.empty(k_cols, dtype=np.float64)
    c_cc_s = np.empty(k_cols, dtype=np.float64)
    c_cc_p = np.empty(k_cols, dtype=np.float64)

    for j in range(k_cols):
        k_stat[j], k_pval[j] = _kupiec_uc_test(exceedances_2d[:, j], alpha)
        c_ind_s[j], c_ind_p[j], c_cc_s[j], c_cc_p[j] = _christoffersen_tests(exceedances_2d[:, j], alpha)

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

    Tests ``vech(e_t e_t^T - I_N)`` for autocorrelation up to ``lags``.
    Fixes the double-p-value and missing sample-size scaling bugs in R's ``BEKKs``.
    """
    if lags < 1:
        raise ValueError("lags must be >= 1.")

    e = result.residuals
    t_len, n = e.shape
    if lags >= t_len:
        raise ValueError("lags must be smaller than the number of observations.")

    # Build centered vech(e_t e_t^T) of shape (T, m) with m = N*(N+1)/2
    tril_r, tril_c = np.tril_indices(n)
    y = e[:, tril_r] * e[:, tril_c]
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
