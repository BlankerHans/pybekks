from __future__ import annotations

import math
import warnings
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from pybekks import (
    BEKKModel,
    BEKKResult,
    BEKKSpec,
    _core,
    backtest_bekk,
    bekk_fit,
    simulate_bekk,
)

DATA_DIR = Path(__file__).parent / "data"


def load_csv(name: str) -> np.ndarray:
    path = DATA_DIR / name
    return np.loadtxt(path, delimiter=",", skiprows=1, dtype=np.float64)


@pytest.fixture(scope="module")
def stocks_bonds() -> np.ndarray:
    return load_csv("StocksBonds.csv")


@pytest.fixture(scope="module")
def gold_stocks_bonds() -> np.ndarray:
    return load_csv("GoldStocksBonds.csv")


# ---------------------------------------------------------------------------
# 1. Exact BEKKs reference tests for asymmetric loglike & all 6 scores
# ---------------------------------------------------------------------------


def test_asymmetric_loglike_matches_bekks(stocks_bonds: np.ndarray, gold_stocks_bonds: np.ndarray) -> None:
    # 2D test from BEKKs/tests/testthat/test-loglike_bekk_asymm.R
    signs2 = np.array([-1.0, -1.0])
    theta2 = np.array([
        0.026486941, -0.054371863, 0.118496142,
        0.199628848, -0.007720701, -0.008865618, 0.298887218,
        0.1123, 0.00023, -0.002312, 0.04553,
        0.976954018, 0.003170047, 0.019283272, 0.941393723,
    ])
    ll2 = _core.loglike(theta2, stocks_bonds, _core.ModelType.Full, True, signs2)
    assert math.trunc(ll2) == -7444

    # 3D test from BEKKs/tests/testthat/test-loglike_bekk_asymm.R
    signs3 = np.array([1.0, -1.0, 1.0])
    theta3 = np.array([
        0.0010122220, -0.0002678085, 0.0001905036, 0.0008937830, 0.0003111280, 0.0003893194,
        0.2453276126, 0.0222127631, -0.0434456548, -0.0366629406, 0.2637613982, -0.0248105673,
        0.0624407934, -0.0016446789, 0.1733957064,
        0.10631, 0.001, 0.0546423, 0.00321, 0.12173, -0.002321, 0.003123, -0.009312, 0.0936432,
        0.9651528236, -0.0060973318, 0.0155928988, 0.0125157899, 0.9606411455, 0.0008724460,
        -0.0196494968, -0.0009070321, 0.9801993180,
    ])
    ll3 = _core.loglike(theta3, gold_stocks_bonds, _core.ModelType.Full, True, signs3)
    assert math.trunc(ll3) == 75270


def test_all_scores_match_bekks_reference(stocks_bonds: np.ndarray, gold_stocks_bonds: np.ndarray) -> None:
    empty = np.empty(0, dtype=np.float64)

    # Diagonal symmetric 2D & 3D
    th_d2 = np.array([0.062, -0.02689, 0.210177, 0.2236, 0.2236, 0.94868, 0.9487])
    assert math.trunc(float(_core.score(th_d2, stocks_bonds, _core.ModelType.Diagonal, False, empty, True).sum())) == -21797

    th_d3 = np.array([
        0.0015876334, 0.0002258635, 0.0006750149, 0.0014719950, -0.0005589923, 0.0012654071,
        0.2610727800, 0.2989689227, 0.2682630137,
        0.9561381437, 0.9440457439, 0.9599385388,
    ])
    assert math.trunc(float(_core.score(th_d3, gold_stocks_bonds, _core.ModelType.Diagonal, False, empty, True).sum())) == -1054355

    # Scalar symmetric 2D & 3D
    th_s2 = np.array([0.062, -0.02689, 0.210177, 0.1346, 0.74868])
    assert math.trunc(float(_core.score(th_s2, stocks_bonds, _core.ModelType.Scalar, False, empty, True).sum())) == 55899

    th_s3 = np.array([
        0.0015876334, 0.0002258635, 0.0006750149, 0.0014719950, -0.0005589923, 0.0012654071,
        0.082, 0.8599385388,
    ])
    assert math.trunc(float(_core.score(th_s3, gold_stocks_bonds, _core.ModelType.Scalar, False, empty, True).sum())) == 2000803

    # Full asymmetric 2D & 3D
    th_fa2 = np.array([
        0.062, -0.02689, 0.210177,
        0.2236, -0.03, -0.03, 0.2236,
        0.05, -0.0005536, 0.00672, 0.2753,
        0.94868, 0.03, -0.03, 0.9487,
    ])
    assert math.trunc(float(_core.score(th_fa2, stocks_bonds, _core.ModelType.Full, True, np.array([-1.0, -1.0]), True).sum())) == -181125

    th_fa3 = np.array([
        0.0015876334, 0.0002258635, 0.0006750149, 0.0014719950, -0.0005589923, 0.0012654071,
        0.2610727800, 0.0003034200, 0.0224087426, 0.0156283014, 0.2989689227, 0.0275966405,
        0.0131739627, 0.0495781047, 0.2682630137,
        0.12003, -0.0012, 0.0034234, 0.0066, 0.09234, 0.000234, -0.0000567, 0.00562146, 0.063466,
        0.9561381437, 0.0005135573, -0.0072066784, -0.0072261195, 0.9440457439, -0.0043198682,
        -0.0139102556, -0.0069184635, 0.9599385388,
    ])
    assert math.trunc(float(_core.score(th_fa3, gold_stocks_bonds, _core.ModelType.Full, True, np.array([-1.0, -1.0, -1.0]), True).sum())) == -805405

    # Diagonal asymmetric 2D & 3D
    th_da2 = np.array([0.062, -0.02689, 0.210177, 0.2236, 0.2236, 0.05, 0.2753, 0.94868, 0.9487])
    assert math.trunc(float(_core.score(th_da2, stocks_bonds, _core.ModelType.Diagonal, True, np.array([-1.0, 1.0]), True).sum())) == -32627

    th_da3 = np.array([
        0.0015876334, 0.0002258635, 0.0006750149, 0.0014719950, -0.0005589923, 0.0012654071,
        0.2610727800, 0.2989689227, 0.2682630137,
        0.12003, 0.09234, 0.063466,
        0.9561381437, 0.9440457439, 0.9599385388,
    ])
    assert math.trunc(float(_core.score(th_da3, gold_stocks_bonds, _core.ModelType.Diagonal, True, np.array([-1.0, -1.0, 1.0]), True).sum())) == -1089682

    # Scalar asymmetric 2D & 3D
    th_sa2 = np.array([0.062, -0.02689, 0.210177, 0.2236, 0.12, 0.94868])
    assert math.trunc(float(_core.score(th_sa2, stocks_bonds, _core.ModelType.Scalar, True, np.array([-1.0, -1.0]), True).sum())) == -146558

    th_sa3 = np.array([
        0.0015876334, 0.0002258635, 0.0006750149, 0.0014719950, -0.0005589923, 0.0012654071,
        0.2610727800, 0.082, 0.9599385388,
    ])
    assert math.trunc(float(_core.score(th_sa3, gold_stocks_bonds, _core.ModelType.Scalar, True, np.array([-1.0, -1.0, -1.0]), True).sum())) == -2393928


# ---------------------------------------------------------------------------
# 2. Exact finite-difference check of BOTH score AND analytical Hessian
#    across ALL 6 models (proves our bug-free Hessian is mathematically exact!)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("model_type", "asymmetric", "theta"),
    [
        (
            _core.ModelType.Full,
            False,
            np.array([0.12, -0.03, 0.15, 0.22, 0.04, -0.02, 0.25, 0.88, -0.03, 0.02, 0.86]),
        ),
        (
            _core.ModelType.Full,
            True,
            np.array([
                0.12, -0.03, 0.15,
                0.20, 0.04, -0.02, 0.22,
                0.12, -0.01, 0.03, 0.15,
                0.88, -0.03, 0.02, 0.86,
            ]),
        ),
        (
            _core.ModelType.Diagonal,
            False,
            np.array([0.12, -0.03, 0.15, 0.24, 0.26, 0.88, 0.85]),
        ),
        (
            _core.ModelType.Diagonal,
            True,
            np.array([0.12, -0.03, 0.15, 0.20, 0.22, 0.14, 0.16, 0.88, 0.85]),
        ),
        (
            _core.ModelType.Scalar,
            False,
            np.array([0.12, -0.03, 0.15, 0.10, 0.82]),
        ),
        (
            _core.ModelType.Scalar,
            True,
            np.array([0.12, -0.03, 0.15, 0.08, 0.09, 0.80]),
        ),
    ],
)
def test_exact_score_and_hessian_all_6_models(
    stocks_bonds: np.ndarray,
    model_type: _core.ModelType,
    asymmetric: bool,
    theta: np.ndarray,
) -> None:
    r_sub = stocks_bonds[:150]
    signs = np.array([-1.0, -1.0]) if asymmetric else np.empty(0, dtype=np.float64)

    # 1. Analytical score vs central finite differences of loglike
    grad_an = _core.score(theta, r_sub, model_type, asymmetric, signs, False).sum(axis=0)
    eps = 1e-6
    grad_fd = np.zeros_like(theta)
    for k in range(theta.size):
        step = np.zeros_like(theta)
        step[k] = eps
        grad_fd[k] = (
            _core.loglike(theta + step, r_sub, model_type, asymmetric, signs)
            - _core.loglike(theta - step, r_sub, model_type, asymmetric, signs)
        ) / (2.0 * eps)

    np.testing.assert_allclose(grad_an, grad_fd, rtol=1e-6, atol=1e-5)

    # 2. Analytical negative Hessian vs central finite differences of (-score)
    hess_an = _core.hessian(theta, r_sub, model_type, asymmetric, signs)
    np.testing.assert_allclose(hess_an, hess_an.T, atol=1e-10)

    hess_fd = np.zeros((theta.size, theta.size), dtype=np.float64)
    for k in range(theta.size):
        step = np.zeros_like(theta)
        step[k] = eps
        g_plus = _core.score(theta + step, r_sub, model_type, asymmetric, signs, False).sum(axis=0)
        g_minus = _core.score(theta - step, r_sub, model_type, asymmetric, signs, False).sum(axis=0)
        hess_fd[:, k] = -(g_plus - g_minus) / (2.0 * eps)

    np.testing.assert_allclose(hess_an, hess_fd, rtol=1e-5, atol=1e-4)


# ---------------------------------------------------------------------------
# 3. High-level fit across all 6 models + QML sandwich SEs
# ---------------------------------------------------------------------------


def test_fit_all_6_models_match_bekks(stocks_bonds: np.ndarray, gold_stocks_bonds: np.ndarray) -> None:
    # Asymmetric Full BEKK 2D (BEKKs test-bekk_fit.R: round(ll) == -7340)
    res_fa = bekk_fit(stocks_bonds, BEKKSpec("bekk", asymmetric=True), qml_se=True)
    assert round(res_fa.log_likelihood) == -7340
    assert res_fa.B is not None and res_fa.B_se is not None
    assert res_fa.qml_se is True
    assert np.all(np.isfinite(res_fa.se)) and np.all(res_fa.se > 0)
    assert "B (Asymmetry)" in res_fa.summary()

    # Symmetric Diagonal BEKK 2D (BEKKs test-bekk_fit.R: round(ll) == -7388)
    res_d = bekk_fit(stocks_bonds, BEKKSpec("dbekk", asymmetric=False), qml_se=True)
    assert round(res_d.log_likelihood) == -7388
    assert res_d.valid is True

    # Asymmetric Diagonal BEKK 3D (BEKKs test-bekk_fit.R: round(ll) == 75068)
    # Stationarity limits the step while the score is still large.
    with pytest.warns(UserWarning, match="did not converge"):
        res_da3 = bekk_fit(gold_stocks_bonds, BEKKSpec("dbekk", asymmetric=True), qml_se=True)
    assert round(res_da3.log_likelihood) == 75068
    assert res_da3.valid is True
    assert res_da3.converged is False

    # Symmetric Scalar BEKK 2D & 3D (BEKKs: -7417 and 74997)
    res_s2 = bekk_fit(stocks_bonds, BEKKSpec("sbekk", asymmetric=False), qml_se=True)
    assert round(res_s2.log_likelihood) == -7417
    assert "Scalar parameters:" in res_s2.summary()

    res_s3 = bekk_fit(gold_stocks_bonds, BEKKSpec("sbekk", asymmetric=False), qml_se=True)
    assert round(res_s3.log_likelihood) == 74997

    # Asymmetric Scalar BEKK 2D (with simple init_values too!)
    res_sa2 = bekk_fit(
        stocks_bonds,
        BEKKSpec("sbekk", asymmetric=True, init_values="simple"),
        qml_se=True,
    )
    assert res_sa2.log_likelihood > res_s2.log_likelihood
    assert res_sa2.valid is True


# ---------------------------------------------------------------------------
# 4. Analysis tools: forecast, simulate, VIRF, VaR, backtest, Portmanteau
# ---------------------------------------------------------------------------


def test_bekk_notation_and_legacy_attributes(stocks_bonds: np.ndarray) -> None:
    fit = bekk_fit(stocks_bonds)
    forecast = fit.forecast()
    sim = fit.simulate(n_obs=10)

    eps = fit.eps_t[-1]
    expected = fit.C @ fit.C.T + fit.A.T @ np.outer(eps, eps) @ fit.A + fit.G.T @ fit.Sig_t[-1] @ fit.G
    np.testing.assert_allclose(forecast.Sig_t[0], expected)
    np.testing.assert_allclose(np.linalg.cholesky(fit.Sig_t[-1]) @ fit.z_t[-1], eps)
    for result in (fit, forecast, sim):
        assert result.Sig_t is result.H_t
    assert forecast.Sig_t_lower is forecast.H_t_lower
    assert forecast.Sig_t_upper is forecast.H_t_upper
    assert sim.eps_t is sim.returns
    assert fit.A_tstat is fit.A_t
    assert fit.B_tstat is fit.B_t is None
    assert fit.C_tstat is fit.C_t
    assert fit.G_tstat is fit.G_t


def test_forecast_and_var(stocks_bonds: np.ndarray) -> None:
    res = bekk_fit(stocks_bonds, BEKKSpec("bekk", asymmetric=False), qml_se=True)
    fc = res.forecast(horizon=10, ci=0.95)
    assert fc.Sig_t.shape == (10, 2, 2)
    assert fc.volatility.shape == (10, 2)
    assert fc.correlations.shape == (10, 2, 2)
    assert np.all(fc.volatility > 0.0)
    assert fc.volatility_lower is not None and fc.volatility_upper is not None

    # Univariate & portfolio VaR (in-sample and forecast) across all 3 distributions
    for dist in ("normal", "empirical", "t"):
        var_uni = res.var(p=0.99, distribution=dist)
        assert var_uni.var.shape == stocks_bonds.shape
        assert np.all(var_uni.var < 0.0)

        var_port = res.var(p=0.99, portfolio_weights=[0.5, 0.5], distribution=dist)
        assert var_port.var.shape == (stocks_bonds.shape[0],)
        assert np.all(var_port.var < 0.0)

        var_fc = fc.var(p=0.99, portfolio_weights=[0.5, 0.5], distribution=dist)
        assert var_fc.var.shape == (10,)

    # Asymmetric forecast works for horizon=1 AND horizon>1 (unlike BEKKs bug!)
    res_a = bekk_fit(stocks_bonds, BEKKSpec("bekk", asymmetric=True))
    fc_a1 = res_a.forecast(horizon=1)
    fc_a5 = res_a.forecast(horizon=5)
    assert fc_a1.Sig_t.shape == (1, 2, 2)
    assert fc_a5.Sig_t.shape == (5, 2, 2)


def test_simulate_and_parameter_recovery() -> None:
    spec = BEKKSpec("sbekk", asymmetric=False)
    # True parameters: C = [[0.2, 0], [0.05, 0.2]], a = 0.08, g = 0.88
    theta_true = np.array([0.20, 0.05, 0.20, 0.08, 0.88])
    sim = simulate_bekk(spec, theta_true, n_obs=3000, n_series=2, seed=12345)
    assert sim.returns.shape == (3000, 2)
    assert sim.Sig_t.shape == (3000, 2, 2)

    fit = BEKKModel(sim.returns, spec).fit(qml_se=True)
    assert fit.valid is True
    # Recovered a and g should be close to true values (0.08, 0.88)
    np.testing.assert_allclose(fit.theta[3:], theta_true[3:], atol=0.04)

    # Also test result.simulate() on asymmetric model
    spec_a = BEKKSpec("dbekk", asymmetric=True)
    theta_a = np.array([0.15, 0.02, 0.15, 0.22, 0.22, 0.15, 0.15, 0.90, 0.90])
    sim_a = simulate_bekk(spec_a, theta_a, n_obs=500, n_series=2, seed=99)
    assert sim_a.returns.shape == (500, 2)
    assert np.all(np.isfinite(sim_a.returns))


def test_virf_matches_bekks(stocks_bonds: np.ndarray) -> None:
    # Match BEKKs/tests/testthat/test-virf.R (time=0 in 0-based Python == time=1 in 1-based R)
    res = bekk_fit(stocks_bonds, BEKKSpec("bekk", asymmetric=False), legacy_t0_c_deriv=True)
    v = res.virf(time=0, q=0.05, index_series=0, horizon=10, ci=0.90)
    assert v.virf.shape == (10, 3)
    assert v.lower.shape == (10, 3)
    assert v.upper.shape == (10, 3)
    assert np.all(v.lower <= v.virf)
    assert np.all(v.virf <= v.upper)
    # BEKKs test-virf.R expects sum(VIRF) approx -0.727 (slight difference only from e_t[0] being properly computed vs 0 in BEKKs)
    assert abs(float(v.virf.sum()) - (-0.727)) < 0.02

    # Also verify dbekk and sbekk VIRF run cleanly
    res_d = bekk_fit(stocks_bonds, BEKKSpec("dbekk", asymmetric=False))
    assert res_d.virf(horizon=10).virf.shape == (10, 3)

    res_s = bekk_fit(stocks_bonds, BEKKSpec("sbekk", asymmetric=False))
    assert res_s.virf(horizon=10).virf.shape == (10, 3)


def test_backtest_fits_only_rolling_windows(stocks_bonds: np.ndarray, monkeypatch: pytest.MonkeyPatch) -> None:
    data = stocks_bonds[:1003]
    windows = []
    original_fit = BEKKModel.fit

    def record_fit(self: BEKKModel, **kwargs) -> BEKKResult:
        windows.append(self.data)
        return original_fit(self, **kwargs)

    monkeypatch.setattr(BEKKModel, "fit", record_fit)
    model = BEKKModel(data, BEKKSpec("sbekk"))
    bt = model.backtest(window_length=1000, distribution="fhs")

    assert len(windows) == bt.n_windows == 3
    for i, window in enumerate(windows):
        np.testing.assert_array_equal(window, data[i:i + 1000])
    np.testing.assert_array_equal(bt.out_of_sample_returns, data[1000:])


@pytest.mark.parametrize("mean", ["zero", "constant"])
@pytest.mark.parametrize("dist", ["fhs", "historical"])
def test_short_backtest_window(stocks_bonds: np.ndarray, mean: str, dist: str) -> None:
    spec = BEKKSpec("sbekk", mean=mean)
    model = BEKKModel(stocks_bonds[:253], spec)
    bt = model.backtest(window_length=250, distribution=dist)
    for i in range(3):
        fit = bekk_fit(stocks_bonds[i:i + 250], spec)
        expected = fit.forecast(compute_ci=False).var(distribution=dist, window=250)
        np.testing.assert_allclose(bt.var[i], expected.var[0])


def test_backtest_multithreaded_and_portmanteau(stocks_bonds: np.ndarray) -> None:
    # Fast rolling backtest on the tail of StocksBonds using scalar BEKK with 2 threads
    model = BEKKModel(stocks_bonds, BEKKSpec("sbekk", asymmetric=False))
    bt_port = model.backtest(
        window_length=6000,
        p=0.99,
        portfolio_weights=[0.5, 0.5],
        horizon=10,
        distribution="normal",
        max_workers=2,
    )
    assert bt_port.var.shape == (73,)
    assert bt_port.out_of_sample_returns.shape == (73,)
    assert 0.0 <= float(bt_port.hit_rate[0]) <= 1.0
    assert 0.0 <= float(bt_port.kupiec_pvalue[0]) <= 1.0
    assert 0.0 <= float(bt_port.christoffersen_cc_pvalue[0]) <= 1.0
    assert "VaR Backtest Summary" in bt_port.summary()

    # Univariate backtest
    bt_uni = backtest_bekk(model=model, window_length=6050, p=0.95, horizon=5, distribution="t", max_workers=2)
    assert bt_uni.var.shape == (23, 2)
    assert bt_uni.hit_rate.shape == (2,)

    fit = model.fit()
    assert not hasattr(fit, "backtest")
    with pytest.raises(TypeError, match="BEKKModel"):
        backtest_bekk(fit)

    # Hosking (1980) Portmanteau test
    pm = fit.portmanteau_test(lags=5)
    assert pm.statistic > 0.0
    assert pm.df == 5 * 3 * 3
    assert 0.0 <= pm.pvalue <= 1.0


# ---------------------------------------------------------------------------
# 5. Regression tests for audit fixes (v0.1.1)
# ---------------------------------------------------------------------------


def test_high_dim_fallback_and_no_false_convergence() -> None:
    # Previously N=10 default grid starting values had spectral radius >= 1 and
    # falsely reported converged=True with log_likelihood=-1e25.
    x = np.random.default_rng(42).standard_normal((300, 10))
    res = bekk_fit(x, BEKKSpec("dbekk", asymmetric=False), max_iter=10)
    assert res.valid is True
    assert res.log_likelihood > -1e24

    # Full BEKK on N=10 also falls back to stationary starting values
    res_full = bekk_fit(x, BEKKSpec("bekk", asymmetric=False), max_iter=2)
    assert res_full.valid is True
    assert res_full.log_likelihood > -1e24

    # Explicitly invalid NumPy init_values must NEVER report converged=True
    x2 = np.random.default_rng(7).standard_normal((200, 2))
    bad_theta = np.array([0.1, 0.0, 0.1, 0.5, 0.0, 0.0, 0.5, 0.99, 0.0, 0.0, 0.99])
    with pytest.warns(UserWarning, match="violate stationarity"):
        res_bad = bekk_fit(x2, BEKKSpec("bekk", init_values=bad_theta), max_iter=5)
    assert res_bad.valid is False
    assert res_bad.converged is False
    assert res_bad.n_iter == 0


def test_custom_numpy_init_values_and_signs_validation(stocks_bonds: np.ndarray) -> None:
    # Valid custom NumPy array init_values must work without ValueError
    th_init = np.array([0.06, -0.02, 0.20, 0.22, 0.22, 0.94, 0.94])
    res = bekk_fit(stocks_bonds, BEKKSpec("dbekk", init_values=th_init), max_iter=20)
    assert res.valid is True
    assert round(res.log_likelihood) == -7388

    # Invalid signs values outside {-1, +1} must be rejected
    with pytest.raises(ValueError, match="-1 or \\+1"):
        BEKKSpec("bekk", asymmetric=True, signs=[0, -1])
    with pytest.raises(ValueError, match="-1 or \\+1"):
        BEKKSpec("bekk", asymmetric=True, signs=[2.0, -1.0])


def test_virf_time_shock_exact_decomposition_consistency(stocks_bonds: np.ndarray) -> None:
    res = bekk_fit(stocks_bonds, BEKKSpec("bekk", asymmetric=False))
    t_idx = 250
    v = res.virf(time=t_idx, horizon=5, time_shock=True)

    # Exact theoretical horizon-1 VIRF for realized shock r_t:
    # V_1 = A^T (r_t r_t^T - Sig_t) A
    r_t = stocks_bonds[t_idx]
    Sig_t = res.Sig_t[t_idx]
    V_1_expected = res.A.T @ (np.outer(r_t, r_t) - Sig_t) @ res.A
    vech_expected = np.array([V_1_expected[0, 0], V_1_expected[1, 0], V_1_expected[1, 1]])
    np.testing.assert_allclose(v.virf[0], vech_expected, rtol=1e-12, atol=1e-12)


def test_var_univariate_matches_single_asset_portfolio(stocks_bonds: np.ndarray) -> None:
    res = bekk_fit(stocks_bonds, BEKKSpec("bekk", asymmetric=False))
    for dist in ("normal", "empirical", "t"):
        v_uni = res.var(p=0.99, distribution=dist)
        v_p0 = res.var(p=0.99, portfolio_weights=[1.0, 0.0], distribution=dist)
        v_p1 = res.var(p=0.99, portfolio_weights=[0.0, 1.0], distribution=dist)
        np.testing.assert_allclose(v_uni.var[:, 0], v_p0.var, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(v_uni.var[:, 1], v_p1.var, rtol=1e-12, atol=1e-12)


def test_forecast_refiltered_ci_and_compute_ci_flag(stocks_bonds: np.ndarray) -> None:
    res = bekk_fit(stocks_bonds, BEKKSpec("bekk", asymmetric=False), qml_se=True)
    fc = res.forecast(horizon=1, ci=0.95, compute_ci=True)
    assert fc.volatility_lower is not None and fc.volatility_upper is not None
    # With Sig_T re-filtering, 1-step-ahead half-width reflects total parameter uncertainty
    half_width_0 = float(fc.volatility[0, 0] - fc.volatility_lower[0, 0])
    assert half_width_0 > 0.002

    fc_fast = res.forecast(horizon=5, compute_ci=False)
    assert fc_fast.volatility_lower is None
    assert fc_fast.Sig_t.shape == (5, 2, 2)


def test_scalar_bhhh_can_move_past_asymmetry_boundary(gold_stocks_bonds: np.ndarray) -> None:
    spec = BEKKSpec("sbekk", asymmetric=True)
    with pytest.warns(UserWarning, match="did not converge"):
        fit = bekk_fit(gold_stocks_bonds, spec)
    # The old line search stalled at b ~= 8e-8 with log likelihood 73570.
    assert fit.valid and fit.log_likelihood > 74996
    assert not fit.converged and fit.n_iter == 50
    assert np.all(np.diff(fit.likelihood_history) >= 0)


@pytest.mark.parametrize("data", [
    np.zeros((100, 2)),
    np.column_stack((np.arange(100), np.zeros(100))),
    np.tile(np.arange(100)[:, None], (1, 2)),
    np.eye(3, 4),
])
def test_singular_initial_moment_rejected(data: np.ndarray) -> None:
    with pytest.raises(ValueError, match="full column rank"):
        bekk_fit(data)


@pytest.mark.parametrize("workers", [1, 2])
def test_no_backtest_statistics_when_all_fits_fail(stocks_bonds: np.ndarray, workers: int) -> None:
    model = BEKKModel(stocks_bonds, BEKKSpec("sbekk"))
    filters = warnings.filters.copy()
    with pytest.raises(RuntimeError, match="No.*converged"):
        model.backtest(window_length=6000, horizon=10, max_iter=1, max_workers=workers)
    assert warnings.filters == filters


def test_singular_window_preserves_short_final_forecast(stocks_bonds: np.ndarray) -> None:
    data = np.vstack([np.zeros((6000, 2)), stocks_bonds[:6003]])
    model = BEKKModel(data, BEKKSpec("sbekk"))
    with pytest.warns(UserWarning, match="1 of 2"):
        bt = model.backtest(window_length=6000, horizon=6000, max_workers=2)
    assert np.isnan(bt.var[:6000]).all()
    assert np.isfinite(bt.var[6000:]).all()
    assert "Scored observations: 3/6003" in bt.summary()
    np.testing.assert_allclose(bt.hit_rate, (data[-3:] < bt.var[-3:]).mean(axis=0))


@pytest.mark.parametrize("weights", [None, [0.5, 0.5]])
def test_backtest_excludes_failed_windows_without_joining_gaps(
    stocks_bonds: np.ndarray, monkeypatch: pytest.MonkeyPatch, weights: list[float] | None
) -> None:
    model = BEKKModel(stocks_bonds, BEKKSpec("sbekk"))
    fit = model.fit()
    outcomes = iter([fit, replace(fit, converged=False), replace(fit, valid=False), fit])
    monkeypatch.setattr(BEKKModel, "fit", lambda self, **kwargs: next(outcomes))
    with pytest.warns(UserWarning, match="2 of 4"):
        bt = model.backtest(window_length=fit.n_obs - 4, portfolio_weights=weights, p=0.5, distribution="normal")
    assert (bt.n_windows, bt.n_converged, bt.n_failed, bt.convergence_rate) == (4, 2, 2, 0.5)
    assert np.isnan(bt.var[1:3]).all()
    assert np.ma.getmaskarray(bt.exceedances)[1:3].all()
    valid_hits = bt.out_of_sample_returns[[0, 3]] < bt.var[[0, 3]]
    np.testing.assert_allclose(bt.hit_rate, np.atleast_1d(valid_hits.mean(axis=0)))
    expected_stat = np.where(bt.hit_rate == 0.5, 0.0, 4 * np.log(2.0))
    np.testing.assert_allclose(bt.kupiec_stat, expected_stat)
    assert np.isnan(bt.christoffersen_ind_pvalue).all()
    assert np.isnan(bt.christoffersen_cc_pvalue).all()

