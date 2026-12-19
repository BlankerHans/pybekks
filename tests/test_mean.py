from pathlib import Path

import numpy as np
import pytest
from scipy import stats

from pybekks import BEKKModel, BEKKSpec, bekk_fit, simulate_bekk


@pytest.fixture(scope="module")
def returns():
    data = np.loadtxt(Path(__file__).parent / "data/StocksBonds.csv", delimiter=",", skiprows=1)
    return data[:1200] + [0.2, -0.3]


@pytest.fixture(scope="module")
def fitted(returns):
    return bekk_fit(returns, BEKKSpec("sbekk", mean="vector_autoregression", lags=2))


@pytest.mark.parametrize("kwargs", [
    {"mean": "var"}, {"lags": 1}, {"mean": "constant", "lags": 2},
    *[{"mean": "vector_autoregression", "lags": p} for p in (0, -1, 1.5, True)],
])
def test_invalid_mean_spec(kwargs):
    with pytest.raises(ValueError):
        BEKKSpec(**kwargs)


def test_invalid_regression(returns):
    spec = BEKKSpec(mean="vector_autoregression")
    assert spec.lags == 1
    with pytest.raises(ValueError, match="Too few"):
        bekk_fit(returns[:5], spec)
    data = np.column_stack((returns[:, 0], np.ones(len(returns))))
    with pytest.raises(ValueError, match="design"):
        bekk_fit(data, spec)
    with pytest.raises(ValueError, match="innovations"):
        bekk_fit(data, BEKKSpec(mean="constant"))


def test_unstable_mean_is_invalid():
    data = np.random.default_rng(42).standard_normal((250, 2))
    for t in range(1, len(data)):
        data[t] += 1.02 * data[t - 1]
    with pytest.warns(UserWarning, match="unstable"):
        fit = bekk_fit(data, BEKKSpec("sbekk", mean="vector_autoregression"))
    assert not fit.valid


def test_constant_asymmetric_fit(returns):
    returns = returns[:1000]
    fit = bekk_fit(returns, BEKKSpec("dbekk", asymmetric=True, mean="constant"))
    centered = returns - returns.mean(0)
    ref = bekk_fit(centered, BEKKSpec("dbekk", asymmetric=True))
    np.testing.assert_array_equal(fit.eps_t, centered)
    np.testing.assert_allclose(fit.theta, ref.theta)
    np.testing.assert_allclose(fit.Sig_t, ref.Sig_t)
    assert fit.expected_indicator == ref.expected_indicator
    assert fit.n_params == ref.n_params + 2
    fc = fit.forecast(3)
    ref_fc = ref.forecast(3)
    np.testing.assert_allclose(fc.Sig_t_lower, ref_fc.Sig_t_lower)
    np.testing.assert_allclose(fc.var().var, ref_fc.var().var + returns.mean(0))


def test_two_stage_ols_and_forecast(returns, fitted):
    design = np.column_stack((np.ones(len(returns) - 2), returns[1:-1], returns[:-2]))
    beta = np.linalg.solve(design.T @ design, design.T @ returns[2:])
    c, a, b = beta[0], beta[1:3].T, beta[3:].T
    np.testing.assert_allclose(fitted.mean_intercept, c)
    np.testing.assert_allclose(fitted.mean_coefficients, [a, b])
    np.testing.assert_array_equal(fitted.data, returns[2:])
    np.testing.assert_allclose(fitted.mu_t, design @ beta)
    np.testing.assert_allclose(fitted.eps_t, returns[2:] - design @ beta)
    assert fitted.n_obs == len(returns) - 2
    assert fitted.n_params == fitted.theta.size + beta.size
    ref = bekk_fit(fitted.eps_t, BEKKSpec("sbekk"))
    np.testing.assert_allclose(fitted.z_t, ref.z_t)
    np.testing.assert_allclose(fitted.Sig_t, ref.Sig_t)
    fc = fitted.forecast(3)
    m1 = c + a @ returns[-1] + b @ returns[-2]
    m2 = c + a @ m1 + b @ returns[-1]
    np.testing.assert_allclose(fc.mu_t, [m1, m2, c + a @ m2 + b @ m1])
    h1, h2, h3 = ref.forecast(3).Sig_t
    impulse = a @ a + b
    expected = [h1, h2 + a @ h1 @ a.T, h3 + a @ h2 @ a.T + impulse @ h1 @ impulse.T]
    np.testing.assert_allclose(fc.Sig_t, expected)
    np.testing.assert_allclose(fitted.forecast(3, compute_ci=False).Sig_t, expected)


def test_mean_adjusted_risk(fitted):
    w = np.array([0.3, 0.7])
    fc = fitted.forecast(2)
    for result in (fitted, fc):
        risk = result.var(distribution="normal")
        scale = np.sqrt(result.Sig_t.diagonal(axis1=1, axis2=2))
        q = stats.norm.ppf(.01)
        np.testing.assert_allclose(risk.var, result.mu_t + scale * q)
        np.testing.assert_allclose(risk.es, result.mu_t - scale * stats.norm.pdf(q) / .01)

    for dist in ("historical", "fhs"):
        risk = fc.es(portfolio_weights=w, distribution=dist, window=250)
        if dist == "historical":
            sample = fitted.data[-250:] @ w
            loc, scale = np.zeros(2), np.ones(2)
        else:
            sample = (fitted.eps_t[-250:] @ w) / np.sqrt(w @ fitted.Sig_t[-250:] @ w)
            loc, scale = fc.mu_t @ w, np.sqrt(w @ fc.Sig_t @ w)
        q = np.quantile(sample, .01)
        np.testing.assert_allclose(risk.var, loc + scale * q)
        np.testing.assert_allclose(risk.es, loc + scale * sample[sample <= q].mean())


def test_simulation_applies_mean(fitted):
    sim = fitted.simulate(n_obs=30)
    ref = simulate_bekk(BEKKSpec("sbekk"), fitted.theta, 30, 2)
    np.testing.assert_allclose(sim.eps_t, ref.returns)
    a, b = fitted.mean_coefficients
    history = np.vstack((np.zeros((2, 2)), sim.returns))
    mu = fitted.mean_intercept + history[1:-1] @ a.T + history[:-2] @ b.T
    np.testing.assert_allclose(sim.returns, mu + sim.eps_t)


def test_backtest_refits_mean_in_each_window(returns):
    spec = BEKKSpec("sbekk", mean="vector_autoregression")
    model = BEKKModel(returns[:1003], spec)
    with pytest.raises(ValueError, match="window"):
        bekk_fit(returns[:1000], spec).forecast().var(distribution="fhs", window=1000)
    bt = model.backtest(distribution="fhs", max_workers=2)
    for i in range(3):
        data = returns[i:i + 1000]
        x = np.column_stack([np.ones(999), data[:-1]])
        beta = np.linalg.lstsq(x, data[1:], rcond=None)[0]
        ref = bekk_fit(data[1:] - x @ beta, BEKKSpec("sbekk"))
        risk = ref.forecast().var(distribution="fhs", window=999)
        np.testing.assert_allclose(bt.var[i], np.r_[1, data[-1]] @ beta + risk.var[0])
    np.testing.assert_array_equal(bt.out_of_sample_returns, returns[1000:1003])
