import numpy as np
import pytest
from scipy import integrate, stats

from pybekks import BEKKSpec, bekk_fit


@pytest.fixture(scope="module")
def fit():
    data = np.random.default_rng(42).standard_normal((1200, 2))
    return bekk_fit(data, BEKKSpec("sbekk"))


@pytest.mark.parametrize("dist, df", [("normal", None), ("t", 5.5)])
def test_parametric_tail(fit, dist, df):
    law = stats.norm() if df is None else stats.t(df, scale=np.sqrt((df - 2) / df))
    q = law.ppf(0.01)
    e = integrate.quad(lambda x: x * law.pdf(x), -np.inf, q)[0] / 0.01
    for target in (fit, fit.forecast(3)):
        risk = target.es(distribution=dist, df=df)
        vol = np.sqrt(target.Sig_t.diagonal(axis1=1, axis2=2))
        np.testing.assert_allclose(risk.var, vol * q)
        np.testing.assert_allclose(risk.es, vol * e)
        np.testing.assert_array_equal(risk.var_loss, -risk.var)
        np.testing.assert_array_equal(risk.es_loss, -risk.es)


@pytest.mark.parametrize("dist", ["fhs", "historical"])
def test_rolling_portfolio_tail(fit, dist):
    w = np.array([0.3, 0.7])
    vol = np.sqrt(w @ fit.Sig_t @ w)
    history = fit.data @ w
    if dist == "fhs":
        history = history / vol
    risk = fit.var(portfolio_weights=w, distribution=dist)
    assert np.isnan(risk.var[:1000]).all() and np.isnan(risk.es[:1000]).all()
    fc = fit.forecast(2)
    future = fc.es(portfolio_weights=w, distribution=dist)
    for i in [1000, 1199, 1200, 1201]:
        end = min(i, fit.n_obs)
        sample = history[end - 1000:end]
        q = np.quantile(sample, 0.01)
        e = sample[sample <= q].mean()
        scale = np.sqrt(w @ fc.Sig_t[i-1200] @ w) if i >= 1200 else vol[i]
        result = future if i >= 1200 else risk
        j = i - 1200 if i >= 1200 else i
        np.testing.assert_allclose([result.var[j], result.es[j]], np.array([q, e]) * (scale if dist == "fhs" else 1))


@pytest.mark.parametrize("dist", ["normal", "t", "empirical", "historical", "fhs"])
def test_risk_single_asset(fit, dist):
    fc = fit.forecast(2)
    opts = {"window": 250} if dist in ("historical", "fhs") else {}
    both = fc.var(distribution=dist, **opts)
    single = fc.es(portfolio_weights=[0, 1], distribution=dist, **opts)
    np.testing.assert_allclose(single.es, both.es[:, 1])
    np.testing.assert_allclose(single.var, both.var[:, 1])
    assert np.all(both.es <= both.var)


def test_invalid_tail_inputs(fit):
    with pytest.raises(ValueError, match="df"):
        fit.es(distribution="t", df=2)
    with pytest.raises(ValueError, match="df"):
        fit.var(distribution="normal", df=5)
    with pytest.raises(ValueError, match="window"):
        fit.es(distribution="fhs", window=1201)
    with pytest.raises(ValueError, match="window"):
        fit.forecast().var(distribution="historical", window=0)
    with pytest.raises(ValueError, match="window"):
        fit.var(distribution="empirical", window=50)
