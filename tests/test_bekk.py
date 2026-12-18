from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from pybekks import BEKKModel, BEKKSpec, _core, bekk_fit

DATA_DIR = Path(__file__).parent / "data"


def load_csv(name: str) -> tuple[np.ndarray, list[str]]:
    path = DATA_DIR / name
    with path.open("r", encoding="utf-8") as f:
        header = [col.strip().strip('"') for col in f.readline().strip().split(",")]
    data = np.loadtxt(path, delimiter=",", skiprows=1, dtype=np.float64)
    return data, header


@pytest.fixture(scope="module")
def stocks_bonds() -> np.ndarray:
    data, _ = load_csv("StocksBonds.csv")
    return data


@pytest.fixture(scope="module")
def gold_stocks_bonds() -> np.ndarray:
    data, _ = load_csv("GoldStocksBonds.csv")
    return data


def test_pack_unpack_roundtrip() -> None:
    theta = np.array(
        [0.026, -0.054, 0.118, 0.20, -0.01, -0.02, 0.30, 0.97, 0.003, 0.019, 0.94],
        dtype=np.float64,
    )
    mats = _core.unpack_theta_bekk(theta, 2)
    assert mats.C.shape == (2, 2)
    assert mats.C[0, 1] == 0.0
    assert mats.C[1, 0] == pytest.approx(-0.054)
    # Column-major check: A = [[0.20, -0.02], [-0.01, 0.30]]
    assert mats.A[0, 0] == pytest.approx(0.20)
    assert mats.A[1, 0] == pytest.approx(-0.01)
    assert mats.A[0, 1] == pytest.approx(-0.02)
    assert mats.A[1, 1] == pytest.approx(0.30)

    repacked = _core.pack_theta_bekk(mats.C, mats.A, mats.G)
    np.testing.assert_allclose(repacked, theta)


def test_valid_bekk_constraints() -> None:
    C = np.array([[0.1, 0.0], [0.02, 0.1]])
    A = np.array([[0.25, 0.01], [-0.01, 0.25]])
    G = np.array([[0.90, 0.0], [0.0, 0.90]])
    assert _core.valid_bekk(C, A, G) is True

    # Negative diagonal on C -> invalid
    C_bad = C.copy()
    C_bad[1, 1] = -0.1
    assert _core.valid_bekk(C_bad, A, G) is False

    # Negative A[0, 0] -> invalid identification sign
    A_bad = A.copy()
    A_bad[0, 0] = -0.25
    assert _core.valid_bekk(C, A_bad, G) is False

    # Non-stationary (spectral radius >= 1) -> invalid
    G_nonstat = np.array([[0.99, 0.0], [0.0, 0.99]])
    assert _core.valid_bekk(C, A, G_nonstat) is False


def test_loglike_matches_bekks_2d(stocks_bonds: np.ndarray) -> None:
    # Exact vector from BEKKs/tests/testthat/test-loglike_bekk.R
    theta = np.array(
        [
            0.026486941, -0.054371863, 0.118496142,
            0.199628848, -0.007720701, -0.008865618, 0.298887218,
            0.976954018, 0.003170047, 0.019283272, 0.941393723,
        ],
        dtype=np.float64,
    )
    ll = _core.loglike_bekk(theta, stocks_bonds)
    assert math.trunc(ll) == -7425


def test_loglike_matches_bekks_3d(gold_stocks_bonds: np.ndarray) -> None:
    # Exact vector from BEKKs/tests/testthat/test-loglike_bekk.R
    theta = np.array(
        [
            0.0010122220, -0.0002678085, 0.0001905036, 0.0008937830, 0.0003111280, 0.0003893194,
            0.2453276126, 0.0222127631, -0.0434456548, -0.0366629406, 0.2637613982, -0.0248105673,
            0.0624407934, -0.0016446789, 0.1733957064, 0.9651528236, -0.0060973318, 0.0155928988,
            0.0125157899, 0.9606411455, 0.0008724460, -0.0196494968, -0.0009070321, 0.9801993180,
        ],
        dtype=np.float64,
    )
    ll = _core.loglike_bekk(theta, gold_stocks_bonds)
    assert math.trunc(ll) == 75249


def test_score_matches_bekks_legacy_and_finite_diff_2d(stocks_bonds: np.ndarray) -> None:
    # Exact vector from BEKKs/tests/testthat/test-score_bekk.R
    theta = np.array(
        [
            0.062, -0.02689, 0.210177,
            0.2236, -0.03, -0.03, 0.2236,
            0.94868, 0.03, -0.03, 0.9487,
        ],
        dtype=np.float64,
    )

    # 1. Legacy BEKKs compatibility check (non-zero dSig_dC at t=0)
    score_legacy = _core.score_bekk(theta, stocks_bonds, legacy_t0_c_deriv=True)
    assert math.trunc(float(score_legacy.sum())) == -166954

    # 2. Exact analytical gradient must match central finite differences of loglike_bekk
    score_exact = _core.score_bekk(theta, stocks_bonds, legacy_t0_c_deriv=False)
    grad_analytical = score_exact.sum(axis=0)

    eps = 1e-6
    grad_fd = np.zeros_like(theta)
    for k in range(theta.size):
        step = np.zeros_like(theta)
        step[k] = eps
        grad_fd[k] = (
            _core.loglike_bekk(theta + step, stocks_bonds)
            - _core.loglike_bekk(theta - step, stocks_bonds)
        ) / (2.0 * eps)

    np.testing.assert_allclose(grad_analytical, grad_fd, rtol=1e-6, atol=1e-4)


def test_score_matches_bekks_legacy_and_finite_diff_3d(gold_stocks_bonds: np.ndarray) -> None:
    # Exact vector from BEKKs/tests/testthat/test-score_bekk.R
    theta = np.array(
        [
            0.0015876334, 0.0002258635, 0.0006750149, 0.0014719950, -0.0005589923, 0.0012654071,
            0.2610727800, 0.0003034200, 0.0224087426, 0.0156283014, 0.2989689227, 0.0275966405,
            0.0131739627, 0.0495781047, 0.2682630137, 0.9561381437, 0.0005135573, -0.0072066784,
            -0.0072261195, 0.9440457439, -0.0043198682, -0.0139102556, -0.0069184635, 0.9599385388,
        ],
        dtype=np.float64,
    )

    score_legacy = _core.score_bekk(theta, gold_stocks_bonds, legacy_t0_c_deriv=True)
    assert math.trunc(float(score_legacy.sum())) == -771528

    # Exact analytical gradient check on a 400-row slice for fast finite-diff test
    r_sub = gold_stocks_bonds[:400]
    grad_analytical = _core.score_bekk(theta, r_sub, legacy_t0_c_deriv=False).sum(axis=0)
    eps = 1e-7
    grad_fd = np.zeros_like(theta)
    for k in range(theta.size):
        step = np.zeros_like(theta)
        step[k] = eps
        grad_fd[k] = (
            _core.loglike_bekk(theta + step, r_sub) - _core.loglike_bekk(theta - step, r_sub)
        ) / (2.0 * eps)

    np.testing.assert_allclose(grad_analytical, grad_fd, rtol=1e-5, atol=1e-3)


def test_bhh_matches_bekks_2d(stocks_bonds: np.ndarray) -> None:
    # Exact test from BEKKs/tests/testthat/test-bhh_bekk.R
    theta = np.array(
        [
            0.062, -0.02689, 0.210177,
            0.2236, -0.03, -0.03, 0.2236,
            0.94868, 0.03, -0.03, 0.9487,
        ],
        dtype=np.float64,
    )
    res_legacy = _core.bhh_bekk(stocks_bonds, theta, max_iter=50, crit=1e-9, legacy_t0_c_deriv=True)
    assert math.trunc(res_legacy.log_likelihood) == -7382
    assert res_legacy.n_iter == 13
    assert res_legacy.converged is True

    # Exact-gradient mode converges to essentially the same optimum
    res_exact = _core.bhh_bekk(stocks_bonds, theta, max_iter=50, crit=1e-9, legacy_t0_c_deriv=False)
    assert math.trunc(res_exact.log_likelihood) == -7382
    assert res_exact.converged is True
    # Likelihood history should be monotonically non-decreasing (unlike BEKKs bug!)
    hist = np.asarray(res_exact.likelihood_history)
    assert np.all(np.diff(hist) >= -1e-12)


def test_high_level_api_2d_and_3d(stocks_bonds: np.ndarray, gold_stocks_bonds: np.ndarray) -> None:
    # 2D StocksBonds fit (matches BEKKs/tests/testthat/test-bekk_fit.R)
    res2 = bekk_fit(stocks_bonds, max_iter=50, crit=1e-9)
    assert round(res2.log_likelihood) == -7382
    assert round(float(res2.theta.sum())) == 2
    assert res2.valid is True
    assert res2.Sig_t.shape == (stocks_bonds.shape[0], 2, 2)
    assert res2.residuals.shape == stocks_bonds.shape

    # Residuals should have approx identity covariance
    cov_e = np.cov(res2.residuals, rowvar=False)
    np.testing.assert_allclose(cov_e, np.eye(2), atol=0.08)

    # Conditional correlations should have unit diagonal and values in [-1, 1]
    corr = res2.conditional_correlations
    np.testing.assert_allclose(np.diagonal(corr, axis1=1, axis2=2), 1.0, atol=1e-12)
    assert np.all(np.abs(corr) <= 1.0 + 1e-12)

    summary_text = res2.summary()
    assert "BEKK(1,1) Estimation Summary" in summary_text
    assert "Log-Likelihood" in summary_text

    # 3D GoldStocksBonds fit (matches BEKKs/tests/testthat/test-bekk_fit.R)
    res3 = BEKKModel(gold_stocks_bonds, BEKKSpec()).fit(max_iter=50, crit=1e-9)
    assert round(res3.log_likelihood) == 75249
    assert round(float(res3.theta.sum())) == 4
    assert res3.valid is True
    assert res3.Sig_t.shape == (gold_stocks_bonds.shape[0], 3, 3)
