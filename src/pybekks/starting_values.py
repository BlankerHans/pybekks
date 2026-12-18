from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from pybekks import _core
from pybekks.spec import BEKKSpec


def _vech_lower(C: NDArray[np.float64]) -> NDArray[np.float64]:
    """Extract lower-triangular entries column-by-column (matching R/Armadillo/Eigen)."""
    n = C.shape[0]
    out = np.empty(n * (n + 1) // 2, dtype=np.float64)
    idx = 0
    for col in range(n):
        for row in range(col, n):
            out[idx] = C[row, col]
            idx += 1
    return out


def _build_initial_c(r: NDArray[np.float64], scale: float = 0.05) -> NDArray[np.float64]:
    """Build lower-triangular initial C matrix from scaled sample covariance (BEKKs convention)."""
    n_obs = r.shape[0]
    uncond_var = (r.T @ r) / float(n_obs)

    diag_var = np.maximum(np.diag(uncond_var), 1e-12)
    c_diag = scale * diag_var
    std_uncond = np.sqrt(diag_var)
    corr = uncond_var / np.outer(std_uncond, std_uncond)
    c_std = np.sqrt(c_diag)
    c_target = corr * np.outer(c_std, c_std)
    c_target = 0.5 * (c_target + c_target.T)

    try:
        return np.linalg.cholesky(c_target)
    except np.linalg.LinAlgError:
        # Regularize slightly if sample covariance is near-singular
        jitter = 1e-6 * float(np.mean(c_diag))
        return np.linalg.cholesky(c_target + jitter * np.eye(r.shape[1]))


def _ensure_stationary(
    theta: NDArray[np.float64],
    r: NDArray[np.float64],
    spec: BEKKSpec,
    exp_ind: float,
) -> NDArray[np.float64]:
    """Ensure starting parameters satisfy stationarity and sign constraints.

    Falls back from grid -> simple -> scaled diagonal starting values if needed
    (e.g. for high-dimensional systems N >= 7 where +/-0.03 off-diagonals push
    the spectral radius above 1).
    """
    n = r.shape[1]
    if _core.valid_model(theta, n, spec.cpp_model_type, spec.asymmetric, exp_ind):
        return theta

    simple = simple_starting_values(r, spec)
    if _core.valid_model(simple, n, spec.cpp_model_type, spec.asymmetric, exp_ind):
        return simple

    # Final safe fallback: shrink A, B, G progressively until strictly stationary
    nc = n * (n + 1) // 2
    candidate = simple.copy()
    for factor in (0.95, 0.90, 0.80, 0.70, 0.50):
        candidate[nc:] = simple[nc:] * factor
        if _core.valid_model(candidate, n, spec.cpp_model_type, spec.asymmetric, exp_ind):
            return candidate
    return candidate


def default_starting_values(
    r: NDArray[np.float64],
    spec: BEKKSpec,
    *,
    ensure_valid: bool = True,
) -> NDArray[np.float64]:
    """Deterministic starting values matching R's ``BEKKs::gridSearch_*``."""
    n = r.shape[1]
    c0 = _vech_lower(_build_initial_c(r, scale=0.05))
    signs = spec.resolve_signs(n)
    exp_ind = float(_core.expected_indicator(r, signs)) if spec.asymmetric else 0.0

    if spec.model_type == "sbekk":
        if spec.asymmetric:
            th = np.concatenate([c0, np.array([0.2, 0.1, 0.6], dtype=np.float64)])
        else:
            th = np.concatenate([c0, np.array([0.2, 0.7], dtype=np.float64)])
        return _ensure_stationary(th, r, spec, exp_ind) if ensure_valid else th

    if spec.model_type == "dbekk":
        a_diag = np.full(n, 0.3, dtype=np.float64)
        g_diag = np.full(n, 0.92, dtype=np.float64)
        if spec.asymmetric:
            b_diag = np.full(n, 0.3, dtype=np.float64)
            th = np.concatenate([c0, a_diag, b_diag, g_diag])
        else:
            th = np.concatenate([c0, a_diag, g_diag])
        return _ensure_stationary(th, r, spec, exp_ind) if ensure_valid else th

    # Full BEKK (column-major flattening via order="F")
    A = np.zeros((n, n), dtype=np.float64)
    G = np.zeros((n, n), dtype=np.float64)
    np.fill_diagonal(A, 0.3)
    np.fill_diagonal(G, 0.92)
    B = np.zeros((n, n), dtype=np.float64)
    if spec.asymmetric:
        np.fill_diagonal(B, 0.3)

    for i in range(n):
        for j in range(n):
            if i < j:
                val_a = -0.03 if (i == 0 and j == n - 1) else 0.03
                A[i, j] = val_a
                if spec.asymmetric:
                    B[i, j] = val_a
                G[i, j] = -0.03
            elif i > j:
                A[i, j] = 0.03
                if spec.asymmetric:
                    B[i, j] = 0.03
                G[i, j] = 0.03

    if spec.asymmetric:
        th = np.concatenate([c0, A.ravel(order="F"), B.ravel(order="F"), G.ravel(order="F")])
    else:
        th = np.concatenate([c0, A.ravel(order="F"), G.ravel(order="F")])

    return _ensure_stationary(th, r, spec, exp_ind) if ensure_valid else th


def simple_starting_values(r: NDArray[np.float64], spec: BEKKSpec) -> NDArray[np.float64]:
    """Simple diagonal starting values (fixes BEKKs's missing-B bug for asymmetric models)."""
    n = r.shape[1]
    c0 = _vech_lower(_build_initial_c(r, scale=0.05))

    if spec.model_type == "sbekk":
        if spec.asymmetric:
            return np.concatenate([c0, np.array([0.15, 0.1, 0.7], dtype=np.float64)])
        return np.concatenate([c0, np.array([0.2, 0.7], dtype=np.float64)])

    if spec.model_type == "dbekk":
        if spec.asymmetric:
            return np.concatenate([
                c0,
                np.full(n, 0.25, dtype=np.float64),
                np.full(n, 0.05, dtype=np.float64),
                np.full(n, 0.92, dtype=np.float64),
            ])
        return np.concatenate([
            c0,
            np.full(n, 0.3, dtype=np.float64),
            np.full(n, 0.92, dtype=np.float64),
        ])

    A = np.diag(np.full(n, 0.25 if spec.asymmetric else 0.3, dtype=np.float64))
    G = np.diag(np.full(n, 0.92, dtype=np.float64))
    if spec.asymmetric:
        B = np.diag(np.full(n, 0.05, dtype=np.float64))
        return np.concatenate([c0, A.ravel(order="F"), B.ravel(order="F"), G.ravel(order="F")])
    return np.concatenate([c0, A.ravel(order="F"), G.ravel(order="F")])


def default_starting_values_bekk(r: NDArray[np.float64]) -> NDArray[np.float64]:
    return default_starting_values(r, BEKKSpec("bekk", asymmetric=False))


def simple_starting_values_bekk(r: NDArray[np.float64]) -> NDArray[np.float64]:
    return simple_starting_values(r, BEKKSpec("bekk", asymmetric=False))
