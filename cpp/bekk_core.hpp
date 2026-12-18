#pragma once

#include <Eigen/Dense>
#include <cstdint>
#include <vector>

namespace pybekks {

enum class ModelType : int {
    Full = 0,      // "bekk"
    Diagonal = 1,  // "dbekk"
    Scalar = 2,    // "sbekk"
};

struct BekkMatrices {
    Eigen::MatrixXd C;  // Lower-triangular N x N
    Eigen::MatrixXd A;  // N x N (full or diagonal; scalar * I for Scalar)
    Eigen::MatrixXd B;  // N x N (zeros if symmetric)
    Eigen::MatrixXd G;  // N x N (full or diagonal; scalar * I for Scalar)
    double a_scalar = 0.0;
    double b_scalar = 0.0;
    double g_scalar = 0.0;
};

struct BhhResult {
    Eigen::VectorXd theta;
    Eigen::VectorXd se;
    Eigen::VectorXd t_values;
    Eigen::MatrixXd vcov;
    double log_likelihood = 0.0;
    int n_iter = 0;
    bool converged = false;
    std::vector<double> likelihood_history;
};

struct FilterResult {
    // Sig_t flattened as (T, N*N), where each row stores vec(Sig_t) (column-major)
    Eigen::MatrixXd Sig_flat;
    // Standardized residuals z_t = L_t^{-1} r_t of shape (T, N)
    Eigen::MatrixXd residuals;
};

struct SimResult {
    Eigen::MatrixXd returns;  // (T, N)
    Eigen::MatrixXd Sig_flat;   // (T, N*N)
};

/// Number of free parameters for any of the 6 BEKK(1,1) models.
[[nodiscard]] constexpr int num_params(ModelType type, bool asymmetric, int n) noexcept {
    const int nc = n * (n + 1) / 2;
    const int mult = asymmetric ? 3 : 2;
    switch (type) {
        case ModelType::Full:
            return nc + mult * n * n;
        case ModelType::Diagonal:
            return nc + mult * n;
        case ModelType::Scalar:
            return nc + mult;
    }
    return 0;
}

/// Indicator function: returns 1 if signs(i) * r(i) >= 0 for all i, else 0.
[[nodiscard]] int indicator_row(
    const Eigen::Ref<const Eigen::RowVectorXd>& r_row,
    const Eigen::Ref<const Eigen::VectorXd>& signs
) noexcept;

/// Sample average of the asymmetric indicator function over all rows of r.
[[nodiscard]] double expected_indicator(
    const Eigen::Ref<const Eigen::MatrixXd>& r,
    const Eigen::Ref<const Eigen::VectorXd>& signs
) noexcept;

/// Robust symmetric matrix inverse (Cholesky LLT with SVD pseudoinverse fallback).
[[nodiscard]] Eigen::MatrixXd robust_sym_inv(const Eigen::MatrixXd& M);

/// Unpack parameter vector theta for any of the 6 BEKK(1,1) models.
[[nodiscard]] BekkMatrices unpack_theta(
    const Eigen::Ref<const Eigen::VectorXd>& theta,
    int n,
    ModelType type,
    bool asymmetric
);

/// Pack parameter matrices into theta vector for Full or Diagonal models.
[[nodiscard]] Eigen::VectorXd pack_theta_full(
    const Eigen::Ref<const Eigen::MatrixXd>& C,
    const Eigen::Ref<const Eigen::MatrixXd>& A,
    const Eigen::Ref<const Eigen::MatrixXd>& G,
    const Eigen::MatrixXd* B = nullptr
);

/// Check covariance stationarity and identification constraints for any of the 6 models.
/// For asymmetric models, expected_ind is E[I(r, signs)].
[[nodiscard]] bool valid_model(
    const Eigen::Ref<const Eigen::VectorXd>& theta,
    int n,
    ModelType type,
    bool asymmetric,
    double expected_ind = 0.0
);

/// Gaussian quasi-log-likelihood for any of the 6 BEKK(1,1) models.
[[nodiscard]] double loglike(
    const Eigen::Ref<const Eigen::VectorXd>& theta,
    const Eigen::Ref<const Eigen::MatrixXd>& r,
    ModelType type,
    bool asymmetric,
    const Eigen::Ref<const Eigen::VectorXd>& signs
);

/// Analytical observation-level score matrix (T x p) for any of the 6 BEKK(1,1) models.
[[nodiscard]] Eigen::MatrixXd score(
    const Eigen::Ref<const Eigen::VectorXd>& theta,
    const Eigen::Ref<const Eigen::MatrixXd>& r,
    ModelType type,
    bool asymmetric,
    const Eigen::Ref<const Eigen::VectorXd>& signs,
    bool legacy_t0_c_deriv = false
);

/// Exact analytical negative Hessian (-d^2 logL / dtheta dtheta^T) of shape (p x p)
/// for any of the 6 BEKK(1,1) models. Positive definite at a local maximum.
[[nodiscard]] Eigen::MatrixXd hessian(
    const Eigen::Ref<const Eigen::VectorXd>& theta,
    const Eigen::Ref<const Eigen::MatrixXd>& r,
    ModelType type,
    bool asymmetric,
    const Eigen::Ref<const Eigen::VectorXd>& signs
);

/// BHHH optimizer for any of the 6 BEKK(1,1) models, with optional QML sandwich SEs.
[[nodiscard]] BhhResult bhh(
    const Eigen::Ref<const Eigen::MatrixXd>& r,
    const Eigen::Ref<const Eigen::VectorXd>& theta_init,
    ModelType type,
    bool asymmetric,
    const Eigen::Ref<const Eigen::VectorXd>& signs,
    int max_iter = 50,
    double crit = 1e-9,
    bool qml_se = false,
    bool legacy_t0_c_deriv = false
);

/// Filter conditional covariance path Sig_t and standardized residuals z_t for any of the 6 models.
[[nodiscard]] FilterResult filter(
    const Eigen::Ref<const Eigen::MatrixXd>& r,
    const Eigen::Ref<const Eigen::VectorXd>& theta,
    ModelType type,
    bool asymmetric,
    const Eigen::Ref<const Eigen::VectorXd>& signs
);

/// Simulate return series and conditional covariances from any of the 6 BEKK(1,1) models.
[[nodiscard]] SimResult simulate(
    const Eigen::Ref<const Eigen::VectorXd>& theta,
    int n_obs,
    int n_series,
    ModelType type,
    bool asymmetric,
    const Eigen::Ref<const Eigen::VectorXd>& signs,
    double expected_signs,
    std::uint64_t seed
);

/// Volatility Impulse Response Function (Hafner & Herwartz, 2006) for symmetric BEKK models.
/// Returns matrix of shape (periods, N*(N+1)/2) containing vech(VIRF_h) per row.
[[nodiscard]] Eigen::MatrixXd virf_symmetric(
    const Eigen::Ref<const Eigen::MatrixXd>& Sig_t,
    const Eigen::Ref<const Eigen::VectorXd>& theta,
    const Eigen::Ref<const Eigen::VectorXd>& shock,
    int periods,
    ModelType type
);

// --- Backwards-compatible symmetric Full-BEKK convenience functions ---

[[nodiscard]] constexpr int num_params_bekk(int n) noexcept {
    return num_params(ModelType::Full, false, n);
}

[[nodiscard]] inline BekkMatrices unpack_theta_bekk(const Eigen::Ref<const Eigen::VectorXd>& theta, int n) {
    return unpack_theta(theta, n, ModelType::Full, false);
}

[[nodiscard]] inline Eigen::VectorXd pack_theta_bekk(
    const Eigen::Ref<const Eigen::MatrixXd>& C,
    const Eigen::Ref<const Eigen::MatrixXd>& A,
    const Eigen::Ref<const Eigen::MatrixXd>& G
) {
    return pack_theta_full(C, A, G, nullptr);
}

[[nodiscard]] bool valid_bekk(
    const Eigen::Ref<const Eigen::MatrixXd>& C,
    const Eigen::Ref<const Eigen::MatrixXd>& A,
    const Eigen::Ref<const Eigen::MatrixXd>& G
);

[[nodiscard]] inline double loglike_bekk(
    const Eigen::Ref<const Eigen::VectorXd>& theta,
    const Eigen::Ref<const Eigen::MatrixXd>& r
) {
    return loglike(theta, r, ModelType::Full, false, Eigen::VectorXd());
}

[[nodiscard]] inline Eigen::MatrixXd score_bekk(
    const Eigen::Ref<const Eigen::VectorXd>& theta,
    const Eigen::Ref<const Eigen::MatrixXd>& r,
    bool legacy_t0_c_deriv = false
) {
    return score(theta, r, ModelType::Full, false, Eigen::VectorXd(), legacy_t0_c_deriv);
}

[[nodiscard]] inline BhhResult bhh_bekk(
    const Eigen::Ref<const Eigen::MatrixXd>& r,
    const Eigen::Ref<const Eigen::VectorXd>& theta_init,
    int max_iter = 50,
    double crit = 1e-9,
    bool legacy_t0_c_deriv = false
) {
    return bhh(r, theta_init, ModelType::Full, false, Eigen::VectorXd(), max_iter, crit, false, legacy_t0_c_deriv);
}

[[nodiscard]] inline FilterResult filter_bekk(
    const Eigen::Ref<const Eigen::MatrixXd>& r,
    const Eigen::Ref<const Eigen::MatrixXd>& C,
    const Eigen::Ref<const Eigen::MatrixXd>& A,
    const Eigen::Ref<const Eigen::MatrixXd>& G
) {
    const Eigen::VectorXd theta = pack_theta_bekk(C, A, G);
    return filter(r, theta, ModelType::Full, false, Eigen::VectorXd());
}

}  // namespace pybekks
