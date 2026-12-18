#include "bekk_core.hpp"

#include <Eigen/Cholesky>
#include <Eigen/Eigenvalues>
#include <Eigen/SVD>

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>

namespace pybekks {

namespace {

constexpr double kInvalidLogLike = -1e25;
constexpr double kLogTwoPi = 1.83787706640934548356;

Eigen::MatrixXd kronecker(const Eigen::MatrixXd& A, const Eigen::MatrixXd& B) {
    const Eigen::Index ar = A.rows();
    const Eigen::Index ac = A.cols();
    const Eigen::Index br = B.rows();
    const Eigen::Index bc = B.cols();
    Eigen::MatrixXd out(ar * br, ac * bc);
    for (Eigen::Index j = 0; j < ac; ++j) {
        for (Eigen::Index i = 0; i < ar; ++i) {
            out.block(i * br, j * bc, br, bc) = A(i, j) * B;
        }
    }
    return out;
}

/// Add (I_{n^2} + K_n) * (I_n kron X) into out (n^2 x n^2) in O(n^3).
void add_symmetrized_left_kron_full(const Eigen::MatrixXd& X, Eigen::MatrixXd& out) {
    const Eigen::Index n = X.rows();
    for (Eigen::Index c = 0; c < n; ++c) {
        for (Eigen::Index a = 0; a < n; ++a) {
            const Eigen::Index col_idx = c * n + a;
            for (Eigen::Index i = 0; i < n; ++i) {
                const double val = X(i, a);
                out(c * n + i, col_idx) += val;
                out(i * n + c, col_idx) += val;
            }
        }
    }
}

/// Add columns corresponding to diagonal parameter indices (a == c) into out (n^2 x n) in O(n^2).
void add_symmetrized_left_kron_diag(const Eigen::MatrixXd& X, Eigen::MatrixXd& out) {
    const Eigen::Index n = X.rows();
    for (Eigen::Index c = 0; c < n; ++c) {
        for (Eigen::Index i = 0; i < n; ++i) {
            const double val = X(i, c);
            out(c * n + i, c) += val;
            out(i * n + c, c) += val;
        }
    }
}

/// Constant d vec(C C^T) / d vech(C)^T of shape (n^2, n*(n+1)/2).
Eigen::MatrixXd build_dHdc_const(const Eigen::MatrixXd& C) {
    const Eigen::Index n = C.rows();
    const Eigen::Index n2 = n * n;
    const Eigen::Index nc = n * (n + 1) / 2;
    Eigen::MatrixXd dHdc = Eigen::MatrixXd::Zero(n2, nc);

    Eigen::Index param_idx = 0;
    for (Eigen::Index c = 0; c < n; ++c) {
        for (Eigen::Index r = c; r < n; ++r) {
            for (Eigen::Index j = 0; j < n; ++j) {
                const double val = C(j, c);
                dHdc(j * n + r, param_idx) += val;
                dHdc(r * n + j, param_idx) += val;
            }
            ++param_idx;
        }
    }
    return dHdc;
}

void validate_inputs(
    const Eigen::Ref<const Eigen::VectorXd>& theta,
    const Eigen::Ref<const Eigen::MatrixXd>& r,
    ModelType type,
    bool asymmetric,
    const Eigen::Ref<const Eigen::VectorXd>& signs
) {
    if (r.rows() < 2) {
        throw std::invalid_argument("Return matrix r must have at least 2 observations (rows).");
    }
    if (r.cols() < 2) {
        throw std::invalid_argument("Return matrix r must have at least 2 series (columns).");
    }
    const int n = static_cast<int>(r.cols());
    const int expected = num_params(type, asymmetric, n);
    if (theta.size() != expected) {
        throw std::invalid_argument(
            "Parameter vector theta has length " + std::to_string(theta.size()) +
            ", expected " + std::to_string(expected) + " for N=" + std::to_string(n) + "."
        );
    }
    if (asymmetric && signs.size() != n) {
        throw std::invalid_argument(
            "Asymmetric model requires signs vector of length " + std::to_string(n) +
            ", got " + std::to_string(signs.size()) + "."
        );
    }
}

/// Compute symmetric matrix square root H^{1/2} via eigendecomposition.
Eigen::MatrixXd sym_sqrt_mat(const Eigen::MatrixXd& H) {
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(H);
    if (es.info() != Eigen::Success) {
        throw std::runtime_error("Eigendecomposition failed in symmetric matrix square root.");
    }
    const Eigen::VectorXd sqrt_evals = es.eigenvalues().cwiseMax(0.0).cwiseSqrt();
    return es.eigenvectors() * sqrt_evals.asDiagonal() * es.eigenvectors().transpose();
}

/// Compute unconditional covariance matrix E[H_t] for simulation initialization.
Eigen::MatrixXd unconditional_covariance(
    const BekkMatrices& m,
    int n,
    ModelType type,
    bool asymmetric,
    double expected_signs
) {
    const Eigen::MatrixXd CC = m.C * m.C.transpose();
    if (type == ModelType::Scalar) {
        const double denom = 1.0 - m.a_scalar - (asymmetric ? m.b_scalar * expected_signs : 0.0) - m.g_scalar;
        if (!(denom > 0.0)) {
            throw std::invalid_argument("Scalar BEKK parameters are not covariance stationary.");
        }
        return CC / denom;
    }
    if (type == ModelType::Diagonal) {
        // Entrywise: H_{ij} = CC_{ij} / (1 - a_i a_j - expected_signs * b_i b_j - g_i g_j)
        const Eigen::VectorXd a = m.A.diagonal();
        const Eigen::VectorXd g = m.G.diagonal();
        const Eigen::VectorXd b = m.B.diagonal();
        Eigen::MatrixXd H0(n, n);
        for (int j = 0; j < n; ++j) {
            for (int i = 0; i < n; ++i) {
                const double denom = 1.0 - a(i) * a(j) - expected_signs * b(i) * b(j) - g(i) * g(j);
                if (!(denom > 0.0)) {
                    throw std::invalid_argument("Diagonal BEKK parameters are not covariance stationary.");
                }
                H0(i, j) = CC(i, j) / denom;
            }
        }
        return H0;
    }
    // Full BEKK: vec(H) = (I - (A kron A)^T - E[I]*(B kron B)^T - (G kron G)^T)^{-1} vec(CC)
    const int n2 = n * n;
    Eigen::MatrixXd M = Eigen::MatrixXd::Identity(n2, n2)
                        - kronecker(m.A, m.A).transpose()
                        - kronecker(m.G, m.G).transpose();
    if (asymmetric) {
        M -= expected_signs * kronecker(m.B, m.B).transpose();
    }
    Eigen::Map<const Eigen::VectorXd> vec_cc(CC.data(), n2);
    const Eigen::VectorXd vec_h0 = M.fullPivLu().solve(vec_cc);
    Eigen::MatrixXd H0 = Eigen::Map<const Eigen::MatrixXd>(vec_h0.data(), n, n);
    // Symmetrize to guard against floating-point asymmetry
    return 0.5 * (H0 + H0.transpose());
}

}  // namespace

int indicator_row(
    const Eigen::Ref<const Eigen::RowVectorXd>& r_row,
    const Eigen::Ref<const Eigen::VectorXd>& signs
) noexcept {
    const Eigen::Index n = signs.size();
    for (Eigen::Index i = 0; i < n; ++i) {
        if (signs(i) * r_row(i) < 0.0) {
            return 0;
        }
    }
    return 1;
}

double expected_indicator(
    const Eigen::Ref<const Eigen::MatrixXd>& r,
    const Eigen::Ref<const Eigen::VectorXd>& signs
) noexcept {
    const Eigen::Index T = r.rows();
    if (T == 0) {
        return 0.0;
    }
    Eigen::Index count = 0;
    for (Eigen::Index t = 0; t < T; ++t) {
        count += indicator_row(r.row(t), signs);
    }
    return static_cast<double>(count) / static_cast<double>(T);
}

Eigen::MatrixXd robust_sym_inv(const Eigen::MatrixXd& M) {
    Eigen::LLT<Eigen::MatrixXd> llt(M);
    if (llt.info() == Eigen::Success) {
        return llt.solve(Eigen::MatrixXd::Identity(M.rows(), M.cols()));
    }
    Eigen::JacobiSVD<Eigen::MatrixXd> svd(M, Eigen::ComputeThinU | Eigen::ComputeThinV);
    const auto& sv = svd.singularValues();
    if (sv.size() == 0 || sv(0) <= 0.0) {
        return Eigen::MatrixXd::Zero(M.rows(), M.cols());
    }
    const double tol = std::max(M.rows(), M.cols()) * std::numeric_limits<double>::epsilon() * sv(0);
    Eigen::VectorXd sv_inv(sv.size());
    for (Eigen::Index i = 0; i < sv.size(); ++i) {
        sv_inv(i) = (sv(i) > tol) ? (1.0 / sv(i)) : 0.0;
    }
    return svd.matrixV() * sv_inv.asDiagonal() * svd.matrixU().transpose();
}

BekkMatrices unpack_theta(
    const Eigen::Ref<const Eigen::VectorXd>& theta,
    int n,
    ModelType type,
    bool asymmetric
) {
    const int expected = num_params(type, asymmetric, n);
    if (theta.size() != expected) {
        throw std::invalid_argument("Invalid theta length for unpack_theta.");
    }

    BekkMatrices m;
    m.C = Eigen::MatrixXd::Zero(n, n);
    int idx = 0;
    for (int col = 0; col < n; ++col) {
        for (int row = col; row < n; ++row) {
            m.C(row, col) = theta(idx++);
        }
    }

    if (type == ModelType::Full) {
        const int n2 = n * n;
        m.A = Eigen::Map<const Eigen::MatrixXd>(theta.data() + idx, n, n);
        idx += n2;
        if (asymmetric) {
            m.B = Eigen::Map<const Eigen::MatrixXd>(theta.data() + idx, n, n);
            idx += n2;
        } else {
            m.B = Eigen::MatrixXd::Zero(n, n);
        }
        m.G = Eigen::Map<const Eigen::MatrixXd>(theta.data() + idx, n, n);
    } else if (type == ModelType::Diagonal) {
        m.A = theta.segment(idx, n).asDiagonal();
        idx += n;
        if (asymmetric) {
            m.B = theta.segment(idx, n).asDiagonal();
            idx += n;
        } else {
            m.B = Eigen::MatrixXd::Zero(n, n);
        }
        m.G = theta.segment(idx, n).asDiagonal();
    } else {
        m.a_scalar = theta(idx++);
        if (asymmetric) {
            m.b_scalar = theta(idx++);
        }
        m.g_scalar = theta(idx++);
        m.A = m.a_scalar * Eigen::MatrixXd::Identity(n, n);
        m.B = m.b_scalar * Eigen::MatrixXd::Identity(n, n);
        m.G = m.g_scalar * Eigen::MatrixXd::Identity(n, n);
    }

    return m;
}

Eigen::VectorXd pack_theta_full(
    const Eigen::Ref<const Eigen::MatrixXd>& C,
    const Eigen::Ref<const Eigen::MatrixXd>& A,
    const Eigen::Ref<const Eigen::MatrixXd>& G,
    const Eigen::MatrixXd* B
) {
    const int n = static_cast<int>(C.rows());
    const bool asym = (B != nullptr);
    Eigen::VectorXd theta(num_params(ModelType::Full, asym, n));
    int idx = 0;
    for (int col = 0; col < n; ++col) {
        for (int row = col; row < n; ++row) {
            theta(idx++) = C(row, col);
        }
    }
    const int n2 = n * n;
    Eigen::Map<Eigen::MatrixXd>(theta.data() + idx, n, n) = A;
    idx += n2;
    if (asym) {
        Eigen::Map<Eigen::MatrixXd>(theta.data() + idx, n, n) = *B;
        idx += n2;
    }
    Eigen::Map<Eigen::MatrixXd>(theta.data() + idx, n, n) = G;
    return theta;
}

bool valid_bekk(
    const Eigen::Ref<const Eigen::MatrixXd>& C,
    const Eigen::Ref<const Eigen::MatrixXd>& A,
    const Eigen::Ref<const Eigen::MatrixXd>& G
) {
    const Eigen::Index n = C.cols();
    if (C.rows() != n || A.rows() != n || A.cols() != n || G.rows() != n || G.cols() != n) {
        return false;
    }
    const Eigen::VectorXd theta = pack_theta_bekk(C, A, G);
    return valid_model(theta, static_cast<int>(n), ModelType::Full, false, 0.0);
}

bool valid_model(
    const Eigen::Ref<const Eigen::VectorXd>& theta,
    int n,
    ModelType type,
    bool asymmetric,
    double expected_ind
) {
    if (theta.size() != num_params(type, asymmetric, n) || !theta.allFinite()) {
        return false;
    }
    const BekkMatrices m = unpack_theta(theta, n, type, asymmetric);

    for (int i = 0; i < n; ++i) {
        if (!(m.C(i, i) > 0.0)) {
            return false;
        }
    }

    if (type == ModelType::Scalar) {
        if (!(m.a_scalar > 0.0) || !(m.g_scalar > 0.0)) {
            return false;
        }
        if (asymmetric && !(m.b_scalar > 0.0)) {
            return false;
        }
        const double sum = m.a_scalar + m.g_scalar + (asymmetric ? m.b_scalar * expected_ind : 0.0);
        return sum < 1.0;
    }

    // Identification sign constraints (matching BEKKs)
    if (!(m.A(0, 0) > 0.0) || !(m.G(0, 0) > 0.0)) {
        return false;
    }
    if (asymmetric && !(m.B(0, 0) > 0.0)) {
        return false;
    }

    if (type == ModelType::Diagonal) {
        // For diagonal matrices, eigenvalues of (A kron A) + E[I]*(B kron B) + (G kron G)
        // are simply a_i*a_j + E[I]*b_i*b_j + g_i*g_j for all 0 <= i, j < n.
        const Eigen::VectorXd a = m.A.diagonal();
        const Eigen::VectorXd g = m.G.diagonal();
        const Eigen::VectorXd b = m.B.diagonal();
        double max_ev = 0.0;
        for (int i = 0; i < n; ++i) {
            for (int j = 0; j < n; ++j) {
                const double ev = std::fabs(a(i) * a(j) + expected_ind * b(i) * b(j) + g(i) * g(j));
                if (ev > max_ev) {
                    max_ev = ev;
                }
            }
        }
        return max_ev < 1.0;
    }

    // Full BEKK: spectral radius of (A kron A) + E[I]*(B kron B) + (G kron G) < 1
    Eigen::MatrixXd prod = kronecker(m.A, m.A) + kronecker(m.G, m.G);
    if (asymmetric) {
        prod += expected_ind * kronecker(m.B, m.B);
    }
    if (!prod.allFinite()) {
        return false;
    }
    Eigen::EigenSolver<Eigen::MatrixXd> es(prod, /*computeEigenvectors=*/false);
    if (es.info() != Eigen::Success) {
        return false;
    }
    return es.eigenvalues().cwiseAbs().maxCoeff() < 1.0;
}

double loglike(
    const Eigen::Ref<const Eigen::VectorXd>& theta,
    const Eigen::Ref<const Eigen::MatrixXd>& r,
    ModelType type,
    bool asymmetric,
    const Eigen::Ref<const Eigen::VectorXd>& signs
) {
    validate_inputs(theta, r, type, asymmetric, signs);

    const int n = static_cast<int>(r.cols());
    const Eigen::Index T = r.rows();
    const double exp_ind = asymmetric ? expected_indicator(r, signs) : 0.0;

    if (!valid_model(theta, n, type, asymmetric, exp_ind)) {
        return kInvalidLogLike;
    }

    const BekkMatrices m = unpack_theta(theta, n, type, asymmetric);
    const Eigen::MatrixXd CC = m.C * m.C.transpose();
    const Eigen::MatrixXd At = m.A.transpose();
    const Eigen::MatrixXd Bt = m.B.transpose();
    const Eigen::MatrixXd Gt = m.G.transpose();

    const Eigen::VectorXd a_diag = m.A.diagonal();
    const Eigen::VectorXd b_diag = m.B.diagonal();
    const Eigen::MatrixXd gg_outer = (type == ModelType::Diagonal)
                                         ? Eigen::MatrixXd(m.G.diagonal() * m.G.diagonal().transpose())
                                         : Eigen::MatrixXd();

    Eigen::MatrixXd H = (r.transpose() * r) / static_cast<double>(T);
    Eigen::MatrixXd tmp(n, n);
    Eigen::VectorXd rt(n);
    Eigen::VectorXd z(n);
    Eigen::VectorXd zb(n);
    Eigen::LLT<Eigen::MatrixXd> llt(n);

    double llv = 0.0;

    auto accumulate_llv = [&](Eigen::Index t) -> bool {
        rt = r.row(t).transpose();
        llt.compute(H);
        if (llt.info() == Eigen::Success) {
            const auto& L = llt.matrixL();
            double log_det = 0.0;
            for (int j = 0; j < n; ++j) {
                log_det += std::log(L(j, j));
            }
            z = L.solve(rt);
            llv += 2.0 * log_det + z.squaredNorm();
            return true;
        }
        const double det = H.determinant();
        if (!(det > 0.0) || !std::isfinite(det)) {
            return false;
        }
        const Eigen::MatrixXd H_inv = robust_sym_inv(H);
        llv += std::log(det) + rt.dot(H_inv * rt);
        return true;
    };

    if (!accumulate_llv(0)) {
        return kInvalidLogLike;
    }

    for (Eigen::Index t = 1; t < T; ++t) {
        const auto r_prev = r.row(t - 1);
        const int ind = asymmetric ? indicator_row(r_prev, signs) : 0;

        if (type == ModelType::Scalar) {
            const double arch_w = m.a_scalar + (ind ? m.b_scalar : 0.0);
            rt = r_prev.transpose();
            H = CC + arch_w * (rt * rt.transpose()) + m.g_scalar * H;
        } else if (type == ModelType::Diagonal) {
            rt = r_prev.transpose();
            z = a_diag.cwiseProduct(rt);
            H = CC + z * z.transpose() + gg_outer.cwiseProduct(H);
            if (ind) {
                zb = b_diag.cwiseProduct(rt);
                H.noalias() += zb * zb.transpose();
            }
        } else {
            rt = r_prev.transpose();
            z.noalias() = At * rt;
            tmp.noalias() = Gt * H;
            H.noalias() = CC + z * z.transpose() + tmp * m.G;
            if (ind) {
                zb.noalias() = Bt * rt;
                H.noalias() += zb * zb.transpose();
            }
        }

        if (!accumulate_llv(t)) {
            return kInvalidLogLike;
        }
    }

    const double result = -0.5 * static_cast<double>(n) * static_cast<double>(T) * kLogTwoPi - 0.5 * llv;
    return std::isfinite(result) ? result : kInvalidLogLike;
}

Eigen::MatrixXd score(
    const Eigen::Ref<const Eigen::VectorXd>& theta,
    const Eigen::Ref<const Eigen::MatrixXd>& r,
    ModelType type,
    bool asymmetric,
    const Eigen::Ref<const Eigen::VectorXd>& signs,
    bool legacy_t0_c_deriv
) {
    validate_inputs(theta, r, type, asymmetric, signs);

    const int n = static_cast<int>(r.cols());
    const int n2 = n * n;
    const int nc = n * (n + 1) / 2;
    const int p = static_cast<int>(theta.size());
    const Eigen::Index T = r.rows();

    const BekkMatrices m = unpack_theta(theta, n, type, asymmetric);
    const Eigen::MatrixXd CC = m.C * m.C.transpose();
    const Eigen::MatrixXd At = m.A.transpose();
    const Eigen::MatrixXd Bt = m.B.transpose();
    const Eigen::MatrixXd Gt = m.G.transpose();

    const Eigen::MatrixXd dHdc_const = build_dHdc_const(m.C);

    // Block column counts for A, B, G
    const int na = (type == ModelType::Full) ? n2 : (type == ModelType::Diagonal ? n : 1);
    const int nb = asymmetric ? na : 0;
    const int ng = na;

    // Propagation operator for Full / Diagonal
    const Eigen::MatrixXd GGt = (type == ModelType::Full) ? kronecker(Gt, Gt) : Eigen::MatrixXd();
    Eigen::VectorXd gg_diag_vec;
    if (type == ModelType::Diagonal) {
        const Eigen::MatrixXd gg = m.G.diagonal() * m.G.diagonal().transpose();
        gg_diag_vec = Eigen::Map<const Eigen::VectorXd>(gg.data(), n2);
    }

    Eigen::MatrixXd gradients = Eigen::MatrixXd::Zero(T, p);

    Eigen::MatrixXd H = (r.transpose() * r) / static_cast<double>(T);
    Eigen::MatrixXd dHdc = legacy_t0_c_deriv ? dHdc_const : Eigen::MatrixXd::Zero(n2, nc);
    Eigen::MatrixXd dHda = Eigen::MatrixXd::Zero(n2, na);
    Eigen::MatrixXd dHdb = asymmetric ? Eigen::MatrixXd::Zero(n2, nb) : Eigen::MatrixXd();
    Eigen::MatrixXd dHdg = Eigen::MatrixXd::Zero(n2, ng);

    // Workspaces
    Eigen::MatrixXd H_inv(n, n);
    Eigen::MatrixXd M_t(n, n);
    Eigen::MatrixXd X_mat(n, n);
    Eigen::MatrixXd dHdc_next(n2, nc);
    Eigen::MatrixXd dHda_next(n2, na);
    Eigen::MatrixXd dHdb_next = asymmetric ? Eigen::MatrixXd(n2, nb) : Eigen::MatrixXd();
    Eigen::MatrixXd dHdg_next(n2, ng);
    Eigen::VectorXd rt(n);
    Eigen::VectorXd v(n);
    Eigen::VectorXd tmp_v(n);
    Eigen::VectorXd tmp_vb(n);
    Eigen::LLT<Eigen::MatrixXd> llt(n);
    const Eigen::MatrixXd eye_n = Eigen::MatrixXd::Identity(n, n);

    const Eigen::VectorXd a_diag = m.A.diagonal();
    const Eigen::VectorXd b_diag = m.B.diagonal();
    const Eigen::MatrixXd gg_outer = (type == ModelType::Diagonal)
                                         ? Eigen::MatrixXd(m.G.diagonal() * m.G.diagonal().transpose())
                                         : Eigen::MatrixXd();

    auto compute_score_row = [&](Eigen::Index t) {
        rt = r.row(t).transpose();
        llt.compute(H);
        if (llt.info() == Eigen::Success) {
            H_inv = llt.solve(eye_n);
            v = llt.solve(rt);
        } else {
            H_inv = robust_sym_inv(H);
            v.noalias() = H_inv * rt;
        }
        M_t.noalias() = H_inv - v * v.transpose();
        Eigen::Map<const Eigen::RowVectorXd> m_vec(M_t.data(), n2);

        gradients.row(t).segment(0, nc).noalias() = -0.5 * (m_vec * dHdc);
        gradients.row(t).segment(nc, na).noalias() = -0.5 * (m_vec * dHda);
        if (asymmetric) {
            gradients.row(t).segment(nc + na, nb).noalias() = -0.5 * (m_vec * dHdb);
            gradients.row(t).segment(nc + na + nb, ng).noalias() = -0.5 * (m_vec * dHdg);
        } else {
            gradients.row(t).segment(nc + na, ng).noalias() = -0.5 * (m_vec * dHdg);
        }
    };

    if (legacy_t0_c_deriv) {
        compute_score_row(0);
    }

    for (Eigen::Index t = 1; t < T; ++t) {
        const auto r_prev = r.row(t - 1);
        const int ind = asymmetric ? indicator_row(r_prev, signs) : 0;

        if (type == ModelType::Scalar) {
            rt = r_prev.transpose();
            X_mat.noalias() = rt * rt.transpose();
            Eigen::Map<const Eigen::VectorXd> vec_x(X_mat.data(), n2);
            Eigen::Map<const Eigen::VectorXd> vec_h(H.data(), n2);

            dHdc = dHdc_const + m.g_scalar * dHdc;
            dHda = vec_x + m.g_scalar * dHda;
            if (asymmetric) {
                if (ind) {
                    dHdb = vec_x + m.g_scalar * dHdb;
                } else {
                    dHdb *= m.g_scalar;
                }
            }
            dHdg = vec_h + m.g_scalar * dHdg;

            const double arch_w = m.a_scalar + (ind ? m.b_scalar : 0.0);
            H = CC + arch_w * X_mat + m.g_scalar * H;
        } else if (type == ModelType::Diagonal) {
            rt = r_prev.transpose();

            // Propagate via entrywise multiplication by vec(g g^T)
            dHdc = dHdc_const + (dHdc.array().colwise() * gg_diag_vec.array()).matrix();

            tmp_v = a_diag.cwiseProduct(rt);
            X_mat.noalias() = tmp_v * r_prev;
            dHda = dHda.array().colwise() * gg_diag_vec.array();
            add_symmetrized_left_kron_diag(X_mat, dHda);

            if (asymmetric) {
                dHdb = dHdb.array().colwise() * gg_diag_vec.array();
                if (ind) {
                    tmp_vb = b_diag.cwiseProduct(rt);
                    X_mat.noalias() = tmp_vb * r_prev;
                    add_symmetrized_left_kron_diag(X_mat, dHdb);
                }
            }

            X_mat = m.G.diagonal().asDiagonal() * H;
            dHdg = dHdg.array().colwise() * gg_diag_vec.array();
            add_symmetrized_left_kron_diag(X_mat, dHdg);

            H = CC + tmp_v * tmp_v.transpose() + gg_outer.cwiseProduct(H);
            if (ind) {
                H.noalias() += tmp_vb * tmp_vb.transpose();
            }
        } else {
            rt = r_prev.transpose();

            dHdc_next.noalias() = GGt * dHdc;
            dHdc_next += dHdc_const;
            dHdc.swap(dHdc_next);

            tmp_v.noalias() = At * rt;
            X_mat.noalias() = tmp_v * r_prev;
            dHda_next.noalias() = GGt * dHda;
            add_symmetrized_left_kron_full(X_mat, dHda_next);
            dHda.swap(dHda_next);

            if (asymmetric) {
                dHdb_next.noalias() = GGt * dHdb;
                if (ind) {
                    tmp_vb.noalias() = Bt * rt;
                    X_mat.noalias() = tmp_vb * r_prev;
                    add_symmetrized_left_kron_full(X_mat, dHdb_next);
                }
                dHdb.swap(dHdb_next);
            }

            X_mat.noalias() = Gt * H;
            dHdg_next.noalias() = GGt * dHdg;
            add_symmetrized_left_kron_full(X_mat, dHdg_next);
            dHdg.swap(dHdg_next);

            H.noalias() = CC + tmp_v * tmp_v.transpose() + X_mat * m.G;
            if (ind) {
                H.noalias() += tmp_vb * tmp_vb.transpose();
            }
        }

        compute_score_row(t);
    }

    return gradients;
}

BhhResult bhh(
    const Eigen::Ref<const Eigen::MatrixXd>& r,
    const Eigen::Ref<const Eigen::VectorXd>& theta_init,
    ModelType type,
    bool asymmetric,
    const Eigen::Ref<const Eigen::VectorXd>& signs,
    int max_iter,
    double crit,
    bool qml_se,
    bool legacy_t0_c_deriv
) {
    validate_inputs(theta_init, r, type, asymmetric, signs);
    if (max_iter < 0) {
        throw std::invalid_argument("max_iter must be non-negative.");
    }
    if (!(crit > 0.0)) {
        throw std::invalid_argument("crit must be strictly positive.");
    }

    static constexpr std::array<double, 21> kSteps = {
        9.9, 9.0, 8.0, 7.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.0,
        0.5, 0.25, 0.1, 0.01, 0.005, 0.001, 0.0005, 0.0001,
        0.00005, 0.00001, 0.0
    };
    constexpr double kBaseStep = 0.1;

    Eigen::VectorXd theta = theta_init;
    const int n = static_cast<int>(r.cols());
    const double exp_ind = asymmetric ? expected_indicator(r, signs) : 0.0;
    const bool init_valid = valid_model(theta, n, type, asymmetric, exp_ind);
    double current_lik = init_valid ? loglike(theta, r, type, asymmetric, signs) : kInvalidLogLike;

    BhhResult res;
    res.likelihood_history.reserve(static_cast<std::size_t>(max_iter) + 1);
    res.likelihood_history.push_back(current_lik);

    if (!init_valid || current_lik <= kInvalidLogLike * 0.5) {
        // Never claim convergence when starting parameters are already invalid
        res.theta = std::move(theta);
        res.se = Eigen::VectorXd::Constant(res.theta.size(), std::numeric_limits<double>::quiet_NaN());
        res.t_values = Eigen::VectorXd::Constant(res.theta.size(), std::numeric_limits<double>::quiet_NaN());
        res.vcov = Eigen::MatrixXd::Constant(res.theta.size(), res.theta.size(), std::numeric_limits<double>::quiet_NaN());
        res.log_likelihood = current_lik;
        res.n_iter = 0;
        res.converged = false;
        return res;
    }

    int iter = 0;
    bool converged = false;

    while (iter < max_iter && !converged) {
        const Eigen::MatrixXd S = score(theta, r, type, asymmetric, signs, legacy_t0_c_deriv);
        const Eigen::MatrixXd outer_score = S.transpose() * S;
        const Eigen::VectorXd score_sum = S.colwise().sum().transpose();

        Eigen::VectorXd direction;
        Eigen::LLT<Eigen::MatrixXd> llt(outer_score);
        if (llt.info() == Eigen::Success) {
            direction = llt.solve(score_sum);
        } else {
            direction = robust_sym_inv(outer_score) * score_sum;
        }

        double best_lik = current_lik;
        Eigen::VectorXd best_theta = theta;
        Eigen::VectorXd candidate(theta.size());
        bool improved = false;

        for (std::size_t idx = 0; idx + 1 < kSteps.size(); ++idx) {
            candidate.noalias() = theta + (kBaseStep * kSteps[idx]) * direction;
            const double cand_lik = loglike(candidate, r, type, asymmetric, signs);
            if (cand_lik > best_lik) {
                best_lik = cand_lik;
                best_theta = candidate;
                improved = true;
            }
        }

        ++iter;

        const double denom = std::max(std::fabs(current_lik), 1e-12);
        const double rel_improv = (best_lik - current_lik) * (best_lik - current_lik) / denom;

        theta = best_theta;
        current_lik = best_lik;
        res.likelihood_history.push_back(current_lik);

        if (!improved) {
            // Distinguish genuine stationary point from failed line search
            const double step_norm = direction.norm();
            const double grad_rel = score_sum.norm() / denom;
            if (step_norm < 1e-5 || grad_rel < 1e-4) {
                converged = true;
            } else {
                // Line search could not find an improving step; stop without claiming convergence
                converged = false;
                break;
            }
        } else if (rel_improv < crit) {
            converged = true;
        }
    }

    // Covariance matrix of parameter estimates: OPG (BHHH) or QML Sandwich H^{-1} J H^{-1}
    const Eigen::MatrixXd S_final = score(theta, r, type, asymmetric, signs, legacy_t0_c_deriv);
    const Eigen::MatrixXd J = S_final.transpose() * S_final;
    Eigen::MatrixXd vcov;
    if (qml_se) {
        const Eigen::MatrixXd H_neg = hessian(theta, r, type, asymmetric, signs);
        const Eigen::MatrixXd H_inv = robust_sym_inv(H_neg);
        vcov = H_inv * J * H_inv;
    } else {
        vcov = robust_sym_inv(J);
    }

    Eigen::VectorXd se = vcov.diagonal().cwiseMax(0.0).cwiseSqrt();
    Eigen::VectorXd t_val = theta.array() / se.array();

    res.theta = std::move(theta);
    res.se = std::move(se);
    res.t_values = std::move(t_val);
    res.vcov = std::move(vcov);
    res.log_likelihood = current_lik;
    res.n_iter = iter;
    res.converged = converged;
    return res;
}

FilterResult filter(
    const Eigen::Ref<const Eigen::MatrixXd>& r,
    const Eigen::Ref<const Eigen::VectorXd>& theta,
    ModelType type,
    bool asymmetric,
    const Eigen::Ref<const Eigen::VectorXd>& signs
) {
    validate_inputs(theta, r, type, asymmetric, signs);

    const Eigen::Index T = r.rows();
    const int n = static_cast<int>(r.cols());
    const int n2 = n * n;

    const BekkMatrices m = unpack_theta(theta, n, type, asymmetric);
    const Eigen::MatrixXd CC = m.C * m.C.transpose();
    const Eigen::MatrixXd At = m.A.transpose();
    const Eigen::MatrixXd Bt = m.B.transpose();
    const Eigen::MatrixXd Gt = m.G.transpose();

    const Eigen::VectorXd a_diag = m.A.diagonal();
    const Eigen::VectorXd b_diag = m.B.diagonal();
    const Eigen::MatrixXd gg_outer = (type == ModelType::Diagonal)
                                         ? Eigen::MatrixXd(m.G.diagonal() * m.G.diagonal().transpose())
                                         : Eigen::MatrixXd();

    FilterResult out;
    out.H_flat = Eigen::MatrixXd::Zero(T, n2);
    out.residuals = Eigen::MatrixXd::Zero(T, n);

    Eigen::MatrixXd H = (r.transpose() * r) / static_cast<double>(T);
    Eigen::MatrixXd tmp(n, n);
    Eigen::VectorXd rt(n);
    Eigen::VectorXd z(n);
    Eigen::VectorXd zb(n);
    Eigen::LLT<Eigen::MatrixXd> llt(n);

    auto store_step = [&](Eigen::Index t) {
        out.H_flat.row(t) = Eigen::Map<const Eigen::RowVectorXd>(H.data(), n2);
        llt.compute(H);
        if (llt.info() == Eigen::Success) {
            out.residuals.row(t) = llt.matrixL().solve(r.row(t).transpose()).transpose();
        } else {
            out.residuals.row(t).setZero();
        }
    };

    store_step(0);

    for (Eigen::Index t = 1; t < T; ++t) {
        const auto r_prev = r.row(t - 1);
        const int ind = asymmetric ? indicator_row(r_prev, signs) : 0;
        rt = r_prev.transpose();

        if (type == ModelType::Scalar) {
            const double arch_w = m.a_scalar + (ind ? m.b_scalar : 0.0);
            H = CC + arch_w * (rt * rt.transpose()) + m.g_scalar * H;
        } else if (type == ModelType::Diagonal) {
            z = a_diag.cwiseProduct(rt);
            H = CC + z * z.transpose() + gg_outer.cwiseProduct(H);
            if (ind) {
                zb = b_diag.cwiseProduct(rt);
                H.noalias() += zb * zb.transpose();
            }
        } else {
            z.noalias() = At * rt;
            tmp.noalias() = Gt * H;
            H.noalias() = CC + z * z.transpose() + tmp * m.G;
            if (ind) {
                zb.noalias() = Bt * rt;
                H.noalias() += zb * zb.transpose();
            }
        }
        store_step(t);
    }

    return out;
}

SimResult simulate(
    const Eigen::Ref<const Eigen::VectorXd>& theta,
    int n_obs,
    int n_series,
    ModelType type,
    bool asymmetric,
    const Eigen::Ref<const Eigen::VectorXd>& signs,
    double expected_signs,
    std::uint64_t seed
) {
    if (n_obs < 1 || n_series < 2) {
        throw std::invalid_argument("simulate requires n_obs >= 1 and n_series >= 2.");
    }
    if (asymmetric && signs.size() != n_series) {
        throw std::invalid_argument("signs vector length must match n_series.");
    }

    const BekkMatrices m = unpack_theta(theta, n_series, type, asymmetric);
    const Eigen::MatrixXd CC = m.C * m.C.transpose();
    const Eigen::MatrixXd At = m.A.transpose();
    const Eigen::MatrixXd Bt = m.B.transpose();
    const Eigen::MatrixXd Gt = m.G.transpose();

    const Eigen::VectorXd a_diag = m.A.diagonal();
    const Eigen::VectorXd b_diag = m.B.diagonal();
    const Eigen::MatrixXd gg_outer = (type == ModelType::Diagonal)
                                         ? Eigen::MatrixXd(m.G.diagonal() * m.G.diagonal().transpose())
                                         : Eigen::MatrixXd();

    Eigen::MatrixXd H = unconditional_covariance(m, n_series, type, asymmetric, expected_signs);
    const int n2 = n_series * n_series;

    SimResult out;
    out.returns = Eigen::MatrixXd::Zero(n_obs, n_series);
    out.H_flat = Eigen::MatrixXd::Zero(n_obs, n2);

    std::mt19937_64 rng(seed);
    std::normal_distribution<double> normal(0.0, 1.0);

    Eigen::VectorXd eps(n_series);
    Eigen::VectorXd rt(n_series);
    Eigen::VectorXd z(n_series);
    Eigen::VectorXd zb(n_series);
    Eigen::MatrixXd tmp(n_series, n_series);
    Eigen::LLT<Eigen::MatrixXd> llt(n_series);

    for (int t = 0; t < n_obs; ++t) {
        if (t > 0) {
            const int ind = asymmetric ? indicator_row(rt.transpose(), signs) : 0;
            if (type == ModelType::Scalar) {
                const double arch_w = m.a_scalar + (ind ? m.b_scalar : 0.0);
                H = CC + arch_w * (rt * rt.transpose()) + m.g_scalar * H;
            } else if (type == ModelType::Diagonal) {
                z = a_diag.cwiseProduct(rt);
                H = CC + z * z.transpose() + gg_outer.cwiseProduct(H);
                if (ind) {
                    zb = b_diag.cwiseProduct(rt);
                    H.noalias() += zb * zb.transpose();
                }
            } else {
                z.noalias() = At * rt;
                tmp.noalias() = Gt * H;
                H.noalias() = CC + z * z.transpose() + tmp * m.G;
                if (ind) {
                    zb.noalias() = Bt * rt;
                    H.noalias() += zb * zb.transpose();
                }
            }
        }

        out.H_flat.row(t) = Eigen::Map<const Eigen::RowVectorXd>(H.data(), n2);
        llt.compute(H);
        if (llt.info() != Eigen::Success) {
            throw std::runtime_error("Simulated covariance matrix H_t is not positive definite.");
        }
        for (int j = 0; j < n_series; ++j) {
            eps(j) = normal(rng);
        }
        rt = llt.matrixL() * eps;
        out.returns.row(t) = rt.transpose();
    }

    return out;
}

Eigen::MatrixXd virf_symmetric(
    const Eigen::Ref<const Eigen::MatrixXd>& H_t,
    const Eigen::Ref<const Eigen::VectorXd>& theta,
    const Eigen::Ref<const Eigen::VectorXd>& shock,
    int periods,
    ModelType type
) {
    const int n = static_cast<int>(H_t.rows());
    if (H_t.cols() != n || shock.size() != n || periods < 1) {
        throw std::invalid_argument("Invalid dimensions for virf_symmetric.");
    }

    const BekkMatrices m = unpack_theta(theta, n, type, false);
    const Eigen::MatrixXd B_t = sym_sqrt_mat(H_t);
    const Eigen::MatrixXd shock_diff = shock * shock.transpose() - Eigen::MatrixXd::Identity(n, n);
    const Eigen::MatrixXd delta0 = B_t * shock_diff * B_t;

    const int nc = n * (n + 1) / 2;
    Eigen::MatrixXd out = Eigen::MatrixXd::Zero(periods, nc);

    const Eigen::MatrixXd At = m.A.transpose();
    const Eigen::MatrixXd Gt = m.G.transpose();

    // Horizon h = 1 (row 0): V_1 = A^T * delta0 * A (or a * delta0 for Scalar)
    Eigen::MatrixXd V = (type == ModelType::Scalar)
                            ? Eigen::MatrixXd(m.a_scalar * delta0)
                            : Eigen::MatrixXd(At * delta0 * m.A);

    auto store_vech = [&](int row_idx, const Eigen::MatrixXd& M) {
        int col_idx = 0;
        for (int c = 0; c < n; ++c) {
            for (int r_i = c; r_i < n; ++r_i) {
                out(row_idx, col_idx++) = M(r_i, c);
            }
        }
    };

    store_vech(0, V);

    for (int h = 1; h < periods; ++h) {
        if (type == ModelType::Scalar) {
            V *= (m.a_scalar + m.g_scalar);
        } else {
            V = At * V * m.A + Gt * V * m.G;
        }
        store_vech(h, V);
    }

    return out;
}

}  // namespace pybekks
