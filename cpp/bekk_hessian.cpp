#include "bekk_core.hpp"

#include <Eigen/Cholesky>
#include <stdexcept>
#include <vector>

namespace pybekks {

namespace {

enum class ParamKind : int { C = 0, A = 1, B = 2, G = 3 };

struct ParamMeta {
    ParamKind kind;
    int row;  // For C, A, B, G matrix entries (unused for Scalar a, b, g)
    int col;
};

/// Build metadata describing each element of theta in exact parameter order.
std::vector<ParamMeta> build_param_meta(int n, ModelType type, bool asymmetric) {
    std::vector<ParamMeta> meta;
    meta.reserve(static_cast<std::size_t>(num_params(type, asymmetric, n)));

    // Lower-triangular C (column-major)
    for (int c = 0; c < n; ++c) {
        for (int r = c; r < n; ++r) {
            meta.push_back({ParamKind::C, r, c});
        }
    }

    auto push_block = [&](ParamKind kind) {
        if (type == ModelType::Full) {
            for (int c = 0; c < n; ++c) {
                for (int r = 0; r < n; ++r) {
                    meta.push_back({kind, r, c});
                }
            }
        } else if (type == ModelType::Diagonal) {
            for (int i = 0; i < n; ++i) {
                meta.push_back({kind, i, i});
            }
        } else {
            meta.push_back({kind, 0, 0});
        }
    };

    push_block(ParamKind::A);
    if (asymmetric) {
        push_block(ParamKind::B);
    }
    push_block(ParamKind::G);
    return meta;
}

/// Add (Delta^T M + M^T Delta) where Delta = e_r e_c^T, given MG = M^T = G^T Sig (i.e. sym(Delta^T * MG)).
/// Specifically computes out += Delta^T * Z + Z^T * Delta for any Z (n x n), where Delta = e_r e_c^T.
/// Note: (Delta^T * Z)(c, j) = Z(r, j), and its transpose adds to (j, c).
inline void add_sym_delta_t_Z(int r, int c, const Eigen::MatrixXd& Z, Eigen::MatrixXd& out) {
    const int n = static_cast<int>(Z.cols());
    for (int j = 0; j < n; ++j) {
        const double v = Z(r, j);
        out(c, j) += v;
        out(j, c) += v;
    }
}

/// Add (Delta * Z^T + Z * Delta^T) for Delta = e_r e_c^T: (Delta * Z^T)(r, j) = Z(j, c).
inline void add_sym_delta_Zt(int r, int c, const Eigen::MatrixXd& Z, Eigen::MatrixXd& out) {
    const int n = static_cast<int>(Z.rows());
    for (int j = 0; j < n; ++j) {
        const double v = Z(j, c);
        out(r, j) += v;
        out(j, r) += v;
    }
}

/// Add (Delta_k * Delta_l^T + Delta_l * Delta_k^T) for Delta_k = e_{rk} e_{ck}^T.
/// Non-zero iff ck == cl: adds 1 to (rk, rl) and (rl, rk).
inline void add_sym_delta_delta_t(int rk, int ck, int rl, int cl, Eigen::MatrixXd& out) {
    if (ck == cl) {
        out(rk, rl) += 1.0;
        out(rl, rk) += 1.0;
    }
}

/// Add scale * (Delta_k^T * X * Delta_l + Delta_l^T * X * Delta_k) for symmetric X.
/// (Delta_k^T * X * Delta_l)(ck, cl) = X(rk, rl).
inline void add_sym_delta_t_X_delta(
    int rk, int ck, int rl, int cl,
    const Eigen::MatrixXd& X,
    double scale,
    Eigen::MatrixXd& out
) {
    const double v = scale * X(rk, rl);
    out(ck, cl) += v;
    out(cl, ck) += v;
}

/// Upper-triangular pair index for 0 <= k <= l < p.
inline std::size_t pair_idx(int k, int l, int p) noexcept {
    return static_cast<std::size_t>(k) * static_cast<std::size_t>(p)
           - static_cast<std::size_t>(k) * static_cast<std::size_t>(k - 1) / 2
           + static_cast<std::size_t>(l - k);
}

/// Whether E_{t,k,l} = d^2 Sig_t / (dtheta_k dtheta_l) can ever be non-zero.
bool pair_has_second_deriv(const ParamMeta& mk, const ParamMeta& ml, ModelType type) noexcept {
    if (type == ModelType::Scalar) {
        if (mk.kind == ParamKind::C && ml.kind == ParamKind::C) return true;
        if (ml.kind == ParamKind::G) return true;  // (C,g), (a,g), (b,g), (g,g)
        return false;
    }
    // Matrix BEKK (Full & Diagonal):
    // Non-zero for (C,C), (A,A), (B,B), and any pair involving G.
    if (mk.kind == ml.kind) return true;
    if (mk.kind == ParamKind::G || ml.kind == ParamKind::G) return true;
    return false;
}

}  // namespace

Eigen::MatrixXd hessian(
    const Eigen::Ref<const Eigen::VectorXd>& theta,
    const Eigen::Ref<const Eigen::MatrixXd>& r,
    ModelType type,
    bool asymmetric,
    const Eigen::Ref<const Eigen::VectorXd>& signs
) {
    if (r.rows() < 2 || r.cols() < 2) {
        throw std::invalid_argument("Return matrix r must have at least 2 rows and 2 columns.");
    }
    const int n = static_cast<int>(r.cols());
    const int p = static_cast<int>(theta.size());
    const Eigen::Index T = r.rows();

    if (p != num_params(type, asymmetric, n)) {
        throw std::invalid_argument("Invalid theta length for hessian.");
    }
    if (asymmetric && signs.size() != n) {
        throw std::invalid_argument("Invalid signs length for asymmetric hessian.");
    }

    const BekkMatrices m = unpack_theta(theta, n, type, asymmetric);
    const Eigen::MatrixXd CC = m.C * m.C.transpose();
    const Eigen::MatrixXd At = m.A.transpose();
    const Eigen::MatrixXd Bt = m.B.transpose();
    const Eigen::MatrixXd Gt = m.G.transpose();

    const auto meta = build_param_meta(n, type, asymmetric);
    const std::size_t n_pairs = static_cast<std::size_t>(p) * static_cast<std::size_t>(p + 1) / 2;

    // Precompute which (k, l) pairs have non-zero second derivatives E_{t,k,l}
    std::vector<bool> active_pair(n_pairs, false);
    for (int k = 0; k < p; ++k) {
        for (int l = k; l < p; ++l) {
            active_pair[pair_idx(k, l, p)] = pair_has_second_deriv(meta[k], meta[l], type);
        }
    }

    // State at t = 0: Sig_0 = (r^T r) / T is constant => D_{0,k} = 0 and E_{0,k,l} = 0
    Eigen::MatrixXd Sig = (r.transpose() * r) / static_cast<double>(T);
    std::vector<Eigen::MatrixXd> D(static_cast<std::size_t>(p), Eigen::MatrixXd::Zero(n, n));
    std::vector<Eigen::MatrixXd> D_next(static_cast<std::size_t>(p), Eigen::MatrixXd::Zero(n, n));
    std::vector<Eigen::MatrixXd> E(n_pairs);
    for (std::size_t idx = 0; idx < n_pairs; ++idx) {
        if (active_pair[idx]) {
            E[idx] = Eigen::MatrixXd::Zero(n, n);
        }
    }

    // Per-step caches for O(p^2 * n^2) accumulation of d^2 ell_t / dtheta_k dtheta_l
    std::vector<Eigen::MatrixXd> W(static_cast<std::size_t>(p), Eigen::MatrixXd(n, n));  // Sig^{-1} D_k
    std::vector<Eigen::VectorXd> u(static_cast<std::size_t>(p), Eigen::VectorXd(n));     // D_k v_t
    std::vector<Eigen::VectorXd> Sig_inv_u(static_cast<std::size_t>(p), Eigen::VectorXd(n));    // Sig^{-1} D_k v_t
    std::vector<Eigen::MatrixXd> D_prev_G(static_cast<std::size_t>(p), Eigen::MatrixXd(n, n));  // D_{t-1,k} * G

    Eigen::MatrixXd Sig_inv(n, n);
    Eigen::MatrixXd M_t(n, n);
    Eigen::MatrixXd X_prev(n, n);
    Eigen::MatrixXd X_A(n, n);
    Eigen::MatrixXd X_B(n, n);
    Eigen::MatrixXd Sig_G(n, n);
    Eigen::MatrixXd tmp_nn(n, n);
    Eigen::VectorXd rt(n);
    Eigen::VectorXd v(n);
    Eigen::LLT<Eigen::MatrixXd> llt(n);
    const Eigen::MatrixXd eye_n = Eigen::MatrixXd::Identity(n, n);

    // Accumulate d^2 logL / (dtheta_k dtheta_l); negate at end to return positive-definite -Hessian
    Eigen::MatrixXd hess_ll = Eigen::MatrixXd::Zero(p, p);

    for (Eigen::Index t = 1; t < T; ++t) {
        const auto r_prev = r.row(t - 1);
        const int ind = asymmetric ? indicator_row(r_prev, signs) : 0;
        rt = r_prev.transpose();
        X_prev.noalias() = rt * rt.transpose();

        if (type == ModelType::Scalar) {
            // 1. Update second derivatives E_{t,k,l} using D_{t-1}
            for (int k = 0; k < p; ++k) {
                for (int l = k; l < p; ++l) {
                    const std::size_t idx = pair_idx(k, l, p);
                    if (!active_pair[idx]) continue;

                    Eigen::MatrixXd& Ekl = E[idx];
                    Ekl *= m.g_scalar;

                    if (meta[k].kind == ParamKind::C && meta[l].kind == ParamKind::C) {
                        add_sym_delta_delta_t(meta[k].row, meta[k].col, meta[l].row, meta[l].col, Ekl);
                    } else if (meta[l].kind == ParamKind::G) {
                        if (meta[k].kind == ParamKind::G) {
                            Ekl.noalias() += 2.0 * D[static_cast<std::size_t>(k)];
                        } else {
                            Ekl.noalias() += D[static_cast<std::size_t>(k)];
                        }
                    }
                }
            }

            // 2. Update first derivatives D_{t,k}
            for (int k = 0; k < p; ++k) {
                Eigen::MatrixXd& Dk = D[static_cast<std::size_t>(k)];
                Dk *= m.g_scalar;
                switch (meta[k].kind) {
                    case ParamKind::C:
                        add_sym_delta_Zt(meta[k].row, meta[k].col, m.C, Dk);
                        break;
                    case ParamKind::A:
                        Dk.noalias() += X_prev;
                        break;
                    case ParamKind::B:
                        if (ind) Dk.noalias() += X_prev;
                        break;
                    case ParamKind::G:
                        Dk.noalias() += Sig;
                        break;
                }
            }

            // 3. Update Sig_t
            const double arch_w = m.a_scalar + (ind ? m.b_scalar : 0.0);
            Sig = CC + arch_w * X_prev + m.g_scalar * Sig;
        } else {
            // Matrix BEKK (Full or Diagonal)
            // Precompute D_{t-1,k} * G once per k for (k, G) and (G, G) cross terms
            for (int k = 0; k < p; ++k) {
                D_prev_G[static_cast<std::size_t>(k)].noalias() = D[static_cast<std::size_t>(k)] * m.G;
            }

            // 1. Update second derivatives E_{t,k,l} using D_{t-1} and Sig_{t-1}
            for (int k = 0; k < p; ++k) {
                const auto& mk = meta[k];
                for (int l = k; l < p; ++l) {
                    const std::size_t idx = pair_idx(k, l, p);
                    if (!active_pair[idx]) continue;

                    const auto& ml = meta[l];
                    Eigen::MatrixXd& Ekl = E[idx];

                    // Propagate: Ekl = G^T * E_{t-1,k,l} * G
                    tmp_nn.noalias() = Gt * Ekl;
                    Ekl.noalias() = tmp_nn * m.G;

                    if (mk.kind == ParamKind::C && ml.kind == ParamKind::C) {
                        add_sym_delta_delta_t(mk.row, mk.col, ml.row, ml.col, Ekl);
                    } else if (mk.kind == ParamKind::A && ml.kind == ParamKind::A) {
                        add_sym_delta_t_X_delta(mk.row, mk.col, ml.row, ml.col, X_prev, 1.0, Ekl);
                    } else if (mk.kind == ParamKind::B && ml.kind == ParamKind::B) {
                        if (ind) {
                            add_sym_delta_t_X_delta(mk.row, mk.col, ml.row, ml.col, X_prev, 1.0, Ekl);
                        }
                    }

                    if (mk.kind == ParamKind::G) {
                        add_sym_delta_t_Z(mk.row, mk.col, D_prev_G[static_cast<std::size_t>(l)], Ekl);
                    }
                    if (ml.kind == ParamKind::G) {
                        add_sym_delta_t_Z(ml.row, ml.col, D_prev_G[static_cast<std::size_t>(k)], Ekl);
                    }
                    if (mk.kind == ParamKind::G && ml.kind == ParamKind::G) {
                        add_sym_delta_t_X_delta(mk.row, mk.col, ml.row, ml.col, Sig, 1.0, Ekl);
                    }
                }
            }

            // 2. Update first derivatives D_{t,k}
            X_A.noalias() = X_prev * m.A;
            if (ind) {
                X_B.noalias() = X_prev * m.B;
            }
            Sig_G.noalias() = Sig * m.G;

            for (int k = 0; k < p; ++k) {
                const auto& mk = meta[k];
                Eigen::MatrixXd& Dk_next = D_next[static_cast<std::size_t>(k)];
                Dk_next.noalias() = Gt * D_prev_G[static_cast<std::size_t>(k)];

                switch (mk.kind) {
                    case ParamKind::C:
                        add_sym_delta_Zt(mk.row, mk.col, m.C, Dk_next);
                        break;
                    case ParamKind::A:
                        add_sym_delta_t_Z(mk.row, mk.col, X_A, Dk_next);
                        break;
                    case ParamKind::B:
                        if (ind) {
                            add_sym_delta_t_Z(mk.row, mk.col, X_B, Dk_next);
                        }
                        break;
                    case ParamKind::G:
                        add_sym_delta_t_Z(mk.row, mk.col, Sig_G, Dk_next);
                        break;
                }
            }
            D.swap(D_next);

            // 3. Update Sig_t
            Sig.noalias() = CC + At * X_A + Gt * Sig_G;
            if (ind) {
                Sig.noalias() += Bt * X_B;
            }
        }

        // 4. Accumulate Hessian contribution for observation t:
        //    d^2 ell_t / (dtheta_k dtheta_l) =
        //        -0.5 * tr(M_t E_{t,k,l}) + 0.5 * tr(W_k W_l) - u_k^T (Sig^{-1} u_l)
        rt = r.row(t).transpose();
        llt.compute(Sig);
        if (llt.info() == Eigen::Success) {
            Sig_inv = llt.solve(eye_n);
            v = llt.solve(rt);
        } else {
            Sig_inv = robust_sym_inv(Sig);
            v.noalias() = Sig_inv * rt;
        }
        M_t.noalias() = Sig_inv - v * v.transpose();

        for (int k = 0; k < p; ++k) {
            const auto& Dk = D[static_cast<std::size_t>(k)];
            W[static_cast<std::size_t>(k)].noalias() = Sig_inv * Dk;
            u[static_cast<std::size_t>(k)].noalias() = Dk * v;
            Sig_inv_u[static_cast<std::size_t>(k)].noalias() = Sig_inv * u[static_cast<std::size_t>(k)];
        }

        for (int k = 0; k < p; ++k) {
            const auto& Wk = W[static_cast<std::size_t>(k)];
            const auto& uk = u[static_cast<std::size_t>(k)];
            for (int l = k; l < p; ++l) {
                const std::size_t idx = pair_idx(k, l, p);
                const double term_E = active_pair[idx] ? (-0.5 * (M_t.cwiseProduct(E[idx])).sum()) : 0.0;
                const double term_W = 0.5 * (Wk.cwiseProduct(W[static_cast<std::size_t>(l)].transpose())).sum();
                const double term_u = -uk.dot(Sig_inv_u[static_cast<std::size_t>(l)]);
                hess_ll(k, l) += term_E + term_W + term_u;
            }
        }
    }

    // Symmetrize and negate (return positive-definite negative Hessian -d^2 logL / dtheta^2)
    for (int k = 0; k < p; ++k) {
        for (int l = k + 1; l < p; ++l) {
            hess_ll(l, k) = hess_ll(k, l);
        }
    }
    return -hess_ll;
}

}  // namespace pybekks
