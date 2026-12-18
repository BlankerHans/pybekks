#include <nanobind/eigen/dense.h>
#include <nanobind/nanobind.h>
#include <nanobind/stl/vector.h>

#include "bekk_core.hpp"

namespace nb = nanobind;
using namespace pybekks;

NB_MODULE(_core, m) {
    m.doc() = "C++20/Eigen core for pybekks multivariate BEKK-GARCH models";

    nb::enum_<ModelType>(m, "ModelType")
        .value("Full", ModelType::Full)
        .value("Diagonal", ModelType::Diagonal)
        .value("Scalar", ModelType::Scalar);

    nb::class_<BekkMatrices>(m, "BekkMatrices")
        .def_ro("C", &BekkMatrices::C)
        .def_ro("A", &BekkMatrices::A)
        .def_ro("B", &BekkMatrices::B)
        .def_ro("G", &BekkMatrices::G)
        .def_ro("a_scalar", &BekkMatrices::a_scalar)
        .def_ro("b_scalar", &BekkMatrices::b_scalar)
        .def_ro("g_scalar", &BekkMatrices::g_scalar);

    nb::class_<BhhResult>(m, "BhhResult")
        .def_ro("theta", &BhhResult::theta)
        .def_ro("se", &BhhResult::se)
        .def_ro("t_values", &BhhResult::t_values)
        .def_ro("vcov", &BhhResult::vcov)
        .def_ro("log_likelihood", &BhhResult::log_likelihood)
        .def_ro("n_iter", &BhhResult::n_iter)
        .def_ro("converged", &BhhResult::converged)
        .def_ro("likelihood_history", &BhhResult::likelihood_history);

    nb::class_<FilterResult>(m, "FilterResult")
        .def_ro("Sig_flat", &FilterResult::Sig_flat)
        .def_ro("H_flat", &FilterResult::Sig_flat)
        .def_ro("residuals", &FilterResult::residuals);

    nb::class_<SimResult>(m, "SimResult")
        .def_ro("returns", &SimResult::returns)
        .def_ro("Sig_flat", &SimResult::Sig_flat)
        .def_ro("H_flat", &SimResult::Sig_flat);

    // Unified 6-model API
    m.def("num_params", &num_params,
          nb::arg("model_type"), nb::arg("asymmetric"), nb::arg("n"),
          "Return the number of free parameters for any BEKK(1,1) specification.");

    m.def("expected_indicator", &expected_indicator,
          nb::arg("r"), nb::arg("signs"),
          nb::call_guard<nb::gil_scoped_release>(),
          "Compute sample average of the asymmetric sign indicator function.");

    m.def("unpack_theta", &unpack_theta,
          nb::arg("theta"), nb::arg("n"), nb::arg("model_type"), nb::arg("asymmetric"),
          "Unpack theta into parameter matrices/scalars for any BEKK(1,1) specification.");

    m.def("valid_model", &valid_model,
          nb::arg("theta"), nb::arg("n"), nb::arg("model_type"),
          nb::arg("asymmetric"), nb::arg("expected_ind") = 0.0,
          nb::call_guard<nb::gil_scoped_release>(),
          "Check covariance stationarity and identification constraints for any BEKK(1,1) model.");

    m.def("loglike", &loglike,
          nb::arg("theta"), nb::arg("r"), nb::arg("model_type"),
          nb::arg("asymmetric"), nb::arg("signs") = Eigen::VectorXd(),
          nb::call_guard<nb::gil_scoped_release>(),
          "Evaluate Gaussian quasi-log-likelihood for any of the 6 BEKK(1,1) models.");

    m.def("score", &score,
          nb::arg("theta"), nb::arg("r"), nb::arg("model_type"),
          nb::arg("asymmetric"), nb::arg("signs") = Eigen::VectorXd(),
          nb::arg("legacy_t0_c_deriv") = false,
          nb::call_guard<nb::gil_scoped_release>(),
          "Compute analytical observation-level score matrix (T x p) for any BEKK(1,1) model.");

    m.def("hessian", &hessian,
          nb::arg("theta"), nb::arg("r"), nb::arg("model_type"),
          nb::arg("asymmetric"), nb::arg("signs") = Eigen::VectorXd(),
          nb::call_guard<nb::gil_scoped_release>(),
          "Compute exact analytical negative Hessian (-d^2 logL / dtheta^2) for any BEKK(1,1) model.");

    m.def("bhh", &bhh,
          nb::arg("r"), nb::arg("theta_init"), nb::arg("model_type"),
          nb::arg("asymmetric"), nb::arg("signs") = Eigen::VectorXd(),
          nb::arg("max_iter") = 50, nb::arg("crit") = 1e-9,
          nb::arg("qml_se") = false, nb::arg("legacy_t0_c_deriv") = false,
          nb::call_guard<nb::gil_scoped_release>(),
          "Estimate any of the 6 BEKK(1,1) models via BHHH with optional QML sandwich SEs.");

    m.def("filter", &filter,
          nb::arg("r"), nb::arg("theta"), nb::arg("model_type"),
          nb::arg("asymmetric"), nb::arg("signs") = Eigen::VectorXd(),
          nb::call_guard<nb::gil_scoped_release>(),
          "Filter conditional covariances Sig_t and standardized residuals z_t.");

    m.def("simulate", &simulate,
          nb::arg("theta"), nb::arg("n_obs"), nb::arg("n_series"),
          nb::arg("model_type"), nb::arg("asymmetric"),
          nb::arg("signs") = Eigen::VectorXd(),
          nb::arg("expected_signs") = 0.0,
          nb::arg("seed") = 42ULL,
          nb::call_guard<nb::gil_scoped_release>(),
          "Simulate returns and conditional covariances from any BEKK(1,1) model.");

    m.def("virf_symmetric", &virf_symmetric,
          nb::arg("Sig_t"), nb::arg("theta"), nb::arg("shock"),
          nb::arg("periods"), nb::arg("model_type"),
          nb::call_guard<nb::gil_scoped_release>(),
          "Compute Volatility Impulse Response Functions (Hafner & Herwartz, 2006).");

    // Backwards-compatible symmetric Full-BEKK convenience functions
    m.def("num_params_bekk", &num_params_bekk, nb::arg("n"));
    m.def("unpack_theta_bekk", &unpack_theta_bekk, nb::arg("theta"), nb::arg("n"));
    m.def("pack_theta_bekk", &pack_theta_bekk, nb::arg("C"), nb::arg("A"), nb::arg("G"));
    m.def("valid_bekk", &valid_bekk, nb::arg("C"), nb::arg("A"), nb::arg("G"),
          nb::call_guard<nb::gil_scoped_release>());
    m.def("loglike_bekk", &loglike_bekk, nb::arg("theta"), nb::arg("r"),
          nb::call_guard<nb::gil_scoped_release>());
    m.def("score_bekk", &score_bekk,
          nb::arg("theta"), nb::arg("r"), nb::arg("legacy_t0_c_deriv") = false,
          nb::call_guard<nb::gil_scoped_release>());
    m.def("bhh_bekk", &bhh_bekk,
          nb::arg("r"), nb::arg("theta_init"),
          nb::arg("max_iter") = 50, nb::arg("crit") = 1e-9,
          nb::arg("legacy_t0_c_deriv") = false,
          nb::call_guard<nb::gil_scoped_release>());
    m.def("filter_bekk", &filter_bekk,
          nb::arg("r"), nb::arg("C"), nb::arg("A"), nb::arg("G"),
          nb::call_guard<nb::gil_scoped_release>());
}
