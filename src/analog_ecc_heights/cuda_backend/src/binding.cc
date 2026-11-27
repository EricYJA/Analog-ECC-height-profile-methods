#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <limits>
#include <stdexcept>
#include "mds.hh"
#include "general.hh"

namespace py = pybind11;
using Matrix = py::array_t<double, py::array::f_style | py::array::forcecast>;

void validate_dimensions(const Matrix& input) {
    if (input.ndim() != 2 || input.shape(0) > std::numeric_limits<int>::max() ||
        input.shape(1) > std::numeric_limits<int>::max())
        throw std::invalid_argument("Expected a two-dimensional matrix with supported dimensions.");
}

template<bool parity>
double mds_height(const Matrix& input, int m, double tol) {
    validate_dimensions(input);
    return cuda_comb::height(input.data(), static_cast<int>(input.shape(0)),
                            static_cast<int>(input.shape(1)), m, tol, parity);
}

template<cuda_comb::Method method>
py::object general(const Matrix& input, std::optional<int> m, double tol) {
    validate_dimensions(input);
    std::vector<double> result;
    {
        py::gil_scoped_release release;
        result = cuda_comb::general_height(input.data(), static_cast<int>(input.shape(0)),
                                           static_cast<int>(input.shape(1)), m, tol, method);
    }
    return m ? py::cast(result.at(0)) : py::cast(result);
}

PYBIND11_MODULE(_cuda_comb, module) {
    using cuda_comb::Method;
    module.def("device_available", &cuda_comb::device_available);
    module.def("h_m_roth_primal_combinatorial", &general<Method::primal>,
               py::arg("G"), py::arg("m") = py::none(), py::arg("tol") = 1e-10);
    module.def("h_m_roth_dual_combinatorial_generator", &general<Method::dual_generator>,
               py::arg("G"), py::arg("m"), py::arg("tol") = 1e-10);
    module.def("h_m_roth_dual_combinatorial_parity", &general<Method::dual_parity>,
               py::arg("H"), py::arg("m"), py::arg("tol") = 1e-10);
    module.def("h_m_roth_mds_combinatorial", &mds_height<false>,
               py::arg("G"), py::arg("m"), py::arg("tol") = 1e-10,
               py::call_guard<py::gil_scoped_release>());
    module.def("h_m_roth_mds_combinatorial_parity", &mds_height<true>,
               py::arg("H"), py::arg("m"), py::arg("tol") = 1e-10,
               py::call_guard<py::gil_scoped_release>());
}
