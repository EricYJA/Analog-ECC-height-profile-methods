#pragma once

#include <optional>
#include <vector>

namespace cuda_comb {
enum class Method { primal, dual_generator, dual_parity };
std::vector<double> general_height(const double* matrix, int rows, int n, std::optional<int> m,
                                   double tol, Method method);
}
