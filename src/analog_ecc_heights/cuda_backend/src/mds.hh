#pragma once

namespace cuda_comb {
bool device_available();

// Input uses column-major storage. The host retains ownership.
double height(const double* matrix, int rows, int columns, int m, double tol, bool parity);
}
