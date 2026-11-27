#include "mds.hh"
#include "common.cuh"

namespace cuda_comb {
namespace {
// One block unpacks one lexicographic subset index. All lanes select the
// same columns and copy adjacent rows into column-major matrices.
__global__ void gather(const double* matrix, int rows, int n, int width,
                       const Count* choose, Count start, double* bases, double* rhs) {
    Count rank = start + blockIdx.x;
    double* basis = bases + size_t(blockIdx.x) * rows * rows;
    double* other = rhs + size_t(blockIdx.x) * rows * (n - rows);
    int need = width;
    for (int col = 0; col < n; ++col) {
        const Count with_col = need ? choose[size_t(n - col - 1) * (width + 1) + need - 1] : 0;
        const bool selected = rank < with_col;
        if (selected) --need;
        else rank -= with_col;
        const bool in_basis = (width == rows) == selected;
        double* dest = in_basis ? basis : other;
        for (int row = threadIdx.x; row < rows; row += blockDim.x)
            dest[row] = matrix[size_t(col) * rows + row];
        if (in_basis) basis += rows;
        else other += rows;
    }
}

// Each warp factors one augmented system [A | B] in its own shared memory.
// Complete pivoting permutes the solution rows. Both MDS norms are invariant
// to that permutation, so the warp can reduce them directly after the solve.
template<int Rows, int Rhs>
__global__ void fused_mds(const double* bases, const double* targets, int count,
                          double cutoff, bool parity, Count* maximum, int* failure) {
    static_assert(Rows <= warp_width && Rhs <= warp_width);
    __shared__ double basis_tile[bases_per_block][Rows * Rows];
    __shared__ double rhs_tile[bases_per_block][Rows * Rhs];
    const int warp = threadIdx.x / warp_width;
    const int lane = threadIdx.x % warp_width;
    const int basis_id = blockIdx.x * bases_per_block + warp;
    if (basis_id >= count) return;  // Uniform across the warp, including the final batch.
    double* a = basis_tile[warp];
    double* b = rhs_tile[warp];
    for (int i = lane; i < Rows * Rows; i += warp_width)
        a[i] = bases[basis_id * Rows * Rows + i];
    for (int i = lane; i < Rows * Rhs; i += warp_width)
        b[i] = targets[basis_id * Rows * Rhs + i];
    __syncwarp();

    if (!solve_augmented(a, b, Rows, Rhs, cutoff, failure, false)) return;
    double norm = 0.0;
    if (parity && lane < Rows)
        for (int col = 0; col < Rhs; ++col) norm += fabs(b[col * Rows + lane]);
    if (!parity && lane < Rhs)
        for (int row = 0; row < Rows; ++row) norm += fabs(b[lane * Rows + row]);
    if (!isfinite(norm)) atomicMax(failure, 2);
    for (int offset = warp_width / 2; offset > 0; offset /= 2)
        norm = fmax(norm, __shfl_down_sync(0xffffffffu, norm, offset));
    if (lane == 0) atomicMax(maximum, static_cast<Count>(__double_as_longlong(norm)));
}

template<int Rows, int Rhs>
void launch_fused(const double* bases, const double* rhs, int count, double cutoff,
                  bool parity, Count* maximum, int* failure) {
    const int blocks = (count + bases_per_block - 1) / bases_per_block;
    fused_mds<Rows, Rhs><<<blocks, bases_per_block * warp_width>>>(
        bases, rhs, count, cutoff, parity, maximum, failure);
}

using FusedLauncher = decltype(&launch_fused<8, 8>);
FusedLauncher select_fused(int rows, int nrhs) {
    if (rows == nrhs) {
        switch (rows) {
            case 4: return launch_fused<4, 4>;
            case 6: return launch_fused<6, 6>;
            case 7: return launch_fused<7, 7>;
            case 8: return launch_fused<8, 8>;
            case 9: return launch_fused<9, 9>;
        }
    }
    if (rows == 6 && nrhs == 9) return launch_fused<6, 9>;
    if (rows == 9 && nrhs == 6) return launch_fused<9, 6>;
    return nullptr;
}

// Unlisted shapes use the same fused algorithm with runtime dimensions.
__global__ void runtime_mds(double* bases, double* targets, int rows, int rhs, int count,
                            bool use_shared, double cutoff, bool parity, Count* maximum,
                            int* failure) {
    extern __shared__ double scratch[];
    const int warp = threadIdx.x / warp_width;
    const int lane = threadIdx.x % warp_width;
    const int id = blockIdx.x * bases_per_block + warp;
    if (id >= count) return;
    const size_t basis_size = size_t(rows) * rows;
    const size_t rhs_size = size_t(rows) * rhs;
    double* a = bases + id * basis_size;
    double* b = targets + id * rhs_size;
    if (use_shared) {
        double* work = scratch + warp * (basis_size + rhs_size);
        for (size_t i = lane; i < basis_size; i += warp_width) work[i] = a[i];
        for (size_t i = lane; i < rhs_size; i += warp_width) work[basis_size + i] = b[i];
        a = work;
        b = work + basis_size;
        __syncwarp();
    }
    if (!solve_runtime(a, b, rows, rhs, cutoff, failure, false)) return;
    double best = 0.;
    for (int j = lane; j < (parity ? rows : rhs); j += warp_width) {
        double norm = 0.;
        for (int i = 0; i < (parity ? rhs : rows); ++i)
            norm += fabs(b[parity ? size_t(i)*rows + j : size_t(j)*rows + i]);
        if (!isfinite(norm)) atomicMax(failure, 2);
        best = fmax(best, norm);
    }
    for (int offset = warp_width / 2; offset; offset /= 2)
        best = fmax(best, __shfl_down_sync(0xffffffffu, best, offset));
    if (lane == 0) atomicMax(maximum, static_cast<Count>(__double_as_longlong(best)));
}
}  // namespace

bool device_available() {
    int devices = 0;
    return cudaGetDeviceCount(&devices) == cudaSuccess && devices > 0;
}

double height(const double* matrix, int rows, int n, int m, double tol, bool parity) {
    if (n <= 0 || rows > n || (parity ? rows == n : rows == 0))
        throw std::invalid_argument("Invalid matrix dimensions for MDS computation.");
    if (m != (parity ? rows : n - rows))
        throw std::invalid_argument("MDS methods require m equal to the code redundancy.");
    DeviceInput input(matrix, rows, n, tol);
    const double cutoff = input.cutoff;
    const size_t elements = size_t(rows) * n;
    auto& failure = input.failure;
    if (m == 0) return 1.0;

    const int nrhs = n - rows;
    const int width = std::min(rows, nrhs);
    const auto table = binomials(n, width);
    const Count total = table.back();
    Buffer<Count> choose(table.size());
    check(cudaMemcpy(choose.data, table.data(), table.size()*sizeof(Count), cudaMemcpyHostToDevice));
    // Cap the packed basis/RHS workspace, allowing at least one system.
    const size_t capacity = std::min<size_t>(4096, std::max<size_t>(1, (32u << 20) / sizeof(double) / elements));
    const int batch_size = static_cast<int>(std::min<Count>(capacity, total));
    Buffer<double> bases(size_t(batch_size)*rows*rows), targets(size_t(batch_size)*rows*nrhs);
    const auto fused = select_fused(rows, nrhs);
    const size_t shared_bytes = elements <= (48u << 10) / sizeof(double) / bases_per_block
                              ? elements * sizeof(double) * bases_per_block : 0;
    Buffer<Count> maximum(1);
    check(cudaMemset(maximum.data, 0, sizeof(Count)));
    for (Count start = 0; start < total;) {
        const int count = static_cast<int>(std::min<Count>(batch_size, total - start));
        gather<<<count, threads>>>(input.matrix.data, rows, n, width, choose.data, start, bases.data,
                                   targets.data);
        check(cudaGetLastError());
        if (fused) {
            fused(bases.data, targets.data, count, cutoff, parity, maximum.data, failure.data);
        } else {
            const int blocks = (count + bases_per_block - 1) / bases_per_block;
            runtime_mds<<<blocks, bases_per_block * warp_width, shared_bytes>>>(
                bases.data, targets.data, rows, nrhs, count, shared_bytes != 0, cutoff,
                parity, maximum.data, failure.data);
        }
        check(cudaGetLastError());
        check_factor(failure.data, "The matrix must define an MDS code.");
        start += count;
    }
    double result;
    check(cudaMemcpy(&result, maximum.data, sizeof(result), cudaMemcpyDeviceToHost));
    return result;
}
}  // namespace cuda_comb
