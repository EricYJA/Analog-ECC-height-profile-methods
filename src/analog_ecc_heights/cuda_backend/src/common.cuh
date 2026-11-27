#pragma once
#include <cuda_runtime.h>
#include <math_constants.h>
#include <cub/block/block_reduce.cuh>
#include <algorithm>
#include <cmath>
#include <climits>
#include <limits>
#include <stdexcept>
#include <vector>

namespace cuda_comb {
namespace {
using Count = unsigned long long;
constexpr int threads = 64;

void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

template<class T>
struct Buffer {
    T* data;
    explicit Buffer(size_t count) {
        if (count > std::numeric_limits<size_t>::max() / sizeof(T))
            throw std::overflow_error("CUDA workspace size overflow.");
        check(cudaMalloc(&data, count * sizeof(T)));
    }
    ~Buffer() { cudaFree(data); }
    Buffer(const Buffer&) = delete;
};

// Only the smaller side of a partition is enumerated. Thus every entry
// needed for unranking is at most C(n, width), including intermediate sums.
std::vector<Count> binomials(int n, int width) {
    const size_t stride = size_t(width) + 1;
    std::vector<Count> table((size_t(n) + 1) * stride);
    for (size_t i = 0; i <= size_t(n); ++i) {
        table[i * stride] = 1;
        for (size_t j = 1; j <= std::min(i, size_t(width)); ++j) {
            const Count left = table[(i - 1) * stride + j - 1];
            const Count right = table[(i - 1) * stride + j];
            if (left > std::numeric_limits<Count>::max() - right)
                throw std::overflow_error("CUDA combinatorial subset count exceeds 64-bit indexing.");
            table[i * stride + j] = left + right;
        }
    }
    return table;
}

struct Pivot { double magnitude; size_t index; };
struct Largest {
    __device__ Pivot operator()(Pivot a, Pivot b) const {
        if (a.magnitude == b.magnitude) return a.index < b.index ? a : b;
        return a.magnitude > b.magnitude ? a : b;
    }
};

__device__ void swap_entries(double& a, double& b) {
    const double tmp = a;
    a = b;
    b = tmp;
}

// Test rectangular parent and punctured matrices using complete pivoting.
__global__ void factor(double* matrices, int rows, int cols, double cutoff, int* failure) {
    double* a = matrices + size_t(blockIdx.x) * rows * cols;
    using Reduce = cub::BlockReduce<Pivot, threads>;
    __shared__ typename Reduce::TempStorage scratch;
    __shared__ Pivot pivot;
    for (int p = 0; p < rows && p < cols; ++p) {
        const int remaining = rows - p;
        const size_t entries = size_t(remaining) * (cols - p);
        Pivot local{-1.0, 0};
        for (size_t i = threadIdx.x; i < entries; i += blockDim.x) {
            const size_t index = (p + i / remaining) * rows + p + i % remaining;
            double value = fabs(a[index]);
            local = Largest{}(local, {isfinite(value) ? value : CUDART_INF, index});
        }
        const Pivot best = Reduce(scratch).Reduce(local, Largest{});
        if (threadIdx.x == 0) pivot = best;
        __syncthreads();
        if (!isfinite(pivot.magnitude) || pivot.magnitude <= cutoff) {
            if (threadIdx.x == 0) atomicMax(failure, isfinite(pivot.magnitude) ? 1 : 2);
            return;
        }
        const int row = pivot.index % rows;
        const int col = pivot.index / rows;
        if (row != p) {
            for (int j = threadIdx.x; j < cols; j += blockDim.x)
                swap_entries(a[size_t(j)*rows + p], a[size_t(j)*rows + row]);
        }
        __syncthreads();
        if (col != p) {
            for (int i = threadIdx.x; i < rows; i += blockDim.x)
                swap_entries(a[size_t(p)*rows + i], a[size_t(col)*rows + i]);
        }
        __syncthreads();
        const size_t diagonal = size_t(p)*rows + p;
        for (int i = threadIdx.x + 1; i < remaining; i += blockDim.x)
            a[diagonal + i] /= a[diagonal];
        __syncthreads();
        const size_t updates = size_t(remaining - 1) * (cols - p - 1);
        for (size_t i = threadIdx.x; i < updates; i += blockDim.x) {
            const size_t col_offset = (1 + i / (remaining - 1)) * rows;
            const size_t row_offset = 1 + i % (remaining - 1);
            a[diagonal + col_offset + row_offset] -=
                __dmul_rn(a[diagonal + row_offset], a[diagonal + col_offset]);
        }
        __syncthreads();
    }
}

void check_factor(const int* failure, const char* invalid) {
    int status;
    check(cudaMemcpy(&status, failure, sizeof(status), cudaMemcpyDeviceToHost));
    if (status == 1) throw std::invalid_argument(invalid);
    if (status == 2) throw std::runtime_error("Nonfinite intermediate in CUDA combinatorial computation.");
}

constexpr int warp_width = 32;
constexpr int bases_per_block = 4;

// All lanes of a warp cooperate on [A | B]. Each fused caller owns disjoint
// shared or global workspace. Column swaps optionally retain the basis labels.
template<class Index = int>
__device__ __forceinline__ bool solve_augmented(double* a, double* b, int rows, int rhs,
                                                double cutoff, int* failure, bool skip_singular,
                                                int* permutation = nullptr) {
    const int lane = threadIdx.x % warp_width;
    for (int p = 0; p < rows; ++p) {
        // Break equal-magnitude pivot ties in column-major order, as in factor().
        double magnitude = -1.0;
        Index index = 0;
        for (Index i = lane; i < Index(rows) * rows; i += warp_width) {
            if (i % rows < p || i / rows < p) continue;
            const double abs_entry = fabs(a[i]);
            const double candidate = isfinite(abs_entry) ? abs_entry : CUDART_INF;
            if (candidate > magnitude) {
                magnitude = candidate;
                index = i;
            }
        }
        for (int offset = warp_width / 2; offset > 0; offset /= 2) {
            const double other = __shfl_down_sync(0xffffffffu, magnitude, offset);
            const Index other_index = __shfl_down_sync(0xffffffffu, index, offset);
            if (other > magnitude || (other == magnitude && other_index < index)) {
                magnitude = other;
                index = other_index;
            }
        }
        magnitude = __shfl_sync(0xffffffffu, magnitude, 0);
        index = __shfl_sync(0xffffffffu, index, 0);
        if (!isfinite(magnitude) || magnitude <= cutoff) {
            if (lane == 0 && (!skip_singular || !isfinite(magnitude)))
                atomicMax(failure, isfinite(magnitude) ? 1 : 2);
            return false;
        }

        const int row = index % rows;
        const int col = index / rows;
        if (row != p) {
            for (int j = lane; j < rows; j += warp_width) swap_entries(a[Index(j) * rows + p], a[Index(j) * rows + row]);
            for (int j = lane; j < rhs; j += warp_width) swap_entries(b[Index(j) * rows + p], b[Index(j) * rows + row]);
        }
        __syncwarp();
        if (col != p) {
            for (int i = lane; i < rows; i += warp_width)
                swap_entries(a[Index(p) * rows + i], a[Index(col) * rows + i]);
            if (permutation && lane == 0) {
                const int tmp = permutation[col];
                permutation[col] = permutation[p];
                permutation[p] = tmp;
            }
        }
        __syncwarp();
        for (int i = p + 1 + lane; i < rows; i += warp_width) a[Index(p) * rows + i] /= a[Index(p) * rows + p];
        __syncwarp();
        for (Index i = lane; i < Index(rows) * rows; i += warp_width) {
            if (i % rows > p && i / rows > p)
                a[i] -= __dmul_rn(a[Index(p) * rows + i % rows], a[(i / rows) * rows + p]);
        }
        for (Index i = lane; i < Index(rows) * rhs; i += warp_width) {
            if (i % rows > p)
                b[i] -= __dmul_rn(a[Index(p) * rows + i % rows], b[(i / rows) * rows + p]);
        }
        __syncwarp();
    }

    for (int j = lane; j < rhs; j += warp_width) {
        double* solution = b + Index(j) * rows;
        for (int row = rows - 1; row >= 0; --row) {
            double value = solution[row];
            for (int col = row + 1; col < rows; ++col)
                value -= a[Index(col) * rows + row] * solution[col];
            solution[row] = value / a[Index(row) * rows + row];
        }
    }
    __syncwarp();
    return true;
}

// Keep small-system address arithmetic narrow on the hot path.
__device__ __forceinline__ bool solve_runtime(double* a, double* b, int rows, int rhs,
                                              double cutoff, int* failure, bool skip_singular,
                                              int* permutation = nullptr) {
    if (size_t(rows) * max(rows, rhs) > size_t(INT_MAX - warp_width))
        return solve_augmented<unsigned long long>(a, b, rows, rhs, cutoff, failure,
                                                   skip_singular, permutation);
    return solve_augmented(a, b, rows, rhs, cutoff, failure, skip_singular, permutation);
}

struct DeviceInput {
    Buffer<double> matrix;
    Buffer<int> failure{1};
    double cutoff;

    DeviceInput(const double* input, int rows, int n, double tol)
        : matrix(std::max<size_t>(1, size_t(rows) * n)) {
        if (!std::isfinite(tol) || tol < 0.0)
            throw std::invalid_argument("tol must be finite and nonnegative.");
        const size_t elements = size_t(rows) * n;
        double scale = 0.0;
        for (size_t i = 0; i < elements; ++i) {
            if (!std::isfinite(input[i])) throw std::invalid_argument("Matrix must be finite.");
            scale = std::max(scale, std::abs(input[i]));
        }
        cutoff = tol * scale;
        check(cudaMemset(failure.data, 0, sizeof(int)));
        if (!rows) return;
        check(cudaMemcpy(matrix.data, input, elements * sizeof(double), cudaMemcpyHostToDevice));
        Buffer<double> parent(elements);
        check(cudaMemcpy(parent.data, matrix.data, elements * sizeof(double), cudaMemcpyDeviceToDevice));
        factor<<<1, threads>>>(parent.data, rows, n, cutoff, failure.data);
        check(cudaGetLastError());
        check_factor(failure.data, "Matrix must have full row rank.");
    }
};

}  // namespace
}  // namespace cuda_comb
