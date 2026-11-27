#include "common.cuh"
#include "general.hh"

namespace cuda_comb {
namespace {
constexpr size_t workspace_budget = 32u << 20;

// Symmetry keeps the table and the supported subset counts independent of
// whether a small set or its large complement is requested.
struct Choose {
    const Count* values;
    int width;
    __device__ Count operator()(int n, int k) const {
        if (k < 0 || k > n) return 0;
        return values[size_t(n) * (width + 1) + min(k, n - k)];
    }
};

struct Subsets {
    int width;
    std::vector<Count> host;
    Buffer<Count> device;
    Subsets(int n, int width) : width(width), host(binomials(n, width)), device(host.size()) {
        check(cudaMemcpy(device.data, host.data(), host.size() * sizeof(Count), cudaMemcpyHostToDevice));
    }
    Count count(int n, int k) const { return host[size_t(n) * (width + 1) + std::min(k, n-k)]; }
    Choose view() const { return {device.data, width}; }
};

struct Selection {
    Count rank;
    int need;
    __device__ bool take(Choose choose, int remaining) {
        const Count with_column = choose(remaining, need - 1);
        if (rank < with_column) {
            --need;
            return true;
        }
        rank -= with_column;
        return false;
    }
};

__global__ void gather_rank_checks(const double* input, double* packed, int rows, int n,
                                   int selected, Choose choose, Count start) {
    Selection subset{start + blockIdx.x, selected};
    double* dest = packed + size_t(blockIdx.x) * rows * selected;
    for (int j = 0; j < n; ++j) {
        if (!subset.take(choose, n-j-1)) continue;
        for (int i = threadIdx.x; i < rows; i += blockDim.x) dest[i] = input[size_t(j)*rows+i];
        dest += rows;
    }
}

int batch_capacity(size_t bytes, Count total) {
    const size_t capacity = std::clamp(workspace_budget / bytes, size_t(1), size_t(4096));
    return static_cast<int>(std::min<Count>(capacity, total));
}

bool distance_exceeds(DeviceInput& input, int rows, int n, int m, bool parity) {
    if (m > (parity ? rows : n - rows)) return false;
    const int selected = parity ? m : n - m;
    Subsets subsets(n, std::min(m, n-m));
    const Count total = subsets.count(n, selected);
    const size_t elements = size_t(rows) * selected;
    const int capacity = batch_capacity(sizeof(double) * elements, total);
    Buffer<double> packed(capacity * elements);
    for (Count start = 0; start < total;) {
        const int count = static_cast<int>(std::min<Count>(capacity, total-start));
        gather_rank_checks<<<count, threads>>>(input.matrix.data, packed.data, rows, n,
                                               selected, subsets.view(), start);
        check(cudaGetLastError());
        factor<<<count, threads>>>(packed.data, rows, selected, input.cutoff, input.failure.data);
        check(cudaGetLastError());
        int status;
        check(cudaMemcpy(&status, input.failure.data, sizeof(int), cudaMemcpyDeviceToHost));
        if (status == 2) throw std::runtime_error("Nonfinite intermediate in CUDA rank check.");
        if (status == 1) {
            check(cudaMemset(input.failure.data, 0, sizeof(int)));
            return false;
        }
        start += count;
    }
    return true;
}

__device__ double warp_max(double value) {
    for (int delta = warp_width/2; delta; delta /= 2)
        value = fmax(value, __shfl_down_sync(0xffffffffu, value, delta));
    return __shfl_sync(0xffffffffu, value, 0);
}

// Candidates are nonnegative. A signed comparison of their FP64 bits also
// places the initial -infinity sentinel below every admissible candidate.
__device__ void record_max(double* dest, double value) {
    atomicMax(reinterpret_cast<long long*>(dest), __double_as_longlong(value));
}

struct Scoring {
    Method method;
    int first, last;  // inclusive requested height interval
    double* best;
    double* minima;
    Count target_start, local_subsets;
    int target_count;
};

// A warp evaluates the low sign bits in parallel. The prefix counter
// fixes the first sign by symmetry and needs no full-width integer mask.
__device__ void primal_scores(const double* b, int rows, int rhs, const int* order,
                              int* signs, Scoring score, int lane, int* failure) {
    const int tile_bits = min(rows - 1, 5);
    const int prefix = rows - tile_bits;
    for (int i = lane; i < prefix; i += warp_width) signs[i] = 1;
    __syncwarp();
    double best = -CUDART_INF;
    while (true) {
        if (lane < (1 << tile_bits)) {
            int above = 0, below = 0;
            double norm = 0.;
            for (int j = 0; j < rhs; ++j) {
                double value = 0.;
                for (int i = 0; i < rows; ++i) {
                    const int sign = i < prefix ? signs[i] : ((lane >> (i-prefix)) & 1 ? -1 : 1);
                    value += sign * b[size_t(j)*rows + order[i]];
                }
                const double magnitude = fabs(value);
                if (!isfinite(magnitude)) atomicMax(failure, 2);
                above += magnitude > 1.;
                below += magnitude < 1.;
                norm = fmax(norm, magnitude);
            }
            const int first = max(above, score.first);
            const int last = min(rows + rhs - below - 1, score.last);
            if (first <= last) {
                best = fmax(best, norm);
                if (score.first != score.last)
                    for (int m = first; m <= last; ++m) record_max(score.best+m-score.first, norm);
            }
        }
        if (prefix == 1) break;
        __syncwarp();
        int next = prefix - 1;
        if (lane == 0) {
            while (next > 0 && signs[next] == -1) signs[next--] = 1;
            if (next > 0) signs[next] = -1;
        }
        __syncwarp();
        if (__shfl_sync(0xffffffffu, next, 0) == 0) break;
    }
    if (score.first == score.last) {
        best = warp_max(best);
        if (lane == 0 && best >= 0.) record_max(score.best, best);
    }
}

// The sorted coordinate pool consists of complement columns (generator)
// or basis columns (parity). A target set's colex index is sum C(s_i,i+1).
__device__ void dual_scores(const double* b, int rows, int rhs, const int* columns,
                            const int* permutation, double* norms, Choose choose,
                            Scoring score, int lane, int* failure) {
    const bool parity = score.method == Method::dual_parity;
    const int pool_size = parity ? rows : rhs;
    const int* pool = parity ? columns : columns + rows;
    for (int i = lane; i < pool_size; i += warp_width) {
        double norm = 0.;
        if (parity) {
            for (int j = 0; j < rhs; ++j) norm += fabs(b[size_t(j)*rows+i]);
            norms[permutation[i]] = norm;
        } else {
            for (int j = 0; j < rows; ++j) norm += fabs(b[size_t(i)*rows+j]);
            norms[i] = norm;
        }
        if (!isfinite(norm)) atomicMax(failure, 2);
    }
    __syncwarp();
    const int m = score.first;
    for (Count id = lane; id < score.local_subsets;) {
        Selection local{id, m};
        Count target = 0;
        int member = 0;
        for (int i = 0; i < pool_size && local.need; ++i)
            if (local.take(choose, pool_size-i-1)) target += choose(pool[i], ++member);
        if (target >= score.target_start && target-score.target_start < score.target_count) {
            double* dest = score.minima + (target-score.target_start)*m;
            local = {id, m};
            member = 0;
            for (int i = 0; i < pool_size && local.need; ++i) {
                if (local.take(choose, pool_size-i-1))
                    atomicMin(reinterpret_cast<Count*>(dest + member++),
                              static_cast<Count>(__double_as_longlong(norms[i])));
            }
        }
        if (score.local_subsets-id <= warp_width) break;
        id += warp_width;
    }
}

__global__ void solve_and_score(const double* input, int rows, int n, double cutoff,
                                Choose choose, Count start, int count, Scoring score,
                                double* global_work, size_t work_stride, int* failure) {
    extern __shared__ double shared_work[];
    const int warp = threadIdx.x / warp_width;
    const int lane = threadIdx.x % warp_width;
    const int id = blockIdx.x * bases_per_block + warp;
    if (id >= count) return;
    double* a = global_work ? global_work + id*work_stride : shared_work + warp*work_stride;
    const int rhs = n-rows;
    double* b = a + size_t(rows)*rows;
    double* norms = b + size_t(rows)*rhs;
    int* columns = reinterpret_cast<int*>(norms + max(rows, rhs));
    int* permutation = columns + n;
    int* signs = permutation + rows;
    Selection basis{start + id, rows};
    int basis_col = 0, other_col = 0;
    for (int j = 0; j < n; ++j) {
        const bool selected = basis.take(choose, n-j-1);
        const int col = selected ? basis_col++ : other_col++;
        if (lane == 0) columns[selected ? col : rows+col] = j;
        double* dest = (selected ? a : b) + size_t(col)*rows;
        for (int i = lane; i < rows; i += warp_width) dest[i] = input[size_t(j)*rows+i];
    }
    for (int i = lane; i < rows; i += warp_width) permutation[i] = i;
    __syncwarp();
    if (!solve_runtime(a, b, rows, rhs, cutoff, failure, true, permutation)) return;
    if (score.method == Method::primal) {
        // Dot products follow the original basis-column order even after pivoting.
        for (int i = lane; i < rows; i += warp_width) columns[permutation[i]] = i;
        __syncwarp();
        primal_scores(b, rows, rhs, columns, signs, score, lane, failure);
    } else {
        dual_scores(b, rows, rhs, columns, permutation, norms, choose, score, lane, failure);
    }
}

__global__ void reset_minima(double* minima, size_t count) {
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += gridDim.x * blockDim.x)
        minima[i] = CUDART_INF;
}

__global__ void finish_minima(const double* minima, size_t count, double* best, int* missing) {
    double local = 0.;
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += gridDim.x * blockDim.x) {
        if (minima[i] == CUDART_INF) atomicExch(missing, 1);
        local = fmax(local, minima[i]);
    }
    using Reduce = cub::BlockReduce<double, threads>;
    __shared__ typename Reduce::TempStorage scratch;
    local = Reduce(scratch).Reduce(local, cub::Max());
    if (threadIdx.x == 0) record_max(best, local);
}
}  // namespace

std::vector<double> general_height(const double* matrix, int rows, int n, std::optional<int> m,
                                   double tol, Method method) {
    const bool parity = method == Method::dual_parity;
    const bool dual = parity || method == Method::dual_generator;
    if (n <= 0 || rows > n || (parity ? rows == n : rows == 0))
        throw std::invalid_argument("Invalid combinatorial matrix dimensions.");
    if (m ? (*m < 0 || *m >= n) : method != Method::primal)
        throw std::invalid_argument("Invalid combinatorial height index.");
    DeviceInput input(matrix, rows, n, tol);
    if (m && !*m) return {1.};
    const int redundancy = parity ? rows : n-rows;
    const int first = m.value_or(1);
    int last = m.value_or(redundancy);
    for (int index = first; index <= last; ++index) {
        if (!distance_exceeds(input, rows, n, index, parity)) {
            if (m) return {std::numeric_limits<double>::infinity()};
            last = index-1;
            break;
        }
    }
    if (last < first) return {};

    const int width = std::max(std::min(rows, n-rows), dual ? std::min(first,n-first) : 0);
    Subsets subsets(n, width);
    const Count bases = subsets.count(n, rows);
    const Count targets = dual ? subsets.count(n, first) : 1;
    const Count local_sets = dual ? subsets.count(redundancy, first) : 0;
    const size_t stride = size_t(rows)*n + std::max(rows,n-rows) + (size_t(n)+2ull*rows+1)/2;
    const int capacity = batch_capacity(sizeof(double)*stride, bases);
    const size_t shared_bytes = stride <= (48u << 10) / (sizeof(double)*bases_per_block)
                              ? stride*sizeof(double)*bases_per_block : 0;
    std::optional<Buffer<double>> global_work;
    if (!shared_bytes) global_work.emplace(stride*capacity);
    // A target tile may use the full workspace budget. It doesn't require
    // a separate matrix per target, so the 4096-system basis cap is unnecessary.
    const int tile = dual ? static_cast<int>(std::min<Count>(targets,
                        std::max<size_t>(1, workspace_budget/sizeof(double)/first))) : 1;
    std::optional<Buffer<double>> minima;
    Buffer<int> missing(1);
    check(cudaMemset(missing.data, 0, sizeof(int)));
    if (dual) minima.emplace(size_t(tile)*first);
    std::vector<double> result(last-first+1, -std::numeric_limits<double>::infinity());
    Buffer<double> best(result.size());
    check(cudaMemcpy(best.data, result.data(), result.size()*sizeof(double), cudaMemcpyHostToDevice));
    for (Count target_start = 0; target_start < targets;) {
        const int count = static_cast<int>(std::min<Count>(tile, targets-target_start));
        const size_t entries = size_t(count)*first;
        const int blocks = static_cast<int>(std::min<size_t>(4096, (entries+threads-1)/threads));
        if (dual) {
            reset_minima<<<blocks, threads>>>(minima->data, entries);
            check(cudaGetLastError());
        }
        Scoring scoring{method, first, last, best.data, dual ? minima->data : nullptr,
                        target_start, local_sets, count};
        for (Count start = 0; start < bases;) {
            const int batch = static_cast<int>(std::min<Count>(capacity, bases-start));
            solve_and_score<<<(batch+bases_per_block-1)/bases_per_block,
                              bases_per_block*warp_width, shared_bytes>>>(
                input.matrix.data, rows, n, input.cutoff, subsets.view(), start, batch,
                scoring, global_work ? global_work->data : nullptr, stride, input.failure.data);
            check(cudaGetLastError());
            start += batch;
        }
        if (dual) {
            finish_minima<<<blocks, threads>>>(minima->data, entries, best.data, missing.data);
            check(cudaGetLastError());
        }
        target_start += count;
    }
    check_factor(input.failure.data, "Invalid basis.");
    if (dual) {
        int no_basis;
        check(cudaMemcpy(&no_basis, missing.data, sizeof(int), cudaMemcpyDeviceToHost));
        if (no_basis) throw std::runtime_error("No invertible basis was found for a target set.");
    }
    check(cudaMemcpy(result.data(), best.data, result.size()*sizeof(double), cudaMemcpyDeviceToHost));
    return result;
}
}  // namespace cuda_comb
