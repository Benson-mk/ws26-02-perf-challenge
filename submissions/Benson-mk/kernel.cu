#include "transfer.h"

#include <algorithm>
#include <atomic>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>

#include <cublas_v2.h>
#include <cuda_runtime.h>

namespace {

void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

void check(cublasStatus_t status) {
    if (status != CUBLAS_STATUS_SUCCESS) throw std::runtime_error(cublasGetStatusString(status));
}

constexpr int max_bands = 6;

// Reuse storage and CUDA handles within one calling thread. Every invocation
// uploads fresh inputs and writes into new NumPy arrays.
struct Workspace {
    cudaStream_t compute = nullptr;
    cudaStream_t upload = nullptr;
    cudaStream_t download = nullptr;
    cudaEvent_t uploaded = nullptr;
    cudaEvent_t begin_copy = nullptr;
    cudaEvent_t end_copy = nullptr;
    double download_rate = 0;  // GB/s
    cudaEvent_t finished[max_bands] = {};
    cublasHandle_t blas = nullptr;
    double* data = nullptr;
    size_t capacity = 0;
    unsigned char* staging = nullptr;
    size_t host_capacity = 0;

    void initialize() {
        check(cudaStreamCreateWithFlags(&compute, cudaStreamNonBlocking));
        check(cudaStreamCreateWithFlags(&upload, cudaStreamNonBlocking));
        check(cudaStreamCreateWithFlags(&download, cudaStreamNonBlocking));
        check(cudaEventCreateWithFlags(&uploaded, cudaEventDisableTiming));
        check(cudaEventCreate(&begin_copy));
        check(cudaEventCreate(&end_copy));
        for (auto& event : finished) check(cudaEventCreateWithFlags(&event, cudaEventDisableTiming));
        check(cublasCreate(&blas));
        check(cublasSetStream(blas, compute));
    }

    void reserve(size_t elements, size_t staging_bytes) {
        if (elements > capacity) {
            check(cudaFree(data));
            data = nullptr;
            capacity = 0;
            check(cudaMalloc(&data, elements * sizeof(double)));
            capacity = elements;
        }
        if (staging_bytes > host_capacity) {
            if (staging) check(cudaFreeHost(staging));
            staging = nullptr;
            host_capacity = 0;
            check(cudaMallocHost(&staging, staging_bytes));
            host_capacity = staging_bytes;
        }
    }

    ~Workspace() {
        if (staging) cudaFreeHost(staging);
        if (data) cudaFree(data);
        if (blas) cublasDestroy(blas);
        for (auto event : finished) if (event) cudaEventDestroy(event);
        if (end_copy) cudaEventDestroy(end_copy);
        if (begin_copy) cudaEventDestroy(begin_copy);
        if (uploaded) cudaEventDestroy(uploaded);
        if (download) cudaStreamDestroy(download);
        if (upload) cudaStreamDestroy(upload);
        if (compute) cudaStreamDestroy(compute);
    }
};

constexpr int threads = 256;
constexpr int warp = 32;
// With |score| <= 300 this also bounds unnormalized feature sums.
// A 32-bit particle count times this limit is safe to download as FP32.
constexpr double fast_norm2_limit = 1.e18;

template<bool maximum>
__device__ double warp_reduce(double value) {
    #pragma unroll
    for (int offset = warp/2; offset; offset >>= 1) {
        double other = __shfl_xor_sync(0xffffffff, value, offset);
        value = maximum ? fmax(value, other) : value + other;
    }
    return value;
}

template<bool maximum, int block = threads>
__device__ double block_reduce(double value) {
    __shared__ double partial[block / warp];
    double local = warp_reduce<maximum>(value);
    if (threadIdx.x % warp == 0) partial[threadIdx.x / warp] = local;
    __syncthreads();
    double neutral = maximum ? -INFINITY : 0.0;
    int lane = threadIdx.x % warp;
    return warp_reduce<maximum>(lane < block / warp ? partial[lane] : neutral);
}

// Errors in separate energies may add coherently in a cell near zero.
// If the deposits cancel a field of size A, sum_i ||U_i|| <= sqrt(n*A).
// Allow for the 2*||U_i|| factor in the energy error. For a larger norm use
// a relative budget, since all the deposits at a cell are nonnegative.
struct DepositBudget {
    double absolute;
    double proportional;
};

DepositBudget deposit_budget(const int64_t* coords, const double* grid, int n, int h, int w,
                             bool compact, bool diffuse) {
    double magnitude = 2.0;
    for (int i = 0; i < n; ++i) {
        int64_t r = coords[2*i], c = coords[2*i+1];
        if (uint64_t(r) >= uint64_t(h) || uint64_t(c) >= uint64_t(w))
            throw std::out_of_range("Particle coordinate outside grid");
        if (!diffuse) magnitude = std::max(magnitude, -grid[r*w + c]);
    }
    // The compact transfer checks the bound as it packs the input.
    if (diffuse && !compact && n) {
        #pragma omp simd reduction(max:magnitude)
        for (int i = 0; i < h*w; ++i) magnitude = std::max(magnitude, -grid[i]);
    }
    return {2.5e-7 / std::sqrt(std::max(1, n) * magnitude), 2.5e-7 / magnitude};
}

__global__ void check_scale(const double* p, int n, int d, double factor,
                            double limit, unsigned long long* largest_norm2, int* range_error) {
    int row = (blockIdx.x * blockDim.x + threadIdx.x) / warp;
    if (row >= n) return;
    int lane = threadIdx.x % warp;
    double norm2 = 0;
    for (int j = lane; j < d; j += warp) {
        double value = p[size_t(row)*d + j];
        norm2 += value * value;
    }
    norm2 = warp_reduce<false>(norm2);
    if (lane != 0) return;
    if (range_error && norm2 > fast_norm2_limit) atomicExch(range_error, 1);
    // Nonnegative doubles have the same ordering as their unsigned bit patterns.
    if (norm2 * sqrt(norm2) * factor > limit)
        atomicMax(largest_norm2, static_cast<unsigned long long>(__double_as_longlong(norm2)));
}

// Check the actual pooled norm before spending time on sensitive rows.
// The weights have a common scale within each row.
__global__ void refine_pool(const unsigned long long* largest_norm2, double* weights,
                            double* sums, double* denominators, const double* queries,
                            const double* p, const double* m, int n, int d,
                            double metric_norm2, double factor, DepositBudget budget) {
    if (!*largest_norm2) return;
    double* pooled = sums + size_t(blockIdx.x) * d;
    double norm2 = 0;
    double inverse = 1.0 / denominators[blockIdx.x];
    for (int b = threadIdx.x; b < d; b += threads) {
        double value = pooled[b] * inverse;
        norm2 += value * value;
    }
    double norm = sqrt(block_reduce<false>(norm2));
    double limit = fmax(budget.absolute, budget.proportional * norm);
    double max_norm2 = __longlong_as_double(*largest_norm2);
    if (max_norm2 * sqrt(max_norm2) * factor <= limit) return;

    double* row = weights + size_t(blockIdx.x) * n;
    // The mean is at most the row maximum. This includes every score
    // within 64 of the maximum with either raw or max-shifted exponentials.
    // For very large features even a tiny weight can affect the result.
    const double cutoff = max_norm2 > fast_norm2_limit
                          ? 0.0 : exp(-64.0) * (denominators[blockIdx.x]/n);
    int contenders = 0;
    for (int j = threadIdx.x; j < n; j += threads) contenders += row[j] >= cutoff;
    __syncthreads();
    if (block_reduce<false>(contenders) < 2) return;
    const double* query = queries + size_t(blockIdx.x) * d;
    // A wide matrix can make the coarse bound pessimistic. At any point
    // inside row a of the scalar sum, the coefficients of P[j] are a mix
    // of the preceding and current partial products of query @ M.
    double prefix_norm2 = 0;
    for (int b = threadIdx.x; b < d; b += threads) {
        double prefix = 0;
        for (int a = 0; a < d; ++a) {
            prefix += query[a] * m[size_t(a)*d+b];
            prefix_norm2 += prefix * prefix;
        }
    }
    __syncthreads();  // The previous sum used the same shared reduction buffer.
    prefix_norm2 = block_reduce<false>(prefix_norm2);
    // Cauchy-Schwarz over the d^2 partial sums, including the 1/sqrt(d)
    // score scale, plus rounding of the products and final scaling.
    double bound = DBL_EPSILON * max_norm2 *
                   (d * sqrt(2*prefix_norm2) + 4*sqrt(max_norm2 * metric_norm2 / d));
    if (bound <= limit) return;

    double largest = -INFINITY;
    for (int j = threadIdx.x; j < n; j += threads) {
        if (row[j] < cutoff) {
            row[j] = -INFINITY;
            continue;
        }
        double acc = 0;
        for (int a = 0; a < d; ++a) {
            for (int b = 0; b < d; ++b) {
                double term = __dmul_rn(query[a], m[a*d+b]);
                acc = __dadd_rn(acc, __dmul_rn(term, p[size_t(j)*d+b]));
            }
        }
        row[j] = acc / sqrt(double(d));
        largest = fmax(largest, row[j]);
    }
    largest = block_reduce<true>(largest);
    double total = 0;
    for (int j = threadIdx.x; j < n; j += threads) {
        row[j] = exp(row[j] - largest);
        total += row[j];
    }
    total = block_reduce<false>(total);
    if (threadIdx.x == 0) denominators[blockIdx.x] = total;
    for (int b = threadIdx.x; b < d; b += threads) {
        double value = 0;
        for (int j = 0; j < n; ++j) value += row[j] * p[size_t(j)*d+b];
        pooled[b] = value;
    }
}

// For narrow features a warp can hold a query and the pooled vector in
// registers. Check the score bound before using exp(score) directly.
// Use an extra pass for a row maximum when needed. At more than 24
// features the tiled matrix path is faster than two dot products per key.
int direct_width(const double* p, int n, int d, double metric_norm2, double factor,
                 double limit, bool& shift) {
    if (!n || d > warp) return 0;
    double peak = 0;
    for (int i = 0; i < n; ++i) {
        double norm2 = 0;
        #pragma omp simd reduction(+:norm2)
        for (int k = 0; k < d; ++k) {
            double value = p[size_t(i)*d + k];
            norm2 += value * value;
        }
        peak = std::max(peak, norm2);
    }
    if (peak > fast_norm2_limit || peak * std::sqrt(peak) * factor > limit) return 0;
    shift = peak * std::sqrt(metric_norm2/d) > 300;
    if (shift && d > 24) return 0;
    if (d <= 2) return 2;
    if (d <= 4) return 4;
    return (d + 7) / 8 * 8;
}

// A warp reads adjacent particles at each feature, with zero padding only
// in the feature direction. The scratch space is linear in the input size.
__global__ void transpose_features(const double* p, double* columns, int n, int d, int width) {
    int row = blockDim.x * blockIdx.x + threadIdx.x;
    if (row >= n) return;
    for (int k = 0; k < width; ++k)
        columns[size_t(k)*n + row] = k < d ? p[size_t(row)*d + k] : 0.0;
}

template<int width>
__device__ double read_key(const double* columns, int n, int j, const double* query, double* key) {
    double even = 0, odd = 0;
    #pragma unroll
    for (int k = 0; k < width; k += 2) {
        key[k] = columns[size_t(k)*n + j];
        key[k+1] = columns[size_t(k+1)*n + j];
        even += query[k] * key[k];
        odd += query[k+1] * key[k+1];
    }
    return even + odd;
}

template<int width>
__global__ void direct_pool(const double* __restrict__ columns, const double* __restrict__ q,
                            double* sums, double* denominators, int n, int d, bool shift) {
    int row = (blockIdx.x * blockDim.x + threadIdx.x) / warp;
    if (row >= n) return;
    int lane = threadIdx.x % warp;
    double query[width], pooled[width] = {};
    #pragma unroll
    for (int k = 0; k < width; ++k)
        query[k] = k < d ? q[size_t(row)*d + k] : 0.0;

    // Wide score ranges need a maximum before exponentiation. The extra
    // pass over a small number of features avoids storing an entire row.
    double largest = 0;
    if (shift) {
        largest = -INFINITY;
        for (int j = lane; j < n; j += warp) {
            double key[width];
            largest = fmax(largest, read_key<width>(columns, n, j, query, key));
        }
        largest = warp_reduce<true>(largest);
    }
    double total = 0;
    for (int j = lane; j < n; j += warp) {
        double key[width];
        double score = read_key<width>(columns, n, j, query, key);
        double weight = exp(score - largest);
        total += weight;
        #pragma unroll
        for (int k = 0; k < width; ++k) pooled[k] += weight * key[k];
    }
    total = warp_reduce<false>(total);
    if (lane == 0) denominators[row] = total;
    #pragma unroll
    for (int k = 0; k < width; ++k) {
        double value = warp_reduce<false>(pooled[k]);
        if (lane == k && k < d) sums[size_t(row)*d + k] = value;
    }
}

// Work on 64 queries and 32 keys at a time. The 128 threads each
// compute four rows by four columns. The shared weights feed the
// feature sums directly, so only O(ND) intermediate storage is needed.
// Different blocks process disjoint stripes of keys for the same rows.
template<int width>
__global__ void grouped_pool(const double* __restrict__ columns, const double* __restrict__ q,
                             double* sums, double* denominators, int n) {
    __shared__ double query[width][65];
    __shared__ double keys[width][33];
    __shared__ double weights[32][68];
    int start = blockIdx.x * 64;
    int col = threadIdx.x % 8;
    int row = threadIdx.x / 8;
    for (int i = threadIdx.x; i < 64*width; i += 128)
        query[i%width][i/width] = q[size_t(start)*width + i];

    double pooled[4][width/8] = {};
    double total[4] = {};
    #pragma unroll 1
    for (int base = blockIdx.y*32; base < n; base += gridDim.y*32) {
        __syncthreads();
        #pragma unroll
        for (int i = threadIdx.x; i < width*32; i += 128)
            keys[i/32][i%32] = columns[size_t(i/32)*n + base + i%32];
        __syncthreads();

        double scores[4][4] = {};
        #pragma unroll
        for (int k = 0; k < width; ++k) {
            double points[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) points[j] = keys[k][col+8*j];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                double x = query[k][row+16*i];
                #pragma unroll
                for (int j = 0; j < 4; ++j) scores[i][j] += x * points[j];
            }
        }
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                double weight = exp(scores[i][j]);
                total[i] += weight;
                weights[col+8*j][row+16*i] = weight;
            }
        }
        __syncthreads();

        #pragma unroll
        for (int j = 0; j < 32; ++j) {
            double points[width/8];
            #pragma unroll
            for (int k = 0; k < width/8; ++k) points[k] = keys[col+8*k][j];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                double weight = weights[j][row+16*i];
                #pragma unroll
                for (int k = 0; k < width/8; ++k) pooled[i][k] += weight * points[k];
            }
        }
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int target = start + row + 16*i;
        #pragma unroll
        for (int offset = 4; offset; offset >>= 1)
            total[i] += __shfl_xor_sync(0xffffffff, total[i], offset, 8);
        if (col == 0) atomicAdd(denominators + target, total[i]);
        #pragma unroll
        for (int k = 0; k < width/8; ++k)
            atomicAdd(sums + size_t(target)*width + col + 8*k, pooled[i][k]);
    }
}

template<int width>
void pool_narrow(cudaStream_t stream, const double* columns, const double* query,
                 double* sums, double* energy, int n, int d, bool shift, bool grouped) {
    if constexpr (width >= 8) {
        if (grouped) {
            // Sums and denominators are contiguous. Combine 32 key stripes.
            check(cudaMemsetAsync(sums, 0, (size_t(n)*width+n)*sizeof(double), stream));
            grouped_pool<width><<<dim3(n/64, 32), 128, 0, stream>>>(columns, query, sums, energy, n);
            return;
        }
    }
    direct_pool<width><<<(n+3)/4, 4*warp, 0, stream>>>(columns, query, sums, energy, n, d, shift);
}

// Store adjacent particles next to each other. The fused product processes
// complete groups of 128 particles and eight features at a time.
__global__ void transpose_tile(const double* input, double* out, int n, int d) {
    __shared__ double tile[32][33];
    int row = blockIdx.y*32 + threadIdx.y;
    int col = blockIdx.x*32 + threadIdx.x;
    #pragma unroll
    for (int k = 0; k < 32; k += 8) {
        if (col < d) tile[threadIdx.y+k][threadIdx.x] = input[size_t(row+k)*d + col];
    }
    __syncthreads();
    row = blockIdx.y*32 + threadIdx.x;
    col = blockIdx.x*32 + threadIdx.y;
    #pragma unroll
    for (int k = 0; k < 32; k += 8) {
        if (col+k < d) out[size_t(col+k)*n + row] = tile[threadIdx.x][threadIdx.y+k];
    }
}

// Compute a 64 by 64 score tile. Each thread owns four rows and eight
// columns. Exponentiating before the store saves one full read and write
// of the score matrix. The row sums become the denominators in deposit().
__global__ void __launch_bounds__(128, 4)
weighted_product(const double* __restrict__ queries, const double* __restrict__ keys,
                 double* __restrict__ weights, double* __restrict__ totals,
                 int n, int d, int* overflow) {
    __shared__ double q[8][64], p[8][64];
    int lane = threadIdx.x % 64;
    int parity = threadIdx.x / 64;
    int row = threadIdx.x / 8, col = threadIdx.x % 8;
    int first_row = 64*blockIdx.y, first_col = 64*blockIdx.x;
    queries += first_row + lane;
    keys += first_col + lane;
    double scores[4][8] = {};
    double next_q[4], next_p[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int k = parity + 2*i;
        next_q[i] = queries[size_t(k)*n];
        next_p[i] = keys[size_t(k)*n];
    }
    #pragma unroll 1
    for (int base = 0; base < d; base += 8) {
        __syncthreads();
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int k = parity + 2*i;
            q[k][lane] = next_q[i];
            p[k][lane] = next_p[i];
        }
        __syncthreads();
        if (base + 8 < d) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                int k = base + 8 + parity + 2*i;
                next_q[i] = queries[size_t(k)*n];
                next_p[i] = keys[size_t(k)*n];
            }
        }
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            double lhs[4], rhs[8];
            #pragma unroll
            for (int i = 0; i < 4; ++i) lhs[i] = q[k][row + 16*i];
            #pragma unroll
            for (int j = 0; j < 8; ++j) rhs[j] = p[k][col + 8*j];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                #pragma unroll
                for (int j = 0; j < 8; ++j) scores[i][j] += lhs[i] * rhs[j];
            }
        }
    }

    // Retry with a max-shifted softmax if any score could make a raw
    // exponential unsafe.
    bool retry = false;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int target = first_row + row + 16*i;
        double sum = 0;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            double score = scores[i][j];
            bool safe = fabs(score) <= 300.0;
            retry |= !safe;
            double weight = exp(safe ? score : 0.0);
            sum += weight;
            weights[size_t(target)*n + first_col + col + 8*j] = weight;
        }
        #pragma unroll
        for (int offset = 4; offset; offset >>= 1)
            sum += __shfl_xor_sync(0xffffffff, sum, offset, 8);
        if (col == 0) atomicAdd(totals+target, sum);
    }
    if (__any_sync(0xffffffff, retry) && threadIdx.x % warp == 0) atomicExch(overflow, 1);
}

// Store unnormalized weights for GEMM. Normalize each pooled feature in deposit().
template<int items, int block = threads>
__global__ void __launch_bounds__(block) softmax(double* scores, double* denominators, int n) {
    double* row = scores + size_t(blockIdx.x) * n;
    double values[items];
    double largest = -INFINITY;
    #pragma unroll
    for (int i = 0; i < items; ++i) {
        int j = threadIdx.x + i * block;
        values[i] = j < n ? row[j] : -INFINITY;
        largest = fmax(largest, values[i]);
    }
    largest = block_reduce<true, block>(largest);
    double total = 0;
    #pragma unroll
    for (int i = 0; i < items; ++i) {
        int j = threadIdx.x + i * block;
        double weight = exp(values[i] - largest);
        total += weight;
        if (j < n) row[j] = weight;
    }
    total = block_reduce<false, block>(total);
    if (threadIdx.x == 0) denominators[blockIdx.x] = total;
}

// Read very long rows twice to bound the number of registers per thread.
template<int block>
__global__ void softmax_long(double* scores, double* denominators, int n) {
    double* row = scores + size_t(blockIdx.x) * n;
    double largest = -INFINITY;
    for (int j = threadIdx.x; j < n; j += block) largest = fmax(largest, row[j]);
    largest = block_reduce<true, block>(largest);
    double total = 0;
    for (int j = threadIdx.x; j < n; j += block) {
        double weight = exp(row[j] - largest);
        total += weight;
        row[j] = weight;
    }
    total = block_reduce<false, block>(total);
    if (threadIdx.x == 0) denominators[blockIdx.x] = total;
}

__global__ void deposit(const double* sums, const int64_t* coords, double* energy,
                        double* grid, int n, int d, int w) {
    int row = (blockIdx.x * blockDim.x + threadIdx.x) / warp;
    if (row >= n) return;
    int lane = threadIdx.x % warp;
    // Normalize before squaring to keep a finite energy in range.
    double inverse = 1.0 / energy[row];
    double norm = 0;
    for (int i = lane; i < d; i += warp) {
        double value = sums[size_t(row) * d + i] * inverse;
        norm += value * value;
    }
    norm = warp_reduce<false>(norm);
    if (lane == 0) {
        energy[row] = norm;
        if (grid) atomicAdd(grid + coords[2*row] * w + coords[2*row+1], norm);
    }
}

// Full precision for long trajectories, large initial fields and narrow grids.
__global__ void add_field(double* deposits, const double* input, int cells) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < cells) deposits[i] += input[i];
}

__global__ void step_double(const double* __restrict__ in, double* __restrict__ out,
                            int cells, int w, double dt) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= cells) return;
    int x = i % w;
    double center = in[i];
    double up = in[i < w ? i + cells - w : i-w];
    double down = in[i >= cells-w ? x : i+w];
    double left = in[x == 0 ? i + w-1 : i-1];
    double right = in[x == w-1 ? i - w+1 : i+1];
    double lap = up + down + left + right - 4.0 * center;
    double rhs = 0.2 * lap - 0.1 * tanh(center) + 0.05 * sin(center);
    out[i] = center + dt * rhs;
}

void evolve_double(cudaStream_t stream, const double* input, double* output,
                   double* grid, double* next, int h, int w, int steps, double dt) {
    int cells = h * w;
    check(cudaMemcpyAsync(next, input, cells * sizeof(double), cudaMemcpyHostToDevice, stream));
    add_field<<<(cells+threads-1)/threads, threads, 0, stream>>>(grid, next, cells);
    int blocks = (cells+threads-1)/threads;
    for (int t = 0; t < steps; ++t) {
        step_double<<<blocks, threads, 0, stream>>>(grid, next, cells, w, dt);
        std::swap(grid, next);
    }
    check(cudaMemcpyAsync(output, grid, cells * sizeof(double), cudaMemcpyDeviceToHost, stream));
}

// The first output row is offset by 'steps'. This lets us start as soon as the
// first band and both halos have arrived. Only the final bands wrap vertically.
__global__ void seed_band(const float* input, const double* deposits, double* temp,
                          int start, int length, int cells, bool use24) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= length) return;
    int j = start + i;
    if (j >= cells) j -= cells;
    if (use24) {
        const auto* bytes = reinterpret_cast<const unsigned char*>(input) + 3*j;
        int bits = bytes[0] | (bytes[1] << 8) | (bytes[2] << 16);
        int value = (bits ^ 0x800000) - 0x800000;
        temp[i] = double(value) / input_scale + deposits[j];
    } else {
        temp[i] = input[j] + deposits[j];
    }
}

// Drop six mantissa bits with rounding. Values below 2^-24 round to zero.
// An exponent outside the upper range requests a full precision replay.
__device__ void write_cell(unsigned char* output, int i, double value, int* overflow) {
    if (!overflow) {
        reinterpret_cast<float*>(output)[i] = float(value);
        return;
    }
    unsigned bits = __float_as_uint(float(value));
    int magnitude = int(bits & 0x7fffffffu);
    if (magnitude >= compact_limit) atomicExch(overflow, 1);
    int shifted = (magnitude - compact_bias + 32) >> 6;
    unsigned code = min(int(compact_mask), max(0, shifted));
    code |= (bits >> 8) & compact_sign;
    output[3*i] = code;
    output[3*i+1] = code >> 8;
    output[3*i+2] = code >> 16;
}

__device__ void write_cell(double* output, int i, double value, int*) {
    output[i] = value;
}

__device__ double update(double center, double neighbors, double dt) {
    double lap = neighbors - 4.0 * center;
    float x = float(center);
    double reaction;
    // Use tanh(x) = 2 / (1 + exp(-2x)) - 1. Large arguments need FP64
    // to keep the phase of sin(center) when a hot cell starts cooling.
    if (fabs(center) <= 4.0) {
        reaction = 0.1f - __fdividef(0.2f, 1.0f + __expf(-2.0f * x)) + 0.05f * __sinf(x);
    } else {
        reaction = 0.05 * sin(center) - 0.1 * tanh(center);
    }
    return center + dt * (0.2 * lap + reaction);
}

// Each thread handles one cell in each half of a 32 by 32 patch. The first
// update uses the global halo. Each further update consumes a cell on each
// edge. Alternating shared arrays keep the previous step intact for readers.
template<int rounds, class Result>
__global__ void step_band(const double* __restrict__ in, Result* __restrict__ out,
                          int rows, int w, double dt, bool circular, int* overflow) {
    constexpr int halo = rounds - 1;
    constexpr int side = 32 - 2*halo;
    int u = threadIdx.x, v = threadIdx.y;
    int x = int(blockIdx.x) * side + u - halo;
    int start = int(blockIdx.y) * side + v - halo;
    int col = x < 0 ? x+w : (x >= w ? x-w : x);
    double center[2];
    #pragma unroll
    for (int k = 0; k < 2; ++k) {
        int y = start + k*16;
        int row = min(y + rounds, rows + 2*rounds - 2);
        if (circular) row = y < 0 ? y+rows : (y >= rows ? y-rows : y);
        int i = row*w + col;
        double up = in[circular && row == 0 ? i + (rows-1)*w : i-w];
        double down = in[circular && row == rows-1 ? col : i+w];
        double neighbors = up + down + in[col == 0 ? i+w-1 : i-1]
                         + in[col == w-1 ? i-w+1 : i+1];
        center[k] = update(in[i], neighbors, dt);
    }

    if constexpr (rounds > 1) {
        __shared__ double tile[rounds == 2 ? 1 : 2][32][32];
        #pragma unroll
        for (int t = 1; t < rounds; ++t) {
            auto& previous = tile[(t-1)%2];
            previous[v][u] = center[0];
            previous[v+16][u] = center[1];
            __syncthreads();
            #pragma unroll
            for (int k = 0; k < 2; ++k) {
                int row = v + k*16;
                if (u >= t && u < 32-t && row >= t && row < 32-t) {
                    double neighbors = previous[row-1][u] + previous[row+1][u]
                                     + previous[row][u-1] + previous[row][u+1];
                    center[k] = update(center[k], neighbors, dt);
                }
            }
        }
    }

    if (u < halo || u >= 32-halo || x >= w) return;
    #pragma unroll
    for (int k = 0; k < 2; ++k) {
        int row = v + k*16;
        int y = start + k*16;
        if (row >= halo && row < 32-halo && y < rows)
            write_cell(out, y*w+x, center[k], overflow);
    }
}

template<int rounds, class Result>
void advance(cudaStream_t stream, const double* in, Result* out, int rows, int w, double dt,
             bool circular, int* overflow = nullptr) {
    constexpr int side = 32 - 2*(rounds-1);
    dim3 blocks((w+side-1)/side, (rows+side-1)/side);
    step_band<rounds><<<blocks, dim3(32, 16), 0, stream>>>(in, out, rows, w, dt, circular, overflow);
}

bool evolve_bands(Workspace& ws, const double* input, double* output, const double* deposits,
                  float* grid, double* scratch, int h, int w, int steps, double dt,
                  int bands, bool use24, bool pinned) {
    int cells = h * w;
    int bytes = use24 ? 3 : 4;
    auto* device_input = reinterpret_cast<unsigned char*>(grid);
    auto* device_output = reinterpret_cast<unsigned char*>(grid + cells);
    auto* overflow = use24 ? reinterpret_cast<int*>(grid + 2*cells) : nullptr;
    bool circular = bands == 1;
    int padding = circular ? 0 : steps;

    // Shorter first and last bands reduce idle time at the ends of a long run.
    int edges[max_bands+1] = {};
    int trim = bands >= 5 && steps >= 64 ? 1 : 0;
    for (int k = 1; k < bands; ++k)
        edges[k] = int(int64_t(2*k-trim)*h / (2*(bands-trim)));
    edges[bands] = h;

    // Estimate bandwidth from real downloads. With a fast link, DMA the
    // final doubles directly into the caller's page-locked output array.
    int direct_bands = 0;
    if (pinned && ws.download_rate >= 8.0) direct_bands = bands;
    else if (pinned && ws.download_rate >= 4.0) direct_bands = bands / 3;
    int first_direct = bands - direct_bands;
    int sample = 0;
    int uploaded = 0;
    for (int band = 0; band < bands; ++band) {
        int row = edges[band];
        int rows = edges[band+1] - row;
        int finish = std::min(h, row + rows + 2*padding) * w;
        int count = finish - uploaded;
        if (count > 0) {
            if (!pack_grid(input+uploaded, ws.staging+bytes*uploaded, count, use24)) {
                // Drain transfers before the full-precision retry reuses the buffers.
                check(cudaStreamSynchronize(ws.download));
                check(cudaStreamSynchronize(ws.upload));
                return false;
            }
            check(cudaMemcpyAsync(device_input + bytes*uploaded, ws.staging + bytes*uploaded,
                                  count*bytes, cudaMemcpyHostToDevice, ws.upload));
            check(cudaEventRecord(ws.uploaded, ws.upload));
            check(cudaStreamWaitEvent(ws.compute, ws.uploaded));
            uploaded = finish;
        }

        // With t updates left, earlier bands have written rows [0, row+2*t).
        // Each four-step tile leaves eight boundary rows for the next band.
        // Successive writes end eight rows earlier, preserving those rows in
        // the alternating workspaces. Only the first band needs a full halo.
        int start = band == 0 ? 0 : row + 2*padding;
        int length = (row + rows + 2*padding - start)*w;
        double* current = scratch;
        double* next = scratch + (h + 2*padding)*w;
        seed_band<<<(length+threads-1)/threads, threads, 0, ws.compute>>>(
            grid, deposits, current + start*w, start*w, length, cells, use24);
        int left = steps;
        while (left > 4) {
            left -= 4;
            int offset = band == 0 ? 0 : (row + 2*left)*w;
            int active = band == 0 && !circular ? rows + 2*left : rows;
            advance<4>(ws.compute, current+offset, next+offset, active, w, dt, circular);
            std::swap(current, next);
        }
        current += row*w;
        auto finish_band = [&](auto* result) {
            switch (left) {
                case 1: advance<1>(ws.compute, current, result, rows, w, dt, circular, overflow); break;
                case 2: advance<2>(ws.compute, current, result, rows, w, dt, circular, overflow); break;
                case 3: advance<3>(ws.compute, current, result, rows, w, dt, circular, overflow); break;
                case 4: advance<4>(ws.compute, current, result, rows, w, dt, circular, overflow); break;
            }
        };
        auto* packed = device_output + bytes*row*w;
        double* full = next + row*w;
        bool direct = band >= first_direct;
        if (direct) finish_band(full);
        else finish_band(packed);

        check(cudaEventRecord(ws.finished[band], ws.compute));
        check(cudaStreamWaitEvent(ws.download, ws.finished[band]));
        int count_out = rows*w;
        if (direct) {
            int dest = ((row+padding)*w) % cells;
            int first = std::min(count_out, cells-dest);
            check(cudaMemcpyAsync(output+dest, full, first*sizeof(double),
                                  cudaMemcpyDeviceToHost, ws.download));
            if (first < count_out)
                check(cudaMemcpyAsync(output, full+first, (count_out-first)*sizeof(double),
                                      cudaMemcpyDeviceToHost, ws.download));
        } else {
            int size = bytes*count_out;
            bool measure = !sample && ws.download_rate < 8.0 && size >= (384 << 10);
            if (measure) check(cudaEventRecord(ws.begin_copy, ws.download));
            check(cudaMemcpyAsync(ws.staging + bytes*row*w, packed, size,
                                  cudaMemcpyDeviceToHost, ws.download));
            if (measure) {
                check(cudaEventRecord(ws.end_copy, ws.download));
                sample = size;
            }
        }
        if (use24 && band == bands-1) {
            check(cudaMemcpyAsync(ws.staging + size_t(bytes)*cells, overflow, sizeof(int),
                                  cudaMemcpyDeviceToHost, ws.download));
        }
        check(cudaEventRecord(ws.finished[band], ws.download));
    }

    for (int band = 0; band < first_direct; ++band) {
        check(cudaEventSynchronize(ws.finished[band]));
        int start = edges[band] * w;
        int count = edges[band+1] * w - start;
        int dest = (start + padding*w) % cells;
        int first = std::min(count, cells-dest);
        expand_grid(ws.staging + bytes*start, output+dest, first, use24);
        if (first < count)
            expand_grid(ws.staging + bytes*(start+first), output, count-first, use24);
    }
    if (direct_bands) check(cudaStreamSynchronize(ws.download));
    if (sample) {
        float elapsed = 0;
        check(cudaEventElapsedTime(&elapsed, ws.begin_copy, ws.end_copy));
        if (elapsed > 0)
            ws.download_rate = std::max(ws.download_rate, sample / (elapsed * 1.e6));
    }
    if (use24) {
        int flag;
        std::memcpy(&flag, ws.staging + size_t(bytes)*cells, sizeof(int));
        if (flag) return false;
    }
    return true;
}

bool run(Workspace& ws, const double* host_p, const double* host_m, const double* host_grid,
         const int64_t* host_coords, double* out, double* host_energy,
         int n, int d, int h, int w, int steps, double dt, bool pinned, bool allow_fast_path) {
    size_t features = size_t(n) * d;
    size_t metric = size_t(d) * d;
    size_t cells = size_t(h) * w;
    bool diffuse = steps > 0 && dt != 0.0;
    // Keep a full precision path for thin grids, long trajectories, and
    // steps outside the range used for the compact reaction calculation.
    bool compact = allow_fast_path && diffuse && steps <= 512 && dt > 0.0 && dt <= 0.25 &&
                   h >= 32 && w >= 32 && cells >= 65536;
    int bands = std::clamp(int((cells + 65535) / 65536), 2, max_bands);
    if (steps > h/5) bands = 1;
    // Four updates give 26 output rows per block. CUDA limits grid.y to 65535.
    if (compact && (h + 2*steps > 26 * 65535 || cells > INT32_MAX/4)) compact = false;
    size_t band_size = compact ? size_t(h + (bands == 1 ? 0 : 2*steps)) * w : 0;
    bool use24 = compact && cells >= (1 << 17);

    DepositBudget budget = deposit_budget(host_coords, host_grid, n, h, w, compact, diffuse);
    double metric_norm2 = 0;
    #pragma omp simd reduction(+:metric_norm2)
    for (size_t i = 0; i < metric; ++i) metric_norm2 += host_m[i] * host_m[i];
    // For maximum particle norm R the absolute terms of a score sum to
    // at most R^2 ||M||_F / sqrt(d). Allow d^2 roundings and R for pooling.
    double factor = DBL_EPSILON * (double(d)*d + 4) * std::sqrt(metric_norm2 / d);

    // Reuse the larger of the tiled attention storage and both field buffers.
    // Limit the score tile to about 512 MiB even for large particle sets.
    int tile_rows = (64 << 20) / std::max(1, n);
    int rows = std::min(n, std::max(1, tile_rows / 128 * 128));
    bool shift = false;
    int width = direct_width(host_p, n, d, metric_norm2, factor, budget.absolute, shift);
    bool grouped = width >= 8 && width == d && !shift && n >= 4096 && n%64 == 0;
    // Grouped pooling competes with the fused product at 32 features.
    bool fused = allow_fast_path && !grouped && d >= warp && n >= 2048 && n%128 == 0 &&
                 d%8 == 0 && rows%128 == 0 && n <= 32*65535 && metric_norm2 <= double(d)*d;
    if (fused) width = 0;
    size_t attention = width ? size_t(width)*n : size_t(rows)*n + 1;
    if (fused) attention += features + 15;
    size_t scratch = std::max(attention, 2*band_size);
    // Pad the overflow flag to keep the score matrix aligned.
    size_t fields = diffuse ? 2*cells : 0;
    if (compact || fused) fields += 128 / sizeof(double);
    ws.reserve(3*features + metric + 3*n + fields + scratch,
               compact ? (use24 ? cells*3 + sizeof(int) : cells*4) : 0);
    double* p = ws.data;
    double* m = p + features;
    double* q = m + metric;
    double* sums = q + features;
    double* energy = sums + features;
    auto* coords = reinterpret_cast<int64_t*>(energy + n);
    double* grid = reinterpret_cast<double*>(coords + 2*n);
    double* next = grid + (diffuse ? cells : 0);
    double* scores = grid + fields;
    cudaStream_t stream = ws.compute;
    // Split large uploads in roughly a 3:2 ratio, aligned to GEMM tiles.
    int leading = !width && n >= 512 ? (n/128 * 3/5)*128 : 0;
    int first_upload = leading ? leading : n;
    size_t first_size = size_t(first_upload) * d;
    check(cudaMemcpyAsync(p, host_p, first_size * sizeof(double), cudaMemcpyHostToDevice, stream));
    check(cudaMemcpyAsync(m, host_m, metric * sizeof(double), cudaMemcpyHostToDevice, stream));
    if (diffuse) {
        check(cudaMemcpyAsync(coords, host_coords, 2*n*sizeof(int64_t), cudaMemcpyHostToDevice, stream));
        check(cudaMemsetAsync(grid, 0, cells * sizeof(double), ws.upload));
        check(cudaEventRecord(ws.uploaded, ws.upload));
    }

    // Use the column-major cuBLAS view of row-major P and M to form Q = P M / sqrt(d).
    const double scale = 1.0 / std::sqrt(double(d));
    const double one = 1.0, zero = 0.0;
    int particle_blocks = (n + threads/warp - 1) / (threads/warp);
    int* range_error = nullptr;
    if (compact || fused) {
        range_error = reinterpret_cast<int*>(grid + (diffuse ? 2*cells : 0));
        check(cudaMemsetAsync(range_error, 0, sizeof(int), stream));
    }
    double* pt = fused ? scores + size_t(rows)*n + 16 : nullptr;
    if (fused) check(cudaMemsetAsync(energy, 0, n*sizeof(double), stream));
    auto project = [&](int offset, int count) {
        const double* part = p + size_t(offset)*d;
        if (fused) {
            // Project straight into feature-major Q, with adjacent particles
            // contiguous. Only the keys need a separate transpose.
            check(cublasDgemm(ws.blas, CUBLAS_OP_T, CUBLAS_OP_T, count, d, d,
                              &scale, part, d, m, d, &zero, q+offset, n));
            dim3 blocks((d+31)/32, count/32);
            transpose_tile<<<blocks, dim3(32, 8), 0, stream>>>(part, pt+offset, n, d);
        } else {
            check(cublasDgemm(ws.blas, CUBLAS_OP_N, CUBLAS_OP_N, d, count, d,
                              &scale, m, d, part, d, &zero, q+size_t(offset)*d, d));
        }
    };
    if (n > 0) project(0, first_upload);
    if (width) {
        transpose_features<<<(n+threads-1)/threads, threads, 0, stream>>>(p, scores, n, d, width);
        switch (width) {
            case 2: pool_narrow<2>(stream, scores, q, sums, energy, n, d, shift, grouped); break;
            case 4: pool_narrow<4>(stream, scores, q, sums, energy, n, d, shift, grouped); break;
            case 8: pool_narrow<8>(stream, scores, q, sums, energy, n, d, shift, grouped); break;
            case 16: pool_narrow<16>(stream, scores, q, sums, energy, n, d, shift, grouped); break;
            case 24: pool_narrow<24>(stream, scores, q, sums, energy, n, d, shift, grouped); break;
            case 32: pool_narrow<32>(stream, scores, q, sums, energy, n, d, shift, grouped); break;
        }
    } else if (n > 0) {
        auto* largest_norm2 = reinterpret_cast<unsigned long long*>(scores + size_t(rows)*n);
        check(cudaMemsetAsync(largest_norm2, 0, sizeof(*largest_norm2), stream));
        auto score = [&](int key, int keys, int query, int queries, double* dest) {
            if (fused) {
                dim3 blocks(keys/64, queries/64);
                weighted_product<<<blocks, 128, 0, stream>>>(
                    q+query, pt+key, dest, energy+query, n, d, range_error);
                return;
            }
            check(cublasDgemm(ws.blas, CUBLAS_OP_T, CUBLAS_OP_N, keys, queries, d,
                              &one, p+size_t(key)*d, d, q+size_t(query)*d, d, &zero, dest, n));
        };
        if (leading) {
            // Form the top left rectangle while the remaining particles are in transit.
            score(0, leading, 0, std::min(rows, leading), scores);
            check(cudaMemcpyAsync(p+first_size, host_p+first_size, (features-first_size)*sizeof(double),
                                  cudaMemcpyHostToDevice, ws.upload));
            check(cudaEventRecord(ws.uploaded, ws.upload));
            check(cudaStreamWaitEvent(stream, ws.uploaded));
            project(leading, n-leading);
        }
        check_scale<<<particle_blocks, threads, 0, stream>>>(
            p, n, d, factor, budget.absolute, largest_norm2, range_error);
        for (int base = 0; base < n; base += rows) {
            int count = std::min(rows, n - base);
            size_t first = size_t(base) * d;
            int partial_rows = base == 0 ? std::min(count, leading) : 0;
            if (partial_rows)
                score(leading, n-leading, base, partial_rows, scores+leading);
            if (partial_rows < count)
                score(0, n, base+partial_rows, count-partial_rows, scores+size_t(partial_rows)*n);
            if (!fused) {
                double* totals = energy + base;
                if (n <= 4*threads)
                    softmax<4><<<count, threads, 0, stream>>>(scores, totals, n);
                else if (n <= 8*512)
                    softmax<8, 512><<<count, 512, 0, stream>>>(scores, totals, n);
                else if (n <= 16*512)
                    softmax<16, 512><<<count, 512, 0, stream>>>(scores, totals, n);
                else if (n <= 16*1024)
                    softmax<16, 1024><<<count, 1024, 0, stream>>>(scores, totals, n);
                else if (n <= 24*1024)
                    softmax<24, 1024><<<count, 1024, 0, stream>>>(scores, totals, n);
                else
                    softmax_long<1024><<<count, 1024, 0, stream>>>(scores, totals, n);
            }
            check(cublasDgemm(ws.blas, CUBLAS_OP_N, CUBLAS_OP_N, d, count, n,
                              &one, p, d, scores, n, &zero, sums+first, d));
            refine_pool<<<count, threads, 0, stream>>>(
                largest_norm2, scores, sums+first, energy+base, p+first, p, m, n, d,
                metric_norm2, factor, budget);
        }
    }

    if (diffuse) check(cudaStreamWaitEvent(stream, ws.uploaded));
    if (n > 0) {
        deposit<<<particle_blocks, threads, 0, stream>>>(
            sums, coords, energy, diffuse ? grid : nullptr, n, d, w);
    }
    if (!diffuse) {
        std::memcpy(out, host_grid, cells * sizeof(double));
    } else if (!compact) {
        evolve_double(stream, host_grid, out, grid, next, h, w, steps, dt);
    } else if (!evolve_bands(ws, host_grid, out, grid, reinterpret_cast<float*>(next),
                             scores, h, w, steps, dt, bands, use24, pinned)) {
        // Large fields and unsafe unshifted scores require a full-precision retry.
        check(cudaStreamSynchronize(stream));
        return false;
    }
    check(cudaGetLastError());
    check(cudaMemcpyAsync(host_energy, energy, n * sizeof(double), cudaMemcpyDeviceToHost, stream));
    int retry = 0;
    // The 24-bit grid path checks this flag after downloading its last band.
    if (range_error && !use24)
        check(cudaMemcpyAsync(&retry, range_error, sizeof(int), cudaMemcpyDeviceToHost, stream));
    check(cudaStreamSynchronize(stream));
    if (retry) return false;
    if (!diffuse) {
        for (int i = 0; i < n; ++i)
            out[host_coords[2*i] * w + host_coords[2*i+1]] += host_energy[i];
    }
    return true;
}

}  // namespace

// Bound pinned allocations even when the caller retains earlier grids.
// The allocation is released when the last view and the pool let go.
static std::atomic<size_t> pinned_bytes{0};

extern "C" void* allocate_output(size_t bytes) {
    constexpr size_t limit = 256u << 20;
    if (pinned_bytes.fetch_add(bytes) + bytes > limit) {
        pinned_bytes -= bytes;
        return nullptr;
    }
    void* buffer = nullptr;
    if (cudaMallocHost(&buffer, bytes) != cudaSuccess) {
        cudaGetLastError();
        pinned_bytes -= bytes;
        return nullptr;
    }
    return buffer;
}

extern "C" void release_output(void* buffer, size_t bytes) {
    cudaFreeHost(buffer);
    pinned_bytes -= bytes;
}

extern "C" const char* solve_flow(const double* p, const double* m, const double* grid,
                                 const int64_t* coords, double* out, double* energy,
                                 int n, int d, int h, int w, int steps, double dt, int pinned) {
    thread_local std::unique_ptr<Workspace> ws;
    try {
        if (!ws) {
            ws = std::make_unique<Workspace>();
            ws->initialize();
        }
        auto attempt = [&](bool allow_fast_path) {
            return run(*ws, p, m, grid, coords, out, energy, n, d, h, w, steps, dt, pinned, allow_fast_path);
        };
        if (!attempt(true)) attempt(false);
        return nullptr;
    } catch (const std::exception& ex) {
        cudaDeviceSynchronize();
        ws.reset();
        thread_local std::string message;
        message = ex.what();
        return message.c_str();
    }
}
