#include "transfer.h"

#include <algorithm>
#include <atomic>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <exception>
#include <omp.h>
#include <memory>
#include <stdexcept>
#include <string>
#include <tuple>

#if defined(__linux__)
#include <linux/mempolicy.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif
#include <type_traits>

#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>

namespace {

void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

void check(cublasStatus_t status) {
    if (status != CUBLAS_STATUS_SUCCESS) throw std::runtime_error(cublasGetStatusString(status));
}

constexpr int max_bands = 10;

// Capture only the interior diffusion kernels. Copies, initial deposits and
// the final output depend on the caller's current buffers.
struct PatchGraph {
    using Key = std::tuple<double*, double*, int, int, int, int, double, bool>;
    Key key{};
    cudaGraphExec_t executable = nullptr;

    void clear() {
        if (executable) cudaGraphExecDestroy(executable);
        executable = nullptr;
    }
    ~PatchGraph() { clear(); }
};

// The host reads the original grid and DMA writes the output grid.
// On two-node hosts, put just the staging traffic on the other memory
// controller when the caller uses the default policy. The policy covers
// only this private mapping and ends when the workspace releases it.
struct Staging {
    unsigned char* address = nullptr;
    size_t bytes = 0;
    bool registered = false;

    bool try_alternate(size_t size) {
#if defined(__linux__) && defined(SYS_get_mempolicy) && defined(SYS_mbind) && defined(SYS_getcpu)
        if (size < (1u << 20)) return false;
        int policy = -1;
        unsigned node = 0;
        unsigned long allowed = 0;
        constexpr unsigned bits = sizeof(allowed) * 8;
        if (syscall(SYS_get_mempolicy, &policy, nullptr, 0, nullptr, 0) || policy != MPOL_DEFAULT ||
            syscall(SYS_get_mempolicy, nullptr, &allowed, bits, nullptr, MPOL_F_MEMS_ALLOWED) ||
            syscall(SYS_getcpu, nullptr, &node, nullptr) || node >= bits)
            return false;
        unsigned long current = 1ul << node;
        unsigned long other = allowed & ~current;
        if (!(allowed & current) || !other || (other & (other-1))) return false;

        void* base = mmap(nullptr, size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (base == MAP_FAILED) return false;
        if (syscall(SYS_mbind, base, size, MPOL_PREFERRED, &other, bits, 0) == 0) {
            madvise(base, size, MADV_HUGEPAGE);
            std::memset(base, 0, size);
            if (cudaHostRegister(base, size, cudaHostRegisterDefault) == cudaSuccess) {
                address = static_cast<unsigned char*>(base);
                bytes = size;
                registered = true;
                return true;
            }
            cudaGetLastError();
        }
        munmap(base, size);
#endif
        return false;
    }

    cudaError_t clear() {
        if (!address) return cudaSuccess;
        cudaError_t result;
#if defined(__linux__)
        if (registered) {
            result = cudaHostUnregister(address);
            if (result == cudaSuccess) munmap(address, bytes);
        } else
#endif
        {
            result = cudaFreeHost(address);
        }
        if (result == cudaSuccess) {
            bytes = 0;
            address = nullptr;
            registered = false;
        }
        return result;
    }

    void reserve(size_t size) {
        if (size <= bytes) return;
        check(clear());
        if (try_alternate(size)) return;
        check(cudaMallocHost(&address, size));
        bytes = size;
    }
    ~Staging() { clear(); }
};

// Reuse storage and CUDA handles within one calling thread. Every invocation
// uploads fresh inputs and writes into new NumPy arrays.
struct Workspace {
    cudaStream_t compute = nullptr;
    cudaStream_t upload = nullptr;
    cudaStream_t download = nullptr;
    cudaEvent_t uploaded = nullptr;
    static constexpr int upload_slots = 4;
    cudaEvent_t copied[upload_slots] = {};
    cudaEvent_t begin_copy = nullptr;
    cudaEvent_t end_copy = nullptr;
    // A small ring covers alternating grid sizes without unbounded growth.
    static constexpr int graph_capacity = 3 * max_bands;
    PatchGraph graphs[graph_capacity];
    int next_graph = 0;
    double download_rate = 0;  // GB/s
    cudaEvent_t finished[max_bands] = {};
    cublasHandle_t blas = nullptr;
    double* data = nullptr;
    size_t capacity = 0;
    Staging staging;

    void initialize() {
        check(cudaStreamCreateWithFlags(&compute, cudaStreamNonBlocking));
        check(cudaStreamCreateWithFlags(&upload, cudaStreamNonBlocking));
        check(cudaStreamCreateWithFlags(&download, cudaStreamNonBlocking));
        check(cudaEventCreateWithFlags(&uploaded, cudaEventDisableTiming));
        for (auto& event : copied) check(cudaEventCreateWithFlags(&event, cudaEventDisableTiming));
        check(cudaEventCreate(&begin_copy));
        check(cudaEventCreate(&end_copy));
        for (auto& event : finished) check(cudaEventCreateWithFlags(&event, cudaEventDisableTiming));
        check(cublasCreate(&blas));
        check(cublasSetStream(blas, compute));
    }

    void reserve(size_t elements, size_t staging_bytes) {
        if (elements > capacity) {
            for (auto& graph : graphs) graph.clear();
            check(cudaFree(data));
            data = nullptr;
            capacity = 0;
            check(cudaMalloc(&data, elements * sizeof(double)));
            capacity = elements;
        }
        staging.reserve(staging_bytes);
    }

    ~Workspace() {
        if (data) cudaFree(data);
        if (blas) cublasDestroy(blas);
        for (auto event : finished) if (event) cudaEventDestroy(event);
        if (end_copy) cudaEventDestroy(end_copy);
        if (begin_copy) cudaEventDestroy(begin_copy);
        for (auto event : copied) if (event) cudaEventDestroy(event);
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
constexpr double deposit_limit = 2.5e-7;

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
    return {deposit_limit / std::sqrt(std::max(1, n) * magnitude), deposit_limit / magnitude};
}

__global__ void check_scale(const double* p, int n, int d, double factor,
                            double limit, unsigned long long* largest_norm2, int* range_error, double* key_norms) {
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
    key_norms[row] = norm2;
    if (range_error && norm2 > fast_norm2_limit) atomicExch(range_error, 1);
    // Nonnegative doubles have the same ordering as their unsigned bit patterns.
    double bound = norm2 * sqrt(norm2) * factor;
    if (bound > limit)
        atomicMax(largest_norm2, static_cast<unsigned long long>(__double_as_longlong(norm2)));
}

// Check the actual pooled norm before spending time on sensitive rows.
// The weights have a common scale within each row.
__global__ void refine_pool(const unsigned long long* largest_norm2, double* weights,
                            double* sums, double* denominators, const double* queries,
                            const double* p, const double* m, int n, int d,
                            double metric_norm2, double factor, DepositBudget budget,
                            const double* key_norms, int base) {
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
    double moment = 0.;
    for (int j = threadIdx.x; j < n; j += threads) {
        contenders += row[j] >= cutoff;
        moment += row[j] * key_norms[j];
    }
    __syncthreads();
    if (block_reduce<false>(contenders) < 2) return;
    __syncthreads();
    double mean_norm2 = block_reduce<false>(moment) * inverse;
    double query_norm2 = key_norms[base + blockIdx.x];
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
    // If |logit_error[j]| <= slope * ||p[j]||, the mass-weighted
    // change in the numerator scales with E[||p[j]||^2]. When even the
    // largest perturbation is below .05, account for normalization,
    // amplification and pooling roundoff before skipping the scalar retry.
    if (n <= 65536 && d <= 128 && max_norm2 <= fast_norm2_limit && mean_norm2 >= 0.) {
        double slope = DBL_EPSILON *
            (d * sqrt(2*prefix_norm2) + (d+4)*sqrt(query_norm2*metric_norm2/d));
        double margin = 4.*slope*mean_norm2 + (8.*n*DBL_EPSILON + 2.e-11)*sqrt(mean_norm2);
        if (slope*sqrt(max_norm2) < .05 && margin <= limit) return;
    }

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

// Check the score bound before using exp(score) directly. A large
// range needs a row maximum as well. For that extra pass, use the
// matrix path above 24 features. Otherwise the grouped kernel can
// handle up to 32 features without transposing the keys.
int direct_width(const double* p, int n, int d, double metric_norm2, double factor,
                 double limit, bool& shift, bool& grouped) {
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
    if (peak > fast_norm2_limit) return 0;
    shift = peak * std::sqrt(metric_norm2/d) > 300;
    if (shift && d > 24) return 0;
    bool tiled = !shift && n >= 4096 && d > 4;
    double error = peak*factor + (tiled ? 4.e-12 : 0.0);
    if (std::sqrt(peak)*error > limit) return 0;
    grouped = tiled;
    if (tiled) return (d + 3) / 4 * 4;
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

// Callers ensure |score| <= 300. Reduce to [-log(2)/2, log(2)/2]
// and evaluate a degree-eight Chebyshev interpolant.
// On this interval the relative interpolation error is below 2e-12.
// The narrow path also budgets for rounding and weight normalization.
__device__ __forceinline__ double bounded_exp(double score) {
    // Adding 1.5 * 2^52 rounds to an integer in the low word of the
    // double. The same rounded integer is needed as both int and double.
    constexpr double bias = 0x1.8p52;
    double rounded = fma(score, 1.4426950408889634074, bias);
    double exponent = rounded - bias;
    double x = fma(-exponent, 0.69314718055994530942, score);
    x = fma(-exponent, 2.3190468138462995584e-17, x);
    double scale = __hiloint2double((1023 + __double2loint(rounded)) << 20, 0);
    double y = 0.000024875772404610983;
    y = y*x + 0.00019915865162052626;
    y = y*x + 0.0013888822560623063;
    y = y*x + 0.008333266101337961;
    y = y*x + 0.04166666688482424;
    y = y*x + 0.16666666891028126;
    y = y*x + 0.49999999999811107;
    y = y*x + 0.999999999979787;
    y = y*x + 0.9999999999999996;
    return scale * y;
}

// 128 lanes supply one table entry apiece. On the reduced interval
// [-a, a], absorb the fourth-degree term using its cubic minimax fit.
// The full input range [-300, 300] is checked in direct_width.
__device__ __forceinline__ double small_exp(double score, const double* powers) {
    constexpr double bias = 0x1.8p52;
    constexpr double step = 0.69314718055994530942 / 128;
    constexpr double a = step / 2;
    double rounded = fma(score, 128.0 * 1.4426950408889634074, bias);
    int whole = __double2loint(rounded);
    double digit = powers[whole & 127];
    int high = __double2hiint(digit) + (whole >> 7) * 1048576;
    double factor = __hiloint2double(high, __double2loint(digit));
    double x = fma(bias - rounded, step, score);
    double y = (1.0/6.0)*x + (0.5 + a*a/24);
    y = y*x + 1.0;
    y = y*x + (1.0 - (a*a)*(a*a)/192);
    return factor*y;
}

// Each thread owns one query. The block reads 32 keys once and shares
// them among 128 queries for both the scores and the weighted sums.
// Each y block accumulates disjoint stripes of the same row.
template<int width, bool full>
__global__ void __launch_bounds__(128)
grouped_pool(const double* __restrict__ p, const double* __restrict__ q,
             double* sums, double* denominators, int n, int d) {
    constexpr int workers = 128;
    constexpr int stripe = 32;
    __shared__ __align__(16) double keys[stripe][width];
    __shared__ double powers[workers];
    int lane = threadIdx.x;
    int row = blockIdx.x * workers + lane;
    powers[lane] = exp2(double(lane) / workers);
    double query[width], pooled[width] = {};
    if constexpr (full) {
        #pragma unroll
        for (int f = 0; f < width; f += 2) {
            auto pair = *reinterpret_cast<const double2*>(q + size_t(row)*width + f);
            query[f] = pair.x;
            query[f+1] = pair.y;
        }
    } else {
        #pragma unroll
        for (int f = 0; f < width; ++f)
            query[f] = row < n && f < d ? q[size_t(row)*d + f] : 0.0;
    }

    double total = 0.0;
    #pragma unroll 1
    for (int base = blockIdx.y*stripe; base < n; base += gridDim.y*stripe) {
        if constexpr (full) {
            #pragma unroll
            for (int i = lane; i < stripe*width/2; i += workers) {
                int k = i / (width/2);
                int f = i % (width/2) * 2;
                *reinterpret_cast<double2*>(&keys[k][f]) =
                    *reinterpret_cast<const double2*>(p + size_t(base+k)*width + f);
            }
        } else {
            #pragma unroll
            for (int i = lane; i < stripe*width; i += workers) {
                int k = i / width;
                int f = i % width;
                keys[k][f] = base+k < n && f < d ? p[size_t(base+k)*d + f] : 0.0;
            }
        }
        __syncthreads();
        #pragma unroll 1
        for (int j = 0; j < stripe; j += 4) {
            double score[4] = {};
            #pragma unroll
            for (int f = 0; f < width; ++f) {
                #pragma unroll
                for (int k = 0; k < 4; ++k) score[k] += query[f] * keys[j+k][f];
            }
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                double weight = small_exp(score[k], powers);
                if (!full && base+j+k >= n) weight = 0.0;
                total += weight;
                #pragma unroll
                for (int f = 0; f < width; ++f) pooled[f] += weight * keys[j+k][f];
            }
        }
        __syncthreads();
    }
    // Spare query threads still participate in both barriers.
    if (!full && row >= n) return;
    atomicAdd(denominators + row, total);
    #pragma unroll
    for (int f = 0; f < width; ++f)
        if (full || f < d) atomicAdd(sums + size_t(row)*(full ? width : d) + f, pooled[f]);
}

template<int width>
void pool_narrow(cudaStream_t stream, const double* keys, const double* query,
                 double* sums, double* energy, int n, int d, bool shift, bool grouped) {
    if constexpr (width >= 8) {
        if (grouped) {
            // Wider rows cost more atomic additions per partition.
            int parts = width <= 12 ? 48 : (width > 24 ? 16 : 32);
            dim3 blocks((n+127)/128, parts);
            check(cudaMemsetAsync(sums, 0, (size_t(n)*d+n)*sizeof(double), stream));
            if (d == width && n%128 == 0)
                grouped_pool<width, true><<<blocks, 128, 0, stream>>>(keys, query, sums, energy, n, d);
            else
                grouped_pool<width, false><<<blocks, 128, 0, stream>>>(keys, query, sums, energy, n, d);
            return;
        }
    }
    direct_pool<width><<<(n+3)/4, 4*warp, 0, stream>>>(keys, query, sums, energy, n, d, shift);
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

// Aggregates for estimating the effect of packing on each pooled row.
// The two nonnegative maxima use integer atomics on their FP64 bits.
struct TensorState {
    unsigned long long norm2;
    unsigned long long residual;
    unsigned repair_count;
};

struct QueryError {
    double norm;
    double residual;
};

struct TensorChecks {
    TensorState* state;
    QueryError* queries;
    double* squares;
    double precision_factor;
    int* repair_rows;
    unsigned repair_limit;
    const double* partials;
    int panel;
    int stride;
    int partitions;
};

// Approximate x by scale * (a + b/1024 + c), with integer a and b
// and an FP16 residual c. The packing also records the actual error.
// A warp scales one particle, then the block transposes 16 particles so
// a warp in tensor_weights can load consecutive rows together.
template<bool projected>
__global__ void pack_tensor_rows(const double* matrix, uint2* digits, double* scales,
                                 int offset, int n, int d, TensorChecks bounds, int* retry) {
    constexpr int rows = 16;
    int lane = threadIdx.x % warp;
    int group = threadIdx.x / warp;
    int first = offset + blockIdx.x * rows;
    int row = first + group;
    __shared__ uint2 tile[3][rows][33];
    double values[4] = {};
    if (d%4) {
        #pragma unroll
        // Odd strides can also misalign double2 loads in complete fragments.
        for (int i = 0; i < 4; ++i)
            if (4*lane+i < d) values[i] = matrix[size_t(row)*d + 4*lane+i];
    } else if (4*lane < d) {
        auto* in = reinterpret_cast<const double2*>(matrix + size_t(row)*d + 4*lane);
        double2 a = in[0], b = in[1];
        values[0] = a.x;
        values[1] = a.y;
        values[2] = b.x;
        values[3] = b.y;
    }
    double peak = 0.0, norm2 = 0.0;
    #pragma unroll
    for (double x : values) {
        peak = fmax(peak, fabs(x));
        norm2 += x * x;
    }
    peak = warp_reduce<true>(peak);
    norm2 = warp_reduce<false>(norm2);
    // Reject concentrated or large vectors. Near ties between opposing
    // directions can magnify a small score error in the pooled vector.
    bool safe = peak <= (projected ? 4.0 : 6.0) && norm2 <= (projected ? 112.0 : 256.0)
                && peak*peak <= 0.5*norm2;
    // The rounded leading vector has norm at most 4090 + sqrt(128)/2
    // and no component above 2047. Check the second vector in units
    // of 1/1024. Its integer norm must also be at most 4096, so each
    // leading or mixed dot has absolute sum at most 4096^2 = 2^24.
    double scale = safe && peak > 1.e-100 ? fmax(sqrt(norm2)/4090., peak/2047.) : 1.0;
    double inv = 1.0 / scale;
    double middle2 = 0.0, error2 = 0.0;
    #pragma unroll
    for (double& x : values) x *= inv;
    #pragma unroll
    for (int part = 0; part < 3; ++part) {
        unsigned halves[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            double digit = values[j];
            if (part == 0) digit = nearbyint(digit);
            if (part == 1) {
                digit = nearbyint(digit * 1024.) / 1024.;
                middle2 += digit * digit;
            }
            // Store the already weighted parts together. A common factor
            // of 16 protects the small residual while keeping leading values
            // within the FP16 range.
            __half packed = __float2half_rn(float(digit * 16.));
            halves[j] = __half_as_ushort(packed);
            values[j] -= double(__half2float(packed)) / 16.;
            if (part == 2) error2 += values[j] * values[j];
        }
        tile[part][group][lane] = make_uint2(halves[0] | halves[1] << 16,
                                              halves[2] | halves[3] << 16);
    }
    middle2 = warp_reduce<false>(middle2);
    error2 = warp_reduce<false>(error2);
    if (lane == 0) {
        double residual = sqrt(error2) * scale;
        if (projected) {
            bounds.queries[row] = {sqrt(norm2), residual};
        } else {
            safe &= norm2 * sqrt(norm2) * bounds.precision_factor <= 1.0;
            atomicMax(&bounds.state->norm2,
                      static_cast<unsigned long long>(__double_as_longlong(norm2)));
            atomicMax(&bounds.state->residual,
                      static_cast<unsigned long long>(__double_as_longlong(residual)));
        }
        if (!safe || middle2 > 16.) atomicExch(retry, 1);
        scales[row] = scale / 16.;
    }
    __syncthreads();
    int feature = threadIdx.x / rows;
    int particle = threadIdx.x % rows;
    if (4*feature < d) {
        #pragma unroll
        for (int part = 0; part < 3; ++part)
            digits[size_t(3*feature + part)*n + first + particle] = tile[part][particle][feature];
    }
}

// The Volta m8n8k4 instruction computes four independent 8x8 products
// per warp. Keep the eight FP32 accumulator registers in PTX lane order.
struct TensorTile {
    float value[8];

    __device__ __forceinline__ void add(uint2 a, uint2 b) {
        asm volatile(
            "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
            "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};"
            : "+f"(value[0]), "+f"(value[1]), "+f"(value[2]), "+f"(value[3]),
              "+f"(value[4]), "+f"(value[5]), "+f"(value[6]), "+f"(value[7])
            : "r"(a.x), "r"(a.y), "r"(b.x), "r"(b.y));
    }
};

// All packed reads use this layout, including the repeated-site patches
// and the cancellation check. The last incomplete group uses three bytes
// per cell and starts 16 bytes earlier for every complete group.
__device__ __forceinline__ double read_grid(const unsigned char* input, int j, int triplets) {
    if (j < triplets) {
        auto* in = reinterpret_cast<const unsigned*>(input) + 32 * (j / 48);
        int k = j % 48;
        int word;
        if (k < 32) word = (int(in[k] >> 11) - 1048576) * 2;
        else word = int((in[k-32] & 2047u) + ((in[k-16] & 2047u) << 11)) - 2097152;
        return word * (0.5 / triplet_scale);
    }
    const auto* bytes = input + 3*j - triplets/3;
    int bits = bytes[0] | (bytes[1] << 8) | (bytes[2] << 16);
    return double((bits ^ 0x800000) - 0x800000) / input_scale;
}

#include "stream.cuh"

// Keep seven exponent bits and 25 fraction bits for positive weights.
// On exp([-43,43]) the rounded codes fit and never use the zero reserved
// for a masked key. The relative rounding error is at most 2^-26.
__device__ __forceinline__ unsigned encode_weight(double weight) {
    if (weight == 0.0) return 0;
    auto bits = static_cast<unsigned long long>(__double_as_longlong(weight));
    return unsigned((bits + (1ull << 26) - (960ull << 52)) >> 27);
}

__device__ __forceinline__ double decode_weight(unsigned word) {
    if (word == 0) return 0.0;
    return __hiloint2double((word >> 5) + (960 << 20), word << 27);
}

// Swap the 2- and 4-column bits. Each lane can then store both pairs of
// a Volta fragment with a single 16-byte store. The inverse is identical.
__device__ __forceinline__ int weight_column(int col) {
    return (col & ~6) | ((col & 2) << 1) | ((col & 4) >> 1);
}

// Keep the three exact products separate. Accumulate the five lower
// products together, omitting only the product of the two residuals.
template<bool edges, bool packed>
__global__ void tensor_weights(const uint2* __restrict__ queries, const uint2* __restrict__ keys,
                               const double* __restrict__ query_scale,
                               const double* __restrict__ key_scale, double* weights,
                               double* totals, double* squares, int n, int d, int* retry,
                               int valid_keys) {
    int lane = threadIdx.x % warp;
    int group = threadIdx.x / warp;
    int first_row = 32*blockIdx.y + 16*(group/2);
    int first_col = 64*blockIdx.x + 32*(group%2);
    int input_row = (lane & 3) + ((lane & 16) >> 2);
    int input_col = input_row + 8*((lane >> 2) & 3);
    TensorTile high[2] = {}, left[2] = {}, right[2] = {}, low[2] = {};
    #pragma unroll 2
    for (int k = 0; k < (d+3)/4; ++k) {
        const uint2* a = queries + size_t(k)*3*n + first_row + input_row;
        const uint2* b = keys + size_t(k)*3*n + first_col + input_col;
        uint2 b0 = b[0], b1 = b[n], b2 = b[2*n];
        #pragma unroll
        for (int s = 0; s < 2; ++s) {
            uint2 a0 = a[8*s], a1 = a[8*s+n], a2 = a[8*s+2*n];
            high[s].add(a0, b0);
            left[s].add(a0, b1);
            low[s].add(a2, b1);
            right[s].add(a1, b0);
            low[s].add(a1, b2);
            low[s].add(a0, b2);
            low[s].add(a1, b1);
            low[s].add(a2, b0);
        }
    }

    // Each lane owns two rows and four columns per 8x8 output.
    int row0 = first_row + (lane & 1) + ((lane & 16) >> 2);
    int col0 = first_col + 8*((lane >> 2) & 3) + (lane & 2);
    double scales[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) scales[j] = key_scale[col0 + (j & 1) + (j & 2)*2];
    bool unsafe = false;
    #pragma unroll
    for (int s = 0; s < 2; ++s) {
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            int row = row0 + 8*s + 2*i;
            double scale = query_scale[row];
            double total = 0.0, square = 0.0;
            unsigned packet[4];
            #pragma unroll
            for (int pair = 0; pair < 2; ++pair) {
                double values[2];
                #pragma unroll
                for (int j = 0; j < 2; ++j) {
                    int idx = 4*pair + 2*i + j;
                    double cross = double(left[s].value[idx]) + right[s].value[idx];
                    double dot = double(high[s].value[idx]) + (cross + low[s].value[idx]);
                    double score = dot * scale * scales[2*pair+j];
                    bool safe = fabs(score) <= (packed ? 43.0 : 60.0);
                    unsafe |= !safe;
                    double weight = bounded_exp(safe ? score : 0.0);
                    // Padded keys must contribute to none of the three sums.
                    if (edges && col0+4*pair+j >= valid_keys) weight = 0.0;
                    values[j] = weight;
                    total += weight;
                    square += weight * weight;
                }
                if constexpr (packed) {
                    packet[2*pair] = encode_weight(values[0]);
                    packet[2*pair+1] = encode_weight(values[1]);
                } else {
                    auto* dest = weights + size_t(row)*n + col0 + 4*pair;
                    *reinterpret_cast<double2*>(dest) = make_double2(values[0], values[1]);
                }
            }
            if constexpr (packed) {
                // Consecutive 64 by 16 panels, with 16 words per row.
                int col = weight_column(col0);
                int index = (row/64)*64*n + (col/16)*1024 + (row%64)*16 + col%16;
                auto* dest = reinterpret_cast<unsigned*>(weights) + index;
                *reinterpret_cast<uint4*>(dest) = make_uint4(packet[0], packet[1], packet[2], packet[3]);
            }
            #pragma unroll
            for (int shift = 2; shift <= 8; shift *= 2) {
                total += __shfl_xor_sync(0xffffffff, total, shift);
                square += __shfl_xor_sync(0xffffffff, square, shift);
            }
            if (!(lane & 14)) {
                atomicAdd(totals + row, total);
                atomicAdd(squares + row, square);
            }
        }
    }
    if (__any_sync(0xffffffff, unsafe) && lane == 0) atomicExch(retry, 1);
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

// A block contracts 64 queries with a contiguous share of the keys.
// Stage the next 16 keys in registers while using the current shared tile.
// Narrow panels fit eight query rows per thread. Wider panels use four.
// The two inputs use the same key order after undoing the column swap.
template<int width, int block>
__global__ void __launch_bounds__(block, block == 128 ? 3 : 2)
pool_values(const unsigned* __restrict__ weights, const double* __restrict__ features,
            double* __restrict__ output, int n) {
    constexpr int columns = width / 16;
    constexpr int lanes = block / 16;
    constexpr int rows = 64 / lanes;
    constexpr int loads = width / lanes;
    __shared__ double a[16][65];
    __shared__ double b[16][width];
    int tid = threadIdx.x;
    int first = blockIdx.x * 64;
    int x = tid % 16;
    int y = tid / 16;
    int panels = n / 16;
    int begin = panels * blockIdx.y / gridDim.y;
    int end = panels * (blockIdx.y+1) / gridDim.y;
    double partial[rows][columns] = {};
    double next_a[rows], next_b[loads];
    auto load = [&](int tile) {
        #pragma unroll
        for (int i = 0; i < rows; ++i)
            next_a[i] = decode_weight(weights[first*n + tile*1024 + tid + block*i]);
        #pragma unroll
        for (int j = 0; j < loads; ++j)
            next_b[j] = features[width*16*tile + tid + block*j];
    };
    auto stage = [&]() {
        #pragma unroll
        for (int i = 0; i < rows; ++i) a[weight_column(x)][y+lanes*i] = next_a[i];
        #pragma unroll
        for (int j = 0; j < loads; ++j) {
            int index = tid + block*j;
            b[index/width][index%width] = next_b[j];
        }
    };
    load(begin);
    stage();
    #pragma unroll 1
    for (int tile = begin; tile < end; ++tile) {
        __syncthreads();
        if (tile+1 < end) load(tile+1);
        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            double left[rows], right[columns];
            #pragma unroll
            for (int i = 0; i < rows; ++i) left[i] = a[k][y+lanes*i];
            #pragma unroll
            for (int j = 0; j < columns; ++j) right[j] = b[k][x+16*j];
            #pragma unroll
            for (int i = 0; i < rows; ++i) {
                #pragma unroll
                for (int j = 0; j < columns; ++j) partial[i][j] += left[i] * right[j];
            }
        }
        __syncthreads();
        if (tile+1 < end) stage();
    }
    #pragma unroll
    for (int i = 0; i < rows; ++i) {
        int row = blockIdx.y*n + first + y + lanes*i;
        #pragma unroll
        for (int j = 0; j < columns; ++j)
            output[size_t(row)*width + x + 16*j] = partial[i][j];
    }
}

__global__ void pad_values(const double* p, double* out, int d, int width) {
    int row = blockIdx.x * blockDim.y + threadIdx.y;
    for (int k = threadIdx.x; k < width; k += warp)
        out[size_t(row)*width+k] = k < d ? p[size_t(row)*d+k] : 0.0;
}

__global__ void deposit(const double* sums, const int64_t* coords, double* energy,
                        double* grid, int n, int d, int w, TensorChecks bounds, int* retry) {
    int row = (blockIdx.x * blockDim.x + threadIdx.x) / warp;
    if (row >= n) return;
    int lane = threadIdx.x % warp;
    // Normalize before squaring to keep a finite energy in range.
    double inverse = 1.0 / energy[row];
    double norm = 0;
    for (int i = lane; i < d; i += warp) {
        double value = 0.0;
        if (bounds.partials) {
            int offset = row * bounds.panel + i;
            for (int part = 0; part < bounds.partitions; ++part)
                value += bounds.partials[part * bounds.stride + offset];
        } else {
            value = sums[size_t(row)*d + i];
        }
        value *= inverse;
        norm += value * value;
    }
    norm = warp_reduce<false>(norm);
    if (lane == 0) {
        if (bounds.state) {
            // The reciprocal sum of squared probabilities estimates the
            // effective number of keys. Repair broad or nearly cancelling rows.
            double total = energy[row];
            // A score perturbation changes the pool by its covariance
            // with the keys. Estimate that change by max key norm times
            // the score error. Include both packing residuals and a
            // 1.2e-10 allowance for the lower products and accumulation.
            QueryError q = bounds.queries[row];
            double radius = sqrt(__longlong_as_double(bounds.state->norm2));
            double key_error = __longlong_as_double(bounds.state->residual);
            double score_error = radius * (q.residual + 1.2e-10 * q.norm) + q.norm * key_error;
            // Packed weights perturb only the numerator. Charge the
            // worst relative rounding error before the key norm factor.
            if (bounds.partials) score_error += 0x1p-26 + 0x1p-51;
            // Squaring doubles the first-order relative error.
            if (!(norm >= 4.0 && total*total <= 512.0*bounds.squares[row] &&
                  radius * score_error <= 1.75e-7 * sqrt(norm))) {
                // Defer the deposit until the original features have been
                // used to recalculate this row. A full list requests a retry.
                unsigned slot = atomicAdd(&bounds.state->repair_count, 1u);
                if (slot < bounds.repair_limit) bounds.repair_rows[slot] = row;
                else atomicExch(retry, 1);
                return;
            }
        }
        energy[row] = norm;
        if (grid) atomicAdd(grid + coords[2*row] * w + coords[2*row+1], norm);
    }
}

// Recompute a bounded list of sensitive rows from the original
// double features, dividing each row's keys among several blocks.
constexpr unsigned max_segments = 32;
constexpr int repair_warps = 16;

__global__ void split_rows(const double* __restrict__ p, const double* __restrict__ q,
                           double* __restrict__ parts, int n, int d, TensorChecks bounds,
                           int* retry) {
    constexpr int groups = repair_warps;
    unsigned count = bounds.state->repair_count;
    if (!count || count > bounds.repair_limit) return;
    unsigned segments = min(max_segments, gridDim.x / count);
    if (blockIdx.x >= count * segments) return;
    int row = bounds.repair_rows[blockIdx.x / segments];
    int lane = threadIdx.x % warp;
    int group = threadIdx.x / warp;
    int segment = blockIdx.x % segments;
    double query[4] = {}, sums[4] = {};
    double denominator = 0.0;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        int f = warp*k + lane;
        if (f < d) query[k] = q[size_t(row)*d+f];
    }
    for (int j = segment*groups + group; j < n; j += groups*segments) {
        double key[4] = {};
        double score = 0.0;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            int f = warp*k + lane;
            if (f < d) {
                key[k] = p[size_t(j)*d+f];
                score += key[k] * query[k];
            }
        }
        score = warp_reduce<false>(score);
        if (!(fabs(score) <= 61.0)) {
            if (lane == 0) atomicExch(retry, 1);
            score = 0.0;
        }
        double weight = exp(score);
        denominator += weight;
        #pragma unroll
        for (int k = 0; k < 4; ++k) sums[k] += key[k] * weight;
    }
    // One vector per key segment, with the denominator after its 128 entries.
    // Unused columns are zero, even in a partial feature fragment.
    __shared__ double columns[groups][129];
    #pragma unroll
    for (int k = 0; k < 4; ++k) columns[group][warp*k+lane] = sums[k];
    if (lane == 0) columns[group][128] = denominator;
    __syncthreads();
    for (int f = threadIdx.x; f < 129; f += blockDim.x) {
        double sum = 0.0;
        #pragma unroll
        for (int i = 0; i < groups; ++i) sum += columns[i][f];
        parts[129*blockIdx.x+f] = sum;
    }
}

// One warp combines the segments of a row before its only deposit.
__global__ void finish_rows(const double* __restrict__ parts, const int64_t* coords,
                            double* energy, double* grid, int w, TensorChecks bounds,
                            unsigned blocks, double factor,
                            DepositBudget budget, int* retry) {
    unsigned slot = (blockIdx.x*blockDim.x+threadIdx.x) / warp;
    unsigned count = bounds.state->repair_count;
    if (slot >= count || count > bounds.repair_limit) return;
    unsigned segments = min(max_segments, blocks / count);
    int row = bounds.repair_rows[slot];
    int lane = threadIdx.x % warp;
    double sums[4] = {};
    double total = 0.0;
    for (unsigned k = 0; k < segments; ++k) {
        auto* part = parts + 129*(slot*segments+k);
        total += part[128];
        #pragma unroll
        for (int f = 0; f < 4; ++f) sums[f] += part[warp*f+lane];
    }
    double norm = 0.0;
    double inverse = 1.0 / total;
    #pragma unroll
    for (double x : sums) {
        double value = x * inverse;
        norm += value * value;
    }
    norm = warp_reduce<false>(norm);
    if (lane == 0) {
        // A small pooled vector can still need scalar-order refinement.
        double r2 = __longlong_as_double(bounds.state->norm2);
        if (!(r2*sqrt(r2)*factor <= fmax(budget.absolute, budget.proportional*sqrt(norm))))
            atomicExch(retry, 1);
        energy[row] = norm;
        if (grid) atomicAdd(grid + coords[2*row]*w + coords[2*row+1], norm);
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

// The last vector may write up to three unused cells. Horizontal reads
// always wrap at the original width, avoiding those padding cells.
__host__ __device__ int sweep_stride(int width) { return (width + 3) / 4 * 4; }

// The first output row is offset by the halo width. Computation can
// begin once the first band and its halos arrive. Only late bands wrap.
template<class T>
__global__ void seed_band(const float* input, const double* deposits, T* temp, int start, int length,
                          int cells, bool use24, int triplets, int* invalid = nullptr, int width = 0) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= length) return;
    int j = start + i;
    if (j >= cells) j -= cells;
    if (invalid && deposits && !(deposits[j] <= 0x1p20)) atomicExch(invalid, 1);
    if constexpr (std::is_same_v<T, float>) {
        int pad = sweep_stride(width) - width;
        if (pad) i += i / width * pad;
    }
    if (use24) {
        double value = read_grid(reinterpret_cast<const unsigned char*>(input), j, triplets);
        temp[i] = value + (deposits ? deposits[j] : 0.);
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

__device__ __forceinline__ float cold_reaction(float x) {
    return 0.1f - __fdividef(0.2f, 1.0f + __expf(-2.0f * x)) + 0.05f * __sinf(x);
}

template<bool reduce_phase = false>
__device__ double update(double center, double neighbors, double dt) {
    double lap = neighbors - 4.0 * center;
    float x = float(center);
    double reaction;
    if (fabs(center) <= 4.0) {
        reaction = cold_reaction(x);
    } else if (reduce_phase && fabs(center) <= 0x1p16) {
        // For short trajectories, reduce by the nearest multiple of
        // 2*pi in FP64 before the FP32 sine. The small exponential
        // gives tanh(|x|) = 1 - 2*tail/(1+tail) without overflow.
        double turns = nearbyint(center * 0x1.45f306dc9c883p-3);
        float phase = float(fma(turns, -0x1.921fb54442d18p+2, center));
        float tail = __expf(-2.0f * fabsf(x));
        float damping = 0.1f - __fdividef(0.2f*tail, 1.0f+tail);
        reaction = 0.05f*__sinf(phase) - copysignf(damping, x);
    } else {
        reaction = 0.05 * sin(center) - 0.1 * tanh(center);
    }
    return center + dt * (0.2 * lap + reaction);
}

// Each center stays in FP64 registers. In a cold patch, round just
// the neighbor exchange and the right-hand side to FP32. Their errors
// enter the center through an increment multiplied by dt.
template<int updates, bool ready, int items, class Neighbor>
__device__ __forceinline__ void advance_patch(double (&center)[items], Neighbor (*tile)[32][32],
                                              int u, int v, double dt) {
    constexpr int span = 32 / items;
    #pragma unroll
    for (int t = 1; t <= updates; ++t) {
        auto& previous = tile[(t-1)%2];
        if (!ready || t != 1) {
            #pragma unroll
            for (int k = 0; k < items; ++k) previous[v+k*span][u] = Neighbor(center[k]);
            __syncthreads();
        }
        #pragma unroll
        for (int k = 0; k < items; ++k) {
            int row = v + k*span;
            if (u >= t && u < 32-t && row >= t && row < 32-t) {
                Neighbor neighbors = previous[row-1][u] + previous[row+1][u]
                                   + previous[row][u-1] + previous[row][u+1];
                if constexpr (std::is_same_v<Neighbor, float>) {
                    float x = float(center[k]);
                    float rhs = 0.2f*(neighbors - 4.0f*x) + cold_reaction(x);
                    center[k] += dt * rhs;
                } else {
                    center[k] = update<true>(center[k], neighbors, dt);
                }
            }
        }
    }
}

// In a long band, read each cell of a 32 by 32 patch once and
// perform four updates locally. This leaves 24 by 24 useful cells.
// The first FP32 exchange shares a barrier with the cold-patch vote.
// A hot block takes all four exchanges through the FP64 tile.
__global__ void step_patch(const double* __restrict__ in, double* __restrict__ out,
                           int rows, int w, double dt) {
    __shared__ union {
        double exact[2][32][32];
        float light[2][32][32];
    } tile;
    int u = threadIdx.x, v = threadIdx.y;
    int x = int(blockIdx.x)*24 + u - 4;
    int col = x < 0 ? x+w : (x >= w ? x-w : x);
    int first = int(blockIdx.y)*24;
    double center[4];
    bool hot = false;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int row = min(first + v + 8*i, rows+7);
        center[i] = in[row*w + col];
        hot |= fabs(center[i]) > 3.95;
        tile.light[0][v+8*i][u] = float(center[i]);
    }
    if (__syncthreads_or(hot))
        advance_patch<4, false>(center, tile.exact, u, v, dt);
    else
        advance_patch<4, true>(center, tile.light, u, v, dt);

    if (u < 4 || u >= 28 || x >= w) return;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int local = v + 8*i;
        int row = first + local - 4;
        if (local >= 4 && local < 28 && row < rows)
            out[row*w + x] = center[i];
    }
}

// After at least 64 ordinary updates, use eight low-storage stages
// fitted to the next 16 discrete updates on smooth bands. Recheck each
// new input inside the graph and keep the original sweeps for hot bands.
__constant__ float history_scale[8] = {
    0.f, -0.495159675f, -0.870262802f, -0.312117747f,
    -0.255078702f, -0.725936007f, -0.896429477f, -0.442251498f
};
__constant__ float increment_scale[8] = {
    2.266030956f, 2.648674966f, 2.480118824f, 3.355830712f,
    3.191768547f, 3.699990239f, 4.110040825f, 2.202200920f
};

int compact_groups(int steps, double dt) {
    return steps >= 96 && dt >= .04 && dt <= .055 ? (steps - 64) / 16 : 0;
}

__global__ void check_smooth_band(const float* field, int rows, int width, int* hot) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int pitch = sweep_stride(width);
    int x = i % pitch;
    bool outside = false;
    if (i < rows * pitch && x < width) {
        float center = field[i];
        float lap = field[i < pitch ? i : i - pitch] + field[i + pitch < rows * pitch ? i + pitch : i]
                  + field[x == 0 ? i + width - 1 : i - 1] + field[x + 1 == width ? i - width + 1 : i + 1]
                  - 4.f * center;
        outside = !(fabsf(center) <= 10.5f && fabsf(lap) <= 15.f);
    }
    if (__syncthreads_or(outside) && !threadIdx.x) atomicExch(hot, 1);
}

enum class Sweep { regular, fallback, grouped, background };

// This second fit applies only to the deposit-free field. Its input is
// bounded by two and has already passed through 24 ordinary updates.
__constant__ float back_history[8] = {
    0.0000000000e+00f, -5.7371729213e-01f, -6.2822419460e-01f, -3.5393700062e-01f,
    -2.3015220704e-01f, -7.3728045496e-01f, -9.6816060771e-01f, -4.0982490130e-01f
};
__constant__ float back_increment[8] = {
    1.7945327817e+00f, 2.2242316873e+00f, 3.4367575785e+00f, 3.5014064199e+00f,
    2.7010631970e+00f, 4.1437019910e+00f, 4.0766505252e+00f, 2.3555906343e+00f
};

int bounded_groups(int steps) { return (steps - 24) / 16; }

template<Sweep mode>
__device__ __forceinline__ float strip_update(float x, float vertical, float horizontal,
                                              float& history, float alpha, float beta) {
    float wave, tail, inverse;
    asm("sin.approx.ftz.f32 %0,%1;" : "=f"(wave) : "f"(x));
    asm("ex2.approx.ftz.f32 %0,%1;" : "=f"(tail) : "f"(-2.88539008178f * x));
    asm("rcp.approx.ftz.f32 %0,%1;" : "=f"(inverse) : "f"(1.f + tail));
    float reaction = (0.1f - .2f * inverse) + .05f * wave;
    float rhs = .2f * (vertical + horizontal - 4.f * x) + reaction;
    if constexpr (mode == Sweep::grouped || mode == Sweep::background) {
        history = alpha * history + rhs;
        return x + beta * history;
    }
    return x + beta * rhs;
}

// Each warp keeps a strip of four-column vectors in registers. Exchange
// only the first and last row of each strip via shared memory. The two
// horizontal endpoints of a vector come from adjacent lanes.
template<int rounds, int span, int groups, Sweep mode = Sweep::regular>
__global__ __launch_bounds__(32 * groups, mode == Sweep::grouped || mode == Sweep::background ? 2 : 4)
void sweep_rows(const float* __restrict__ input, float* __restrict__ output, int rows,
                int width, float dt, int updates, const int* hot = nullptr) {
    if constexpr (mode == Sweep::fallback) {
        if (!*hot) return;
    } else if constexpr (mode == Sweep::grouped) {
        if (*hot) return;
    }
    constexpr int inner = 128 - 2 * rounds;
    constexpr int height = groups * span - 2 * rounds;
    __shared__ float4 boundary[2][groups][2][32];
    int lane = threadIdx.x % 32;
    int group = threadIdx.x / 32;
    int local_row = group * span;
    int first = int(blockIdx.y) * height + local_row;
    int col = int(blockIdx.x) * inner + lane * 4 - rounds;
    int x0 = col < 0 ? col + width : (col >= width ? col - width : col);
    int x1 = x0 + 1 >= width ? x0 + 1 - width : x0 + 1;
    int x2 = x0 + 2 >= width ? x0 + 2 - width : x0 + 2;
    int x3 = x0 + 3 >= width ? x0 + 3 - width : x0 + 3;
    float4 cell[span];
    #pragma unroll
    for (int i = 0; i < span; ++i) {
        int row = min(max(first + i - rounds, 0), rows - 1);
        const float* line = input + row * sweep_stride(width);
        if (width % 4 == 0 || (col >= 0 && col + 3 < width))
            cell[i] = *reinterpret_cast<const float4*>(line + x0);
        else
            cell[i] = make_float4(line[x0], line[x1], line[x2], line[x3]);
    }
    constexpr bool accelerated = mode == Sweep::grouped || mode == Sweep::background;
    float4 history[span] = {};
    #pragma unroll 2
    for (int step = 0; step < (accelerated ? 8 : updates); ++step) {
        float alpha = 0.f, beta = dt;
        if constexpr (accelerated) {
            alpha = mode == Sweep::grouped ? history_scale[step] : back_history[step];
            beta *= mode == Sweep::grouped ? increment_scale[step] : back_increment[step];
        }
        auto& edges = boundary[step % 2];
        edges[group][0][lane] = cell[0];
        edges[group][1][lane] = cell[span - 1];
        __syncthreads();
        float4 above = edges[max(0, group - 1)][1][lane];
        float4 below = edges[min(groups - 1, group + 1)][0][lane];
        #pragma unroll
        for (int i = 0; i < span; ++i) {
            float4 center = cell[i];
            float4 down = i + 1 == span ? below : cell[i + 1];
            float left = __shfl_up_sync(0xffffffff, center.w, 1);
            float right = __shfl_down_sync(0xffffffff, center.x, 1);
            cell[i].x = strip_update<mode>(center.x, above.x + down.x, left + center.y,
                                           history[i].x, alpha, beta);
            cell[i].y = strip_update<mode>(center.y, above.y + down.y, center.x + center.z,
                                           history[i].y, alpha, beta);
            cell[i].z = strip_update<mode>(center.z, above.z + down.z, center.y + center.w,
                                           history[i].z, alpha, beta);
            cell[i].w = strip_update<mode>(center.w, above.w + down.w, center.z + right,
                                           history[i].w, alpha, beta);
            above = center;
        }
    }

    if (lane * 4 < rounds || lane * 4 >= 128 - rounds || col >= width) return;
    #pragma unroll
    for (int i = 0; i < span; ++i) {
        int row = first + i - rounds;
        if (local_row + i >= rounds && local_row + i < height + rounds && row < rows) {
            float* out = output + row * sweep_stride(width) + col;
            *reinterpret_cast<float4*>(out) = cell[i];
        }
    }
}

template<class Result>
__global__ void output_band(const float* input, Result* output, int cells, int* overflow, int width) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= cells) return;
    int pad = sweep_stride(width) - width;
    int pos = pad ? i + (i / width) * pad : i;
    write_cell(output, i, input[pos], overflow);
}

constexpr int sweep_rounds = 8;
constexpr int sweep_span = 8;
constexpr int sweep_groups = 8;
constexpr int sweep_rows_out = sweep_span * sweep_groups - 2 * sweep_rounds;
constexpr int sweep_cols_out = 128 - 2 * sweep_rounds;

bool use_sweeps(int width, int steps, double dt) {
    return width >= 128 && steps >= 48 && steps <= 192 && dt >= 0.015625;
}

// The FP32 sweeps evolve a whole band with a fixed overlap. Four-step
// patches preserve the intermediate boundary rows for the following band.
void advance_patches(Workspace& ws, double* input, double* output, int row, int rows, int width,
                     int steps, double dt, bool background = false) {
    PatchGraph::Key key{input, output, row, rows, width, steps, dt, background};
    for (auto& graph : ws.graphs) {
        if (graph.executable && graph.key == key) {
            check(cudaGraphLaunch(graph.executable, ws.compute));
            return;
        }
    }

    auto enqueue = [&](double* current, double* next) {
        if (use_sweeps(width, steps, dt)) {
            auto* in = reinterpret_cast<float*>(current);
            auto* out = reinterpret_cast<float*>(next);
            int offset = row * sweep_stride(width);
            dim3 blocks((width + sweep_cols_out - 1) / sweep_cols_out,
                        (rows + sweep_rows_out - 1) / sweep_rows_out);
            int shortened = background ? bounded_groups(steps) : compact_groups(steps, dt);
            int full = steps - 16 * shortened;
            for (int left = full; left > 0; left -= sweep_rounds) {
                int count = std::min(left, sweep_rounds);
                sweep_rows<sweep_rounds, sweep_span, sweep_groups>
                    <<<blocks, 32 * sweep_groups, 0, ws.compute>>>(in + offset, out + offset, rows,
                                                                   width, float(dt), count);
                std::swap(in, out);
            }
            if (!shortened) return;
            if (background) {
                for (int j = 0; j < shortened; ++j) {
                    sweep_rows<8, 4, 16, Sweep::background><<<blocks, 512, 0, ws.compute>>>(
                        in + offset, out + offset, rows, width, float(dt), 8);
                    std::swap(in, out);
                }
                return;
            }

            // Both paths make one buffer swap per 16 updates. Use the
            // pending FP64 output region as FP32 temporary storage, past
            // any bands still downloading. The full halo allocation has
            // spare space beyond the two sweep buffers for the flag.
            int stride = int(next - current) * 2;
            auto* intermediate = reinterpret_cast<float*>(current + stride + offset);
            auto* hot = reinterpret_cast<int*>(current + 2 * stride);
            check(cudaMemsetAsync(hot, 0, sizeof(int), ws.compute));
            check_smooth_band<<<(rows * sweep_stride(width) + 255) / 256, 256, 0, ws.compute>>>(
                in + offset, rows, width, hot);
            for (int j = 0; j < shortened; ++j) {
                sweep_rows<sweep_rounds, sweep_span, sweep_groups, Sweep::fallback>
                    <<<blocks, 32 * sweep_groups, 0, ws.compute>>>(
                        in + offset, intermediate, rows, width, float(dt), sweep_rounds, hot);
                sweep_rows<sweep_rounds, sweep_span, sweep_groups, Sweep::fallback>
                    <<<blocks, 32 * sweep_groups, 0, ws.compute>>>(
                        intermediate, out + offset, rows, width, float(dt), sweep_rounds, hot);
                // Halve the rows per warp to accommodate the history register.
                sweep_rows<sweep_rounds, sweep_span / 2, sweep_groups * 2, Sweep::grouped>
                    <<<blocks, 64 * sweep_groups, 0, ws.compute>>>(
                        in + offset, out + offset, rows, width, float(dt), sweep_rounds, hot);
                std::swap(in, out);
            }
            return;
        }
        for (int left = steps - 4; left > 0; left -= 4) {
            int offset = row == 0 ? 0 : (row + 2 * left) * width;
            int active = row == 0 ? rows + 2 * left : rows;
            dim3 blocks((width + 23) / 24, (active + 23) / 24);
            step_patch<<<blocks, dim3(32, 8), 0, ws.compute>>>(current + offset, next + offset, active,
                                                               width, dt);
            std::swap(current, next);
        }
    };

    auto& entry = ws.graphs[ws.next_graph];
    ws.next_graph = (ws.next_graph + 1) % Workspace::graph_capacity;
    entry.clear();
    cudaGraph_t graph = nullptr;
    check(cudaStreamBeginCapture(ws.compute, cudaStreamCaptureModeThreadLocal));
    enqueue(input, output);
    check(cudaStreamEndCapture(ws.compute, &graph));
    cudaGraphExec_t executable = nullptr;
    cudaError_t status = cudaGraphInstantiate(&executable, graph, 0);
    cudaGraphDestroy(graph);
    if (status == cudaErrorMemoryAllocation) {
        // Graph storage is optional. The workspace already has both grids.
        cudaGetLastError();
        enqueue(input, output);
        return;
    }
    check(status);
    entry.executable = executable;
    entry.key = key;
    check(cudaGraphLaunch(entry.executable, ws.compute));
}

// Each thread handles one cell in each half of a 32 by 32 patch. The first
// update uses the global halo. Each further update consumes a cell on each
// edge. Alternating shared arrays keep the previous step intact for readers.
template<int rounds, class Result>
__global__ void step_band(const double* __restrict__ in, Result* __restrict__ out,
                          int rows, int w, double dt, bool circular, int* overflow, bool mixed) {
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
        __shared__ union {
            double exact[rounds == 2 ? 1 : 2][32][32];
            float light[2][32][32];
        } tile;
        // A block vote keeps every barrier uniform. On the compact
        // path dt <= 0.25, so a cold patch stays in the cold interval.
        if constexpr (rounds == 4) {
            bool hot = fmax(fabs(center[0]), fabs(center[1])) > 3.95;
            if (mixed && !__syncthreads_or(hot))
                advance_patch<rounds-1, false>(center, tile.light, u, v, dt);
            else
                advance_patch<rounds-1, false>(center, tile.exact, u, v, dt);
        } else {
            advance_patch<rounds-1, false>(center, tile.exact, u, v, dt);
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
             bool circular, int* overflow = nullptr, bool mixed = false) {
    constexpr int side = 32 - 2*(rounds-1);
    dim3 blocks((w+side-1)/side, (rows+side-1)/side);
    step_band<rounds><<<blocks, dim3(32, 16), 0, stream>>>(
        in, out, rows, w, dt, circular, overflow, mixed);
}

// One producer converts features, then fields. It publishes each chunk
// when the stores are visible. A zero window selects linear output.
// In a ring, the caller releases a slot only after DMA has finished.
struct UploadPacker {
    static constexpr int grid_cells = 49152;
    static constexpr int grid_slots = 2;
    static_assert(grid_cells % 48 == 0, "Only the last upload can contain a partial group");
    static int feature_rows(int d) { return d > 96 ? 128 : 256; }
    alignas(64) std::atomic<int> ready{0};
    alignas(64) std::atomic<int> available;
    const int slots;
    const int window;
    bool use_triplets = false;
    std::atomic<bool> stop{false};

    explicit UploadPacker(int size, int count = Workspace::upload_slots)
        : available(count * size), slots(count), window(size) {}

    template<class Convert>
    void pack(int size, Convert convert) {
        int chunk = window ? window : 32768;
        for (int first = 0; first < size; first += chunk) {
            if (window) {
                while (available.load(std::memory_order_acquire) <= first) {
                    if (stop.load(std::memory_order_acquire)) return;
                    __builtin_ia32_pause();
                }
            }
            int end = std::min(first + chunk, size);
            int dest = window ? (first / window % slots) * window : first;
            if (!convert(first, dest, end - first)) {
                ready.store(-1, std::memory_order_release);
                return;
            }
            ready.store(end, std::memory_order_release);
        }
    }

    // Release the next slot one chunk early. Features and fields occupy
    // disjoint host regions. All feature copies have been submitted before
    // the field can reuse these events on the same upload stream.
    int next_slot(Workspace& ws, int offset) {
        int index = offset / window;
        int slot = index % slots;
        if (index >= slots - 1) {
            check(cudaEventSynchronize(ws.copied[(slot + 1) % slots]));
            available.store(offset + 2 * window, std::memory_order_release);
        }
        return slot;
    }

    bool upload_slots(Workspace& ws, unsigned char* device, int& offset, int needed, int cells) {
        while (offset < needed) {
            int slot = next_slot(ws, offset);
            int end = std::min(cells, offset + window);
            if (!wait_for(end)) return false;
            // Each complete group saves 16 bytes. Keep the final partial
            // group in 24-bit form so a short slot never needs padding.
            int destination = use_triplets ? offset / 48 * 128 : 3*offset;
            int size = 3*(end-offset) - (use_triplets ? (end-offset)/48*16 : 0);
            check(cudaMemcpyAsync(device + destination, ws.staging.address + 3*slot*window,
                                  size, cudaMemcpyHostToDevice, ws.upload));
            check(cudaEventRecord(ws.copied[slot], ws.upload));
            offset = end;
        }
        return true;
    }

    bool wait_for(int end) const {
        for (;;) {
            int produced = ready.load(std::memory_order_acquire);
            if (produced < 0) return false;
            if (produced >= end) return true;
            __builtin_ia32_pause();
        }
    }
};

template<class Launch>
bool team_run(const double* grid, unsigned char* buffer, int cells,
              const double* keys, int* digits, int words, int d, bool recycle, bool use_triplets, Launch task) {
    UploadPacker field(recycle ? UploadPacker::grid_cells : 0, UploadPacker::grid_slots);
    field.use_triplets = use_triplets;
    UploadPacker features(words ? UploadPacker::feature_rows(d) * d : 0);
    bool complete = false;
    std::exception_ptr error;
    #pragma omp parallel num_threads(2)
    {
        if (omp_get_thread_num() == 0) {
            bool producer = omp_get_num_threads() > 1;
            try {
                complete = task(producer ? &field : nullptr, words && producer ? &features : nullptr);
            } catch (...) {
                error = std::current_exception();
            }
            // Either ring can be full if the caller exits on a retry or exception.
            features.stop.store(true, std::memory_order_release);
            field.stop.store(true, std::memory_order_release);
        } else {
            if (words) {
                features.pack(words, [&](int src, int dst, int size) {
                    pack_features(keys + src, digits + dst, size, true, words - src);
                    return true;
                });
            }
            field.pack(cells, [&](int src, int dst, int size) {
                if (use_triplets) return pack_triplets(grid + src, buffer + 3*dst, size, cells-src);
                return pack_grid(grid + src, buffer + 3*dst, size, true, recycle, cells - src);
            });
        }
    }
    if (error) std::rethrow_exception(error);
    return complete;
}

// Short transfers keep the CPU's working set small. Batch them into
// FP64 projections, padding only the last one. Without a
// worker team, pack directly into up to eight larger slices.
void upload_features(Workspace& ws, UploadPacker* producer, const double* input,
                     int* host, PairData data, double* p, double* q, const double* m,
                     int particles, int n, int d, float spread, int* invalid) {
    // Right-align uploads in the future light sum. When the prefix starts
    // writing padded rows, the remaining unpadded words start past them.
    int panel = (d + 31) / 32 * 32;
    auto* device = reinterpret_cast<int*>(data.tail) + n * (panel - d);
    int tiles = n / 128;
    int rows_per_slice = producer ? UploadPacker::feature_rows(d) : (tiles + 7) / 8 * 128;
    // For the two-stage score kernel, project once per half. Otherwise
    // use about four projections to overlap preparation with the upload.
    int rows_per_projection = data.prefix ? n : (tiles + 3) / 4 * 128;
    auto* norms = data.norms;
    const double scale = 1.0 / std::sqrt(double(d));
    const double zero = 0.0;
    int projected = 0;
    for (int first = 0; first < particles; first += rows_per_slice) {
        int end = std::min(particles, first + rows_per_slice);
        int words = (end - first) * d;
        int offset = first * d;
        int slot = 0;
        int source = offset;
        if (producer) {
            slot = producer->next_slot(ws, offset);
            producer->wait_for(end * d);
            source = slot * producer->window;
        } else {
            pack_features(input + offset, host + offset, words);
        }
        check(cudaMemcpyAsync(device + offset, host + source, words * sizeof(int),
                              cudaMemcpyHostToDevice, ws.upload));
        if (producer) check(cudaEventRecord(ws.copied[slot], ws.upload));

        bool last = end == particles;
        if (!last && end != data.prefix && end - projected < rows_per_projection) continue;
        check(cudaEventRecord(ws.uploaded, ws.upload));
        check(cudaStreamWaitEvent(ws.compute, ws.uploaded));
        int count = end - projected;
        expand_norms<<<(count + 7) / 8, 256, 0, ws.compute>>>(
            device, p, norms, data.directions, projected, count, d);
        if (last && particles < n) {
            check(cudaMemsetAsync(p + particles*d, 0, (n - particles)*d*sizeof(double), ws.compute));
            count += n - particles;
        }
        check(cublasDgemm(ws.blas, CUBLAS_OP_N, CUBLAS_OP_N, d, count, d,
                          &scale, m, d, p + projected*d, d, &zero, q + projected*d, d));
        auto pack = [&](auto width) {
            constexpr int dim = decltype(width)::value;
            prepare_pairs<dim><<<count / 8, 256, 0, ws.compute>>>(
                p, q, data, particles, d, spread, invalid, projected);
            if (end == data.prefix) {
                // Both waits are issued before the grid can reuse these events.
                check(cudaEventRecord(ws.finished[1], ws.compute));
                check(cudaStreamWaitEvent(ws.download, ws.finished[1]));
                first_square<dim>(ws.download, data, particles, n, invalid);
                check(cudaEventRecord(ws.finished[2], ws.download));
            }
        };
        if (d <= 64)
            pack(std::integral_constant<int, 64>{});
        else if (d <= 96)
            pack(std::integral_constant<int, 96>{});
        else
            pack(std::integral_constant<int, 128>{});
        projected = end;
    }
}
// If all deposits land on a few sites, evolve the background separately.
// Recompute a neighborhood around each site with every deposit included.
// The center has at least 24 rows and columns of halo on every side.
constexpr int region_width = 112;
constexpr int region_height = 96;
constexpr int region_size = region_width * region_height;
constexpr int inner_width = 48;
constexpr int inner_size = inner_width * inner_width;
constexpr int background_bands = 4;
constexpr int bands_before_selection = 2;
// Leave a shorter transfer after the localized computation.
constexpr int background_ends[] = {22, 49, 74};

__global__ void local_seeds(const unsigned char* input, const double* deposits, float* region,
                            int h, int w, HotRegions sites, int triplets, int* invalid) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= sites.count * region_size) return;
    int pos = sites.cells[i / region_size];
    int row = pos / w + i / region_width % region_height - region_height / 2;
    int col = pos % w + i % region_width - region_width / 2;
    if (row < 0) row += h;
    else if (row >= h) row -= h;
    if (col < 0) col += w;
    else if (col >= w) col -= w;
    int j = row * w + col;
    double add = deposits[j];
    if (!(add <= 0x1p20)) atomicExch(invalid, 1);
    region[i] = read_grid(input, j, triplets) + add;
}

__global__ void gather_sites(const float* region, float* inner, int count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count * inner_size) return;
    int row = (i / inner_width) % inner_width + (region_height - inner_width) / 2;
    int col = i % inner_width + (region_width - inner_width) / 2;
    inner[i] = region[i / inner_size * region_size + row * region_width + col];
}

float* evolve_sites(cudaStream_t stream, const unsigned char* grid, float* data, const double* deposits,
                    int h, int w, int steps, float dt, HotRegions sites, int triplets, int* invalid) {
    int length = sites.count * region_size;
    local_seeds<<<(length + 255) / 256, 256, 0, stream>>>(grid, deposits, data, h, w, sites, triplets, invalid);
    float* next = data + length;
    // The full tile height includes two strips of 48 output rows.
    dim3 blocks(1, sites.count * 2);
    for (int left = steps; left > 0; left -= sweep_rounds) {
        sweep_rows<sweep_rounds, sweep_span, sweep_groups><<<blocks, 256, 0, stream>>>(
            data, next, sites.count * region_height, region_width, dt, std::min(left, sweep_rounds));
        std::swap(data, next);
    }
    int count = sites.count * inner_size;
    gather_sites<<<(count + 255) / 256, 256, 0, stream>>>(data, next, sites.count);
    return next;
}

void overlay_sites(double* output, const float* buffer, HotRegions sites, int h, int w) {
    // Write overlapping patches in site order. All patches include
    // neighboring deposits, so a cell needs just the last copy.
    constexpr int radius = inner_width / 2;
    for (int i = 0; i < sites.count; ++i) {
        int col = (sites.cells[i] % w + w - radius) % w;
        int first = std::min(inner_width, w - col);
        for (int y = -radius; y < radius; ++y) {
            int row = (sites.cells[i] / w + y + h) % h;
            double* out = output + size_t(row) * w;
            std::copy_n(buffer, first, out + col);
            std::copy_n(buffer + first, inner_width - first, out);
            buffer += inner_width;
        }
    }
}

template<class Finish>
bool evolve_bands(Workspace& ws, const double* input, double* output, const double* deposits,
                  float* grid, double* scratch, int h, int w, int steps, double dt,
                  int bands, bool use24, bool pinned, UploadPacker* packer,
                  const int64_t* coords, int check_sites, const HotRegions& sites,
                  bool local, Finish finish_attention) {
    int cells = h * w;
    int triplets = packer && packer->use_triplets ? cells/48*48 : 0;
    int bytes = use24 ? 3 : 4;
    auto* device_input = reinterpret_cast<unsigned char*>(grid);
    auto* device_output = reinterpret_cast<unsigned char*>(grid + cells);
    auto* overflow = use24 ? reinterpret_cast<int*>(grid + 2*cells) : nullptr;
    // Align long bands with the useful height of a temporal tile.
    // More bands shorten the uncovered tail on slower links.
    bool patches = use24 && bands > 1 && steps >= 32 && steps*dt <= 12.0 &&
                   h + 2*steps <= 24*65535;
    bool sweep = patches && use_sweeps(w, steps, dt);
    bool slow_link = ws.download_rate > 0. && ws.download_rate < 4.;
    int sweep_bands = slow_link ? 6 : (steps >= 128 ? 5 : 4);
    if (sweep && !slow_link && pinned && steps >= 128 && h >= 6 * sweep_rows_out) {
        int64_t columns = (w + sweep_cols_out - 1) / sweep_cols_out;
        int row_tiles = (h + sweep_rows_out - 1) / sweep_rows_out;
        int wave = v100_sms * 2;
        bool shortened = compact_groups(steps, dt);
        bool crowded = shortened && (row_tiles + 6) * columns > 6 * wave;
        // A partial second wave on many of the six bands costs
        // more than spreading those blocks across four longer bands.
        sweep_bands = crowded ? 4 : 6;
    }
    bool six_bands = sweep && !slow_link && sweep_bands == 6;
    if (patches) {
        int count = std::clamp(int(std::ceil(std::sqrt(cells/65536.0))), 4, max_bands);
        if (slow_link) count = std::max(count, 8);
        if (sweep) count = sweep_bands;
        bands = std::min(count, h/24);
    }
    // The local path requires at least 48 steps and h >= 5 * steps.
    if (local) bands = background_bands;
    bool circular = bands == 1;
    // At total time <= 12, diffusion across 24 rows has negligible
    // influence at the allowed deposit scale. See REVIEW.md for the
    // bound. The wrapped halo on each side is cropped before download.
    constexpr int sweep_halo = 24;
    int padding = circular ? 0 : (sweep ? sweep_halo : steps);

    // Shorter first and last bands reduce idle time at the ends of a long run.
    int edges[max_bands+1] = {};
    // Relative lengths 13,16,15,16,14,13 balance upload, compute and
    // return when the long sweeps can overlap with direct transfers.
    constexpr int boundaries[] = {0, 13, 29, 44, 60, 74, 87};
    int trim = bands >= 5 && steps >= 64 ? 1 : 0;
    for (int k = 1; k < bands; ++k) {
        int end = int(int64_t(2*k-trim)*h / (2*(bands-trim)));
        if (sweep && !slow_link && bands == 5) end = int(int64_t(3*k-1)*h / 13);
        if (six_bands) end = int(int64_t(h) * boundaries[k] / boundaries[6]);
        if (local) end = int(int64_t(h) * background_ends[k-1] / 100);
        if (patches) {
            int span = sweep ? sweep_rows_out : 24;
            end = (end+span/2)/span*span;
        }
        edges[k] = std::clamp(end, edges[k-1]+1, h-(bands-k));
    }
    edges[bands] = h;

    // Estimate bandwidth from real downloads. With a fast link, DMA the
    // final doubles directly into the caller's page-locked output array.
    // Start with direct copies so CPU expansion doesn't depress the
    // first bandwidth estimate. Sample the last sufficiently large band.
    int direct_bands = 0;
    if (pinned && (ws.download_rate == 0.0 || ws.download_rate >= 8.0))
        direct_bands = bands;
    else if (pinned && ws.download_rate >= 4.0)
        direct_bands = bands / 2;
    int first_direct = bands - direct_bands;
    float* inner = nullptr;
    auto* small = reinterpret_cast<float*>(ws.staging.address);
    constexpr size_t sample_bytes = 384 << 10;
    int sample_band = bands - 1;
    if (patches && ws.download_rate < 8.0) {
        while (sample_band > first_direct &&
               size_t(edges[sample_band+1]-edges[sample_band])*w*sizeof(double) < sample_bytes)
            --sample_band;
    }
    size_t sample = 0;
    int uploaded = 0;
    for (int band = 0; band < bands; ++band) {
        int row = edges[band];
        int rows = edges[band+1] - row;
        int finish = std::min(h, row + rows + 2*padding) * w;
        int count = finish - uploaded;
        if (count > 0 && packer && packer->window) {
            if (!packer->upload_slots(ws, device_input, uploaded, finish, cells)) {
                check(cudaStreamSynchronize(ws.download));
                check(cudaStreamSynchronize(ws.upload));
                return false;
            }
            check(cudaEventRecord(ws.uploaded, ws.upload));
            check(cudaStreamWaitEvent(ws.compute, ws.uploaded));
        } else if (count > 0) {
            // Upload the first half while the CPU packs the rest.
            // Aim for at least 384 KiB per transfer. Round the split to
            // a multiple of 64 cells to preserve alignment.
            int chunk = count*bytes >= (768 << 10) ? (count+127)/128*64 : count;
            if (sweep && count >= (1 << 17) && !slow_link) {
                if (bands == 5) chunk = band ? (count+127)/128*64 : (count+255)/256*64;
                else chunk = (count+191)/192*64;
            }
            if (sweep && !band && count > 131072 && slow_link)
                chunk = (count+255)/256*64;
            for (int offset = uploaded; offset < finish; offset += chunk) {
                int length = std::min(finish-offset, chunk);
                bool valid = packer ? packer->wait_for(offset+length)
                                    : pack_grid(input+offset, ws.staging.address+bytes*offset, length, use24);
                if (!valid) {
                    // Drain outstanding copies before the FP64 retry reuses storage.
                    check(cudaStreamSynchronize(ws.download));
                    check(cudaStreamSynchronize(ws.upload));
                    return false;
                }
                check(cudaMemcpyAsync(device_input + bytes*offset, ws.staging.address + bytes*offset,
                                      length*bytes, cudaMemcpyHostToDevice, ws.upload));
            }
            check(cudaEventRecord(ws.uploaded, ws.upload));
            check(cudaStreamWaitEvent(ws.compute, ws.uploaded));
            uploaded = finish;
        }

        if (local && band == bands - 1) {
            auto* data = reinterpret_cast<float*>((uintptr_t(device_output) + 15) & ~uintptr_t(15));
            // The final upload and the completion event for selection
            // protect the reads of both the input field and deposits.
            check(cudaStreamWaitEvent(ws.upload, ws.finished[0]));
            inner = evolve_sites(ws.upload, device_input, data, deposits, h, w, steps,
                                 float(dt), sites, triplets, overflow);
            check(cudaEventRecord(ws.uploaded, ws.upload));
        }
        if (check_sites && band == bands - 1) {
            auto* retry = reinterpret_cast<int*>(grid + 2 * cells);
            check_background<<<(check_sites + 7) / 8, 256, 0, ws.compute>>>(
                grid, coords, check_sites, h, w, use24, triplets, retry);
        }

        // Each sweep seeds both halos from the uploaded grid. With the
        // four-step path, earlier bands have already written [0,row+2*t)
        // at t remaining steps. Leave their boundary rows in place.
        int start = row;
        if (!sweep && band > 0) start += 2 * padding;
        int length = (row + rows + 2 * padding - start) * w;
        double* current = scratch;
        int stride = (h + 2 * padding) * (sweep ? sweep_stride(w) : w);
        double* next = scratch + stride;
        int left = steps;
        float* final_cells = nullptr;
        if (sweep) {
            // Each FP32 half starts at a float4 boundary. The last,
            // unpadded FP64 output needs only h rows.
            auto* initial = reinterpret_cast<float*>(scratch);
            auto* other = initial + stride;
            seed_band<<<(length + threads - 1) / threads, threads, 0, ws.compute>>>(
                grid, local ? nullptr : deposits, initial + start * sweep_stride(w), start * w, length, cells, use24, triplets,
                overflow, w);
            advance_patches(ws, current, reinterpret_cast<double*>(other), row, rows + 2 * padding, w,
                            steps, dt, local);
            int shortened = local ? bounded_groups(steps) : compact_groups(steps, dt);
            int groups = (steps + sweep_rounds - 1) / sweep_rounds - shortened;
            final_cells = (groups % 2 ? other : initial) + (row + padding) * sweep_stride(w);
        } else {
            seed_band<<<(length + threads - 1) / threads, threads, 0, ws.compute>>>(
                grid, deposits, current + start * w, start * w, length, cells, use24, triplets);
            if (patches) {
                advance_patches(ws, current, next, row, rows, w, steps, dt);
                int groups = (steps - 1) / 4;
                if (groups % 2) std::swap(current, next);
                left -= groups * 4;
            } else {
                while (left > 4) {
                    left -= 4;
                    int offset = band == 0 ? 0 : (row + 2 * left) * w;
                    int active = band == 0 && !circular ? rows + 2 * left : rows;
                    advance<4>(ws.compute, current + offset, next + offset, active, w, dt, circular,
                               nullptr, steps * dt <= 12.0);
                    std::swap(current, next);
                }
            }
            current += row * w;
        }
        auto finish_band = [&](auto* result) {
            if (sweep) {
                int count = rows * w;
                output_band<<<(count + threads - 1) / threads, threads, 0, ws.compute>>>(
                    final_cells, result, count, overflow, w);
                return;
            }
            switch (left) {
            case 1:
                advance<1>(ws.compute, current, result, rows, w, dt, circular, overflow);
                break;
            case 2:
                advance<2>(ws.compute, current, result, rows, w, dt, circular, overflow);
                break;
            case 3:
                advance<3>(ws.compute, current, result, rows, w, dt, circular, overflow);
                break;
            case 4:
                advance<4>(ws.compute, current, result, rows, w, dt, circular, overflow);
                break;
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
            bool measure = band == sample_band && ws.download_rate < 8.0 &&
                           count_out*sizeof(double) >= sample_bytes;
            if (measure) check(cudaEventRecord(ws.begin_copy, ws.download));
            int dest = ((row+padding)*w) % cells;
            int first = std::min(count_out, cells-dest);
            check(cudaMemcpyAsync(output+dest, full, first*sizeof(double),
                                  cudaMemcpyDeviceToHost, ws.download));
            if (first < count_out)
                check(cudaMemcpyAsync(output, full+first, (count_out-first)*sizeof(double),
                                      cudaMemcpyDeviceToHost, ws.download));
            if (measure) {
                check(cudaEventRecord(ws.end_copy, ws.download));
                sample = count_out*sizeof(double);
            }
        } else {
            int size = bytes*count_out;
            bool measure = !direct_bands && !sample && ws.download_rate < 8.0 &&
                           size_t(size) >= sample_bytes;
            if (measure) check(cudaEventRecord(ws.begin_copy, ws.download));
            check(cudaMemcpyAsync(ws.staging.address + bytes*row*w, packed, size,
                                  cudaMemcpyDeviceToHost, ws.download));
            if (measure) {
                check(cudaEventRecord(ws.end_copy, ws.download));
                sample = size;
            }
        }
        if (use24 && band == bands-1) {
            if (local) check(cudaStreamWaitEvent(ws.download, ws.uploaded));
            check(cudaMemcpyAsync(ws.staging.address + size_t(bytes)*cells, overflow, sizeof(int),
                                  cudaMemcpyDeviceToHost, ws.download));
        }
        check(cudaEventRecord(ws.finished[band], ws.download));
        // Post selection in time for the patch solve while the first
        // two background bands return to the host.
        if (local && band + 1 == bands_before_selection) finish_attention();
    }

    for (int band = 0; band < first_direct; ++band) {
        check(cudaEventSynchronize(ws.finished[band]));
        int start = edges[band] * w;
        int count = edges[band+1] * w - start;
        int dest = (start + padding*w) % cells;
        int first = std::min(count, cells-dest);
        expand_grid(ws.staging.address + bytes*start, output+dest, first, use24);
        if (first < count)
            expand_grid(ws.staging.address + bytes*(start+first), output, count-first, use24);
    }
    if (local) {
        check(cudaMemcpyAsync(small, inner, sites.count * inner_size * sizeof(float),
                              cudaMemcpyDeviceToHost, ws.download));
    }
    if (direct_bands) check(cudaStreamSynchronize(ws.download));
    if (local) overlay_sites(output, small, sites, h, w);
    if (sample) {
        float elapsed = 0;
        check(cudaEventElapsedTime(&elapsed, ws.begin_copy, ws.end_copy));
        if (elapsed > 0)
            ws.download_rate = std::max(ws.download_rate, sample / (elapsed * 1.e6));
    }
    if (use24) {
        int flag;
        std::memcpy(&flag, ws.staging.address + size_t(bytes)*cells, sizeof(int));
        if (flag) return false;
    }
    return true;
}

// For roughly isotropic particles, exponential weighting shifts the mean
// by variance * query. The expected squared shift is approximately
// variance^3 * ||M||_F^2 / d. Leave a margin above the repair floor of four.
// The estimate only selects a kernel. Both paths retain their error checks.
bool prefer_double_product(const double* p, int n, int d, double metric_norm2) {
    constexpr int samples = 128;
    double sample = 0;
    for (int i = 0; i < samples; ++i) {
        int row = (2*i+1)*n / (2*samples);
        #pragma omp simd reduction(+:sample)
        for (int j = 0; j < d; ++j) sample += p[row*d+j]*p[row*d+j];
    }
    double power = sample / (samples*d);
    if (power*power*power * metric_norm2 >= 5.0*d) return false;

    // Confirm against the whole matrix to account for shared offsets and
    // unrepresentative samples. Tensor eligibility limits d to 128.
    double sum[128] = {};
    double squares = 0;
    for (int i = 0; i < n; ++i) {
        #pragma omp simd reduction(+:squares)
        for (int j = 0; j < d; ++j) {
            double value = p[i*d+j];
            sum[j] += value;
            squares += value*value;
        }
    }
    double mean2 = 0;
    for (int j = 0; j < d; ++j) {
        double mean = sum[j]/n;
        mean2 += mean*mean;
    }
    double variance = (squares/n - mean2)/d;
    return mean2 + variance*variance*variance * metric_norm2/d < 5.0;
}

bool run(Workspace& ws, const double* host_p, const double* host_m, const double* host_grid,
         const int64_t* host_coords, double* out, double* host_energy,
         int particles, int d, int h, int w, int steps, double dt, bool pinned, bool allow_fast_path) {
    size_t metric = size_t(d) * d;
    size_t cells = size_t(h) * w;
    bool diffuse = steps > 0 && dt != 0.0;
    // Keep a full precision path for thin grids, long trajectories, and
    // steps outside the range used for the compact reaction calculation.
    bool compact = allow_fast_path && diffuse && steps <= 512 && dt > 0.0 && dt <= 0.25 &&
                   h >= 32 && w >= 32 && cells >= 65536;
    int bands = std::clamp(int((cells + 65535) / 65536), 2, 6);
    if (steps > h/5) bands = 1;
    // The four-step band kernel outputs 26 rows. The patch and sweep
    // dispatch below also check their own grid.y limits.
    if (compact && (h + 2*steps > 26 * 65535 || cells > INT32_MAX/4)) compact = false;
    size_t band_size = compact ? size_t(h + (bands == 1 ? 0 : 2*steps)) * sweep_stride(w) : 0;
    bool use24 = compact && cells >= (1 << 17);

    DepositBudget budget = deposit_budget(host_coords, host_grid, particles, h, w, compact, diffuse);
    double metric_norm2 = 0;
    #pragma omp simd reduction(+:metric_norm2)
    for (size_t i = 0; i < metric; ++i) metric_norm2 += host_m[i] * host_m[i];
    // For maximum particle norm R the absolute terms of a score sum to
    // at most R^2 ||M||_F / sqrt(d). Allow d^2 roundings and R for pooling.
    double factor = DBL_EPSILON * (double(d)*d + 4) * std::sqrt(metric_norm2 / d);

    bool shift = false, grouped = false;
    int width = direct_width(host_p, particles, d, metric_norm2, factor, budget.absolute, shift, grouped);
    // Keep the actual count for all host traffic and for deposits. Only
    // the Tensor Core path pads the device matrices to a full row tile.
    // The particle error check assumes at most two units of cancellation
    // by a negative input field. Compact grids enforce this while packing.
    // The same budget also covers small grids and zero updates.
    bool stable = !diffuse || (dt > 0.0 && dt <= 0.25 && steps <= 512 && steps*dt <= 12.0);
    bool tensor = allow_fast_path && stable && budget.proportional >= 0.5*deposit_limit &&
                  d >= 44 && d <= 128 && particles >= 768 && particles <= 65536 &&
                  metric_norm2 >= 0.09*metric && metric_norm2 <= 0.5625*metric &&
                  !prefer_double_product(host_p, particles, d, metric_norm2);
    float spread = 0.f;
    // Use the compact pair bitmap only when the score and grid
    // statistics favor selective refinement. The other Tensor Core
    // and FP64 paths keep their original, tighter precision checks.
    bool streamed = tensor && compact && steps * dt >= 0.3 && d >= 56 &&
                    particles >= 3072 && particles <= 16384 &&
                    diverse_keys(host_p, particles, d, metric_norm2, spread) &&
                    mixed_background(host_grid, cells);
    int n = tensor ? (particles+127)/128*128 : particles;
    size_t features = size_t(n) * d;
    size_t metric_space = tensor ? (metric+15)/16*16 : metric;
    // The three FP16 digits of each four-feature fragment occupy three uint2s.
    size_t digit_count = tensor ? size_t(n) * ((d+3)/4) * 3 : 0;

    // Reuse the larger of the tiled attention storage and both field buffers.
    // Limit the score tile to about 512 MiB even for large particle sets.
    int tile_rows = (64 << 20) / std::max(1, n);
    int rows = std::min(n, std::max(1, tile_rows / 128 * 128));
    bool fused = tensor || (allow_fast_path && !grouped && d >= warp && n >= 2048 &&
                            n%128 == 0 && d%8 == 0 && rows%128 == 0 && n <= 32*65535 &&
                            metric_norm2 <= double(d)*d);
    if (fused) width = 0;
    size_t attention = width ? size_t(width)*n : size_t(rows)*n + 1;
    // The FP64 retry stores key norms after the score and transpose buffers.
    if (!tensor && !width && !grouped) attention += n;
    if (grouped) attention = 0;  // Uses the original P and the sums array.
    if (streamed) {
        size_t panel = (d+31)/32*32;
        // Packed keys, query and key digits, partial output, two floats per
        // row and one selection bit per query-key pair. The final region
        // holds key norms, a second partial vector and two more floats
        // per row so two blocks can share a query, followed by sign
        // signatures and two direction histograms for the entire call.
        attention = 2*panel*n + n + size_t(n)*n/64 + (panel+4)*n/2 + direction_bins;
    } else if (fused) {
        attention += 15 + (tensor ? 2*digit_count + 5*n : features);
    }
    HotRegions sites{};
    bool concentrated = streamed && steps * dt >= 3. && dt >= .02 &&
                        repeated_sites(host_coords, particles, w, sites);
    bool background = concentrated && use24 && bands > 1 && pinned && steps < 128 &&
                      (ws.download_rate == 0. || ws.download_rate >= 8.) &&
                      use_sweeps(w, steps, dt) && h + 2 * steps <= 24 * 65535 &&
                      bounded_groups(steps) > 0 && dt >= .04 && dt <= .085 &&
                      2 * sites.count * region_size + 4 <= cells;
    // With deferred selection, the attention and field buffers are
    // both live at the start of the first background band.
    size_t split_offset = background ? attention : 0;
    size_t scratch = std::max(attention, split_offset + 2 * band_size);
    // Pad the overflow flag to keep the score matrix aligned.
    size_t fields = diffuse ? 2*cells : 0;
    if (compact || fused) fields += 128 / sizeof(double);
    // Vector loads in the temporal sweep need 16-byte alignment even
    // when an odd feature or metric count shifts the start of the field.
    size_t matrices = (streamed ? 2 : 3)*features + metric_space + size_t(3)*n;
    if (compact) fields += matrices % 2;
    // Leave the grid and its overflow flag intact until the last DMA.
    size_t host_grid_bytes = compact ? (use24 ? cells*3 + sizeof(int) : cells*4) : 0;
    size_t energy_offset = (host_grid_bytes + 63) / 64 * 64;
    bool stage_energy = use24 && particles > 0;
    size_t stage_bytes = stage_energy ? energy_offset + particles*sizeof(double) : host_grid_bytes;
    size_t key_offset = (stage_bytes + 63)/64*64;
    ws.reserve(matrices + fields + scratch,
               streamed ? key_offset + features*sizeof(int) : stage_bytes);
    auto execute = [&](UploadPacker* early_field, UploadPacker* early_features) {
        double* p = ws.data;
        double* m = p + features;
        double* q = m + metric_space;
        double* sums = q + features;
        // Streamed refinement deposits energy without materializing pooled vectors.
        double* energy = sums + (streamed ? 0 : features);
        auto* coords = reinterpret_cast<int64_t*>(energy + n);
        double* grid = reinterpret_cast<double*>(coords + size_t(2)*n);
        double* next = grid + (diffuse ? cells : 0);
        double* scores = grid + fields;
        cudaStream_t stream = ws.compute;
        // Clear the field while the first projections are queued. The upload
        // stream will also carry coordinates before the deposit.
        if (diffuse) check(cudaMemsetAsync(grid, 0, cells * sizeof(double), ws.upload));

        // Stagger the score strips so the early projections start sooner.
        // Each interior boundary ends at a full 128-row tile.
        // With few rows the launch overhead dominates the overlap.
        int uploads = 1;
        if (!streamed && !width && particles >= 2048) uploads = tensor ? 4 : 2;
        auto end_of_group = [&](int group) {
            if (group == uploads) return n;
            constexpr int cuts[] = {4, 7, 11};
            int tiles = tensor ? (n/128*cuts[group-1] + 8)/16 : (n/128)*3/5;
            return tiles * 128;
        };
        int first_upload = end_of_group(1);
        int* range_error = nullptr;
        if (compact || fused) {
            range_error = reinterpret_cast<int*>(grid + (diffuse ? 2*cells : 0));
            check(cudaMemsetAsync(range_error, 0, sizeof(int), stream));
        }
        PairData data{};
        int copied = std::min(particles, first_upload);
        if (streamed) {
            // Copy M and coordinates first. Each 64-word-aligned slice
            // overlaps conversion of the following slice on the host.
            int* host = reinterpret_cast<int*>(ws.staging.address + key_offset);
            data = pair_storage(scores, n, (d + 31) / 32 * 32);
            check(cudaMemsetAsync(data.directions + particles, 0,
                                  2 * direction_bins * sizeof(unsigned), stream));
            check(cudaMemcpyAsync(m, host_m, metric * sizeof(double), cudaMemcpyHostToDevice, stream));
            check(cudaMemcpyAsync(coords, host_coords, particles * 2 * sizeof(int64_t),
                                  cudaMemcpyHostToDevice, ws.upload));
            data.concentrated = concentrated;
            if (early_features && n <= v100_sms * 128) {
                int slice = UploadPacker::feature_rows(d);
                data.prefix = (n / 2 + slice - 1) / slice * slice;
            }
            upload_features(ws, early_features, host_p, host, data, p, q, m, particles, n, d,
                            spread, range_error);
        } else {
            check(cudaMemcpyAsync(p, host_p, size_t(copied) * d * sizeof(double), cudaMemcpyHostToDevice,
                                  stream));
        }
        if (!streamed && copied < first_upload) {
            check(cudaMemsetAsync(p + size_t(copied)*d, 0,
                                  size_t(first_upload-copied)*d*sizeof(double), stream));
        }
        if (!streamed) {
            check(cudaMemcpyAsync(m, host_m, metric * sizeof(double), cudaMemcpyHostToDevice, stream));
        }

        // Use the column-major cuBLAS view of row-major P and M to form Q = P M / sqrt(d).
        const double scale = 1.0 / std::sqrt(double(d));
        const double one = 1.0, zero = 0.0;
        int particle_blocks = (size_t(particles) + threads/warp - 1) / (threads/warp);
        double* extra = fused && !streamed ? scores + size_t(rows)*n + 16 : nullptr;
        TensorChecks bounds{};
        // With materialized weights, each block covers 64 queries. For a
        // 64-column panel switch to cuBLAS beyond 120 blocks on 80 V100 SMs.
        int panel = (d+15)/16*16;
        bool packed = tensor && !streamed && d <= 96 && (panel != 64 || n/64 <= 120);
        double* padded = nullptr;
        double* partials = nullptr;
        if (packed) {
            // The first half of the tile holds weights. The second half
            // holds padded features, if needed, and the partial vectors
            // for every row. Even 768 rows allow three 96-wide partitions
            // plus one padded copy of the features.
            int padding = panel != d;
            int capacity = rows / 2 / panel - padding;
            // Limit the cost of the final reduction while filling the SMs.
            int waves = panel == 64 ? 6 : 8;
            int target = (waves*80*64 + rows/2) / rows;
            bounds.partitions = std::clamp(target, 1, std::min(16, capacity));
            bounds.panel = panel;
            bounds.stride = n*panel;
            padded = scores + size_t(rows)*n/2;
            partials = padded + padding*bounds.stride;
            bounds.partials = partials;
        }
        if (tensor && !streamed) {
            // Aligned padding after the weight tile holds the two maxima
            // across all upload groups and the count of rows to repair.
            bounds.state = reinterpret_cast<TensorState*>(scores + size_t(rows)*n);
            bounds.squares = extra;
            // Reuse the score tile only after all value products have read it.
            bounds.repair_rows = reinterpret_cast<int*>(scores);
            bounds.repair_limit = n/8;
            bounds.queries = reinterpret_cast<QueryError*>(extra + n);
            bounds.precision_factor = factor / (2.0 * budget.proportional);
            check(cudaMemsetAsync(bounds.state, 0, sizeof(TensorState), stream));
            check(cudaMemsetAsync(bounds.squares, 0, n*sizeof(double), stream));
        }
        double* query_scale = tensor && !streamed ? extra + 3*n : nullptr;
        double* key_scale = tensor && !streamed ? query_scale + n : nullptr;
        auto* query_parts = tensor && !streamed ? reinterpret_cast<uint2*>(key_scale + n) : nullptr;
        auto* key_parts = tensor && !streamed ? query_parts + digit_count : nullptr;
        if (fused) check(cudaMemsetAsync(energy, 0, n*sizeof(double), stream));
        auto project = [&](int offset, int count) {
            const double* part = p + size_t(offset)*d;
            if (fused && !tensor) {
                // Project straight into feature-major Q, with adjacent particles
                // contiguous. Only the keys need a separate transpose.
                check(cublasDgemm(ws.blas, CUBLAS_OP_T, CUBLAS_OP_T, count, d, d,
                                  &scale, part, d, m, d, &zero, q+offset, n));
                dim3 blocks((d+31)/32, count/32);
                transpose_tile<<<blocks, dim3(32, 8), 0, stream>>>(part, extra+offset, n, d);
            } else {
                check(cublasDgemm(ws.blas, CUBLAS_OP_N, CUBLAS_OP_N, d, count, d,
                                  &scale, m, d, part, d, &zero, q+size_t(offset)*d, d));
                if (tensor && !streamed) {
                    pack_tensor_rows<true><<<count/16, 512, 0, stream>>>(
                        q, query_parts, query_scale, offset, n, d, bounds, range_error);
                    pack_tensor_rows<false><<<count/16, 512, 0, stream>>>(
                        p, key_parts, key_scale, offset, n, d, bounds, range_error);
                }
            }
        };
        if (!streamed && n > 0) project(0, first_upload);
        if (streamed) {
            if (data.prefix) check(cudaStreamWaitEvent(stream, ws.finished[2]));
            check(cudaEventRecord(ws.uploaded, ws.upload));
            check(cudaStreamWaitEvent(stream, ws.uploaded));
            auto apply = [&](auto panel_width) {
                stream_attention<decltype(panel_width)::value>(
                    stream, data, particles, n, range_error, coords, grid, w);
            };
            if (d <= 64)
                apply(std::integral_constant<int, 64>{});
            else if (d <= 96)
                apply(std::integral_constant<int, 96>{});
            else
                apply(std::integral_constant<int, 128>{});
        } else if (width) {
            const double* keys = grouped ? p : scores;
            if (!grouped)
                transpose_features<<<(n+threads-1)/threads, threads, 0, stream>>>(p, scores, n, d, width);
            switch (width) {
                case 2: pool_narrow<2>(stream, keys, q, sums, energy, n, d, shift, grouped); break;
                case 4: pool_narrow<4>(stream, keys, q, sums, energy, n, d, shift, grouped); break;
                case 8: pool_narrow<8>(stream, keys, q, sums, energy, n, d, shift, grouped); break;
                case 12: pool_narrow<12>(stream, keys, q, sums, energy, n, d, shift, grouped); break;
                case 16: pool_narrow<16>(stream, keys, q, sums, energy, n, d, shift, grouped); break;
                case 20: pool_narrow<20>(stream, keys, q, sums, energy, n, d, shift, grouped); break;
                case 24: pool_narrow<24>(stream, keys, q, sums, energy, n, d, shift, grouped); break;
                case 28: pool_narrow<28>(stream, keys, q, sums, energy, n, d, shift, grouped); break;
                case 32: pool_narrow<32>(stream, keys, q, sums, energy, n, d, shift, grouped); break;
            }
        } else if (n > 0) {
            auto* largest_norm2 = reinterpret_cast<unsigned long long*>(scores + size_t(rows)*n);
            if (!tensor) check(cudaMemsetAsync(largest_norm2, 0, sizeof(*largest_norm2), stream));
            auto score = [&](int key, int keys, int query, int queries, double* dest) {
                if (tensor) {
                    dim3 blocks(keys/64, queries/32);
                    // Each strip starts on a 128-row and 128-key boundary.
                    // In packed storage each key advances 64 words in its panel.
                    auto launch = [&](auto clip, auto compact_weights) {
                        constexpr bool encode = decltype(compact_weights)::value;
                        double* tile = encode ? scores + (dest-scores-key)/2 + 32*key : dest;
                        tensor_weights<decltype(clip)::value, encode><<<blocks, 128, 0, stream>>>(
                            query_parts + query, key_parts + key, query_scale + query, key_scale + key,
                            tile, energy + query, bounds.squares + query, n, d, range_error, particles-key);
                    };
                    auto stripe = [&](auto clip) {
                        if (packed) launch(clip, std::true_type{});
                        else launch(clip, std::false_type{});
                    };
                    if (key+keys > particles) stripe(std::true_type{});
                    else stripe(std::false_type{});
                    return;
                }
                if (fused) {
                    dim3 blocks(keys/64, queries/64);
                    weighted_product<<<blocks, 128, 0, stream>>>(
                        q+query, extra+key, dest, energy+query, n, d, range_error);
                    return;
                }
                check(cublasDgemm(ws.blas, CUBLAS_OP_T, CUBLAS_OP_N, keys, queries, d,
                                  &one, p+size_t(key)*d, d, q+size_t(query)*d, d, &zero, dest, n));
            };
            // Complete the upper-left rectangle of available queries and
            // keys. Each later group adds one column strip and one row strip.
            int leading = 0;
            for (int group = 1; group < uploads; ++group) {
                int current = end_of_group(group);
                int finish = end_of_group(group + 1);
                int done = std::min(rows, leading);
                int added = std::min(rows, current) - done;
                if (done) score(leading, current-leading, 0, done, scores + leading);
                if (added) score(0, current, done, added, scores + size_t(done)*n);
                size_t offset = size_t(current)*d;
                int copy_end = std::min(particles, finish);
                check(cudaMemcpyAsync(p + offset, host_p + offset, size_t(copy_end-current)*d*sizeof(double),
                                      cudaMemcpyHostToDevice, ws.upload));
                if (finish > copy_end) {
                    check(cudaMemsetAsync(p + size_t(copy_end)*d, 0,
                                          size_t(finish-copy_end)*d*sizeof(double), ws.upload));
                }
                check(cudaEventRecord(ws.uploaded, ws.upload));
                check(cudaStreamWaitEvent(stream, ws.uploaded));
                project(current, finish-current);
                leading = current;
            }
            if (!tensor) {
                check_scale<<<particle_blocks, threads, 0, stream>>>(
                    p, n, d, factor, budget.absolute, largest_norm2, range_error, scores + attention - n);
            }
            const double* values = p;
            if (packed && panel != d) {
                pad_values<<<n/8, dim3(32, 8), 0, stream>>>(p, padded, d, panel);
                values = padded;
            }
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
                if (packed) {
                    auto* weights = reinterpret_cast<unsigned*>(scores);
                    auto* output = partials + size_t(base)*panel;
                    dim3 blocks(count/64, bounds.partitions);
                    switch (panel) {
                        case 48: pool_values<48, 128><<<blocks, 128, 0, stream>>>(weights, values, output, n); break;
                        case 64: pool_values<64, 128><<<blocks, 128, 0, stream>>>(weights, values, output, n); break;
                        case 80: pool_values<80, 256><<<blocks, 256, 0, stream>>>(weights, values, output, n); break;
                        case 96: pool_values<96, 256><<<blocks, 256, 0, stream>>>(weights, values, output, n); break;
                    }
                } else {
                    check(cublasDgemm(ws.blas, CUBLAS_OP_N, CUBLAS_OP_N, d, count, n,
                                      &one, p, d, scores, n, &zero, sums+first, d));
                }
                if (!tensor) {
                    refine_pool<<<count, threads, 0, stream>>>(
                        largest_norm2, scores, sums+first, energy+base, p+first, p, m, n, d,
                        metric_norm2, factor, budget, scores + attention - n, base);
                }
            }
        }

        if (diffuse && !streamed) {
            if (particles > 0) {
                check(cudaMemcpyAsync(coords, host_coords, size_t(particles)*2*sizeof(int64_t),
                                      cudaMemcpyHostToDevice, ws.upload));
            }
            check(cudaEventRecord(ws.uploaded, ws.upload));
            check(cudaStreamWaitEvent(stream, ws.uploaded));
        }
        if (n > 0 && !streamed) {
            deposit<<<particle_blocks, threads, 0, stream>>>(
                sums, coords, energy, diffuse ? grid : nullptr, particles, d, w, bounds, range_error);
        }
        if (tensor && !streamed) {
            // Allow at most one eighth of the rows to use individual repair.
            // The list uses one row of the score tile. Up to 129 doubles
            // per block fit in 86 more rows even for 768 particles.
            unsigned blocks = std::max(512u, bounds.repair_limit);
            double* partial = scores + n;
            split_rows<<<blocks, warp*repair_warps, 0, stream>>>(
                p, q, partial, particles, d, bounds, range_error);
            constexpr int rows_per_block = threads/warp;
            unsigned groups = (bounds.repair_limit + rows_per_block-1) / rows_per_block;
            finish_rows<<<groups, threads, 0, stream>>>(
                partial, coords, energy, diffuse ? grid : nullptr, w, bounds,
                blocks, factor, budget, range_error);
        }
        auto download_energy = [&]() {
            // The wait captures this record before band zero reuses the event.
            // Evolving the grid and returning the energy can then overlap.
            check(cudaEventRecord(ws.finished[0], stream));
            check(cudaStreamWaitEvent(ws.download, ws.finished[0]));
            check(cudaMemcpyAsync(ws.staging.address + energy_offset, energy, particles*sizeof(double),
                                  cudaMemcpyDeviceToHost, ws.download));
        };
        auto finish_attention = [&]() {
            auto finish = [&](auto width) {
                constexpr int dim = decltype(width)::value;
                constexpr int groups = dim == 96 ? 8 : 4;
                finish_pairs<dim, groups><<<particles, 32 * groups, 0, stream>>>(
                    data.values, q, energy, data, n, d, particles, range_error);
            };
            if (d <= 64) finish(std::integral_constant<int, 64>{});
            else if (d <= 96) finish(std::integral_constant<int, 96>{});
            else finish(std::integral_constant<int, 128>{});
            if (stage_energy) download_energy();
        };
        if (streamed) {
            if (!background) finish_attention();
        } else if (stage_energy) {
            download_energy();
        }
        if (!diffuse) {
            std::memcpy(out, host_grid, cells * sizeof(double));
        } else if (!compact) {
            evolve_double(stream, host_grid, out, grid, next, h, w, steps, dt);
        } else {
            auto evolve = [&](UploadPacker* packer) {
                return evolve_bands(ws, host_grid, out, grid, reinterpret_cast<float*>(next),
                                    scores + split_offset, h, w, steps, dt, bands, use24, pinned,
                                    packer, coords, streamed ? particles : 0, sites, background,
                                    finish_attention);
            };
            bool success = evolve(early_field);
            if (!success) {
                // A range or precision check requested a full-precision retry.
                check(cudaStreamSynchronize(stream));
                return false;
            }
        }
        check(cudaGetLastError());
        if (stage_energy) {
            // The last completed download covers both the energy and range flag.
            std::memcpy(host_energy, ws.staging.address + energy_offset, particles*sizeof(double));
            return true;
        }
        check(cudaMemcpyAsync(host_energy, energy, particles * sizeof(double), cudaMemcpyDeviceToHost, stream));
        int retry = 0;
        // The 24-bit grid path checks this flag after downloading its last band.
        if (range_error && !use24)
            check(cudaMemcpyAsync(&retry, range_error, sizeof(int), cudaMemcpyDeviceToHost, stream));
        check(cudaStreamSynchronize(stream));
        if (retry) return false;
        if (!diffuse) {
            for (int i = 0; i < particles; ++i)
                out[host_coords[2*i] * w + host_coords[2*i+1]] += host_energy[i];
        }
        return true;
    };
    if (use24 && (streamed || (bands > 1 && (cells >= 16*features || cells >= (1 << 20))))) {
        int* keys = streamed ? reinterpret_cast<int*>(ws.staging.address + key_offset) : nullptr;
        // Packed downloads use the same host buffer as the input.
        // Recycle only when every band will go directly to its output.
        bool direct = pinned && (ws.download_rate == 0. || ws.download_rate >= 8.);
        bool recycle = !ws.staging.registered && direct && steps >= 48 &&
                       cells >= UploadPacker::grid_slots * UploadPacker::grid_cells;
        // Enough diffusion attenuates the input rounding. Restrict shorter
        // runs to the bounded background and exact-site schedule.
        bool long_sweep = !streamed && bands > 1 && use_sweeps(w, steps, dt) && steps >= 128;
        bool use_triplets = recycle && (long_sweep || background) &&
                            steps*dt >= 6.4 && steps*dt <= 10.56;
        return team_run(host_grid, ws.staging.address, cells, host_p, keys,
                        streamed ? particles*d : 0, d, recycle, use_triplets, execute);
    }
    return execute(nullptr, nullptr);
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
