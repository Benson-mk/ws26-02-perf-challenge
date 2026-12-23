#pragma once

// Streamed attention implementation included by kernel.cu after the
// common warp reductions and Volta TensorTile primitives.

// Estimate squared scores and the effective rank of the key distribution.
// The streamed tail relies on many independent contributions. Coherent
// low-rank inputs and flat scores go through the more precise paths.
bool diverse_keys(const double* p, int n, int d, double metric_norm2, float& spread) {
    constexpr int samples = 128;
    double dot2 = 0., power = 0., norm_product = 0.;
    double means[128] = {};
    for (int i = 0; i < samples; ++i) {
        const double* u = p + ((2 * i + 1) * n / (2 * samples)) * d;
        const double* v = p + ((i * 104729 + 31) % n) * d;
        double a = 0., b = 0., dot = 0.;
        #pragma omp simd reduction(+ : a, b, dot)
        for (int j = 0; j < d; ++j) {
            a += u[j] * u[j];
            b += v[j] * v[j];
            dot += u[j] * v[j];
            means[j] += u[j] + v[j];
        }
        dot2 += dot * dot;
        power += a + b;
        norm_product += a * b;
    }
    power /= 2 * samples * d;
    spread = float(std::sqrt(power));
    double common = 0.;
    #pragma omp simd reduction(+ : common)
    for (int j = 0; j < d; ++j) common += means[j] * means[j];
    common /= 4 * samples * samples * d;
    return common < 0.018 * power && norm_product > 0 && dot2 * d < 4. * norm_product &&
           power * power * metric_norm2 >= 11.5 * d;
}

// A persistent negative background can cancel a diffused deposit. Look
// at adjacent cells as well as the average to detect smooth regions.
bool mixed_background(const double* grid, size_t cells) {
    constexpr int samples = 256;
    double sum = 0., square = 0.;
    for (int i = 0; i < samples; ++i) {
        // Vary the position within each stratum to avoid sampling a
        // single column when the stride is a whole number of rows.
        int location = i * samples + (i * 149 + 79) % samples;
        size_t first = location * (cells / 8) / (samples * samples) * 8;
        double local = 0.;
        #pragma omp simd reduction(+ : local)
        for (int j = 0; j < 8; ++j) local += grid[first + j];
        sum += local;
        square += local * local;
    }
    return sum > -0.15 * (8 * samples) && square <= .25 * 64 * samples;
}

// A pocket of negative values near a deposit can cause cancellation
// even when the global mean looks safe. Check a 5 by 6 neighborhood
// per particle once all bands of the fresh input have been uploaded.
__global__ void check_background(const float* grid, const int64_t* coords, int count,
                                 int h, int w, bool use24, int triplets, int* invalid) {
    int i = (blockIdx.x * blockDim.x + threadIdx.x) / warp;
    if (i >= count) return;
    int lane = threadIdx.x % warp;
    float value = 0.f;
    if (lane < 30) {
        int y = int(coords[2 * i]) + lane / 6 - 2;
        int x = int(coords[2 * i + 1]) + lane % 6 - 2;
        if (y < 0) y += h;
        if (x < 0) x += w;
        if (y >= h) y -= h;
        if (x >= w) x -= w;
        int cell = y * w + x;
        if (use24) {
            value = float(read_grid(reinterpret_cast<const unsigned char*>(grid), cell, triplets));
        } else {
            value = grid[cell];
        }
    }
    for (int k = 16; k > 0; k >>= 1) value += __shfl_down_sync(0xffffffff, value, k);
    if (!lane && value < -.82f * 30.f) atomicExch(invalid, 1);
}

// Use the smaller refinement margin only when every occupied site
// aggregates many energies. A sample can miss isolated particles.
struct HotRegions {
    static constexpr int limit = 16;
    int cells[limit];
    int count;
};

bool repeated_sites(const int64_t* coords, int particles, int width, HotRegions& sites) {
    constexpr int capacity = 2 * HotRegions::limit;
    int cells[capacity] = {};
    int counts[capacity] = {};
    int occupied = 0;
    for (int i = 0; i < particles; ++i) {
        int position = coords[2 * i] * width + coords[2 * i + 1];
        unsigned slot = (unsigned(position) * 2654435761u) >> 27;
        while (counts[slot] && cells[slot] != position) slot = (slot + 1) % capacity;
        if (!counts[slot]) {
            if (++occupied > HotRegions::limit) return false;
            sites.cells[occupied - 1] = position;
            cells[slot] = position;
        }
        ++counts[slot];
    }
    for (int count : counts)
        if (count && count < 64) return false;
    sites.count = occupied;
    return true;
}

// Convert the whole row and record the squared key length during upload.
__global__ void expand_norms(const int* __restrict__ input, double* __restrict__ output,
                              float* norms, unsigned* directions, int first, int count, int d) {
    int local = (blockIdx.x * blockDim.x + threadIdx.x) / warp;
    int lane = threadIdx.x % warp;
    if (local >= count) return;
    int row = first + local;
    float sum = 0.f;
    float projection = 0.f;
    #pragma unroll
    for (int j = 0; j < 128; j += warp) {
        if (j + lane < d) {
            int k = row * d + j + lane;
            double x = double(input[k]) / feature_scale;
            output[k] = x;
            sum += float(x) * float(x);
            projection += float(x);
        }
    }
    #pragma unroll
    for (int step = 16; step > 0; step /= 2) sum += __shfl_down_sync(0xffffffff, sum, step);
    unsigned signs = __ballot_sync(0xffffffff, projection < 0.f);
    if (!lane) {
        norms[row] = sum;
        directions[row] = signs;
    }
}

// Independent contributions can become coherent when many keys point
// in the same direction. Screen all rows, even those outside the CPU
// sample. Exact repetitions always share both projections.
constexpr unsigned direction_bits = 14;
constexpr unsigned direction_bins = 1u << direction_bits;
constexpr unsigned direction_limit = 16;

// Each warp handles 16 queries and streams 32 keys at a time. Every key
// contributes to the Tensor Core tail or the FP64 sum. One bit per
// pair records which keys need refinement in the second pass.
constexpr int v100_sms = 80;
constexpr float pilot_ratio = 3.35f / 2.95f;

struct PairData {
    bool concentrated;
    float* norms;  // Reused for the first segment's peak after sorting.
    float* secondary;
    float2* extra_stats;
    unsigned* directions;
    int tiles_per_block;
    int prefix;  // Rows ready for attention while the remaining features upload.
    uint4* query;
    uint4* key;
    float* bias;
    int* values;
    const int64_t* coords;
    double* deposits;
    int width;
    float* tail;
    float* mass;
    unsigned* bitmap;
};

__device__ __forceinline__ uint2 low_words(uint4 value) { return make_uint2(value.x, value.y); }

__device__ __forceinline__ uint2 high_words(uint4 value) { return make_uint2(value.z, value.w); }

__device__ __forceinline__ unsigned half_pair(float a, float b) {
    __half2 pair = __floats2half2_rn(a, b);
    return __half_as_ushort(pair.x) | (unsigned(__half_as_ushort(pair.y)) << 16);
}

// Interleave four-row groups across the two eight-feature halves of a
// 16-column panel. This also lets a warp read a fragment transposed.
__device__ __forceinline__ int stripe(int row, int vector) { return row ^ ((vector & 1) << 2); }

template<int dim>
__global__ void prepare_pairs(const double* __restrict__ p, const double* __restrict__ q, PairData data,
                              int length, int d, float spread, int* invalid, int begin) {
    int lane = threadIdx.x % warp;
    int row = begin + (blockIdx.x * blockDim.x + threadIdx.x) / warp;
    constexpr int vectors = dim / 8;
    // Rank complete batches by decreasing key norm, breaking ties by
    // row number. Interleave batches so that large scores raise the
    // running peak early. The last partial batch stays in input order.
    constexpr int batch = 64;
    int sorted = row;
    if (row < length / batch * batch) {
        int start = row / batch * batch;
        float own = data.norms[row];
        int earlier = 0;
        #pragma unroll
        for (int i = 0; i < batch; i += warp) {
            int pos = start + i + lane;
            float other = data.norms[pos];
            unsigned mask = __ballot_sync(0xffffffff, other > own || (other == own && pos < row));
            earlier += __popc(mask);
        }
        // The two early blocks need disjoint ranges of immediately
        // usable keys. Interleave each half of the prefix separately.
        int from = data.prefix, stop = length;
        if (row < data.prefix) {
            int half = data.prefix / 2;
            from = row < half ? 0 : half;
            stop = from + half;
        }
        sorted = from + earlier * ((stop - from) / batch) + (row - from) / batch;
    }
    float q2 = 0.f;
    float p2 = 0.f;
    float max_key = 0.f;
    float max_query = 0.f;
    #pragma unroll
    for (int which = 0; which < 2; ++which) {
        const double* matrix = which ? q : p;
        uint4* buffer = which ? data.query : data.key;
        unsigned digits[4] = {}, remainder[4] = {};
        if (lane < vectors) {
            #pragma unroll
            for (int pair = 0; pair < 4; ++pair) {
                int col = lane * 8 + pair * 2;
                float a = col < d ? float(matrix[row * d + col]) : 0.f;
                float b = col + 1 < d ? float(matrix[row * d + col + 1]) : 0.f;
                if (which) {
                    q2 += a * a + b * b;
                    max_query = fmaxf(max_query, fmaxf(fabsf(a), fabsf(b)));
                    constexpr float alpha = .125f;
                    constexpr float conversion = 0x1.715476p+0f / (1.f + alpha * alpha);
                    a *= conversion;
                    b *= conversion;
                } else {
                    {
                        int x = col < d ? __double2int_rn(p[row * d + col] * feature_scale) : 0;
                        int y = col + 1 < d ? __double2int_rn(p[row * d + col + 1] * feature_scale) : 0;
                        *reinterpret_cast<int2*>(data.values + sorted * dim + col) = make_int2(x, y);
                    }
                    p2 += a * a + b * b;
                    max_key = fmaxf(max_key, fmaxf(fabsf(a), fabsf(b)));
                }
                __half2 first = __floats2half2_rn(a, b);
                float2 approx = __half22float2(first);
                digits[pair] = __half_as_ushort(first.x) | (unsigned(__half_as_ushort(first.y)) << 16);
                // With h the nearest half and r=x-h, use (h, alpha*x+r/alpha).
                // Taking the dot product cancels both linear errors, leaving
                // a product of residuals plus second-component rounding.
                constexpr float scale = .125f;
                constexpr float inverse = 8.f;
                remainder[pair] = half_pair(scale * a + inverse * (a - approx.x),
                                            scale * b + inverse * (b - approx.y));
            }
            int position = which ? row : sorted;
            int group = which ? 16 : 32;
            int index = which ? (row % 16) ^ ((row & 8) >> 1) : position % 32;
            int dest = (position / group) * (2 * vectors * group) + lane * group + stripe(index, lane);
            buffer[dest] = make_uint4(digits[0], digits[1], digits[2], digits[3]);
            buffer[dest + vectors * group] =
                make_uint4(remainder[0], remainder[1], remainder[2], remainder[3]);
        }
    }
    #pragma unroll
    for (int k = 8; k > 0; k >>= 1) {
        q2 += __shfl_xor_sync(0xffffffff, q2, k);
        p2 += __shfl_xor_sync(0xffffffff, p2, k);
        max_key = fmaxf(max_key, __shfl_xor_sync(0xffffffff, max_key, k));
        max_query = fmaxf(max_query, __shfl_xor_sync(0xffffffff, max_query, k));
    }
    if (!lane) {
        // Estimate the log2 score spread from the query length and
        // sampled feature RMS. Scaling weights relative to 2.95 standard
        // deviations leaves the light contributions in FP16 range.
        constexpr float log2e = 0x1.715476p+0f;
        data.bias[row] = fminf(37.f, 2.95f * log2e * spread * sqrtf(q2));
        if (row < length) {
            auto* directions = data.directions;
            auto* histogram = directions + length;
            unsigned signs = directions[row];
            unsigned lo = signs & (direction_bins - 1);
            unsigned hi = signs >> (32 - direction_bits);
            unsigned a = atomicAdd(histogram + lo, 1u);
            unsigned b = atomicAdd(histogram + direction_bins + hi, 1u);
            if (a >= direction_limit - 1 || b >= direction_limit - 1) atomicExch(invalid, 1);
        }
        if (row < length && !(p2 <= 256.f && q2 <= 130.f && max_key < 8.f && max_query <= 4.5f &&
                              max_key * max_key < .5f * p2 && max_query * max_query < .5f * q2))
            atomicExch(invalid, 1);
    }
}

// B is a four-key slice of eight consecutive value features.
__device__ __forceinline__ void mix_values(TensorTile& sum, uint2 a, uint2 b) {
    asm volatile("mma.sync.aligned.m8n8k4.row.row.f32.f16.f16.f32 "
                 "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};"
                 : "+f"(sum.value[0]), "+f"(sum.value[1]), "+f"(sum.value[2]), "+f"(sum.value[3]),
                   "+f"(sum.value[4]), "+f"(sum.value[5]), "+f"(sum.value[6]), "+f"(sum.value[7])
                 : "r"(a.x), "r"(a.y), "r"(b.x), "r"(b.y));
}

// For each register pair, exchange the off-diagonal entries of a two-lane
// submatrix. The two lanes then have disjoint query rows and all the keys.
__device__ __forceinline__ uint2 gather_row(unsigned lo, unsigned hi, int lane) {
    bool second = lane & 2;
    unsigned other = __shfl_xor_sync(0xffffffff, second ? lo : hi, 2);
    return second ? make_uint2(other, hi) : make_uint2(lo, other);
}

template<int dim, int warps, bool partial, bool prefetch>
__device__ __forceinline__ void stream_range(PairData data, int particles, int n, float gap, int* invalid,
                                        int block, int first, int end) {
    constexpr int vectors = dim / 8;
    constexpr int key_words = 2 * 32 * vectors;
    // Alternate the current and prefetched key tiles. With eight warps
    // at width 128, hold half of each query in registers to fit 48 KiB.
    constexpr int shared_vectors = (dim == 128 && warps == 8) ? 8 : vectors;
    constexpr int query_words = 16 * shared_vectors;
    constexpr int tiles = prefetch ? 2 : 1;
    __shared__ uint4 cache[warps * query_words + tiles * key_words];
    int lane = threadIdx.x % warp;
    int group = threadIdx.x / warp;
    int row_start = 16 * (block * warps + group);
    uint4* queries = cache + group * query_words;
    uint4* keys = cache + warps * query_words;
    #pragma unroll
    for (int i = lane; i < query_words; i += warp) queries[i] = data.query[row_start * 2 * vectors + i];

    int upper = (lane >> 2) & 4;
    int input_row = (lane & 3) + upper + 2 * (lane & 4);
    int input_key = (lane & 3) + upper + (lane & 8);
    int first_row = row_start + input_row - (lane & 2);
    int first_key = (lane & 2) + (lane & 8);
    float base[2] = {data.bias[first_row], data.bias[first_row + 2]};
    float peak[2] = {-1.e30f, -1.e30f};
    bool combine = data.prefix && row_start < data.prefix && first == data.prefix;
    if (combine) {
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            int row = first_row + 2 * i;
            peak[i] = fmaxf(data.norms[row], data.extra_stats[row].x);
        }
    }
    // Avoid selecting the whole first tile before seeing a high score.
    // Mark rows whose measured peak falls well below this estimate
    // for dense refinement. All cutoffs here are in base-two log space.
    float pilot[2] = {base[0] * pilot_ratio, base[1] * pilot_ratio};
    // Narrower score distributions leave more keys near the cutoff.
    // Increase the FP64 margin as the spread shrinks. Sites known to
    // receive many particles can use the smaller fixed margin.
    // On shorter panels retain one upper bound per query instead of
    // computing the maximum pilot adjustment for every 32 keys.
    float margin[2], ceiling[2];
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        float adjusted = gap - base[i] * (1.5f / 2.95f);
        if constexpr (dim <= 96)
            ceiling[i] = pilot[i] + (data.concentrated ? 0.f : base[i] * (0.2f / 2.95f));
        float repeated = 9.45f - fminf(1.f, fmaxf(0.f, (base[i] - 12.f) * .25f));
        margin[i] = data.concentrated ? repeated : fmaxf(11.2f, fminf(15.4f, adjusted - .35f));
    }
    constexpr int keep = prefetch ? vectors : 4;
    uint4 residual[keep];
    const uint4* low = data.query + row_start * 2 * vectors + 16 * vectors;
    #pragma unroll
    for (int f = 0; f < keep; ++f) residual[f] = low[f * 16 + stripe(input_row ^ ((input_row & 8) >> 1), f)];
    constexpr int extra = vectors - shared_vectors;
    uint4 high[extra ? extra : 1];
    #pragma unroll
    for (int f = shared_vectors; f < vectors; ++f) {
        int qi = f * 16 + stripe(input_row ^ ((input_row & 8) >> 1), f);
        high[f - shared_vectors] = data.query[row_start * 2 * vectors + qi];
    }
    float total[2] = {};
    TensorTile output[dim / 16] = {};
    if constexpr (prefetch) {
        #pragma unroll
        for (int i = threadIdx.x; i < key_words; i += warps * warp) keys[i] = data.key[first * 2 * vectors + i];
    }
    constexpr int per_lane = key_words / (warps * warp);
    static_assert(per_lane * warps * warp == key_words);
    for (int start = first; start < end; start += 32) {
        uint4 lookahead[per_lane];
        if constexpr (prefetch) {
            // Keep the loads unconditional. The last iteration rereads
            // the final valid tile and its prefetched copy is discarded.
            int next = min(end - 32, start + 32) * 2 * vectors;
            #pragma unroll
            for (int j = 0; j < per_lane; ++j)
                lookahead[j] = data.key[next + threadIdx.x + j * warps * warp];
        } else {
            __syncthreads();
            #pragma unroll
            for (int i = threadIdx.x; i < key_words; i += warps * warp)
                keys[i] = data.key[start * 2 * vectors + i];
        }
        __syncthreads();
        TensorTile dot[2] = {};
        #pragma unroll
        for (int f = 0; f < vectors; ++f) {
            int qi = f * 16 + stripe(input_row ^ ((input_row & 8) >> 1), f);
            uint4 q = f < shared_vectors ? queries[qi] : high[f - shared_vectors];
            uint4 r = f < keep ? residual[f] : __ldg(low + qi);
            #pragma unroll
            for (int tile = 0; tile < 2; ++tile) {
                int ki = f * 32 + stripe(input_key, f) + tile * 16;
                uint4 p = keys[ki];
                uint4 s = keys[ki + 32 * vectors];
                dot[tile].add(low_words(q), low_words(p));
                dot[tile].add(high_words(q), high_words(p));
                dot[tile].add(low_words(r), low_words(s));
                dot[tile].add(high_words(r), high_words(s));
            }
        }

        unsigned selected[2] = {};
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            // Use the peak through the previous tile so refinement
            // can start without waiting for this tile's reduction.
            float floor = pilot[i];
            if constexpr (dim <= 96) {
                floor = fminf(ceiling[i], fmaxf(pilot[i], peak[i] + 1.35f));
            } else if (!data.concentrated) {
                // Raise the estimate only as the measured peak approaches it.
                float headroom = fmaxf(0.f, peak[i] - floor + 1.35f);
                floor += fminf(base[i] * (0.2f / 2.95f), headroom);
            }
            float cutoff = fminf(base[i], fmaxf(peak[i], floor) - margin[i]);
            float best = peak[i];
            float subtotal = 0.f;
            #pragma unroll
            for (int tile = 0; tile < 2; ++tile) {
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    int idx = 2 * i + (k & 1) + 2 * (k & 2);
                    float value = dot[tile].value[idx];
                    int key = start + first_key + tile * 16 + (k & 1) + 2 * (k & 2);
                    if (partial && key >= particles) value = -1.e30f;
                    bool choose = value >= cutoff;
                    selected[i] |= unsigned(choose) << (tile * 16 + (k & 1) + 2 * (k & 2));
                    float weight;
                    // The cutoff caps light weights at 2^15. Suppress
                    // selected entries before the exponential.
                    float exponent = choose ? -1.e30f : value + (15.f - base[i]);
                    asm("ex2.approx.ftz.f32 %0,%1;" : "=f"(weight) : "f"(exponent));
                    best = fmaxf(best, value);
                    subtotal += weight;
                    dot[tile].value[idx] = weight;
                }
            }
            best = fmaxf(best, __shfl_xor_sync(0xffffffff, best, 2));
            best = fmaxf(best, __shfl_xor_sync(0xffffffff, best, 8));
            peak[i] = best;
            total[i] += subtotal;
        }
        // Merge each query's selection bits from the four participating lanes.
        uint2 combined = gather_row(selected[0], selected[1], lane);
        unsigned bits = (combined.x | combined.y << 2) << (lane & 8);
        bits |= __shfl_xor_sync(0xffffffff, bits, 8);
        if (!(lane & 8)) data.bitmap[row_start * (n / 32) + (input_row / 4) * (n / 32 * 4) + start / 32 * 4 + input_row % 4] = bits;

        #pragma unroll
        for (int tile = 0; tile < 2; ++tile) {
            uint2 pair[2];
            #pragma unroll
            for (int k = 0; k < 2; ++k) {
                float* weights = dot[tile].value + k * 4;
                pair[k] = gather_row(half_pair(weights[0], weights[1]),
                                     half_pair(weights[2], weights[3]), lane);
            }
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                uint2 own = pair[k % 2];
                uint2 other = make_uint2(__shfl_xor_sync(0xffffffff, own.x, 8),
                                         __shfl_xor_sync(0xffffffff, own.y, 8));
                // Consume each lane's local eight keys first, then the
                // exchanged ones. The same bit permutes the matching values.
                uint2 weight = k < 2 ? own : other;
                #pragma unroll
                for (int f = 0; f < dim / 16; ++f) {
                    int vector = 2 * f + ((lane & 8) >> 3);
                    int row = tile * 16 + ((k * 4) ^ (lane & 8)) + (lane & 3);
                    int idx = vector * 32 + stripe(row, vector);
                    uint2 values = reinterpret_cast<const uint2*>(keys)[2 * idx + upper / 4];
                    mix_values(output[f], weight, values);
                }
            }
        }
        if constexpr (prefetch) {
            // Other warps may still be reading the current tile.
            // The barrier at the start of the next tile publishes this one.
            int next_tile = ((start - first) / 32 + 1) % 2;
            keys = cache + warps * query_words + next_tile * key_words;
            #pragma unroll
            for (int j = 0; j < per_lane; ++j) keys[threadIdx.x + j * warps * warp] = lookahead[j];
        }
    }

    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        int row = first_row + 2 * i;
        float sum = total[i];
        sum += __shfl_xor_sync(0xffffffff, sum, 2);
        sum += __shfl_xor_sync(0xffffffff, sum, 8);
        if (!(lane & 10)) {
            if (first) {
                if (combine) {
                    float2 previous = data.extra_stats[row];
                    peak[i] = fmaxf(peak[i], previous.x);
                    sum += previous.y;
                }
                data.extra_stats[row] = make_float2(peak[i], sum);
            } else {
                data.norms[row] = peak[i];
                data.mass[row] = sum;
            }
            if (row < particles && !(peak[i] < 86.f)) atomicExch(invalid, 1);
        }
        #pragma unroll
        for (int f = 0; f < dim / 16; ++f) {
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                int index = row * dim + f * 16 + first_key + 4 * j;
                float* p = output[f].value + 2 * i + 4 * j;
                auto* address = reinterpret_cast<float2*>((first ? data.secondary : data.tail) + index);
                float2 pair = make_float2(p[0], p[1]);
                if (combine) {
                    float2 old = *address;
                    pair.x += old.x;
                    pair.y += old.y;
                }
                *address = pair;
            }
        }
    }
}

template<int dim, int warps, bool partial, bool prefetch, bool split>
__global__ __launch_bounds__(32*warps, prefetch ? 1 : 3)
void stream_pairs(PairData data, int particles, int n, float gap, int* invalid) {
    if constexpr (!split) {
        stream_range<dim, warps, partial, prefetch>(data, particles, n, gap, invalid, blockIdx.x, 0, n);
        return;
    }
    int tiles = n / 32;
    int index = blockIdx.x * data.tiles_per_block;
    int stop = min(index + data.tiles_per_block, n/(warps*16)*tiles);
    while (index < stop) {
        int query = index/tiles;
        int offset = index - query*tiles;
        int count = min(stop - index, tiles - offset);
        stream_range<dim, warps, partial, prefetch>(data, particles, n, gap, invalid,
                                   query, 32 * offset, 32 * (offset + count));
        __syncthreads();
        index += count;
    }
}

// Two blocks per 128 queries each score half the available keys.
// In the second launch the early blocks finish their own keys and
// take the first quarter of a later group's keys to balance the work.
// Since prefix >= n/2, each later group has exactly one such partner.
template<int dim, bool partial, bool first_pass>
__global__ __launch_bounds__(256, 1)
void square_pairs(PairData data, int particles, int n, float gap, int* invalid) {
    int index = blockIdx.x;
    int half = data.prefix / 2;
    if constexpr (first_pass) {
        int begin = index % 2 * half;
        stream_range<dim, 8, partial, true>(data, particles, n, gap, invalid,
                                             index / 2, begin, begin + half);
    } else {
        int paired = data.prefix / 128;
        int first = index < paired ? data.prefix : half;
        int end = n;
        int passes = index + paired < n / 128 ? 2 : 1;
        #pragma unroll 1
        for (int pass = 0; pass < passes; ++pass) {
            stream_range<dim, 8, partial, true>(data, particles, n, gap, invalid, index, first, end);
            __syncthreads();
            index += paired;
            first = 0;
            end = half;
        }
    }
}

template<int dim>
void first_square(cudaStream_t stream, PairData data, int particles, int n, int* invalid) {
    float gap = 23.f + .5f * log2f(float(n) / 8192.f);
    square_pairs<dim, false, true><<<data.prefix / 64, 256, 0, stream>>>(data, particles, n, gap, invalid);
}

// One block compacts one row's bitmap. Groups of 8 or 16 lanes
// reevaluate the selected dot products and pool in FP64, using the
// fixed-point features. A weak peak or list overflow selects all keys.
template<int dim, int warps>
__global__ __launch_bounds__(32 * warps, dim == 128 ? 7 : (warps == 4 ? 8 : 4))
void finish_pairs(const int* __restrict__ p, const double* __restrict__ q,
                  double* __restrict__ energy, PairData data, int n, int d, int particles,
                  int* invalid) {
    constexpr int lanes = dim == 64 ? 8 : 16;
    constexpr int pack = dim % (lanes * 4) == 0 ? 4 : 2;
    constexpr int width = dim / lanes;
    constexpr int parallel = warp / lanes;
    int lane = threadIdx.x % warp;
    int group = threadIdx.x / warp;
    int row = blockIdx.x;
    double query[width], pool[width] = {};
    #pragma unroll
    for (int j = 0; j < width; ++j) {
        int f = pack * (lane % lanes + lanes * (j / pack)) + j % pack;
        // Keep keys as integers for the inner loop. Scale the query once
        // and scale each partial pooled sum at the end of the block.
        query[j] = f < d ? q[row * d + f] * (dim > 64 ? 0x1.71547652b82fep-28 : 0x1p-28) : 0.;
    }
    const unsigned* bitmap = data.bitmap + (row / 4) * (n / 32 * 4) + row % 4;
    constexpr int limit = 4096;
    __shared__ unsigned short selected[limit];
    __shared__ unsigned count;
    if (!threadIdx.x) count = 0;
    __syncthreads();
    for (int tile = threadIdx.x; tile < n / 32; tile += warp * warps) {
        unsigned mask = bitmap[4 * tile];
        if (mask) {
            unsigned next = atomicAdd(&count, __popc(mask));
            while (mask && next < limit) {
                selected[next++] = 32 * tile + __ffs(mask) - 1;
                mask &= mask - 1;
            }
        }
    }
    __syncthreads();
    // A dense row can skip the list and pool all keys directly.
    int tiles = n / 32;
    // Every prefix launch leaves two accumulators per row. With the
    // linear schedule, a second block contributes only across a tile cut.
    int first_tile = row / 128 * tiles;
    bool split = data.prefix || (data.tiles_per_block &&
                 first_tile / data.tiles_per_block != (first_tile + tiles - 1) / data.tiles_per_block);
    float2 stats = split ? data.extra_stats[row] : make_float2(-1.e30f, 0.f);
    float pilot = data.bias[row] * pilot_ratio;
    bool dense = count > limit || fmaxf(data.norms[row], stats.x) < pilot - 2.1f;
    unsigned work = dense ? particles : count;
    double mass = 0.;
    // For longer key vectors, overlap the next loads with this dot.
    // Inactive lanes read the valid first key and get zero weight.
    auto load_keys = [&](int batch, int (&key)[width]) {
        int i = batch + lane / lanes;
        int col = i < work ? (dense ? i : int(selected[i])) : 0;
        #pragma unroll
        for (int j = 0; j < width; j += pack) {
            const int* source = p + col * dim + pack * (lane % lanes) + lanes * j;
            if constexpr (pack == 4) {
                int4 value = *reinterpret_cast<const int4*>(source);
                key[j] = value.x;
                key[j + 1] = value.y;
                key[j + 2] = value.z;
                key[j + 3] = value.w;
            } else {
                int2 value = *reinterpret_cast<const int2*>(source);
                key[j] = value.x;
                key[j + 1] = value.y;
            }
        }
    };
    int ahead[width];
    if constexpr (dim > 64) load_keys(group * parallel, ahead);
    constexpr int batches = dim == 64 ? 2 : 1;
    #pragma unroll batches
    for (int batch = group * parallel; batch < work; batch += warps * parallel) {
        int i = batch + lane / lanes;
        int key[width];
        if constexpr (dim > 64) {
            #pragma unroll
            for (int j = 0; j < width; ++j) key[j] = ahead[j];
            load_keys(batch + warps * parallel, ahead);
        } else {
            load_keys(batch, key);
        }
        double score = 0.;
        #pragma unroll
        for (int j = 0; j < width; ++j) score += query[j] * key[j];
        #pragma unroll
        for (int k = lanes / 2; k > 0; k >>= 1) score += __shfl_xor_sync(0xffffffff, score, k);
        double weight;
        if constexpr (dim > 64) {
            // The wide paths multiply the query by log2(e) once.
            // Separate the nearest integer and add it to the binary32
            // exponent. The fractional result is always near one.
            double whole = score + 0x1.8p52;
            int shift = __double2loint(whole);
            float frac = float(score - (whole - 0x1.8p52));
            float power;
            asm("ex2.approx.ftz.f32 %0,%1;" : "=f"(power) : "f"(frac));
            unsigned delta = unsigned(max(-90, min(90, shift))) << 23;
            weight = __uint_as_float(__float_as_uint(power) + delta);
        } else {
            // Scores above 86 in log2 units request a retry. The lower
            // clamp bounds the exponential on negligible negative terms.
            // Reduce in FP64 so only the fraction in [-0.5, 0.5] is
            // rounded to float for the hardware base-two exponential.
            double z = fmin(fmax(score, -61.), 61.) * 0x1.71547652b82fep+0;
            double whole = z + 0x1.8p52;
            float frac = float(z - (whole - 0x1.8p52));
            double factor = __hiloint2double((1023 + __double2loint(whole)) << 20, 0);
            float power;
            asm("ex2.approx.ftz.f32 %0,%1;" : "=f"(power) : "f"(frac));
            weight = factor * double(power);
        }
        if (i >= work) weight = 0.;
        mass += weight;
        #pragma unroll
        for (int j = 0; j < width; ++j) pool[j] += weight * key[j];
    }

    __shared__ double partial[warps][dim + 1];
    #pragma unroll
    for (int step = lanes; step < warp; step *= 2) {
        mass += __shfl_xor_sync(0xffffffff, mass, step);
        #pragma unroll
        for (int j = 0; j < width; ++j) pool[j] += __shfl_xor_sync(0xffffffff, pool[j], step);
    }
    if (lane < lanes) {
        #pragma unroll
        for (int j = 0; j < width; ++j) {
            int f = pack * (lane + lanes * (j / pack)) + j % pack;
            partial[group][f] = pool[j] / feature_scale;
        }
    }
    if (!lane) partial[group][dim] = mass;
    __syncthreads();
    if (group) return;
    double total = 0.;
    double scale = dense ? 0. : exp2(double(data.bias[row]) - 15.);
    double light = (double(data.mass[row]) + stats.y) * scale;
    #pragma unroll
    for (int j = 0; j < warps; ++j) total += partial[j][dim];
    total += light;
    double norm = 0.;
    #pragma unroll
    for (int j = 0; j < dim / warp; ++j) {
        int f = j * warp + lane;
        int index = row * dim + f;
        double tail = data.tail[index];
        if (split) tail += data.secondary[index];
        double value = scale * tail;
        #pragma unroll
        for (int k = 0; k < warps; ++k) value += partial[k][f];
        if (f < d) norm += value * value;
    }
    norm = warp_reduce<false>(norm);
    if (!lane) {
        // The streamed result needs both a substantial pooled norm
        // and at least 40% of its mass in the refined entries.
        double value = norm / (total * total);
        if (!(total > 0. && light < .6 * total && value > 3. && value <= 256.)) {
            atomicExch(invalid, 1);
            return;
        }
        energy[row] = value;
        int64_t pos = data.coords[2 * row] * data.width + data.coords[2 * row + 1];
        atomicAdd(data.deposits + pos, value);
    }
}

// The first preparation can reorder a key anywhere within the final panel.
// Carry the original uploads in the space reserved for the later light sum.
PairData pair_storage(double* scratch, int n, int dim) {
    PairData data{};
    data.values = reinterpret_cast<int*>(scratch);
    data.query = reinterpret_cast<uint4*>(scratch + n * dim / 2);
    data.key = data.query + n * dim / 4;
    data.bias = reinterpret_cast<float*>(data.key + n * dim / 4);
    data.mass = data.bias + n;
    data.tail = data.mass + n;
    data.bitmap = reinterpret_cast<unsigned*>(data.tail + n * dim);
    data.norms = reinterpret_cast<float*>(data.bitmap + n*n/32);
    data.secondary = data.norms + n;
    data.extra_stats = reinterpret_cast<float2*>(data.secondary + n * dim);
    // Keep the direction tables live while the prefix writes partials.
    data.directions = reinterpret_cast<unsigned*>(data.extra_stats + n);
    return data;
}

template<int dim>
void stream_attention(cudaStream_t stream, PairData& data, int particles, int n,
                      int* invalid, const int64_t* coords, double* deposits, int width) {
    float gap = 23.f + .5f * log2f(float(n) / 8192.f);
    data.coords = coords;
    data.deposits = deposits;
    data.width = width;
    // Each 8-warp block covers 128 queries. Above one full V100
    // wave, give every SM about the same number of 32-key tiles.
    data.tiles_per_block = 0;
    if (data.prefix) {
        if (particles == n)
            square_pairs<dim, false, false><<<n / 128, 256, 0, stream>>>(data, particles, n, gap, invalid);
        else
            square_pairs<dim, true, false><<<n / 128, 256, 0, stream>>>(data, particles, n, gap, invalid);
    } else if (n > v100_sms * 128 && dim > 64) {
        int tiles = n / 32;
        int all = tiles * (n/128);
        data.tiles_per_block = (all + v100_sms - 1) / v100_sms;
        int blocks = (all + data.tiles_per_block - 1) / data.tiles_per_block;
        if (particles == n)
            stream_pairs<dim, 8, false, true, true>
                <<<blocks, 256, 0, stream>>>(data, particles, n, gap, invalid);
        else
            stream_pairs<dim, 8, true, true, true>
                <<<blocks, 256, 0, stream>>>(data, particles, n, gap, invalid);
    } else {
        auto launch = [&](auto size, auto mode) {
            constexpr int groups = decltype(size)::value;
            constexpr bool prefetch = decltype(mode)::value;
            int blocks = n / (groups * 16);
            if (particles == n)
                stream_pairs<dim, groups, false, prefetch, false>
                    <<<blocks, 32 * groups, 0, stream>>>(data, particles, n, gap, invalid);
            else
                stream_pairs<dim, groups, true, prefetch, false>
                    <<<blocks, 32 * groups, 0, stream>>>(data, particles, n, gap, invalid);
        };
        constexpr std::integral_constant<int, 4> four{};
        constexpr std::integral_constant<int, 8> eight{};
        if (n > v100_sms * 128 && n <= v100_sms * 192)
            launch(four, std::false_type{});
        else if (dim == 96 || n <= v100_sms * 64)
            launch(four, std::true_type{});
        else
            launch(eight, std::true_type{});
    }
}
