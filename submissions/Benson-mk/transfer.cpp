#include "transfer.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <immintrin.h>
#include <omp.h>

namespace {

// Each vector iteration reads two cache lines. Request the upcoming
// one-use doubles without competing with cached upload slots for L3.
// On cached uploads, end includes subsequent slots in the same array.
inline void prefetch_input(const double* input, int i, int end, int ahead = 96) {
    if (end - i >= ahead + 16) {
        __builtin_prefetch(input + i + ahead, 0, 0);
        __builtin_prefetch(input + i + ahead + 8, 0, 0);
    }
}

// Exclude the half-unit that could round to +2 in signed fixed point.
constexpr double input_limit = 2.0 - 0.5 / input_scale;

bool pack_one(double value, unsigned char* out) {
    if (!(std::abs(value) < input_limit)) return false;
    int scaled = int(std::nearbyint(value * input_scale));
    std::memcpy(out, &scaled, 3);
    return true;
}

double unpack_one(const unsigned char* in) {
    unsigned code = 0;
    std::memcpy(&code, in, 3);
    unsigned magnitude = code & compact_mask;
    if (!magnitude) return 0.0;
    unsigned bits = ((magnitude << 6) + compact_bias) | ((code & compact_sign) << 8);
    float value;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
}

}  // namespace

// Encode 16 triples as 32 words. Two 21-bit values occupy the high
// bits and the third, at twice the scale, occupies both 11-bit fields.
bool pack_triplets(const double* input, unsigned char* buffer, int count, int remaining) {
    __m128i seen_a = {}, seen_b = {}, seen_c = {};
    auto center = _mm256_set1_pd(1048576.);
    auto unit = _mm256_set1_pd(triplet_scale);
    auto mask = _mm_set1_epi32(2047);
    int end = count / 48 * 48;
    for (int i = 0; i < end; i += 48) {
        // This iteration consumes six cache lines. Request each pair once.
        prefetch_input(input, i, remaining, 64);
        prefetch_input(input, i + 16, remaining, 64);
        prefetch_input(input, i + 32, remaining, 64);
        auto* out = reinterpret_cast<__m128i*>(buffer + i / 48 * 128);
        #pragma GCC unroll 4
        for (int j = 0; j < 4; ++j) {
            const double* block = input + i + 4*j;
            __m256d x = _mm256_loadu_pd(block);
            __m256d y = _mm256_loadu_pd(block + 16);
            __m256d z = _mm256_loadu_pd(block + 32);
            __m128i a = _mm256_cvtpd_epi32(_mm256_fmadd_pd(x, unit, center));
            __m128i b = _mm256_cvtpd_epi32(_mm256_fmadd_pd(y, unit, center));
            __m128i c = _mm256_cvtpd_epi32(_mm256_fmadd_pd(
                z, _mm256_set1_pd(2 * triplet_scale), _mm256_set1_pd(2097152.)));
            seen_a = _mm_max_epu32(seen_a, a);
            seen_b = _mm_max_epu32(seen_b, b);
            seen_c = _mm_max_epu32(seen_c, c);
            _mm_store_si128(out + j, _mm_or_si128(_mm_slli_epi32(a, 11), _mm_and_si128(c, mask)));
            _mm_store_si128(out + 4 + j, _mm_or_si128(_mm_slli_epi32(b, 11), _mm_srli_epi32(c, 11)));
        }
    }
    // Unsigned comparison rejects negative codes and the INT_MIN sentinel.
    __m128i seen = _mm_max_epu32(_mm_max_epu32(seen_a, seen_b), _mm_srli_epi32(seen_c, 1));
    if (!_mm_testz_si128(seen, _mm_set1_epi32(-2097152))) return false;
    auto* tail = buffer + end / 48 * 128;
    for (int i = end; i < count; ++i) {
        if (!pack_one(input[i], tail + 3*(i-end))) return false;
    }
    return true;
}

bool pack_grid(const double* input, unsigned char* buffer, int count, bool use24, bool cached, int remaining) {
    if (!use24) {
        auto* packed = reinterpret_cast<float*>(buffer);
        double peak = 0;
        #pragma omp parallel for simd num_threads(4) reduction(max:peak)
        for (int i = 0; i < count; ++i) {
            peak = std::max(peak, std::abs(input[i]));
            packed[i] = float(input[i]);
        }
        return peak <= 2.0;
    }

    // Align the first streaming store. Advancing one element moves three
    // bytes, so five times the starting offset cancels it modulo sixteen.
    int first = std::min(count, int(5 * uintptr_t(buffer) % 16));
    int end = count - (count-first) % 16;
    for (int i = 0; i < first; ++i)
        if (!pack_one(input[i], buffer+3*i)) return false;

    // Rotate each 12-byte group into position during the shuffle so
    // three word blends suffice to fill the three output vectors.
    const __m128i keep[4] = {
        _mm_setr_epi8(0,1,2,4,5,6,8,9,10,12,13,14,-1,-1,-1,-1),
        _mm_setr_epi8(5,6,8,9,10,12,13,14,-1,-1,-1,-1,0,1,2,4),
        _mm_setr_epi8(10,12,13,14,-1,-1,-1,-1,0,1,2,4,5,6,8,9),
        _mm_setr_epi8(-1,-1,-1,-1,0,1,2,4,5,6,8,9,10,12,13,14)
    };
    auto convert = [&](int start, int stop) {
        __m128i peaks[4] = {};
        for (int i = start; i < stop; i += 16) {
            if (cached) prefetch_input(input, i, remaining);
            __m128i group[4];
            #pragma GCC unroll 4
            for (int j = 0; j < 4; ++j) {
                __m256d x = _mm256_loadu_pd(input+i+4*j);
                __m256d scaled = _mm256_mul_pd(x, _mm256_set1_pd(input_scale));
                __m128i packed = _mm256_cvtpd_epi32(scaled);
                peaks[j] = _mm_max_epu32(peaks[j], _mm_abs_epi32(packed));
                group[j] = _mm_shuffle_epi8(packed, keep[j]);
            }
            // Join four 12-byte groups into three aligned 16-byte stores.
            auto* out = reinterpret_cast<__m128i*>(buffer+3*i);
            __m128i a = _mm_blend_epi32(group[0], group[1], 0b1000);
            __m128i b = _mm_blend_epi32(group[1], group[2], 0b1100);
            __m128i c = _mm_blend_epi32(group[2], group[3], 0b1110);
            if (cached) {
                _mm_store_si128(out, a);
                _mm_store_si128(out+1, b);
                _mm_store_si128(out+2, c);
            } else {
                _mm_stream_si128(out, a);
                _mm_stream_si128(out+1, b);
                _mm_stream_si128(out+2, c);
            }
        }
        if (!cached) _mm_sfence();
        // Reject magnitudes >= 2^23. Unsigned maxima also catch the
        // INT_MIN result of an invalid or overflowing conversion.
        for (auto peak : peaks)
            if (!_mm_testz_si128(peak, _mm_set1_epi32(-8388608))) return false;
        return true;
    };
    int invalid = 0;
    if (omp_in_parallel()) {
        invalid = !convert(first, end);
    } else {
        #pragma omp parallel num_threads(4) reduction(|:invalid)
        {
            int worker = omp_get_thread_num();
            int team = omp_get_num_threads();
            int groups = (end - first) / 16;
            int start = first + (groups * worker / team) * 16;
            int stop = first + (groups * (worker + 1) / team) * 16;
            invalid |= !convert(start, stop);
        }
    }
    for (int i = end; i < count; ++i)
        if (!pack_one(input[i], buffer+3*i)) return false;
    return !invalid;
}

void expand_grid(const unsigned char* buffer, double* output, int count, bool use24) {
    if (!use24) {
        const auto* packed = reinterpret_cast<const float*>(buffer);
        #pragma omp parallel for simd num_threads(4)
        for (int i = 0; i < count; ++i) output[i] = packed[i];
        return;
    }

    // Use unaligned 16-byte loads for each 12-byte group. Leave enough bytes
    // for the last load, then decode the remaining elements individually.
    int first = std::min(count, int((-uintptr_t(output) / sizeof(double)) % 4));
    int end = first + std::max(0, (count-first-2)/4) * 4;
    const __m128i expand = _mm_setr_epi8(0,1,2,-1, 3,4,5,-1, 6,7,8,-1, 9,10,11,-1);
    #pragma omp parallel if(!omp_in_parallel()) num_threads(4)
    {
        #pragma omp for schedule(static) nowait
        for (int i = first; i < end; i += 4) {
            __m128i bytes = _mm_loadu_si128(reinterpret_cast<const __m128i*>(buffer+3*i));
            __m128i code = _mm_shuffle_epi8(bytes, expand);
            __m128i sign = _mm_slli_epi32(_mm_and_si128(code, _mm_set1_epi32(compact_sign)), 8);
            __m128i mag = _mm_and_si128(code, _mm_set1_epi32(compact_mask));
            __m128i bits = _mm_add_epi32(_mm_slli_epi32(mag, 6), _mm_set1_epi32(compact_bias));
            bits = _mm_andnot_si128(_mm_cmpeq_epi32(mag, _mm_setzero_si128()), bits);
            __m128 values = _mm_castsi128_ps(_mm_or_si128(bits, sign));
            _mm256_stream_pd(output+i, _mm256_cvtps_pd(values));
        }
        _mm_sfence();
    }
    for (int i = 0; i < first; ++i) output[i] = unpack_one(buffer+3*i);
    for (int i = end; i < count; ++i) output[i] = unpack_one(buffer+3*i);
}

// The pinned staging pointer and every slice start are 16-byte aligned.
// Fence each producer's non-temporal stores before uploading its slice.
void pack_features(const double* input, int* packed, int count, bool cached, int remaining) {
    auto convert = [&](int i) {
        for (int k = 0; k < 16; k += 4) {
            __m256d values = _mm256_loadu_pd(input + i + k);
            __m256d scaled = _mm256_mul_pd(values, _mm256_set1_pd(feature_scale));
            __m128i digits = _mm256_cvtpd_epi32(scaled);
            auto* out = reinterpret_cast<__m128i*>(packed + i + k);
            if (cached) _mm_store_si128(out, digits);
            else _mm_stream_si128(out, digits);
        }
    };
    int end = count / 16 * 16;
    if (cached) {
        for (int i = 0; i < end; i += 16) {
            prefetch_input(input, i, remaining);
            convert(i);
        }
    } else {
        #pragma omp parallel num_threads(4)
        {
            #pragma omp for schedule(static) nowait
            for (int i = 0; i < end; i += 16) convert(i);
            _mm_sfence();
        }
    }
    for (int i = end; i < count; ++i)
        packed[i] = _mm_cvtsd_si32(_mm_set_sd(input[i] * feature_scale));
}
