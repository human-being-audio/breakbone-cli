// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <thread>
#include <vector>

// MSVC never defines __FMA__, but /arch:AVX2 enables FMA along with AVX2.
#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
#define BREAKBONE_USE_AVX2 1
#endif

#if defined(__APPLE__)
#include <Accelerate/Accelerate.h>
#elif defined(BREAKBONE_USE_AVX2)
#include <immintrin.h>
#elif defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace bb::ml {

// Row-major C[M, N] = alpha * op(A) * op(B) + beta * C.
inline void sgemm(bool transA, bool transB, int M, int N, int K, float alpha, const float* A, int lda, const float* B,
                  int ldb, float beta, float* C, int ldc) noexcept {
    if (M <= 0 || N <= 0 || K <= 0)
        return;
#if defined(__APPLE__)
    cblas_sgemm(CblasRowMajor, transA ? CblasTrans : CblasNoTrans, transB ? CblasTrans : CblasNoTrans, M, N, K, alpha,
                A, lda, B, ldb, beta, C, ldc);
#else
    if (beta == 0.0f) {
        for (int i = 0; i < M; ++i)
            std::fill_n(C + static_cast<std::size_t>(i) * static_cast<std::size_t>(ldc), N, 0.0f);
    } else if (beta != 1.0f) {
        for (int i = 0; i < M; ++i) {
            float* row = C + static_cast<std::size_t>(i) * static_cast<std::size_t>(ldc);
            for (int j = 0; j < N; ++j)
                row[j] *= beta;
        }
    }

#if defined(BREAKBONE_USE_AVX2)
    if (!transA && !transB) {
        constexpr int kBlock = 64;
        for (int k0 = 0; k0 < K; k0 += kBlock) {
            const int kEnd = std::min(K, k0 + kBlock);
            for (int i = 0; i < M; ++i) {
                float* cRow = C + static_cast<std::size_t>(i) * static_cast<std::size_t>(ldc);
                const float* aRow = A + static_cast<std::size_t>(i) * static_cast<std::size_t>(lda);
                for (int k = k0; k < kEnd; ++k) {
                    const float aVal = alpha * aRow[k];
                    const __m256 va = _mm256_set1_ps(aVal);
                    const float* bRow = B + static_cast<std::size_t>(k) * static_cast<std::size_t>(ldb);
                    int j = 0;
                    for (; j + 16 <= N; j += 16) {
                        __m256 c0 = _mm256_loadu_ps(cRow + j);
                        __m256 c1 = _mm256_loadu_ps(cRow + j + 8);
                        c0 = _mm256_fmadd_ps(va, _mm256_loadu_ps(bRow + j), c0);
                        c1 = _mm256_fmadd_ps(va, _mm256_loadu_ps(bRow + j + 8), c1);
                        _mm256_storeu_ps(cRow + j, c0);
                        _mm256_storeu_ps(cRow + j + 8, c1);
                    }
                    for (; j + 8 <= N; j += 8) {
                        __m256 c0 = _mm256_loadu_ps(cRow + j);
                        c0 = _mm256_fmadd_ps(va, _mm256_loadu_ps(bRow + j), c0);
                        _mm256_storeu_ps(cRow + j, c0);
                    }
                    for (; j < N; ++j)
                        cRow[j] += aVal * bRow[j];
                }
            }
        }
        return;
    }
    if (!transA && transB) {
        for (int i = 0; i < M; ++i) {
            const float* aRow = A + static_cast<std::size_t>(i) * static_cast<std::size_t>(lda);
            float* cRow = C + static_cast<std::size_t>(i) * static_cast<std::size_t>(ldc);
            for (int j = 0; j < N; ++j) {
                const float* bRow = B + static_cast<std::size_t>(j) * static_cast<std::size_t>(ldb);
                __m256 acc = _mm256_setzero_ps();
                int k = 0;
                for (; k + 8 <= K; k += 8)
                    acc = _mm256_fmadd_ps(_mm256_loadu_ps(aRow + k), _mm256_loadu_ps(bRow + k), acc);
                alignas(32) float tmp[8];
                _mm256_store_ps(tmp, acc);
                float sum = (tmp[0] + tmp[1]) + (tmp[2] + tmp[3]) + (tmp[4] + tmp[5]) + (tmp[6] + tmp[7]);
                for (; k < K; ++k)
                    sum += aRow[k] * bRow[k];
                cRow[j] += alpha * sum;
            }
        }
        return;
    }
#elif defined(__aarch64__)
    // Same loop order as the AVX2 path: row updates for A * B, dot products for A * B^T.
    if (!transA && !transB) {
        constexpr int kBlock = 64;
        for (int k0 = 0; k0 < K; k0 += kBlock) {
            const int kEnd = std::min(K, k0 + kBlock);
            for (int i = 0; i < M; ++i) {
                float* cRow = C + static_cast<std::size_t>(i) * static_cast<std::size_t>(ldc);
                const float* aRow = A + static_cast<std::size_t>(i) * static_cast<std::size_t>(lda);
                for (int k = k0; k < kEnd; ++k) {
                    const float aVal = alpha * aRow[k];
                    const float* bRow = B + static_cast<std::size_t>(k) * static_cast<std::size_t>(ldb);
                    int j = 0;
                    for (; j + 8 <= N; j += 8) {
                        vst1q_f32(cRow + j, vfmaq_n_f32(vld1q_f32(cRow + j), vld1q_f32(bRow + j), aVal));
                        vst1q_f32(cRow + j + 4, vfmaq_n_f32(vld1q_f32(cRow + j + 4), vld1q_f32(bRow + j + 4), aVal));
                    }
                    for (; j < N; ++j)
                        cRow[j] += aVal * bRow[j];
                }
            }
        }
        return;
    }
    if (!transA && transB) {
        for (int i = 0; i < M; ++i) {
            const float* aRow = A + static_cast<std::size_t>(i) * static_cast<std::size_t>(lda);
            float* cRow = C + static_cast<std::size_t>(i) * static_cast<std::size_t>(ldc);
            for (int j = 0; j < N; ++j) {
                const float* bRow = B + static_cast<std::size_t>(j) * static_cast<std::size_t>(ldb);
                float32x4_t acc0 = vdupq_n_f32(0.0f);
                float32x4_t acc1 = vdupq_n_f32(0.0f);
                int k = 0;
                for (; k + 8 <= K; k += 8) {
                    acc0 = vfmaq_f32(acc0, vld1q_f32(aRow + k), vld1q_f32(bRow + k));
                    acc1 = vfmaq_f32(acc1, vld1q_f32(aRow + k + 4), vld1q_f32(bRow + k + 4));
                }
                float sum = vaddvq_f32(vaddq_f32(acc0, acc1));
                for (; k < K; ++k)
                    sum += aRow[k] * bRow[k];
                cRow[j] += alpha * sum;
            }
        }
        return;
    }
#endif

    // Portable fallback for any transpose combination.
    for (int i = 0; i < M; ++i) {
        float* cRow = C + static_cast<std::size_t>(i) * static_cast<std::size_t>(ldc);
        for (int j = 0; j < N; ++j) {
            float sum = 0.0f;
            for (int k = 0; k < K; ++k) {
                const float av = transA ? A[static_cast<std::size_t>(k) * static_cast<std::size_t>(lda) +
                                            static_cast<std::size_t>(i)]
                                        : A[static_cast<std::size_t>(i) * static_cast<std::size_t>(lda) +
                                            static_cast<std::size_t>(k)];
                const float bv = transB ? B[static_cast<std::size_t>(j) * static_cast<std::size_t>(ldb) +
                                            static_cast<std::size_t>(k)]
                                        : B[static_cast<std::size_t>(k) * static_cast<std::size_t>(ldb) +
                                            static_cast<std::size_t>(j)];
                sum += av * bv;
            }
            cRow[j] += alpha * sum;
        }
    }
#endif
}

// Y[rows, outDim] = X[rows, inDim] * W[outDim, inDim]^T + bias[outDim] (optional).
inline void linear(const float* x, const float* w, const float* bias, float* y, int rows, int inDim,
                   int outDim) noexcept {
    sgemm(false, true, rows, outDim, inDim, 1.0f, x, inDim, w, inDim, 0.0f, y, outDim);
    if (bias != nullptr) {
        for (int r = 0; r < rows; ++r) {
            float* dst = y + static_cast<std::size_t>(r) * static_cast<std::size_t>(outDim);
            for (int c = 0; c < outDim; ++c)
                dst[c] += bias[c];
        }
    }
}

inline float silu(float x) noexcept { return x / (1.0f + std::exp(-x)); }
inline float sigmoid(float x) noexcept { return 1.0f / (1.0f + std::exp(-x)); }

inline void layerNorm(const float* x, const float* weight, const float* bias, float* y, int rows, int dim,
                      float eps = 1.0e-5f) noexcept {
    const float invD = 1.0f / static_cast<float>(dim);
    for (int r = 0; r < rows; ++r) {
        const float* src = x + static_cast<std::size_t>(r) * static_cast<std::size_t>(dim);
        float* dst = y + static_cast<std::size_t>(r) * static_cast<std::size_t>(dim);
        double mean = 0.0;
        for (int c = 0; c < dim; ++c)
            mean += static_cast<double>(src[c]);
        mean *= static_cast<double>(invD);
        double var = 0.0;
        for (int c = 0; c < dim; ++c) {
            const double d = static_cast<double>(src[c]) - mean;
            var += d * d;
        }
        const float invStd = 1.0f / std::sqrt(static_cast<float>(var * static_cast<double>(invD)) + eps);
        const float m = static_cast<float>(mean);
        for (int c = 0; c < dim; ++c)
            dst[c] = (src[c] - m) * invStd * weight[c] + bias[c];
    }
}

inline void rmsNorm(const float* x, const float* weight, float* y, int rows, int dim, float eps = 1.0e-6f) noexcept {
    const float invD = 1.0f / static_cast<float>(dim);
    for (int r = 0; r < rows; ++r) {
        const float* src = x + static_cast<std::size_t>(r) * static_cast<std::size_t>(dim);
        float* dst = y + static_cast<std::size_t>(r) * static_cast<std::size_t>(dim);
        double sq = 0.0;
        for (int c = 0; c < dim; ++c)
            sq += static_cast<double>(src[c]) * static_cast<double>(src[c]);
        const float invRms = 1.0f / std::sqrt(static_cast<float>(sq * static_cast<double>(invD)) + eps);
        for (int c = 0; c < dim; ++c)
            dst[c] = src[c] * invRms * weight[c];
    }
}

// GroupNorm on NCHW / NCW layout [C, spatial].
inline void groupNorm(float* data, const float* weight, const float* bias, int C, int spatial, int groups,
                      float eps = 1.0e-5f) noexcept {
    const int cPerG = C / groups;
    const std::size_t sp = static_cast<std::size_t>(spatial);
    const double invN = 1.0 / static_cast<double>(static_cast<std::size_t>(cPerG) * sp);
    for (int g = 0; g < groups; ++g) {
        const int c0 = g * cPerG;
        double mean = 0.0;
        for (int c = c0; c < c0 + cPerG; ++c) {
            const float* p = data + static_cast<std::size_t>(c) * sp;
            for (std::size_t i = 0; i < sp; ++i)
                mean += static_cast<double>(p[i]);
        }
        mean *= invN;
        double var = 0.0;
        for (int c = c0; c < c0 + cPerG; ++c) {
            const float* p = data + static_cast<std::size_t>(c) * sp;
            for (std::size_t i = 0; i < sp; ++i) {
                const double d = static_cast<double>(p[i]) - mean;
                var += d * d;
            }
        }
        const float invStd = 1.0f / std::sqrt(static_cast<float>(var * invN) + eps);
        const float m = static_cast<float>(mean);
        for (int c = c0; c < c0 + cPerG; ++c) {
            float* p = data + static_cast<std::size_t>(c) * sp;
            const float w = weight[c];
            const float b = bias[c];
            for (std::size_t i = 0; i < sp; ++i)
                p[i] = (p[i] - m) * invStd * w + b;
        }
    }
}

// Precomputed Rotary Positional Embedding table for Time, Frequency, or Stream axes (FIS-RoPE).
struct RopeTable {
    int seqLen = 0;
    int half = 0;
    std::vector<float> cosTbl;
    std::vector<float> sinTbl;

    static RopeTable make(int len, int headDim, float base = 10000.0f) {
        RopeTable tbl;
        tbl.seqLen = len;
        tbl.half = headDim / 2;
        tbl.cosTbl.resize(static_cast<std::size_t>(len * tbl.half));
        tbl.sinTbl.resize(static_cast<std::size_t>(len * tbl.half));
        std::vector<float> invFreq(static_cast<std::size_t>(tbl.half));
        for (int d = 0; d < tbl.half; ++d)
            invFreq[static_cast<std::size_t>(d)] =
                1.0f / std::pow(base, static_cast<float>(d) / static_cast<float>(tbl.half));
        for (int t = 0; t < len; ++t) {
            const float pos = static_cast<float>(t);
            float* cRow = tbl.cosTbl.data() + static_cast<std::size_t>(t * tbl.half);
            float* sRow = tbl.sinTbl.data() + static_cast<std::size_t>(t * tbl.half);
            for (int d = 0; d < tbl.half; ++d) {
                const float ang = pos * invFreq[static_cast<std::size_t>(d)];
                cRow[d] = std::cos(ang);
                sRow[d] = std::sin(ang);
            }
        }
        return tbl;
    }

    void apply(float* q, float* k, int headDim) const noexcept {
        for (int t = 0; t < seqLen; ++t) {
            float* qt = q + static_cast<std::size_t>(t * headDim);
            float* kt = k + static_cast<std::size_t>(t * headDim);
            const float* cs = cosTbl.data() + static_cast<std::size_t>(t * half);
            const float* sn = sinTbl.data() + static_cast<std::size_t>(t * half);
            for (int d = 0; d < half; ++d) {
                const float c = cs[d], s = sn[d];
                const float q1 = qt[d], q2 = qt[d + half];
                qt[d] = q1 * c - q2 * s;
                qt[d + half] = q1 * s + q2 * c;
                const float k1 = kt[d], k2 = kt[d + half];
                kt[d] = k1 * c - k2 * s;
                kt[d + half] = k1 * s + k2 * c;
            }
        }
    }
};

inline void applyRopeInPlace(float* q, float* k, int seqLen, int headDim, float base = 10000.0f) noexcept {
    const RopeTable tbl = RopeTable::make(seqLen, headDim, base);
    tbl.apply(q, k, headDim);
}

// Single-head scaled dot-product attention: Q, K, V are [L, Dh], out is [L, Dh], scratchS is [L * L].
inline void attentionHead(const float* q, const float* k, const float* v, float* out, float* scratchS, int L,
                          int Dh) noexcept {
    const float scale = 1.0f / std::sqrt(static_cast<float>(Dh));
    // Fast register/L1 path for short axes (S=8 cross-stem, Km=14 macro-band, K=28 band) avoids BLAS call overhead.
    if (L <= 32) {
        for (int i = 0; i < L; ++i) {
            const float* qi = q + static_cast<std::size_t>(i * Dh);
            float* row = scratchS + static_cast<std::size_t>(i * L);
            float mx = -1.0e30f;
            for (int j = 0; j < L; ++j) {
                const float* kj = k + static_cast<std::size_t>(j * Dh);
                float dot = 0.0f;
                for (int d = 0; d < Dh; ++d)
                    dot += qi[d] * kj[d];
                const float val = dot * scale;
                row[j] = val;
                mx = std::max(mx, val);
            }
            float sum = 0.0f;
            for (int j = 0; j < L; ++j) {
                row[j] = std::exp(row[j] - mx);
                sum += row[j];
            }
            const float inv = 1.0f / std::max(sum, 1.0e-12f);
            float* oi = out + static_cast<std::size_t>(i * Dh);
            std::fill_n(oi, Dh, 0.0f);
            for (int j = 0; j < L; ++j) {
                const float w = row[j] * inv;
                const float* vj = v + static_cast<std::size_t>(j * Dh);
                for (int d = 0; d < Dh; ++d)
                    oi[d] += w * vj[d];
            }
        }
        return;
    }

    sgemm(false, true, L, L, Dh, scale, q, Dh, k, Dh, 0.0f, scratchS, L);
    for (int i = 0; i < L; ++i) {
        float* row = scratchS + static_cast<std::size_t>(i) * static_cast<std::size_t>(L);
        float mx = row[0];
        for (int j = 1; j < L; ++j)
            mx = std::max(mx, row[j]);
        float sum = 0.0f;
        for (int j = 0; j < L; ++j) {
            row[j] = std::exp(row[j] - mx);
            sum += row[j];
        }
        const float inv = 1.0f / std::max(sum, 1.0e-12f);
        for (int j = 0; j < L; ++j)
            row[j] *= inv;
    }
    sgemm(false, false, L, Dh, L, 1.0f, scratchS, L, v, Dh, 0.0f, out, Dh);
}

// Exact match to PyTorch F.interpolate(mode="linear", align_corners=False) along length axis for [L_in, stride] rows.
inline void linearInterpolateRows(const float* in, int lIn, float* out, int lOut, int rowStride) noexcept {
    if (lOut <= 0 || lIn <= 0)
        return;
    if (lIn == lOut) {
        std::memcpy(out, in, static_cast<std::size_t>(lIn * rowStride) * sizeof(float));
        return;
    }
    const double scale = static_cast<double>(lIn) / static_cast<double>(lOut);
    for (int o = 0; o < lOut; ++o) {
        double src = (static_cast<double>(o) + 0.5) * scale - 0.5;
        src = std::clamp(src, 0.0, static_cast<double>(lIn - 1));
        const int i0 = static_cast<int>(std::floor(src));
        const int i1 = std::min(lIn - 1, i0 + 1);
        const float w1 = static_cast<float>(src - static_cast<double>(i0));
        const float w0 = 1.0f - w1;
        const float* p0 = in + static_cast<std::size_t>(i0 * rowStride);
        const float* p1 = in + static_cast<std::size_t>(i1 * rowStride);
        float* dst = out + static_cast<std::size_t>(o * rowStride);
        for (int d = 0; d < rowStride; ++d)
            dst[d] = p0[d] * w0 + p1[d] * w1;
    }
}

inline int workerCount() noexcept {
    const unsigned hw = std::thread::hardware_concurrency();
    return static_cast<int>(std::clamp(hw == 0 ? 4u : hw, 1u, 8u));
}

template <typename Fn> inline void parallelFor(int count, Fn&& fn) {
    const int nThreads = std::min(count, workerCount());
    if (nThreads <= 1) {
        for (int i = 0; i < count; ++i)
            fn(i, 0);
        return;
    }
    std::vector<std::thread> pool;
    pool.reserve(static_cast<std::size_t>(nThreads - 1));
    const auto runSlice = [&](int tid) {
        const int begin = (count * tid) / nThreads;
        const int end = (count * (tid + 1)) / nThreads;
        for (int i = begin; i < end; ++i)
            fn(i, tid);
    };
    for (int tid = 1; tid < nThreads; ++tid)
        pool.emplace_back(runSlice, tid);
    runSlice(0);
    for (auto& t : pool)
        t.join();
}

} // namespace bb::ml
