// SPDX-License-Identifier: Apache-2.0
#include "breakbone/decompiler.h"

#include "gemm.h"
#include "stft.h"
#include "weights.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <string>
#include <vector>

namespace bb {
namespace {

// --- Shared Helpers ---

void conv1dRef(const float* in, int cIn, int T, const float* weight, const float* bias, int cOut, int kernel,
               float* out) {
    const int pad = kernel / 2;
    const int patchDim = cIn * kernel;
    if (kernel == 1) {
        ml::sgemm(false, false, cOut, T, cIn, 1.0f, weight, cIn, in, T, 0.0f, out, T);
    } else {
        std::vector<float> col(static_cast<std::size_t>(patchDim * T), 0.0f);
        for (int c = 0; c < cIn; ++c) {
            const float* srcC = in + static_cast<std::size_t>(c * T);
            for (int k = 0; k < kernel; ++k) {
                float* dstRow = col.data() + static_cast<std::size_t>((c * kernel + k) * T);
                const int tStart = std::max(0, pad - k);
                const int tEnd = std::min(T, T + pad - k);
                for (int t = tStart; t < tEnd; ++t)
                    dstRow[t] = srcC[t + k - pad];
            }
        }
        ml::sgemm(false, false, cOut, T, patchDim, 1.0f, weight, patchDim, col.data(), T, 0.0f, out, T);
    }
    if (bias != nullptr) {
        for (int c = 0; c < cOut; ++c) {
            float* dstC = out + static_cast<std::size_t>(c * T);
            const float b = bias[c];
            for (int t = 0; t < T; ++t)
                dstC[t] += b;
        }
    }
}

void applyPerBandFilm(const Weights::Storage& ws, const std::string& pfx, float* hTKD, const float* cFeatTD, int T,
                      int numBands, int dim) {
    const auto uD = static_cast<std::uint32_t>(dim);
    const auto uK = static_cast<std::uint32_t>(numBands);
    std::vector<float> gt(static_cast<std::size_t>(T * dim));
    std::vector<float> bt(static_cast<std::size_t>(T * dim));
    ml::linear(cFeatTD, ws.require(pfx + ".gamma_t.weight", {uD, uD}).ptr(),
               ws.require(pfx + ".gamma_t.bias", {uD}).ptr(), gt.data(), T, dim, dim);
    ml::linear(cFeatTD, ws.require(pfx + ".beta_t.weight", {uD, uD}).ptr(),
               ws.require(pfx + ".beta_t.bias", {uD}).ptr(), bt.data(), T, dim, dim);
    const float* gb = ws.require(pfx + ".gamma_b", {1, 1, uK, uD}).ptr();
    const float* bb = ws.require(pfx + ".beta_b", {1, 1, uK, uD}).ptr();

    for (int t = 0; t < T; ++t) {
        const float* gtRow = gt.data() + static_cast<std::size_t>(t * dim);
        const float* btRow = bt.data() + static_cast<std::size_t>(t * dim);
        for (int k = 0; k < numBands; ++k) {
            float* hRow = hTKD + static_cast<std::size_t>((t * numBands + k) * dim);
            const float* gbRow = gb + static_cast<std::size_t>(k * dim);
            const float* bbRow = bb + static_cast<std::size_t>(k * dim);
            for (int d = 0; d < dim; ++d) {
                const float g = gtRow[d] * gbRow[d];
                const float b = btRow[d] * bbRow[d];
                hRow[d] = hRow[d] * (1.0f + g) + b;
            }
        }
    }
}

void runSwiglu(const Weights::Storage& ws, const std::string& pfx, float* x, float* normBuf, float* w12Buf,
               float* actBuf, float* outBuf, int rows, int dim, int ffnHidden) {
    const auto uD = static_cast<std::uint32_t>(dim);
    const auto uH2 = static_cast<std::uint32_t>(2 * ffnHidden);
    const auto uH = static_cast<std::uint32_t>(ffnHidden);
    ml::rmsNorm(x, ws.require(pfx + ".norm2.weight", {uD}).ptr(), normBuf, rows, dim);
    ml::linear(normBuf, ws.require(pfx + ".w12.weight", {uH2, uD}).ptr(), nullptr, w12Buf, rows, dim, 2 * ffnHidden);
    for (int r = 0; r < rows; ++r) {
        const float* src = w12Buf + static_cast<std::size_t>(r * 2 * ffnHidden);
        float* dst = actBuf + static_cast<std::size_t>(r * ffnHidden);
        for (int d = 0; d < ffnHidden; ++d)
            dst[d] = ml::silu(src[d]) * src[d + ffnHidden];
    }
    ml::linear(actBuf, ws.require(pfx + ".w3.weight", {uD, uH}).ptr(), nullptr, outBuf, rows, ffnHidden, dim);
    const std::size_t total = static_cast<std::size_t>(rows * dim);
    for (std::size_t i = 0; i < total; ++i)
        x[i] += outBuf[i];
}

// Generic AxialRoFormerBlock operating on `numSeqs` contiguous sequences of length `L` and width `dim`!
void runAxialBlock(const Weights::Storage& ws, const std::string& pfx, float* x, int numSeqs, int L, int dim,
                   int nHeads, const ml::RopeTable* rope, int convK, int ffnHidden, float* normBuf, float* qkvBuf,
                   float* attnBuf, float* outBuf, float* w12Buf, float* actBuf) {
    const int rows = numSeqs * L;
    const int headDim = dim / nHeads;
    const auto uD = static_cast<std::uint32_t>(dim);
    const auto u3D = static_cast<std::uint32_t>(3 * dim);

    ml::rmsNorm(x, ws.require(pfx + ".norm1.weight", {uD}).ptr(), normBuf, rows, dim);
    ml::linear(normBuf, ws.require(pfx + ".qkv.weight", {u3D, uD}).ptr(), nullptr, qkvBuf, rows, dim, 3 * dim);

    const std::size_t uDim = static_cast<std::size_t>(dim);
    const std::size_t u3Dim = static_cast<std::size_t>(3 * dim);
    if (L <= 32) {
        // Short-axis attention (K=28, Km=14, S=8): parallelize over `numSeqs`, all buffers on stack (zero heap alloc!).
        ml::parallelFor(numSeqs, [&](int seq, int) {
            float q[32 * 32];
            float kMat[32 * 32];
            float v[32 * 32];
            float o[32 * 32];
            float s[32 * 32];
            const std::size_t base = static_cast<std::size_t>(seq * L);
            for (int head = 0; head < nHeads; ++head) {
                for (int i = 0; i < L; ++i) {
                    const float* row = qkvBuf + (base + static_cast<std::size_t>(i)) * u3Dim;
                    std::memcpy(q + i * headDim, row + head * headDim, static_cast<std::size_t>(headDim) * sizeof(float));
                    std::memcpy(kMat + i * headDim, row + dim + head * headDim,
                                static_cast<std::size_t>(headDim) * sizeof(float));
                    std::memcpy(v + i * headDim, row + 2 * dim + head * headDim,
                                static_cast<std::size_t>(headDim) * sizeof(float));
                }
                if (rope != nullptr)
                    rope->apply(q, kMat, headDim);
                ml::attentionHead(q, kMat, v, o, s, L, headDim);
                for (int i = 0; i < L; ++i) {
                    std::memcpy(attnBuf + (base + static_cast<std::size_t>(i)) * uDim + head * headDim, o + i * headDim,
                                static_cast<std::size_t>(headDim) * sizeof(float));
                }
            }
        });
    } else {
        // Long-axis time attention (T or Tm): parallelize over `numSeqs * nHeads` with reusable per-thread scratch!
        const int totalHeads = numSeqs * nHeads;
        const int nThreads = std::min(totalHeads, ml::workerCount());
        std::vector<std::vector<float>> qPool(static_cast<std::size_t>(nThreads));
        std::vector<std::vector<float>> kPool(static_cast<std::size_t>(nThreads));
        std::vector<std::vector<float>> vPool(static_cast<std::size_t>(nThreads));
        std::vector<std::vector<float>> oPool(static_cast<std::size_t>(nThreads));
        std::vector<std::vector<float>> sPool(static_cast<std::size_t>(nThreads));
        for (int tid = 0; tid < nThreads; ++tid) {
            const auto u = static_cast<std::size_t>(tid);
            qPool[u].resize(static_cast<std::size_t>(L * headDim));
            kPool[u].resize(static_cast<std::size_t>(L * headDim));
            vPool[u].resize(static_cast<std::size_t>(L * headDim));
            oPool[u].resize(static_cast<std::size_t>(L * headDim));
            sPool[u].resize(static_cast<std::size_t>(L * L));
        }

        ml::parallelFor(totalHeads, [&](int sh, int tid) {
            const auto u = static_cast<std::size_t>(tid);
            const int seq = sh / nHeads;
            const int head = sh % nHeads;
            float* q = qPool[u].data();
            float* kMat = kPool[u].data();
            float* v = vPool[u].data();
            float* o = oPool[u].data();
            float* s = sPool[u].data();
            const std::size_t base = static_cast<std::size_t>(seq * L);
            for (int t = 0; t < L; ++t) {
                const float* row = qkvBuf + (base + static_cast<std::size_t>(t)) * u3Dim;
                std::memcpy(q + static_cast<std::size_t>(t * headDim), row + head * headDim,
                            static_cast<std::size_t>(headDim) * sizeof(float));
                std::memcpy(kMat + static_cast<std::size_t>(t * headDim), row + dim + head * headDim,
                            static_cast<std::size_t>(headDim) * sizeof(float));
                std::memcpy(v + static_cast<std::size_t>(t * headDim), row + 2 * dim + head * headDim,
                            static_cast<std::size_t>(headDim) * sizeof(float));
            }
            if (rope != nullptr)
                rope->apply(q, kMat, headDim);
            ml::attentionHead(q, kMat, v, o, s, L, headDim);
            for (int t = 0; t < L; ++t) {
                std::memcpy(attnBuf + (base + static_cast<std::size_t>(t)) * uDim + head * headDim,
                            o + static_cast<std::size_t>(t * headDim),
                            static_cast<std::size_t>(headDim) * sizeof(float));
            }
        });
    }

    ml::linear(attnBuf, ws.require(pfx + ".proj.weight", {uD, uD}).ptr(), nullptr, outBuf, rows, dim, dim);
    const std::size_t total = static_cast<std::size_t>(rows * dim);
    for (std::size_t i = 0; i < total; ++i)
        x[i] += outBuf[i];

    if (convK > 0) {
        ml::rmsNorm(x, ws.require(pfx + ".conv_norm.weight", {uD}).ptr(), normBuf, rows, dim);
        const auto uK = static_cast<std::uint32_t>(convK);
        const float* dwW = ws.require(pfx + ".dw.weight", {uD, 1, uK}).ptr();
        const float* dwB = ws.require(pfx + ".dw.bias", {uD}).ptr();
        const float* pwW = ws.require(pfx + ".pw.weight", {uD, uD, 1}).ptr();
        const float* pwB = ws.require(pfx + ".pw.bias", {uD}).ptr();
        const int pad = convK / 2;

        ml::parallelFor(numSeqs, [&](int seq, int) {
            const float* sIn = normBuf + static_cast<std::size_t>(seq * L * dim);
            float* sOut = attnBuf + static_cast<std::size_t>(seq * L * dim);
            for (int t = 0; t < L; ++t) {
                float* dst = sOut + static_cast<std::size_t>(t * dim);
                for (int d = 0; d < dim; ++d) {
                    const float* wd = dwW + static_cast<std::size_t>(d * convK);
                    float acc = dwB[d];
                    for (int tap = 0; tap < convK; ++tap) {
                        const int ti = t + tap - pad;
                        if (ti >= 0 && ti < L)
                            acc += sIn[static_cast<std::size_t>(ti * dim + d)] * wd[tap];
                    }
                    dst[d] = ml::silu(acc);
                }
            }
        });

        ml::linear(attnBuf, pwW, pwB, outBuf, rows, dim, dim);
        for (std::size_t i = 0; i < total; ++i)
            x[i] += outBuf[i];
    }

    runSwiglu(ws, pfx, x, normBuf, w12Buf, actBuf, outBuf, rows, dim, ffnHidden);
}

// ============================================================================
// Breakbone v3: Clean-Room 8-Stem U-Net Bottleneck De-Mix RoFormer + FIS-RoPE
// ============================================================================

constexpr int kV3SharedDim = 256;
constexpr int kV3DemixDim = 128;
constexpr int kV3SharedLayers = 4;
constexpr int kV3DemixLayers = 2;
constexpr int kV3SharedHeads = 8;
constexpr int kV3DemixHeads = 4;
constexpr int kV3SharedFfnHidden = 512;
constexpr int kV3DemixTimeFreqHidden = 256;
constexpr int kV3DemixStemHidden = 160;
constexpr int kV3DecDim = 64;
constexpr int kV3DecHidden = 64;
constexpr int kV3ConvK = 7;
constexpr int kV3NumBands = 28;
constexpr int kV3MacroBands = 14;

constexpr std::array<int, kV3NumBands> kBandWidthsV3{
    1,  1,  1,  1,  1,  1,  2,  2,  3,  3,  4,  4,  4,  4,
    8,  8,  10, 14, 14, 20, 24, 28, 32, 36, 36, 38, 96, 117};

void applyStemSpecificFilmV3(const Weights::Storage& ws, const std::string& pfx, float* hsTmKmSD, const float* cHalfTmD,
                             int Tm) {
    constexpr int kOutDim = kStemCount * 2 * kV3DemixDim; // 2048
    std::vector<float> gb(static_cast<std::size_t>(Tm * kOutDim));
    ml::linear(cHalfTmD, ws.require(pfx + ".proj.weight", {kOutDim, kV3SharedDim}).ptr(),
               ws.require(pfx + ".proj.bias", {kOutDim}).ptr(), gb.data(), Tm, kV3SharedDim, kOutDim);
    for (int t = 0; t < Tm; ++t) {
        const float* gbT = gb.data() + static_cast<std::size_t>(t * kOutDim);
        for (int km = 0; km < kV3MacroBands; ++km) {
            for (int s = 0; s < kStemCount; ++s) {
                float* row = hsTmKmSD + static_cast<std::size_t>(((t * kV3MacroBands + km) * kStemCount + s) * kV3DemixDim);
                const float* gPtr = gbT + static_cast<std::size_t>(s * 2 * kV3DemixDim);
                const float* bPtr = gPtr + kV3DemixDim;
                for (int d = 0; d < kV3DemixDim; ++d)
                    row[d] = row[d] * (1.0f + std::tanh(gPtr[d])) + bPtr[d];
            }
        }
    }
}

std::array<float, kStemCount * kKitFpDim> poolKitFingerprintV3(const float* hsTmKmSD, int Tm, const float* cond27xT,
                                                               int T) {
    // Interpolate first 9 impulse channels (9, T) -> (9, Tm) using exact PyTorch linear align_corners=False.
    std::vector<float> condT9(static_cast<std::size_t>(T * 9));
    for (int t = 0; t < T; ++t) {
        for (int c = 0; c < 9; ++c)
            condT9[static_cast<std::size_t>(t * 9 + c)] = cond27xT[static_cast<std::size_t>(c * T + t)];
    }
    std::vector<float> impTm9(static_cast<std::size_t>(Tm * 9));
    ml::linearInterpolateRows(condT9.data(), T, impTm9.data(), Tm, 9);

    std::array<double, kStemCount * kKitFpDim> num{};
    std::array<double, kStemCount> den{};
    constexpr double kInvKm = 1.0 / static_cast<double>(kV3MacroBands);

    for (int t = 0; t < Tm; ++t) {
        const float* imp = impTm9.data() + static_cast<std::size_t>(t * 9);
        const std::array<float, kStemCount> w{
            imp[0] + 0.05f,
            imp[1] + 0.05f,
            imp[2] + 0.05f,
            std::max(imp[4], imp[5]) + 0.05f,
            imp[6] + 0.05f,
            imp[7] + 0.05f,
            std::max(imp[3], imp[8]) + 0.05f,
            0.30f, // 0.25 + 0.05
        };
        for (int s = 0; s < kStemCount; ++s) {
            const double ws = static_cast<double>(w[static_cast<std::size_t>(s)]);
            den[static_cast<std::size_t>(s)] += ws;
            double* numRow = num.data() + static_cast<std::size_t>(s * kKitFpDim);
            for (int d = 0; d < kKitFpDim; ++d) {
                double m = 0.0;
                for (int km = 0; km < kV3MacroBands; ++km) {
                    m += static_cast<double>(
                        hsTmKmSD[static_cast<std::size_t>(((t * kV3MacroBands + km) * kStemCount + s) * kKitFpDim + d)]);
                }
                numRow[d] += (m * kInvKm) * ws;
            }
        }
    }

    std::array<float, kStemCount * kKitFpDim> out{};
    for (int s = 0; s < kStemCount; ++s) {
        const double invDen = 1.0 / std::max(1.0e-4, den[static_cast<std::size_t>(s)]);
        for (int d = 0; d < kKitFpDim; ++d)
            out[static_cast<std::size_t>(s * kKitFpDim + d)] =
                static_cast<float>(num[static_cast<std::size_t>(s * kKitFpDim + d)] * invDen);
    }
    return out;
}

struct SharedStateV3 {
    int n = 0;
    int T = 0;
    int Tm = 0;
    float rms = 1.0f;
    ml::StftResult zL;
    ml::StftResult zR;
    std::vector<float> cond;   // [27, T]
    std::vector<float> hFull;  // [T, 28, 256]
    std::vector<float> cHalf;  // [Tm, 256]
    std::vector<float> hs;     // [Tm, 14, 8, 128] after stem_film_in
};

bool encodeSharedAndDemixEntryV3(const Weights::Storage& ws, std::span<const float> left, std::span<const float> right,
                                 std::span<const float> condRoll27xT, int condFrames, const std::atomic<bool>* cancel,
                                 SharedStateV3& st) {
    const int n = static_cast<int>(std::min(left.size(), right.size()));
    if (n <= 0)
        return false;
    st.n = n;

    double sqSum = 0.0;
    for (int i = 0; i < n; ++i) {
        const double l = static_cast<double>(left[static_cast<std::size_t>(i)]);
        const double r = static_cast<double>(right[static_cast<std::size_t>(i)]);
        sqSum += l * l + r * r;
    }
    st.rms = std::max(1.0e-4f, std::sqrt(static_cast<float>(sqSum / static_cast<double>(2 * n))));
    const float invRms = 1.0f / st.rms;

    std::vector<float> xL(static_cast<std::size_t>(n));
    std::vector<float> xR(static_cast<std::size_t>(n));
    for (int i = 0; i < n; ++i) {
        const auto idx = static_cast<std::size_t>(i);
        xL[idx] = left[idx] * invRms;
        xR[idx] = right[idx] * invRms;
    }

    const auto& window = ws.require("rf.window", {kRefineFft});
    st.zL = ml::stftReflect(xL, kRefineFft, kRefineHop, window.data);
    st.zR = ml::stftReflect(xR, kRefineFft, kRefineHop, window.data);
    const int T = st.zL.nFrames;
    st.T = T;
    const int rows = T * kV3NumBands;

    // Align conditioning roll (27, condFrames) -> (27, T).
    st.cond.assign(static_cast<std::size_t>(kCondChannels * T), 0.0f);
    if (condFrames == T && static_cast<int>(condRoll27xT.size()) >= kCondChannels * T) {
        std::memcpy(st.cond.data(), condRoll27xT.data(), static_cast<std::size_t>(kCondChannels * T) * sizeof(float));
    } else if (condFrames > 0 && static_cast<int>(condRoll27xT.size()) >= kCondChannels * condFrames) {
        // Exact PyTorch F.interpolate(mode="linear", align_corners=False) when lengths differ.
        std::vector<float> tmpIn(static_cast<std::size_t>(condFrames * kCondChannels));
        for (int t = 0; t < condFrames; ++t)
            for (int c = 0; c < kCondChannels; ++c)
                tmpIn[static_cast<std::size_t>(t * kCondChannels + c)] =
                    condRoll27xT[static_cast<std::size_t>(c * condFrames + t)];
        std::vector<float> tmpOut(static_cast<std::size_t>(T * kCondChannels));
        ml::linearInterpolateRows(tmpIn.data(), condFrames, tmpOut.data(), T, kCondChannels);
        for (int t = 0; t < T; ++t)
            for (int c = 0; c < kCondChannels; ++c)
                st.cond[static_cast<std::size_t>(c * T + t)] = tmpOut[static_cast<std::size_t>(t * kCondChannels + c)];
    }

    // 1. Power-compressed stereo STFT -> 28 band tokens [T, 28, 256].
    st.hFull.resize(static_cast<std::size_t>(rows * kV3SharedDim));
    const float* bandPos = ws.require("rf.band_pos", {1, 1, kV3NumBands, kV3SharedDim}).ptr();
    int f0 = 0;
    for (int k = 0; k < kV3NumBands; ++k) {
        const int w = kBandWidthsV3[static_cast<std::size_t>(k)];
        const int inDim = 4 * w;
        const auto uIn = static_cast<std::uint32_t>(inDim);
        std::vector<float> sl(static_cast<std::size_t>(T * inDim));
        for (int t = 0; t < T; ++t) {
            float* dst = sl.data() + static_cast<std::size_t>(t * inDim);
            for (int b = 0; b < w; ++b) {
                const std::size_t zIdx = static_cast<std::size_t>((f0 + b) * T + t);
                const float lr = st.zL.re[zIdx], li = st.zL.im[zIdx];
                const float rr = st.zR.re[zIdx], ri = st.zR.im[zIdx];
                const float sL = std::pow(std::max(1.0e-7f, std::hypot(lr, li)), -0.7f);
                const float sR = std::pow(std::max(1.0e-7f, std::hypot(rr, ri)), -0.7f);
                dst[b * 4 + 0] = lr * sL;
                dst[b * 4 + 1] = li * sL;
                dst[b * 4 + 2] = rr * sR;
                dst[b * 4 + 3] = ri * sR;
            }
        }
        std::vector<float> normed(sl.size());
        std::vector<float> tok(static_cast<std::size_t>(T * kV3SharedDim));
        const std::string pfx = "rf.band_in." + std::to_string(k);
        ml::rmsNorm(sl.data(), ws.require(pfx + ".0.weight", {uIn}).ptr(), normed.data(), T, inDim);
        ml::linear(normed.data(), ws.require(pfx + ".1.weight", {kV3SharedDim, uIn}).ptr(),
                   ws.require(pfx + ".1.bias", {kV3SharedDim}).ptr(), tok.data(), T, inDim, kV3SharedDim);
        const float* bp = bandPos + static_cast<std::size_t>(k * kV3SharedDim);
        for (int t = 0; t < T; ++t) {
            float* dst = st.hFull.data() + static_cast<std::size_t>((t * kV3NumBands + k) * kV3SharedDim);
            const float* src = tok.data() + static_cast<std::size_t>(t * kV3SharedDim);
            for (int d = 0; d < kV3SharedDim; ++d)
                dst[d] = src[d] + bp[d];
        }
        f0 += w;
    }

    // 2. Stage-1 conditioning encoder: (27, T) -> (256, T) -> transpose (T, 256).
    std::vector<float> c1(static_cast<std::size_t>(kV3SharedDim * T));
    std::vector<float> c2(static_cast<std::size_t>(kV3SharedDim * T));
    conv1dRef(st.cond.data(), kCondChannels, T,
              ws.require("rf.cond_net.0.weight", {kV3SharedDim, kCondChannels, 3}).ptr(),
              ws.require("rf.cond_net.0.bias", {kV3SharedDim}).ptr(), kV3SharedDim, 3, c1.data());
    for (float& v : c1)
        v = ml::silu(v);
    conv1dRef(c1.data(), kV3SharedDim, T, ws.require("rf.cond_net.2.weight", {kV3SharedDim, kV3SharedDim, 3}).ptr(),
              ws.require("rf.cond_net.2.bias", {kV3SharedDim}).ptr(), kV3SharedDim, 3, c2.data());
    std::vector<float> cFeat(static_cast<std::size_t>(T * kV3SharedDim));
    for (int t = 0; t < T; ++t) {
        for (int d = 0; d < kV3SharedDim; ++d)
            cFeat[static_cast<std::size_t>(t * kV3SharedDim + d)] =
                ml::silu(c2[static_cast<std::size_t>(d * T + t)]);
    }

    // 3. 4 Early Shared Full-5.33 ms Band-Time RoFormer layers (Time RoPE 10000 + Freq RoPE 256!).
    applyPerBandFilm(ws, "rf.film_shared_in", st.hFull.data(), cFeat.data(), T, kV3NumBands, kV3SharedDim);

    const ml::RopeTable timeRope = ml::RopeTable::make(T, kV3SharedDim / kV3SharedHeads, 10000.0f);
    const ml::RopeTable freqRope = ml::RopeTable::make(kV3NumBands, kV3SharedDim / kV3SharedHeads, 256.0f);

    std::vector<float> xt(st.hFull.size());
    std::vector<float> normBuf(st.hFull.size());
    std::vector<float> qkvBuf(static_cast<std::size_t>(rows * 3 * kV3SharedDim));
    std::vector<float> attnBuf(st.hFull.size());
    std::vector<float> outBuf(st.hFull.size());
    std::vector<float> w12Buf(static_cast<std::size_t>(rows * 2 * kV3SharedFfnHidden));
    std::vector<float> actBuf(static_cast<std::size_t>(rows * kV3SharedFfnHidden));

    for (int layer = 0; layer < kV3SharedLayers; ++layer) {
        if (cancel != nullptr && cancel->load(std::memory_order_relaxed))
            return false;
        const std::string lp = "rf.shared_layers." + std::to_string(layer);

        // Transpose [T, 28, 256] -> [28, T, 256] for Time block.
        for (int t = 0; t < T; ++t) {
            for (int k = 0; k < kV3NumBands; ++k) {
                std::memcpy(xt.data() + static_cast<std::size_t>((k * T + t) * kV3SharedDim),
                            st.hFull.data() + static_cast<std::size_t>((t * kV3NumBands + k) * kV3SharedDim),
                            static_cast<std::size_t>(kV3SharedDim) * sizeof(float));
            }
        }
        runAxialBlock(ws, lp + ".time_blk", xt.data(), kV3NumBands, T, kV3SharedDim, kV3SharedHeads, &timeRope, kV3ConvK,
                      kV3SharedFfnHidden, normBuf.data(), qkvBuf.data(), attnBuf.data(), outBuf.data(), w12Buf.data(),
                      actBuf.data());

        // Transpose [28, T, 256] -> [T, 28, 256] for Freq block.
        for (int t = 0; t < T; ++t) {
            for (int k = 0; k < kV3NumBands; ++k) {
                std::memcpy(st.hFull.data() + static_cast<std::size_t>((t * kV3NumBands + k) * kV3SharedDim),
                            xt.data() + static_cast<std::size_t>((k * T + t) * kV3SharedDim),
                            static_cast<std::size_t>(kV3SharedDim) * sizeof(float));
            }
        }
        runAxialBlock(ws, lp + ".freq_blk", st.hFull.data(), T, kV3NumBands, kV3SharedDim, kV3SharedHeads, &freqRope, 0,
                      kV3SharedFfnHidden, normBuf.data(), qkvBuf.data(), attnBuf.data(), outBuf.data(), w12Buf.data(),
                      actBuf.data());
    }

    if (cancel != nullptr && cancel->load(std::memory_order_relaxed))
        return false;
    applyPerBandFilm(ws, "rf.film_shared_out", st.hFull.data(), cFeat.data(), T, kV3NumBands, kV3SharedDim);

    // 4. Band-pair + Time-2x bottleneck projection: [T, 28, 256] -> [Tm, 14, 256].
    const int pairRows = T * kV3MacroBands;
    std::vector<float> pairNorm(static_cast<std::size_t>(pairRows * 2 * kV3SharedDim));
    ml::rmsNorm(st.hFull.data(), ws.require("rf.band_down.0.weight", {2 * kV3SharedDim}).ptr(), pairNorm.data(),
                pairRows, 2 * kV3SharedDim);
    std::vector<float> hPair(static_cast<std::size_t>(pairRows * kV3SharedDim));
    ml::linear(pairNorm.data(), ws.require("rf.band_down.1.weight", {kV3SharedDim, 2 * kV3SharedDim}).ptr(),
               ws.require("rf.band_down.1.bias", {kV3SharedDim}).ptr(), hPair.data(), pairRows, 2 * kV3SharedDim,
               kV3SharedDim);
    for (float& v : hPair)
        v = ml::silu(v);

    const int Tm = (T + 1) / 2;
    st.Tm = Tm;
    std::vector<float> hBm(static_cast<std::size_t>(Tm * kV3MacroBands * kV3SharedDim));
    for (int tm = 0; tm < Tm; ++tm) {
        const int t0 = tm * 2;
        const int t1 = std::min(T - 1, t0 + 1); // replicate pad when T is odd!
        const float* r0 = hPair.data() + static_cast<std::size_t>(t0 * kV3MacroBands * kV3SharedDim);
        const float* r1 = hPair.data() + static_cast<std::size_t>(t1 * kV3MacroBands * kV3SharedDim);
        float* dst = hBm.data() + static_cast<std::size_t>(tm * kV3MacroBands * kV3SharedDim);
        const int cnt = kV3MacroBands * kV3SharedDim;
        for (int i = 0; i < cnt; ++i)
            dst[i] = 0.5f * (r0[i] + r1[i]);
    }

    st.cHalf.resize(static_cast<std::size_t>(Tm * kV3SharedDim));
    ml::linearInterpolateRows(cFeat.data(), T, st.cHalf.data(), Tm, kV3SharedDim);

    // 5. De-Mix split into S=8 streams: [Tm, 14, 256] -> [Tm, 14, 8, 128] + stream_emb + stem_film_in!
    const int bmRows = Tm * kV3MacroBands;
    st.hs.resize(static_cast<std::size_t>(bmRows * kStemCount * kV3DemixDim));
    ml::linear(hBm.data(), ws.require("rf.demix_split.weight", {kStemCount * kV3DemixDim, kV3SharedDim}).ptr(),
               ws.require("rf.demix_split.bias", {kStemCount * kV3DemixDim}).ptr(), st.hs.data(), bmRows, kV3SharedDim,
               kStemCount * kV3DemixDim);
    const float* streamEmb = ws.require("rf.stream_emb", {kStemCount, kV3DemixDim}).ptr();
    for (int r = 0; r < bmRows; ++r) {
        float* dst = st.hs.data() + static_cast<std::size_t>(r * kStemCount * kV3DemixDim);
        for (int i = 0; i < kStemCount * kV3DemixDim; ++i)
            dst[i] += streamEmb[i];
    }
    applyStemSpecificFilmV3(ws, "rf.stem_film_in", st.hs.data(), st.cHalf.data(), Tm);
    return true;
}

std::array<std::vector<float>, kStemCount * 2> refine48kV3(const Weights::Storage& ws, std::span<const float> left,
                                                           std::span<const float> right,
                                                           std::span<const float> condRoll27xT, int condFrames,
                                                           const std::atomic<bool>* cancel,
                                                           std::span<const float> extKitFp) {
    std::array<std::vector<float>, kStemCount * 2> result;
    SharedStateV3 st;
    if (!encodeSharedAndDemixEntryV3(ws, left, right, condRoll27xT, condFrames, cancel, st))
        return result;

    const int n = st.n;
    const int T = st.T;
    const int Tm = st.Tm;

    // 6. Optional Global Kit Fingerprint FiLM (v3-C)!
    if (ws.useKitFp) {
        std::array<float, kStemCount * kKitFpDim> fp{};
        if (extKitFp.size() == kStemCount * kKitFpDim) {
            std::copy(extKitFp.begin(), extKitFp.end(), fp.begin());
        } else {
            fp = poolKitFingerprintV3(st.hs.data(), Tm, st.cond.data(), T);
        }
        std::array<float, kStemCount * 2 * kV3DemixDim> gb{};
        ml::linear(fp.data(), ws.require("rf.kit_fp_proj.weight", {2 * kV3DemixDim, kV3DemixDim}).ptr(),
                   ws.require("rf.kit_fp_proj.bias", {2 * kV3DemixDim}).ptr(), gb.data(), kStemCount, kV3DemixDim,
                   2 * kV3DemixDim);
        const int bmRows = Tm * kV3MacroBands;
        for (int r = 0; r < bmRows; ++r) {
            for (int s = 0; s < kStemCount; ++s) {
                float* row = st.hs.data() + static_cast<std::size_t>((r * kStemCount + s) * kV3DemixDim);
                const float* gPtr = gb.data() + static_cast<std::size_t>(s * 2 * kV3DemixDim);
                const float* bPtr = gPtr + kV3DemixDim;
                for (int d = 0; d < kV3DemixDim; ++d)
                    row[d] = row[d] * (1.0f + std::tanh(gPtr[d])) + bPtr[d];
            }
        }
    }

    // 7. 2 Joint Cross-Stem De-Mix Layers (Time [Tm] -> MacroBand [14] -> Cross-Stem [8] with FIS-RoPE!).
    const int dmRows = Tm * kV3MacroBands * kStemCount;
    const ml::RopeTable dmTimeRope = ml::RopeTable::make(Tm, kV3DemixDim / kV3DemixHeads, 10000.0f);
    const ml::RopeTable dmFreqRope = ml::RopeTable::make(kV3MacroBands, kV3DemixDim / kV3DemixHeads, 256.0f);
    const ml::RopeTable dmStemRope = ml::RopeTable::make(kStemCount, kV3DemixDim / kV3DemixHeads, 32.0f);

    std::vector<float> tmp(st.hs.size());
    std::vector<float> normBuf(st.hs.size());
    std::vector<float> qkvBuf(static_cast<std::size_t>(dmRows * 3 * kV3DemixDim));
    std::vector<float> attnBuf(st.hs.size());
    std::vector<float> outBuf(st.hs.size());
    std::vector<float> w12Buf(static_cast<std::size_t>(dmRows * 2 * kV3DemixTimeFreqHidden));
    std::vector<float> actBuf(static_cast<std::size_t>(dmRows * kV3DemixTimeFreqHidden));

    constexpr int kMid = kV3DemixLayers / 2;
    for (int layer = 0; layer < kV3DemixLayers; ++layer) {
        if (cancel != nullptr && cancel->load(std::memory_order_relaxed))
            return result;
        if (layer == kMid)
            applyStemSpecificFilmV3(ws, "rf.stem_film_mid", st.hs.data(), st.cHalf.data(), Tm);

        const std::string lp = "rf.demix_layers." + std::to_string(layer);

        // 7a. Time axis: transpose [Tm, Km, S, D] -> [Km, S, Tm, D] (numSeqs = Km*S = 112, L = Tm).
        for (int t = 0; t < Tm; ++t) {
            for (int km = 0; km < kV3MacroBands; ++km) {
                for (int s = 0; s < kStemCount; ++s) {
                    std::memcpy(tmp.data() + static_cast<std::size_t>(((km * kStemCount + s) * Tm + t) * kV3DemixDim),
                                st.hs.data() + static_cast<std::size_t>(((t * kV3MacroBands + km) * kStemCount + s) * kV3DemixDim),
                                static_cast<std::size_t>(kV3DemixDim) * sizeof(float));
                }
            }
        }
        runAxialBlock(ws, lp + ".time_blk", tmp.data(), kV3MacroBands * kStemCount, Tm, kV3DemixDim, kV3DemixHeads,
                      &dmTimeRope, kV3ConvK, kV3DemixTimeFreqHidden, normBuf.data(), qkvBuf.data(), attnBuf.data(),
                      outBuf.data(), w12Buf.data(), actBuf.data());

        // 7b. Macro-band axis: transpose [Km, S, Tm, D] -> [Tm, S, Km, D] (numSeqs = Tm*S, L = 14).
        for (int t = 0; t < Tm; ++t) {
            for (int km = 0; km < kV3MacroBands; ++km) {
                for (int s = 0; s < kStemCount; ++s) {
                    std::memcpy(st.hs.data() + static_cast<std::size_t>(((t * kStemCount + s) * kV3MacroBands + km) * kV3DemixDim),
                                tmp.data() + static_cast<std::size_t>(((km * kStemCount + s) * Tm + t) * kV3DemixDim),
                                static_cast<std::size_t>(kV3DemixDim) * sizeof(float));
                }
            }
        }
        runAxialBlock(ws, lp + ".freq_blk", st.hs.data(), Tm * kStemCount, kV3MacroBands, kV3DemixDim, kV3DemixHeads,
                      &dmFreqRope, 0, kV3DemixTimeFreqHidden, normBuf.data(), qkvBuf.data(), attnBuf.data(),
                      outBuf.data(), w12Buf.data(), actBuf.data());

        // 7c. Cross-stem axis: transpose [Tm, S, Km, D] -> [Tm, Km, S, D] (numSeqs = Tm*Km, L = 8).
        for (int t = 0; t < Tm; ++t) {
            for (int km = 0; km < kV3MacroBands; ++km) {
                for (int s = 0; s < kStemCount; ++s) {
                    std::memcpy(tmp.data() + static_cast<std::size_t>(((t * kV3MacroBands + km) * kStemCount + s) * kV3DemixDim),
                                st.hs.data() + static_cast<std::size_t>(((t * kStemCount + s) * kV3MacroBands + km) * kV3DemixDim),
                                static_cast<std::size_t>(kV3DemixDim) * sizeof(float));
                }
            }
        }
        runAxialBlock(ws, lp + ".stem_blk", tmp.data(), Tm * kV3MacroBands, kStemCount, kV3DemixDim, kV3DemixHeads,
                      &dmStemRope, 0, kV3DemixStemHidden, normBuf.data(), qkvBuf.data(), attnBuf.data(), outBuf.data(),
                      w12Buf.data(), actBuf.data());
        st.hs.swap(tmp);
    }

    if (cancel != nullptr && cancel->load(std::memory_order_relaxed))
        return result;

    // 8. Final De-Mix RMSNorm + Full-5.33 ms U-Net Skip Fusion back to [T, 28, 8, 64]!
    ml::rmsNorm(st.hs.data(), ws.require("rf.demix_norm.weight", {kV3DemixDim}).ptr(), normBuf.data(), dmRows,
                kV3DemixDim);

    // demix_band_up: [Tm, 14, 8, 128] -> [Tm, 14, 8, 2, 64] -> permute -> [Tm, 28, 8, 64].
    std::vector<float> upRaw(static_cast<std::size_t>(dmRows * 2 * kV3DecDim));
    ml::linear(normBuf.data(), ws.require("rf.demix_band_up.weight", {2 * kV3DecDim, kV3DemixDim}).ptr(),
               ws.require("rf.demix_band_up.bias", {2 * kV3DecDim}).ptr(), upRaw.data(), dmRows, kV3DemixDim,
               2 * kV3DecDim);

    constexpr int kFrameDecStride = kV3NumBands * kStemCount * kV3DecDim; // 28 * 8 * 64 = 14336
    std::vector<float> hsK28(static_cast<std::size_t>(Tm * kFrameDecStride));
    for (int t = 0; t < Tm; ++t) {
        for (int km = 0; km < kV3MacroBands; ++km) {
            for (int s = 0; s < kStemCount; ++s) {
                const float* src = upRaw.data() + static_cast<std::size_t>(((t * kV3MacroBands + km) * kStemCount + s) * 2 * kV3DecDim);
                float* dst0 = hsK28.data() + static_cast<std::size_t>(t * kFrameDecStride + ((km * 2 + 0) * kStemCount + s) * kV3DecDim);
                float* dst1 = hsK28.data() + static_cast<std::size_t>(t * kFrameDecStride + ((km * 2 + 1) * kStemCount + s) * kV3DecDim);
                std::memcpy(dst0, src, static_cast<std::size_t>(kV3DecDim) * sizeof(float));
                std::memcpy(dst1, src + kV3DecDim, static_cast<std::size_t>(kV3DecDim) * sizeof(float));
            }
        }
    }

    // Upsample Tm -> T via exact linear interpolation (align_corners=False).
    std::vector<float> hsUp(static_cast<std::size_t>(T * kFrameDecStride));
    ml::linearInterpolateRows(hsK28.data(), Tm, hsUp.data(), T, kFrameDecStride);

    // U-Net Skip projection: hFull [T*28, 256] -> [T*28, 8*64] * skip_scale[8, 64] + hsUp -> out_norm!
    const int fullBandRows = T * kV3NumBands;
    std::vector<float> skipS(static_cast<std::size_t>(fullBandRows * kStemCount * kV3DecDim));
    ml::linear(st.hFull.data(), ws.require("rf.skip_to_stem.weight", {kStemCount * kV3DecDim, kV3SharedDim}).ptr(),
               ws.require("rf.skip_to_stem.bias", {kStemCount * kV3DecDim}).ptr(), skipS.data(), fullBandRows,
               kV3SharedDim, kStemCount * kV3DecDim);
    const float* skipScale = ws.require("rf.skip_scale", {kStemCount, kV3DecDim}).ptr();
    for (int r = 0; r < fullBandRows; ++r) {
        float* uRow = hsUp.data() + static_cast<std::size_t>(r * kStemCount * kV3DecDim);
        const float* sRow = skipS.data() + static_cast<std::size_t>(r * kStemCount * kV3DecDim);
        for (int i = 0; i < kStemCount * kV3DecDim; ++i)
            uRow[i] += skipScale[i] * sRow[i];
    }

    std::vector<float> fused(hsUp.size());
    ml::rmsNorm(hsUp.data(), ws.require("rf.out_norm.weight", {kV3DecDim}).ptr(), fused.data(),
                fullBandRows * kStemCount, kV3DecDim);

    // 9. Per-Band 8-Stem Complex Ratio Mask + Residual + Exact Mixture-Consistent Projection!
    const std::size_t specPlane = static_cast<std::size_t>(kRefineBins * T);
    std::array<std::vector<float>, kStemCount * 2> sRe;
    std::array<std::vector<float>, kStemCount * 2> sIm;
    for (int i = 0; i < kStemCount * 2; ++i) {
        sRe[static_cast<std::size_t>(i)].assign(specPlane, 0.0f);
        sIm[static_cast<std::size_t>(i)].assign(specPlane, 0.0f);
    }

    int f0 = 0;
    const int tsRows = T * kStemCount;
    std::vector<float> hk(static_cast<std::size_t>(tsRows * kV3DecDim));
    std::vector<float> decMid(static_cast<std::size_t>(tsRows * kV3DecHidden));
    for (int k = 0; k < kV3NumBands; ++k) {
        const int w = kBandWidthsV3[static_cast<std::size_t>(k)];
        const int outDim = 9 * w;
        const auto uOut = static_cast<std::uint32_t>(outDim);

        for (int t = 0; t < T; ++t) {
            std::memcpy(hk.data() + static_cast<std::size_t>(t * kStemCount * kV3DecDim),
                        fused.data() + static_cast<std::size_t>((t * kV3NumBands + k) * kStemCount * kV3DecDim),
                        static_cast<std::size_t>(kStemCount * kV3DecDim) * sizeof(float));
        }

        const std::string bp = "rf.band_out." + std::to_string(k);
        ml::linear(hk.data(), ws.require(bp + ".0.weight", {kV3DecHidden, kV3DecDim}).ptr(),
                   ws.require(bp + ".0.bias", {kV3DecHidden}).ptr(), decMid.data(), tsRows, kV3DecDim, kV3DecHidden);
        for (float& v : decMid)
            v = ml::silu(v);
        std::vector<float> raw(static_cast<std::size_t>(tsRows * outDim));
        ml::linear(decMid.data(), ws.require(bp + ".2.weight", {uOut, kV3DecHidden}).ptr(),
                   ws.require(bp + ".2.bias", {uOut}).ptr(), raw.data(), tsRows, kV3DecHidden, outDim);

        // raw layout: [T, S=8, 9, w] matching model_refine_v3.py::_decode_mixture_consistent_8stem!
        for (int t = 0; t < T; ++t) {
            for (int b = 0; b < w; ++b) {
                const int bin = f0 + b;
                const std::size_t zIdx = static_cast<std::size_t>(bin * T + t);
                const float zRe[2]{st.zL.re[zIdx], st.zR.re[zIdx]};
                const float zIm[2]{st.zL.im[zIdx], st.zR.im[zIdx]};

                float eRe[kStemCount][2];
                float eIm[kStemCount][2];
                float wLog[kStemCount];
                float maxLog = -1.0e30f;
                float sumRe[2]{0.0f, 0.0f};
                float sumIm[2]{0.0f, 0.0f};

                for (int s = 0; s < kStemCount; ++s) {
                    const float* p = raw.data() + static_cast<std::size_t>((t * kStemCount + s) * outDim);
                    for (int ch = 0; ch < 2; ++ch) {
                        const float mRe = 2.0f * std::tanh(0.5f * p[ch * w + b]);
                        const float mIm = 2.0f * std::tanh(0.5f * p[(2 + ch) * w + b]);
                        const float rRe = 0.15f * p[(4 + ch) * w + b];
                        const float rIm = 0.15f * p[(6 + ch) * w + b];
                        eRe[s][ch] = mRe * zRe[ch] - mIm * zIm[ch] + rRe;
                        eIm[s][ch] = mRe * zIm[ch] + mIm * zRe[ch] + rIm;
                        sumRe[ch] += eRe[s][ch];
                        sumIm[ch] += eIm[s][ch];
                    }
                    wLog[s] = p[8 * w + b];
                    maxLog = std::max(maxLog, wLog[s]);
                }

                float wSum = 0.0f;
                float wMc[kStemCount];
                for (int s = 0; s < kStemCount; ++s) {
                    wMc[s] = std::exp(wLog[s] - maxLog);
                    wSum += wMc[s];
                }
                const float invW = 1.0f / std::max(wSum, 1.0e-12f);
                const float errRe[2]{zRe[0] - sumRe[0], zRe[1] - sumRe[1]};
                const float errIm[2]{zIm[0] - sumIm[0], zIm[1] - sumIm[1]};

                for (int s = 0; s < kStemCount; ++s) {
                    const float wm = wMc[s] * invW;
                    for (int ch = 0; ch < 2; ++ch) {
                        const std::size_t dstPlane = static_cast<std::size_t>(s * 2 + ch);
                        sRe[dstPlane][zIdx] = eRe[s][ch] + wm * errRe[ch];
                        sIm[dstPlane][zIdx] = eIm[s][ch] + wm * errIm[ch];
                    }
                }
            }
        }
        f0 += w;
    }

    const auto& window = ws.require("rf.window", {kRefineFft});
    ml::parallelFor(kStemCount * 2, [&](int sc, int) {
        const auto idx = static_cast<std::size_t>(sc);
        auto wav = ml::istftCenter(sRe[idx], sIm[idx], kRefineBins, T, kRefineFft, kRefineHop, window.data, n);
        for (float& v : wav)
            v *= st.rms;
        result[idx] = std::move(wav);
    });
    return result;
}

// ============================================================================
// Legacy Breakbone v2 (`BBM1` 6-stem Band-Split RoFormer -> mapped into 8 slots)
// ============================================================================

constexpr int kV2Dim = 160;
constexpr int kV2Layers = 6;
constexpr int kV2Heads = 5;
constexpr int kV2FfnHidden = 240;
constexpr int kV2DecHidden = 112;
constexpr int kV2NumBands = 24;
constexpr int kV2CondChannels = 21;
constexpr std::array<int, kV2NumBands> kBandWidthsV2{
    2, 2, 2, 2, 4, 4, 4, 4, 4, 4, 12, 12, 12, 14, 14, 24, 28, 32, 36, 40, 56, 64, 68, 69};

std::array<std::vector<float>, kStemCount * 2> refine48kV2Legacy(const Weights::Storage& ws, std::span<const float> left,
                                                                 std::span<const float> right,
                                                                 std::span<const float> condRoll21xT, int condFrames,
                                                                 const std::atomic<bool>* cancel) {
    const int n = static_cast<int>(std::min(left.size(), right.size()));
    std::array<std::vector<float>, kStemCount * 2> result;
    if (n <= 0)
        return result;

    double sqSum = 0.0;
    for (int i = 0; i < n; ++i) {
        const double l = static_cast<double>(left[static_cast<std::size_t>(i)]);
        const double r = static_cast<double>(right[static_cast<std::size_t>(i)]);
        sqSum += l * l + r * r;
    }
    const float rms = std::max(1.0e-4f, std::sqrt(static_cast<float>(sqSum / static_cast<double>(2 * n))));
    const float invRms = 1.0f / rms;

    std::vector<float> xL(static_cast<std::size_t>(n));
    std::vector<float> xR(static_cast<std::size_t>(n));
    for (int i = 0; i < n; ++i) {
        const auto idx = static_cast<std::size_t>(i);
        xL[idx] = left[idx] * invRms;
        xR[idx] = right[idx] * invRms;
    }

    const auto& window = ws.require("rf.window", {kRefineFft});
    const auto zL = ml::stftReflect(xL, kRefineFft, kRefineHop, window.data);
    const auto zR = ml::stftReflect(xR, kRefineFft, kRefineHop, window.data);
    const int T = zL.nFrames;
    const int rows = T * kV2NumBands;

    std::vector<float> cond(static_cast<std::size_t>(kV2CondChannels * T), 0.0f);
    const int copyT = std::min(T, condFrames);
    for (int c = 0; c < kV2CondChannels; ++c) {
        if (static_cast<std::size_t>(c * condFrames + copyT) <= condRoll21xT.size()) {
            std::memcpy(cond.data() + static_cast<std::size_t>(c * T),
                        condRoll21xT.data() + static_cast<std::size_t>(c * condFrames),
                        static_cast<std::size_t>(copyT) * sizeof(float));
        }
    }

    std::vector<float> h(static_cast<std::size_t>(rows * kV2Dim));
    const float* bandPos = ws.require("rf.band_pos", {1, 1, kV2NumBands, kV2Dim}).ptr();
    int f0 = 0;
    for (int k = 0; k < kV2NumBands; ++k) {
        const int w = kBandWidthsV2[static_cast<std::size_t>(k)];
        const int inDim = 4 * w;
        const auto uIn = static_cast<std::uint32_t>(inDim);
        std::vector<float> sl(static_cast<std::size_t>(T * inDim));
        for (int t = 0; t < T; ++t) {
            float* dst = sl.data() + static_cast<std::size_t>(t * inDim);
            for (int b = 0; b < w; ++b) {
                const std::size_t zIdx = static_cast<std::size_t>((f0 + b) * T + t);
                const float lr = zL.re[zIdx], li = zL.im[zIdx];
                const float rr = zR.re[zIdx], ri = zR.im[zIdx];
                const float sL = std::pow(std::max(1.0e-7f, std::hypot(lr, li)), -0.7f);
                const float sR = std::pow(std::max(1.0e-7f, std::hypot(rr, ri)), -0.7f);
                dst[b * 4 + 0] = lr * sL;
                dst[b * 4 + 1] = li * sL;
                dst[b * 4 + 2] = rr * sR;
                dst[b * 4 + 3] = ri * sR;
            }
        }
        std::vector<float> normed(sl.size());
        std::vector<float> tok(static_cast<std::size_t>(T * kV2Dim));
        const std::string pfx = "rf.band_in." + std::to_string(k);
        ml::rmsNorm(sl.data(), ws.require(pfx + ".0.weight", {uIn}).ptr(), normed.data(), T, inDim);
        ml::linear(normed.data(), ws.require(pfx + ".1.weight", {kV2Dim, uIn}).ptr(),
                   ws.require(pfx + ".1.bias", {kV2Dim}).ptr(), tok.data(), T, inDim, kV2Dim);
        const float* bp = bandPos + static_cast<std::size_t>(k * kV2Dim);
        for (int t = 0; t < T; ++t) {
            float* dst = h.data() + static_cast<std::size_t>((t * kV2NumBands + k) * kV2Dim);
            const float* src = tok.data() + static_cast<std::size_t>(t * kV2Dim);
            for (int d = 0; d < kV2Dim; ++d)
                dst[d] = src[d] + bp[d];
        }
        f0 += w;
    }

    std::vector<float> c1(static_cast<std::size_t>(kV2Dim * T));
    std::vector<float> c2(static_cast<std::size_t>(kV2Dim * T));
    conv1dRef(cond.data(), kV2CondChannels, T, ws.require("rf.cond_net.0.weight", {kV2Dim, kV2CondChannels, 3}).ptr(),
              ws.require("rf.cond_net.0.bias", {kV2Dim}).ptr(), kV2Dim, 3, c1.data());
    for (float& v : c1)
        v = ml::silu(v);
    conv1dRef(c1.data(), kV2Dim, T, ws.require("rf.cond_net.2.weight", {kV2Dim, kV2Dim, 3}).ptr(),
              ws.require("rf.cond_net.2.bias", {kV2Dim}).ptr(), kV2Dim, 3, c2.data());
    std::vector<float> cFeat(static_cast<std::size_t>(T * kV2Dim));
    for (int t = 0; t < T; ++t)
        for (int d = 0; d < kV2Dim; ++d)
            cFeat[static_cast<std::size_t>(t * kV2Dim + d)] = ml::silu(c2[static_cast<std::size_t>(d * T + t)]);

    applyPerBandFilm(ws, "rf.film_in", h.data(), cFeat.data(), T, kV2NumBands, kV2Dim);
    const ml::RopeTable timeRope = ml::RopeTable::make(T, kV2Dim / kV2Heads, 10000.0f);

    std::vector<float> xt(h.size());
    std::vector<float> normBuf(h.size());
    std::vector<float> qkvBuf(static_cast<std::size_t>(rows * 3 * kV2Dim));
    std::vector<float> attnBuf(h.size());
    std::vector<float> outBuf(h.size());
    std::vector<float> w12Buf(static_cast<std::size_t>(rows * 2 * kV2FfnHidden));
    std::vector<float> actBuf(static_cast<std::size_t>(rows * kV2FfnHidden));

    for (int layer = 0; layer < kV2Layers; ++layer) {
        if (cancel != nullptr && cancel->load(std::memory_order_relaxed))
            return result;
        if (layer == kV2Layers / 2)
            applyPerBandFilm(ws, "rf.film_mid", h.data(), cFeat.data(), T, kV2NumBands, kV2Dim);

        const std::string lp = "rf.layers." + std::to_string(layer);
        for (int t = 0; t < T; ++t)
            for (int k = 0; k < kV2NumBands; ++k)
                std::memcpy(xt.data() + static_cast<std::size_t>((k * T + t) * kV2Dim),
                            h.data() + static_cast<std::size_t>((t * kV2NumBands + k) * kV2Dim),
                            static_cast<std::size_t>(kV2Dim) * sizeof(float));
        runAxialBlock(ws, lp + ".time_blk", xt.data(), kV2NumBands, T, kV2Dim, kV2Heads, &timeRope, 7, kV2FfnHidden,
                      normBuf.data(), qkvBuf.data(), attnBuf.data(), outBuf.data(), w12Buf.data(), actBuf.data());
        for (int t = 0; t < T; ++t)
            for (int k = 0; k < kV2NumBands; ++k)
                std::memcpy(h.data() + static_cast<std::size_t>((t * kV2NumBands + k) * kV2Dim),
                            xt.data() + static_cast<std::size_t>((k * T + t) * kV2Dim),
                            static_cast<std::size_t>(kV2Dim) * sizeof(float));
        runAxialBlock(ws, lp + ".freq_blk", h.data(), T, kV2NumBands, kV2Dim, kV2Heads, nullptr, 0, kV2FfnHidden,
                      normBuf.data(), qkvBuf.data(), attnBuf.data(), outBuf.data(), w12Buf.data(), actBuf.data());
    }

    if (cancel != nullptr && cancel->load(std::memory_order_relaxed))
        return result;
    applyPerBandFilm(ws, "rf.film_out", h.data(), cFeat.data(), T, kV2NumBands, kV2Dim);
    ml::rmsNorm(h.data(), ws.require("rf.out_norm.weight", {kV2Dim}).ptr(), normBuf.data(), rows, kV2Dim);

    const std::size_t specPlane = static_cast<std::size_t>(kRefineBins * T);
    std::array<std::vector<float>, kLegacyStemCount * 2> sRe;
    std::array<std::vector<float>, kLegacyStemCount * 2> sIm;
    for (int i = 0; i < kLegacyStemCount * 2; ++i) {
        sRe[static_cast<std::size_t>(i)].assign(specPlane, 0.0f);
        sIm[static_cast<std::size_t>(i)].assign(specPlane, 0.0f);
    }

    f0 = 0;
    std::vector<float> hk(static_cast<std::size_t>(T * kV2Dim));
    std::vector<float> decMid(static_cast<std::size_t>(T * kV2DecHidden));
    for (int k = 0; k < kV2NumBands; ++k) {
        const int w = kBandWidthsV2[static_cast<std::size_t>(k)];
        const int outDim = (kLegacyStemCount * 9) * w;
        const auto uOut = static_cast<std::uint32_t>(outDim);
        for (int t = 0; t < T; ++t)
            std::memcpy(hk.data() + static_cast<std::size_t>(t * kV2Dim),
                        normBuf.data() + static_cast<std::size_t>((t * kV2NumBands + k) * kV2Dim),
                        static_cast<std::size_t>(kV2Dim) * sizeof(float));
        const std::string bp = "rf.band_out." + std::to_string(k);
        ml::linear(hk.data(), ws.require(bp + ".0.weight", {kV2DecHidden, kV2Dim}).ptr(),
                   ws.require(bp + ".0.bias", {kV2DecHidden}).ptr(), decMid.data(), T, kV2Dim, kV2DecHidden);
        for (float& v : decMid)
            v = ml::silu(v);
        std::vector<float> raw(static_cast<std::size_t>(T * outDim));
        ml::linear(decMid.data(), ws.require(bp + ".2.weight", {uOut, kV2DecHidden}).ptr(),
                   ws.require(bp + ".2.bias", {uOut}).ptr(), raw.data(), T, kV2DecHidden, outDim);

        for (int t = 0; t < T; ++t) {
            for (int b = 0; b < w; ++b) {
                const int bin = f0 + b;
                const std::size_t zIdx = static_cast<std::size_t>(bin * T + t);
                const float zRe[2]{zL.re[zIdx], zR.re[zIdx]};
                const float zIm[2]{zL.im[zIdx], zR.im[zIdx]};
                const float* base = raw.data() + static_cast<std::size_t>((t * w + b) * kLegacyStemCount * 9);

                float eRe[kLegacyStemCount][2];
                float eIm[kLegacyStemCount][2];
                float wLog[kLegacyStemCount];
                float maxLog = -1.0e30f;
                float sumRe[2]{0.0f, 0.0f};
                float sumIm[2]{0.0f, 0.0f};

                for (int s = 0; s < kLegacyStemCount; ++s) {
                    const float* p = base + s * 9;
                    for (int ch = 0; ch < 2; ++ch) {
                        const float mRe = 2.0f * std::tanh(p[ch]);
                        const float mIm = 2.0f * std::tanh(p[2 + ch]);
                        const float rRe = 0.25f * p[4 + ch];
                        const float rIm = 0.25f * p[6 + ch];
                        eRe[s][ch] = mRe * zRe[ch] - mIm * zIm[ch] + rRe;
                        eIm[s][ch] = mRe * zIm[ch] + mIm * zRe[ch] + rIm;
                        sumRe[ch] += eRe[s][ch];
                        sumIm[ch] += eIm[s][ch];
                    }
                    wLog[s] = p[8];
                    maxLog = std::max(maxLog, wLog[s]);
                }

                float wSum = 0.0f;
                float wMc[kLegacyStemCount];
                for (int s = 0; s < kLegacyStemCount; ++s) {
                    wMc[s] = std::exp(wLog[s] - maxLog);
                    wSum += wMc[s];
                }
                const float invW = 1.0f / std::max(wSum, 1.0e-12f);
                const float errRe[2]{zRe[0] - sumRe[0], zRe[1] - sumRe[1]};
                const float errIm[2]{zIm[0] - sumIm[0], zIm[1] - sumIm[1]};

                for (int s = 0; s < kLegacyStemCount; ++s) {
                    const float wm = wMc[s] * invW;
                    for (int ch = 0; ch < 2; ++ch) {
                        const std::size_t dstPlane = static_cast<std::size_t>(s * 2 + ch);
                        sRe[dstPlane][zIdx] = eRe[s][ch] + wm * errRe[ch];
                        sIm[dstPlane][zIdx] = eIm[s][ch] + wm * errIm[ch];
                    }
                }
            }
        }
        f0 += w;
    }

    // Map 6 legacy stems into 8 v3 slots: 0..4 -> 0..4, 5 (Room) -> 7, slots 5 & 6 (Toms, Clap) zeroed.
    constexpr std::array<int, kLegacyStemCount> kLegacyToV3{0, 1, 2, 3, 4, 7};
    ml::parallelFor(kLegacyStemCount * 2, [&](int sc, int) {
        const int s6 = sc / 2;
        const int ch = sc % 2;
        auto wav = ml::istftCenter(sRe[static_cast<std::size_t>(sc)], sIm[static_cast<std::size_t>(sc)], kRefineBins, T,
                                   kRefineFft, kRefineHop, window.data, n);
        for (float& v : wav)
            v *= rms;
        result[static_cast<std::size_t>(kLegacyToV3[static_cast<std::size_t>(s6)] * 2 + ch)] = std::move(wav);
    });
    for (int s : {5, 6}) {
        result[static_cast<std::size_t>(s * 2)].assign(static_cast<std::size_t>(n), 0.0f);
        result[static_cast<std::size_t>(s * 2 + 1)].assign(static_cast<std::size_t>(n), 0.0f);
    }
    return result;
}

} // namespace

std::vector<float> eventsToCondRoll(std::span<const Event> events, int numFrames, int hop, int primaryClasses) {
    const int nCls = (primaryClasses == 7) ? 7 : kDrumClassCount;
    const int nCh = nCls * 3;
    std::vector<float> roll(static_cast<std::size_t>(nCh * numFrames), 0.0f);
    if (numFrames <= 0)
        return roll;

    const float frameSec = static_cast<float>(hop) / static_cast<float>(kModelSampleRate);
    const float aFast = std::exp(-frameSec / 0.035f);
    const float aSlow = std::exp(-frameSec / 0.160f);

    std::vector<float> imp(static_cast<std::size_t>(nCls * numFrames), 0.0f);
    for (const auto& ev : events) {
        if (ev.muted)
            continue;
        int cls = static_cast<int>(ev.cls);
        if (nCls == 7) {
            // Fold 9-class v3 events back to 7-class v2 conditioning layout when running BBM1 weights.
            switch (ev.cls) {
            case DrumClass::kick:
                cls = 0;
                break;
            case DrumClass::mainSnare:
            case DrumClass::anySnare:
                cls = 1;
                break;
            case DrumClass::ghostSnare:
                cls = 2;
                break;
            case DrumClass::hatClosed:
                cls = 3;
                break;
            case DrumClass::hatOpen:
                cls = 4;
                break;
            case DrumClass::rideCrash:
                cls = 5;
                break;
            case DrumClass::tom:
            case DrumClass::clapRim:
            case DrumClass::auxPerc:
                cls = 6;
                break;
            }
        }
        if (cls < 0 || cls >= nCls)
            continue;
        const int f = static_cast<int>(std::lround(
            static_cast<double>(ev.timeSec) * static_cast<double>(kModelSampleRate) / static_cast<double>(hop)));
        if (f < 0 || f >= numFrames)
            continue;
        const float v = std::clamp(ev.velocity, 0.0f, 1.0f);
        imp[static_cast<std::size_t>(cls * numFrames + f)] =
            std::max(imp[static_cast<std::size_t>(cls * numFrames + f)], v);
        if (f > 0) {
            float& prev = roll[static_cast<std::size_t>(cls * numFrames + f - 1)];
            prev = std::max(prev, 0.35f * v);
        }
        float& cur = roll[static_cast<std::size_t>(cls * numFrames + f)];
        cur = std::max(cur, v);
        if (f + 1 < numFrames) {
            float& next = roll[static_cast<std::size_t>(cls * numFrames + f + 1)];
            next = std::max(next, 0.35f * v);
        }
    }

    for (int c = 0; c < nCls; ++c) {
        float ef = 0.0f;
        float es = 0.0f;
        const float* ic = imp.data() + static_cast<std::size_t>(c * numFrames);
        float* rf = roll.data() + static_cast<std::size_t>((nCls + c) * numFrames);
        float* rs = roll.data() + static_cast<std::size_t>((2 * nCls + c) * numFrames);
        for (int f = 0; f < numFrames; ++f) {
            const float v = ic[f];
            ef = std::max(v, ef * aFast);
            es = std::max(v, es * aSlow);
            rf[f] = ef;
            rs[f] = es;
        }
    }
    return roll;
}

std::array<float, kStemCount * kKitFpDim> Decompiler::extractKitFingerprint48k(std::span<const float> left,
                                                                               std::span<const float> right,
                                                                               std::span<const float> condRoll,
                                                                               int condFrames,
                                                                               const std::atomic<bool>* cancel) const {
    std::array<float, kStemCount * kKitFpDim> zero{};
    const auto& ws = weights_->storage();
    if (ws.archId != 2 || !ws.useKitFp)
        return zero;
    SharedStateV3 st;
    if (!encodeSharedAndDemixEntryV3(ws, left, right, condRoll, condFrames, cancel, st))
        return zero;
    return poolKitFingerprintV3(st.hs.data(), st.Tm, st.cond.data(), st.T);
}

std::array<std::vector<float>, kStemCount * 2> Decompiler::refine48k(std::span<const float> left,
                                                                     std::span<const float> right,
                                                                     std::span<const float> condRoll, int condFrames,
                                                                     const std::atomic<bool>* cancel,
                                                                     std::span<const float> kitFp) const {
    const auto& ws = weights_->storage();
    if (ws.archId == 2)
        return refine48kV3(ws, left, right, condRoll, condFrames, cancel, kitFp);
    return refine48kV2Legacy(ws, left, right, condRoll, condFrames, cancel);
}

} // namespace bb
