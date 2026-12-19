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

constexpr int kDim = 160;
constexpr int kLayers = 6;
constexpr int kHeads = 5;
constexpr int kHeadDim = kDim / kHeads; // 32
constexpr int kFfnHidden = 240;         // 1.5x * 160
constexpr int kDecHidden = 112;
constexpr int kConvK = 7;
constexpr int kNumBands = 24;

constexpr std::array<int, kNumBands> kBandWidths{
    2, 2, 2, 2, 4, 4, 4, 4, 4, 4, 12, 12, 12, 14, 14, 24, 28, 32, 36, 40, 56, 64, 68, 69};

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

void applyPerBandFilm(const Weights::Storage& ws, const std::string& pfx, float* hTKD, const float* cFeatTD, int T) {
    std::vector<float> gt(static_cast<std::size_t>(T * kDim));
    std::vector<float> bt(static_cast<std::size_t>(T * kDim));
    ml::linear(cFeatTD, ws.require(pfx + ".gamma_t.weight", {kDim, kDim}).ptr(),
               ws.require(pfx + ".gamma_t.bias", {kDim}).ptr(), gt.data(), T, kDim, kDim);
    ml::linear(cFeatTD, ws.require(pfx + ".beta_t.weight", {kDim, kDim}).ptr(),
               ws.require(pfx + ".beta_t.bias", {kDim}).ptr(), bt.data(), T, kDim, kDim);
    const float* gb = ws.require(pfx + ".gamma_b", {1, 1, kNumBands, kDim}).ptr();
    const float* bb = ws.require(pfx + ".beta_b", {1, 1, kNumBands, kDim}).ptr();

    for (int t = 0; t < T; ++t) {
        const float* gtRow = gt.data() + static_cast<std::size_t>(t * kDim);
        const float* btRow = bt.data() + static_cast<std::size_t>(t * kDim);
        for (int k = 0; k < kNumBands; ++k) {
            float* hRow = hTKD + static_cast<std::size_t>((t * kNumBands + k) * kDim);
            const float* gbRow = gb + static_cast<std::size_t>(k * kDim);
            const float* bbRow = bb + static_cast<std::size_t>(k * kDim);
            for (int d = 0; d < kDim; ++d) {
                const float g = gtRow[d] * gbRow[d];
                const float b = btRow[d] * bbRow[d];
                hRow[d] = hRow[d] * (1.0f + g) + b;
            }
        }
    }
}

void runSwiglu(const Weights::Storage& ws, const std::string& pfx, float* x, float* normBuf, float* w12Buf,
               float* actBuf, float* outBuf, int rows) {
    ml::rmsNorm(x, ws.require(pfx + ".norm2.weight", {kDim}).ptr(), normBuf, rows, kDim);
    ml::linear(normBuf, ws.require(pfx + ".w12.weight", {2 * kFfnHidden, kDim}).ptr(), nullptr, w12Buf, rows, kDim,
               2 * kFfnHidden);
    for (int r = 0; r < rows; ++r) {
        const float* src = w12Buf + static_cast<std::size_t>(r * 2 * kFfnHidden);
        float* dst = actBuf + static_cast<std::size_t>(r * kFfnHidden);
        for (int d = 0; d < kFfnHidden; ++d)
            dst[d] = ml::silu(src[d]) * src[d + kFfnHidden];
    }
    ml::linear(actBuf, ws.require(pfx + ".w3.weight", {kDim, kFfnHidden}).ptr(), nullptr, outBuf, rows, kFfnHidden,
               kDim);
    const std::size_t total = static_cast<std::size_t>(rows * kDim);
    for (std::size_t i = 0; i < total; ++i)
        x[i] += outBuf[i];
}

} // namespace

std::vector<float> eventsToCondRoll(std::span<const Event> events, int numFrames, int hop) {
    std::vector<float> roll(static_cast<std::size_t>(kCondChannels * numFrames), 0.0f);
    if (numFrames <= 0)
        return roll;

    const float frameSec = static_cast<float>(hop) / static_cast<float>(kModelSampleRate);
    const float aFast = std::exp(-frameSec / 0.035f);
    const float aSlow = std::exp(-frameSec / 0.160f);

    std::vector<float> imp(static_cast<std::size_t>(kDrumClassCount * numFrames), 0.0f);
    for (const auto& ev : events) {
        if (ev.muted)
            continue;
        const int cls = static_cast<int>(ev.cls);
        if (cls < 0 || cls >= kDrumClassCount)
            continue;
        const int f = static_cast<int>(
            std::lround(static_cast<double>(ev.timeSec) * static_cast<double>(kModelSampleRate) /
                        static_cast<double>(hop)));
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

    for (int c = 0; c < kDrumClassCount; ++c) {
        float ef = 0.0f;
        float es = 0.0f;
        const float* ic = imp.data() + static_cast<std::size_t>(c * numFrames);
        float* rf = roll.data() + static_cast<std::size_t>((7 + c) * numFrames);
        float* rs = roll.data() + static_cast<std::size_t>((14 + c) * numFrames);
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

std::array<std::vector<float>, kStemCount * 2> Decompiler::refine48k(std::span<const float> left,
                                                                     std::span<const float> right,
                                                                     std::span<const float> condRoll21xT,
                                                                     int condFrames,
                                                                     const std::atomic<bool>* cancel) const {
    const int n = static_cast<int>(std::min(left.size(), right.size()));
    std::array<std::vector<float>, kStemCount * 2> result;
    if (n <= 0)
        return result;

    const auto& ws = weights_->storage();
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
    const int rows = T * kNumBands;

    // Align conditioning roll to T frames.
    std::vector<float> cond(static_cast<std::size_t>(kCondChannels * T), 0.0f);
    const int copyT = std::min(T, condFrames);
    for (int c = 0; c < kCondChannels; ++c) {
        std::memcpy(cond.data() + static_cast<std::size_t>(c * T),
                    condRoll21xT.data() + static_cast<std::size_t>(c * condFrames),
                    static_cast<std::size_t>(copyT) * sizeof(float));
    }

    // Power-compressed stereo STFT features -> 24 band tokens in [T, K, D].
    std::vector<float> h(static_cast<std::size_t>(rows * kDim));
    const float* bandPos = ws.require("rf.band_pos", {1, 1, kNumBands, kDim}).ptr();
    int f0 = 0;
    for (int k = 0; k < kNumBands; ++k) {
        const int w = kBandWidths[static_cast<std::size_t>(k)];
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
        std::vector<float> tok(static_cast<std::size_t>(T * kDim));
        const std::string pfx = "rf.band_in." + std::to_string(k);
        ml::rmsNorm(sl.data(), ws.require(pfx + ".0.weight", {uIn}).ptr(), normed.data(), T, inDim);
        ml::linear(normed.data(), ws.require(pfx + ".1.weight", {kDim, uIn}).ptr(),
                   ws.require(pfx + ".1.bias", {kDim}).ptr(), tok.data(), T, inDim, kDim);
        const float* bp = bandPos + static_cast<std::size_t>(k * kDim);
        for (int t = 0; t < T; ++t) {
            float* dst = h.data() + static_cast<std::size_t>((t * kNumBands + k) * kDim);
            const float* src = tok.data() + static_cast<std::size_t>(t * kDim);
            for (int d = 0; d < kDim; ++d)
                dst[d] = src[d] + bp[d];
        }
        f0 += w;
    }

    // Stage-1 conditioning encoder: (21, T) -> (160, T) -> transpose (T, 160).
    std::vector<float> c1(static_cast<std::size_t>(kDim * T));
    std::vector<float> c2(static_cast<std::size_t>(kDim * T));
    conv1dRef(cond.data(), kCondChannels, T, ws.require("rf.cond_net.0.weight", {kDim, kCondChannels, 3}).ptr(),
              ws.require("rf.cond_net.0.bias", {kDim}).ptr(), kDim, 3, c1.data());
    for (float& v : c1)
        v = ml::silu(v);
    conv1dRef(c1.data(), kDim, T, ws.require("rf.cond_net.2.weight", {kDim, kDim, 3}).ptr(),
              ws.require("rf.cond_net.2.bias", {kDim}).ptr(), kDim, 3, c2.data());
    std::vector<float> cFeat(static_cast<std::size_t>(T * kDim));
    for (int t = 0; t < T; ++t) {
        for (int d = 0; d < kDim; ++d)
            cFeat[static_cast<std::size_t>(t * kDim + d)] = ml::silu(c2[static_cast<std::size_t>(d * T + t)]);
    }

    applyPerBandFilm(ws, "rf.film_in", h.data(), cFeat.data(), T);

    // Scratch buffers reused across all 6 Dual-Axis RoFormer layers.
    std::vector<float> xt(h.size());
    std::vector<float> normBuf(h.size());
    std::vector<float> qkvBuf(static_cast<std::size_t>(rows * 3 * kDim));
    std::vector<float> attnBuf(h.size());
    std::vector<float> outBuf(h.size());
    std::vector<float> w12Buf(static_cast<std::size_t>(rows * 2 * kFfnHidden));
    std::vector<float> actBuf(static_cast<std::size_t>(rows * kFfnHidden));

    for (int layer = 0; layer < kLayers; ++layer) {
        if (cancel != nullptr && cancel->load(std::memory_order_relaxed))
            return result;
        if (layer == kLayers / 2)
            applyPerBandFilm(ws, "rf.film_mid", h.data(), cFeat.data(), T);

        const std::string lp = "rf.layers." + std::to_string(layer);

        // --- 1. Time-Axis RoPE Attention + Depthwise Attack Conv (k=7) + SwiGLU ---
        // Transpose h[T, K, D] -> xt[K, T, D].
        for (int t = 0; t < T; ++t) {
            for (int k = 0; k < kNumBands; ++k) {
                std::memcpy(xt.data() + static_cast<std::size_t>((k * T + t) * kDim),
                            h.data() + static_cast<std::size_t>((t * kNumBands + k) * kDim),
                            static_cast<std::size_t>(kDim) * sizeof(float));
            }
        }
        const std::string tp = lp + ".time_blk";
        ml::rmsNorm(xt.data(), ws.require(tp + ".norm1.weight", {kDim}).ptr(), normBuf.data(), rows, kDim);
        ml::linear(normBuf.data(), ws.require(tp + ".qkv.weight", {3 * kDim, kDim}).ptr(), nullptr, qkvBuf.data(), rows,
                   kDim, 3 * kDim);

        ml::parallelFor(kNumBands * kHeads, [&](int kh, int) {
            const int band = kh / kHeads;
            const int head = kh % kHeads;
            std::vector<float> q(static_cast<std::size_t>(T * kHeadDim));
            std::vector<float> kMat(static_cast<std::size_t>(T * kHeadDim));
            std::vector<float> v(static_cast<std::size_t>(T * kHeadDim));
            std::vector<float> o(static_cast<std::size_t>(T * kHeadDim));
            std::vector<float> s(static_cast<std::size_t>(T * T));
            const std::size_t bandBase = static_cast<std::size_t>(band * T);
            for (int t = 0; t < T; ++t) {
                const float* row = qkvBuf.data() + (bandBase + static_cast<std::size_t>(t)) * 3 * kDim;
                std::memcpy(q.data() + static_cast<std::size_t>(t * kHeadDim), row + head * kHeadDim,
                            static_cast<std::size_t>(kHeadDim) * sizeof(float));
                std::memcpy(kMat.data() + static_cast<std::size_t>(t * kHeadDim), row + kDim + head * kHeadDim,
                            static_cast<std::size_t>(kHeadDim) * sizeof(float));
                std::memcpy(v.data() + static_cast<std::size_t>(t * kHeadDim), row + 2 * kDim + head * kHeadDim,
                            static_cast<std::size_t>(kHeadDim) * sizeof(float));
            }
            ml::applyRopeInPlace(q.data(), kMat.data(), T, kHeadDim);
            ml::attentionHead(q.data(), kMat.data(), v.data(), o.data(), s.data(), T, kHeadDim);
            for (int t = 0; t < T; ++t) {
                std::memcpy(attnBuf.data() + (bandBase + static_cast<std::size_t>(t)) * kDim + head * kHeadDim,
                            o.data() + static_cast<std::size_t>(t * kHeadDim),
                            static_cast<std::size_t>(kHeadDim) * sizeof(float));
            }
        });
        ml::linear(attnBuf.data(), ws.require(tp + ".proj.weight", {kDim, kDim}).ptr(), nullptr, outBuf.data(), rows,
                   kDim, kDim);
        for (std::size_t i = 0; i < xt.size(); ++i)
            xt[i] += outBuf[i];

        // Depthwise attack conv (k=7) + pointwise conv along T for each band.
        ml::rmsNorm(xt.data(), ws.require(tp + ".conv_norm.weight", {kDim}).ptr(), normBuf.data(), rows, kDim);
        const float* dwW = ws.require(tp + ".dw.weight", {kDim, 1, kConvK}).ptr();
        const float* dwB = ws.require(tp + ".dw.bias", {kDim}).ptr();
        const float* pwW = ws.require(tp + ".pw.weight", {kDim, kDim, 1}).ptr();
        const float* pwB = ws.require(tp + ".pw.bias", {kDim}).ptr();
        constexpr int kPad = kConvK / 2;
        for (int band = 0; band < kNumBands; ++band) {
            const float* bIn = normBuf.data() + static_cast<std::size_t>(band * T * kDim);
            float* bDw = attnBuf.data() + static_cast<std::size_t>(band * T * kDim);
            for (int t = 0; t < T; ++t) {
                float* dst = bDw + static_cast<std::size_t>(t * kDim);
                for (int d = 0; d < kDim; ++d) {
                    const float* wd = dwW + static_cast<std::size_t>(d * kConvK);
                    float acc = dwB[d];
                    for (int tap = 0; tap < kConvK; ++tap) {
                        const int ti = t + tap - kPad;
                        if (ti >= 0 && ti < T)
                            acc += bIn[static_cast<std::size_t>(ti * kDim + d)] * wd[tap];
                    }
                    dst[d] = ml::silu(acc);
                }
            }
        }
        ml::linear(attnBuf.data(), pwW, pwB, outBuf.data(), rows, kDim, kDim);
        for (std::size_t i = 0; i < xt.size(); ++i)
            xt[i] += outBuf[i];

        runSwiglu(ws, tp, xt.data(), normBuf.data(), w12Buf.data(), actBuf.data(), outBuf.data(), rows);

        // Transpose xt[K, T, D] -> h[T, K, D].
        for (int t = 0; t < T; ++t) {
            for (int k = 0; k < kNumBands; ++k) {
                std::memcpy(h.data() + static_cast<std::size_t>((t * kNumBands + k) * kDim),
                            xt.data() + static_cast<std::size_t>((k * T + t) * kDim),
                            static_cast<std::size_t>(kDim) * sizeof(float));
            }
        }

        // --- 2. Cross-Band Frequency Attention (no RoPE) + SwiGLU ---
        const std::string fp = lp + ".freq_blk";
        ml::rmsNorm(h.data(), ws.require(fp + ".norm1.weight", {kDim}).ptr(), normBuf.data(), rows, kDim);
        ml::linear(normBuf.data(), ws.require(fp + ".qkv.weight", {3 * kDim, kDim}).ptr(), nullptr, qkvBuf.data(), rows,
                   kDim, 3 * kDim);

        ml::parallelFor(T, [&](int t, int) {
            float q[kNumBands * kHeadDim];
            float kMat[kNumBands * kHeadDim];
            float v[kNumBands * kHeadDim];
            float o[kNumBands * kHeadDim];
            float s[kNumBands * kNumBands];
            const std::size_t tBase = static_cast<std::size_t>(t * kNumBands);
            for (int head = 0; head < kHeads; ++head) {
                for (int b = 0; b < kNumBands; ++b) {
                    const float* row = qkvBuf.data() + (tBase + static_cast<std::size_t>(b)) * 3 * kDim;
                    std::memcpy(q + b * kHeadDim, row + head * kHeadDim,
                                static_cast<std::size_t>(kHeadDim) * sizeof(float));
                    std::memcpy(kMat + b * kHeadDim, row + kDim + head * kHeadDim,
                                static_cast<std::size_t>(kHeadDim) * sizeof(float));
                    std::memcpy(v + b * kHeadDim, row + 2 * kDim + head * kHeadDim,
                                static_cast<std::size_t>(kHeadDim) * sizeof(float));
                }
                ml::attentionHead(q, kMat, v, o, s, kNumBands, kHeadDim);
                for (int b = 0; b < kNumBands; ++b) {
                    std::memcpy(attnBuf.data() + (tBase + static_cast<std::size_t>(b)) * kDim + head * kHeadDim,
                                o + b * kHeadDim, static_cast<std::size_t>(kHeadDim) * sizeof(float));
                }
            }
        });
        ml::linear(attnBuf.data(), ws.require(fp + ".proj.weight", {kDim, kDim}).ptr(), nullptr, outBuf.data(), rows,
                   kDim, kDim);
        for (std::size_t i = 0; i < h.size(); ++i)
            h[i] += outBuf[i];

        runSwiglu(ws, fp, h.data(), normBuf.data(), w12Buf.data(), actBuf.data(), outBuf.data(), rows);
    }

    if (cancel != nullptr && cancel->load(std::memory_order_relaxed))
        return result;

    applyPerBandFilm(ws, "rf.film_out", h.data(), cFeat.data(), T);
    ml::rmsNorm(h.data(), ws.require("rf.out_norm.weight", {kDim}).ptr(), normBuf.data(), rows, kDim);

    // Band decoders + Complex Ratio Mask + Residual + Exact Mixture-Consistent Projection.
    const std::size_t specPlane = static_cast<std::size_t>(kRefineBins * T);
    std::array<std::vector<float>, kStemCount * 2> sRe;
    std::array<std::vector<float>, kStemCount * 2> sIm;
    for (int i = 0; i < kStemCount * 2; ++i) {
        sRe[static_cast<std::size_t>(i)].assign(specPlane, 0.0f);
        sIm[static_cast<std::size_t>(i)].assign(specPlane, 0.0f);
    }

    f0 = 0;
    std::vector<float> hk(static_cast<std::size_t>(T * kDim));
    std::vector<float> decMid(static_cast<std::size_t>(T * kDecHidden));
    for (int k = 0; k < kNumBands; ++k) {
        const int w = kBandWidths[static_cast<std::size_t>(k)];
        const int outDim = (kStemCount * 9) * w;
        const auto uOut = static_cast<std::uint32_t>(outDim);
        for (int t = 0; t < T; ++t) {
            std::memcpy(hk.data() + static_cast<std::size_t>(t * kDim),
                        normBuf.data() + static_cast<std::size_t>((t * kNumBands + k) * kDim),
                        static_cast<std::size_t>(kDim) * sizeof(float));
        }
        const std::string bp = "rf.band_out." + std::to_string(k);
        ml::linear(hk.data(), ws.require(bp + ".0.weight", {kDecHidden, kDim}).ptr(),
                   ws.require(bp + ".0.bias", {kDecHidden}).ptr(), decMid.data(), T, kDim, kDecHidden);
        for (float& v : decMid)
            v = ml::silu(v);
        std::vector<float> raw(static_cast<std::size_t>(T * outDim));
        ml::linear(decMid.data(), ws.require(bp + ".2.weight", {uOut, kDecHidden}).ptr(),
                   ws.require(bp + ".2.bias", {uOut}).ptr(), raw.data(), T, kDecHidden, outDim);

        for (int t = 0; t < T; ++t) {
            for (int b = 0; b < w; ++b) {
                const int bin = f0 + b;
                const std::size_t zIdx = static_cast<std::size_t>(bin * T + t);
                const float zRe[2]{zL.re[zIdx], zR.re[zIdx]};
                const float zIm[2]{zL.im[zIdx], zR.im[zIdx]};
                const float* base = raw.data() + static_cast<std::size_t>((t * w + b) * kStemCount * 9);

                float eRe[kStemCount][2];
                float eIm[kStemCount][2];
                float wLog[kStemCount];
                float maxLog = -1.0e30f;
                float sumRe[2]{0.0f, 0.0f};
                float sumIm[2]{0.0f, 0.0f};

                for (int s = 0; s < kStemCount; ++s) {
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

    // Parallel iSTFT across the 12 stem channels, rescaled by RMS.
    ml::parallelFor(kStemCount * 2, [&](int sc, int) {
        const auto idx = static_cast<std::size_t>(sc);
        auto wav = ml::istftCenter(sRe[idx], sIm[idx], kRefineBins, T, kRefineFft, kRefineHop, window.data, n);
        for (float& v : wav)
            v *= rms;
        result[idx] = std::move(wav);
    });
    return result;
}

} // namespace bb
