// SPDX-License-Identifier: Apache-2.0
#include "breakbone/decompiler.h"

#include "gemm.h"
#include "stft.h"
#include "weights.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <numeric>
#include <string>
#include <vector>

namespace bb {
namespace {

constexpr int kMelBins = 128;
constexpr int kModelDim = 256;
constexpr int kNumHeads = 8;
constexpr int kHeadDim = kModelDim / kNumHeads; // 32
constexpr int kConvKernel = 15;
constexpr int kFfnMult = 4;

// Conv2d with k=3x3, pad=1, stride=(strideH, 1), layout [C, H, W].
void conv2d3x3(const float* in, int cIn, int hIn, int wIn, const float* weight, int cOut, int strideH, float* out) {
    const int hOut = (hIn + 2 - 3) / strideH + 1;
    const int wOut = wIn;
    const int spatialOut = hOut * wOut;
    const int patchDim = cIn * 9;

    std::vector<float> col(static_cast<std::size_t>(patchDim) * static_cast<std::size_t>(spatialOut), 0.0f);
    for (int c = 0; c < cIn; ++c) {
        const float* inC = in + static_cast<std::size_t>(c) * static_cast<std::size_t>(hIn * wIn);
        for (int ky = 0; ky < 3; ++ky) {
            for (int kx = 0; kx < 3; ++kx) {
                float* colRow = col.data() + static_cast<std::size_t>(c * 9 + ky * 3 + kx) *
                                                 static_cast<std::size_t>(spatialOut);
                for (int oy = 0; oy < hOut; ++oy) {
                    const int iy = oy * strideH + ky - 1;
                    if (iy < 0 || iy >= hIn)
                        continue;
                    const float* inRow = inC + static_cast<std::size_t>(iy * wIn);
                    float* dstRow = colRow + static_cast<std::size_t>(oy * wOut);
                    const int xStart = std::max(0, 1 - kx);
                    const int xEnd = std::min(wOut, wIn + 1 - kx);
                    for (int ox = xStart; ox < xEnd; ++ox)
                        dstRow[ox] = inRow[ox + kx - 1];
                }
            }
        }
    }
    ml::sgemm(false, false, cOut, spatialOut, patchDim, 1.0f, weight, patchDim, col.data(), spatialOut, 0.0f, out,
              spatialOut);
}

// Conv2d 1x1 with stride=(strideH, 1), layout [C, H, W].
void conv2d1x1(const float* in, int cIn, int hIn, int wIn, const float* weight, int cOut, int strideH, float* out) {
    const int hOut = (hIn + strideH - 1) / strideH;
    const int wOut = wIn;
    const int spatialOut = hOut * wOut;
    std::vector<float> strided(static_cast<std::size_t>(cIn) * static_cast<std::size_t>(spatialOut));
    for (int c = 0; c < cIn; ++c) {
        const float* srcC = in + static_cast<std::size_t>(c) * static_cast<std::size_t>(hIn * wIn);
        float* dstC = strided.data() + static_cast<std::size_t>(c) * static_cast<std::size_t>(spatialOut);
        for (int oy = 0; oy < hOut; ++oy) {
            std::memcpy(dstC + static_cast<std::size_t>(oy * wOut),
                        srcC + static_cast<std::size_t>((oy * strideH) * wIn),
                        static_cast<std::size_t>(wOut) * sizeof(float));
        }
    }
    ml::sgemm(false, false, cOut, spatialOut, cIn, 1.0f, weight, cIn, strided.data(), spatialOut, 0.0f, out,
              spatialOut);
}

// Conv1d with k=kernel, pad=kernel/2, stride=1, layout [C, T].
void conv1d(const float* in, int cIn, int T, const float* weight, const float* bias, int cOut, int kernel, float* out) {
    const int pad = kernel / 2;
    const int patchDim = cIn * kernel;
    if (kernel == 1) {
        ml::sgemm(false, false, cOut, T, cIn, 1.0f, weight, cIn, in, T, 0.0f, out, T);
    } else {
        std::vector<float> col(static_cast<std::size_t>(patchDim) * static_cast<std::size_t>(T), 0.0f);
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

void depthwiseConv1d(const float* in, int C, int T, const float* weight, const float* bias, int kernel, float* out) {
    const int pad = kernel / 2;
    for (int c = 0; c < C; ++c) {
        const float* src = in + static_cast<std::size_t>(c * T);
        const float* w = weight + static_cast<std::size_t>(c * kernel);
        float* dst = out + static_cast<std::size_t>(c * T);
        const float b = bias != nullptr ? bias[c] : 0.0f;
        for (int t = 0; t < T; ++t) {
            float acc = b;
            for (int k = 0; k < kernel; ++k) {
                const int idx = t + k - pad;
                if (idx >= 0 && idx < T)
                    acc += src[idx] * w[k];
            }
            dst[t] = acc;
        }
    }
}

std::vector<float> resSeStage(const Weights::Storage& ws, const std::string& pfx, const float* in, int cIn, int cOut,
                              int hIn, int T) {
    const int hOut = hIn / 2;
    const int sp = hOut * T;
    const auto uCin = static_cast<std::uint32_t>(cIn);
    const auto uCout = static_cast<std::uint32_t>(cOut);
    const int mid = std::max(8, cOut / 4);
    const auto uMid = static_cast<std::uint32_t>(mid);

    std::vector<float> h(static_cast<std::size_t>(cOut) * static_cast<std::size_t>(sp));
    conv2d3x3(in, cIn, hIn, T, ws.require(pfx + ".conv1.weight", {uCout, uCin, 3, 3}).ptr(), cOut, 2, h.data());
    ml::groupNorm(h.data(), ws.require(pfx + ".gn1.weight", {uCout}).ptr(),
                  ws.require(pfx + ".gn1.bias", {uCout}).ptr(), cOut, sp, 8);
    for (float& v : h)
        v = ml::silu(v);

    std::vector<float> h2(h.size());
    conv2d3x3(h.data(), cOut, hOut, T, ws.require(pfx + ".conv2.weight", {uCout, uCout, 3, 3}).ptr(), cOut, 1,
              h2.data());
    ml::groupNorm(h2.data(), ws.require(pfx + ".gn2.weight", {uCout}).ptr(),
                  ws.require(pfx + ".gn2.bias", {uCout}).ptr(), cOut, sp, 8);

    std::vector<float> avg(static_cast<std::size_t>(cOut));
    const double invSp = 1.0 / static_cast<double>(sp);
    for (int c = 0; c < cOut; ++c) {
        const float* p = h2.data() + static_cast<std::size_t>(c * sp);
        double s = 0.0;
        for (int i = 0; i < sp; ++i)
            s += static_cast<double>(p[i]);
        avg[static_cast<std::size_t>(c)] = static_cast<float>(s * invSp);
    }
    std::vector<float> seMid(static_cast<std::size_t>(mid));
    ml::linear(avg.data(), ws.require(pfx + ".se.fc1.weight", {uMid, uCout, 1, 1}).ptr(),
               ws.require(pfx + ".se.fc1.bias", {uMid}).ptr(), seMid.data(), 1, cOut, mid);
    for (float& v : seMid)
        v = ml::silu(v);
    std::vector<float> seGate(static_cast<std::size_t>(cOut));
    ml::linear(seMid.data(), ws.require(pfx + ".se.fc2.weight", {uCout, uMid, 1, 1}).ptr(),
               ws.require(pfx + ".se.fc2.bias", {uCout}).ptr(), seGate.data(), 1, mid, cOut);
    for (int c = 0; c < cOut; ++c) {
        const float g = ml::sigmoid(seGate[static_cast<std::size_t>(c)]);
        float* p = h2.data() + static_cast<std::size_t>(c * sp);
        for (int i = 0; i < sp; ++i)
            p[i] *= g;
    }

    std::vector<float> skip(h2.size());
    conv2d1x1(in, cIn, hIn, T, ws.require(pfx + ".skip.weight", {uCout, uCin, 1, 1}).ptr(), cOut, 2, skip.data());
    for (std::size_t i = 0; i < h2.size(); ++i)
        h2[i] = ml::silu(h2[i] + skip[i]);
    return h2;
}

void logMelChannel(std::span<const float> signal, int nFft, const Tensor& win, const Tensor& melFb, int targetT,
                   float* dst128xT) {
    const auto stft = ml::stftReflect(signal, nFft, kTranscribeHop, win.data);
    const int nBins = stft.nBins;
    std::vector<float> mag(static_cast<std::size_t>(nBins) * static_cast<std::size_t>(targetT));
    for (int b = 0; b < nBins; ++b) {
        for (int t = 0; t < targetT; ++t) {
            const std::size_t src = static_cast<std::size_t>(b * stft.nFrames + t);
            const std::size_t dst = static_cast<std::size_t>(b * targetT + t);
            mag[dst] = std::hypot(stft.re[src], stft.im[src]);
        }
    }
    ml::sgemm(false, false, kMelBins, targetT, nBins, 1.0f, melFb.ptr(), nBins, mag.data(), targetT, 0.0f, dst128xT,
              targetT);
    const int n = kMelBins * targetT;
    for (int i = 0; i < n; ++i)
        dst128xT[i] = std::log1p(12.0f * dst128xT[i]);
}

void runConformerFfn(const Weights::Storage& ws, const std::string& pfx, const float* x, float* out, int T) {
    constexpr int kHidden = kModelDim * kFfnMult;
    std::vector<float> h(static_cast<std::size_t>(T * kModelDim));
    ml::layerNorm(x, ws.require(pfx + ".ln.weight", {kModelDim}).ptr(), ws.require(pfx + ".ln.bias", {kModelDim}).ptr(),
                  h.data(), T, kModelDim);
    std::vector<float> mid(static_cast<std::size_t>(T * kHidden));
    ml::linear(h.data(), ws.require(pfx + ".fc1.weight", {kHidden, kModelDim}).ptr(),
               ws.require(pfx + ".fc1.bias", {kHidden}).ptr(), mid.data(), T, kModelDim, kHidden);
    for (float& v : mid)
        v = ml::silu(v);
    ml::linear(mid.data(), ws.require(pfx + ".fc2.weight", {kModelDim, kHidden}).ptr(),
               ws.require(pfx + ".fc2.bias", {kModelDim}).ptr(), out, T, kHidden, kModelDim);
}

// Native v3 9-class decoder matching `model_transcribe_v3.py::decode_events_v3` bit-for-bit!
std::vector<Event> decodeEventsV3(const float* probs, const float* offPred, const float* velPred, int T,
                                  const std::vector<float>& thr) {
    constexpr std::array<int, kDrumClassCount> kRefractory{12, 12, 7, 11, 7, 14, 12, 12, 8};

    std::vector<Event> raw;
    for (int c = 0; c < kDrumClassCount; ++c) {
        const float* p = probs + static_cast<std::size_t>(c * T);
        const float* of = offPred + static_cast<std::size_t>(c * T);
        const float* vl = velPred + static_cast<std::size_t>(c * T);
        const float th = c < static_cast<int>(thr.size()) ? thr[static_cast<std::size_t>(c)] : 0.44f;
        const int ref = kRefractory[static_cast<std::size_t>(c)];

        std::vector<std::pair<float, int>> peaks;
        for (int f = 1; f < T - 1; ++f) {
            if (p[f] >= th && p[f] >= p[f - 1] && p[f] >= p[f + 1])
                peaks.emplace_back(p[f], f);
        }
        std::stable_sort(peaks.begin(), peaks.end(), [](const auto& a, const auto& b) { return a.first > b.first; });

        std::vector<int> kept;
        for (const auto& [conf, f] : peaks) {
            bool ok = true;
            for (int kf : kept) {
                if (std::abs(f - kf) < ref) {
                    ok = false;
                    break;
                }
            }
            if (!ok)
                continue;
            kept.push_back(f);
            const float tSec =
                std::max(0.0f, (static_cast<float>(f) + of[f]) * static_cast<float>(kTranscribeHop) /
                                   static_cast<float>(kModelSampleRate));
            const float vel = std::clamp(vl[f], 0.05f, 1.0f);
            raw.push_back(Event{tSec, static_cast<DrumClass>(c), vel, conf, false});
        }
    }

    // Resolve rare simultaneous main_snare (1) + ghost_snare (2) within 15 ms -> keep stronger raw prob.
    std::stable_sort(raw.begin(), raw.end(), [](const Event& a, const Event& b) { return a.timeSec < b.timeSec; });
    std::vector<Event> cleaned;
    cleaned.reserve(raw.size());
    for (const auto& ev : raw) {
        const int c = static_cast<int>(ev.cls);
        if (c == 1 || c == 2) {
            bool conflict = false;
            for (int j = static_cast<int>(cleaned.size()) - 1; j >= 0; --j) {
                const auto& old = cleaned[static_cast<std::size_t>(j)];
                if (ev.timeSec - old.timeSec > 0.015f)
                    break;
                const int cj = static_cast<int>(old.cls);
                if ((cj == 1 || cj == 2) && cj != c) {
                    const int fCur = std::clamp(
                        static_cast<int>(std::lround(static_cast<double>(ev.timeSec) * kModelSampleRate / kTranscribeHop)),
                        0, T - 1);
                    const int fOld = std::clamp(
                        static_cast<int>(std::lround(static_cast<double>(old.timeSec) * kModelSampleRate / kTranscribeHop)),
                        0, T - 1);
                    if (probs[static_cast<std::size_t>(c * T + fCur)] > probs[static_cast<std::size_t>(cj * T + fOld)])
                        cleaned[static_cast<std::size_t>(j)] = ev;
                    conflict = true;
                    break;
                }
            }
            if (conflict)
                continue;
        }
        cleaned.push_back(ev);
    }
    std::stable_sort(cleaned.begin(), cleaned.end(), [](const Event& a, const Event& b) { return a.timeSec < b.timeSec; });
    return cleaned;
}

// Legacy BBM1 (v2 7-class + any_snare) decoder mapping cleanly onto v3 DrumClass enum.
DrumClass mapV2ClassToV3(int v2Cls) noexcept {
    switch (v2Cls) {
    case 0:
        return DrumClass::kick;
    case 1:
        return DrumClass::mainSnare;
    case 2:
        return DrumClass::ghostSnare;
    case 3:
        return DrumClass::hatClosed;
    case 4:
        return DrumClass::hatOpen;
    case 5:
        return DrumClass::rideCrash;
    case 6:
        return DrumClass::tom;
    default:
        return DrumClass::anySnare;
    }
}

std::vector<Event> decodeEventsV2(const float* probs, const float* offPred, const float* velPred, int T,
                                  const std::vector<float>& thr) {
    constexpr std::array<int, 8> kRefractory{12, 12, 7, 7, 12, 9, 10, 7};
    auto getThr = [&](int idx) { return idx < static_cast<int>(thr.size()) ? thr[static_cast<std::size_t>(idx)] : 0.46f; };

    std::vector<Event> events;
    auto pickChannel = [&](int c) {
        const float* p = probs + static_cast<std::size_t>(c * T);
        const float* of = offPred + static_cast<std::size_t>(c * T);
        const float* vl = velPred + static_cast<std::size_t>(c * T);
        const float th = getThr(c);
        std::vector<std::pair<float, int>> peaks;
        for (int f = 1; f < T - 1; ++f) {
            if (p[f] >= th && p[f] >= p[f - 1] && p[f] > p[f + 1])
                peaks.emplace_back(p[f], f);
        }
        std::sort(peaks.begin(), peaks.end(), [](const auto& a, const auto& b) {
            return a.first != b.first ? a.first > b.first : a.second > b.second;
        });
        std::vector<std::uint8_t> occupied(static_cast<std::size_t>(T), 0);
        const int ref = kRefractory[static_cast<std::size_t>(c)];
        for (const auto& [conf, f] : peaks) {
            const int lo = std::max(0, f - ref);
            const int hi = std::min(T, f + ref + 1);
            bool clash = false;
            for (int k = lo; k < hi; ++k) {
                if (occupied[static_cast<std::size_t>(k)]) {
                    clash = true;
                    break;
                }
            }
            if (clash)
                continue;
            occupied[static_cast<std::size_t>(f)] = 1;
            const float tSec =
                std::max(0.0f, (static_cast<float>(f) + of[f]) * static_cast<float>(kTranscribeHop) /
                                   static_cast<float>(kModelSampleRate));
            events.push_back(Event{tSec, mapV2ClassToV3(c), vl[f], conf, false});
        }
    };

    for (int c : {0, 3, 4, 5, 6})
        pickChannel(c);

    std::vector<float> snScore(static_cast<std::size_t>(T));
    const float* pMainArr = probs + static_cast<std::size_t>(1 * T);
    const float* pGhostArr = probs + static_cast<std::size_t>(2 * T);
    const float* pAnyArr = probs + static_cast<std::size_t>(7 * T);
    for (int f = 0; f < T; ++f)
        snScore[static_cast<std::size_t>(f)] = std::max(pAnyArr[f], std::max(pMainArr[f], pGhostArr[f]));

    const float snThr = std::min({getThr(1), getThr(2), getThr(7)});
    std::vector<std::pair<float, int>> peaks;
    for (int f = 1; f < T - 1; ++f) {
        const float cur = snScore[static_cast<std::size_t>(f)];
        if (cur >= snThr && cur >= snScore[static_cast<std::size_t>(f - 1)] &&
            cur > snScore[static_cast<std::size_t>(f + 1)])
            peaks.emplace_back(cur, f);
    }
    std::sort(peaks.begin(), peaks.end(), [](const auto& a, const auto& b) {
        return a.first != b.first ? a.first > b.first : a.second > b.second;
    });
    std::vector<std::uint8_t> occupied(static_cast<std::size_t>(T), 0);
    const int ref = kRefractory[2];
    for (const auto& [conf, f] : peaks) {
        const int lo = std::max(0, f - ref);
        const int hi = std::min(T, f + ref + 1);
        bool clash = false;
        for (int k = lo; k < hi; ++k) {
            if (occupied[static_cast<std::size_t>(k)]) {
                clash = true;
                break;
            }
        }
        if (clash)
            continue;
        float pMain = 0.0f;
        float pGhost = 0.0f;
        for (int k = std::max(0, f - 1); k < std::min(T, f + 2); ++k) {
            pMain = std::max(pMain, pMainArr[k]);
            pGhost = std::max(pGhost, pGhostArr[k]);
        }
        if (pMain < getThr(1) && pGhost < getThr(2) && pAnyArr[f] < getThr(7) + 0.08f)
            continue;
        occupied[static_cast<std::size_t>(f)] = 1;
        const int cls = pMain >= pGhost ? 1 : 2;
        const float off = std::max(pMain, pGhost) >= 0.35f ? offPred[static_cast<std::size_t>(cls * T + f)]
                                                           : offPred[static_cast<std::size_t>(7 * T + f)];
        const float vel = velPred[static_cast<std::size_t>(7 * T + f)];
        const float tSec = std::max(0.0f, (static_cast<float>(f) + off) * static_cast<float>(kTranscribeHop) /
                                              static_cast<float>(kModelSampleRate));
        events.push_back(Event{tSec, mapV2ClassToV3(cls), vel, conf, false});
    }

    std::sort(events.begin(), events.end(), [](const Event& a, const Event& b) { return a.timeSec < b.timeSec; });
    return events;
}

} // namespace

TranscribeRaw Decompiler::transcribe48k(std::span<const float> left, std::span<const float> right,
                                        const std::atomic<bool>* cancel) const {
    const int n = static_cast<int>(std::min(left.size(), right.size()));
    const int targetT = n / kTranscribeHop;
    const auto& ws = weights_->storage();
    const int outClasses = ws.transcribeClasses; // 10 for v3 (BBM2), 8 for v2 (BBM1)
    const int numLayers = (outClasses == 10) ? 6 : 5;

    TranscribeRaw raw;
    raw.numClasses = outClasses;
    if (targetT <= 2)
        return raw;
    raw.frames = targetT;

    const float invS2 = 0.70710678f;
    std::vector<float> mid(static_cast<std::size_t>(n));
    std::vector<float> side(static_cast<std::size_t>(n));
    for (int i = 0; i < n; ++i) {
        const auto idx = static_cast<std::size_t>(i);
        mid[idx] = (left[idx] + right[idx]) * invS2;
        side[idx] = (left[idx] - right[idx]) * invS2;
    }

    const int planeSize = kMelBins * targetT;
    std::vector<float> feats(static_cast<std::size_t>(4 * planeSize), 0.0f);
    logMelChannel(mid, 512, ws.require("tr.frontend.win512", {512}), ws.require("tr.frontend.mel512", {128, 257}),
                  targetT, feats.data());
    logMelChannel(mid, 2048, ws.require("tr.frontend.win2048", {2048}), ws.require("tr.frontend.mel2048", {128, 1025}),
                  targetT, feats.data() + static_cast<std::size_t>(planeSize));
    {
        const float* ch0 = feats.data();
        float* ch2 = feats.data() + static_cast<std::size_t>(2 * planeSize);
        for (int m = 0; m < kMelBins; ++m) {
            const float* src = ch0 + static_cast<std::size_t>(m * targetT);
            float* dst = ch2 + static_cast<std::size_t>(m * targetT);
            dst[0] = 0.0f;
            for (int t = 1; t < targetT; ++t)
                dst[t] = std::max(0.0f, src[t] - src[t - 1]);
        }
    }
    logMelChannel(side, 1024, ws.require("tr.frontend.win1024", {1024}), ws.require("tr.frontend.mel1024", {128, 513}),
                  targetT, feats.data() + static_cast<std::size_t>(3 * planeSize));

    for (int c = 0; c < 4; ++c) {
        float* p = feats.data() + static_cast<std::size_t>(c * planeSize);
        double mean = 0.0;
        for (int i = 0; i < planeSize; ++i)
            mean += static_cast<double>(p[i]);
        mean /= static_cast<double>(planeSize);
        double var = 0.0;
        for (int i = 0; i < planeSize; ++i) {
            const double d = static_cast<double>(p[i]) - mean;
            var += d * d;
        }
        const float stdv = std::max(1.0e-4f, std::sqrt(static_cast<float>(var / static_cast<double>(planeSize - 1))));
        const float invStd = 1.0f / stdv;
        const float mf = static_cast<float>(mean);
        for (int i = 0; i < planeSize; ++i)
            p[i] = (p[i] - mf) * invStd;
    }
    raw.features = feats;
    if (cancel != nullptr && cancel->load(std::memory_order_relaxed))
        return raw;

    std::vector<float> h(static_cast<std::size_t>(32 * planeSize));
    conv2d3x3(feats.data(), 4, 128, targetT, ws.require("tr.stem_in.0.weight", {32, 4, 3, 3}).ptr(), 32, 1, h.data());
    ml::groupNorm(h.data(), ws.require("tr.stem_in.1.weight", {32}).ptr(), ws.require("tr.stem_in.1.bias", {32}).ptr(),
                  32, planeSize, 8);
    for (float& v : h)
        v = ml::silu(v);

    h = resSeStage(ws, "tr.stage1", h.data(), 32, 48, 128, targetT);
    h = resSeStage(ws, "tr.stage2", h.data(), 48, 64, 64, targetT);
    h = resSeStage(ws, "tr.stage3", h.data(), 64, 96, 32, targetT);
    h = resSeStage(ws, "tr.stage4", h.data(), 96, 128, 16, targetT);
    if (cancel != nullptr && cancel->load(std::memory_order_relaxed))
        return raw;

    std::vector<float> flat(static_cast<std::size_t>(targetT * 1024));
    for (int f = 0; f < 1024; ++f) {
        const float* src = h.data() + static_cast<std::size_t>(f * targetT);
        for (int t = 0; t < targetT; ++t)
            flat[static_cast<std::size_t>(t * 1024 + f)] = src[t];
    }
    std::vector<float> x(static_cast<std::size_t>(targetT * kModelDim));
    std::vector<float> xTmp(x.size());
    ml::linear(flat.data(), ws.require("tr.proj.0.weight", {kModelDim, 1024}).ptr(),
               ws.require("tr.proj.0.bias", {kModelDim}).ptr(), xTmp.data(), targetT, 1024, kModelDim);
    ml::layerNorm(xTmp.data(), ws.require("tr.proj.1.weight", {kModelDim}).ptr(),
                  ws.require("tr.proj.1.bias", {kModelDim}).ptr(), x.data(), targetT, kModelDim);

    const ml::RopeTable rope = ml::RopeTable::make(targetT, kHeadDim, 10000.0f);
    std::vector<float> qkv(static_cast<std::size_t>(targetT * 3 * kModelDim));
    std::vector<float> attnOut(x.size());
    std::vector<float> convIn(x.size());
    std::vector<float> pw1Out(static_cast<std::size_t>(targetT * 2 * kModelDim));
    std::vector<float> gluOut(x.size());
    std::vector<float> dwOut(x.size());
    std::vector<float> pw2Out(x.size());

    for (int layer = 0; layer < numLayers; ++layer) {
        if (cancel != nullptr && cancel->load(std::memory_order_relaxed))
            return raw;
        const std::string bp = "tr.blocks." + std::to_string(layer);

        runConformerFfn(ws, bp + ".ff1", x.data(), xTmp.data(), targetT);
        for (std::size_t i = 0; i < x.size(); ++i)
            x[i] += 0.5f * xTmp[i];

        ml::layerNorm(x.data(), ws.require(bp + ".attn_ln.weight", {kModelDim}).ptr(),
                      ws.require(bp + ".attn_ln.bias", {kModelDim}).ptr(), xTmp.data(), targetT, kModelDim);
        ml::linear(xTmp.data(), ws.require(bp + ".attn.qkv.weight", {3 * kModelDim, kModelDim}).ptr(), nullptr,
                   qkv.data(), targetT, kModelDim, 3 * kModelDim);

        ml::parallelFor(kNumHeads, [&](int head, int) {
            std::vector<float> q(static_cast<std::size_t>(targetT * kHeadDim));
            std::vector<float> k(static_cast<std::size_t>(targetT * kHeadDim));
            std::vector<float> v(static_cast<std::size_t>(targetT * kHeadDim));
            std::vector<float> o(static_cast<std::size_t>(targetT * kHeadDim));
            std::vector<float> s(static_cast<std::size_t>(targetT * targetT));
            for (int t = 0; t < targetT; ++t) {
                const float* row = qkv.data() + static_cast<std::size_t>(t * 3 * kModelDim);
                std::memcpy(q.data() + static_cast<std::size_t>(t * kHeadDim), row + head * kHeadDim,
                            static_cast<std::size_t>(kHeadDim) * sizeof(float));
                std::memcpy(k.data() + static_cast<std::size_t>(t * kHeadDim), row + kModelDim + head * kHeadDim,
                            static_cast<std::size_t>(kHeadDim) * sizeof(float));
                std::memcpy(v.data() + static_cast<std::size_t>(t * kHeadDim), row + 2 * kModelDim + head * kHeadDim,
                            static_cast<std::size_t>(kHeadDim) * sizeof(float));
            }
            rope.apply(q.data(), k.data(), kHeadDim);
            ml::attentionHead(q.data(), k.data(), v.data(), o.data(), s.data(), targetT, kHeadDim);
            for (int t = 0; t < targetT; ++t) {
                std::memcpy(attnOut.data() + static_cast<std::size_t>(t * kModelDim + head * kHeadDim),
                            o.data() + static_cast<std::size_t>(t * kHeadDim),
                            static_cast<std::size_t>(kHeadDim) * sizeof(float));
            }
        });
        ml::linear(attnOut.data(), ws.require(bp + ".attn.proj.weight", {kModelDim, kModelDim}).ptr(),
                   ws.require(bp + ".attn.proj.bias", {kModelDim}).ptr(), xTmp.data(), targetT, kModelDim, kModelDim);
        for (std::size_t i = 0; i < x.size(); ++i)
            x[i] += xTmp[i];

        ml::layerNorm(x.data(), ws.require(bp + ".conv.ln.weight", {kModelDim}).ptr(),
                      ws.require(bp + ".conv.ln.bias", {kModelDim}).ptr(), xTmp.data(), targetT, kModelDim);
        for (int t = 0; t < targetT; ++t) {
            for (int d = 0; d < kModelDim; ++d)
                convIn[static_cast<std::size_t>(d * targetT + t)] = xTmp[static_cast<std::size_t>(t * kModelDim + d)];
        }
        conv1d(convIn.data(), kModelDim, targetT, ws.require(bp + ".conv.pw1.weight", {2 * kModelDim, kModelDim, 1}).ptr(),
               ws.require(bp + ".conv.pw1.bias", {2 * kModelDim}).ptr(), 2 * kModelDim, 1, pw1Out.data());
        for (int d = 0; d < kModelDim; ++d) {
            const float* a = pw1Out.data() + static_cast<std::size_t>(d * targetT);
            const float* b = pw1Out.data() + static_cast<std::size_t>((d + kModelDim) * targetT);
            float* g = gluOut.data() + static_cast<std::size_t>(d * targetT);
            for (int t = 0; t < targetT; ++t)
                g[t] = a[t] * ml::sigmoid(b[t]);
        }
        depthwiseConv1d(gluOut.data(), kModelDim, targetT,
                        ws.require(bp + ".conv.dw.weight", {kModelDim, 1, kConvKernel}).ptr(),
                        ws.require(bp + ".conv.dw.bias", {kModelDim}).ptr(), kConvKernel, dwOut.data());
        ml::groupNorm(dwOut.data(), ws.require(bp + ".conv.gn.weight", {kModelDim}).ptr(),
                      ws.require(bp + ".conv.gn.bias", {kModelDim}).ptr(), kModelDim, targetT, 8);
        for (float& v : dwOut)
            v = ml::silu(v);
        conv1d(dwOut.data(), kModelDim, targetT, ws.require(bp + ".conv.pw2.weight", {kModelDim, kModelDim, 1}).ptr(),
               ws.require(bp + ".conv.pw2.bias", {kModelDim}).ptr(), kModelDim, 1, pw2Out.data());
        for (int t = 0; t < targetT; ++t) {
            for (int d = 0; d < kModelDim; ++d)
                x[static_cast<std::size_t>(t * kModelDim + d)] += pw2Out[static_cast<std::size_t>(d * targetT + t)];
        }

        runConformerFfn(ws, bp + ".ff2", x.data(), xTmp.data(), targetT);
        for (std::size_t i = 0; i < x.size(); ++i)
            x[i] += 0.5f * xTmp[i];
        ml::layerNorm(x.data(), ws.require(bp + ".out_ln.weight", {kModelDim}).ptr(),
                      ws.require(bp + ".out_ln.bias", {kModelDim}).ptr(), xTmp.data(), targetT, kModelDim);
        x.swap(xTmp);
    }

    std::vector<float> xt(x.size());
    for (int t = 0; t < targetT; ++t) {
        for (int d = 0; d < kModelDim; ++d)
            xt[static_cast<std::size_t>(d * targetT + t)] = x[static_cast<std::size_t>(t * kModelDim + d)];
    }

    const auto uOutC = static_cast<std::uint32_t>(outClasses);
    auto runHead = [&](const std::string& pfx) {
        std::vector<float> h1(static_cast<std::size_t>(128 * targetT));
        conv1d(xt.data(), kModelDim, targetT, ws.require(pfx + ".0.weight", {128, kModelDim, 3}).ptr(),
               ws.require(pfx + ".0.bias", {128}).ptr(), 128, 3, h1.data());
        for (float& v : h1)
            v = ml::silu(v);
        std::vector<float> out(static_cast<std::size_t>(outClasses * targetT));
        conv1d(h1.data(), 128, targetT, ws.require(pfx + ".2.weight", {uOutC, 128, 1}).ptr(),
               ws.require(pfx + ".2.bias", {uOutC}).ptr(), outClasses, 1, out.data());
        return out;
    };

    raw.onsetProbs = runHead("tr.head_onset");
    for (float& v : raw.onsetProbs)
        v = ml::sigmoid(v);

    raw.offsetPred = runHead("tr.head_offset");
    for (float& v : raw.offsetPred)
        v = 0.5f * std::tanh(v);

    raw.velPred = runHead("tr.head_vel");
    for (float& v : raw.velPred)
        v = ml::sigmoid(v);

    raw.events = (outClasses == 10)
                     ? decodeEventsV3(raw.onsetProbs.data(), raw.offsetPred.data(), raw.velPred.data(), targetT,
                                      weights_->thresholds())
                     : decodeEventsV2(raw.onsetProbs.data(), raw.offsetPred.data(), raw.velPred.data(), targetT,
                                      weights_->thresholds());
    return raw;
}

} // namespace bb
