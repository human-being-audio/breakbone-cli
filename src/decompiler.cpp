// SPDX-License-Identifier: Apache-2.0
#include "breakbone/decompiler.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <mutex>
#include <numbers>
#include <stdexcept>
#include <thread>
#include <vector>

namespace bb {
namespace {

constexpr double kPi = std::numbers::pi;

int resolveThreads(int requested, std::size_t numJobs) noexcept {
    if (numJobs <= 1)
        return 1;
    int t = requested;
    if (t <= 0) {
        const unsigned hw = std::thread::hardware_concurrency();
        // Default to half hardware threads (capped at 8) to avoid Accelerate / BLAS oversubscription.
        t = hw > 0 ? std::clamp(static_cast<int>(hw / 2), 1, 8) : 4;
    }
    return std::clamp(t, 1, static_cast<int>(numJobs));
}

// Windowed-sinc (Blackman-Harris, 16 taps per side) offline resampler for arbitrary sample rates.
std::vector<float> resampleSinc(std::span<const float> src, int srcRate, int dstRate, int targetOutLen = -1) {
    if (src.empty() || srcRate <= 0 || dstRate <= 0)
        return {};
    if (srcRate == dstRate && (targetOutLen < 0 || static_cast<int>(src.size()) == targetOutLen))
        return {src.begin(), src.end()};

    const int nIn = static_cast<int>(src.size());
    const int nOut = targetOutLen > 0
                         ? targetOutLen
                         : std::max(1, static_cast<int>(std::llround(static_cast<double>(nIn) *
                                                                     static_cast<double>(dstRate) /
                                                                     static_cast<double>(srcRate))));
    std::vector<float> out(static_cast<std::size_t>(nOut), 0.0f);
    const double ratio = static_cast<double>(srcRate) / static_cast<double>(dstRate);
    const double cutoff = std::min(1.0, static_cast<double>(dstRate) / static_cast<double>(srcRate)) * 0.96;
    constexpr int kRadius = 16;

    for (int i = 0; i < nOut; ++i) {
        const double pos = static_cast<double>(i) * ratio;
        const int center = static_cast<int>(std::floor(pos));
        double acc = 0.0;
        double wSum = 0.0;
        for (int k = -kRadius + 1; k <= kRadius; ++k) {
            const int idx = center + k;
            if (idx < 0 || idx >= nIn)
                continue;
            const double d = pos - static_cast<double>(idx);
            const double x = d * cutoff;
            const double sinc = std::abs(x) < 1.0e-9 ? 1.0 : std::sin(kPi * x) / (kPi * x);
            const double u = (d + static_cast<double>(kRadius)) / static_cast<double>(2 * kRadius);
            const double win = 0.35875 - 0.48829 * std::cos(2.0 * kPi * u) + 0.14128 * std::cos(4.0 * kPi * u) -
                               0.01168 * std::cos(6.0 * kPi * u);
            const double w = sinc * win;
            acc += static_cast<double>(src[static_cast<std::size_t>(idx)]) * w;
            wSum += w;
        }
        out[static_cast<std::size_t>(i)] = wSum > 1.0e-9 ? static_cast<float>(acc / wSum) : 0.0f;
    }
    return out;
}

// Parallel chunked Stage 1 transcription for arbitrary track lengths (> 6.5 s uses 4 s chunks with 0.5 s overlap).
std::vector<Event> transcribe48kArbitrary(const Decompiler& decompiler, std::span<const float> left,
                                          std::span<const float> right, const DecompileOptions& opts) {
    const int N = static_cast<int>(std::min(left.size(), right.size()));
    constexpr int kMaxSingle = static_cast<int>(6.5 * kModelSampleRate);
    if (N <= kMaxSingle) {
        if (opts.progress)
            opts.progress("transcribe", 0, 1);
        const int pad = (kTranscribeHop - (N % kTranscribeHop)) % kTranscribeHop;
        TranscribeRaw raw;
        if (pad == 0) {
            raw = decompiler.transcribe48k(left, right, opts.cancel);
        } else {
            std::vector<float> pL(static_cast<std::size_t>(N + pad), 0.0f);
            std::vector<float> pR(static_cast<std::size_t>(N + pad), 0.0f);
            std::copy_n(left.data(), N, pL.data());
            std::copy_n(right.data(), N, pR.data());
            raw = decompiler.transcribe48k(pL, pR, opts.cancel);
        }
        const float dur = static_cast<float>(N) / static_cast<float>(kModelSampleRate);
        std::erase_if(raw.events, [dur](const Event& e) { return e.timeSec >= dur; });
        if (opts.progress)
            opts.progress("transcribe", 1, 1);
        return raw.events;
    }

    constexpr int kChunk = 4 * kModelSampleRate;
    constexpr int kStep = static_cast<int>(3.5 * kModelSampleRate);
    std::vector<int> starts;
    for (int s0 = 0; s0 < N; s0 += kStep)
        starts.push_back(s0);

    const std::size_t numChunks = starts.size();
    const int numWorkers = resolveThreads(opts.threads, numChunks);
    const float totalDur = static_cast<float>(N) / static_cast<float>(kModelSampleRate);

    if (opts.progress)
        opts.progress("transcribe", 0, static_cast<int>(numChunks));

    std::atomic<std::size_t> nextIdx{0};
    std::atomic<int> doneCount{0};
    std::atomic<bool> failed{false};
    std::mutex mergeMu;
    std::vector<Event> merged;

    auto worker = [&] {
        std::vector<float> segL(static_cast<std::size_t>(kChunk));
        std::vector<float> segR(static_cast<std::size_t>(kChunk));
        while (true) {
            if (failed.load(std::memory_order_relaxed) ||
                (opts.cancel != nullptr && opts.cancel->load(std::memory_order_relaxed)))
                return;
            const std::size_t ci = nextIdx.fetch_add(1, std::memory_order_relaxed);
            if (ci >= numChunks)
                return;
            const int s0 = starts[ci];
            const int segN = std::min(kChunk, N - s0);
            std::fill(segL.begin(), segL.end(), 0.0f);
            std::fill(segR.begin(), segR.end(), 0.0f);
            std::copy_n(left.data() + s0, segN, segL.data());
            std::copy_n(right.data() + s0, segN, segR.data());

            auto raw = decompiler.transcribe48k(segL, segR, opts.cancel);
            if (opts.cancel != nullptr && opts.cancel->load(std::memory_order_relaxed)) {
                failed.store(true, std::memory_order_relaxed);
                return;
            }

            const float t0 = static_cast<float>(s0) / static_cast<float>(kModelSampleRate);
            const float keepLo = s0 == 0 ? 0.0f : t0 + 0.25f;
            const float keepHi = (s0 + kChunk >= N) ? totalDur : t0 + 3.75f;
            std::vector<Event> local;
            for (auto ev : raw.events) {
                ev.timeSec += t0;
                if (ev.timeSec >= keepLo && ev.timeSec < keepHi)
                    local.push_back(ev);
            }

            const std::lock_guard<std::mutex> lock(mergeMu);
            merged.insert(merged.end(), local.begin(), local.end());
            const int done = doneCount.fetch_add(1, std::memory_order_relaxed) + 1;
            if (opts.progress)
                opts.progress("transcribe", done, static_cast<int>(numChunks));
        }
    };

    if (numWorkers == 1) {
        worker();
    } else {
        std::vector<std::thread> pool;
        pool.reserve(static_cast<std::size_t>(numWorkers));
        for (int t = 0; t < numWorkers; ++t)
            pool.emplace_back(worker);
        for (auto& th : pool)
            th.join();
    }

    if (failed.load(std::memory_order_relaxed) ||
        (opts.cancel != nullptr && opts.cancel->load(std::memory_order_relaxed)))
        return {};

    std::sort(merged.begin(), merged.end(), [](const Event& a, const Event& b) {
        if (a.timeSec != b.timeSec)
            return a.timeSec < b.timeSec;
        return static_cast<int>(a.cls) < static_cast<int>(b.cls);
    });
    return merged;
}

// Parallel bounded-memory raised-cosine overlap-add Stage 2 separation preserving exact unity null.
std::array<std::vector<float>, kStemCount * 2> refine48kArbitrary(const Decompiler& decompiler, const Weights& weights,
                                                                  std::span<const float> left,
                                                                  std::span<const float> right,
                                                                  std::span<const Event> events,
                                                                  const DecompileOptions& opts) {
    const int N = static_cast<int>(std::min(left.size(), right.size()));
    const int primaryCls = (weights.archId() == 2) ? kDrumClassCount : 7;
    constexpr int kMaxSingle = static_cast<int>(5.5 * kModelSampleRate);
    constexpr int kChunk = 4 * kModelSampleRate;
    constexpr int kOverlap = static_cast<int>(0.75 * kModelSampleRate);

    if (N <= kMaxSingle) {
        if (opts.progress)
            opts.progress("refine", 0, 1);
        const int T = N / kRefineHop + 1;
        const auto cond = eventsToCondRoll(events, T, kRefineHop, primaryCls);
        auto stems = decompiler.refine48k(left, right, cond, T, opts.cancel);
        if (opts.progress && !stems[0].empty())
            opts.progress("refine", 1, 1);
        return stems;
    }

    // Optional Pass-1 Global Kit Fingerprint pooling across up to 5 representative track windows (v3-C)!
    std::vector<float> globalFp;
    if (opts.useGlobalKitFp && weights.hasGlobalKitFp() && weights.archId() == 2) {
        constexpr int kNumSampleWins = 5;
        std::array<std::array<float, kStemCount * kKitFpDim>, kNumSampleWins> fps{};
        const double maxStart = std::max(0.0, static_cast<double>(N - kChunk));
        const int fpWorkers = resolveThreads(opts.threads, kNumSampleWins);
        std::atomic<int> fpNext{0};
        auto fpWork = [&] {
            while (true) {
                if (opts.cancel != nullptr && opts.cancel->load(std::memory_order_relaxed))
                    return;
                const int wi = fpNext.fetch_add(1, std::memory_order_relaxed);
                if (wi >= kNumSampleWins)
                    return;
                const int s0 = static_cast<int>(
                    std::llround(maxStart * static_cast<double>(wi) / static_cast<double>(kNumSampleWins - 1)));
                const int segN = std::min(kChunk, N - s0);
                const float t0 = static_cast<float>(s0) / static_cast<float>(kModelSampleRate);
                const float t1 = static_cast<float>(s0 + segN) / static_cast<float>(kModelSampleRate);
                std::vector<Event> subEvents;
                for (const auto& ev : events) {
                    if (ev.timeSec >= t0 - 0.05f && ev.timeSec <= t1 + 0.05f) {
                        Event sh = ev;
                        sh.timeSec -= t0;
                        subEvents.push_back(sh);
                    }
                }
                const int T = segN / kRefineHop + 1;
                const auto cond = eventsToCondRoll(subEvents, T, kRefineHop, primaryCls);
                fps[static_cast<std::size_t>(wi)] = decompiler.extractKitFingerprint48k(
                    left.subspan(static_cast<std::size_t>(s0), static_cast<std::size_t>(segN)),
                    right.subspan(static_cast<std::size_t>(s0), static_cast<std::size_t>(segN)), cond, T, opts.cancel);
            }
        };
        if (fpWorkers == 1) {
            fpWork();
        } else {
            std::vector<std::thread> pool;
            for (int t = 0; t < fpWorkers; ++t)
                pool.emplace_back(fpWork);
            for (auto& th : pool)
                th.join();
        }
        if (opts.cancel != nullptr && opts.cancel->load(std::memory_order_relaxed))
            return {};
        globalFp.assign(kStemCount * kKitFpDim, 0.0f);
        for (int wi = 0; wi < kNumSampleWins; ++wi)
            for (std::size_t i = 0; i < globalFp.size(); ++i)
                globalFp[i] += fps[static_cast<std::size_t>(wi)][i] * (1.0f / static_cast<float>(kNumSampleWins));
    }

    const int step = kChunk - kOverlap;
    std::vector<int> starts;
    for (int s0 = 0; s0 < std::max(1, N - kChunk); s0 += step)
        starts.push_back(s0);
    if (starts.empty() || starts.back() + kChunk < N)
        starts.push_back(std::max(0, N - kChunk));

    const std::size_t numChunks = starts.size();
    const int numWorkers = resolveThreads(opts.threads, numChunks);

    if (opts.progress)
        opts.progress("refine", 0, static_cast<int>(numChunks));

    std::array<std::vector<double>, kStemCount * 2> acc;
    for (auto& v : acc)
        v.assign(static_cast<std::size_t>(N), 0.0);
    std::vector<double> wAcc(static_cast<std::size_t>(N), 0.0);

    std::atomic<std::size_t> nextIdx{0};
    std::atomic<int> doneCount{0};
    std::atomic<bool> failed{false};
    std::mutex accMu;

    auto worker = [&] {
        std::vector<float> segL(static_cast<std::size_t>(kChunk));
        std::vector<float> segR(static_cast<std::size_t>(kChunk));
        std::vector<double> w(static_cast<std::size_t>(kChunk));
        while (true) {
            if (failed.load(std::memory_order_relaxed) ||
                (opts.cancel != nullptr && opts.cancel->load(std::memory_order_relaxed)))
                return;
            const std::size_t ci = nextIdx.fetch_add(1, std::memory_order_relaxed);
            if (ci >= numChunks)
                return;

            const int s0 = starts[ci];
            const int segN = std::min(kChunk, N - s0);
            std::fill(segL.begin(), segL.end(), 0.0f);
            std::fill(segR.begin(), segR.end(), 0.0f);
            std::copy_n(left.data() + s0, segN, segL.data());
            std::copy_n(right.data() + s0, segN, segR.data());

            const float t0 = static_cast<float>(s0) / static_cast<float>(kModelSampleRate);
            const float t1 = static_cast<float>(s0 + kChunk) / static_cast<float>(kModelSampleRate);
            std::vector<Event> subEvents;
            for (const auto& ev : events) {
                if (ev.timeSec >= t0 - 0.05f && ev.timeSec <= t1 + 0.05f) {
                    Event shifted = ev;
                    shifted.timeSec -= t0;
                    subEvents.push_back(shifted);
                }
            }

            const int T = kChunk / kRefineHop + 1;
            const auto cond = eventsToCondRoll(subEvents, T, kRefineHop, primaryCls);
            const auto chunkStems = decompiler.refine48k(segL, segR, cond, T, opts.cancel, globalFp);
            if (chunkStems[0].empty()) {
                failed.store(true, std::memory_order_relaxed);
                return;
            }

            std::fill_n(w.data(), segN, 1.0);
            if (ci > 0) {
                const int prevEnd = starts[ci - 1] + std::min(kChunk, N - starts[ci - 1]);
                const int ovIn = std::min(segN, prevEnd - s0);
                for (int i = 0; i < ovIn; ++i)
                    w[static_cast<std::size_t>(i)] *=
                        0.5 * (1.0 - std::cos(kPi * static_cast<double>(i) / static_cast<double>(ovIn)));
            }
            if (ci + 1 < numChunks) {
                const int nextS0 = starts[ci + 1];
                const int ovOut = (s0 + segN) - nextS0;
                for (int i = 0; i < ovOut; ++i) {
                    const double fadeIn =
                        0.5 * (1.0 - std::cos(kPi * static_cast<double>(i) / static_cast<double>(ovOut)));
                    w[static_cast<std::size_t>(segN - ovOut + i)] *= (1.0 - fadeIn);
                }
            }

            const std::lock_guard<std::mutex> lock(accMu);
            for (int sc = 0; sc < kStemCount * 2; ++sc) {
                auto& dst = acc[static_cast<std::size_t>(sc)];
                const auto& src = chunkStems[static_cast<std::size_t>(sc)];
                for (int i = 0; i < segN; ++i)
                    dst[static_cast<std::size_t>(s0 + i)] +=
                        static_cast<double>(src[static_cast<std::size_t>(i)]) * w[static_cast<std::size_t>(i)];
            }
            for (int i = 0; i < segN; ++i)
                wAcc[static_cast<std::size_t>(s0 + i)] += w[static_cast<std::size_t>(i)];

            const int done = doneCount.fetch_add(1, std::memory_order_relaxed) + 1;
            if (opts.progress)
                opts.progress("refine", done, static_cast<int>(numChunks));
        }
    };

    if (numWorkers == 1) {
        worker();
    } else {
        std::vector<std::thread> pool;
        pool.reserve(static_cast<std::size_t>(numWorkers));
        for (int t = 0; t < numWorkers; ++t)
            pool.emplace_back(worker);
        for (auto& th : pool)
            th.join();
    }

    if (failed.load(std::memory_order_relaxed))
        return {};

    std::array<std::vector<float>, kStemCount * 2> out;
    for (int sc = 0; sc < kStemCount * 2; ++sc) {
        auto& dst = out[static_cast<std::size_t>(sc)];
        const auto& src = acc[static_cast<std::size_t>(sc)];
        dst.resize(static_cast<std::size_t>(N));
        for (int i = 0; i < N; ++i)
            dst[static_cast<std::size_t>(i)] = static_cast<float>(
                src[static_cast<std::size_t>(i)] / std::max(1.0e-12, wAcc[static_cast<std::size_t>(i)]));
    }
    return out;
}

} // namespace

Decompiler::Decompiler(std::shared_ptr<const Weights> weights) : weights_(std::move(weights)) {
    if (!weights_)
        throw std::invalid_argument("Decompiler requires non-null Weights");
}

std::array<std::vector<float>, kLegacyStemCount * 2> foldStems8To6(
    const std::array<std::vector<float>, kStemCount * 2>& s8) {
    std::array<std::vector<float>, kLegacyStemCount * 2> s6;
    const std::size_t n = s8[0].size();
    for (int i = 0; i < 4; ++i) {
        s6[static_cast<std::size_t>(i * 2)] = s8[static_cast<std::size_t>(i * 2)];
        s6[static_cast<std::size_t>(i * 2 + 1)] = s8[static_cast<std::size_t>(i * 2 + 1)];
    }
    // Stem 4 (Ride/Perc) = Ride/Crash (4) + Toms (5) + Clap/Perc (6).
    for (int ch = 0; ch < 2; ++ch) {
        auto& dst = s6[static_cast<std::size_t>(4 * 2 + ch)];
        dst.resize(n);
        const auto& a = s8[static_cast<std::size_t>(4 * 2 + ch)];
        const auto& b = s8[static_cast<std::size_t>(5 * 2 + ch)];
        const auto& c = s8[static_cast<std::size_t>(6 * 2 + ch)];
        for (std::size_t i = 0; i < n; ++i)
            dst[i] = a[i] + b[i] + c[i];
    }
    // Stem 5 (Room) = v3 Stem 7 (Room).
    s6[10] = s8[14];
    s6[11] = s8[15];
    return s6;
}

void estimateTempo(int numSamples, int sampleRate, std::span<const Event> events, float& outBpm, int& outBars) {
    if (numSamples <= 0 || sampleRate <= 0) {
        outBpm = 120.0f;
        outBars = 2;
        return;
    }
    const double durSec = static_cast<double>(numSamples) / static_cast<double>(sampleRate);

    if (durSec <= 20.0) {
        int bestBars = 2;
        double bestBpm = 120.0;
        double bestCost = 1.0e9;
        for (int bars : {1, 2, 4, 8}) {
            const double bpm = (static_cast<double>(bars) * 4.0 * 60.0) / std::max(0.1, durSec);
            double cost = 0.0;
            if (bpm < 80.0)
                cost = (80.0 - bpm) * 4.0;
            else if (bpm > 190.0)
                cost = (bpm - 190.0) * 4.0;
            else
                cost = std::abs(bpm - 135.0) * 0.1;
            if (cost < bestCost) {
                bestCost = cost;
                bestBars = bars;
                bestBpm = bpm;
            }
        }
        outBpm = static_cast<float>(std::clamp(bestBpm, 40.0, 260.0));
        outBars = bestBars;
        return;
    }

    std::vector<double> anchors;
    anchors.reserve(events.size());
    for (const auto& ev : events) {
        if (!ev.muted && (ev.cls == DrumClass::kick || ev.cls == DrumClass::mainSnare))
            anchors.push_back(static_cast<double>(ev.timeSec));
    }
    if (anchors.size() < 4) {
        outBpm = 120.0f;
        outBars = std::max(1, static_cast<int>(std::llround(durSec * 120.0 / 240.0)));
        return;
    }

    constexpr int kMinBpm = 70;
    constexpr int kMaxBpm = 195;
    std::array<double, kMaxBpm - kMinBpm + 1> hist{};
    for (std::size_t i = 0; i < anchors.size(); ++i) {
        for (std::size_t j = i + 1; j < std::min(anchors.size(), i + 8); ++j) {
            const double dt = anchors[j] - anchors[i];
            if (dt < 0.15 || dt > 2.2)
                continue;
            double bpm = 60.0 / dt;
            while (bpm < static_cast<double>(kMinBpm))
                bpm *= 2.0;
            while (bpm > static_cast<double>(kMaxBpm))
                bpm *= 0.5;
            const int bin = std::clamp(static_cast<int>(std::llround(bpm)) - kMinBpm, 0, kMaxBpm - kMinBpm);
            hist[static_cast<std::size_t>(bin)] += 1.0;
            if (bin > 0)
                hist[static_cast<std::size_t>(bin - 1)] += 0.5;
            if (bin + 1 <= kMaxBpm - kMinBpm)
                hist[static_cast<std::size_t>(bin + 1)] += 0.5;
        }
    }
    int bestBin = 120 - kMinBpm;
    double bestScore = -1.0;
    for (int b = 0; b <= kMaxBpm - kMinBpm; ++b) {
        if (hist[static_cast<std::size_t>(b)] > bestScore) {
            bestScore = hist[static_cast<std::size_t>(b)];
            bestBin = b;
        }
    }
    outBpm = static_cast<float>(kMinBpm + bestBin);
    outBars = std::max(1, static_cast<int>(std::llround(durSec * static_cast<double>(outBpm) / 240.0)));
}

void removePhantomEvents(std::vector<Event>& events, std::span<const float> left, std::span<const float> right,
                         int sampleRate) {
    constexpr double kFaintPower = 1.0e-6;   // -60 dBFS
    constexpr double kAttackRatio = 3.98107; // 6 dB
    constexpr double kSilencePower = 1.0e-14;
    constexpr int kPreBlocks = 12;
    const int n = static_cast<int>(std::min(left.size(), right.size()));
    const int block = std::max(1, sampleRate / 200); // 5 ms

    struct Power {
        double full = 0.0;
        double high = 0.0; // of the first difference, so a faint hat still shows over low-frequency rumble
    };
    const auto blockPower = [&](int start) {
        Power p;
        const int lo = std::max(1, start);
        const int hi = std::min(n, start + block);
        for (int i = lo; i < hi; ++i) {
            const auto u = static_cast<std::size_t>(i);
            for (const auto& x : {left, right}) {
                const double v = static_cast<double>(x[u]);
                const double d = v - static_cast<double>(x[u - 1]);
                p.full += v * v;
                p.high += d * d;
            }
        }
        const double count = 2.0 * std::max(1, hi - lo);
        return Power{p.full / count, p.high / count};
    };
    const auto median = [](std::vector<double>& v) {
        if (v.empty())
            return 0.0;
        const auto mid = v.begin() + static_cast<std::ptrdiff_t>(v.size() / 2);
        std::nth_element(v.begin(), mid, v.end());
        return *mid;
    };

    std::erase_if(events, [&](const Event& e) {
        const int onset = static_cast<int>(std::lround(e.timeSec * static_cast<float>(sampleRate)));
        Power hit; // loudest 5 ms from 10 ms before the reported onset to 25 ms after it
        for (int k = -2; k < 5; ++k) {
            const Power p = blockPower(onset + k * block);
            hit.full = std::max(hit.full, p.full);
            hit.high = std::max(hit.high, p.high);
        }
        if (hit.full >= kFaintPower)
            return false;

        std::vector<double> preFull;
        std::vector<double> preHigh;
        for (int k = 3; k < 3 + kPreBlocks && onset - k * block >= 0; ++k) {
            const Power p = blockPower(onset - k * block);
            preFull.push_back(p.full);
            preHigh.push_back(p.high);
        }
        return hit.full < kAttackRatio * std::max(kSilencePower, median(preFull)) &&
               hit.high < kAttackRatio * std::max(kSilencePower, median(preHigh));
    });
}

double measureUnityNullDb(const DecompiledBreak& brk) noexcept {
    if (!brk.valid())
        return 0.0;
    double errSq = 0.0;
    double origSq = 0.0;
    for (int ch = 0; ch < 2; ++ch) {
        const auto& orig = brk.original[static_cast<std::size_t>(ch)];
        for (int i = 0; i < brk.numSamples; ++i) {
            const auto u = static_cast<std::size_t>(i);
            double sum = 0.0;
            for (int s = 0; s < kStemCount; ++s)
                sum += static_cast<double>(brk.stems[static_cast<std::size_t>(s * 2 + ch)][u]);
            const double ref = static_cast<double>(orig[u]);
            const double diff = sum - ref;
            errSq += diff * diff;
            origSq += ref * ref;
        }
    }
    if (origSq <= 1.0e-20)
        return -140.0;
    return 10.0 * std::log10(std::max(1.0e-20, errSq) / origSq);
}

DecompiledBreak Decompiler::decompile(std::span<const float> left, std::span<const float> right, int sampleRate,
                                      const DecompileOptions& options) const {
    const int nExt = static_cast<int>(std::min(left.size(), right.size()));
    DecompiledBreak out;
    if (nExt <= 0 || sampleRate <= 0)
        return out;

    out.sampleRate = sampleRate;
    out.numSamples = nExt;
    out.activeStemCount = weights_->stemCount();
    out.original[0].assign(left.begin(), left.begin() + nExt);
    out.original[1].assign(right.begin(), right.begin() + nExt);

    std::vector<float> workL = resampleSinc(out.original[0], sampleRate, kModelSampleRate);
    std::vector<float> workR = resampleSinc(out.original[1], sampleRate, kModelSampleRate);

    out.events = transcribe48kArbitrary(*this, workL, workR, options);
    if (options.cancel != nullptr && options.cancel->load(std::memory_order_relaxed))
        return {};

    removePhantomEvents(out.events, workL, workR, kModelSampleRate);

    estimateTempo(nExt, sampleRate, out.events, out.detectedBpm, out.detectedBars);

    auto stems48 = refine48kArbitrary(*this, *weights_, workL, workR, out.events, options);
    if (stems48[0].empty())
        return {};

    if (sampleRate == kModelSampleRate) {
        out.stems = std::move(stems48);
    } else {
        for (int sc = 0; sc < kStemCount * 2; ++sc) {
            out.stems[static_cast<std::size_t>(sc)] =
                resampleSinc(stems48[static_cast<std::size_t>(sc)], kModelSampleRate, sampleRate, nExt);
        }
        // Mixture-consistent residual correction preserves exact unity null at any external sample rate.
        const int activeMask = (out.activeStemCount == kLegacyStemCount) ? kLegacyStemCount : kStemCount;
        const float invActive = 1.0f / static_cast<float>(activeMask);
        for (int ch = 0; ch < 2; ++ch) {
            const auto& orig = out.original[static_cast<std::size_t>(ch)];
            for (int i = 0; i < nExt; ++i) {
                const auto u = static_cast<std::size_t>(i);
                float sum = 0.0f;
                for (int s = 0; s < kStemCount; ++s)
                    sum += out.stems[static_cast<std::size_t>(s * 2 + ch)][u];
                const float delta = (orig[u] - sum) * invActive;
                for (int s = 0; s < kStemCount; ++s) {
                    if (out.activeStemCount == kLegacyStemCount && (s == 5 || s == 6))
                        continue;
                    out.stems[static_cast<std::size_t>(s * 2 + ch)][u] += delta;
                }
            }
        }
    }
    return out;
}

} // namespace bb
