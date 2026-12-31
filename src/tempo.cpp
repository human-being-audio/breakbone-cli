// SPDX-License-Identifier: Apache-2.0
//
// Tempo from the detected hits. Gaps between hits suggest candidate tempos. Each candidate is then scored by laying a
// 4/4 bar over the recording: a kick near beat 1 or a snare near beats 2 and 4 is good evidence, a hit between grid
// lines is evidence against. That is what separates 87 BPM from 174, where the gaps alone fit both.
#include "breakbone/decompiler.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <span>
#include <vector>

namespace bb {
namespace {

constexpr double kMinBpm = 70.0;
constexpr double kMaxBpm = 195.0;
constexpr double kLowest = std::numeric_limits<double>::lowest();

enum Row : std::size_t { kKickRow, kSnareRow, kCymbalRow, kOtherRow, kRowCount };

// How much likelier than average each kind of drum is to land on each step of a 4/4 bar, measured on the human
// performances in the Groove MIDI Dataset. Grooves built on 8ths, on 16ths and on triplets each get their own pattern:
// one average would hide the plain 8ths of fast breaks and pull them to half tempo.
struct Feel {
    int steps;
    double cost; // the extra evidence a rarer feel has to show
    std::array<std::array<double, 16>, kRowCount> share;
};
constexpr std::array<Feel, 3> kFeels{{
    {16,
     0.0,
     {{{4.49, 0.13, 1.29, 0.30, 0.72, 0.06, 1.44, 0.15, 2.12, 0.13, 2.28, 0.43, 0.67, 0.14, 1.40, 0.25},
       {0.29, 0.13, 0.29, 0.20, 5.40, 0.15, 0.44, 0.38, 0.60, 0.61, 0.48, 0.34, 5.22, 0.54, 0.52, 0.42},
       {2.43, 0.02, 1.15, 0.05, 2.92, 0.03, 1.29, 0.22, 2.18, 0.02, 1.34, 0.09, 2.77, 0.05, 1.17, 0.26},
       {0.97, 0.75, 0.86, 0.50, 1.24, 0.45, 0.74, 1.44, 1.03, 1.14, 1.20, 0.72, 1.52, 0.71, 1.14, 1.59}}}},
    {16,
     3.0,
     {{{3.33, 0.15, 0.42, 1.09, 1.68, 0.36, 0.93, 0.71, 2.19, 0.41, 0.77, 0.81, 1.71, 0.37, 0.51, 0.54},
       {0.92, 0.32, 0.87, 0.81, 2.16, 0.41, 1.14, 0.49, 1.27, 0.79, 0.95, 0.84, 2.53, 0.58, 1.23, 0.70},
       {1.70, 0.51, 1.37, 0.68, 1.39, 0.51, 1.44, 0.64, 1.45, 0.58, 1.34, 0.61, 1.40, 0.46, 1.33, 0.57},
       {1.03, 0.84, 0.72, 0.84, 0.97, 0.97, 0.92, 0.95, 0.91, 1.00, 0.86, 0.96, 1.31, 1.11, 1.38, 1.24}}}},
    {12,
     5.0,
     {{{3.20, 0.25, 1.10, 0.80, 0.10, 1.20, 1.90, 0.30, 0.90, 0.80, 0.10, 1.20},
       {0.15, 0.15, 0.40, 3.10, 0.20, 0.80, 1.00, 0.60, 1.00, 3.20, 0.40, 1.20},
       {1.50, 0.50, 0.90, 1.75, 0.50, 1.20, 1.30, 0.50, 0.70, 1.75, 0.45, 1.10},
       {1.00, 0.70, 0.70, 1.30, 0.60, 0.80, 1.10, 0.80, 1.00, 1.50, 1.20, 1.30}}}},
}};

// Tuned on part of the Groove MIDI Dataset and checked on drummers left out of the tuning.
constexpr double kLoosenessSec = 0.022; // how far players stray from the grid
constexpr double kStrayShare = 0.15;    // share of hits that follow no grid

struct Onset {
    double timeSec;
    double weight;
    Row row;
};

Row rowOf(DrumClass cls) {
    switch (cls) {
    case DrumClass::kick:
        return kKickRow;
    case DrumClass::mainSnare:
        return kSnareRow;
    case DrumClass::hatClosed:
    case DrumClass::hatOpen:
    case DrumClass::rideCrash:
        return kCymbalRow;
    default:
        return kOtherRow;
    }
}

double barSeconds(double bpm) { return 240.0 / bpm; }

// The evidence a hit gives at each millisecond of the bar, as a log-likelihood ratio against a hit at a random time.
class BarPattern {
  public:
    BarPattern(double bpm, const Feel& feel) : barSec_(barSeconds(bpm)) {
        const double stepSec = barSec_ / feel.steps;
        const double peak = (1.0 - kStrayShare) * stepSec / (kLoosenessSec * 2.5066282746);
        const auto size = static_cast<std::size_t>(std::lround(barSec_ * 1000.0));
        for (std::size_t row = 0; row < kRowCount; ++row) {
            evidence_[row].resize(size);
            for (std::size_t i = 0; i < size; ++i) {
                const double pos = static_cast<double>(i) * feel.steps / static_cast<double>(size);
                const double nearest = std::round(pos);
                const auto step = static_cast<std::size_t>(nearest) % static_cast<std::size_t>(feel.steps);
                const double off = (pos - nearest) * stepSec / kLoosenessSec;
                evidence_[row][i] = std::log(kStrayShare + peak * feel.share[row][step] * std::exp(-0.5 * off * off));
            }
        }
    }

    // The best total over bars that start between `from` and `to`.
    double bestFit(std::span<const Onset> onsets, double from, double to, double stepSec) const {
        double best = kLowest;
        for (double start = from; start < to; start += stepSec) {
            double sum = 0.0;
            for (const auto& o : onsets) {
                const double bars = (o.timeSec - start) / barSec_;
                const auto& row = evidence_[o.row];
                const auto i = static_cast<std::size_t>((bars - std::floor(bars)) * static_cast<double>(row.size()));
                sum += o.weight * row[std::min(i, row.size() - 1)];
            }
            best = std::max(best, sum);
        }
        return best;
    }

  private:
    double barSec_;
    std::array<std::vector<double>, kRowCount> evidence_;
};

// A mild preference for everyday tempos. It settles near-ties between a tempo and its half or double.
double familiarity(double bpm) {
    const double octaves = std::log2(bpm / 120.0) / 0.5;
    return -2.5 * octaves * octaves;
}

// Scores a tempo over the whole recording. Each phrase finds its own downbeat, so slow drift does not add up.
double scoreTempo(std::span<const std::span<const Onset>> phrases, double bpm, double stepSec) {
    double best = kLowest;
    for (const auto& feel : kFeels) {
        const BarPattern pattern(bpm, feel);
        double sum = -feel.cost;
        for (const auto& phrase : phrases) {
            const double first = phrase.front().timeSec;
            sum += pattern.bestFit(phrase, first - barSeconds(bpm), first, stepSec);
        }
        best = std::max(best, sum);
    }
    return best + familiarity(bpm);
}

// Splits the hits into phrases of 12 seconds. Long recordings use ten of them, spread over the whole length.
std::vector<std::span<const Onset>> splitPhrases(std::span<const Onset> onsets) {
    constexpr double kPhraseSec = 12.0;
    constexpr std::size_t kMaxPhrases = 10;
    std::vector<std::span<const Onset>> all;
    for (std::size_t begin = 0; begin < onsets.size();) {
        std::size_t end = begin;
        while (end < onsets.size() && onsets[end].timeSec < onsets[begin].timeSec + kPhraseSec)
            ++end;
        all.push_back(onsets.subspan(begin, end - begin));
        begin = end;
    }
    if (all.size() <= kMaxPhrases)
        return all;
    std::vector<std::span<const Onset>> spread;
    for (std::size_t i = 0; i < kMaxPhrases; ++i)
        spread.push_back(all[i * all.size() / kMaxPhrases]);
    return spread;
}

// Tempos whose beat, and multiples of it, match common gaps between hits, plus the tempos they are easily mistaken for.
std::vector<double> candidateTempos(std::span<const Onset> onsets, double durationSec) {
    constexpr double kBinSec = 0.002;
    constexpr double kSpreadSec = 0.014;
    constexpr int kSpreadBins = 20;
    constexpr std::size_t kPeaks = 8;

    const double maxGap = std::min(6.0, durationSec);
    std::vector<double> counts(static_cast<std::size_t>(maxGap / kBinSec) + 2, 0.0);
    for (std::size_t i = 0; i < onsets.size(); ++i) {
        for (std::size_t j = i + 1; j < onsets.size(); ++j) {
            const double gap = onsets[j].timeSec - onsets[i].timeSec;
            if (gap >= maxGap)
                break;
            if (gap < 0.05)
                continue;
            const double sameDrum = onsets[i].row == onsets[j].row ? 1.0 : 0.35;
            counts[static_cast<std::size_t>(gap / kBinSec)] += sameDrum * onsets[i].weight * onsets[j].weight;
        }
    }

    std::array<double, 2 * kSpreadBins + 1> kernel{};
    for (int k = -kSpreadBins; k <= kSpreadBins; ++k) {
        const double x = k * kBinSec / kSpreadSec;
        kernel[static_cast<std::size_t>(k + kSpreadBins)] = std::exp(-0.5 * x * x);
    }
    std::vector<double> gaps(counts.size(), 0.0);
    double mean = 0.0;
    const int size = static_cast<int>(counts.size());
    for (int i = 0; i < size; ++i) {
        const double count = counts[static_cast<std::size_t>(i)];
        if (count == 0.0)
            continue;
        for (int k = std::max(-kSpreadBins, -i); k <= std::min(kSpreadBins, size - 1 - i); ++k) {
            const double v = count * kernel[static_cast<std::size_t>(k + kSpreadBins)];
            gaps[static_cast<std::size_t>(i + k)] += v;
            mean += v / size;
        }
    }

    struct Peak {
        double score;
        double bpm;
    };
    std::vector<Peak> curve;
    for (double bpm = kMinBpm; bpm <= kMaxBpm; bpm *= 1.003) {
        double sum = 0.0;
        double weights = 0.0;
        for (const int beats : {1, 2, 3, 4, 6, 8}) {
            const double gap = beats * 60.0 / bpm;
            if (gap >= 0.95 * maxGap)
                break;
            const double weight = 1.0 / std::sqrt(beats);
            // A short file has fewer chances to show a long gap.
            const double chances = std::max(0.25, 1.0 - gap / durationSec);
            sum += weight * (gaps[static_cast<std::size_t>(gap / kBinSec)] / chances - mean);
            weights += weight;
        }
        curve.push_back({weights > 0.0 ? sum / weights : kLowest, bpm});
    }
    std::vector<Peak> peaks;
    for (std::size_t i = 0; i < curve.size(); ++i) {
        const bool risen = i == 0 || curve[i].score >= curve[i - 1].score;
        const bool falls = i + 1 == curve.size() || curve[i].score > curve[i + 1].score;
        if (risen && falls)
            peaks.push_back(curve[i]);
    }
    std::stable_sort(peaks.begin(), peaks.end(), [](const Peak& a, const Peak& b) { return a.score > b.score; });
    peaks.resize(std::min(peaks.size(), kPeaks));

    std::vector<double> tempos;
    for (const auto& peak : peaks) {
        for (const double ratio : {1.0, 1.0 / 2.0, 2.0, 3.0 / 4.0, 4.0 / 3.0, 3.0 / 2.0, 2.0 / 3.0}) {
            const double bpm = peak.bpm * ratio;
            const auto same = [bpm](double other) { return std::abs(other / bpm - 1.0) < 0.002; };
            if (bpm >= kMinBpm && bpm <= kMaxBpm && std::none_of(tempos.begin(), tempos.end(), same))
                tempos.push_back(bpm);
        }
    }
    return tempos;
}

struct Estimate {
    double bpm = 120.0;
    double score = kLowest;
    int bars = 0;
};

Estimate tempoFromHits(std::span<const Onset> onsets, double durationSec) {
    const auto phrases = splitPhrases(onsets);
    Estimate best;
    const auto consider = [&](double bpm, double stepSec) {
        const double score = scoreTempo(phrases, bpm, stepSec);
        if (score > best.score)
            best = {bpm, score, 0};
    };
    for (const double bpm : candidateTempos(onsets, durationSec)) {
        for (const double nudge : {-0.006, -0.003, 0.0, 0.003, 0.006})
            consider(bpm * (1.0 + nudge), 0.012);
    }
    for (const double nudge : {0.0015, 0.0006, 0.0002}) {
        const double centre = best.bpm;
        best.score = kLowest;
        for (int k = -3; k <= 3; ++k)
            consider(centre * (1.0 + k * nudge), 0.006);
    }
    // Most music made on a computer has a whole-number tempo, so take that where it fits as well.
    const double whole = std::round(best.bpm);
    const double wholeScore = scoreTempo(phrases, whole, 0.006);
    if (std::abs(whole / best.bpm - 1.0) < 0.003 && wholeScore >= best.score - 1.0)
        best = {whole, wholeScore, 0};
    best.bars = std::max(1, static_cast<int>(std::lround(durationSec / barSeconds(best.bpm))));
    return best;
}

// The tempo if the file is a loop cut to a whole number of bars, starting on the downbeat.
Estimate tempoFromLength(std::span<const Onset> onsets, double durationSec) {
    Estimate best;
    for (const int bars : {1, 2, 4, 8, 16}) {
        const double bpm = 240.0 * bars / durationSec;
        if (bpm < kMinBpm || bpm > kMaxBpm)
            continue;
        for (const auto& feel : kFeels) {
            const double fit = BarPattern(bpm, feel).bestFit(onsets, -0.03, 0.06, 0.005);
            const double score = fit - feel.cost + familiarity(bpm);
            if (score > best.score)
                best = {bpm, score, bars};
        }
    }
    return best;
}

} // namespace

void estimateTempo(int numSamples, int sampleRate, std::span<const Event> events, float& outBpm, int& outBars) {
    constexpr double kLongestLoopSec = 24.0;
    constexpr std::size_t kFewestHits = 4;
    outBpm = 120.0f;
    outBars = 2;
    if (numSamples <= 0 || sampleRate <= 0)
        return;
    const double durationSec = static_cast<double>(numSamples) / static_cast<double>(sampleRate);
    outBars = std::max(1, static_cast<int>(std::lround(durationSec / barSeconds(120.0))));

    std::vector<Onset> onsets;
    onsets.reserve(events.size());
    for (const auto& ev : events) {
        if (!ev.muted)
            onsets.push_back({static_cast<double>(ev.timeSec),
                              0.3 + 0.7 * std::clamp(static_cast<double>(ev.velocity), 0.0, 1.0), rowOf(ev.cls)});
    }
    std::stable_sort(onsets.begin(), onsets.end(),
                     [](const Onset& a, const Onset& b) { return a.timeSec < b.timeSec; });

    const bool enoughHits = onsets.size() >= kFewestHits;
    Estimate best;
    if (enoughHits)
        best = tempoFromHits(onsets, durationSec);
    if (durationSec <= kLongestLoopSec) {
        // An exact loop gives an exact tempo, so prefer the length unless the hits clearly disagree with it.
        const Estimate loop = tempoFromLength(onsets, durationSec);
        if (loop.bars > 0 && (!enoughHits || loop.score >= 0.6 * std::max(0.0, best.score) - 8.0))
            best = loop;
    }
    if (best.bars > 0) {
        outBpm = static_cast<float>(best.bpm);
        outBars = best.bars;
    }
}

} // namespace bb
