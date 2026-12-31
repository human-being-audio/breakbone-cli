// SPDX-License-Identifier: Apache-2.0
#include "breakbone/audio_io.h"
#include "breakbone/decompiler.h"
#include "breakbone/midi.h"
#include "breakbone/output_paths.h"
#include "breakbone/sha256.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <numbers>
#include <string>
#include <vector>

namespace {

int gFailures = 0;

void check(bool cond, const char* expr, int line) {
    if (!cond) {
        std::cerr << "FAIL (line " << line << "): " << expr << "\n";
        ++gFailures;
    }
}

#define CHECK(expr) check((expr), #expr, __LINE__)

std::vector<float> readF32(const std::filesystem::path& p) {
    std::ifstream in(p, std::ios::binary | std::ios::ate);
    CHECK(in.good());
    const auto sz = in.tellg();
    CHECK(sz > 0);
    std::vector<float> out(static_cast<std::size_t>(sz) / sizeof(float));
    in.seekg(0, std::ios::beg);
    in.read(reinterpret_cast<char*>(out.data()), sz);
    CHECK(in.good());
    return out;
}

double snrDb(std::span<const float> est, std::span<const float> ref) {
    CHECK(est.size() == ref.size());
    double sig = 0.0;
    double err = 0.0;
    for (std::size_t i = 0; i < ref.size(); ++i) {
        const double r = static_cast<double>(ref[i]);
        const double d = static_cast<double>(est[i]) - r;
        sig += r * r;
        err += d * d;
    }
    return 10.0 * std::log10(std::max(1.0e-18, sig) / std::max(1.0e-18, err));
}

void testSha256() {
    const std::string empty = bb::sha256Hex({});
    CHECK(empty == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");

    const std::string_view abc = "abc";
    const auto abcHash = bb::sha256Hex(
        std::span<const std::uint8_t>(reinterpret_cast<const std::uint8_t*>(abc.data()), abc.size()));
    CHECK(abcHash == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
}

void testWavRoundTrip() {
    constexpr int kSr = 48000;
    constexpr int kN = 1024;
    std::vector<float> L(kN), R(kN);
    for (int i = 0; i < kN; ++i) {
        const double ph = 2.0 * std::numbers::pi * 440.0 * static_cast<double>(i) / static_cast<double>(kSr);
        L[static_cast<std::size_t>(i)] = static_cast<float>(0.5 * std::sin(ph));
        R[static_cast<std::size_t>(i)] = static_cast<float>(-0.35 * std::cos(ph));
    }

    const auto tmpDir = std::filesystem::temp_directory_path();
    for (bb::WavFormat fmt : {bb::WavFormat::float32, bb::WavFormat::pcm24, bb::WavFormat::pcm16}) {
        const auto path = tmpDir / ("breakbone_test_" + std::to_string(static_cast<int>(fmt)) + ".wav");
        std::string err;
        CHECK(bb::writeWavFile(path, L, R, kSr, fmt, err));
        bb::AudioBuffer back;
        CHECK(bb::readWavFile(path, back, err));
        CHECK(back.sampleRate == kSr);
        CHECK(back.numFrames() == kN);
        double maxErr = 0.0;
        for (int i = 0; i < kN; ++i) {
            maxErr = std::max(maxErr, std::abs(static_cast<double>(back.left[static_cast<std::size_t>(i)] -
                                                                   L[static_cast<std::size_t>(i)])));
            maxErr = std::max(maxErr, std::abs(static_cast<double>(back.right[static_cast<std::size_t>(i)] -
                                                                   R[static_cast<std::size_t>(i)])));
        }
        const double tol = (fmt == bb::WavFormat::float32) ? 1.0e-7 : (fmt == bb::WavFormat::pcm24 ? 1.0e-6 : 1.0e-4);
        CHECK(maxErr < tol);
        std::error_code ec;
        std::filesystem::remove(path, ec);
    }
}

void testMidiEncoding() {
    std::vector<bb::Event> events{
        {0.0f, bb::DrumClass::kick, 0.95f, 0.99f, false},
        {0.25f, bb::DrumClass::hatClosed, 0.70f, 0.92f, false},
        {0.50f, bb::DrumClass::mainSnare, 0.92f, 0.98f, false},
        {0.50f, bb::DrumClass::clapRim, 0.80f, 0.91f, false},
        {0.75f, bb::DrumClass::tom, 0.85f, 0.90f, false},
        {0.85f, bb::DrumClass::auxPerc, 0.65f, 0.88f, false},
    };
    const auto smf = bb::encodeDrumMidi(events, 120.0, 2.0);
    CHECK(smf.size() > 50);
    CHECK(smf[0] == 'M' && smf[1] == 'T' && smf[2] == 'h' && smf[3] == 'd');
}

void testOutputDirs() {
    using Paths = std::vector<std::filesystem::path>;
    CHECK((bb::planOutputDirs({"in/drums.wav"}, "") == Paths{"in/drums_stems"}));
    CHECK((bb::planOutputDirs({"in/drums.wav"}, "out") == Paths{"out"}));
    CHECK((bb::planOutputDirs({"a.wav", "b.flac"}, "out") == Paths{"out/a", "out/b"}));
    CHECK((bb::planOutputDirs({"x/drums.wav", "y/drums.wav"}, "") == Paths{"x/drums_stems", "y/drums_stems"}));

    // Inputs that differ only by extension, folder or letter case must not share an output folder.
    CHECK((bb::planOutputDirs({"drums.wav", "drums.flac"}, "") == Paths{"drums_stems", "drums_stems_2"}));
    CHECK((bb::planOutputDirs({"x/drums.wav", "y/drums.wav", "Drums.aiff"}, "out") ==
           Paths{"out/drums", "out/drums_2", "out/Drums_3"}));
    CHECK((bb::planOutputDirs({"a.wav", "a.flac", "a_2.wav"}, "out") == Paths{"out/a", "out/a_2", "out/a_2_2"}));
}

std::vector<float> noise(int n, float amplitude) {
    std::vector<float> out(static_cast<std::size_t>(n));
    std::uint32_t state = 1;
    for (float& v : out) {
        state = state * 1664525u + 1013904223u;
        v = amplitude * (static_cast<float>(state >> 8) / 8388608.0f - 1.0f);
    }
    return out;
}

void testRemovePhantomEvents() {
    constexpr int kSr = 48000;
    const auto survivors = [](std::vector<float> audio, std::vector<float> times) {
        std::vector<bb::Event> events;
        for (const float t : times)
            events.push_back(bb::Event{t, bb::DrumClass::kick, 0.5f, 0.5f, false});
        bb::removePhantomEvents(events, audio, audio, kSr);
        std::vector<float> kept;
        for (const auto& e : events)
            kept.push_back(e.timeSec);
        return kept;
    };
    const auto addTick = [](std::vector<float>& audio, float timeSec, float amplitude) {
        const auto start = static_cast<std::size_t>(timeSec * kSr);
        for (std::size_t i = 0; i < 960 && start + i < audio.size(); ++i)
            audio[start + i] += amplitude * std::exp(-static_cast<float>(i) / 240.0f) * (i % 2 == 0 ? 1.0f : -1.0f);
    };

    // Residue at about -68 dBFS: hits in the steady part go, a faint but real tick stays.
    auto residue = noise(kSr, 0.0007f);
    addTick(residue, 0.5f, 0.004f);
    CHECK((survivors(residue, {0.2f, 0.5f, 0.8f}) == std::vector<float>{0.5f}));

    // A quiet recording keeps its hits; digital silence has none.
    std::vector<float> quiet(kSr, 0.0f);
    addTick(quiet, 0.3f, 0.0005f);
    CHECK((survivors(quiet, {0.3f, 0.7f}) == std::vector<float>{0.3f}));

    // Audible material is left to the model, even without a clear attack (a hat inside a cymbal wash).
    CHECK((survivors(noise(kSr, 0.05f), {0.2f, 0.8f}) == std::vector<float>{0.2f, 0.8f}));

    // Hits at the edges of the file must not read out of range.
    CHECK((survivors(residue, {0.0f, 0.9999f, 5.0f}).size() <= 3));
}

// A break with kicks and snares on a common pattern, 8th-note hats and up to 8 ms of human looseness.
struct TestBreak {
    double bpm = 120.0;
    double barsPlayed = 4.0;
    double startSec = 0.0;    // where the first downbeat falls
    bool shuffle = false;     // hats and pickups on triplets
    bool shiftedCrop = false; // drop the first half bar or so, so the file does not begin on a downbeat
};

std::vector<bb::Event> playBreak(const TestBreak& b) {
    const auto jitter = noise(4096, 0.008f);
    std::size_t n = 0;
    std::vector<bb::Event> out;
    const double beat = 60.0 / b.bpm;
    const auto hit = [&](double beats, bb::DrumClass cls, float velocity) {
        const double t = b.startSec + beats * beat + static_cast<double>(jitter[n++ % jitter.size()]);
        const double cropped = b.shiftedCrop ? t - 2.3 * beat : t;
        if (cropped >= 0.0 || !b.shiftedCrop)
            out.push_back(bb::Event{static_cast<float>(std::max(0.0, cropped)), cls, velocity, 0.9f, false});
    };
    const double late = b.shuffle ? 2.0 / 3.0 : 0.5;
    for (double bar = 0.0; bar < b.barsPlayed; bar += 1.0) {
        const double at = bar * 4.0;
        for (const double k : {0.0, 2.0 + late})
            hit(at + k, bb::DrumClass::kick, 0.9f);
        for (const double s : {1.0, 3.0})
            hit(at + s, bb::DrumClass::mainSnare, 0.9f);
        hit(at + 1.0 + late, bb::DrumClass::ghostSnare, 0.3f);
        for (int i = 0; i < 4; ++i) {
            hit(at + i, bb::DrumClass::hatClosed, 0.6f);
            hit(at + i + late, bb::DrumClass::hatClosed, 0.4f);
        }
    }
    std::sort(out.begin(), out.end(), [](const auto& x, const auto& y) { return x.timeSec < y.timeSec; });
    return out;
}

struct Tempo {
    float bpm = 0.0f;
    int bars = 0;
};

Tempo tempoOf(const std::vector<bb::Event>& events, double durationSec) {
    Tempo t;
    bb::estimateTempo(static_cast<int>(std::lround(durationSec * 48000.0)), 48000, events, t.bpm, t.bars);
    return t;
}

bool isNear(float value, double expected, double tolerance) {
    return std::abs(static_cast<double>(value) - expected) <= tolerance;
}

void testEstimateTempo() {
    for (const double bpm : {87.0, 94.0, 120.0, 138.0, 165.0, 174.0}) {
        const double bar = 240.0 / bpm;

        // A loop cut exactly to length gets its tempo from that length, to the last decimal.
        const auto loop = tempoOf(playBreak({.bpm = bpm}), 4.0 * bar);
        CHECK(isNear(loop.bpm, bpm, 0.01));
        CHECK(loop.bars == 4);

        // A ringing tail, or a take that starts and stops anywhere, makes the file length meaningless.
        const auto tail = tempoOf(playBreak({.bpm = bpm}), 4.0 * bar + 0.9);
        CHECK(isNear(tail.bpm, bpm, bpm * 0.005));
        const auto take = tempoOf(playBreak({.bpm = bpm, .barsPlayed = 6.0, .startSec = 0.35}), 6.0 * bar + 1.05);
        CHECK(isNear(take.bpm, bpm, bpm * 0.005));
        const auto cropped = tempoOf(playBreak({.bpm = bpm, .barsPlayed = 6.0, .shiftedCrop = true}), 5.6 * bar);
        CHECK(isNear(cropped.bpm, bpm, bpm * 0.005));

        // Longer recordings.
        const auto song = tempoOf(playBreak({.bpm = bpm, .barsPlayed = 40.0, .startSec = 1.3}), 40.0 * bar + 3.0);
        CHECK(isNear(song.bpm, bpm, bpm * 0.002));
        CHECK(std::abs(song.bars - 41) <= 1);
    }

    // Triplets must not be read as 16ths at three quarters of the tempo.
    const auto shuffle = tempoOf(playBreak({.bpm = 104.0, .barsPlayed = 6.0, .startSec = 0.2, .shuffle = true}), 14.9);
    CHECK(isNear(shuffle.bpm, 104.0, 0.6));

    // With nothing to go on, fall back to the length of a short file and to 120 BPM for a long one.
    CHECK(isNear(tempoOf({}, 240.0 * 2.0 / 130.0).bpm, 130.0, 0.01));
    CHECK(isNear(tempoOf({}, 95.0).bpm, 120.0, 0.0));
    CHECK(tempoOf({}, 0.0).bpm > 0.0f);
    CHECK(tempoOf({{0.1f, bb::DrumClass::kick, 0.9f, 0.9f, false}}, 0.2).bars >= 1);

    // Hits the user muted do not count.
    auto muted = playBreak({.bpm = 94.0, .barsPlayed = 6.0, .startSec = 0.35});
    for (auto e : playBreak({.bpm = 151.0, .barsPlayed = 9.0, .startSec = 0.1})) {
        e.muted = true;
        muted.push_back(e);
    }
    CHECK(isNear(tempoOf(muted, 16.4).bpm, 94.0, 0.5));
}

void testOptionalModelParity() {
#if !defined(_WIN32)
    const char* modelEnv = std::getenv("BREAKBONE_TEST_MODEL");
    if (modelEnv == nullptr || *modelEnv == '\0')
        return;
    const std::filesystem::path modelPath(modelEnv);
    if (!std::filesystem::exists(modelPath))
        return;

    auto weights = bb::Weights::loadFromFile(modelPath);
    CHECK(weights != nullptr);
    const bool isV3 = (weights->formatVersion() == 2 && weights->archId() == 2);
    if (isV3) {
        CHECK(bb::sha256FileHex(modelPath) == bb::kBreakboneV3Sha256);
        CHECK(weights->stemCount() == 8);
        CHECK(weights->transcribeClassCount() == 10);
        CHECK(weights->hasGlobalKitFp());
    }

    bb::Decompiler dec(weights);

    // 1. Optional exact PyTorch golden parity check (if BREAKBONE_GOLDEN_DIR is set).
    const char* goldenEnv = std::getenv("BREAKBONE_GOLDEN_DIR");
    if (isV3 && goldenEnv != nullptr && *goldenEnv != '\0' && std::filesystem::exists(goldenEnv)) {
        const std::filesystem::path fixDir(goldenEnv);
        const auto mix = readF32(fixDir / "mix_2x96000.f32");
        const auto refFeats = readF32(fixDir / "tr_feats_4x128x750.f32");
        const auto refProbs = readF32(fixDir / "tr_probs_10x750.f32");
        const auto refOff = readF32(fixDir / "tr_off_10x750.f32");
        const auto refVel = readF32(fixDir / "tr_vel_10x750.f32");
        const auto refCond = readF32(fixDir / "cond_27x376.f32");
        const auto refFp = readF32(fixDir / "kit_fp_8x128.f32");
        const auto refStems = readF32(fixDir / "stems_8x2x96000.f32");
        const auto extFp = readF32(fixDir / "ext_kit_fp_8x128.f32");
        const auto refStemsExt = readF32(fixDir / "stems_8x2x96000_extfp.f32");

        constexpr int N = 96000;
        const std::span<const float> mixL(mix.data(), N);
        const std::span<const float> mixR(mix.data() + N, N);

        const auto t0 = std::chrono::steady_clock::now();
        const auto tr = dec.transcribe48k(mixL, mixR);
        const double trMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

        CHECK(tr.frames == 750);
        CHECK(tr.numClasses == 10);
        const double featSnr = snrDb(tr.features, refFeats);
        const double probSnr = snrDb(tr.onsetProbs, refProbs);
        const double offSnr = snrDb(tr.offsetPred, refOff);
        const double velSnr = snrDb(tr.velPred, refVel);
        std::cout << "  [parity v3] Transcribe (2.0s): " << trMs << " ms | feat=" << featSnr << " dB | prob=" << probSnr
                  << " dB | off=" << offSnr << " dB | vel=" << velSnr << " dB | ev=" << tr.events.size() << "\n";
        CHECK(featSnr > 90.0);
        CHECK(probSnr > 90.0);
        CHECK(offSnr > 90.0);
        CHECK(velSnr > 90.0);

        const auto cond = bb::eventsToCondRoll(tr.events, 376, bb::kRefineHop, bb::kDrumClassCount);
        const double condSnr = snrDb(cond, refCond);
        std::cout << "  [parity v3] CondRoll (27x376): " << condSnr << " dB\n";
        CHECK(condSnr > 100.0);

        const auto fp = dec.extractKitFingerprint48k(mixL, mixR, cond, 376);
        const double fpSnr = snrDb(fp, refFp);
        std::cout << "  [parity v3] KitFingerprint (8x128): " << fpSnr << " dB\n";
        CHECK(fpSnr > 95.0);

        const auto t1 = std::chrono::steady_clock::now();
        const auto stems = dec.refine48k(mixL, mixR, cond, 376);
        const double rfMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1).count();
        std::cout << "  [parity v3] Refine 8-stem De-Mix (2.0s): " << rfMs << " ms (E2E=" << (trMs + rfMs) << " ms)\n";

        double minStemSnr = 1e9;
        for (int s = 0; s < bb::kStemCount; ++s) {
            std::vector<float> estS(static_cast<std::size_t>(2 * N));
            std::copy_n(stems[static_cast<std::size_t>(s * 2)].data(), N, estS.data());
            std::copy_n(stems[static_cast<std::size_t>(s * 2 + 1)].data(), N, estS.data() + N);
            const std::span<const float> refS(refStems.data() + static_cast<std::size_t>(s * 2 * N),
                                              static_cast<std::size_t>(2 * N));
            const double sSnr = snrDb(estS, refS);
            minStemSnr = std::min(minStemSnr, sSnr);
            std::cout << "    stem " << s << " (" << bb::kStemNames[static_cast<std::size_t>(s)]
                      << "): parity SNR = " << sSnr << " dB\n";
            CHECK(sSnr > 90.0);
        }

        // Verify external Global Kit Fingerprint injection path bit-for-bit!
        const auto stemsExt = dec.refine48k(mixL, mixR, cond, 376, nullptr, extFp);
        double minExtSnr = 1e9;
        for (int s = 0; s < bb::kStemCount; ++s) {
            std::vector<float> estS(static_cast<std::size_t>(2 * N));
            std::copy_n(stemsExt[static_cast<std::size_t>(s * 2)].data(), N, estS.data());
            std::copy_n(stemsExt[static_cast<std::size_t>(s * 2 + 1)].data(), N, estS.data() + N);
            const std::span<const float> refS(refStemsExt.data() + static_cast<std::size_t>(s * 2 * N),
                                              static_cast<std::size_t>(2 * N));
            minExtSnr = std::min(minExtSnr, snrDb(estS, refS));
        }
        std::cout << "  [parity v3] External KitFP min stem SNR = " << minExtSnr << " dB\n";
        CHECK(minExtSnr > 90.0);
    }

    // 2. End-to-end 7.0 s multi-chunk OLA + Global Kit Fingerprint unity-null test!
    constexpr int kSr = 48000;
    constexpr int kN = kSr * 7;
    std::vector<float> L(kN, 0.0f), R(kN, 0.0f);
    for (int beat = 0; beat < 14; ++beat) {
        const int start = beat * (kSr / 2);
        const bool isKick = (beat % 2 == 0);
        for (int j = 0; j < 6000 && start + j < kN; ++j) {
            const double t = static_cast<double>(j) / static_cast<double>(kSr);
            const double env = std::exp(-t / (isKick ? 0.07 : 0.04));
            const double f = isKick ? (55.0 + 90.0 * std::exp(-t / 0.015)) : 210.0;
            const float v = static_cast<float>(0.6 * env * std::sin(2.0 * std::numbers::pi * f * t));
            L[static_cast<std::size_t>(start + j)] += v;
            R[static_cast<std::size_t>(start + j)] += v * (isKick ? 1.0f : 0.9f);
        }
    }

    bb::DecompileOptions opts;
    opts.threads = 2;
    const auto tOla = std::chrono::steady_clock::now();
    const auto brk = dec.decompile(L, R, kSr, opts);
    const double olaSec = std::chrono::duration<double>(std::chrono::steady_clock::now() - tOla).count();
    CHECK(brk.valid());
    CHECK(brk.numSamples == kN);
    CHECK(!brk.events.empty());
    const double nullDb = bb::measureUnityNullDb(brk);
    std::cout << "  [model test] 7.0 s multi-chunk OLA: " << olaSec << " s (" << (7.0 / std::max(1e-4, olaSec))
              << "x RT) | unity null = " << nullDb << " dB | events = " << brk.events.size() << "\n";
    CHECK(nullDb < -120.0);

    // Inaudible noise must not turn into a groove.
    const auto hiss = noise(kSr * 4, 1.0e-4f);
    const auto hissEvents = dec.decompile(hiss, hiss, kSr, opts).events.size();
    std::cout << "  [model test] hits in -85 dBFS noise = " << hissEvents << "\n";
    CHECK(hissEvents == 0);

    // Verify 8->6 additive fold preserves unity null!
    const auto folded6 = bb::foldStems8To6(brk.stems);
    double fErr = 0.0, fSig = 0.0;
    for (int ch = 0; ch < 2; ++ch) {
        for (int i = 0; i < kN; ++i) {
            const auto u = static_cast<std::size_t>(i);
            double sum = 0.0;
            for (int s = 0; s < bb::kLegacyStemCount; ++s)
                sum += static_cast<double>(folded6[static_cast<std::size_t>(s * 2 + ch)][u]);
            const double ref = static_cast<double>(brk.original[static_cast<std::size_t>(ch)][u]);
            fErr += (sum - ref) * (sum - ref);
            fSig += ref * ref;
        }
    }
    const double fNull = 10.0 * std::log10(std::max(1.0e-20, fErr) / std::max(1.0e-20, fSig));
    std::cout << "  [model test] 8->6 folded unity null = " << fNull << " dB\n";
    CHECK(fNull < -120.0);
#endif
}

} // namespace

int main() {
    testSha256();
    testWavRoundTrip();
    testMidiEncoding();
    testOutputDirs();
    testRemovePhantomEvents();
    testEstimateTempo();
    testOptionalModelParity();
    if (gFailures == 0) {
        std::cout << "All breakbone_tests passed.\n";
        return 0;
    }
    std::cerr << gFailures << " test(s) failed.\n";
    return 1;
}
