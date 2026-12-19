// SPDX-License-Identifier: Apache-2.0
#include "breakbone/audio_io.h"
#include "breakbone/decompiler.h"
#include "breakbone/midi.h"
#include "breakbone/sha256.h"

#include <cmath>
#include <cstdlib>
#include <filesystem>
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

void testSha256() {
    // NIST FIPS 180-4 test vectors.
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
        {0.75f, bb::DrumClass::ghostSnare, 0.45f, 0.85f, false},
    };
    const auto smf = bb::encodeDrumMidi(events, 120.0, 2.0);
    CHECK(smf.size() > 40);
    CHECK(smf[0] == 'M' && smf[1] == 'T' && smf[2] == 'h' && smf[3] == 'd');
}

void testOptionalModelParity() {
#if !defined(_WIN32)
    const char* modelEnv = std::getenv("BREAKBONE_TEST_MODEL");
    if (modelEnv == nullptr || *modelEnv == '\0')
        return;
    const std::filesystem::path modelPath(modelEnv);
    if (!std::filesystem::exists(modelPath))
        return;

    CHECK(bb::sha256FileHex(modelPath) == bb::kBreakboneV2Sha256);
    auto weights = bb::Weights::loadFromFile(modelPath);
    bb::Decompiler dec(std::move(weights));

    // Synthesize a 7.0 s multi-chunk drum test signal (exercises parallel OLA path in both stages!).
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
    const auto brk = dec.decompile(L, R, kSr, opts);
    CHECK(brk.valid());
    CHECK(brk.numSamples == kN);
    CHECK(!brk.events.empty());
    const double nullDb = bb::measureUnityNullDb(brk);
    std::cout << "  [model test] 7.0 s multi-chunk unity null = " << nullDb << " dB, events = " << brk.events.size()
              << "\n";
    CHECK(nullDb < -120.0);
#endif
}

} // namespace

int main() {
    testSha256();
    testWavRoundTrip();
    testMidiEncoding();
    testOptionalModelParity();
    if (gFailures == 0) {
        std::cout << "All breakbone_tests passed.\n";
        return 0;
    }
    std::cerr << gFailures << " test(s) failed.\n";
    return 1;
}
