// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <span>
#include <string_view>
#include <vector>

namespace bb {

inline constexpr int kModelSampleRate = 48000;
inline constexpr int kTranscribeHop = 128;
inline constexpr int kRefineFft = 1024;
inline constexpr int kRefineHop = 256;
inline constexpr int kRefineBins = kRefineFft / 2 + 1;

// Native v3 taxonomy: 9 primary drum classes (+ anySnare = 10), 8 phase-coherent stereo stems, 27 cond channels.
inline constexpr int kTranscribeClasses = 10;
inline constexpr int kDrumClassCount = 9;
inline constexpr int kStemCount = 8;
inline constexpr int kLegacyStemCount = 6;
inline constexpr int kCondChannels = 27;
inline constexpr int kKitFpDim = 128;

// Verified SHA-256 of the official Breakbone v3 8-stem De-Mix weights (Breakbone-v3.bbm, BBM2).
inline constexpr std::string_view kBreakboneV3Filename = "Breakbone-v3.bbm";
inline constexpr std::string_view kBreakboneV3Sha256 =
    "941ac7115d2669192bbe5d01b0c274b339b74dbb897ed3c612a4cb8924b6e099";

// Verified SHA-256 of legacy Breakbone v2 6-stem weights (Breakbone-v2.bbm, BBM1) — still supported!
inline constexpr std::string_view kBreakboneV2Filename = "Breakbone-v2.bbm";
inline constexpr std::string_view kBreakboneV2Sha256 =
    "4249ac40fa1fafdf1308fa2935777c8152a81cb3e06aaa6c64cf8461d16ca5ae";

enum class DrumClass : std::uint8_t {
    kick = 0,
    mainSnare = 1,
    ghostSnare = 2,
    clapRim = 3,
    hatClosed = 4,
    hatOpen = 5,
    rideCrash = 6,
    tom = 7,
    auxPerc = 8,
    anySnare = 9
};

enum class Stem : std::uint8_t {
    kick = 0,
    mainSnare = 1,
    ghostSnare = 2,
    hats = 3,
    rideCrash = 4,
    toms = 5,
    clapPerc = 6,
    room = 7,
    count = 8
};

inline constexpr std::array<std::string_view, kStemCount> kStemNames{
    "Kick", "Main Snare", "Ghost Snare", "Hats", "Ride / Crash", "Toms", "Clap / Perc", "Room"};

inline constexpr std::array<std::string_view, kStemCount> kStemFileSlugs{
    "01_Kick", "02_Main_Snare", "03_Ghost_Snare", "04_Hats",
    "05_Ride_Crash", "06_Toms", "07_Clap_Perc", "08_Room"};

inline constexpr std::array<std::string_view, kStemCount> kStemCliKeys{
    "kick", "snare", "ghost", "hats", "ride", "toms", "clap", "room"};

inline constexpr std::array<std::string_view, kLegacyStemCount> kLegacyStemFileSlugs{
    "01_Kick", "02_Main_Snare", "03_Ghost_Snare", "04_Hats", "05_Ride_Perc", "06_Room"};

inline constexpr std::array<std::string_view, kDrumClassCount> kDrumClassNames{
    "Kick", "Main Snare", "Ghost Snare", "Clap / Rim", "Closed Hat",
    "Open Hat", "Ride / Crash", "Tom", "Aux Perc"};

inline constexpr std::array<std::uint8_t, kDrumClassCount> kDrumClassGmNote{
    36, // Kick
    38, // Main Snare
    40, // Ghost Snare
    39, // Clap / Rim
    42, // Closed Hat
    46, // Open Hat
    51, // Ride / Crash
    45, // Tom
    54  // Aux Perc (Tambourine / Shaker)
};

constexpr Stem stemForDrumClass(DrumClass cls) noexcept {
    switch (cls) {
    case DrumClass::kick:
        return Stem::kick;
    case DrumClass::mainSnare:
    case DrumClass::anySnare:
        return Stem::mainSnare;
    case DrumClass::ghostSnare:
        return Stem::ghostSnare;
    case DrumClass::hatClosed:
    case DrumClass::hatOpen:
        return Stem::hats;
    case DrumClass::rideCrash:
        return Stem::rideCrash;
    case DrumClass::tom:
        return Stem::toms;
    case DrumClass::clapRim:
    case DrumClass::auxPerc:
        return Stem::clapPerc;
    }
    return Stem::kick;
}

struct Event {
    float timeSec = 0.0f;
    DrumClass cls = DrumClass::kick;
    float velocity = 0.8f;
    float confidence = 1.0f;
    bool muted = false;
};

struct TranscribeRaw {
    int frames = 0;
    int numClasses = kTranscribeClasses; // 10 for v3 (BBM2), 8 for v2 (BBM1)
    std::vector<float> features;         // (4, 128, frames)
    std::vector<float> onsetProbs;       // (numClasses, frames)
    std::vector<float> offsetPred;       // (numClasses, frames)
    std::vector<float> velPred;          // (numClasses, frames)
    std::vector<Event> events;
};

struct DecompiledBreak {
    int sampleRate = kModelSampleRate;
    int numSamples = 0;
    int activeStemCount = kStemCount; // 8 for BBM2 v3, 6 for BBM1 v2
    float detectedBpm = 120.0f;
    int detectedBars = 2;
    std::vector<Event> events;
    // Eight phase-coherent stereo stems stored as [stem * 2 + ch][sample].
    // (When loaded from BBM1 v2 weights, stems 5 [Toms] and 6 [Clap/Perc] are zeroed while stem 4 holds Ride/Perc.)
    std::array<std::vector<float>, kStemCount * 2> stems;
    // Original stereo audio at `sampleRate` (used for unity-null verification).
    std::array<std::vector<float>, 2> original;

    bool valid() const noexcept { return numSamples > 0 && stems[0].size() == static_cast<std::size_t>(numSamples); }
};

using ProgressFn = std::function<void(std::string_view stage, int done, int total)>;

struct DecompileOptions {
    // Number of parallel chunk worker threads (0 = auto based on hardware concurrency).
    int threads = 0;
    // Pool a Global Kit Fingerprint across representative track windows for long-form tracks (> 5.5 s).
    bool useGlobalKitFp = true;
    ProgressFn progress{};
    const std::atomic<bool>* cancel = nullptr;
};

// Immutable unpacked neural weights shared safely across concurrent inference threads (supports BBM2 and BBM1).
class Weights {
  public:
    struct Storage;
    ~Weights();
    Weights(Weights&&) noexcept;
    Weights& operator=(Weights&&) noexcept;

    static std::shared_ptr<const Weights> loadFromBytes(std::span<const std::uint8_t> bytes);
    static std::shared_ptr<const Weights> loadFromFile(const std::filesystem::path& path);

    std::uint32_t formatVersion() const noexcept;    // 2 for BBM2, 1 for BBM1
    std::uint32_t archId() const noexcept;           // 2 = De-Mix v3 (8 stems), 1 = RoFormer v2 (6 stems)
    int stemCount() const noexcept;                  // 8 or 6
    int transcribeClassCount() const noexcept;       // 10 or 8
    bool hasGlobalKitFp() const noexcept;            // true for v3-C
    const std::vector<float>& thresholds() const noexcept;
    const Storage& storage() const noexcept { return *storage_; }

  private:
    explicit Weights(std::unique_ptr<Storage> s);
    std::unique_ptr<Storage> storage_;
};

// Builds the 27-channel (v3, 9 classes x 3) or 21-channel (v2, 7 classes x 3) multi-scale conditioning roll.
std::vector<float> eventsToCondRoll(std::span<const Event> events, int numFrames, int hop = kRefineHop,
                                    int primaryClasses = kDrumClassCount);

// Backward-compatible exact additive fold: 8 v3 stems -> 6 legacy v2 stems (Ride/Perc = Ride/Crash + Toms + Clap/Perc).
std::array<std::vector<float>, kLegacyStemCount * 2> foldStems8To6(
    const std::array<std::vector<float>, kStemCount * 2>& stems8);

// Estimates tempo from how the hits fit a 4/4 bar. A file cut to a whole number of bars gets its exact tempo from its
// length, as long as the hits agree. Falls back to the length, then to 120 BPM, when there are fewer than four hits.
void estimateTempo(int numSamples, int sampleRate, std::span<const Event> events, float& outBpm, int& outBars);

// Removes hits that the audio does not support: fainter than -60 dBFS with no attack. Stage 1 standardizes every window
// to its own level, so it reports hits in noise and separation residue that nobody can hear.
void removePhantomEvents(std::vector<Event>& events, std::span<const float> left, std::span<const float> right,
                         int sampleRate);

// Computes worst-case unity-null residual in dB (10 * log10(||sum(stems) - original||^2 / ||original||^2)).
double measureUnityNullDb(const DecompiledBreak& brk) noexcept;

// Native C++20 Breakbone decompiler (Stage 1 Transcribe v3/v2 + Stage 2 De-Mix v3 / Refine v2).
// Thread-safe for concurrent calls sharing the same immutable `Weights`.
class Decompiler {
  public:
    explicit Decompiler(std::shared_ptr<const Weights> weights);

    // Stage 1 on a single 48 kHz stereo window.
    TranscribeRaw transcribe48k(std::span<const float> left, std::span<const float> right,
                                const std::atomic<bool>* cancel = nullptr) const;

    // Extracts a single-window [8 * 128] kit timbre fingerprint for v3-C long-form Global Kit Fingerprint pooling.
    std::array<float, kStemCount * kKitFpDim> extractKitFingerprint48k(std::span<const float> left,
                                                                       std::span<const float> right,
                                                                       std::span<const float> condRoll, int condFrames,
                                                                       const std::atomic<bool>* cancel = nullptr) const;

    // Stage 2 on a single 48 kHz stereo window given a prebuilt conditioning roll (27xT for v3, 21xT for v2)
    // and optional external Global Kit Fingerprint [8 * 128].
    std::array<std::vector<float>, kStemCount * 2> refine48k(std::span<const float> left, std::span<const float> right,
                                                             std::span<const float> condRoll, int condFrames,
                                                             const std::atomic<bool>* cancel = nullptr,
                                                             std::span<const float> kitFp = {}) const;

    // Full end-to-end decompilation at any sample rate and arbitrary track length (parallel OLA for > 5.5 s).
    DecompiledBreak decompile(std::span<const float> left, std::span<const float> right, int sampleRate,
                              const DecompileOptions& options = {}) const;

  private:
    std::shared_ptr<const Weights> weights_;
};

} // namespace bb
