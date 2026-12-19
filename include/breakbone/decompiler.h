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
inline constexpr int kTranscribeClasses = 8;
inline constexpr int kDrumClassCount = 7;
inline constexpr int kStemCount = 6;
inline constexpr int kCondChannels = 21;

// Verified SHA-256 of the official Breakbone v2 48 kHz stereo model weights (Breakbone-v2.bbm).
inline constexpr std::string_view kBreakboneV2Filename = "Breakbone-v2.bbm";
inline constexpr std::string_view kBreakboneV2Sha256 =
    "4249ac40fa1fafdf1308fa2935777c8152a81cb3e06aaa6c64cf8461d16ca5ae";

enum class DrumClass : std::uint8_t {
    kick = 0,
    mainSnare = 1,
    ghostSnare = 2,
    hatClosed = 3,
    hatOpen = 4,
    rideCrash = 5,
    tomPerc = 6,
    anySnare = 7
};

enum class Stem : std::uint8_t {
    kick = 0,
    mainSnare = 1,
    ghostSnare = 2,
    hats = 3,
    rideTom = 4,
    room = 5,
    count = 6
};

inline constexpr std::array<std::string_view, kStemCount> kStemNames{
    "Kick", "Main Snare", "Ghost Snare", "Hats", "Ride / Perc", "Room"};

inline constexpr std::array<std::string_view, kStemCount> kStemFileSlugs{
    "01_Kick", "02_Main_Snare", "03_Ghost_Snare", "04_Hats", "05_Ride_Perc", "06_Room"};

inline constexpr std::array<std::string_view, kStemCount> kStemCliKeys{
    "kick", "snare", "ghost", "hats", "ride", "room"};

inline constexpr std::array<std::string_view, kDrumClassCount> kDrumClassNames{
    "Kick", "Main Snare", "Ghost Snare", "Closed Hat", "Open Hat", "Ride / Crash", "Tom / Perc"};

inline constexpr std::array<std::uint8_t, kDrumClassCount> kDrumClassGmNote{
    36, // Kick
    38, // Main Snare
    40, // Ghost Snare
    42, // Closed Hat
    46, // Open Hat
    51, // Ride / Crash
    45  // Tom / Perc
};

struct Event {
    float timeSec = 0.0f;
    DrumClass cls = DrumClass::kick;
    float velocity = 0.8f;
    float confidence = 1.0f;
    bool muted = false;
};

struct TranscribeRaw {
    int frames = 0;
    std::vector<float> features;   // (4, 128, frames)
    std::vector<float> onsetProbs; // (8, frames)
    std::vector<float> offsetPred; // (8, frames)
    std::vector<float> velPred;    // (8, frames)
    std::vector<Event> events;
};

struct DecompiledBreak {
    int sampleRate = kModelSampleRate;
    int numSamples = 0;
    float detectedBpm = 120.0f;
    int detectedBars = 2;
    std::vector<Event> events;
    // Six phase-coherent stereo stems stored as [stem * 2 + ch][sample].
    std::array<std::vector<float>, kStemCount * 2> stems;
    // Original stereo audio at `sampleRate` (used for unity-null verification).
    std::array<std::vector<float>, 2> original;

    bool valid() const noexcept { return numSamples > 0 && stems[0].size() == static_cast<std::size_t>(numSamples); }
};

using ProgressFn = std::function<void(std::string_view stage, int done, int total)>;

struct DecompileOptions {
    // Number of parallel chunk worker threads (0 = auto based on hardware concurrency).
    int threads = 0;
    ProgressFn progress{};
    const std::atomic<bool>* cancel = nullptr;
};

// Immutable unpacked neural weights shared safely across concurrent inference threads.
class Weights {
  public:
    struct Storage;
    ~Weights();
    Weights(Weights&&) noexcept;
    Weights& operator=(Weights&&) noexcept;

    static std::shared_ptr<const Weights> loadFromBytes(std::span<const std::uint8_t> bytes);
    static std::shared_ptr<const Weights> loadFromFile(const std::filesystem::path& path);

    const std::array<float, kTranscribeClasses>& thresholds() const noexcept;
    const Storage& storage() const noexcept { return *storage_; }

  private:
    explicit Weights(std::unique_ptr<Storage> s);
    std::unique_ptr<Storage> storage_;
};

// Builds the 21-channel multi-scale conditioning roll [21 * numFrames] from decoded or edited events.
std::vector<float> eventsToCondRoll(std::span<const Event> events, int numFrames, int hop = kRefineHop);

// Estimates tempo BPM (from bar duration on short breaks, or kick/snare IOI on long tracks).
void estimateTempo(int numSamples, int sampleRate, std::span<const Event> events, float& outBpm, int& outBars);

// Computes worst-case unity-null residual in dB (10 * log10(||sum(stems) - original||^2 / ||original||^2)).
double measureUnityNullDb(const DecompiledBreak& brk) noexcept;

// Native C++20 Breakbone decompiler (Stage 1 Transcribe v2 + Stage 3 Refine v2).
// Thread-safe for concurrent calls sharing the same immutable `Weights`.
class Decompiler {
  public:
    explicit Decompiler(std::shared_ptr<const Weights> weights);

    // Stage 1 on a single 48 kHz stereo window.
    TranscribeRaw transcribe48k(std::span<const float> left, std::span<const float> right,
                                const std::atomic<bool>* cancel = nullptr) const;

    // Stage 3 on a single 48 kHz stereo window given a prebuilt 21-ch conditioning roll.
    std::array<std::vector<float>, kStemCount * 2> refine48k(std::span<const float> left, std::span<const float> right,
                                                             std::span<const float> condRoll21xT, int condFrames,
                                                             const std::atomic<bool>* cancel = nullptr) const;

    // Full end-to-end decompilation at any sample rate and arbitrary track length (parallel OLA for > 5.5 s).
    DecompiledBreak decompile(std::span<const float> left, std::span<const float> right, int sampleRate,
                              const DecompileOptions& options = {}) const;

  private:
    std::shared_ptr<const Weights> weights_;
};

} // namespace bb
