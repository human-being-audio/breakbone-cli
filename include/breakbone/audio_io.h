// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <filesystem>
#include <span>
#include <string>
#include <vector>

namespace bb {

enum class WavFormat { float32, pcm24, pcm16 };

struct AudioBuffer {
    int sampleRate = 48000;
    int sourceChannels = 2;
    std::vector<float> left;
    std::vector<float> right;

    bool empty() const noexcept { return left.empty() || right.empty(); }
    int numFrames() const noexcept { return static_cast<int>(left.size()); }
    double durationSec() const noexcept {
        return sampleRate > 0 ? static_cast<double>(left.size()) / static_cast<double>(sampleRate) : 0.0;
    }
};

// Reads standard RIFF/WAVE files (8/16/24/32-bit PCM, 32/64-bit IEEE float, WAVE_FORMAT_EXTENSIBLE, mono or stereo).
bool readWavFile(const std::filesystem::path& path, AudioBuffer& out, std::string& error);

// Reads WAV natively; transparently decodes AIFF/FLAC/MP3/M4A/OGG via afconvert (macOS) or ffmpeg if available.
bool loadAudioFile(const std::filesystem::path& path, AudioBuffer& out, std::string& error);

// Writes a stereo RIFF/WAVE file in 32-bit float, 24-bit PCM, or 16-bit PCM.
bool writeWavFile(const std::filesystem::path& path, std::span<const float> left, std::span<const float> right,
                  int sampleRate, WavFormat format, std::string& error);

} // namespace bb
