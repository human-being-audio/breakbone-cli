// SPDX-License-Identifier: Apache-2.0
#include "breakbone/audio_io.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <vector>

#if !defined(_WIN32)
#include <fcntl.h>
#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>
extern char** environ;
#else
#include <process.h>
#endif

namespace bb {
namespace {

std::uint16_t readLe16(const std::uint8_t* p) noexcept {
    return static_cast<std::uint16_t>(static_cast<std::uint16_t>(p[0]) | (static_cast<std::uint16_t>(p[1]) << 8u));
}

std::uint32_t readLe32(const std::uint8_t* p) noexcept {
    return static_cast<std::uint32_t>(p[0]) | (static_cast<std::uint32_t>(p[1]) << 8u) |
           (static_cast<std::uint32_t>(p[2]) << 16u) | (static_cast<std::uint32_t>(p[3]) << 24u);
}

void writeLe16(std::vector<std::uint8_t>& buf, std::uint16_t v) {
    buf.push_back(static_cast<std::uint8_t>(v & 0xFFu));
    buf.push_back(static_cast<std::uint8_t>((v >> 8u) & 0xFFu));
}

void writeLe32(std::vector<std::uint8_t>& buf, std::uint32_t v) {
    buf.push_back(static_cast<std::uint8_t>(v & 0xFFu));
    buf.push_back(static_cast<std::uint8_t>((v >> 8u) & 0xFFu));
    buf.push_back(static_cast<std::uint8_t>((v >> 16u) & 0xFFu));
    buf.push_back(static_cast<std::uint8_t>((v >> 24u) & 0xFFu));
}

bool runQuietProcess(const std::vector<std::string>& args) {
    if (args.empty())
        return false;
#if !defined(_WIN32)
    std::vector<char*> argv;
    argv.reserve(args.size() + 1);
    for (const auto& s : args)
        argv.push_back(const_cast<char*>(s.c_str()));
    argv.push_back(nullptr);

    posix_spawn_file_actions_t actions;
    posix_spawn_file_actions_init(&actions);
    posix_spawn_file_actions_addopen(&actions, STDOUT_FILENO, "/dev/null", O_WRONLY, 0);
    posix_spawn_file_actions_addopen(&actions, STDERR_FILENO, "/dev/null", O_WRONLY, 0);

    pid_t pid = 0;
    const int rc = posix_spawnp(&pid, argv[0], &actions, nullptr, argv.data(), environ);
    posix_spawn_file_actions_destroy(&actions);
    if (rc != 0)
        return false;
    int status = 0;
    if (waitpid(pid, &status, 0) < 0)
        return false;
    return WIFEXITED(status) && WEXITSTATUS(status) == 0;
#else
    auto quoteWinArg = [](const std::string& arg) -> std::string {
        if (!arg.empty() && arg.find_first_of(" \t\n\v\"") == std::string::npos)
            return arg;
        std::string out = "\"";
        for (std::size_t i = 0; i < arg.size(); ++i) {
            std::size_t backslashes = 0;
            while (i < arg.size() && arg[i] == '\\') {
                ++backslashes;
                ++i;
            }
            if (i == arg.size()) {
                out.append(backslashes * 2, '\\');
            } else if (arg[i] == '"') {
                out.append(backslashes * 2 + 1, '\\');
                out.push_back('"');
            } else {
                out.append(backslashes, '\\');
                out.push_back(arg[i]);
            }
        }
        out.push_back('"');
        return out;
    };
    std::vector<std::string> quoted;
    quoted.reserve(args.size());
    std::vector<const char*> argv;
    argv.reserve(args.size() + 1);
    for (std::size_t i = 0; i < args.size(); ++i) {
        quoted.push_back(i == 0 ? args[i] : quoteWinArg(args[i]));
        argv.push_back(quoted.back().c_str());
    }
    argv.push_back(nullptr);
    const intptr_t rc = _spawnvp(_P_WAIT, argv[0], argv.data());
    return rc == 0;
#endif
}

bool looksLikeRiffWave(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in)
        return false;
    char hdr[12]{};
    in.read(hdr, 12);
    return in.gcount() == 12 && std::memcmp(hdr, "RIFF", 4) == 0 && std::memcmp(hdr + 8, "WAVE", 4) == 0;
}

} // namespace

bool readWavFile(const std::filesystem::path& path, AudioBuffer& out, std::string& error) {
    out = {};
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) {
        error = "Could not open file: " + path.string();
        return false;
    }
    const auto sz = in.tellg();
    if (sz < 44) {
        error = "File is too small to be a valid WAV: " + path.string();
        return false;
    }
    in.seekg(0, std::ios::beg);
    std::vector<std::uint8_t> bytes(static_cast<std::size_t>(sz));
    if (!in.read(reinterpret_cast<char*>(bytes.data()), sz)) {
        error = "Failed reading file: " + path.string();
        return false;
    }

    if (std::memcmp(bytes.data(), "RIFF", 4) != 0 || std::memcmp(bytes.data() + 8, "WAVE", 4) != 0) {
        error = "Not a RIFF/WAVE file: " + path.string();
        return false;
    }

    bool haveFmt = false;
    bool haveData = false;
    std::uint16_t audioFormat = 0;
    std::uint16_t numChannels = 0;
    std::uint32_t sampleRate = 0;
    std::uint16_t blockAlign = 0;
    std::uint16_t bitsPerSample = 0;
    std::size_t dataOffset = 0;
    std::size_t dataSize = 0;

    std::size_t pos = 12;
    while (pos + 8 <= bytes.size()) {
        const std::uint8_t* id = bytes.data() + pos;
        const std::uint32_t chunkSize = readLe32(bytes.data() + pos + 4);
        pos += 8;
        if (pos + chunkSize > bytes.size()) {
            // Allow truncated last data chunk gracefully if some hosts write slightly oversize headers.
            if (std::memcmp(id, "data", 4) == 0) {
                dataOffset = pos;
                dataSize = bytes.size() - pos;
                haveData = true;
            }
            break;
        }
        if (std::memcmp(id, "fmt ", 4) == 0 && chunkSize >= 16) {
            audioFormat = readLe16(bytes.data() + pos);
            numChannels = readLe16(bytes.data() + pos + 2);
            sampleRate = readLe32(bytes.data() + pos + 4);
            blockAlign = readLe16(bytes.data() + pos + 12);
            bitsPerSample = readLe16(bytes.data() + pos + 14);
            if (audioFormat == 0xFFFEu && chunkSize >= 40) {
                // WAVE_FORMAT_EXTENSIBLE: inspect SubFormat GUID first two bytes (1 = PCM, 3 = IEEE float).
                audioFormat = readLe16(bytes.data() + pos + 24);
            }
            haveFmt = true;
        } else if (std::memcmp(id, "data", 4) == 0) {
            dataOffset = pos;
            dataSize = chunkSize;
            haveData = true;
        }
        pos += chunkSize + (chunkSize & 1u);
    }

    if (!haveFmt || !haveData || numChannels == 0 || sampleRate == 0) {
        error = "Missing or invalid fmt/data chunk in WAV: " + path.string();
        return false;
    }
    const std::size_t bytesPerSample = bitsPerSample / 8u;
    const std::size_t frameBytes =
        blockAlign >= numChannels * bytesPerSample ? blockAlign : (static_cast<std::size_t>(numChannels) * bytesPerSample);
    if (bytesPerSample == 0 || frameBytes == 0) {
        error = "Unsupported bit depth in WAV: " + path.string();
        return false;
    }

    const bool isPcm = (audioFormat == 1u);
    const bool isFloat = (audioFormat == 3u);
    if ((!isPcm && !isFloat) || (isPcm && bitsPerSample != 8 && bitsPerSample != 16 && bitsPerSample != 24 && bitsPerSample != 32) ||
        (isFloat && bitsPerSample != 32 && bitsPerSample != 64)) {
        error = "Unsupported WAV encoding (format=" + std::to_string(audioFormat) + ", bits=" +
                std::to_string(bitsPerSample) + "): " + path.string();
        return false;
    }

    const std::size_t numFrames = dataSize / frameBytes;
    if (numFrames == 0) {
        error = "WAV contains zero audio frames: " + path.string();
        return false;
    }

    auto decodeSample = [&](const std::uint8_t* p) noexcept -> float {
        if (isFloat) {
            if (bitsPerSample == 32) {
                float v = 0.0f;
                std::memcpy(&v, p, 4);
                return std::isfinite(v) ? v : 0.0f;
            }
            double v = 0.0;
            std::memcpy(&v, p, 8);
            return std::isfinite(v) ? static_cast<float>(v) : 0.0f;
        }
        if (bitsPerSample == 8) {
            return (static_cast<float>(p[0]) - 128.0f) / 128.0f;
        }
        if (bitsPerSample == 16) {
            const auto v = static_cast<std::int16_t>(readLe16(p));
            return static_cast<float>(v) / 32768.0f;
        }
        if (bitsPerSample == 24) {
            std::int32_t v = static_cast<std::int32_t>(p[0]) | (static_cast<std::int32_t>(p[1]) << 8) |
                             (static_cast<std::int32_t>(p[2]) << 16);
            if ((v & 0x00800000) != 0)
                v |= static_cast<std::int32_t>(0xFF000000u);
            return static_cast<float>(v) / 8388608.0f;
        }
        const auto v = static_cast<std::int32_t>(readLe32(p));
        return static_cast<float>(static_cast<double>(v) / 2147483648.0);
    };

    out.sampleRate = static_cast<int>(sampleRate);
    out.sourceChannels = static_cast<int>(numChannels);
    out.left.resize(numFrames);
    out.right.resize(numFrames);

    const std::uint8_t* base = bytes.data() + dataOffset;
    for (std::size_t i = 0; i < numFrames; ++i) {
        const std::uint8_t* f = base + i * frameBytes;
        const float l = decodeSample(f);
        const float r = numChannels >= 2 ? decodeSample(f + bytesPerSample) : l;
        out.left[i] = l;
        out.right[i] = r;
    }
    return true;
}

bool loadAudioFile(const std::filesystem::path& path, AudioBuffer& out, std::string& error) {
    if (!std::filesystem::exists(path)) {
        error = "Input file not found: " + path.string();
        return false;
    }
    if (looksLikeRiffWave(path))
        return readWavFile(path, out, error);

    // Non-WAV input (AIFF, FLAC, MP3, M4A, OGG): transparently decode via system afconvert (macOS) or ffmpeg.
    const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
    const auto tmpWav = std::filesystem::temp_directory_path() / ("breakbone_decode_" + std::to_string(stamp) + ".wav");
    struct Cleanup {
        std::filesystem::path p;
        ~Cleanup() {
            std::error_code ec;
            std::filesystem::remove(p, ec);
        }
    } cleanup{tmpWav};

    bool decoded = false;
#if defined(__APPLE__)
    decoded = runQuietProcess({"afconvert", "-f", "WAVE", "-d", "LEF32", "-c", "2", path.string(), tmpWav.string()});
#endif
    if (!decoded) {
        decoded = runQuietProcess(
            {"ffmpeg", "-y", "-v", "error", "-i", path.string(), "-ac", "2", "-c:a", "pcm_f32le", tmpWav.string()});
    }
    if (!decoded) {
        error = "Unsupported non-WAV format and neither afconvert nor ffmpeg could decode: " + path.string() +
                " (convert to WAV first with: ffmpeg -i input -c:a pcm_f32le out.wav)";
        return false;
    }
    return readWavFile(tmpWav, out, error);
}

bool writeWavFile(const std::filesystem::path& path, std::span<const float> left, std::span<const float> right,
                  int sampleRate, WavFormat format, std::string& error) {
    const std::size_t n = std::min(left.size(), right.size());
    if (sampleRate <= 0) {
        error = "Invalid sample rate for WAV output";
        return false;
    }

    const std::uint16_t formatTag = (format == WavFormat::float32) ? 3u : 1u;
    const std::uint16_t bitsPerSample = (format == WavFormat::float32) ? 32u : (format == WavFormat::pcm24 ? 24u : 16u);
    const std::uint16_t channels = 2u;
    const std::uint16_t bytesPerSample = bitsPerSample / 8u;
    const std::uint16_t blockAlign = static_cast<std::uint16_t>(channels * bytesPerSample);
    const std::uint32_t byteRate = static_cast<std::uint32_t>(sampleRate) * blockAlign;
    const std::uint64_t dataBytes64 = static_cast<std::uint64_t>(n) * blockAlign;
    if (dataBytes64 > 0xFFFFF000ULL) {
        error = "Output WAV exceeds 4 GB RIFF limit";
        return false;
    }
    const auto dataBytes = static_cast<std::uint32_t>(dataBytes64);

    std::vector<std::uint8_t> hdr;
    hdr.reserve(64);
    const bool writeFact = (format == WavFormat::float32);
    const std::uint32_t riffSize = 4u + (8u + 16u) + (writeFact ? (8u + 4u) : 0u) + (8u + dataBytes);

    hdr.insert(hdr.end(), {'R', 'I', 'F', 'F'});
    writeLe32(hdr, riffSize);
    hdr.insert(hdr.end(), {'W', 'A', 'V', 'E', 'f', 'm', 't', ' '});
    writeLe32(hdr, 16u);
    writeLe16(hdr, formatTag);
    writeLe16(hdr, channels);
    writeLe32(hdr, static_cast<std::uint32_t>(sampleRate));
    writeLe32(hdr, byteRate);
    writeLe16(hdr, blockAlign);
    writeLe16(hdr, bitsPerSample);
    if (writeFact) {
        hdr.insert(hdr.end(), {'f', 'a', 'c', 't'});
        writeLe32(hdr, 4u);
        writeLe32(hdr, static_cast<std::uint32_t>(n));
    }
    hdr.insert(hdr.end(), {'d', 'a', 't', 'a'});
    writeLe32(hdr, dataBytes);

    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) {
        error = "Could not open output file for writing: " + path.string();
        return false;
    }
    out.write(reinterpret_cast<const char*>(hdr.data()), static_cast<std::streamsize>(hdr.size()));

    constexpr std::size_t kBufFrames = 4096;
    std::vector<std::uint8_t> chunk;
    chunk.reserve(kBufFrames * blockAlign);

    for (std::size_t off = 0; off < n; off += kBufFrames) {
        const std::size_t cnt = std::min(kBufFrames, n - off);
        chunk.clear();
        if (format == WavFormat::float32) {
            chunk.resize(cnt * 8u);
            for (std::size_t i = 0; i < cnt; ++i) {
                const float l = std::isfinite(left[off + i]) ? left[off + i] : 0.0f;
                const float r = std::isfinite(right[off + i]) ? right[off + i] : 0.0f;
                std::memcpy(chunk.data() + i * 8u, &l, 4);
                std::memcpy(chunk.data() + i * 8u + 4u, &r, 4);
            }
        } else if (format == WavFormat::pcm24) {
            chunk.resize(cnt * 6u);
            for (std::size_t i = 0; i < cnt; ++i) {
                const float samples[2]{std::clamp(left[off + i], -1.0f, 1.0f), std::clamp(right[off + i], -1.0f, 1.0f)};
                for (int c = 0; c < 2; ++c) {
                    const auto q = static_cast<std::int32_t>(std::clamp(
                        std::llround(static_cast<double>(samples[c]) * 8388607.0), -8388608LL, 8388607LL));
                    const std::size_t p = i * 6u + static_cast<std::size_t>(c * 3);
                    chunk[p + 0] = static_cast<std::uint8_t>(q & 0xFF);
                    chunk[p + 1] = static_cast<std::uint8_t>((q >> 8) & 0xFF);
                    chunk[p + 2] = static_cast<std::uint8_t>((q >> 16) & 0xFF);
                }
            }
        } else {
            chunk.resize(cnt * 4u);
            for (std::size_t i = 0; i < cnt; ++i) {
                const float samples[2]{std::clamp(left[off + i], -1.0f, 1.0f), std::clamp(right[off + i], -1.0f, 1.0f)};
                for (int c = 0; c < 2; ++c) {
                    const auto q = static_cast<std::int16_t>(std::clamp(
                        std::llround(static_cast<double>(samples[c]) * 32767.0), -32768LL, 32767LL));
                    const std::size_t p = i * 4u + static_cast<std::size_t>(c * 2);
                    chunk[p + 0] = static_cast<std::uint8_t>(q & 0xFF);
                    chunk[p + 1] = static_cast<std::uint8_t>((q >> 8) & 0xFF);
                }
            }
        }
        out.write(reinterpret_cast<const char*>(chunk.data()), static_cast<std::streamsize>(chunk.size()));
    }

    if (!out.good()) {
        error = "I/O error writing WAV: " + path.string();
        return false;
    }
    return true;
}

} // namespace bb
