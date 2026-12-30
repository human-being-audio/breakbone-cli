// SPDX-License-Identifier: Apache-2.0
#include "breakbone/audio_io.h"
#include "breakbone/decompiler.h"
#include "breakbone/midi.h"
#include "breakbone/output_paths.h"
#include "breakbone/sha256.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

#if !defined(_WIN32)
#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>
extern char** environ;
#else
#include <process.h>
#endif

#ifndef BREAKBONE_CLI_VERSION
#define BREAKBONE_CLI_VERSION "0.2.1"
#endif

namespace {

namespace fs = std::filesystem;

constexpr std::string_view kDefaultHfRepo = "seandearnaley/breakbone";

std::string getEnvStr(const char* name) {
#if defined(_WIN32)
    char* val = nullptr;
    std::size_t len = 0;
    if (_dupenv_s(&val, &len, name) != 0 || val == nullptr)
        return {};
    std::string out(val);
    std::free(val);
    return out;
#else
    const char* val = std::getenv(name);
    return val != nullptr ? std::string(val) : std::string{};
#endif
}

fs::path defaultCacheDir() {
    if (const std::string xdg = getEnvStr("XDG_CACHE_HOME"); !xdg.empty())
        return fs::path(xdg) / "breakbone";
#if defined(_WIN32)
    if (const std::string app = getEnvStr("LOCALAPPDATA"); !app.empty())
        return fs::path(app) / "breakbone";
#endif
    if (const std::string home = getEnvStr("HOME"); !home.empty())
        return fs::path(home) / ".cache" / "breakbone";
    return fs::current_path() / ".breakbone_cache";
}

bool runInheritedProcess(const std::vector<std::string>& args) {
    if (args.empty())
        return false;
#if !defined(_WIN32)
    std::vector<char*> argv;
    argv.reserve(args.size() + 1);
    for (const auto& s : args)
        argv.push_back(const_cast<char*>(s.c_str()));
    argv.push_back(nullptr);
    pid_t pid = 0;
    if (posix_spawnp(&pid, argv[0], nullptr, nullptr, argv.data(), environ) != 0)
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
    return _spawnvp(_P_WAIT, argv[0], argv.data()) == 0;
#endif
}

bool downloadModelFromHf(const std::string& repoId, std::string_view filename, std::string_view expectedSha,
                         const fs::path& destPath, bool quiet, std::string& error) {
    if (repoId.empty() || repoId.find('/') == std::string::npos) {
        error = "Invalid Hugging Face repo ID: '" + repoId + "' (expected owner/repo)";
        return false;
    }
    for (char ch : repoId) {
        const auto c = static_cast<unsigned char>(ch);
        if (!(std::isalnum(c) || c == '-' || c == '_' || c == '.' || c == '/')) {
            error = "Invalid character in Hugging Face repo ID: '" + repoId + "'";
            return false;
        }
    }

    std::error_code ec;
    fs::create_directories(destPath.parent_path(), ec);
    const fs::path tmpPath = destPath.string() + ".download";
    fs::remove(tmpPath, ec);

    const std::string url = "https://huggingface.co/" + repoId + "/resolve/main/" + std::string(filename);
    if (!quiet) {
        std::cerr << "Downloading " << filename << " from " << url << "\n";
        std::cerr << "Note: you can use your stems and MIDI commercially. The model itself is governed by the Breakbone Model License (LICENSE-MODEL.md).\n";
    }

    std::vector<std::string> cmd{"curl", "-fL", "--retry", "3", "-o", tmpPath.string()};
    if (quiet)
        cmd.push_back("-sS");
    else
        cmd.push_back("--progress-bar");
    if (const std::string token = getEnvStr("HF_TOKEN"); !token.empty()) {
        cmd.push_back("-H");
        cmd.push_back("Authorization: Bearer " + token);
    }
    cmd.push_back(url);

    if (!runInheritedProcess(cmd) || !fs::exists(tmpPath)) {
        fs::remove(tmpPath, ec);
        error = "Failed to download weights from " + url + " (pass --model /path/to/" + std::string(filename) +
                " or --repo <owner/repo>)";
        return false;
    }

    const std::string gotHash = bb::sha256FileHex(tmpPath);
    if (gotHash != expectedSha) {
        fs::remove(tmpPath, ec);
        error = "SHA-256 mismatch for downloaded weights (got " + gotHash + ", expected " + std::string(expectedSha) +
                ")";
        return false;
    }

    fs::rename(tmpPath, destPath, ec);
    if (ec) {
        fs::remove(tmpPath, ec);
        error = "Could not move downloaded model into cache: " + destPath.string();
        return false;
    }
    if (!quiet)
        std::cerr << "Verified SHA-256 and cached at " << destPath.string() << "\n";
    return true;
}

std::string jsonEscape(std::string_view s) {
    std::string out;
    out.reserve(s.size() + 4);
    for (char c : s) {
        if (c == '"' || c == '\\')
            out.push_back('\\');
        out.push_back(c);
    }
    return out;
}

bool writeEventsJson(const fs::path& path, const bb::DecompiledBreak& brk, double bpm) {
    std::ofstream out(path, std::ios::trunc);
    if (!out)
        return false;
    out << std::fixed << std::setprecision(5);
    out << "{\n";
    out << "  \"sample_rate\": " << brk.sampleRate << ",\n";
    out << "  \"num_samples\": " << brk.numSamples << ",\n";
    out << "  \"duration_sec\": " << (static_cast<double>(brk.numSamples) / static_cast<double>(brk.sampleRate)) << ",\n";
    out << "  \"stem_count\": " << brk.activeStemCount << ",\n";
    out << "  \"bpm\": " << std::setprecision(2) << bpm << ",\n";
    out << "  \"events\": [\n";
    for (std::size_t i = 0; i < brk.events.size(); ++i) {
        const auto& ev = brk.events[i];
        const int ci = std::clamp(static_cast<int>(ev.cls), 0, bb::kDrumClassCount - 1);
        out << "    {\"time_sec\": " << std::setprecision(5) << ev.timeSec
            << ", \"class\": \"" << jsonEscape(bb::kDrumClassNames[static_cast<std::size_t>(ci)]) << "\""
            << ", \"midi_note\": " << static_cast<int>(bb::kDrumClassGmNote[static_cast<std::size_t>(ci)])
            << ", \"velocity\": " << std::setprecision(4) << ev.velocity
            << ", \"confidence\": " << ev.confidence << "}";
        if (i + 1 < brk.events.size())
            out << ",";
        out << "\n";
    }
    out << "  ]\n}\n";
    return out.good();
}

void printUsage() {
    std::cout
        << "breakbone " << BREAKBONE_CLI_VERSION
        << " — Neural 8-stem De-Mix drum decompiler & 9-class MIDI extractor (Human Being Audio)\n\n"
        << "Usage:\n"
        << "  breakbone <input.wav...> [options]\n"
        << "  breakbone --download [--repo <owner/repo>]\n\n"
        << "Outputs (8-stem phase-coherent, unity-null < -125 dB):\n"
        << "  01_Kick.wav        02_Main_Snare.wav  03_Ghost_Snare.wav  04_Hats.wav\n"
        << "  05_Ride_Crash.wav  06_Toms.wav        07_Clap_Perc.wav    08_Room.wav  +  Groove.mid\n\n"
        << "Options:\n"
        << "  -o, --output <dir>      Output directory (default: <input>_stems/ beside input)\n"
        << "  -m, --model <path>      Path to local Breakbone-v3.bbm weights\n"
        << "      --repo <owner/repo> Hugging Face model repo (default: $BREAKBONE_HF_REPO or " << kDefaultHfRepo
        << ")\n"
        << "      --download          Download & SHA-256 verify Breakbone-v3.bbm to cache and exit\n"
        << "      --force             With --download, overwrite any existing cached model file\n"
        << "      --format <fmt>      WAV output format: float32 (default) | pcm24 | pcm16\n"
        << "      --stems <list>      Subset: kick,snare,ghost,hats,ride,toms,clap,room,all\n"
        << "      --fold-6            Fold 8 stems additively into compact 6-stem layout (05_Ride_Perc)\n"
        << "      --no-kit-fp         Disable Pass-1 Global Kit Fingerprint pooling on >5.5 s tracks\n"
        << "      --no-midi           Skip writing Groove.mid\n"
        << "      --json              Also write events.json with timestamps, classes, velocities\n"
        << "      --bpm <float>       Override MIDI tempo BPM (default: auto-estimated)\n"
        << "  -j, --threads <n>       Worker threads for multi-chunk tracks (default: auto)\n"
        << "      --verify-null       Measure & print unity-null reconstruction dB\n"
        << "  -q, --quiet             Suppress progress output\n"
        << "  -h, --help              Show this help\n"
        << "  -V, --version           Show version\n";
}

bool parseStemMask(std::string_view spec, std::array<bool, bb::kStemCount>& mask, std::string& error) {
    mask.fill(false);
    std::size_t pos = 0;
    while (pos <= spec.size()) {
        const std::size_t comma = spec.find(',', pos);
        std::string token(spec.substr(pos, comma == std::string_view::npos ? spec.size() - pos : comma - pos));
        for (char& ch : token)
            ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
        if (!token.empty()) {
            bool matched = false;
            if (token == "all") {
                mask.fill(true);
                matched = true;
            } else {
                for (int s = 0; s < bb::kStemCount; ++s) {
                    if (token == bb::kStemCliKeys[static_cast<std::size_t>(s)] ||
                        (s == 1 && token == "main_snare") || (s == 2 && token == "ghost_snare") ||
                        (s == 4 && (token == "ride_crash" || token == "ride_perc")) ||
                        (s == 5 && token == "tom") ||
                        (s == 6 && (token == "clap_perc" || token == "perc" || token == "rim"))) {
                        mask[static_cast<std::size_t>(s)] = true;
                        matched = true;
                        break;
                    }
                }
            }
            if (!matched) {
                error = "Unknown stem key '" + token + "' (valid: kick,snare,ghost,hats,ride,toms,clap,room,all)";
                return false;
            }
        }
        if (comma == std::string_view::npos)
            break;
        pos = comma + 1;
    }
    if (!std::any_of(mask.begin(), mask.end(), [](bool v) { return v; })) {
        error = "--stems requires at least one stem key (valid: kick,snare,ghost,hats,ride,toms,clap,room,all)";
        return false;
    }
    return true;
}

bool parseStrictDouble(const std::string& text, double& out) noexcept {
    try {
        std::size_t idx = 0;
        const double v = std::stod(text, &idx);
        if (idx != text.size() || !std::isfinite(v))
            return false;
        out = v;
        return true;
    } catch (...) {
        return false;
    }
}

bool parseStrictInt(const std::string& text, int& out) noexcept {
    try {
        std::size_t idx = 0;
        const int v = std::stoi(text, &idx);
        if (idx != text.size())
            return false;
        out = v;
        return true;
    } catch (...) {
        return false;
    }
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        printUsage();
        return 1;
    }

    std::vector<fs::path> inputs;
    fs::path outputDir;
    fs::path modelPath;
    std::string hfRepo = getEnvStr("BREAKBONE_HF_REPO");
    if (hfRepo.empty())
        hfRepo = std::string(kDefaultHfRepo);
    bb::WavFormat wavFormat = bb::WavFormat::float32;
    std::array<bool, bb::kStemCount> stemMask;
    stemMask.fill(true);
    bool foldTo6 = false;
    bool useGlobalKitFp = true;
    bool writeMidi = true;
    bool writeJson = false;
    bool downloadOnly = false;
    bool forceDownload = false;
    bool verifyNull = false;
    bool quiet = false;
    int threads = 0;
    double bpmOverride = 0.0;

    auto requireArg = [&](int& i, std::string_view flag) -> std::string {
        if (i + 1 >= argc) {
            std::cerr << "Error: missing value for " << flag << "\n";
            std::exit(2);
        }
        return std::string(argv[++i]);
    };

    for (int i = 1; i < argc; ++i) {
        const std::string_view arg(argv[i]);
        if (arg == "-h" || arg == "--help") {
            printUsage();
            return 0;
        } else if (arg == "-V" || arg == "--version") {
            std::cout << "breakbone " << BREAKBONE_CLI_VERSION << "\n";
            return 0;
        } else if (arg == "-o" || arg == "--output") {
            outputDir = requireArg(i, arg);
        } else if (arg == "-m" || arg == "--model") {
            modelPath = requireArg(i, arg);
        } else if (arg == "--repo") {
            hfRepo = requireArg(i, arg);
        } else if (arg == "--download") {
            downloadOnly = true;
        } else if (arg == "--force") {
            forceDownload = true;
        } else if (arg == "--format") {
            const std::string fmt = requireArg(i, arg);
            if (fmt == "float32" || fmt == "f32" || fmt == "32f")
                wavFormat = bb::WavFormat::float32;
            else if (fmt == "pcm24" || fmt == "24" || fmt == "24bit")
                wavFormat = bb::WavFormat::pcm24;
            else if (fmt == "pcm16" || fmt == "16" || fmt == "16bit")
                wavFormat = bb::WavFormat::pcm16;
            else {
                std::cerr << "Error: unsupported --format '" << fmt << "' (use float32, pcm24, or pcm16)\n";
                return 2;
            }
        } else if (arg == "--stems") {
            std::string err;
            if (!parseStemMask(requireArg(i, arg), stemMask, err)) {
                std::cerr << "Error: " << err << "\n";
                return 2;
            }
        } else if (arg == "--fold-6") {
            foldTo6 = true;
        } else if (arg == "--no-kit-fp") {
            useGlobalKitFp = false;
        } else if (arg == "--no-midi") {
            writeMidi = false;
        } else if (arg == "--json") {
            writeJson = true;
        } else if (arg == "--bpm") {
            const std::string val = requireArg(i, arg);
            if (!parseStrictDouble(val, bpmOverride) || bpmOverride < 20.0 || bpmOverride > 400.0) {
                std::cerr << "Error: invalid --bpm '" << val << "' (expected number in 20..400)\n";
                return 2;
            }
        } else if (arg == "-j" || arg == "--threads") {
            const std::string val = requireArg(i, arg);
            if (!parseStrictInt(val, threads) || threads < 1) {
                std::cerr << "Error: invalid --threads '" << val << "' (expected integer >= 1)\n";
                return 2;
            }
        } else if (arg == "--verify-null") {
            verifyNull = true;
        } else if (arg == "-q" || arg == "--quiet") {
            quiet = true;
        } else if (!arg.empty() && arg[0] == '-') {
            std::cerr << "Error: unknown option '" << arg << "' (run breakbone --help)\n";
            return 2;
        } else {
            inputs.emplace_back(arg);
        }
    }

    // Resolve model path: --model > $BREAKBONE_MODEL > cache/Breakbone-v3.bbm (auto-download if absent).
    if (modelPath.empty()) {
        if (const std::string envModel = getEnvStr("BREAKBONE_MODEL"); !envModel.empty())
            modelPath = envModel;
        else
            modelPath = defaultCacheDir() / std::string(bb::kBreakboneV3Filename);
    }

    if (downloadOnly) {
        if (!forceDownload && fs::exists(modelPath) && bb::sha256FileHex(modelPath) == bb::kBreakboneV3Sha256) {
            if (!quiet)
                std::cout << "Model already cached and verified: " << modelPath.string() << "\n";
            return 0;
        }
        std::string dlErr;
        if (!downloadModelFromHf(hfRepo, bb::kBreakboneV3Filename, bb::kBreakboneV3Sha256, modelPath, quiet, dlErr)) {
            std::cerr << "Error: " << dlErr << "\n";
            return 1;
        }
        return 0;
    }

    if (inputs.empty()) {
        std::cerr << "Error: no input audio files provided (run breakbone --help)\n";
        return 2;
    }

    if (!fs::exists(modelPath)) {
        std::string dlErr;
        if (!downloadModelFromHf(hfRepo, bb::kBreakboneV3Filename, bb::kBreakboneV3Sha256, modelPath, quiet, dlErr)) {
            std::cerr << "Error: " << dlErr << "\n";
            return 1;
        }
    }

    std::shared_ptr<const bb::Weights> weights;
    try {
        const auto t0 = std::chrono::steady_clock::now();
        weights = bb::Weights::loadFromFile(modelPath);
        const double loadMs =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        if (!quiet)
            std::cerr << "Loaded " << modelPath.filename().string() << " (BBM" << weights->formatVersion() << ", "
                      << weights->stemCount() << " stems, " << std::fixed << std::setprecision(0) << loadMs << " ms)\n";
    } catch (const std::exception& ex) {
        std::cerr << "Error loading model '" << modelPath.string() << "': " << ex.what() << "\n"
                  << "Hint: if the cached file is corrupted, re-download with: breakbone --download --force\n";
        return 1;
    }

    const bool output6 = foldTo6 || (weights->stemCount() == bb::kLegacyStemCount);
    const bb::Decompiler decompiler(std::move(weights));
    const auto targetDirs = bb::planOutputDirs(inputs, outputDir);
    int failures = 0;

    for (std::size_t inputIndex = 0; inputIndex < inputs.size(); ++inputIndex) {
        const fs::path& inputPath = inputs[inputIndex];
        if (fs::is_directory(inputPath)) {
            std::cerr << "Error: input is a directory, expected audio file(s): " << inputPath.string() << "\n";
            ++failures;
            continue;
        }
        bb::AudioBuffer audio;
        std::string ioErr;
        if (!bb::loadAudioFile(inputPath, audio, ioErr)) {
            std::cerr << "Error: " << ioErr << "\n";
            ++failures;
            continue;
        }

        const fs::path& targetDir = targetDirs[inputIndex];
        std::error_code ec;
        fs::create_directories(targetDir, ec);
        if (ec) {
            std::cerr << "Error creating output directory '" << targetDir.string() << "': " << ec.message() << "\n";
            ++failures;
            continue;
        }

        if (!quiet) {
            std::cerr << "\n[" << inputPath.filename().string() << "] " << std::fixed << std::setprecision(2)
                      << audio.durationSec() << " s @ " << audio.sampleRate << " Hz ("
                      << (audio.sourceChannels == 1 ? "mono->stereo" : "stereo") << ")\n";
        }

        bb::DecompileOptions opts;
        opts.threads = threads;
        opts.useGlobalKitFp = useGlobalKitFp;
        if (!quiet) {
            opts.progress = [](std::string_view stage, int done, int total) {
                std::cerr << "\r  " << (stage == "transcribe" ? "Stage 1/2 Transcribe" : "Stage 2/2 De-Mix    ")
                          << "  " << done << "/" << total << (total == 1 ? " window " : " chunks ") << std::flush;
                if (done == total)
                    std::cerr << "\n";
            };
        }

        const auto tStart = std::chrono::steady_clock::now();
        const bb::DecompiledBreak result = decompiler.decompile(audio.left, audio.right, audio.sampleRate, opts);
        const double elapsedSec = std::chrono::duration<double>(std::chrono::steady_clock::now() - tStart).count();

        if (!result.valid()) {
            std::cerr << "Error: decompilation failed for " << inputPath.string() << "\n";
            ++failures;
            continue;
        }

        if (output6) {
            const auto stems6 = bb::foldStems8To6(result.stems);
            const std::array<bool, bb::kLegacyStemCount> mask6{
                stemMask[0], stemMask[1], stemMask[2], stemMask[3],
                stemMask[4] || stemMask[5] || stemMask[6], stemMask[7]};
            for (int s = 0; s < bb::kLegacyStemCount; ++s) {
                if (!mask6[static_cast<std::size_t>(s)])
                    continue;
                const fs::path stemPath =
                    targetDir / (std::string(bb::kLegacyStemFileSlugs[static_cast<std::size_t>(s)]) + ".wav");
                const auto& L = stems6[static_cast<std::size_t>(s * 2)];
                const auto& R = stems6[static_cast<std::size_t>(s * 2 + 1)];
                if (!bb::writeWavFile(stemPath, L, R, result.sampleRate, wavFormat, ioErr)) {
                    std::cerr << "Error: " << ioErr << "\n";
                    ++failures;
                }
            }
        } else {
            for (int s = 0; s < bb::kStemCount; ++s) {
                if (!stemMask[static_cast<std::size_t>(s)])
                    continue;
                const fs::path stemPath =
                    targetDir / (std::string(bb::kStemFileSlugs[static_cast<std::size_t>(s)]) + ".wav");
                const auto& L = result.stems[static_cast<std::size_t>(s * 2)];
                const auto& R = result.stems[static_cast<std::size_t>(s * 2 + 1)];
                if (!bb::writeWavFile(stemPath, L, R, result.sampleRate, wavFormat, ioErr)) {
                    std::cerr << "Error: " << ioErr << "\n";
                    ++failures;
                }
            }
        }

        const double midiBpm = bpmOverride > 0.0 ? bpmOverride : static_cast<double>(result.detectedBpm);
        if (writeMidi) {
            const auto midiBytes = bb::encodeDrumMidi(result.events, midiBpm, audio.durationSec());
            if (!bb::writeMidiFile(targetDir / "Groove.mid", midiBytes)) {
                std::cerr << "Error: could not write " << (targetDir / "Groove.mid").string() << "\n";
                ++failures;
            }
        }
        if (writeJson) {
            if (!writeEventsJson(targetDir / "events.json", result, midiBpm)) {
                std::cerr << "Error: could not write " << (targetDir / "events.json").string() << "\n";
                ++failures;
            }
        }

        if (!quiet) {
            const double rtFactor = elapsedSec > 1.0e-6 ? audio.durationSec() / elapsedSec : 0.0;
            std::cerr << "  Done in " << std::fixed << std::setprecision(2) << elapsedSec << " s ("
                      << std::setprecision(1) << rtFactor << "x realtime) · " << (output6 ? 6 : 8) << " stems · "
                      << result.events.size() << " hits · ~" << std::setprecision(1) << midiBpm << " BPM";
            if (verifyNull) {
                std::cerr << " · unity null " << std::setprecision(1) << bb::measureUnityNullDb(result) << " dB";
            }
            std::cerr << "\n  Output: " << targetDir.string() << "\n";
        }
    }

    return failures == 0 ? 0 : 1;
}
