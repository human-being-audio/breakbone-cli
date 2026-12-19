# Breakbone CLI

> **Status: In development** — preview CLI and `v2` weights while the full Breakbone DAW plugin is in development.
>
> **Research Manuscript & Interactive Audio Demos:** [humanbeingaudio.com/research/breakbone](https://humanbeingaudio.com/research/breakbone) — AI-authored scientific monograph (sole developer **Sean Dearnaley** × Gemini Neon · Extra High Reasoning) with 48 kHz lossless CC0 stem comparisons, architecture equations, negative ablations, and compute ledger.

**Self-contained C++20 neural 6-stem drum decompiler & MIDI extractor** by [Human Being Audio](https://humanbeingaudio.com) — no Python, PyTorch, or ONNX Runtime.

Breakbone takes any stereo drum recording — vintage breaks, full-length studio drum tracks, live kit recordings, or drum stems extracted by full-mix splitters like [Meta DeFormer](https://github.com/facebookresearch/DeFormer) — and decomposes it into **6 phase-coherent stereo stems** plus **drum MIDI**, with exact **unity-null reconstruction (`< -125 dB`)**.

- **No ML runtime dependencies:** Pure C++20 inference (vendored single-header BSD `pocketfft`, Apple Accelerate BLAS on macOS, AVX2+FMA on x86-64). Builds in ~3 seconds with only CMake + a C++20 compiler.
- **Weights fetched separately from Hugging Face:** On first run, `breakbone` downloads and SHA-256 verifies [`Breakbone-v2.bbm`](https://huggingface.co/seandearnaley/breakbone) (`20.7 MB`) from Hugging Face via `curl` into `~/.cache/breakbone/` (or runs fully offline with `--model /path/to/Breakbone-v2.bbm`). WAV files are decoded natively; non-WAV inputs (`FLAC`, `AIFF`, `MP3`, `M4A`, `OGG`) optionally use `afconvert` (macOS) or `ffmpeg`.
- **Arbitrary track length:** Automatically runs parallel multi-threaded `4.0 s` overlap-add windows (`0.75 s` raised-cosine crossfade) across full 3–10+ minute drum tracks with bounded memory (**`15.4× realtime` on Apple M4 Studio `-j 8`**, ~`11.7 s` for a full 3-minute stereo 48 kHz drum track).
- **Exact unity null:** Summing all 6 output stems reproduces the original input to better than `-125 dB` (`-136 dB` at native 48 kHz), so stems drop straight into a mix with zero comb filtering.

---

## Output Stems & MIDI

| Output File | CLI Key | Contents |
|---|---|---|
| `01_Kick.wav` | `kick` | Sub & beater kick drum |
| `02_Main_Snare.wav` | `snare` | Primary backbeat / accented snare hits |
| `03_Ghost_Snare.wav` | `ghost` | Quiet snare ghost notes, shuffles & drags |
| `04_Hats.wav` | `hats` | Closed & open hi-hats |
| `05_Ride_Perc.wav` | `ride` | Rides, crashes, toms & auxiliary percussion |
| `06_Room.wav` | `room` | Diffuse room ambience / kit tail (direct attack stripped) |
| `Groove.mid` | — | General MIDI (Ch. 10, 480 PPQ) hit transcription (7 drum classes) |
| `events.json` | `--json` | Optional per-hit timestamps, drum class, MIDI note, velocity & confidence |

---

## Build

Requirements: CMake 3.20+ and a C++20 compiler (Apple Clang, GCC 11+, Clang 14+, or MSVC 2022). No internet access or package manager required — BSD-licensed `pocketfft` is vendored in `third_party/pocketfft`.

```sh
git clone https://github.com/human-being-audio/breakbone-cli.git
cd breakbone-cli
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
ctest --test-dir build --output-on-failure
```

Optional install to `/usr/local/bin/breakbone`:

```sh
cmake --install build --prefix /usr/local
```

---

## Quickstart

On first run, `breakbone` fetches and SHA-256 verifies [`Breakbone-v2.bbm`](https://huggingface.co/seandearnaley/breakbone) (`20.7 MB`) from Hugging Face into `~/.cache/breakbone/`, or you can point directly to a local file with `--model` / `$BREAKBONE_MODEL`.

```sh
# Extract all 6 stems + Groove.mid from a break or full drum track
breakbone drums.wav

# Specify output directory, 24-bit WAV, JSON hit log, and unity-null verification
breakbone full_drum_track.wav -o ./stems --format pcm24 --json --verify-null

# Extract only Kick + Main Snare + Ghost Snare using 6 threads
breakbone drums.wav --stems kick,snare,ghost -j 6

# Batch extract multiple files (model loads once)
breakbone track1.wav track2.flac track3.aiff -o ./batch_out

# Point explicitly to local weights (offline mode)
breakbone drums.wav --model /path/to/Breakbone-v2.bbm
```

Non-WAV formats (`FLAC`, `AIFF`, `MP3`, `M4A`, `OGG`) are decoded transparently via `afconvert` (macOS) or `ffmpeg` if available on `PATH`.

### CLI Options

```
-o, --output <dir>      Output directory (default: <input>_stems/ beside input)
-m, --model <path>      Path to Breakbone-v2.bbm (default: $BREAKBONE_MODEL or cache)
    --repo <owner/repo> Hugging Face repo for auto-download (default: $BREAKBONE_HF_REPO)
    --download          Download & SHA-256 verify Breakbone-v2.bbm to cache and exit
    --force             With --download, overwrite any existing cached model file
    --format <fmt>      Output WAV format: float32 (default) | pcm24 | pcm16
    --stems <list>      Subset: kick,snare,ghost,hats,ride,room (default: all)
    --no-midi           Skip writing Groove.mid
    --json              Also write events.json
    --bpm <float>       Override MIDI tempo BPM (default: auto-estimated)
-j, --threads <n>       Worker threads for multi-chunk tracks (default: auto)
    --verify-null       Measure & print unity-null reconstruction dB
-q, --quiet             Suppress progress output
```

---

## 17-Stem Full-Song Pipeline (DeFormer + Breakbone)

Breakbone is trained strictly on **drum tracks** (isolated kits, breaks, drum buses, or extracted drum stems), not full mixes containing vocals, bass, or synths.

To decompose an entire mixed song into **17 phase-coherent stems + drum MIDI**, pair [Meta DeFormer](https://github.com/facebookresearch/DeFormer) (12 instrument stems) with `breakbone`:

```sh
DEFORMER_DIR=/path/to/DeFormer ./scripts/deformer_17stem.sh /path/to/song.wav ./output_17stems
```

1. **DeFormer** splits the song into 12 instrument families (`drums`, `bass`, `vocals`, `piano`, `ac_guitar`, `e_guitar`, `wind`, `pitched_perc`, `keys`, `sitar`, `sfx`, `strings`).
2. **Breakbone** shatters DeFormer's `drums.wav` into `01_Kick`–`06_Room` + `Groove.mid` at unity null so all 17 stems stay sample-aligned.

---

## Architecture & Benchmarks (`Breakbone-v2.bbm`)

Breakbone v2 is a two-stage neural cascade (`20.72 MB` mixed fp16/int8 `.bbm` bundle, trained on 126 commercially cleared acoustic, multi-mic studio, vintage, and electronic drum kits):

1. **Stage 1 — `Breakbone-Transcribe v2`** (`8.69M` params): 5-layer Macaron Conformer operating at `2.67 ms` hop (`48 kHz`) predicting 7 drum hit classes, sub-frame onset offsets, and strike velocities.
2. **Stage 2 — `Breakbone-Refine v2`** (`6.94M` params): Compact 6-layer dual-axis Band-Split RoFormer (`24` drum subbands, `5.33 ms` temporal resolution, multi-depth Per-Band FiLM conditioned on Stage 1's 21-channel multi-scale hit roll) with mixture-consistent complex masking for exact unity null.

### Zero-Oracle Unseen-Kit Benchmarks (Median SI-SDR, dB)

| Benchmark (strictly unseen kits & drummers) | Avg 6-Stem | Kick | Main Snare | Ghost Snare | Hats | Ride / Perc | Room | Worst Null |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Unseen 10-Kit Zero-Shot Studio** | **+5.69** | +10.36 | +10.53 | +5.20 | +4.50 | +3.57 | +0.01 | `-124.6 dB` |
| **Unseen 60s/70s Vintage Breaks** | **+5.91** | +7.71 | +10.74 | +5.67 | +4.99 | +5.44 | +0.91 | `-125.0 dB` |
| **Unseen 174 BPM Neuro Breaks** | **+3.65** | +8.08 | +8.58 | +4.96 | +1.92 | -2.51 | +0.84 | `-124.4 dB` |

Stage 1 transcription on held-out real human drummers (GMD): **`0.945` F1 @ 20 ms** native tempo (`K=0.975`, `MS=0.982`, `GH=0.857`, `CH=0.962`).

---

## Looking for the Real-Time DAW Instrument?

This CLI provides offline stem & MIDI extraction. The full real-time **Breakbone** VST3 / AU / CLAP DAW instrument — with **7× stereo phase-aligned multi-outputs**, **interactive neural hit pill editing**, **STN Snare Retune**, **Ghost Rescue**, **phase-locked Sub-Kick Swap**, **HIIR-oversampled Bus Drive**, and **drag-and-drop WAV/MIDI** — is currently **in development** at [humanbeingaudio.com](https://humanbeingaudio.com).

---

## Licensing

- **CLI & Inference Source Code:** Licensed under the **Apache License 2.0** ([LICENSE](LICENSE)). Vendored `pocketfft` is BSD-3-Clause ([third_party/pocketfft/LICENSE.md](third_party/pocketfft/LICENSE.md)).
- **Pre-trained Model Weights ([`Breakbone-v2.bbm`](https://huggingface.co/seandearnaley/breakbone)):** Licensed separately under the **Human Being Audio Breakbone Non-Commercial Model License v1.0** ([LICENSE-MODEL.md](LICENSE-MODEL.md)) — free for personal and research use; commercial embedding, hosted APIs, and model distillation require a commercial license from [humanbeingaudio.com](https://humanbeingaudio.com).
