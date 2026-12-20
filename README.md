# Breakbone CLI

> **Status: In development** — preview CLI (`v0.2.0`) and 8-stem De-Mix weights while the full Breakbone DAW plugin is in development.
>
> **Research Manuscript & Interactive Audio Demos:** [humanbeingaudio.com/research/breakbone](https://humanbeingaudio.com/research/breakbone) — AI-authored scientific monograph (sole developer **Sean Dearnaley** × Gemini Neon · Extra High Reasoning) with 48 kHz lossless CC0 8-stem comparisons, architecture equations, controlled ablations, and compute ledger.

**Self-contained C++20 neural 8-stem De-Mix drum decompiler & 9-class MIDI extractor** by [Human Being Audio](https://humanbeingaudio.com) — no Python, PyTorch, or ONNX Runtime.

Breakbone takes any stereo drum recording — vintage breaks, 174 BPM neurofunk loops, full-length studio drum tracks, live kit recordings, or drum stems extracted by full-mix splitters like [Meta DeFormer](https://github.com/facebookresearch/DeFormer) — and decomposes it into **8 phase-coherent stereo stems** plus **9-class drum MIDI**, with exact **unity-null reconstruction (`< -125 dB`, `-138 dB` at native 48 kHz)**.

- **No ML runtime dependencies:** Pure C++20 inference (vendored single-header BSD `pocketfft`, Apple Accelerate BLAS on macOS, AVX2+FMA on x86-64). Builds in ~3 seconds with only CMake + a C++20 compiler.
- **Weights fetched separately from Hugging Face:** On first run, `breakbone` downloads and SHA-256 verifies [`Breakbone-v3.bbm`](https://huggingface.co/seandearnaley/breakbone) (`23.83 MB`, `BBM2` mixed fp16/int8) from Hugging Face via `curl` into `~/.cache/breakbone/` (or runs fully offline with `--model /path/to/Breakbone-v3.bbm`). WAV files are decoded natively; non-WAV inputs (`FLAC`, `AIFF`, `MP3`, `M4A`, `OGG`) optionally use `afconvert` (macOS) or `ffmpeg`.
- **Arbitrary track length + Global Kit Fingerprint:** Automatically runs Pass-1 track-level Global Kit Fingerprint pooling plus parallel multi-threaded `4.0 s` overlap-add windows (`0.75 s` raised-cosine crossfade) across full 3–10+ minute drum tracks with bounded memory (**`7.4× realtime` on Apple M4 Studio `-j 8`**, ~`7.5 s` for a 55 s stereo 48 kHz drum track; `1.16 s` for a 4.0 s break).
- **Exact unity null + optional 6-stem fold:** Summing all 8 output stems reproduces the original input to `-138 dB` at native 48 kHz (`< -125 dB` across arbitrary sample rates). Pass `--fold-6` to combine `Ride / Crash + Toms + Clap / Perc` additively into a compact 6-stem layout (`05_Ride_Perc.wav`) with identical unity null.

---

## Output Stems & MIDI

| Output File | CLI Key | Contents |
|---|---|---|
| `01_Kick.wav` | `kick` | Sub & beater kick drum |
| `02_Main_Snare.wav` | `snare` | Primary backbeat / accented snare hits |
| `03_Ghost_Snare.wav` | `ghost` | Quiet snare ghost notes, shuffles & drags |
| `04_Hats.wav` | `hats` | Closed & open hi-hats (separated from tambourines/rides) |
| `05_Ride_Crash.wav` | `ride` | Rides, crashes, splashes & china cymbals |
| `06_Toms.wav` | `toms` | High, mid & floor toms (pitched shell drums) |
| `07_Clap_Perc.wav` | `clap` | Claps, rimshots, sidesticks, tambourines & shakers |
| `08_Room.wav` | `room` | Diffuse room ambience / kit tail (direct attack stripped) |
| `Groove.mid` | — | General MIDI (Ch. 10, 480 PPQ) 9-class hit transcription (`36, 38, 40, 39, 42, 46, 51, 45, 54`) |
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

On first run, `breakbone` fetches and SHA-256 verifies [`Breakbone-v3.bbm`](https://huggingface.co/seandearnaley/breakbone) (`23.83 MB`) from Hugging Face into `~/.cache/breakbone/`, or you can point directly to a local file with `--model` / `$BREAKBONE_MODEL`.

```sh
# Extract all 8 stems + Groove.mid from a break or full drum track
breakbone drums.wav

# Specify output directory, 24-bit WAV, JSON hit log, and unity-null verification
breakbone full_drum_track.wav -o ./stems --format pcm24 --json --verify-null

# Extract only Kick + Main Snare + Toms + Clap/Perc using 6 threads
breakbone drums.wav --stems kick,snare,toms,clap -j 6

# Fold additively into compact 6-stem layout (05_Ride_Perc.wav)
breakbone drums.wav --fold-6

# Batch extract multiple files (model loads once)
breakbone track1.wav track2.flac track3.aiff -o ./batch_out

# Point explicitly to local weights (offline mode)
breakbone drums.wav --model /path/to/Breakbone-v3.bbm
```

Non-WAV formats (`FLAC`, `AIFF`, `MP3`, `M4A`, `OGG`) are decoded transparently via `afconvert` (macOS) or `ffmpeg` if available on `PATH`.

### CLI Options

```
-o, --output <dir>      Output directory (default: <input>_stems/ beside input)
-m, --model <path>      Path to local Breakbone-v3.bbm weights
    --repo <owner/repo> Hugging Face repo for auto-download (default: $BREAKBONE_HF_REPO)
    --download          Download & SHA-256 verify Breakbone-v3.bbm to cache and exit
    --force             With --download, overwrite any existing cached model file
    --format <fmt>      Output WAV format: float32 (default) | pcm24 | pcm16
    --stems <list>      Subset: kick,snare,ghost,hats,ride,toms,clap,room,all
    --fold-6            Fold 8 stems additively into compact 6-stem layout (05_Ride_Perc)
    --no-kit-fp         Disable Pass-1 Global Kit Fingerprint pooling on >5.5 s tracks
    --no-midi           Skip writing Groove.mid
    --json              Also write events.json
    --bpm <float>       Override MIDI tempo BPM (default: auto-estimated)
-j, --threads <n>       Worker threads for multi-chunk tracks (default: auto)
    --verify-null       Measure & print unity-null reconstruction dB
-q, --quiet             Suppress progress output
```

---

## 19-Stem Full-Song Pipeline (DeFormer + Breakbone)

Breakbone is trained strictly on **drum tracks** (isolated kits, breaks, drum buses, or extracted drum stems — including synthetic upstream full-mix splitter cascade artifacts), not full mixes containing vocals, bass, or synths.

To decompose an entire mixed song into **19 phase-coherent stems + 9-class drum MIDI**, pair [Meta DeFormer](https://github.com/facebookresearch/DeFormer) (12 instrument stems) with `breakbone`:

```sh
DEFORMER_DIR=/path/to/DeFormer ./scripts/deformer_19stem.sh /path/to/song.wav ./output_19stems
```

1. **DeFormer** splits the song into 12 instrument families (`drums`, `bass`, `vocals`, `piano`, `ac_guitar`, `e_guitar`, `wind`, `pitched_perc`, `keys`, `sitar`, `sfx`, `strings`).
2. **Breakbone** shatters DeFormer's `drums.wav` into `01_Kick`–`08_Room` + `Groove.mid` at `-138 dB` unity null so all 19 stems stay sample-aligned.

---

## Architecture & Benchmarks (`Breakbone-v3.bbm`)

Breakbone is a two-stage clean-room neural cascade (`23.83 MB` `BBM2` mixed fp16/int8 bundle, `19.77M` params total, trained on **313 strictly kit-disjoint, 100% commercially cleared `CC0 1.0` / `CC BY 4.0` / HBA kits**, including 1,016 native 16-channel multi-mic DrumGizmo room-mic hits):

1. **Stage 1 — `Breakbone-Transcribe`** (`10.21M` params): 6-layer Macaron Conformer operating at `2.67 ms` hop (`48 kHz`) predicting 9 drum hit classes (+ `any_snare`), sub-frame onset offsets, and strike velocities (`0.9418` F1 @ 20 ms on held-out real human GMD drummers, `1.41 ms` median timing error; `0.46 ms` on R3 studio).
2. **Stage 2 — `Breakbone-Refine`** (`9.56M` params): Clean-room **8-Stem U-Net Bottleneck De-Mix Band-Split RoFormer + `FIS-RoPE`** (`24` drum-tuned subbands, `5.33 ms` full temporal resolution across 4 shared layers + skip fusion, `S=8` cross-stem Time → Frequency → Stem attention with Frequency-Indexed Stereo RoPE, optional `8×128` Global Kit Fingerprint FiLM, and exact mixture-consistent complex masking).

### Zero-Oracle Unseen-Kit Benchmarks (Median SI-SDR, dB)

| Benchmark (strictly unseen kits & drummers) | Avg SI-SDR | Per-Stem Highlights | Worst Null | Silent Leak |
|---|---:|---|---:|---:|
| **R1: Unseen Clean** (6-stem folded) | **`+5.67 dB`** | `MS +11.8`, `K +8.5`, `H +7.2`, `GH +6.0`, `RT +5.9` | `-125.2 dB` | `-33.5 dB` |
| **R2: Unseen 174 BPM Neuro** (6-stem folded) | **`+6.75 dB`** | `K +10.9`, `MS +10.8`, `GH +7.1`, `RT +4.4`, `H +4.3` | `-124.5 dB` | `-38.9 dB` |
| **R3: Unseen 10-Kit Zero-Shot Studio** (6-stem folded) | **`+8.81 dB`** | `MS +13.1`, `K +12.7`, `RT +11.5`, `GH +7.9`, `H +6.7`, `Rm +0.9` | `-124.6 dB` | `-41.2 dB` |
| **R4: Unseen 60s/70s Vintage** (6-stem folded) | **`+6.38 dB`** | `MS +10.9`, `K +7.9`, `GH +7.0`, `H +6.0`, `RT +5.1`, `Rm +1.4` | `-124.9 dB` | `-25.0 dB` |
| **R6: Native 8-Stem Studio + Vintage** (`Avg8`) | **`+5.70 dB`** | `K +10.5`, `MS +9.4`, `RC +9.3`, `GH +5.5`, `T +5.4`, `CP +3.3`, `H +2.1`, `Rm +0.1` | `-125.6 dB` | **`-47.9 dB`** |
| **R5: 32 s Multi-Section Long-Form OLA** (`Avg8`) | **`+3.70 dB`** | `K +10.3`, `T +6.4`, `MS +5.0`, `CP +3.2`, `H +2.5`, `RC +2.4` (`breakdown +1.79`) | `-125.9 dB` | — |

---

## Looking for the Real-Time DAW Instrument?

This CLI provides offline stem & MIDI extraction. The full real-time **Breakbone** VST3 / AU / CLAP DAW instrument — with **9× stereo phase-aligned multi-outputs (`Main` + 8 stems)**, **interactive 9-class neural hit pill editing**, **STN Snare & Toms Retune**, **Ghost Rescue**, **Clap Snap**, **phase-locked Sub-Kick Swap**, **HIIR-oversampled Bus Drive**, and **drag-and-drop WAV/MIDI** — is currently **in development** at [humanbeingaudio.com](https://humanbeingaudio.com).

---

## Licensing

- **CLI & Inference Source Code:** Licensed under the **Apache License 2.0** ([LICENSE](LICENSE)). Vendored `pocketfft` is BSD-3-Clause ([third_party/pocketfft/LICENSE.md](third_party/pocketfft/LICENSE.md)).
- **Pre-trained Model Weights ([`Breakbone-v3.bbm`](https://huggingface.co/seandearnaley/breakbone)):** Licensed separately under the **Human Being Audio Breakbone Non-Commercial Model License v1.0** ([LICENSE-MODEL.md](LICENSE-MODEL.md)) — free for personal and research use; commercial embedding, hosted APIs, and model distillation require a commercial license from [humanbeingaudio.com](https://humanbeingaudio.com).
