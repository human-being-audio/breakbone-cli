<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/breakbone-logotype-on-dark.svg">
  <img src="docs/assets/breakbone-logotype-on-light.svg" alt="Breakbone" width="420">
</picture>

### Turn any drum recording into 8 stems and MIDI, from the command line

[![CI](https://github.com/human-being-audio/breakbone-cli/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/human-being-audio/breakbone-cli/actions/workflows/ci.yml)
[![Latest release](https://img.shields.io/github/v/release/human-being-audio/breakbone-cli?label=release&color=ed8152)](https://github.com/human-being-audio/breakbone-cli/releases/latest)
[![Code: Apache 2.0](https://img.shields.io/badge/code-Apache_2.0-5fc79a)](LICENSE)
[![Your stems: commercial use OK](https://img.shields.io/badge/your_stems-commercial_use_OK-8296d6)](#license)

**[Try it in your browser](https://huggingface.co/spaces/seandearnaley/breakbone)** · [Install](#install) · [Quickstart](#quickstart) · [Full songs](#split-a-full-song-into-19-stems) · [Benchmarks](#architecture-and-benchmarks) · [Research and audio demos](https://humanbeingaudio.com/research/breakbone)

<img src="docs/assets/stems.svg" alt="A drum recording separated into kick, snare, ghost snare, hats, ride and crash, toms, clap and percussion, and room stems" width="100%">

</div>

Breakbone takes breaks, loops, live kits and full drum tracks and separates them into **8 stereo stems** plus a **9-class General MIDI groove**. Add the stems back together and you get your original recording, with a residual around `-125 dB`.

**[Try the browser demo](https://huggingface.co/spaces/seandearnaley/breakbone)** with your own drums. There is nothing to install, and your audio stays on your computer.

- **One small binary.** Pure C++20, with no Python, PyTorch or ONNX Runtime to install.
- **Runs on your machine.** The 24 MB model downloads once and is checksum-verified. After that everything works offline.
- **Any length.** Long tracks are processed in overlapping windows, with a kit fingerprint that keeps the separation consistent from start to finish.

> [!NOTE]
> Breakbone CLI is a preview (`v0.2.4`) while the [Breakbone DAW plugin](#the-breakbone-plugin) is in development.

## Install

**macOS and Linux**

```sh
curl -fsSL https://raw.githubusercontent.com/human-being-audio/breakbone-cli/main/scripts/install.sh | sh
```

**Windows** (PowerShell)

```powershell
irm https://raw.githubusercontent.com/human-being-audio/breakbone-cli/main/scripts/install.ps1 | iex
```

Or download an archive and put `breakbone` somewhere on your `PATH`:

| Platform | Download | Requires |
|---|---|---|
| macOS, Apple silicon and Intel | [`breakbone-macos-universal.tar.gz`](https://github.com/human-being-audio/breakbone-cli/releases/latest/download/breakbone-macos-universal.tar.gz) | macOS 13.3 or later |
| Windows x64 | [`breakbone-windows-x64.zip`](https://github.com/human-being-audio/breakbone-cli/releases/latest/download/breakbone-windows-x64.zip) | CPU with AVX2 |
| Linux x64 | [`breakbone-linux-x64.tar.gz`](https://github.com/human-being-audio/breakbone-cli/releases/latest/download/breakbone-linux-x64.tar.gz) | glibc 2.35 or later, CPU with AVX2 |
| Linux arm64 | [`breakbone-linux-arm64.tar.gz`](https://github.com/human-being-audio/breakbone-cli/releases/latest/download/breakbone-linux-arm64.tar.gz) | glibc 2.35 or later |

<details>
<summary><b>macOS or Windows blocks the downloaded file</b></summary>

<br>

The binaries are not yet signed with an Apple or Microsoft certificate, so a copy downloaded through a browser triggers a warning. The install scripts above avoid it. For a manual download on macOS, clear the flag with:

```sh
xattr -d com.apple.quarantine breakbone
```

On Windows, choose **More info**, then **Run anyway**. Every release includes `SHA256SUMS`, and you can confirm that a file was built by this repository with `gh attestation verify <file> --repo human-being-audio/breakbone-cli`.

</details>

### Build from source

You need CMake 3.20 or later and a C++20 compiler (Apple Clang, GCC 11+, Clang 14+ or MSVC 2022). There are no other dependencies.

```sh
git clone https://github.com/human-being-audio/breakbone-cli.git
cd breakbone-cli
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release --parallel
ctest --test-dir build -C Release --output-on-failure
```

To install it to `/usr/local/bin`:

```sh
sudo cmake --install build --prefix /usr/local
```

## Quickstart

```sh
breakbone drums.wav
```

The stems and `Groove.mid` land in `drums_stems/` beside your file. The first run downloads the [model](https://huggingface.co/seandearnaley/breakbone) to `~/.cache/breakbone/`.

```sh
# Choose the folder, write 24-bit WAV, log every hit, and measure the reconstruction
breakbone full_drum_track.wav -o ./stems --format pcm24 --json --verify-null

# Only the stems you need
breakbone drums.wav --stems kick,snare,toms,clap

# Six stems: ride, crash, toms, claps and percussion combined
breakbone drums.wav --fold-6

# Several files at once, each in its own folder
breakbone track1.wav track2.flac track3.aiff -o ./batch_out

# Fully offline, with your own copy of the model
breakbone drums.wav --model /path/to/Breakbone-v3.bbm
```

WAV is read natively. FLAC, AIFF, MP3, M4A and OGG are decoded with `afconvert` on macOS or `ffmpeg` elsewhere.

### What you get

| File | `--stems` key | Contents |
|---|---|---|
| `01_Kick.wav` | `kick` | Sub and beater |
| `02_Main_Snare.wav` | `snare` | Backbeats and accents |
| `03_Ghost_Snare.wav` | `ghost` | Ghost notes, shuffles and drags |
| `04_Hats.wav` | `hats` | Closed and open hi-hats |
| `05_Ride_Crash.wav` | `ride` | Rides, crashes, splashes and chinas |
| `06_Toms.wav` | `toms` | High, mid and floor toms |
| `07_Clap_Perc.wav` | `clap` | Claps, rimshots, sidesticks, tambourines and shakers |
| `08_Room.wav` | `room` | Room ambience and kit tail |
| `Groove.mid` | | General MIDI drums on channel 10, 480 PPQ |
| `events.json` | `--json` | Time, class, velocity and confidence for every hit |

`Groove.mid` keeps the feel of the performance. Every hit lands where it was played, with its own velocity, and nothing is quantized. The file's tempo is worked out from the hits, or from the length when you give it a loop cut to whole bars. If you already know the tempo, pass it with `--bpm`, because an estimate can come out at half or double speed. Start the file on a downbeat if you want the hits to line up with the bars in your DAW.

<details>
<summary><b>All options</b></summary>

<br>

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

</details>

## Split a full song into 19 stems

Breakbone is trained on drums alone, so a full mix needs its drums extracted first. The included script does both steps with [Meta DeFormer](https://github.com/facebookresearch/DeFormer):

```mermaid
flowchart LR
    song([Full song]) --> deformer[DeFormer]
    deformer --> other[11 instrument stems]
    deformer --> drums[drums.wav]
    drums --> breakbone[Breakbone]
    breakbone --> stems[8 drum stems]
    breakbone --> midi[Groove.mid]
```

**1. Set up DeFormer** (once). Install [pixi](https://pixi.sh), then:

```sh
git clone https://github.com/facebookresearch/DeFormer.git
cd DeFormer
pixi install
mkdir -p checkpoints
curl -L -o checkpoints/deformer_m.pt https://huggingface.co/facebook/DeFormer/resolve/main/deformer_m.pt
```

**2. Run the pipeline** (macOS or Linux) from your `breakbone-cli` checkout, with `breakbone` on your `PATH`:

```sh
DEFORMER_DIR=/path/to/DeFormer ./scripts/deformer_19stem.sh /path/to/song.wav ./output_19stems
```

The 11 instrument stems and the full drum mix go to `output_19stems/deformer/<song>/`, and the 8 drum stems and MIDI go to `output_19stems/drums_8stem/`.

> [!TIP]
> DeFormer is built for NVIDIA GPUs. Without one it runs on the CPU, where a full song can take hours. Its smaller model is faster: download `deformer_s.pt` the same way and add `DEFORMER_CKPT=checkpoints/deformer_s.pt` to the command.
>
> DeFormer's code and weights are licensed CC BY-NC 4.0.

## Architecture and benchmarks

<details>
<summary><b>How the model works</b></summary>

<br>

Breakbone is a two-stage clean-room neural cascade (`23.83 MB` `BBM2` mixed fp16/int8 bundle, `19.77M` params total, trained on **313 strictly kit-disjoint, 100% commercially cleared `CC0 1.0` / `CC BY 4.0` / HBA kits**, including 1,016 DrumGizmo hits recorded with 13 to 16 microphone channels):

1. **Stage 1 — `Breakbone-Transcribe`** (`10.21M` params): 6-layer Macaron Conformer operating at `2.67 ms` hop (`48 kHz`) predicting 9 drum hit classes (+ `any_snare`), sub-frame onset offsets, and strike velocities (`0.9418` F1 @ 20 ms on held-out real human GMD drummers, `1.41 ms` median timing error; `0.46 ms` on R3 studio).
2. **Stage 2 — `Breakbone-Refine`** (`9.56M` params): Clean-room **8-Stem U-Net Bottleneck De-Mix Band-Split RoFormer + `FIS-RoPE`** (`28` drum-tuned subbands, `5.33 ms` full temporal resolution across 4 shared encoder layers [`D=256`] + gated U-Net skip fusion, 2 joint `S=8` cross-stem Time → Macro-Band → Stem De-Mix layers [`D=128`, 14 paired macro-bands, 2× temporal stride] with Frequency-Indexed Stereo RoPE, optional `8×128` Global Kit Fingerprint FiLM, and exact mixture-consistent complex masking).

</details>

<details>
<summary><b>Results on unseen kits</b> (median SI-SDR)</summary>

<br>

| Benchmark (strictly unseen kits & drummers) | Avg SI-SDR | Per-Stem Highlights | Worst Null | Silent Leak |
|---|---:|---|---:|---:|
| **R1: Unseen Clean** (6-stem folded) | **`+5.67 dB`** | `MS +11.8`, `K +8.5`, `H +7.2`, `GH +6.0`, `RT +5.9` | `-125.2 dB` | `-33.5 dB` |
| **R2: Unseen 174 BPM Neuro** (6-stem folded) | **`+6.75 dB`** | `K +10.9`, `MS +10.8`, `GH +7.1`, `RT +4.4`, `H +4.3` | `-124.5 dB` | `-38.9 dB` |
| **R3: Unseen 10-Kit Zero-Shot Studio** (6-stem folded) | **`+8.81 dB`** | `MS +13.1`, `K +12.7`, `RT +11.5`, `GH +7.9`, `H +6.7`, `Rm +0.9` | `-124.6 dB` | `-41.2 dB` |
| **R4: Unseen 60s/70s Vintage** (6-stem folded) | **`+6.38 dB`** | `MS +10.9`, `K +7.9`, `GH +7.0`, `H +6.0`, `RT +5.1`, `Rm +1.4` | `-124.9 dB` | `-25.0 dB` |
| **R6: Native 8-Stem Studio + Vintage** (`Avg8`) | **`+5.70 dB`** | `K +10.5`, `MS +9.4`, `RC +9.3`, `GH +5.5`, `T +5.4`, `CP +3.3`, `H +2.1`, `Rm +0.1` | `-125.6 dB` | **`-47.9 dB`** |
| **R5: 32 s Multi-Section Long-Form OLA** (`Avg8`) | **`+3.70 dB`** | `K +10.3`, `T +6.4`, `MS +5.0`, `CP +3.2`, `H +2.5`, `RC +2.4` (`breakdown +1.79`) | `-125.9 dB` | — |

</details>

The [research manuscript](https://humanbeingaudio.com/research/breakbone) covers the full method, ablations and 48 kHz audio comparisons. It is AI-authored: sole developer Sean Dearnaley with Gemini Neon.

## The Breakbone plugin

A real-time VST3, AU and CLAP instrument is in development. It adds a separate output for each stem, editable hits, snare and tom retuning, sub-kick replacement, bus drive, and drag-and-drop WAV and MIDI. Follow it at [humanbeingaudio.com](https://humanbeingaudio.com).

## Contributing

Bug reports and pull requests are welcome. For a separation problem, [open an issue](https://github.com/human-being-audio/breakbone-cli/issues) with the command you ran, your platform and, if you can share it, a short clip.

## Training data credits

Breakbone was trained on open recordings that other people made and shared. These need attribution under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/):

- **[Groove MIDI Dataset](https://magenta.withgoogle.com/datasets/groove) v1.0.0**, Google LLC. Created by Jon Gillick, Adam Roberts, Jesse Engel, Douglas Eck and David Bamman ([*Learning to Groove with Inverse Sequence Transformations*](https://arxiv.org/abs/1905.06118), ICML 2019). Drumming by Dillon Vado, Jonathan Fishman, Michaelle Goerlitz, Nick Woodbury and Randy Schwartz, with Jon Gillick, Mikey Steczo, Sam Berman and Sam Hancock.
- **[MuldjordKit](https://drumgizmo.org/wiki/doku.php?id=kits:muldjordkit) 3.0**, Lars Muldjord and DrumGizmo.
- **[DRSKit](https://drumgizmo.org/wiki/doku.php?id=kits:drskit) 2.1**, the DrumGizmo team and Jes Eiler of DRSDrums.
- **[The Aasimonster](https://drumgizmo.org/wiki/doku.php?id=kits:the_aasimonster) 2.1**, the DrumGizmo team and DIE, converted to the 2.0 format by Chaot4.
- **[CrocellKit](https://drumgizmo.org/wiki/doku.php?id=kits:crocellkit) 1.1**, the DrumGizmo team, Crocell and Jacob Olsen of JBOSound.

Drum samples provided by DrumGizmo.org. For training, the recordings were cut, resampled to 48 kHz, mixed and processed with effects, and the MIDI was mapped to 9 drum classes. None of these creators endorse Breakbone.

Every other outside source is CC0, and 83 kits came from Human Being Audio's own synths. [CREDITS.md](CREDITS.md) lists them all.

## License

**You can use the stems and MIDI you make in anything, including music you sell.** No royalty or credit is needed. You still need the rights to the recording you started from.

- **Code:** [Apache License 2.0](LICENSE). The vendored `pocketfft` is [BSD-3-Clause](third_party/pocketfft/LICENSE.md).
- **Model weights:** [Breakbone Model License](LICENSE-MODEL.md). Free to run for music production, personal use and research. Putting the model in a commercial product, offering it as a paid or hosted separation service, or training a competing model needs a license from [Human Being Audio](https://humanbeingaudio.com).
