#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""End-to-end smoke test for a built `breakbone` binary (Python stdlib only).

Synthesises a short drum loop, runs a real 8-stem separation, then sums the
stem files that were written and checks that they null against the input.

Usage: smoke_test.py /path/to/breakbone
"""

import array
import json
import math
import random
import subprocess
import sys
import tempfile
import wave
from pathlib import Path

RATE = 48_000
SECONDS = 6  # Longer than one 4 s window, so overlap-add is exercised too.
MAX_NULL_DB = -100.0  # Eight stems of 24-bit rounding sit well below this.
STEMS = [
    "01_Kick", "02_Main_Snare", "03_Ghost_Snare", "04_Hats",
    "05_Ride_Crash", "06_Toms", "07_Clap_Perc", "08_Room",
]


def synth_loop() -> list[int]:
    rng = random.Random(7)
    mix = [0.0] * (RATE * SECONDS)

    def add(start: float, length: float, voice) -> None:
        first = int(start * RATE)
        for i in range(min(int(length * RATE), len(mix) - first)):
            mix[first + i] += voice(i / RATE)

    for step in range(SECONDS * 4):
        at = step * 0.25
        add(at, 0.05, lambda t: 0.12 * rng.uniform(-1, 1) * math.exp(-t * 90))
        if step % 4 == 0:
            add(at, 0.3, lambda t: 0.6 * math.sin(2 * math.pi * (50 * t + 4 * (1 - math.exp(-t * 30)))) * math.exp(-t * 14))
        if step % 4 == 2:
            add(at, 0.2, lambda t: (0.3 * rng.uniform(-1, 1) + 0.2 * math.sin(2 * math.pi * 190 * t)) * math.exp(-t * 22))
    return [round(max(-1.0, min(1.0, v)) * 32767) for v in mix]


def write_input(path: Path, mono: list[int]) -> None:
    frames = array.array("h", (v for v in mono for _ in range(2)))
    if sys.byteorder == "big":
        frames.byteswap()
    with wave.open(str(path), "wb") as f:
        f.setnchannels(2)
        f.setsampwidth(2)
        f.setframerate(RATE)
        f.writeframes(frames.tobytes())


def read_pcm24(path: Path) -> list[float]:
    with wave.open(str(path), "rb") as f:
        assert (f.getsampwidth(), f.getnchannels(), f.getframerate()) == (3, 2, RATE), path
        raw = f.readframes(f.getnframes())
    return [int.from_bytes(raw[i:i + 3], "little", signed=True) / 8388608 for i in range(0, len(raw), 3)]


def main() -> int:
    binary = Path(sys.argv[1]).resolve()
    with tempfile.TemporaryDirectory() as tmp:
        source, out = Path(tmp) / "loop.wav", Path(tmp) / "stems"
        mono = synth_loop()
        write_input(source, mono)
        subprocess.run(
            [str(binary), str(source), "-o", str(out), "--format", "pcm24", "--json", "--verify-null"],
            check=True,
        )

        total = [0.0] * (len(mono) * 2)
        for name in STEMS:
            stem = read_pcm24(out / f"{name}.wav")
            assert len(stem) == len(total), f"{name}: {len(stem)} samples, expected {len(total)}"
            total = [a + b for a, b in zip(total, stem)]

        signal = sum((v / 32768) ** 2 for v in mono) * 2
        error = sum((total[i] - mono[i // 2] / 32768) ** 2 for i in range(len(total)))
        null_db = 10 * math.log10(max(error, 1e-30) / signal)
        hits = len(json.loads((out / "events.json").read_text(encoding="utf-8"))["events"])
        midi_ok = (out / "Groove.mid").read_bytes()[:4] == b"MThd"

    print(f"stem files null: {null_db:.1f} dB, hits: {hits}, MIDI header ok: {midi_ok}")
    if null_db > MAX_NULL_DB or hits == 0 or not midi_ok:
        print("smoke test FAILED", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
