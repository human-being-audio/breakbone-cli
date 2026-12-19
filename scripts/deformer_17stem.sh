#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
#
# 17-Stem Full-Track Pipeline: Meta DeFormer (12 stems) + Breakbone CLI (6 drum sub-stems + MIDI).
#
# Prerequisites:
#   1. Install DeFormer: https://github.com/facebookresearch/DeFormer
#   2. Build breakbone-cli and ensure `breakbone` is on PATH (or set BREAKBONE_BIN)
#
# Usage:
#   ./scripts/deformer_17stem.sh /path/to/song.wav [output_dir]

set -euo pipefail

if [ "$#" -lt 1 ]; then
  echo "Usage: $0 <song.wav|flac|mp3> [output_dir]" >&2
  exit 2
fi

INPUT="$1"
BASENAME="$(basename "${INPUT%.*}")"
OUT_DIR="${2:-${BASENAME}_17stems}"
BREAKBONE_BIN="${BREAKBONE_BIN:-breakbone}"
DEFORMER_CMD="${DEFORMER_CMD:-python3 -m deformer.separate}"

mkdir -p "$OUT_DIR"

echo "==> Step 1/2: Running DeFormer (12 instrument stems)..."
$DEFORMER_CMD "$INPUT" --out "$OUT_DIR/deformer"

DRUMS_WAV="$(find "$OUT_DIR/deformer" -maxdepth 3 -iname '*drums*.wav' | head -n 1)"
if [ -z "$DRUMS_WAV" ] || [ ! -f "$DRUMS_WAV" ]; then
  echo "Error: could not locate DeFormer drums stem under $OUT_DIR/deformer" >&2
  exit 1
fi

echo "==> Step 2/2: Running Breakbone on $DRUMS_WAV (6 phase-locked drum stems + MIDI)..."
"$BREAKBONE_BIN" "$DRUMS_WAV" -o "$OUT_DIR/drums_6stem" --json --verify-null

echo ""
echo "Done! 17 phase-coherent stems + drum MIDI written to:"
echo "  Melodic/Bus stems (11 + full drums): $OUT_DIR/deformer/"
echo "  Surgical drum stems (6 + Groove.mid): $OUT_DIR/drums_6stem/"
