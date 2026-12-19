// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "breakbone/decompiler.h"

#include <cstdint>
#include <filesystem>
#include <span>
#include <vector>

namespace bb {

// Encodes detected drum events as a Type-0 General MIDI file (channel 10, 480 PPQ).
std::vector<std::uint8_t> encodeDrumMidi(std::span<const Event> events, double bpm, double durationSec = 0.0);

// Writes a Standard MIDI File to disk.
bool writeMidiFile(const std::filesystem::path& path, std::span<const std::uint8_t> midiBytes);

} // namespace bb
