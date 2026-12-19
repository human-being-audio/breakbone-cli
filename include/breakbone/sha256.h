// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>
#include <filesystem>
#include <span>
#include <string>

namespace bb {

// Pure C++20 FIPS 180-4 SHA-256 (lowercase 64-char hex).
std::string sha256Hex(std::span<const std::uint8_t> data);

// Computes SHA-256 of a file by streaming 64 KiB blocks. Returns empty string on I/O failure.
std::string sha256FileHex(const std::filesystem::path& path);

} // namespace bb
