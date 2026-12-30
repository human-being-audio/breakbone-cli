// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <filesystem>
#include <vector>

namespace bb {

// Chooses one output folder per input: `<input>_stems` beside each file, `outputDir` for a single input, or
// `outputDir/<name>` for a batch. Inputs that would share a folder (drums.wav and drums.flac) get `_2`, `_3`, ...
std::vector<std::filesystem::path> planOutputDirs(const std::vector<std::filesystem::path>& inputs,
                                                  const std::filesystem::path& outputDir);

} // namespace bb
