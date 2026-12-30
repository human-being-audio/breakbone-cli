// SPDX-License-Identifier: Apache-2.0
#include "breakbone/output_paths.h"

#include <set>
#include <string>

namespace bb {

namespace {

// Paths that name the same folder compare equal, including on case-insensitive filesystems (macOS, Windows).
std::filesystem::path::string_type folderKey(const std::filesystem::path& dir) {
    auto key = std::filesystem::absolute(dir).lexically_normal().native();
    for (auto& ch : key) {
        if (ch >= 'A' && ch <= 'Z')
            ch = static_cast<std::filesystem::path::value_type>(ch - 'A' + 'a');
    }
    return key;
}

} // namespace

std::vector<std::filesystem::path> planOutputDirs(const std::vector<std::filesystem::path>& inputs,
                                                  const std::filesystem::path& outputDir) {
    std::vector<std::filesystem::path> dirs;
    std::set<std::filesystem::path::string_type> used;
    for (const auto& input : inputs) {
        std::filesystem::path base = outputDir;
        if (outputDir.empty()) {
            base = input.parent_path() / input.stem();
            base += "_stems";
        } else if (inputs.size() > 1) {
            base = outputDir / input.stem();
        }

        std::filesystem::path dir = base;
        for (int n = 2; !used.insert(folderKey(dir)).second; ++n) {
            dir = base;
            dir += "_" + std::to_string(n);
        }
        dirs.push_back(dir);
    }
    return dirs;
}

} // namespace bb
