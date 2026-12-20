// SPDX-License-Identifier: Apache-2.0
#include "weights.h"

#include <bit>
#include <cmath>
#include <cstring>
#include <fstream>
#include <stdexcept>

namespace bb {
namespace {

float fp16ToFp32(std::uint16_t h) noexcept {
    const std::uint32_t sign = static_cast<std::uint32_t>(h & 0x8000u) << 16;
    const std::uint32_t exp = (h >> 10) & 0x1Fu;
    const std::uint32_t mant = h & 0x03FFu;
    std::uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            // Subnormal IEEE 754 binary16.
            std::uint32_t m = mant;
            std::uint32_t e = 127 - 14;
            while ((m & 0x0400u) == 0) {
                m <<= 1;
                --e;
            }
            m &= 0x03FFu;
            bits = sign | (e << 23) | (m << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
    }
    return std::bit_cast<float>(bits);
}

template <typename T> T readPod(std::span<const std::uint8_t>& cur) {
    if (cur.size() < sizeof(T))
        throw std::invalid_argument("Truncated Breakbone weight file");
    T val{};
    std::memcpy(&val, cur.data(), sizeof(T));
    cur = cur.subspan(sizeof(T));
    return val;
}

} // namespace

const Tensor& Weights::Storage::require(std::string_view name,
                                        std::initializer_list<std::uint32_t> expectedShape) const {
    const auto it = tensors.find(std::string(name));
    if (it == tensors.end())
        throw std::invalid_argument("Missing Breakbone tensor: " + std::string(name));
    const auto& t = it->second;
    if (t.ndim != expectedShape.size())
        throw std::invalid_argument("Wrong ndim for Breakbone tensor: " + std::string(name));
    std::size_t idx = 0;
    for (const std::uint32_t dim : expectedShape) {
        if (t.shape[idx++] != dim)
            throw std::invalid_argument("Wrong shape for Breakbone tensor: " + std::string(name));
    }
    return t;
}

Weights::Weights(std::unique_ptr<Storage> s) : storage_(std::move(s)) {}
Weights::~Weights() = default;
Weights::Weights(Weights&&) noexcept = default;
Weights& Weights::operator=(Weights&&) noexcept = default;

std::uint32_t Weights::formatVersion() const noexcept { return storage_->formatVersion; }
std::uint32_t Weights::archId() const noexcept { return storage_->archId; }
int Weights::stemCount() const noexcept { return storage_->stemCount; }
int Weights::transcribeClassCount() const noexcept { return storage_->transcribeClasses; }
bool Weights::hasGlobalKitFp() const noexcept { return storage_->useKitFp; }
const std::vector<float>& Weights::thresholds() const noexcept { return storage_->thresholds; }

std::shared_ptr<const Weights> Weights::loadFromBytes(std::span<const std::uint8_t> bytes) {
    static_assert(std::endian::native == std::endian::little);
    auto cur = bytes;
    if (cur.size() < 12)
        throw std::invalid_argument("Truncated Breakbone weight header");

    auto storage = std::make_unique<Storage>();
    std::uint32_t count = 0;

    if (std::memcmp(cur.data(), "BBM2", 4) == 0) {
        cur = cur.subspan(4);
        const auto version = readPod<std::uint32_t>(cur);
        const auto archId = readPod<std::uint32_t>(cur);
        const auto stemCount = readPod<std::uint32_t>(cur);
        const auto classCount = readPod<std::uint32_t>(cur);
        const auto flags = readPod<std::uint32_t>(cur);
        count = readPod<std::uint32_t>(cur);
        if (version != 2 || (archId != 1 && archId != 2) || (stemCount != 6 && stemCount != 8) ||
            (classCount != 8 && classCount != 10) || count == 0 || count > 8192)
            throw std::invalid_argument("Unsupported BBM2 header metadata");

        storage->formatVersion = version;
        storage->archId = archId;
        storage->stemCount = static_cast<int>(stemCount);
        storage->transcribeClasses = static_cast<int>(classCount);
        storage->useKitFp = (flags & 1u) != 0u;
        storage->thresholds.resize(classCount);
        for (std::uint32_t i = 0; i < classCount; ++i)
            storage->thresholds[i] = readPod<float>(cur);
    } else if (std::memcmp(cur.data(), "BBM1", 4) == 0) {
        cur = cur.subspan(4);
        const auto version = readPod<std::uint32_t>(cur);
        count = readPod<std::uint32_t>(cur);
        if (version != 1 || count == 0 || count > 4096)
            throw std::invalid_argument("Unsupported BBM1 version or tensor count");

        storage->formatVersion = 1;
        storage->archId = 1;
        storage->stemCount = kLegacyStemCount;
        storage->transcribeClasses = 8;
        storage->useKitFp = false;
        storage->thresholds.resize(8);
        for (int i = 0; i < 8; ++i)
            storage->thresholds[static_cast<std::size_t>(i)] = readPod<float>(cur);
    } else {
        throw std::invalid_argument("Invalid Breakbone weight magic (expected BBM2 or BBM1)");
    }

    storage->tensors.reserve(count);
    for (std::uint32_t ti = 0; ti < count; ++ti) {
        const auto nameLen = readPod<std::uint16_t>(cur);
        const auto dtype = readPod<std::uint8_t>(cur);
        const auto ndim = readPod<std::uint8_t>(cur);
        std::array<std::uint32_t, 4> shape{};
        for (int d = 0; d < 4; ++d)
            shape[static_cast<std::size_t>(d)] = readPod<std::uint32_t>(cur);
        if (ndim == 0 || ndim > 4 || cur.size() < nameLen)
            throw std::invalid_argument("Malformed Breakbone tensor header");
        std::string name(reinterpret_cast<const char*>(cur.data()), nameLen);
        cur = cur.subspan(nameLen);

        std::size_t numel = 1;
        for (std::uint8_t d = 0; d < ndim; ++d)
            numel *= static_cast<std::size_t>(shape[d]);

        Tensor tensor;
        tensor.shape = shape;
        tensor.ndim = ndim;
        tensor.data.resize(numel);

        if (dtype == 0) {
            const std::size_t byteCount = numel * sizeof(float);
            if (cur.size() < byteCount)
                throw std::invalid_argument("Truncated fp32 tensor: " + name);
            std::memcpy(tensor.data.data(), cur.data(), byteCount);
            cur = cur.subspan(byteCount);
        } else if (dtype == 1) {
            const std::size_t byteCount = numel * sizeof(std::uint16_t);
            if (cur.size() < byteCount)
                throw std::invalid_argument("Truncated fp16 tensor: " + name);
            for (std::size_t i = 0; i < numel; ++i) {
                std::uint16_t h = 0;
                std::memcpy(&h, cur.data() + i * 2, 2);
                tensor.data[i] = fp16ToFp32(h);
            }
            cur = cur.subspan(byteCount);
        } else if (dtype == 2) {
            const std::size_t rows = static_cast<std::size_t>(shape[0]);
            const std::size_t cols = rows > 0 ? numel / rows : 0;
            const std::size_t scaleBytes = rows * sizeof(std::uint16_t);
            if (cur.size() < scaleBytes + numel)
                throw std::invalid_argument("Truncated int8 tensor: " + name);
            const auto* qPtr = reinterpret_cast<const std::int8_t*>(cur.data() + scaleBytes);
            for (std::size_t r = 0; r < rows; ++r) {
                std::uint16_t hs = 0;
                std::memcpy(&hs, cur.data() + r * 2, 2);
                const float scale = fp16ToFp32(hs);
                const auto* qRow = qPtr + r * cols;
                float* dstRow = tensor.data.data() + r * cols;
                for (std::size_t c = 0; c < cols; ++c)
                    dstRow[c] = static_cast<float>(qRow[c]) * scale;
            }
            cur = cur.subspan(scaleBytes + numel);
        } else {
            throw std::invalid_argument("Unknown Breakbone tensor dtype: " + name);
        }

        for (float v : tensor.data) {
            if (!std::isfinite(v))
                throw std::invalid_argument("Non-finite Breakbone weight in: " + name);
        }
        storage->tensors.emplace(std::move(name), std::move(tensor));
    }
    return std::shared_ptr<const Weights>(new Weights(std::move(storage)));
}

std::shared_ptr<const Weights> Weights::loadFromFile(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in)
        throw std::runtime_error("Cannot open Breakbone weights: " + path.string());
    const auto end = in.tellg();
    if (end <= 0)
        throw std::runtime_error("Empty Breakbone weights: " + path.string());
    std::vector<std::uint8_t> buf(static_cast<std::size_t>(end));
    in.seekg(0, std::ios::beg);
    if (!in.read(reinterpret_cast<char*>(buf.data()), end))
        throw std::runtime_error("Failed reading Breakbone weights: " + path.string());
    return loadFromBytes(buf);
}

} // namespace bb
