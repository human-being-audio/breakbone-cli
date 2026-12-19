// SPDX-License-Identifier: Apache-2.0
#include "breakbone/sha256.h"

#include <array>
#include <bit>
#include <cstring>
#include <fstream>

namespace bb {
namespace {

constexpr std::array<std::uint32_t, 64> kK{
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
    0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
    0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
    0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u};

class Sha256 {
  public:
    void update(const std::uint8_t* data, std::size_t len) noexcept {
        totalBits_ += static_cast<std::uint64_t>(len) * 8u;
        std::size_t off = 0;
        if (bufLen_ > 0) {
            const std::size_t take = std::min(len, 64u - bufLen_);
            std::memcpy(buf_.data() + bufLen_, data, take);
            bufLen_ += take;
            off += take;
            if (bufLen_ == 64u) {
                compress(buf_.data());
                bufLen_ = 0;
            }
        }
        while (off + 64u <= len) {
            compress(data + off);
            off += 64u;
        }
        if (off < len) {
            bufLen_ = len - off;
            std::memcpy(buf_.data(), data + off, bufLen_);
        }
    }

    std::string finishHex() {
        buf_[bufLen_++] = 0x80u;
        if (bufLen_ > 56u) {
            std::memset(buf_.data() + bufLen_, 0, 64u - bufLen_);
            compress(buf_.data());
            bufLen_ = 0;
        }
        std::memset(buf_.data() + bufLen_, 0, 56u - bufLen_);
        for (int i = 0; i < 8; ++i)
            buf_[56u + static_cast<std::size_t>(i)] = static_cast<std::uint8_t>((totalBits_ >> (56 - 8 * i)) & 0xFFu);
        compress(buf_.data());

        static constexpr char kHex[] = "0123456789abcdef";
        std::string out(64, '0');
        for (std::size_t i = 0; i < 8; ++i) {
            const std::uint32_t v = h_[i];
            for (std::size_t j = 0; j < 8; ++j)
                out[i * 8 + j] = kHex[(v >> (28 - 4 * j)) & 0xFu];
        }
        return out;
    }

  private:
    void compress(const std::uint8_t* block) noexcept {
        std::array<std::uint32_t, 64> w{};
        for (std::size_t i = 0; i < 16; ++i) {
            w[i] = (static_cast<std::uint32_t>(block[i * 4]) << 24u) |
                   (static_cast<std::uint32_t>(block[i * 4 + 1]) << 16u) |
                   (static_cast<std::uint32_t>(block[i * 4 + 2]) << 8u) |
                   static_cast<std::uint32_t>(block[i * 4 + 3]);
        }
        for (std::size_t i = 16; i < 64; ++i) {
            const std::uint32_t s0 = std::rotr(w[i - 15], 7) ^ std::rotr(w[i - 15], 18) ^ (w[i - 15] >> 3u);
            const std::uint32_t s1 = std::rotr(w[i - 2], 17) ^ std::rotr(w[i - 2], 19) ^ (w[i - 2] >> 10u);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        std::uint32_t a = h_[0], b = h_[1], c = h_[2], d = h_[3];
        std::uint32_t e = h_[4], f = h_[5], g = h_[6], h = h_[7];
        for (std::size_t i = 0; i < 64; ++i) {
            const std::uint32_t s1 = std::rotr(e, 6) ^ std::rotr(e, 11) ^ std::rotr(e, 25);
            const std::uint32_t ch = (e & f) ^ ((~e) & g);
            const std::uint32_t t1 = h + s1 + ch + kK[i] + w[i];
            const std::uint32_t s0 = std::rotr(a, 2) ^ std::rotr(a, 13) ^ std::rotr(a, 22);
            const std::uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const std::uint32_t t2 = s0 + maj;
            h = g;
            g = f;
            f = e;
            e = d + t1;
            d = c;
            c = b;
            b = a;
            a = t1 + t2;
        }
        h_[0] += a;
        h_[1] += b;
        h_[2] += c;
        h_[3] += d;
        h_[4] += e;
        h_[5] += f;
        h_[6] += g;
        h_[7] += h;
    }

    std::array<std::uint32_t, 8> h_{
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u};
    std::array<std::uint8_t, 64> buf_{};
    std::size_t bufLen_ = 0;
    std::uint64_t totalBits_ = 0;
};

} // namespace

std::string sha256Hex(std::span<const std::uint8_t> data) {
    Sha256 h;
    if (!data.empty())
        h.update(data.data(), data.size());
    return h.finishHex();
}

std::string sha256FileHex(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in)
        return {};
    Sha256 h;
    std::array<std::uint8_t, 65536> buf{};
    while (in) {
        in.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
        const auto got = in.gcount();
        if (got > 0)
            h.update(buf.data(), static_cast<std::size_t>(got));
    }
    return h.finishHex();
}

} // namespace bb
