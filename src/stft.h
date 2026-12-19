// SPDX-License-Identifier: Apache-2.0
#pragma once

#define POCKETFFT_NAMESPACE bb_fft
#define POCKETFFT_CACHE_SIZE 4
#define POCKETFFT_NO_MULTITHREADING
#include <pocketfft_hdronly.h>

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <span>
#include <vector>

namespace bb::ml {

inline int reflectIndex(int idx, int n) noexcept {
    if (n <= 1)
        return 0;
    while (idx < 0 || idx >= n) {
        if (idx < 0)
            idx = -idx;
        if (idx >= n)
            idx = 2 * (n - 1) - idx;
    }
    return idx;
}

// PyTorch-compatible center=True, pad_mode="reflect" real-to-complex STFT.
// Outputs interleaved (re, im) in shape [nBins, nFrames] with nFrames = 1 + N / hop.
struct StftResult {
    int nBins = 0;
    int nFrames = 0;
    std::vector<float> re; // [nBins * nFrames]
    std::vector<float> im; // [nBins * nFrames]
};

inline StftResult stftReflect(std::span<const float> signal, int nFft, int hop, std::span<const float> window) {
    const int n = static_cast<int>(signal.size());
    const int pad = nFft / 2;
    const int nPadded = n + 2 * pad;
    const int nFrames = 1 + (nPadded - nFft) / hop;
    const int nBins = nFft / 2 + 1;

    StftResult out;
    out.nBins = nBins;
    out.nFrames = nFrames;
    out.re.assign(static_cast<std::size_t>(nBins) * static_cast<std::size_t>(nFrames), 0.0f);
    out.im.assign(static_cast<std::size_t>(nBins) * static_cast<std::size_t>(nFrames), 0.0f);

    std::vector<float> frame(static_cast<std::size_t>(nFft));
    std::vector<std::complex<float>> spec(static_cast<std::size_t>(nBins));
    const bb_fft::shape_t shape{static_cast<std::size_t>(nFft)};
    const bb_fft::stride_t strideIn{sizeof(float)};
    const bb_fft::stride_t strideOut{sizeof(std::complex<float>)};

    for (int f = 0; f < nFrames; ++f) {
        const int start = f * hop - pad;
        for (int j = 0; j < nFft; ++j) {
            const int src = reflectIndex(start + j, n);
            frame[static_cast<std::size_t>(j)] =
                signal[static_cast<std::size_t>(src)] * window[static_cast<std::size_t>(j)];
        }
        bb_fft::r2c(shape, strideIn, strideOut, 0, bb_fft::FORWARD, frame.data(), spec.data(), 1.0f);
        for (int b = 0; b < nBins; ++b) {
            const std::size_t dst = static_cast<std::size_t>(b) * static_cast<std::size_t>(nFrames) +
                                    static_cast<std::size_t>(f);
            out.re[dst] = spec[static_cast<std::size_t>(b)].real();
            out.im[dst] = spec[static_cast<std::size_t>(b)].imag();
        }
    }
    return out;
}

// PyTorch-compatible center=True iSTFT with exact COLA squared-window normalization.
inline std::vector<float> istftCenter(std::span<const float> re, std::span<const float> im, int nBins, int nFrames,
                                      int nFft, int hop, std::span<const float> window, int outLength) {
    const int pad = nFft / 2;
    const int totalLen = nFft + (nFrames - 1) * hop;
    std::vector<float> acc(static_cast<std::size_t>(totalLen), 0.0f);
    std::vector<float> winSum(static_cast<std::size_t>(totalLen), 0.0f);
    std::vector<std::complex<float>> spec(static_cast<std::size_t>(nBins));
    std::vector<float> frame(static_cast<std::size_t>(nFft));

    const bb_fft::shape_t shape{static_cast<std::size_t>(nFft)};
    const bb_fft::stride_t strideIn{sizeof(std::complex<float>)};
    const bb_fft::stride_t strideOut{sizeof(float)};
    const float invN = 1.0f / static_cast<float>(nFft);

    for (int f = 0; f < nFrames; ++f) {
        for (int b = 0; b < nBins; ++b) {
            const std::size_t idx = static_cast<std::size_t>(b) * static_cast<std::size_t>(nFrames) +
                                    static_cast<std::size_t>(f);
            spec[static_cast<std::size_t>(b)] = {re[idx], im[idx]};
        }
        bb_fft::c2r(shape, strideIn, strideOut, 0, bb_fft::BACKWARD, spec.data(), frame.data(), invN);
        const int base = f * hop;
        for (int j = 0; j < nFft; ++j) {
            const float w = window[static_cast<std::size_t>(j)];
            const std::size_t pos = static_cast<std::size_t>(base + j);
            acc[pos] += frame[static_cast<std::size_t>(j)] * w;
            winSum[pos] += w * w;
        }
    }

    std::vector<float> out(static_cast<std::size_t>(outLength), 0.0f);
    for (int i = 0; i < outLength; ++i) {
        const std::size_t pos = static_cast<std::size_t>(i + pad);
        if (pos < acc.size()) {
            const float d = winSum[pos];
            out[static_cast<std::size_t>(i)] = d > 1.0e-11f ? acc[pos] / d : 0.0f;
        }
    }
    return out;
}

} // namespace bb::ml
