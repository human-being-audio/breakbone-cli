// SPDX-License-Identifier: Apache-2.0
#include "breakbone/midi.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>

namespace bb {
namespace {

struct MidiMsg {
    std::uint32_t tick = 0;
    int order = 0;
    std::array<std::uint8_t, 3> data{};
    std::uint8_t size = 0;
};

void pushBe16(std::vector<std::uint8_t>& out, std::uint16_t v) {
    out.push_back(static_cast<std::uint8_t>((v >> 8u) & 0xFFu));
    out.push_back(static_cast<std::uint8_t>(v & 0xFFu));
}

void pushBe32(std::vector<std::uint8_t>& out, std::uint32_t v) {
    out.push_back(static_cast<std::uint8_t>((v >> 24u) & 0xFFu));
    out.push_back(static_cast<std::uint8_t>((v >> 16u) & 0xFFu));
    out.push_back(static_cast<std::uint8_t>((v >> 8u) & 0xFFu));
    out.push_back(static_cast<std::uint8_t>(v & 0xFFu));
}

void pushVlq(std::vector<std::uint8_t>& out, std::uint32_t value) {
    value = std::min<std::uint32_t>(value, 0x0FFFFFFFu);
    std::uint8_t buf[4]{};
    int n = 0;
    buf[n++] = static_cast<std::uint8_t>(value & 0x7Fu);
    value >>= 7u;
    while (value > 0u) {
        buf[n++] = static_cast<std::uint8_t>((value & 0x7Fu) | 0x80u);
        value >>= 7u;
    }
    for (int i = n - 1; i >= 0; --i)
        out.push_back(buf[i]);
}

} // namespace

std::vector<std::uint8_t> encodeDrumMidi(std::span<const Event> events, double bpm, double durationSec) {
    constexpr std::uint16_t kPpq = 480;
    constexpr std::uint32_t kNoteLen = 60; // 1/32nd note duration
    const double safeBpm = std::clamp(std::isfinite(bpm) ? bpm : 120.0, 20.0, 400.0);
    const double ticksPerSec = (safeBpm / 60.0) * static_cast<double>(kPpq);
    const auto usPerBeat = static_cast<std::uint32_t>(std::llround(60'000'000.0 / safeBpm));

    std::vector<MidiMsg> msgs;
    msgs.reserve(events.size() * 2u);
    std::uint32_t endTick = durationSec > 0.0
                                ? static_cast<std::uint32_t>(std::llround(durationSec * ticksPerSec))
                                : static_cast<std::uint32_t>(kPpq * 4);

    for (const auto& ev : events) {
        if (ev.muted)
            continue;
        const int ci = std::clamp(static_cast<int>(ev.cls), 0, kDrumClassCount - 1);
        const std::uint8_t note = kDrumClassGmNote[static_cast<std::size_t>(ci)];
        const auto vel = static_cast<std::uint8_t>(std::clamp(static_cast<int>(std::lround(ev.velocity * 127.0f)), 1, 127));
        const auto tOn = static_cast<std::uint32_t>(
            std::max<long long>(0, std::llround(static_cast<double>(ev.timeSec) * ticksPerSec)));
        const std::uint32_t tOff = tOn + kNoteLen;
        msgs.push_back(MidiMsg{tOn, 1, {0x99u, note, vel}, 3});
        msgs.push_back(MidiMsg{tOff, 0, {0x89u, note, 0u}, 3});
        endTick = std::max(endTick, tOff);
    }

    std::stable_sort(msgs.begin(), msgs.end(), [](const MidiMsg& a, const MidiMsg& b) {
        return a.tick != b.tick ? a.tick < b.tick : a.order < b.order;
    });

    std::vector<std::uint8_t> track;
    track.reserve(msgs.size() * 5u + 32u);

    // Track name: "Breakbone Drums"
    const std::string_view name = "Breakbone Drums";
    track.insert(track.end(), {0x00u, 0xFFu, 0x03u});
    pushVlq(track, static_cast<std::uint32_t>(name.size()));
    for (char ch : name)
        track.push_back(static_cast<std::uint8_t>(ch));

    // Tempo meta event
    track.insert(track.end(), {0x00u, 0xFFu, 0x51u, 0x03u,
                               static_cast<std::uint8_t>((usPerBeat >> 16u) & 0xFFu),
                               static_cast<std::uint8_t>((usPerBeat >> 8u) & 0xFFu),
                               static_cast<std::uint8_t>(usPerBeat & 0xFFu)});

    std::uint32_t prevTick = 0;
    for (const auto& m : msgs) {
        const std::uint32_t delta = m.tick >= prevTick ? (m.tick - prevTick) : 0u;
        prevTick = std::max(prevTick, m.tick);
        pushVlq(track, delta);
        for (std::uint8_t i = 0; i < m.size; ++i)
            track.push_back(m.data[i]);
    }

    pushVlq(track, endTick >= prevTick ? (endTick - prevTick) : 0u);
    track.insert(track.end(), {0xFFu, 0x2Fu, 0x00u});

    std::vector<std::uint8_t> smf{'M', 'T', 'h', 'd'};
    pushBe32(smf, 6u);
    pushBe16(smf, 0u); // Type 0
    pushBe16(smf, 1u); // 1 track
    pushBe16(smf, kPpq);
    smf.insert(smf.end(), {'M', 'T', 'r', 'k'});
    pushBe32(smf, static_cast<std::uint32_t>(track.size()));
    smf.insert(smf.end(), track.begin(), track.end());
    return smf;
}

bool writeMidiFile(const std::filesystem::path& path, std::span<const std::uint8_t> midiBytes) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out)
        return false;
    out.write(reinterpret_cast<const char*>(midiBytes.data()), static_cast<std::streamsize>(midiBytes.size()));
    return out.good();
}

} // namespace bb
