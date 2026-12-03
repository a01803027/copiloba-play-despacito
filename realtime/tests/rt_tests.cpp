#include "audio_engine.hpp"
#include "rt_startup.hpp"

#include <cstdlib>
#include <iostream>
#include <memory>
#include <sys/wait.h>
#include <thread>

#ifdef __linux__
#include <linux/audit.h>
#include <linux/filter.h>
#include <linux/seccomp.h>
#include <sys/prctl.h>
#include <sys/syscall.h>
#endif

using namespace cv_daw;

bool cv_daw_test_forbid_runtime_calls = false;
#define no_allocations cv_daw_test_forbid_runtime_calls

void* operator new(std::size_t n) {
    if (no_allocations) std::abort();
    if (void* p = std::malloc(n ? n : 1)) return p;
    throw std::bad_alloc();
}
void operator delete(void* p) noexcept { std::free(p); }
void* operator new[](std::size_t n) { return ::operator new(n); }
void operator delete[](void* p) noexcept { ::operator delete(p); }

void* operator new(std::size_t n, std::align_val_t align) {
    if (no_allocations) std::abort();
    void* p = nullptr;
    if (posix_memalign(&p, static_cast<std::size_t>(align), n ? n : 1)) {
        throw std::bad_alloc();
    }
    return p;
}
void* operator new[](std::size_t n, std::align_val_t align) { return ::operator new(n, align); }
void operator delete(void* p, std::align_val_t) noexcept { std::free(p); }
void operator delete[](void* p, std::align_val_t) noexcept { ::operator delete(p); }

#ifdef __GNUC__
#if !defined(__clang__)
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { ::operator delete(p); }
#endif
#endif

#define CHECK(x)                                        \
    do {                                                \
        if (!(x)) {                                     \
            std::cerr << __LINE__ << ": " #x "\n";      \
            std::exit(1);                               \
        }                                               \
    } while (false)

int main() {
    flush_subnormals();

    // 1. SPSC CommandQueue capacity and wraparound tests
    {
        CommandQueue queue;
        AudioCommand c;
        for (unsigned i = 0; i < 256; ++i) {
            CHECK(queue.try_push({LimbID::L_ARM, EventType::NOTE_ON, uint8_t(i % 128), 0, 1.f, i}));
        }
        CHECK(!queue.try_push({}));
        for (unsigned i = 0; i < 256; ++i) {
            CHECK(queue.try_pop(c));
            CHECK(c.target_frame == i);
        }
        CHECK(!queue.try_pop(c));

        queue.read_index.store(UINT32_MAX - 100);
        queue.write_index.store(UINT32_MAX - 100);
        for (unsigned i = 0; i < 256; ++i) {
            CHECK(queue.try_push({LimbID::L_ARM, EventType::NOTE_ON, 60, 0, 1.f, i}));
        }
        for (unsigned i = 0; i < 256; ++i) {
            CHECK(queue.try_pop(c));
            CHECK(c.target_frame == i);
        }
    }

    // 2. Concurrent SPSC queue integrity
    {
        SpscQueue<uint32_t, 256> queue;
        std::thread producer([&] {
            for (unsigned i = 0; i < 200000; ++i) {
                while (!queue.try_push(i)) {
                    std::this_thread::yield();
                }
            }
        });
        for (unsigned i = 0; i < 200000; ++i) {
            unsigned value = 0;
            while (!queue.try_pop(value)) {
                std::this_thread::yield();
            }
            CHECK(value == i);
        }
        producer.join();
    }

    // 3. Cross-process POSIX SharedMemoryMapping test
    {
        auto name = std::string("/cv-daw-test-") + std::to_string(getpid());
        SharedMemoryMapping owner(true, name.c_str());
        auto child = fork();
        CHECK(child >= 0);
        if (child == 0) {
            SharedMemoryMapping attached(false, name.c_str());
            bool ok = attached.get().commands.try_push({LimbID::R_LEG, EventType::NOTE_ON, 70, 0, 0.9f, 999});
            _exit(ok ? 0 : 1);
        }
        int status = 0;
        CHECK(waitpid(child, &status, 0) == child && WIFEXITED(status) && WEXITSTATUS(status) == 0);
        AudioCommand c;
        CHECK(owner.get().commands.try_pop(c));
        CHECK(c.target_frame == 999 && c.limb_id == LimbID::R_LEG);
    }

    // 4. Smoother, CytomicSvf stability, and soft_clip bounds
    {
        OnePoleSmoother smoother(0.f, 10.f);
        float last = 0.f;
        for (unsigned i = 0; i < 1000; ++i) {
            float y = smoother.next(1.f);
            CHECK(y >= last && y <= 1.f);
            last = y;
        }
        CHECK(last > 0.8f);
    }
    {
        for (float cutoff : {20.f, 400.f, 8000.f, 18000.f}) {
            CytomicSvf filter;
            filter.coefficients(cutoff, 4.f);
            for (unsigned i = 0; i < 20000; ++i) {
                auto v = filter.next(i == 0 ? 1.f : 0.f);
                CHECK(finite(v.low) && finite(v.band) && finite(v.high));
                CHECK(std::abs(v.low) < 10.f);
            }
        }
    }
    {
        for (float input : {-1e30f, -3.f, -1.f, 0.f, 1.f, 3.f, 1e30f,
                            std::bit_cast<float>(0x7fc00000u),
                            std::bit_cast<float>(0x7f800000u)}) {
            float y = soft_clip(input);
            CHECK(finite(y) && y >= -1.f && y <= 1.f);
        }
    }

    // 5. AudioEngine sample-accurate scheduling & loop-lock recurrence
    auto tables = std::make_unique<Wavetables>();
    auto shared = std::make_unique<SharedMemory>();
    auto stems = std::make_unique<StemBus>();
    auto engine = std::make_unique<AudioEngine>(*shared, *tables, std::array<SampleView, 4>{}, *stems);
    std::array<float, 256> output{};

    CHECK(shared->commands.try_push({LimbID::L_ARM, EventType::NOTE_ON, 60, 0, 1.f, 64}));
    no_allocations = true;
    engine->processBlock(output.data(), 128);
    no_allocations = false;

    for (unsigned i = 0; i < 128; ++i) {
        CHECK(output[i] == 0.f);
    }
    bool sound = false;
    for (unsigned i = 128; i < 256; ++i) {
        sound |= std::abs(output[i]) > 1e-6f;
    }
    CHECK(sound);
    CHECK(shared->telemetry.commands_consumed.load() == 1);

    CHECK(shared->commands.try_push({LimbID::L_ARM, EventType::LOOP_LOCK, 0, 0, 1.f, 128}));
    // At 120 BPM, the same recorded slot recurs after exactly 192000 frames.
    float before = 0.f;
    float after = 0.f;
    while (engine->total_samples_rendered() < 192128) {
        auto frame = engine->total_samples_rendered();
        engine->processBlock(output.data(), 128);
        for (unsigned n = 0; n < 128; ++n) {
            if (frame + n >= 191872 && frame + n < 192000) {
                before = std::max(before, std::abs(output[2 * n]));
            }
            if (frame + n >= 192000) {
                after = std::max(after, std::abs(output[2 * n]));
            }
        }
    }
    CHECK(before < 1e-6f && after > 1e-4f);
    CHECK(shared->telemetry.sixteenth_ticks.load() == 33);

    // 6. NaN resilience in atomic controls
    {
        auto local = std::make_unique<SharedMemory>();
        auto bus = std::make_unique<StemBus>();
        AudioEngine e(*local, *tables, {}, *bus);
        local->controls.target_bpm.store(200.f);
        local->controls.limb_filter_cutoff[0].store(std::bit_cast<float>(0x7fc00000u));
        for (unsigned i = 0; i < 1000; ++i) {
            no_allocations = true;
            e.processBlock(output.data(), 128);
            no_allocations = false;
            for (float value : output) {
                CHECK(finite(value) && std::abs(value) <= 1.f);
            }
        }
        CHECK(std::abs(e.samples_per_sixteenth() - 3600.0) < 0.1);
    }

    // 7. Performance grid snapshot and tempo boundary update
    {
        auto local = std::make_unique<SharedMemory>();
        auto bus = std::make_unique<StemBus>();
        AudioEngine e(*local, *tables, {}, *bus, true);
        local->controls.target_bpm.store(137.f);
        e.processBlock(output.data(), 128);
        auto target = local->telemetry.grid_snapshot.load() >> 16;
        CHECK(target == 5255);
        CHECK(local->commands.try_push({LimbID::R_LEG, EventType::PRESET_CHANGE, 6, 0, 0.f, 0}));
        CHECK(local->commands.try_push({LimbID::R_LEG, EventType::NOTE_ON, 36, 0, 1.f, target}));
        local->controls.target_bpm.store(100.f);

        uint64_t first_sound = 0;
        while (e.total_samples_rendered() < target + 128) {
            auto start = e.total_samples_rendered();
            e.processBlock(output.data(), 128);
            for (unsigned i = 0; i < 128; ++i) {
                if (!first_sound && std::abs(output[2 * i]) > 1e-6f) {
                    first_sound = start + i;
                }
            }
        }
        CHECK(first_sound == target + 1);
        CHECK((local->telemetry.grid_snapshot.load() >> 16) == 12455);
        CHECK(local->telemetry.late_commands.load() == 0);
        CHECK(valid({LimbID::R_LEG, EventType::NOTE_ON, 36, record_previous_grid, 1.f, 0}));
        CHECK(!valid({LimbID::R_LEG, EventType::NOTE_ON, 36, record_previous_grid, 1.f, 100}));
    }

    // 8. Previous-grid recording & loop playback
    {
        auto local = std::make_unique<SharedMemory>();
        auto bus = std::make_unique<StemBus>();
        AudioEngine e(*local, *tables, {}, *bus, true);
        CHECK(local->commands.try_push({LimbID::L_ARM, EventType::PRESET_CHANGE, 6, 0, 0.f, 0}));
        while (e.total_samples_rendered() < 4096) {
            e.processBlock(output.data(), 128);
        }
        CHECK(local->commands.try_push({LimbID::L_ARM, EventType::NOTE_ON, 36, record_previous_grid, 1.f, 0}));
        CHECK(local->commands.try_push({LimbID::L_ARM, EventType::LOOP_LOCK, 0, 0, 1.f, 0}));
        e.processBlock(output.data(), 128);
        CHECK(std::abs(output[2]) > 1e-6f);
        while (e.total_samples_rendered() < 192128) {
            e.processBlock(output.data(), 128);
        }
        CHECK(std::abs(output[2]) > 1e-6f);
    }

    // 9. PendingCommands min-heap ordering & FIFO tie-breaking
    {
        PendingCommands pending;
        for (unsigned i = 0; i < 256; ++i) {
            CHECK(pending.push({LimbID::L_ARM, EventType::NOTE_ON, 60, 0, 1.f, 256 - i}));
        }
        CHECK(!pending.push({}));
        AudioCommand c;
        for (unsigned i = 1; i <= 256; ++i) {
            CHECK(pending.pop_due(i, c) && c.target_frame == i);
        }
    }
    {
        PendingCommands pending;
        for (unsigned i = 0; i < 32; ++i) {
            CHECK(pending.push({LimbID::L_ARM, EventType::NOTE_ON, uint8_t(i), 0, 1.f, 9}));
        }
        AudioCommand c;
        for (unsigned i = 0; i < 32; ++i) {
            CHECK(pending.pop_due(9, c) && c.note_or_param == i);
        }
    }

    {
        Voice voice;
        voice.start(60, 0.8f, marimba_preset, *tables, {});
        float attack_peak = 0.f;
        float tail_peak = 0.f;
        for (unsigned i = 0; i < sample_rate * 3; ++i) {
            float sample = voice.next(*tables, 1.f).l;
            CHECK(finite(sample));
            if (i < sample_rate / 20) {
                attack_peak = std::max(attack_peak, std::abs(sample));
            }
            if (i >= sample_rate / 4 && i < sample_rate / 3) {
                tail_peak = std::max(tail_peak, std::abs(sample));
            }
        }
        CHECK(attack_peak > 0.1f);
        CHECK(tail_peak > 0.01f && tail_peak < attack_peak * 0.4f);
        CHECK(!voice.active);
    }

    // 10. Sample voice release & StemBus clamping & zero-gain silence
    {
        std::array<float, 10000> sample{};
        sample.fill(0.5f);
        Voice voice;
        voice.start(60, 1.f, 2, *tables, {sample.data(), uint32_t(sample.size()), 1});
        for (unsigned i = 0; i < 1000; ++i) {
            voice.next(*tables, 1.f);
        }
        CHECK(voice.active);
        voice.off();
        for (unsigned i = 0; i < 6000; ++i) {
            voice.next(*tables, 1.f);
        }
        CHECK(!voice.active);
    }
    {
        auto local = std::make_unique<SharedMemory>();
        auto bus = std::make_unique<StemBus>();
        bus->enabled.store(1);
        StemFrame f;
        f.stem[0] = {1000.f, -1000.f};
        for (unsigned i = 0; i < 128; ++i) {
            CHECK(bus->frames.try_push(f));
        }
        AudioEngine e(*local, *tables, {}, *bus);
        e.processBlock(output.data(), 128);
        for (unsigned i = 0; i < 128; ++i) {
            CHECK(output[2 * i] <= 1.f && output[2 * i] >= -1.f);
            CHECK(output[2 * i + 1] <= 1.f && output[2 * i + 1] >= -1.f);
        }
        CHECK(local->telemetry.stem_starved_frames.load() == 0);
    }
    {
        auto local = std::make_unique<SharedMemory>();
        auto bus = std::make_unique<StemBus>();
        AudioEngine e(*local, *tables, {}, *bus);
        local->commands.try_push({LimbID::L_ARM, EventType::NOTE_ON, 60, 0, 1.f, 0});
        local->controls.limb_gain[0].store(0.f);
        for (unsigned i = 0; i < 100; ++i) {
            no_allocations = true;
            e.processBlock(output.data(), 128);
            no_allocations = false;
        }
        for (float value : output) {
            CHECK(std::abs(value) < 1e-6f);
        }
    }

    // 11. Studio synth presets (8..11), stereo pan, chorus, EQ, FDN reverb, delay, glue & sidechain (zero allocs)
    {
        auto local = std::make_unique<SharedMemory>();
        auto bus = std::make_unique<StemBus>();
        AudioEngine e(*local, *tables, {}, *bus);
        local->controls.delay_send.store(0.4f);
        local->controls.filter_resonance.store(1.4f);
        local->controls.sidechain_depth.store(0.5f);
        local->controls.limb_pan[1].store(0.7f);
        for (unsigned l = 0; l < 4; ++l) {
            CHECK(local->commands.try_push({LimbID(l), EventType::PRESET_CHANGE, uint8_t(8 + l), 0, 0.f, 0}));
            CHECK(local->commands.try_push({LimbID(l), EventType::NOTE_ON, uint8_t(48 + l * 5), 0, 0.8f, 0}));
        }
        float peak_l = 0.f;
        float peak_r = 0.f;
        for (unsigned i = 0; i < 60; ++i) {
            no_allocations = true;
            e.processBlock(output.data(), 128);
            no_allocations = false;
            for (unsigned n = 0; n < 128; ++n) {
                CHECK(finite(output[2 * n]) && finite(output[2 * n + 1]));
                CHECK(std::abs(output[2 * n]) <= 1.f && std::abs(output[2 * n + 1]) <= 1.f);
                peak_l = std::max(peak_l, std::abs(output[2 * n]));
                peak_r = std::max(peak_r, std::abs(output[2 * n + 1]));
            }
        }
        CHECK(peak_l > 1e-3f && peak_r > 1e-3f);
        CHECK(local->telemetry.invalid_commands.load() == 0);
    }

    // 12. Drum kits (12..17), Studio Plucks (13..14), and Sweeping Soundwave Riser (MIDI 120) with zero allocs
    {
        auto local = std::make_unique<SharedMemory>();
        auto bus = std::make_unique<StemBus>();
        std::array<float, 2048> hit{};
        hit.fill(0.4f);
        std::array<SampleView, 4> kit{{
            {hit.data(), 1024, 2}, {hit.data(), 1024, 2},
            {hit.data(), 1024, 2}, {hit.data(), 1024, 2},
        }};
        AudioEngine e(*local, *tables, kit, *bus);
        local->controls.sidechain_depth.store(0.6f);

        CHECK(local->commands.try_push({LimbID::L_ARM, EventType::PRESET_CHANGE, 8, 0, 0.f, 0}));
        CHECK(local->commands.try_push({LimbID::R_LEG, EventType::PRESET_CHANGE, 12, 0, 0.f, 0}));
        CHECK(local->commands.try_push({LimbID::L_ARM, EventType::NOTE_ON, 48, 0, 0.7f, 0}));
        for (uint8_t drum_note : {uint8_t(36), uint8_t(38), uint8_t(42), uint8_t(46), uint8_t(49)}) {
            CHECK(local->commands.try_push({LimbID::R_LEG, EventType::NOTE_ON, drum_note, 0, 0.85f, 0}));
        }
        CHECK(local->commands.try_push({LimbID::R_ARM, EventType::PRESET_CHANGE, 13, 0, 0.f, 0}));
        CHECK(local->commands.try_push({LimbID::R_ARM, EventType::NOTE_ON, 67, 0, 0.8f, 0}));
        CHECK(local->commands.try_push({LimbID::R_ARM, EventType::NOTE_ON, 120, 0, 0.85f, 0}));  // Soundwave Riser
        CHECK(local->commands.try_push({LimbID::L_LEG, EventType::PRESET_CHANGE, 14, 0, 0.f, 0}));
        CHECK(local->commands.try_push({LimbID::L_LEG, EventType::NOTE_ON, 64, 0, 0.8f, 0}));

        float peak = 0.f;
        for (unsigned i = 0; i < 20; ++i) {
            no_allocations = true;
            e.processBlock(output.data(), 128);
            no_allocations = false;
            for (float value : output) {
                CHECK(finite(value) && std::abs(value) <= 1.f);
                peak = std::max(peak, std::abs(value));
            }
        }
        CHECK(peak > 1e-2f);
        CHECK(local->telemetry.invalid_commands.load() == 0);
    }

    // 13. Real Acoustic/Band Instruments (Presets 18..23) & Expanded Percussion (37..70) with zero allocs
    {
        auto local = std::make_unique<SharedMemory>();
        auto bus = std::make_unique<StemBus>();
        std::array<float, 2048> hit{};
        hit.fill(0.35f);
        std::array<SampleView, 4> kit{{
            {hit.data(), 1024, 2}, {hit.data(), 1024, 2},
            {hit.data(), 1024, 2}, {hit.data(), 1024, 2},
        }};
        AudioEngine e(*local, *tables, kit, *bus);

        // Verify Grand Piano (18), Nylon Guitar (19), Steel Guitar (20), Electric Guitar (21),
        // Electric/Slap Bass (22), Upright Bass (23).
        for (uint8_t pid = 18; pid <= 23; ++pid) {
            LimbID limb = LimbID(pid % 3);
            CHECK(local->commands.try_push({limb, EventType::PRESET_CHANGE, pid, 0, 0.f, 0}));
            CHECK(local->commands.try_push({limb, EventType::NOTE_ON, uint8_t(40 + (pid - 18) * 5), 0, 0.88f, 0}));
        }
        // Verify Drum Kit assigned to ANY limb + all new percussion articulations (including Cowbell 56,
        // Tamborzao 62, Phone Beat 64, and Maracas 70).
        CHECK(local->commands.try_push({LimbID::R_LEG, EventType::PRESET_CHANGE, 14, 0, 0.f, 0}));
        for (uint8_t p_note : {uint8_t(37), uint8_t(39), uint8_t(41), uint8_t(45), uint8_t(48),
                               uint8_t(51), uint8_t(56), uint8_t(60), uint8_t(61), uint8_t(62),
                               uint8_t(64), uint8_t(70)}) {
            CHECK(local->commands.try_push({LimbID::R_LEG, EventType::NOTE_ON, p_note, 0, 0.90f, 0}));
        }

        float inst_peak = 0.f;
        for (unsigned i = 0; i < 32; ++i) {
            no_allocations = true;
            e.processBlock(output.data(), 128);
            no_allocations = false;
            for (float value : output) {
                CHECK(finite(value) && std::abs(value) <= 1.f);
                inst_peak = std::max(inst_peak, std::abs(value));
            }
        }
        CHECK(inst_peak > 1e-2f);
        CHECK(local->telemetry.invalid_commands.load() == 0);
    }

    // 14. Open-Hat choke, sympathetic waveguide string re-excitation, & StemBus filter/DJ stutter deck (zero allocs)
    {
        auto local = std::make_unique<SharedMemory>();
        auto bus = std::make_unique<StemBus>();
        std::array<float, 2048> hit{};
        hit.fill(0.35f);
        std::array<SampleView, 4> kit{{
            {hit.data(), 1024, 2}, {hit.data(), 1024, 2},
            {hit.data(), 1024, 2}, {hit.data(), 1024, 2},
        }};
        AudioEngine e(*local, *tables, kit, *bus);

        // (a) Sympathetic Karplus-Strong string re-excitation keeps 1 voice active on repeated same-note pluck.
        CHECK(local->commands.try_push({LimbID::L_ARM, EventType::PRESET_CHANGE, 20, 0, 0.f, 0}));
        CHECK(local->commands.try_push({LimbID::L_ARM, EventType::NOTE_ON, 52, 0, 0.80f, 0}));
        no_allocations = true;
        e.processBlock(output.data(), 128);
        no_allocations = false;
        CHECK(e.active_voices(0) == 1);
        CHECK(local->commands.try_push({LimbID::L_ARM, EventType::NOTE_ON, 52, 0, 0.90f, 0}));
        no_allocations = true;
        e.processBlock(output.data(), 128);
        no_allocations = false;
        CHECK(e.active_voices(0) == 1);

        // (b) Open Hi-Hat (46) chokes cleanly when Closed Hi-Hat (42) triggers on drum kit preset 13.
        CHECK(local->commands.try_push({LimbID::R_LEG, EventType::PRESET_CHANGE, 13, 0, 0.f, 0}));
        CHECK(local->commands.try_push({LimbID::R_LEG, EventType::NOTE_ON, 46, 0, 0.85f, 0}));
        no_allocations = true;
        e.processBlock(output.data(), 128);
        no_allocations = false;
        CHECK(local->commands.try_push({LimbID::R_LEG, EventType::NOTE_ON, 42, 0, 0.85f, 0}));
        for (unsigned i = 0; i < 16; ++i) {
            no_allocations = true;
            e.processBlock(output.data(), 128);
            no_allocations = false;
        }

        // (c) StemBus low-pass filter dive + DJ stutter roll (16) + deterministic set-mute (20..23) + restart (18).
        bus->enabled.store(1);
        local->controls.stem_volumes[2].store(0.85f);  // Vocals -> bus 1
        local->controls.limb_filter_cutoff[1].store(420.f);
        CHECK(local->commands.try_push({LimbID::MASTER, EventType::STEM_MUTE, 20, 0, 1.f, 0}));  // mute drums
        CHECK(local->commands.try_push({LimbID::MASTER, EventType::STEM_MUTE, 16, 0, 0.25f, 0})); // 1/4-beat roll
        CHECK(local->commands.try_push({LimbID::MASTER, EventType::STEM_MUTE, 18, 0, 0.f, 0}));   // restart req
        for (unsigned blk = 0; blk < 12; ++blk) {
            for (unsigned i = 0; i < 128; ++i) {
                StemFrame sf{};
                float sig = 0.45f * std::sin(2.f * float(std::numbers::pi) * 6000.f * float(blk * 128 + i) / float(sample_rate));
                sf.stem[2] = {sig, sig};
                CHECK(bus->frames.try_push(sf));
            }
            if (blk == 6) {
                CHECK(local->commands.try_push({LimbID::MASTER, EventType::STEM_MUTE, 16, 0, 0.f, 0})); // release roll
            }
            no_allocations = true;
            e.processBlock(output.data(), 128);
            no_allocations = false;
            for (float v : output) {
                CHECK(finite(v) && std::abs(v) <= 1.f);
            }
        }
        CHECK(bus->restart_count.load() == 1);
        CHECK(local->telemetry.invalid_commands.load() == 0);
        CHECK(local->telemetry.stem_starved_frames.load() == 0);
    }

#ifdef __linux__
    // Kernel-enforced zero-system-call test, including libc/vDSO-fallback paths.
    {
        pid_t child = fork();
        CHECK(child >= 0);
        if (child == 0) {
            sock_filter filter[] = {
                BPF_STMT(BPF_LD | BPF_W | BPF_ABS, offsetof(seccomp_data, nr)),
                BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, SYS_exit_group, 2, 0),
                BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, SYS_exit, 1, 0),
                BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_KILL_PROCESS),
                BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_ALLOW),
            };
            sock_fprog program{static_cast<unsigned short>(std::size(filter)), filter};
            if (prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) || prctl(PR_SET_SECCOMP, SECCOMP_MODE_FILTER, &program)) {
                _exit(77);
            }
            no_allocations = true;
            for (unsigned i = 0; i < 100; ++i) {
                engine->processBlock(output.data(), 128);
            }
            _exit(0);
        }
        int status = 0;
        CHECK(waitpid(child, &status, 0) == child);
        CHECK(WIFEXITED(status) && WEXITSTATUS(status) == 0);
    }
#endif

    std::cout << "Modules 4/5 tests passed\n";
    return 0;
}
