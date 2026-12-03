// Pinned single-header dependency; all backend/decoder setup happens before RT.
#define MA_NO_ENGINE
#define MA_NO_RESOURCE_MANAGER
#define MA_NO_NODE_GRAPH
#define MA_NO_ENCODING
#define MA_NO_GENERATION
#define MA_NO_FLAC
#define MA_NO_MP3

#ifdef __linux__
#define MA_ENABLE_ALSA
#elif defined(__APPLE__)
#define MA_ENABLE_COREAUDIO
#else
#define MA_ENABLE_NULL
#endif

#define MINIAUDIO_IMPLEMENTATION
#include "third_party/miniaudio.h"

#include "audio_engine.hpp"
#include "hardware_clock.hpp"
#include "rt_startup.hpp"
#include "stem_worker.hpp"
#include "wav_writer.hpp"

#include <charconv>
#include <csignal>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <memory>
#include <vector>

using namespace cv_daw;

namespace {

volatile sig_atomic_t running = 1;

void stop(int) {
    running = 0;
}

std::vector<float> load_wav(const char* path, uint64_t max_frames) {
    ma_decoder decoder;
    auto config = ma_decoder_config_init(ma_format_f32, 2, sample_rate);
    if (ma_decoder_init_file(path, &config, &decoder) != MA_SUCCESS) {
        throw std::runtime_error(std::string("cannot decode WAV: ") + path);
    }
    struct Close {
        ma_decoder* p;
        ~Close() { ma_decoder_uninit(p); }
    } close{&decoder};

    ma_uint64 frames = 0;
    if (ma_decoder_get_length_in_pcm_frames(&decoder, &frames) != MA_SUCCESS
        || !frames
        || frames > max_frames) {
        throw std::runtime_error("WAV length invalid/too large");
    }

    std::vector<float> data(size_t(frames) * 2);
    ma_uint64 read = 0;
    ma_result result = ma_decoder_read_pcm_frames(&decoder, data.data(), frames, &read);
    if ((result != MA_SUCCESS && result != MA_AT_END) || read != frames) {
        throw std::runtime_error("WAV decode truncated");
    }

    for (float& x : data) {
        if (!finite(x)) {
            throw std::runtime_error("WAV contains NaN/Inf");
        }
        x = std::clamp(x, -1.f, 1.f);
    }
    return data;
}

struct Assets {
    static constexpr unsigned kit_count = 6;

    Wavetables tables;
    std::array<std::vector<float>, 4> samples;
    std::array<std::array<std::vector<float>, 4>, kit_count> kits;

    static void build_kit(std::array<std::vector<float>, 4>& out, unsigned kit_id, uint32_t seed) {
        uint32_t rng = seed;
        for (auto& data : out) {
            data.resize(24000 * 2);
        }

        double kick_phase = 0.0;
        double prev_noise = 0.0;
        double snare_hp = 0.0;
        double snare_lp = 0.0;
        double hat_hp = 0.0;
        double hat_lp = 0.0;
        double click_lp = 0.0;

        // Per-genre studio drum parameters (punchy, full-bodied transient weight across all 6 kits):
        //   0: House 909, 1: Lo-Fi Boom-Bap, 2: Latin/Afro,
        //   3: 80s Synthwave, 4: Liquid DnB, 5: Warm Acoustic Maple Kit
        constexpr double k_lo[6]   = { 48.0,  47.0,  52.0,  52.0,  56.0, 48.0};
        constexpr double k_hi[6]   = {145.0, 105.0, 110.0, 150.0, 160.0, 115.0};
        constexpr double k_dec[6]  = { 13.0,  11.5,  14.0,  12.0,  19.0, 12.5};
        constexpr double k_drv[6]  = { 1.85,  1.65,  1.60,  1.90,  1.95, 1.65};
        constexpr double s_f[6]    = {190.0, 180.0, 380.0, 210.0, 235.0, 195.0};
        constexpr double s_dec[6]  = { 20.0,  22.0,  28.0,  11.0,  25.0, 20.0};
        constexpr double s_lp_a[6] = { 0.56,  0.38,  0.46,  0.58,  0.60, 0.48};
        constexpr double h_dec[6]  = { 42.0,  36.0,  50.0,  40.0,  52.0, 38.0};
        constexpr double h_lp_a[6] = { 0.62,  0.42,  0.52,  0.64,  0.66, 0.52};

        for (unsigned n = 0; n < 24000; ++n) {
            double t = double(n) / sample_rate;
            double ramp = std::min(1.0, t / 0.00055);  // Smooth half-millisecond onset.

            rng ^= rng << 13;
            rng ^= rng >> 17;
            rng ^= rng << 5;
            double noise = double(rng) / UINT32_MAX * 2.0 - 1.0;

            double prev_n = prev_noise;
            prev_noise = noise;
            double hp1 = noise - 0.84 * prev_n;
            click_lp += 0.46 * (hp1 - click_lp);
            snare_hp = 0.90 * (snare_hp + noise - prev_n);
            snare_lp += s_lp_a[kit_id] * (snare_hp - snare_lp);
            hat_hp = 0.72 * (hat_hp + hp1);
            hat_lp += h_lp_a[kit_id] * (hat_hp - hat_lp);

            // Studio Kick with chest-thumping sub body + upper-bass knock + crisp beater click
            kick_phase += 2.0 * std::numbers::pi * (k_lo[kit_id] + k_hi[kit_id] * std::exp(-63.0 * t)) / sample_rate;
            double kick_body = std::sin(kick_phase) * std::exp(-0.84 * k_dec[kit_id] * t);
            double kick_punch = 0.44 * std::sin(2.0 * std::numbers::pi * 126.0 * t) * std::exp(-43.0 * t);
            double click_amt = (kit_id == 1 ? 0.38 : 0.51);
            double beater = click_amt * (0.72 * click_lp + 0.28 * hp1) * std::exp(-220.0 * t);
            double kick = ramp
                * (kit_id == 5 ? 0.90 : 0.96)
                * std::tanh(k_drv[kit_id] * (kick_body + kick_punch + beater));

            // Punchy Snare / Clap / Acoustic Wood Snare tailored to genre
            double snare = 0.0;
            if (kit_id == 0) {
                // House layered 909 snare + clap crack
                double clap_env = std::exp(-20.0 * t)
                    + (t > 0.010 ? 0.62 * std::exp(-22.0 * (t - 0.010)) : 0.0)
                    + (t > 0.020 ? 0.42 * std::exp(-24.0 * (t - 0.020)) : 0.0);
                double body = 0.34 * std::sin(2.0 * std::numbers::pi * 190.0 * t) * std::exp(-20.0 * t);
                snare = ramp * 0.92 * std::tanh(1.45 * (body + 0.78 * snare_lp * clap_env));
            } else if (kit_id == 2) {
                // Latin punchy timbale / conga-snare crack
                double wood = (0.60 * std::sin(2.0 * std::numbers::pi * 380.0 * t)
                             + 0.40 * std::sin(2.0 * std::numbers::pi * 790.0 * t)) * std::exp(-28.0 * t);
                snare = ramp * 0.90 * std::tanh(1.40 * (wood + 0.48 * snare_lp * std::exp(-30.0 * t)));
            } else if (kit_id == 3) {
                // 80s Synthwave big gated snare
                double gate = (t < 0.175) ? 1.0 : std::exp(-45.0 * (t - 0.175));
                double body = 0.42 * std::sin(2.0 * std::numbers::pi * 210.0 * t) * std::exp(-15.0 * t);
                snare = ramp * 0.94 * std::tanh(1.50 * (body + 0.74 * snare_lp * std::exp(-s_dec[kit_id] * t)) * gate);
            } else if (kit_id == 5) {
                // Acoustic Maple Studio Snare (warm 195 Hz shell + crisp snare wires!)
                double shell = (0.48 * std::sin(2.0 * std::numbers::pi * 195.0 * t)
                              + 0.24 * std::sin(2.0 * std::numbers::pi * 330.0 * t)) * std::exp(-22.0 * t);
                snare = ramp * 0.88 * std::tanh(1.42 * (shell + 0.66 * snare_lp * std::exp(-21.0 * t)));
            } else {
                // Lo-Fi (1) fat snare & DnB (4) crisp breakbeat crack
                double body = 0.44 * std::sin(2.0 * std::numbers::pi * s_f[kit_id] * t) * std::exp(-22.0 * t);
                snare = ramp * 0.92 * std::tanh(1.50 * (body + 0.75 * snare_lp * std::exp(-s_dec[kit_id] * t)));
            }

            // Add a brief wire snap and a damped rim mode before bounding sample peaks.
            double snap = (0.44 * click_lp + 0.13 * std::sin(2.0 * std::numbers::pi * 920.0 * t))
                * std::exp(-130.0 * t);
            snare = 0.97 * std::tanh(1.34 * snare + ramp * snap);

            // Crisp Studio Hi-Hat / Shaker with metallic air
            double metal = 0.48 * std::sin(2.0 * std::numbers::pi * 3620.0 * t) * std::sin(2.0 * std::numbers::pi * 5170.0 * t)
                         + 0.38 * std::sin(2.0 * std::numbers::pi * 6810.0 * t);
            double hat_mix = (kit_id == 2) ? (0.80 * hat_lp + 0.22 * metal) : (0.52 * hat_lp + 0.44 * metal);
            double hat = ramp * std::tanh(1.40 * hat_mix + 0.25 * hp1 * std::exp(-140.0 * t)) * std::exp(-h_dec[kit_id] * t) * 0.95;

            // Warm minor-9th chord stab
            double stab = ramp * (
                  std::sin(2.0 * std::numbers::pi * 523.25 * t)
                + 0.7 * std::sin(2.0 * std::numbers::pi * 622.25 * t)
                + 0.6 * std::sin(2.0 * std::numbers::pi * 783.99 * t)
                + 0.5 * std::sin(2.0 * std::numbers::pi * 1174.66 * t)
            ) * std::exp(-7.5 * t) * 0.30;

            std::array<float, 4> value{float(kick), float(snare), float(hat), float(stab)};
            for (unsigned j = 0; j < 4; ++j) {
                out[j][2 * n] = value[j];
                out[j][2 * n + 1] = value[j];
            }
        }
    }

    Assets() {
        for (unsigned k = 0; k < kit_count; ++k) {
            build_kit(kits[k], k, 1234567u + k * 97531u);
        }
        samples = kits[0];  // Default kit: House 909
    }

    std::array<SampleView, 4> views() const {
        std::array<SampleView, 4> result{};
        for (unsigned i = 0; i < 4; ++i) {
            result[i] = {samples[i].data(), uint32_t(samples[i].size() / 2), 2};
        }
        return result;
    }

    std::array<std::array<SampleView, 4>, kit_count> kit_views() const {
        std::array<std::array<SampleView, 4>, kit_count> result{};
        for (unsigned k = 0; k < kit_count; ++k) {
            for (unsigned i = 0; i < 4; ++i) {
                result[k][i] = {kits[k][i].data(), uint32_t(kits[k][i].size() / 2), 2};
            }
        }
        return result;
    }
};

struct LiveTap {
    SpscQueue<Stereo, 131072> fifo;  // ~2.73 s preallocated lock-free buffer
    std::atomic<bool> stop{false};
    std::atomic<uint64_t> dropped{0};
    std::thread writer;

    void start(const char* path) {
        auto wav = std::make_shared<WavWriter>(path);
        writer = std::thread([this, wav] {
            std::array<float, 1024 * 2> chunk{};
            while (!stop.load(std::memory_order_acquire) || fifo.size_for_producer() > 0) {
                unsigned n = 0;
                Stereo s{};
                while (n < 1024 && fifo.try_pop(s)) {
                    chunk[2 * n] = s.l;
                    chunk[2 * n + 1] = s.r;
                    ++n;
                }
                if (n) {
                    wav->write(chunk.data(), n);
                } else {
                    std::this_thread::sleep_for(std::chrono::milliseconds(5));
                }
            }
        });
    }

    void finish() {
        stop.store(true, std::memory_order_release);
        if (writer.joinable()) {
            writer.join();
        }
    }

    ~LiveTap() {
        finish();
    }
};

#ifdef __linux__
struct LinuxAudio {
    int cpu = 1;
    int priority = 90;
    bool lock_memory = false;
};

int bounded_integer(std::string_view input, int minimum, int maximum) {
    int value = 0;
    const auto end = input.data() + input.size();
    const auto [parsed, error] = std::from_chars(input.data(), end, value);
    if (error != std::errc{} || parsed != end || value < minimum || value > maximum) {
        throw std::runtime_error("Valor fuera de rango: " + std::string(input));
    }
    return value;
}
#endif

struct Runtime {
    AudioEngine* engine = nullptr;
    SharedMemory* shared = nullptr;
    LiveTap* tap = nullptr;
    std::atomic<int> startup_error{0};
    std::atomic<int> backend_error{0};
    bool profile = false;
    bool strict_rt = false;
#ifdef __linux__
    LinuxAudio linux_audio;
    ma_snd_pcm_writei_proc original_write = nullptr;
    ma_snd_pcm_poll_descriptors_revents_proc original_poll = nullptr;
    ma_snd_pcm_state_proc pcm_state = nullptr;
#endif
    uint64_t tick_frequency = 0;
    uint64_t render_over_budget = 0;
    uint64_t calls = 0;
    uint64_t sum_ticks = 0;
    uint64_t max_ticks = 0;
    ma_result (*original_start)(ma_device*) = nullptr;
};

void data_callback(ma_device* device, void* output, const void*, ma_uint32 frames) {
    auto& runtime = *static_cast<Runtime*>(device->pUserData);
    flush_subnormals();
    const auto begin = runtime.profile ? hardware_ticks() : 0;

    // Render in DSP-sized chunks within the device-provided buffer.
    auto* out = static_cast<float*>(output);
    for (ma_uint32 offset = 0; offset < frames; offset += block_frames) {
        runtime.engine->processBlock(out + 2 * offset, std::min(block_frames, frames - offset));
    }

    if (runtime.tap) {
        for (ma_uint32 i = 0; i < frames; ++i) {
            if (!runtime.tap->fifo.try_push({out[2 * i], out[2 * i + 1]})) {
                runtime.tap->dropped.fetch_add(1, std::memory_order_relaxed);
            }
        }
    }

    if (runtime.profile) {
        uint64_t elapsed = hardware_ticks() - begin;
        ++runtime.calls;
        if (runtime.tick_frequency && elapsed > frames * runtime.tick_frequency / sample_rate) {
            ++runtime.render_over_budget;
        }
        runtime.sum_ticks += elapsed;
        runtime.max_ticks = std::max(runtime.max_ticks, elapsed);
        auto& t = runtime.shared->telemetry;
        t.callback_count.store(runtime.calls, std::memory_order_relaxed);
        t.callback_sum_ticks.store(runtime.sum_ticks, std::memory_order_relaxed);
        t.callback_max_ticks.store(runtime.max_ticks, std::memory_order_relaxed);
    }
}

#ifdef __linux__
ma_result start_backend(ma_device* device) {
    auto& r = *static_cast<Runtime*>(device->pUserData);
    int error = initialize_audio_thread(r.linux_audio.cpu, r.linux_audio.priority);
    r.startup_error.store(error, std::memory_order_release);
    if (error && r.strict_rt) {
        return MA_ERROR;
    }
    return r.original_start ? r.original_start(device) : MA_SUCCESS;
}

// miniaudio normally recovers EPIPE internally. Intercept that recovery request
// and fail the stream so an underrun can never masquerade as a passing run.
Runtime* active_runtime = nullptr;  // Set before start; cleared after device stop.

int fail_recovery(ma_snd_pcm_t*, int error, int) {
    return error;
}

void record_alsa_error(Runtime& runtime, int error) {
    int expected = 0;
    if (runtime.backend_error.compare_exchange_strong(expected, error, std::memory_order_acq_rel)
        && error == -EPIPE) {
        runtime.shared->telemetry.xruns.fetch_add(1, std::memory_order_relaxed);
    }
}

ma_snd_pcm_sframes_t checked_write(ma_snd_pcm_t* pcm, const void* buffer, ma_snd_pcm_uframes_t frames) {
    auto& runtime = *active_runtime;
    auto result = runtime.original_write(pcm, buffer, frames);
    if (result == -EINTR) {
        return -EAGAIN;
    }
    if (result < 0 && result != -EAGAIN) {
        record_alsa_error(runtime, int(result));
    }
    return result;
}

int checked_poll(ma_snd_pcm_t* pcm, pollfd* descriptors, unsigned count, unsigned short* events) {
    auto& runtime = *active_runtime;
    int result = runtime.original_poll(pcm, descriptors, count, events);
    if (result >= 0 && (*events & (POLLERR | POLLHUP | POLLNVAL))) {
        const auto state = runtime.pcm_state(pcm);
        result = state == MA_SND_PCM_STATE_XRUN ? -EPIPE : -EIO;
    }
    if (result < 0) {
        record_alsa_error(runtime, result);
    }
    return result;
}
#endif

struct Context {
    ma_context value{};
    bool initialized = false;
    ~Context() {
        if (initialized) {
            ma_context_uninit(&value);
        }
    }
};

struct Device {
    ma_device value{};
    bool initialized = false;
    ~Device() {
        if (initialized) {
            ma_device_uninit(&value);
        }
    }
};

struct Unlock {
    bool locked = false;
    ~Unlock() {
        if (locked) {
            munlockall();
        }
    }
};

}  // namespace

int main(int argc, char** argv) {
    try {
        signal(SIGINT, stop);
        signal(SIGTERM, stop);

        const char* render_path = nullptr;
        const char* live_record_path = nullptr;
        const char* alsa_device = nullptr;
        bool demo = false;
        bool profile = false;
        bool performance = false;
        bool stretch_stems = false;
        bool strict_alsa = false;
        bool strict_rt = false;
        double seconds = 0.0;
        const char* sample_paths[4]{};
        const char* stem_paths[4]{};
        double source_bpm = 120.0;
        double initial_bpm = 120.0;
        unsigned offline_blocks = 0;
        unsigned period_frames = block_frames;
        unsigned alsa_periods = 2;
#ifdef __linux__
        LinuxAudio linux_audio;
#endif

        for (int i = 1; i < argc; ++i) {
            std::string option = argv[i];
            if (option == "--render" && i + 1 < argc) {
                render_path = argv[++i];
            } else if (option == "--live-record" && i + 1 < argc) {
                live_record_path = argv[++i];
            } else if (option == "--alsa-device" && i + 1 < argc) {
                alsa_device = argv[++i];
            } else if (option == "--period-frames" && i + 1 < argc) {
                period_frames = unsigned(std::stoul(argv[++i]));
                if (period_frames < block_frames || period_frames > 1024 || (period_frames % block_frames) != 0) {
                    throw std::runtime_error("period-frames must be a multiple of 128 in [128..1024]");
                }
            } else if (option == "--alsa-periods" && i + 1 < argc) {
                alsa_periods = unsigned(std::stoul(argv[++i]));
                if (alsa_periods < 2 || alsa_periods > 8) {
                    throw std::runtime_error("alsa-periods must be in [2..8]");
                }
            } else if (option == "--strict-alsa") {
                strict_alsa = true;
            } else if (option == "--strict-rt") {
                strict_rt = true;
            } else if (option == "--seconds" && i + 1 < argc) {
                seconds = std::stod(argv[++i]);
                if (!(seconds > 0.0 && seconds <= 3600.0)) {
                    throw std::runtime_error("seconds fuera de rango");
                }
            } else if (option == "--performance" && i + 1 < argc) {
                performance = true;
                initial_bpm = std::stod(argv[++i]);
                bool non_finite = (std::bit_cast<uint64_t>(initial_bpm) & 0x7ff0000000000000ull) == 0x7ff0000000000000ull;
                if (non_finite || initial_bpm < 60.0 || initial_bpm > 200.0) {
                    throw std::runtime_error("performance BPM must be 60..200");
                }
            } else if (option == "--stretch-stems") {
                stretch_stems = true;
#ifdef __linux__
            } else if (option == "--period" && i + 1 < argc) {
                period_frames = bounded_integer(argv[++i], 32, 4096);
            } else if (option == "--periods" && i + 1 < argc) {
                alsa_periods = bounded_integer(argv[++i], 2, 16);
            } else if (option == "--audio-cpu" && i + 1 < argc) {
                linux_audio.cpu = bounded_integer(argv[++i], 0, CPU_SETSIZE - 1);
            } else if (option == "--fifo-priority" && i + 1 < argc) {
                linux_audio.priority = bounded_integer(argv[++i], 1, 99);
            } else if (option == "--mlock") {
                linux_audio.lock_memory = true;
#endif
            } else if (option == "--demo") {
                demo = true;
            } else if (option == "--profile") {
                profile = true;
            } else if (option == "--offline" && i + 1 < argc) {
                offline_blocks = unsigned(std::stoul(argv[++i]));
            } else if (option == "--samples" && i + 4 < argc) {
                for (auto& p : sample_paths) {
                    p = argv[++i];
                }
            } else if (option == "--stems" && i + 5 < argc) {
                source_bpm = std::stod(argv[++i]);
                for (auto& p : stem_paths) {
                    p = argv[++i];
                }
            } else {
                throw std::runtime_error(
                    "usage: cv-daw-engine [--performance BPM] [--samples kick.wav snare.wav hat.wav stab.wav] "
                    "[--stems BPM drums.wav bass.wav vocals.wav other.wav] [--stretch-stems] [--offline BLOCKS]"
                );
            }
        }

        if ((std::bit_cast<uint64_t>(source_bpm) & 0x7ff0000000000000ull) == 0x7ff0000000000000ull) {
            throw std::runtime_error("source BPM must be finite");
        }

        auto assets = std::make_unique<Assets>();
        for (unsigned i = 0; i < 4; ++i) {
            if (sample_paths[i]) {
                assets->samples[i] = load_wav(sample_paths[i], sample_rate * 15);
                assets->kits[0][i] = assets->samples[i];
            }
        }
        auto kit_views = assets->kit_views();

        SharedMemoryMapping mapping(true);
        auto& shared = mapping.get();
        auto stems = std::make_unique<StemBus>();
        shared.controls.target_bpm.store(float(initial_bpm));
        stems->requested_bpm.store(float(initial_bpm));

        std::unique_ptr<StemWorker> worker;
        if (stem_paths[0]) {
            if (!performance) {
                initial_bpm = source_bpm;
                shared.controls.target_bpm.store(float(initial_bpm));
                stems->requested_bpm.store(float(initial_bpm));
            }
            std::array<std::vector<float>, 4> data;
            for (unsigned i = 0; i < 4; ++i) {
                data[i] = load_wav(stem_paths[i], uint64_t(sample_rate) * 60 * 15);
            }
            bool use_fixed = !stretch_stems && (std::abs(source_bpm - initial_bpm) <= 0.25);
            worker = std::make_unique<StemWorker>(
                *stems, std::move(data), source_bpm, initial_bpm, use_fixed
            );
            worker->wait_for_prebuffer();
        }

        auto engine = std::make_unique<AudioEngine>(
            shared, assets->tables, assets->views(), *stems, performance, &kit_views
        );

        if (demo) {
            shared.header.producer_claim.store(uint32_t(getpid()), std::memory_order_release);
        }

        uint64_t last_demo_beat = UINT64_MAX;
        auto demo_step = [&] {
            // Deterministic DSP audition, separate from Python's expressive composer.
            uint64_t frame = shared.telemetry.total_samples_rendered.load(std::memory_order_acquire);
            constexpr unsigned beat = sample_rate;
            if (frame / beat != last_demo_beat) {
                last_demo_beat = frame / beat;
                constexpr unsigned chords[][3] = {
                    {48, 51, 55}, {56, 60, 63}, {53, 56, 60}, {55, 58, 62},
                };
                const auto& chord = chords[(frame / (beat * 4)) % 4];
                for (unsigned note : chord) {
                    shared.commands.try_push({LimbID::L_ARM, EventType::NOTE_ON, uint8_t(note), 0, 0.45f, frame});
                }
            }
        };

        if (offline_blocks || render_path) {
            // Functional IPC harness, explicitly not hardware/RT qualification.
            shared.header.ready.store(1, std::memory_order_release);
            flush_subnormals();
            std::array<float, block_frames * 2> out{};
            std::unique_ptr<WavWriter> wav;
            if (render_path) {
                wav = std::make_unique<WavWriter>(render_path);
            }

            unsigned blocks = offline_blocks
                ? offline_blocks
                : unsigned(std::ceil((seconds > 0.0 ? seconds : 8.0) * sample_rate / block_frames));
            uint64_t max_ticks = 0;
            uint64_t sum_ticks = 0;
            auto frequency = hardware_frequency();
            std::cout << "offline-ready" << std::endl;

            auto deadline = std::chrono::steady_clock::now();
            for (unsigned i = 0; i < blocks && running; ++i) {
                if (demo) {
                    demo_step();
                }
                auto begin = hardware_ticks();
                engine->processBlock(out.data(), block_frames);
                auto elapsed = hardware_ticks() - begin;
                sum_ticks += elapsed;
                max_ticks = std::max(max_ticks, elapsed);
                if (wav) {
                    wav->write(out.data(), block_frames);
                }
                if (offline_blocks) {
                    deadline += std::chrono::nanoseconds(2666667);
                    std::this_thread::sleep_until(deadline);
                }
            }

            if (frequency) {
                std::cout << "offline DSP mean_us=" << (1e6 * sum_ticks / frequency / blocks)
                          << " max_us=" << (1e6 * max_ticks / frequency) << std::endl;
            }
            shared.header.ready.store(0, std::memory_order_release);
            std::cout << "offline frames=" << engine->total_samples_rendered()
                      << " commands=" << shared.telemetry.commands_consumed.load() << '\n';
            return 0;
        }

#if !defined(__linux__) && !defined(__APPLE__)
        throw std::runtime_error("Backend no disponible en esta plataforma");
#else
        Context context;
#ifdef __APPLE__
        ma_backend backend = ma_backend_coreaudio;
#else
        ma_backend backend = ma_backend_alsa;
#endif
        auto context_config = ma_context_config_init();
#ifdef __linux__
        context_config.threadPriority = ma_thread_priority_normal;
#endif
        if (ma_context_init(&backend, 1, &context_config, &context.value) != MA_SUCCESS) {
            throw std::runtime_error("Audio context initialization failed");
        }
        context.initialized = true;

        Runtime runtime;
        runtime.engine = engine.get();
        runtime.shared = &shared;
        runtime.profile = profile;
        runtime.strict_rt = strict_rt;

        std::unique_ptr<LiveTap> live_tap;
        if (live_record_path) {
            live_tap = std::make_unique<LiveTap>();
            live_tap->start(live_record_path);
            runtime.tap = live_tap.get();
        }
        runtime.tick_frequency = hardware_frequency();
        shared.telemetry.counter_frequency.store(runtime.tick_frequency);

        auto config = ma_device_config_init(ma_device_type_playback);
#ifdef __linux__
        ma_device_id id{};
        const char* dev_name = alsa_device ? alsa_device : (strict_alsa ? "hw:0,0" : "default");
        if (!*dev_name || std::strlen(dev_name) >= sizeof(id.alsa)) {
            throw std::runtime_error("ALSA device name is empty or too long");
        }
        std::strcpy(id.alsa, dev_name);
        config.playback.pDeviceID = &id;
        config.playback.shareMode = strict_alsa ? ma_share_mode_exclusive : ma_share_mode_shared;
        config.alsa.noMMap = strict_alsa ? MA_TRUE : MA_FALSE;
        config.alsa.noAutoFormat = strict_alsa ? MA_TRUE : MA_FALSE;
        config.alsa.noAutoChannels = strict_alsa ? MA_TRUE : MA_FALSE;
        config.alsa.noAutoResample = strict_alsa ? MA_TRUE : MA_FALSE;
#else
        (void)alsa_device;
        (void)strict_alsa;
#endif
        config.playback.format = ma_format_f32;
        config.playback.channels = 2;
        config.sampleRate = sample_rate;
        config.periodSizeInFrames = period_frames;
        config.periods = alsa_periods;
#ifdef __linux__
        config.noFixedSizedCallback = MA_TRUE;
#endif
        config.performanceProfile = ma_performance_profile_low_latency;
        config.dataCallback = data_callback;
        config.pUserData = &runtime;
        config.noClip = MA_TRUE;
        config.noPreSilencedOutputBuffer = MA_TRUE;
        config.noDisableDenormals = MA_TRUE;

        Device device;
        if (ma_device_init(&context.value, &config, &device.value) != MA_SUCCESS) {
            throw std::runtime_error("Audio device initialization failed");
        }
        device.initialized = true;

#ifdef __linux__
        const auto& playback = device.value.playback;
        if (strict_alsa
            && (playback.internalSampleRate != sample_rate
                || playback.internalChannels != 2
                || playback.internalPeriodSizeInFrames != period_frames
                || playback.internalPeriods != alsa_periods)) {
            throw std::runtime_error("ALSA negotiated incompatible geometry");
        }
        runtime.linux_audio = linux_audio;
        if (strict_alsa || performance) {
            runtime.original_write = reinterpret_cast<ma_snd_pcm_writei_proc>(context.value.alsa.snd_pcm_writei);
            runtime.original_poll = reinterpret_cast<ma_snd_pcm_poll_descriptors_revents_proc>(
                context.value.alsa.snd_pcm_poll_descriptors_revents);
            runtime.pcm_state = reinterpret_cast<ma_snd_pcm_state_proc>(context.value.alsa.snd_pcm_state);
            context.value.alsa.snd_pcm_poll_descriptors_revents = reinterpret_cast<ma_proc>(checked_poll);
            context.value.alsa.snd_pcm_writei = reinterpret_cast<ma_proc>(checked_write);
        }
        runtime.original_start = context.value.callbacks.onDeviceStart;
        context.value.callbacks.onDeviceStart = start_backend;
        active_runtime = &runtime;
        if (strict_alsa) {
            context.value.alsa.snd_pcm_recover = reinterpret_cast<ma_proc>(fail_recovery);
        }
#endif

        signal(SIGINT, stop);
        signal(SIGTERM, stop);

        // Touch/warm DSP storage before locking; rebuild clock/voices before going live.
        {
            auto warm_shared = std::make_unique<SharedMemory>();
            auto warm_stems = std::make_unique<StemBus>();
            auto warm_engine = std::make_unique<AudioEngine>(
                *warm_shared, assets->tables, assets->views(), *warm_stems, false, &kit_views
            );
            std::array<float, block_frames * 2> warm{};
            warm_engine->processBlock(warm.data(), block_frames);
        }

#ifdef __linux__
        Unlock memory;
        const int error = lock_process_memory();
        if (error) {
            if (strict_rt || linux_audio.lock_memory) {
                throw std::runtime_error(std::string("mlockall: ") + std::strerror(error));
            }
            std::cerr << "warning: mlockall skipped (" << std::strerror(error)
                      << "); run with RT limits or --strict-rt for qualification\n";
        } else {
            memory.locked = true;
        }
#endif

        ma_result start_result = ma_device_start(&device.value);
        if (start_result != MA_SUCCESS) {
            int startup = runtime.startup_error.load();
            throw std::runtime_error(
                std::string("audio start: ") + (startup ? std::strerror(startup) : ma_result_description(start_result))
            );
        }
#ifdef __linux__
        if (int rt_warn = runtime.startup_error.load(); rt_warn != 0 && !strict_rt) {
            std::cerr << "warning: SCHED_FIFO/affinity skipped (" << std::strerror(rt_warn)
                      << "); audio running in standard priority\n";
        }
#endif

        shared.header.ready.store(1, std::memory_order_release);
        std::cout << "audio-ready backend=" << (backend == ma_backend_coreaudio ? "CoreAudio" : "ALSA")
                  << " rate=" << device.value.sampleRate
                  << " callback_frames=" << period_frames
                  << " voices_per_limb=" << voices_per_limb
                  << " device_rate=" << device.value.playback.internalSampleRate
                  << " device_channels=" << device.value.playback.internalChannels
                  << " device_format=" << ma_get_format_name(device.value.playback.internalFormat)
                  << " period_frames=" << device.value.playback.internalPeriodSizeInFrames
                  << " periods=" << device.value.playback.internalPeriods << std::endl;

        auto until = std::chrono::steady_clock::now() + std::chrono::milliseconds(int64_t(seconds * 1000));
        while (running
               && ma_device_is_started(&device.value)
               && !runtime.backend_error.load(std::memory_order_acquire)
               && !(worker && worker->failed())) {
            if (seconds > 0.0 && std::chrono::steady_clock::now() >= until) {
                break;
            }
            if (demo) {
                demo_step();
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(demo ? 1 : 100));
        }

        bool unexpected_stop = running && !ma_device_is_started(&device.value);
        shared.header.ready.store(0, std::memory_order_release);
        ma_device_stop(&device.value);

        if (live_tap) {
            live_tap->finish();
            if (live_tap->dropped.load()) {
                std::cerr << "live_tap_dropped=" << live_tap->dropped.load() << '\n';
            }
        }
#ifdef __linux__
        active_runtime = nullptr;
#endif

        auto& t = shared.telemetry;
        if (profile && t.counter_frequency.load() && runtime.calls) {
            std::cout << "callback_mean_us=" << (1e6 * runtime.sum_ticks / t.counter_frequency.load() / runtime.calls)
                      << " callback_max_us=" << (1e6 * runtime.max_ticks / t.counter_frequency.load())
                      << " callback_count=" << runtime.calls
                      << " render_over_budget=" << runtime.render_over_budget << std::endl;
        }
        std::cout << "frames=" << t.total_samples_rendered.load()
                  << " consumed=" << t.commands_consumed.load()
                  << " drops=" << t.producer_drops.load()
                  << " xruns=" << t.xruns.load()
                  << " late=" << t.late_commands.load()
                  << " pending_full=" << t.scheduler_overflows.load()
                  << " stem_starved=" << t.stem_starved_frames.load() << '\n';

        const int backend_error = runtime.backend_error.load();
        if (backend_error) {
            std::cerr << "ALSA: " << std::strerror(-backend_error) << '\n';
        } else if (unexpected_stop) {
            std::cerr << "El dispositivo de audio se detuvo\n";
        }
        return (unexpected_stop || backend_error || (worker && worker->failed())) ? 2 : 0;
#endif
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
