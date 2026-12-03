#pragma once

#include "audio_engine.hpp"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <thread>
#include <vector>

#ifdef __linux__
#include <pthread.h>
#include <sched.h>
#endif

#ifdef CV_DAW_WITH_RUBBERBAND
#include <rubberband/RubberBandStretcher.h>
#endif

namespace cv_daw {

// All four decoded stem arrays are stored compactly in int16 (4x lower RAM for STM32MP257F-DK).
// Supports fixed-tempo streaming, optional Rubber Band, AND a zero-dependency phase-locked
// 4-stem WSOLA real-time time-stretcher (preserving key & phase coherence across macOS + Cortex-A35).
class StemWorker {
    static constexpr float inv_i16 = 1.f / 32767.f;
    static constexpr size_t wsola_win = 1024;
    static constexpr size_t wsola_hop = 512;
    static constexpr int wsola_search = 160;

    StemBus& bus_;
    std::array<std::vector<int16_t>, 4> pcm16_;
    size_t total_frames_ = 0;
    std::atomic<bool> stop_{false};
    std::atomic<bool> failed_{false};
    std::thread worker_;
    double source_bpm_;
    bool fixed_tempo_;

    std::array<float, wsola_win> hann_{};
    std::array<Stereo, wsola_hop> overlap_tail_[4]{};
    std::array<float, wsola_hop> tail_mono_{};

    inline Stereo read_frame(unsigned stem_idx, size_t frame_idx) const noexcept {
        const size_t f = frame_idx % total_frames_;
        const auto& v = pcm16_[stem_idx];
        return {float(v[2 * f]) * inv_i16, float(v[2 * f + 1]) * inv_i16};
    }

    inline float read_mono_sum(size_t frame_idx) const noexcept {
        const size_t f = frame_idx % total_frames_;
        float sum = 0.f;
        for (unsigned s = 0; s < 4; ++s) {
            const auto& v = pcm16_[s];
            sum += float(v[2 * f]) + float(v[2 * f + 1]);
        }
        return sum * (inv_i16 * 0.125f);
    }

    size_t find_best_wsola_start(size_t nominal) const noexcept {
        if (total_frames_ <= wsola_win + size_t(wsola_search) * 2) {
            return nominal % total_frames_;
        }
        int best_delta = 0;
        float best_score = -1e30f;

        auto eval_delta = [&](int delta) -> float {
            size_t base = (nominal + total_frames_ + size_t(delta)) % total_frames_;
            float dot = 0.f;
            float energy = 1e-6f;
            for (size_t i = 0; i < wsola_hop; i += 2) {
                float cand = read_mono_sum(base + i);
                dot += tail_mono_[i] * cand;
                energy += cand * cand;
            }
            return dot / std::sqrt(energy);
        };

        // Coarse search stride 4 across [-wsola_search, +wsola_search].
        for (int d = -wsola_search; d <= wsola_search; d += 4) {
            float sc = eval_delta(d);
            if (sc > best_score) {
                best_score = sc;
                best_delta = d;
            }
        }
        // Fine refinement +-3 around coarse winner.
        int center = best_delta;
        for (int d = center - 3; d <= center + 3; ++d) {
            if (d == center) continue;
            float sc = eval_delta(d);
            if (sc > best_score) {
                best_score = sc;
                best_delta = d;
            }
        }
        return (nominal + total_frames_ + size_t(best_delta)) % total_frames_;
    }

#ifdef CV_DAW_WITH_RUBBERBAND
    using Stretcher = RubberBand::RubberBandStretcher;

    struct Stream {
        std::unique_ptr<Stretcher> stretch;
        std::array<float, 1024> in_l{};
        std::array<float, 1024> in_r{};
        std::array<float, 1024> out_l{};
        std::array<float, 1024> out_r{};
        size_t cursor = 0;
        size_t skip = 0;
    };

    std::array<Stream, 4> streams_;

    void trim(Stream& s) {
        while (s.skip && s.stretch->available() > 0) {
            size_t n = std::min({s.skip, size_t(s.stretch->available()), size_t(1024)});
            float* out[]{s.out_l.data(), s.out_r.data()};
            auto got = s.stretch->retrieve(out, n);
            s.skip -= got;
            if (!got) {
                break;
            }
        }
    }

    void feed(unsigned index) {
        auto& s = streams_[index];
        for (unsigned i = 0; i < 1024; ++i) {
            Stereo st = read_frame(index, s.cursor);
            s.in_l[i] = st.l;
            s.in_r[i] = st.r;
            s.cursor = (s.cursor + 1) % total_frames_;
        }
        const float* in[]{s.in_l.data(), s.in_r.data()};
        s.stretch->process(in, 1024, false);
        trim(s);
    }
#endif

    void reset_overlap_tail(size_t frame_cursor) noexcept {
        for (unsigned s = 0; s < 4; ++s) {
            for (size_t i = 0; i < wsola_hop; ++i) {
                Stereo st = read_frame(s, frame_cursor + i);
                float w = hann_[wsola_hop + i];
                overlap_tail_[s][i] = {st.l * w, st.r * w};
            }
        }
        for (size_t i = 0; i < wsola_hop; ++i) {
            tail_mono_[i] = read_mono_sum(frame_cursor + i);
        }
    }

    void run() noexcept {
#ifdef __linux__
        cpu_set_t cpus;
        CPU_ZERO(&cpus);
        CPU_SET(0, &cpus);
        // Best-effort pin to Core 0 so Core 1 stays isolated for SCHED_FIFO ALSA audio.
        (void)pthread_setaffinity_np(pthread_self(), sizeof(cpus), &cpus);
#endif
        try {
            size_t cursor = 0;
            double analysis_pos = 0.0;
            uint32_t seen_restarts = bus_.restart_count.load(std::memory_order_relaxed);
            double previous_bpm = bus_.requested_bpm.load(std::memory_order_relaxed);
            bool wsola_primed = false;

            while (!stop_.load(std::memory_order_relaxed)) {
                // Handle atomic DJ restart or relative beat-jump requests cleanly.
                uint32_t req_restarts = bus_.restart_count.load(std::memory_order_relaxed);
                if (req_restarts != seen_restarts) {
                    seen_restarts = req_restarts;
                    cursor = 0;
                    analysis_pos = 0.0;
                    wsola_primed = false;
#ifdef CV_DAW_WITH_RUBBERBAND
                    for (auto& s : streams_) {
                        s.cursor = 0;
                    }
#endif
                }
                int64_t seek_delta = bus_.seek_delta_frames.exchange(0, std::memory_order_relaxed);
                if (seek_delta != 0 && total_frames_ > 0) {
                    int64_t len = int64_t(total_frames_);
                    int64_t cur = (int64_t(cursor) + seek_delta) % len;
                    if (cur < 0) cur += len;
                    cursor = size_t(cur);
                    analysis_pos = double(cursor);
                    wsola_primed = false;
#ifdef CV_DAW_WITH_RUBBERBAND
                    for (auto& s : streams_) {
                        s.cursor = cursor;
                    }
#endif
                }

                auto queued = bus_.frames.size_for_producer();
                if (queued >= 4096) {
                    bus_.enabled.store(1, std::memory_order_release);
                    std::this_thread::sleep_for(std::chrono::milliseconds(1));
                    continue;
                }

                if (fixed_tempo_) {
                    for (unsigned i = 0; i < 1024; ++i) {
                        StemFrame frame;
                        for (unsigned j = 0; j < 4; ++j) {
                            frame.stem[j] = read_frame(j, cursor);
                        }
                        if (!bus_.frames.try_push(frame)) {
                            throw std::runtime_error("stem FIFO overflow");
                        }
                        cursor = (cursor + 1) % total_frames_;
                    }
                    continue;
                }

                double bpm = bounded(bus_.requested_bpm.load(std::memory_order_relaxed), 60, 200, float(source_bpm_));
                double ratio_bpm = std::clamp(bpm, previous_bpm - 0.8, previous_bpm + 0.8);
                previous_bpm = ratio_bpm;

#ifdef CV_DAW_WITH_RUBBERBAND
                size_t count = 1024;
                for (unsigned i = 0; i < 4; ++i) {
                    auto& s = streams_[i];
                    s.stretch->setTimeRatio(source_bpm_ / ratio_bpm);
                    trim(s);
                    unsigned iterations = 0;
                    while (s.stretch->available() < 1024 && iterations++ < 32) {
                        feed(i);
                    }
                    count = std::min(count, size_t(std::max(0, s.stretch->available())));
                }
                if (!count) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(1));
                    continue;
                }

                for (auto& s : streams_) {
                    float* out[]{s.out_l.data(), s.out_r.data()};
                    if (s.stretch->retrieve(out, count) != count) {
                        throw std::runtime_error("short stretch retrieve");
                    }
                }

                for (size_t i = 0; i < count; ++i) {
                    StemFrame frame;
                    for (unsigned j = 0; j < 4; ++j) {
                        frame.stem[j] = {streams_[j].out_l[i], streams_[j].out_r[i]};
                    }
                    if (!bus_.frames.try_push(frame)) {
                        throw std::runtime_error("stem FIFO overflow");
                    }
                }
#else
                // Fast-path bit-exact copy whenever requested BPM is within 0.25 BPM of source BPM!
                double speed = ratio_bpm / source_bpm_;
                if (std::abs(speed - 1.0) < 0.0025) {
                    for (unsigned i = 0; i < wsola_hop; ++i) {
                        StemFrame frame;
                        for (unsigned j = 0; j < 4; ++j) {
                            frame.stem[j] = read_frame(j, cursor);
                        }
                        if (!bus_.frames.try_push(frame)) {
                            throw std::runtime_error("stem FIFO overflow");
                        }
                        cursor = (cursor + 1) % total_frames_;
                    }
                    analysis_pos = double(cursor);
                    wsola_primed = false;
                    continue;
                }

                // Zero-dependency Phase-Locked 4-Stem WSOLA (preserves pitch & cross-stem phase!).
                if (!wsola_primed) {
                    reset_overlap_tail(cursor);
                    wsola_primed = true;
                }
                double step_in = double(wsola_hop) * std::clamp(speed, 0.55, 1.80);
                analysis_pos = std::fmod(analysis_pos + step_in, double(total_frames_));
                size_t nominal = size_t(analysis_pos) % total_frames_;
                size_t best_start = find_best_wsola_start(nominal);

                for (size_t i = 0; i < wsola_hop; ++i) {
                    float w_in = hann_[i];
                    StemFrame frame;
                    for (unsigned s = 0; s < 4; ++s) {
                        Stereo cur_st = read_frame(s, best_start + i);
                        frame.stem[s] = {
                            overlap_tail_[s][i].l + cur_st.l * w_in,
                            overlap_tail_[s][i].r + cur_st.r * w_in,
                        };
                    }
                    if (!bus_.frames.try_push(frame)) {
                        throw std::runtime_error("stem FIFO overflow");
                    }
                }

                // Store second half of the chosen grain as the next overlap tail (shared across all 4 stems).
                for (unsigned s = 0; s < 4; ++s) {
                    for (size_t i = 0; i < wsola_hop; ++i) {
                        Stereo st = read_frame(s, best_start + wsola_hop + i);
                        float w_out = hann_[wsola_hop + i];
                        overlap_tail_[s][i] = {st.l * w_out, st.r * w_out};
                    }
                }
                for (size_t i = 0; i < wsola_hop; ++i) {
                    tail_mono_[i] = read_mono_sum(best_start + wsola_hop + i);
                }
                cursor = (best_start + wsola_hop) % total_frames_;
#endif
            }
        } catch (...) {
            failed_.store(true, std::memory_order_release);
        }
    }

public:
    StemWorker(
        StemBus& bus,
        std::array<std::vector<float>, 4> sources,
        double source_bpm,
        double initial_bpm = 120,
        bool fixed_tempo = false
    )
        : bus_(bus),
          source_bpm_(source_bpm),
          fixed_tempo_(fixed_tempo) {
        if (fixed_tempo_ && std::abs(source_bpm - initial_bpm) > 0.25) {
            fixed_tempo_ = false;
        }
        bool non_finite = (std::bit_cast<uint64_t>(source_bpm) & 0x7ff0000000000000ull) == 0x7ff0000000000000ull;
        if (non_finite || source_bpm < 60 || source_bpm > 200) {
            throw std::runtime_error("stem source BPM must be 60..200");
        }
        size_t max_samples = 0;
        for (const auto& data : sources) {
            if (data.empty() || data.size() % 2 != 0) {
                throw std::runtime_error("four non-empty stereo stems required");
            }
            max_samples = std::max(max_samples, data.size());
        }
        total_frames_ = max_samples / 2;

        // Compact float -> int16 conversion (4x RAM reduction for STM32MP257F-DK) + zero-pad minor tail diffs.
        for (unsigned s = 0; s < 4; ++s) {
            pcm16_[s].resize(max_samples, 0);
            const auto& src = sources[s];
            for (size_t i = 0; i < src.size(); ++i) {
                pcm16_[s][i] = int16_t(std::lrint(std::clamp(src[i], -1.f, 1.f) * 32767.f));
            }
            std::vector<float>().swap(sources[s]);
        }

        // Precompute periodic Hann window for WSOLA overlap-add.
        for (size_t i = 0; i < wsola_win; ++i) {
            hann_[i] = 0.5f * (1.f - std::cos(2.f * float(std::numbers::pi) * float(i) / float(wsola_win)));
        }

        if (!fixed_tempo_) {
#ifdef CV_DAW_WITH_RUBBERBAND
            for (auto& s : streams_) {
                s.stretch = std::make_unique<Stretcher>(
                    sample_rate,
                    2,
                    Stretcher::OptionProcessRealTime
                        | Stretcher::OptionThreadingNever
                        | Stretcher::OptionEngineFaster
                        | Stretcher::OptionWindowShort,
                    source_bpm / initial_bpm
                );
                s.stretch->setMaxProcessSize(1024);
                s.skip = s.stretch->getStartDelay();
                size_t pad = s.stretch->getPreferredStartPad();
                const float* zeros[]{s.in_l.data(), s.in_r.data()};
                while (pad) {
                    size_t count = std::min(pad, size_t(1024));
                    s.stretch->process(zeros, count, false);
                    pad -= count;
                }
            }
#endif
        }

        worker_ = std::thread([this] { run(); });
    }

    ~StemWorker() {
        stop_.store(true);
        if (worker_.joinable()) {
            worker_.join();
        }
    }

    bool failed() const noexcept {
        return failed_.load(std::memory_order_acquire);
    }

    void wait_for_prebuffer() {
        for (unsigned i = 0; i < 5000; ++i) {
            if (failed()) {
                throw std::runtime_error("stem worker failed");
            }
            if (bus_.enabled.load(std::memory_order_acquire)) {
                return;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        throw std::runtime_error("stem prebuffer timeout");
    }
};

}  // namespace cv_daw
