#pragma once

#include "ipc_bridge.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <numbers>

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace cv_daw {

inline constexpr uint32_t sample_rate = 48000;
inline constexpr uint32_t block_frames = 128;
inline constexpr uint32_t marimba_preset = 25;
inline constexpr uint32_t max_preset_id = marimba_preset;
#ifndef CV_DAW_VOICES_PER_LIMB
#define CV_DAW_VOICES_PER_LIMB 12
#endif
inline constexpr uint32_t voices_per_limb = CV_DAW_VOICES_PER_LIMB;

inline float bounded(float value, float lo, float hi, float fallback) noexcept {
    return finite(value) ? std::clamp(value, lo, hi) : fallback;
}

struct Stereo {
    float l{};
    float r{};

    Stereo operator+(Stereo b) const noexcept {
        return {l + b.l, r + b.r};
    }
};

inline Stereo apply_pan(Stereo in, float pan) noexcept {
    float p = std::clamp(pan, -1.f, 1.f);
    float left_gain = std::sqrt(0.5f * (1.f - p));
    float right_gain = std::sqrt(0.5f * (1.f + p));
    // Preserve mono center loudness (~1.0 when pan == 0).
    constexpr float norm = 1.41421356f;
    return {in.l * left_gain * norm, in.r * right_gain * norm};
}

class OnePoleSmoother {
    float state_;
    float alpha_;

public:
    OnePoleSmoother() : OnePoleSmoother(0.f, 10.f) {}

    explicit OnePoleSmoother(float initial, float milliseconds = 10.f)
        : state_(initial),
          alpha_(1.f - std::exp(-1.f / (sample_rate * milliseconds * 0.001f))) {}

    float next(float target) noexcept {
        float updated = state_ + alpha_ * (target - state_);
        state_ = (updated == state_) ? target : updated;
        return state_;
    }

    float value() const noexcept {
        return state_;
    }
};

class OnePoleHpf {
    float prev_in_ = 0.f;
    float prev_out_ = 0.f;
    float r_ = 0.975f;

public:
    explicit OnePoleHpf(float hz = 190.f) {
        float rc = 1.f / (2.f * float(std::numbers::pi) * hz);
        float dt = 1.f / float(sample_rate);
        r_ = rc / (rc + dt);
    }

    float next(float in) noexcept {
        float out = r_ * (prev_out_ + in - prev_in_);
        prev_in_ = in;
        prev_out_ = out;
        return out;
    }
};

class Adsr {
    enum class Stage : uint8_t { off, attack, decay, sustain, release };

    Stage stage_ = Stage::off;
    float level_ = 0.f;
    float attack_step_ = 1.f / 144.f;
    float decay_coeff_ = 0.999f;
    float sustain_ = 0.55f;
    float release_coeff_ = 0.9984f;

public:
    void configure(float attack_ms, float decay_ms, float sustain, float release_ms) noexcept {
        float a_samp = std::max(1.f, sample_rate * attack_ms * 0.001f);
        float d_samp = std::max(1.f, sample_rate * decay_ms * 0.001f);
        float r_samp = std::max(1.f, sample_rate * release_ms * 0.001f);
        sustain_ = std::clamp(sustain, 0.f, 1.f);
        attack_step_ = 1.f / a_samp;
        // Exponential curves (e^-4.6 ~= 0.01 over decay; e^-9.21 ~= 1e-4 over release -> natural analog tail).
        decay_coeff_ = std::exp(-4.605f / d_samp);
        release_coeff_ = std::exp(-9.210f / r_samp);
    }

    void on() noexcept {
        stage_ = Stage::attack;
        level_ = 0.f;
    }

    void retrigger() noexcept {
        stage_ = Stage::attack;
        level_ = std::min(level_, 0.38f);
    }

    void fast_release(float release_ms) noexcept {
        float r_samp = std::max(1.f, sample_rate * release_ms * 0.001f);
        release_coeff_ = std::exp(-9.210f / r_samp);
        if (stage_ != Stage::off) {
            stage_ = Stage::release;
        }
    }

    void off() noexcept {
        if (stage_ != Stage::off && stage_ != Stage::release) {
            stage_ = Stage::release;
        }
    }

    bool active() const noexcept {
        return stage_ != Stage::off;
    }

    bool releasing() const noexcept {
        return stage_ == Stage::release;
    }

    float next() noexcept {
        switch (stage_) {
            case Stage::attack:
                level_ += attack_step_;
                if (level_ >= 1.f) {
                    level_ = 1.f;
                    stage_ = Stage::decay;
                }
                break;

            case Stage::decay:
                level_ = sustain_ + (level_ - sustain_) * decay_coeff_;
                if (std::abs(level_ - sustain_) <= 1e-4f) {
                    level_ = sustain_;
                    stage_ = Stage::sustain;
                }
                break;

            case Stage::sustain:
                break;

            case Stage::release:
                level_ *= release_coeff_;
                if (level_ <= 1.5e-4f) {
                    level_ = 0.f;
                    stage_ = Stage::off;
                }
                break;

            case Stage::off:
                break;
        }
        return level_;
    }
};

struct SampleView {
    const float* samples = nullptr;
    uint32_t frames = 0;
    uint32_t channels = 1;
};

struct Wavetables {
    static constexpr uint32_t size = 2048;
    static constexpr uint32_t bands = 10;

    alignas(16) std::array<std::array<float, size + 1>, bands> saw{};
    alignas(16) std::array<std::array<float, size + 1>, bands> tri{};
    alignas(16) std::array<float, size + 1> sine{};
    std::array<float, 128> increments{};
    std::array<float, 1025> bend_ratios{};

    Wavetables() {
        for (uint32_t i = 0; i < size; ++i) {
            double phase = 2.0 * std::numbers::pi * i / size;
            sine[i] = float(std::sin(phase));

            for (uint32_t b = 0; b < bands; ++b) {
                double sum_saw = 0.0;
                double sum_tri = 0.0;
                uint32_t harmonics = 512u >> b;

                for (uint32_t h = 1; h <= harmonics; ++h) {
                    sum_saw -= std::sin(phase * h) / h;
                    if (h & 1u) {
                        double sign = ((h >> 1) & 1u) ? -1.0 : 1.0;
                        sum_tri += sign * std::sin(phase * h) / (double(h) * double(h));
                    }
                }
                saw[b][i] = float(sum_saw * 2.0 / std::numbers::pi);
                tri[b][i] = float(sum_tri * 8.0 / (std::numbers::pi * std::numbers::pi));
            }
        }

        sine[size] = sine[0];
        for (auto& b : saw) {
            b[size] = b[0];
        }
        for (auto& b : tri) {
            b[size] = b[0];
        }
        for (unsigned n = 0; n < 128; ++n) {
            increments[n] = float(440.0 * std::exp2((double(n) - 69.0) / 12.0) / sample_rate);
        }
        for (unsigned i = 0; i < bend_ratios.size(); ++i) {
            bend_ratios[i] = float(std::exp2((-12.0 + 24.0 * i / 1024.0) / 12.0));
        }
    }

    float bend(float semitones) const noexcept {
        float x = (semitones + 12.f) * (1024.f / 24.f);
        unsigned i = std::min(1023u, unsigned(x));
        return bend_ratios[i] + (bend_ratios[i + 1] - bend_ratios[i]) * (x - i);
    }

    float oscillator(float phase, unsigned band, bool is_sine) const noexcept {
        float x = phase * size;
        unsigned i = unsigned(x);
        float frac = x - i;
        const float* p = is_sine ? sine.data() : saw[band].data();
        return p[i] + (p[i + 1] - p[i]) * frac;
    }

    float triangle(float phase, unsigned band) const noexcept {
        float x = phase * size;
        unsigned i = unsigned(x);
        float frac = x - i;
        const float* p = tri[band].data();
        return p[i] + (p[i + 1] - p[i]) * frac;
    }

    unsigned band_for(float increment) const noexcept {
        // Reserve an octave of headroom for the full +12-semitone bend range.
        unsigned b = 0;
        while (b + 1 < bands && (512u >> b) * increment * 2.f > 0.45f) {
            ++b;
        }
        return b;
    }
};

// TPT/Cytomic SVF. Positive g and k preserve topology stability for every supported cutoff.
class CytomicSvf {
    float ic1_ = 0.f;
    float ic2_ = 0.f;
    float a1_ = 1.f;
    float a2_ = 0.f;
    float a3_ = 0.f;
    float k_ = 1.41421356f;

public:
    void coefficients(float cutoff, float resonance = 0.70710678f) noexcept {
        float x = float(std::numbers::pi) * cutoff / sample_rate;
        float x2 = x * x;
        // [5/4] rational tan approximation, x in [0.0013, 1.1781].
        float g = x * (105.f - 10.f * x2) / (105.f - 45.f * x2 + x2 * x2);
        k_ = 1.f / std::clamp(resonance, 0.5f, 4.f);
        a1_ = 1.f / (1.f + g * (g + k_));
        a2_ = g * a1_;
        a3_ = g * a2_;
    }

    struct Outputs {
        float low;
        float band;
        float high;
    };

    Outputs next(float in) noexcept {
        float v3 = in - ic2_;
        float v1 = a1_ * ic1_ + a2_ * v3;
        float v2 = ic2_ + a2_ * ic1_ + a3_ * v3;
        ic1_ = 2.f * v1 - ic1_;
        ic2_ = 2.f * v2 - ic2_;
        return {v2, v1, in - k_ * v1 - v2};
    }
};

struct Voice {
    static constexpr uint32_t wg_size = 2048;

    Adsr envelope;
    SampleView sample{};
    CytomicSvf vfilt_l{};
    CytomicSvf vfilt_r{};
    std::array<float, wg_size> wg_buf_{};

    float phase = 0.f;
    float phase2 = 0.f;
    float phase3 = 0.f;
    float phase4 = 0.f;
    float increment = 0.f;
    float gain = 0.f;
    float mod_env = 0.f;

    float filt_env = 0.f;
    float filt_decay = 0.9995f;
    float filt_base = 2400.f;
    float filt_depth = 0.f;
    float filt_res = 0.85f;

    uint32_t wg_write = 0;
    float wg_lp = 0.f;
    float wg_feedback = 0.997f;
    float wg_filter_delay = 0.f;
    float wg_damp = 0.45f;
    float body_z1 = 0.f;
    float body_z2 = 0.f;

    double sample_position = 0.0;
    uint32_t age = 0;
    uint32_t max_age = 2 * sample_rate;
    uint32_t noise = 1;

    uint8_t note = 0;
    uint8_t band = 0;
    uint8_t preset_id = 0;
    uint8_t drum = 0;
    uint8_t proc_perc = 0;

    float sample_rate_jitter = 1.f;
    float drift_inc = 0.f;
    bool active = false;
    bool is_sample = false;
    bool is_sine = false;
    bool use_vfilt = false;
    bool use_waveguide = false;
    bool is_drum_kit_voice = false;

    static bool is_procedural_percussion(uint8_t n) noexcept {
        return n == 37 || n == 39 || n == 41 || n == 45 || n == 48
            || n == 49 || n == 51 || n == 56 || n == 60 || n == 61
            || n == 62 || n == 64 || n == 70;
    }

    void start(
        uint8_t n,
        float velocity,
        unsigned preset,
        const Wavetables& tables,
        SampleView asset,
        bool is_drum_kit = false,
        uint32_t rr_seq = 0
    ) noexcept {
        note = n;
        phase = 0.f;
        phase2 = 0.17f;
        phase3 = 0.61f;
        phase4 = 0.37f;
        sample_position = 0.0;
        age = 0;
        increment = tables.increments[n];
        band = uint8_t(tables.band_for(increment));
        gain = is_drum_kit ? velocity * (0.65f + 0.35f * velocity) : velocity;
        preset_id = uint8_t(preset);
        drum = (preset == 6 || preset == 7) ? uint8_t(preset - 5) : 0;
        noise = 1234567u + uint32_t(n) * 2654435761u + rr_seq * 1013904223u;
        sample_rate_jitter = 1.f;
        drift_inc = 0.f;
        is_drum_kit_voice = is_drum_kit;

        proc_perc = (is_drum_kit && is_procedural_percussion(n)) ? n : 0;
        bool is_riser = (!is_drum_kit && preset >= 8 && n == 120);
        is_sample = (preset >= 2 && preset < 6) || (is_drum_kit && proc_perc == 0);
        is_sine = (preset == 1);
        sample = asset;
        active = !is_sample || (sample.samples && sample.frames);

        if (is_drum_kit) {
            uint32_t h = rr_seq * 747796405u + 2891336453u;
            float jitter = float(h >> 8) * (2.f / 16777216.f) - 1.f;
            sample_rate_jitter = 1.f + 0.018f * jitter;
            gain = std::clamp(gain * (1.f + 0.04f * jitter), 0.05f, 1.0f);
        } else if (preset >= 8 && !is_riser && !(preset >= 19 && preset <= 23)) {
            float p_off = float(rr_seq & 7u) * 0.031f;
            phase = p_off;
            phase2 = std::fmod(0.17f + p_off * 1.3f, 1.f);
            phase3 = std::fmod(0.61f + p_off * 1.7f, 1.f);
            uint32_t dh = rr_seq * 2654435761u + 1597334677u;
            drift_inc = (float(dh >> 8) / 16777216.f - 0.5f) * 0.0014f;
        }

        mod_env = 1.0f;
        filt_env = 1.0f;
        use_vfilt = false;
        use_waveguide = false;
        wg_write = 0;
        wg_lp = 0.f;
        body_z1 = 0.f;
        body_z2 = 0.f;
        vfilt_l = {};
        vfilt_r = {};

        // Configure expressive studio envelopes & per-voice filter envelopes (presets 0..7 unchanged).
        if (is_riser) {
            // Warm Atmospheric Shimmer Swell (triggered by MIDI 120 on Double-Arm Rise).
            // Lush harmonic fifth + octave sine/triangle choir bloom + silky filtered breath (zero pitch siren!).
            envelope.configure(260.f, 1600.f, 0.72f, 540.f);
            max_age = uint32_t(2.6f * sample_rate);
            increment = tables.increments[48];
            band = uint8_t(tables.band_for(increment));
            use_vfilt = true;
            filt_base = 420.f;
            filt_depth = 2200.f;
            filt_decay = 0.9999f;
            filt_res = 0.85f;
            filt_env = 0.0f;
            mod_env = 0.0f;
            phase3 = 0.0f;
        } else if (is_drum_kit) {
            if (n == 42 || n == 37 || n == 70) {
                envelope.configure(0.8f, 48.f, 0.02f, 42.f);
                max_age = uint32_t(0.10f * sample_rate);
            } else if (n == 46) {
                envelope.configure(0.8f, 340.f, 0.06f, 220.f);
                max_age = uint32_t(0.55f * sample_rate);
            } else if (n == 39 || n == 56 || n == 64) {
                envelope.configure(0.8f, 195.f, 0.08f, 180.f);
                max_age = uint32_t(0.32f * sample_rate);
            } else if (n == 49 || n == 51) {
                envelope.configure(0.75f, 490.f, 0.025f, 300.f);
                max_age = uint32_t(0.80f * sample_rate);
                phase3 = 0.f;
                mod_env = 0.f;
            } else if (n == 41 || n == 45 || n == 48 || n == 60 || n == 61 || n == 62) {
                envelope.configure(0.8f, 240.f, 0.04f, 180.f);
                max_age = uint32_t(0.45f * sample_rate);
            } else {
                envelope.configure(1.2f, 180.f, 0.70f, 140.f);
                max_age = uint32_t(0.65f * sample_rate);
            }
        } else if (preset == 8) {
            // Warm Analog Unison Pad (blooming filter envelope)
            envelope.configure(95.f, 550.f, 0.76f, 680.f);
            max_age = uint32_t(4.0f * sample_rate);
            use_vfilt = true;
            filt_base = 950.f;
            filt_depth = 2400.f * velocity;
            filt_decay = 0.99993f;
            filt_res = 0.82f;
            filt_env = 0.15f;
        } else if (preset == 9) {
            // Studio Rhodes / FM Electric Piano
            envelope.configure(3.5f, 620.f, 0.28f, 320.f);
            max_age = uint32_t(3.0f * sample_rate);
            use_vfilt = true;
            filt_base = 1150.f;
            filt_depth = 3600.f * velocity;
            filt_decay = 0.99972f;
            filt_res = 0.80f;
        } else if (preset == 10) {
            // Prophet / Diva Supersaw Lead
            envelope.configure(3.5f, 240.f, 0.36f, 210.f);
            max_age = 2 * sample_rate;
            use_vfilt = true;
            filt_base = 1300.f;
            filt_depth = 5200.f * velocity;
            filt_decay = 0.99968f;
            filt_res = 1.05f;
        } else if (preset == 11) {
            // Moog-Style Punchy Sub + Mid Bass
            envelope.configure(4.f, 180.f, 0.60f, 120.f);
            max_age = 2 * sample_rate;
            use_vfilt = true;
            filt_base = 240.f;
            filt_depth = 1450.f * velocity;
            filt_decay = 0.99942f;
            filt_res = 1.25f;
        } else if (preset == 13) {
            // Melodic House / Anjunadeep Pluck
            envelope.configure(3.f, 195.f, 0.16f, 175.f);
            max_age = 2 * sample_rate;
            use_vfilt = true;
            filt_base = 580.f;
            filt_depth = 5400.f * velocity;
            filt_decay = 0.99932f;
            filt_res = 1.22f;
        } else if (preset == 14) {
            // Organic Acoustic Bell-Pluck (Marimba / Nylon hybrid)
            envelope.configure(3.f, 280.f, 0.08f, 210.f);
            max_age = 2 * sample_rate;
            use_vfilt = true;
            filt_base = 850.f;
            filt_depth = 4400.f * velocity;
            filt_decay = 0.99928f;
            filt_res = 0.90f;
        } else if (preset == marimba_preset) {
            // A struck bar rings down from the attack without a held sustain.
            envelope.configure(2.f, 710.f, 0.f, 180.f);
            max_age = 2 * sample_rate;
        } else if (preset == 18) {
            // Studio Grand Piano: percussive wooden hammer-felt attack + key-scaled string decay
            float key_decay_ms = std::clamp(3800.f * std::exp2(-(float(n) - 36.f) / 22.f), 420.f, 4500.f);
            envelope.configure(1.6f, key_decay_ms, 0.06f, 260.f);
            max_age = uint32_t(4.6f * sample_rate);
            use_vfilt = true;
            filt_base = 1050.f + 16.f * float(n);
            filt_depth = 5600.f * velocity * velocity;
            filt_decay = 0.99968f;
            filt_res = 0.76f;
        } else if (preset >= 19 && preset <= 23) {
            // Karplus-Strong / Digital Waveguide Plucked Strings:
            //   19: Acoustic Nylon Guitar, 20: Steel-String Guitar, 21: Electric Guitar (Clean/Crunch),
            //   22: Electric Bass (Finger/Slap), 23: Upright Acoustic Bass
            use_waveguide = true;
            bool is_bass_str = (preset == 22 || preset == 23);
            float rel_ms = (preset == 21) ? 240.f : (is_bass_str ? 150.f : 220.f);
            float dec_ms = (preset == 21) ? 2600.f : (preset == 23 ? 900.f : 1900.f);
            envelope.configure(1.0f, dec_ms, (preset == 21 ? 0.55f : 0.18f), rel_ms);
            max_age = uint32_t((preset == 21 ? 4.0f : 3.2f) * sample_rate);

            if (preset == 19) {
                wg_feedback = 0.9968f;
                wg_damp = 0.34f + 0.30f * velocity;
            } else if (preset == 20) {
                wg_feedback = 0.9980f;
                wg_damp = 0.58f + 0.32f * velocity;
            } else if (preset == 21) {
                wg_feedback = 0.9988f;
                wg_damp = 0.62f + 0.28f * velocity;
            } else if (preset == 22) {
                wg_feedback = 0.9983f;
                wg_damp = 0.42f + 0.40f * velocity;
            } else {
                wg_feedback = 0.9950f;
                wg_damp = 0.24f + 0.22f * velocity;
            }

            wg_filter_delay = (1.f - wg_damp) / wg_damp;

            // Seed initial waveguide buffer with pluck-position comb + pick hardness filtering (zero RT allocs).
            float period = std::clamp(1.f / std::max(increment, 1.f / float(wg_size - 8)), 6.f, float(wg_size - 8));
            uint32_t seed_len = std::min(wg_size, uint32_t(period) + 4u);
            float pick_pos = (preset == 19 || preset == 23) ? 0.28f : ((preset == 20) ? 0.14f : 0.19f);
            uint32_t comb_off = std::max(1u, uint32_t(period * pick_pos));
            float smooth = (preset == 19) ? 0.42f : ((preset == 23) ? 0.55f : (0.18f + 0.20f * (1.f - velocity)));
            float lp_seed = 0.f;

            for (uint32_t i = 0; i < seed_len; ++i) {
                noise ^= noise << 13;
                noise ^= noise >> 17;
                noise ^= noise << 5;
                float w = float(noise >> 8) * (2.f / 16777216.f) - 1.f;
                lp_seed = smooth * lp_seed + (1.f - smooth) * w;
                float f_sin = std::sin(2.f * float(std::numbers::pi) * float(i) / period);
                wg_buf_[i] = 0.72f * lp_seed + 0.28f * f_sin;
            }
            // Apply pick-position comb notch for authentic hollow/bridge guitar timbre.
            for (uint32_t i = seed_len; i > comb_off; --i) {
                wg_buf_[i - 1] -= 0.65f * wg_buf_[i - 1 - comb_off];
            }
            for (uint32_t i = seed_len; i < wg_size; ++i) {
                wg_buf_[i] = 0.f;
            }
            wg_write = seed_len & (wg_size - 1);

            if (preset == 21) {
                // Smooth 12" guitar speaker cabinet rolloff (~4.4 kHz)
                use_vfilt = true;
                filt_base = 3400.f + 1600.f * velocity;
                filt_depth = 900.f;
                filt_decay = 0.9996f;
                filt_res = 0.85f;
            }
        } else {
            envelope.configure(3.f, 80.f, 0.55f, 120.f);
            max_age = 2 * sample_rate;
        }

        if (use_vfilt) {
            float c0 = std::clamp(filt_base + filt_depth * filt_env, 120.f, 13500.f);
            vfilt_l.coefficients(c0, filt_res);
            vfilt_r.coefficients(c0, filt_res);
        }
        envelope.on();
    }

    void reexcite(float velocity, const Wavetables& tables) noexcept {
        (void)tables;
        gain = std::clamp(std::max(gain * 0.55f, velocity), 0.1f, 1.0f);
        if (preset_id == 19) {
            wg_feedback = 0.9968f;
            wg_damp = 0.34f + 0.30f * velocity;
        } else if (preset_id == 20) {
            wg_feedback = 0.9980f;
            wg_damp = 0.58f + 0.32f * velocity;
        } else if (preset_id == 21) {
            wg_feedback = 0.9988f;
            wg_damp = 0.62f + 0.28f * velocity;
        } else if (preset_id == 22) {
            wg_feedback = 0.9983f;
            wg_damp = 0.42f + 0.40f * velocity;
        } else {
            wg_feedback = 0.9950f;
            wg_damp = 0.24f + 0.22f * velocity;
        }
        wg_filter_delay = (1.f - wg_damp) / wg_damp;
        float period = std::clamp(1.f / std::max(increment, 1.f / float(wg_size - 8)), 6.f, float(wg_size - 8));
        uint32_t seed_len = std::min(wg_size, uint32_t(period) + 4u);
        float smooth = (preset_id == 19) ? 0.42f : ((preset_id == 23) ? 0.55f : (0.18f + 0.20f * (1.f - velocity)));
        float lp_seed = 0.f;
        for (uint32_t i = 0; i < seed_len; ++i) {
            noise ^= noise << 13;
            noise ^= noise >> 17;
            noise ^= noise << 5;
            float w = float(noise >> 8) * (2.f / 16777216.f) - 1.f;
            lp_seed = smooth * lp_seed + (1.f - smooth) * w;
            float f_sin = std::sin(2.f * float(std::numbers::pi) * float(i) / period);
            uint32_t idx = (wg_write + i) & (wg_size - 1);
            wg_buf_[idx] = std::clamp(wg_buf_[idx] * 0.72f + 0.62f * (0.72f * lp_seed + 0.28f * f_sin), -2.0f, 2.0f);
        }
        age = 0;
        filt_env = 1.0f;
        envelope.retrigger();
    }

    void off() noexcept {
        envelope.off();
        if (use_waveguide) {
            // Natural finger/palm string damping on note release.
            wg_feedback = std::min(wg_feedback, 0.982f);
        }
    }

    Stereo next(const Wavetables& tables, float bend_ratio) noexcept {
        if (!active) {
            return {};
        }

        float env = envelope.next();
        Stereo out{};

        if (is_sample) {
            uint32_t i = uint32_t(sample_position);
            if (i >= sample.frames) {
                active = false;
                return {};
            }
            uint32_t j = std::min(i + 1, sample.frames - 1);
            float frac = float(sample_position - i);
            auto read = [&](unsigned channel) {
                unsigned c = (sample.channels == 1) ? 0 : channel;
                float a = sample.samples[i * sample.channels + c];
                float b = sample.samples[j * sample.channels + c];
                return a + (b - a) * frac;
            };
            out = {read(0) * gain * env, read(1) * gain * env};
            if (is_drum_kit_voice && note == 46) {
                float t = float(age) / float(sample_rate);
                noise ^= noise << 13;
                noise ^= noise >> 17;
                noise ^= noise << 5;
                float w1 = float(noise >> 8) * (2.f / 16777216.f) - 1.f;
                body_z1 += 0.28f * (w1 - body_z1);
                float air = (w1 - body_z1);
                float ring = tables.oscillator(phase, 0, true) * tables.oscillator(phase2, 0, true);
                float tail = (0.68f * air + 0.32f * ring) * std::exp(-6.5f * t) * gain * env * 0.22f;
                out.l += tail;
                out.r -= tail * 0.85f;
                phase += 0.089f;
                phase2 += 0.137f;
                if (phase >= 1.f) phase -= 1.f;
                if (phase2 >= 1.f) phase2 -= 1.f;
            }
            sample_position += bend_ratio * sample_rate_jitter;
            if (!envelope.active()) {
                active = false;
            }
        } else if (drum) {
            constexpr unsigned duration = sample_rate / 5;
            float tail = 1.f - float(age) / duration;
            noise ^= noise << 13;
            noise ^= noise >> 17;
            noise ^= noise << 5;
            float tone = tables.oscillator(phase, band, true);
            float white = float(noise >> 8) * (2.f / 16777216.f) - 1.f;
            float value = (drum == 1 ? tone : 0.75f * white + 0.25f * tone) * tail * tail * gain * 0.55f;
            out = {value, value};
            phase += increment * bend_ratio * (1.f + tail * tail * (drum == 1 ? 3.f : 1.f));
            phase -= unsigned(phase);
            if (age + 1 == duration) {
                active = false;
            }
        } else if (preset_id >= 8 && note == 120 && use_vfilt) {
            // Warm Studio Atmospheric Shimmer Swell: chordal root + fifth + octave bloom
            // with gentle velvety breath (no harsh sawtooth siren or screaming resonance).
            float progress = std::min(1.f, float(age) / (1.80f * float(sample_rate)));
            filt_env = progress * (2.f - progress);  // gentle ease-out filter bloom 420 Hz -> 2620 Hz
            float inc = std::min(increment * bend_ratio, 0.45f);
            unsigned b = tables.band_for(inc);

            noise ^= noise << 13;
            noise ^= noise >> 17;
            noise ^= noise << 5;
            float w = float(noise >> 8) * (2.f / 16777216.f) - 1.f;
            // 2-pole warm breath filter (velvety air, zero harsh white hiss).
            mod_env += 0.09f * (w - mod_env);
            float breath = mod_env * (0.04f + 0.10f * progress);

            float root = tables.triangle(phase, b) * 0.50f;
            float fifth = tables.oscillator(phase2, b, true) * (0.28f + 0.14f * progress);
            float oct = tables.oscillator(phase3, b, true) * (0.16f + 0.18f * progress);
            float swell = (0.30f + 0.70f * progress) * env * gain * 0.18f;
            out = {
                (root + fifth * 0.85f + oct * 0.55f + breath) * swell,
                (root + fifth * 0.55f + oct * 0.85f - breath * 0.75f) * swell,
            };

            phase += inc;
            if (phase >= 1.f) phase -= 1.f;
            phase2 += std::min(inc * 1.4983f, 0.45f);  // warm fifth with gentle chorus drift
            if (phase2 >= 1.f) phase2 -= 1.f;
            phase3 += std::min(inc * 2.0035f, 0.45f);  // airy octave shimmer
            if (phase3 >= 1.f) phase3 -= 1.f;
        } else if (proc_perc != 0) {
            // Expanded Real-Time Procedural Studio Percussion & Custom Move Beats (zero heap allocs):
            //   37: Rimshot, 39: Handclap, 41/45/48: Toms, 49: Crash, 51: Ride Bell,
            //   56: 808 Phonk/Funk Cowbell, 60/61: Bongo/Conga, 62: Baile Funk Tamborzao,
            //   64: Phone Chime Beat.
            float t = float(age) / float(sample_rate);
            noise ^= noise << 13;
            noise ^= noise >> 17;
            noise ^= noise << 5;
            float w1 = float(noise >> 8) * (2.f / 16777216.f) - 1.f;

            if (proc_perc == 49 || proc_perc == 51) {
                const bool ride = proc_perc == 51;
                noise ^= noise << 13;
                noise ^= noise >> 17;
                noise ^= noise << 5;
                const float w2 = float(noise >> 8) * (2.f / 16777216.f) - 1.f;
                phase3 += 0.30f * (w1 - phase3);
                mod_env += 0.30f * (w2 - mod_env);
                const float edge = std::exp(-95.f * t);
                const float wash = (1.f - std::exp(-80.f * t)) * std::exp(-(ride ? 6.f : 4.5f) * t);
                const float metal = tables.oscillator(phase, 0, true) * tables.oscillator(phase2, 0, true);
                const float ping = tables.oscillator(phase4, 0, true) * std::exp(-17.f * t) * (ride ? 0.58f : 0.15f);
                const float core = ping + 0.29f * metal * wash;
                const float scale = env * gain * 0.54f;
                out = {(core + (w1 - phase3) * (0.54f * edge + 0.32f * wash)) * scale,
                       (core + (w2 - mod_env) * (0.54f * edge + 0.32f * wash)) * scale};
                phase += 0.072f;
                phase2 += 0.113f;
                phase4 += (ride ? 940.f : 1710.f) / float(sample_rate);
                if (phase >= 1.f) phase -= 1.f;
                if (phase2 >= 1.f) phase2 -= 1.f;
                if (phase4 >= 1.f) phase4 -= 1.f;
            } else if (proc_perc == 37) {
                // Crisp Woody Side-Stick / Rim Click
                float wood = (0.62f * tables.oscillator(phase, 0, true) + 0.38f * tables.oscillator(phase2, 0, true))
                    * std::exp(-52.f * t);
                float v = std::tanh(1.8f * (wood + 0.28f * w1 * std::exp(-110.f * t))) * env * gain * 0.68f;
                out = {v, v};
                phase += 490.f / float(sample_rate);
                if (phase >= 1.f) phase -= 1.f;
                phase2 += 1210.f / float(sample_rate);
                if (phase2 >= 1.f) phase2 -= 1.f;
            } else if (proc_perc == 39) {
                // Multi-Burst Studio Handclap (0ms, 11ms, 22ms micro-flams + warm room tail)
                float b1 = std::exp(-105.f * t);
                float b2 = (t >= 0.011f) ? 0.88f * std::exp(-110.f * (t - 0.011f)) : 0.f;
                float b3 = (t >= 0.022f) ? 0.78f * std::exp(-26.f * (t - 0.022f)) : 0.f;
                body_z1 += 0.36f * (w1 - body_z1);
                float bp = w1 - body_z1;
                float v = std::tanh(1.9f * bp * (b1 + b2 + b3)) * env * gain * 0.66f;
                out = {v, v * 0.94f};
            } else if (proc_perc == 41 || proc_perc == 45 || proc_perc == 48) {
                // Damped fundamental and inharmonic membrane modes.
                const float base = proc_perc == 41 ? 80.f : (proc_perc == 45 ? 120.f : 166.f);
                const float hz = base * (1.f + 0.24f * std::exp(-58.f * t));
                const float head = 0.75f * tables.oscillator(phase, 0, true) * std::exp(-8.f * t);
                const float membrane = 0.24f * tables.oscillator(phase2, 0, true) * std::exp(-19.f * t)
                    + 0.12f * tables.oscillator(phase4, 0, true) * std::exp(-33.f * t);
                body_z1 += 0.25f * (w1 - body_z1);
                const float stick = (w1 - body_z1) * std::exp(-145.f * t) * (0.16f + 0.23f * gain);
                const float value = std::tanh(1.35f * (head + membrane + stick)) * env * gain * 0.91f;
                out = {value, value};
                phase += hz / float(sample_rate);
                phase2 += 1.59f * hz / float(sample_rate);
                phase4 += 2.14f * hz / float(sample_rate);
                if (phase >= 1.f) phase -= 1.f;
                if (phase2 >= 1.f) phase2 -= 1.f;
                if (phase4 >= 1.f) phase4 -= 1.f;
            } else if (proc_perc == 56) {
                // Classic 808 Phonk / Baile Funk Tuned Cowbell (540 Hz + 800 Hz metallic saturation!)
                float sq1 = (phase < 0.5f) ? 1.f : -1.f;
                float sq2 = (phase2 < 0.5f) ? 1.f : -1.f;
                body_z1 += 0.16f * ((sq1 + sq2) * 0.5f - body_z1);
                float ring = ((sq1 + sq2) * 0.5f - body_z1) * (0.35f + 0.65f * std::exp(-24.f * t));
                float v = std::tanh(2.1f * ring) * env * gain * 0.62f;
                out = {v, v};
                phase += 540.f / float(sample_rate);
                if (phase >= 1.f) phase -= 1.f;
                phase2 += 800.f / float(sample_rate);
                if (phase2 >= 1.f) phase2 -= 1.f;
            } else if (proc_perc == 60 || proc_perc == 61 || proc_perc == 62) {
                // 60: High Bongo, 61: Low Conga, 62: Heavy Baile Funk Tamborzao Hip-Drop Boom!
                float f_base = (proc_perc == 60) ? 345.f : ((proc_perc == 61) ? 205.f : 66.f);
                float sweep = (proc_perc == 62) ? (95.f * std::exp(-42.f * t)) : (45.f * std::exp(-55.f * t));
                float skin = w1 * std::exp(-140.f * t) * (proc_perc == 62 ? 0.40f : 0.30f);
                float body = tables.oscillator(phase, 0, true) * std::exp((proc_perc == 62 ? -12.f : -18.f) * t);
                float drive = (proc_perc == 62) ? 2.10f : 1.55f;
                float v = std::tanh(drive * (body + skin)) * env * gain * (proc_perc == 62 ? 0.80f : 0.66f);
                out = {v, v};
                phase += (f_base + sweep) / float(sample_rate);
                if (phase >= 1.f) phase -= 1.f;
            } else if (proc_perc == 64) {
                // Crisp Phone / Glassy Digital Two-Tone Chime Beat (C6 -> G6 rhythmic double-ping!)
                float f_chime = (t < 0.042f) ? 1046.5f : 1567.98f;
                float local_t = (t < 0.042f) ? t : (t - 0.042f);
                float ping = (tables.oscillator(phase, 0, true) + 0.35f * tables.oscillator(phase2, 0, true))
                    * std::exp(-26.f * local_t);
                float v = ping * env * gain * 0.38f;
                out = {v * 1.05f, v * 0.95f};
                phase += f_chime / float(sample_rate);
                if (phase >= 1.f) phase -= 1.f;
                phase2 += (f_chime * 2.0f) / float(sample_rate);
                if (phase2 >= 1.f) phase2 -= 1.f;
            } else if (proc_perc == 70) {
                // Maraca seeds resonate as short bursts of filtered noise.
                mod_env += 0.19f * (w1 - mod_env);
                const float grains = (age < 240 || (age >= 420 && age < 720)) ? 1.f : 0.42f;
                const float shake = (w1 - mod_env) * grains * env * gain * 0.42f;
                out = {shake, shake};
            }
        } else if (preset_id == 8) {
            // Warm Analog Unison Pad: lush stereo detuned saw/tri blend with gentle blooming filter.
            float inc = std::min(increment * bend_ratio * (1.f + drift_inc), 0.45f);
            filt_env += 0.00018f * (1.0f - filt_env);
            float saw_mix = 0.52f + 0.28f * gain;
            float tri_mix = 1.f - saw_mix;

            float s_c = tri_mix * tables.triangle(phase, band) + saw_mix * tables.oscillator(phase, band, false);
            float s_l = saw_mix * tables.oscillator(phase2, band, false) + tri_mix * tables.triangle(phase2, band);
            float s_r = saw_mix * tables.oscillator(phase3, band, false) + tri_mix * tables.triangle(phase3, band);
            float scale = env * gain * 0.22f;
            out = {
                (s_c * 0.40f + s_l * 0.86f + s_r * 0.14f) * scale,
                (s_c * 0.40f + s_r * 0.86f + s_l * 0.14f) * scale,
            };

            phase += inc;
            if (phase >= 1.f) phase -= 1.f;
            phase2 += std::min(inc * 0.9945f, 0.45f);  // -9.5 cents
            if (phase2 >= 1.f) phase2 -= 1.f;
            phase3 += std::min(inc * 1.0055f, 0.45f);  // +9.5 cents
            if (phase3 >= 1.f) phase3 -= 1.f;
        } else if (preset_id == 9) {
            // Studio Rhodes / FM Electric Piano: expressive bell tine attack + rich warm harmonic body.
            float inc = std::min(increment * bend_ratio, 0.45f);
            mod_env *= 0.99976f;
            filt_env *= filt_decay;

            float vel_mod = 0.65f + 0.90f * gain;
            float mod = tables.oscillator(phase2, band, true) * (0.12f + 1.45f * vel_mod * mod_env * mod_env);
            float p_mod = phase + mod * 0.18f;
            p_mod -= std::floor(p_mod);

            float body = tables.oscillator(p_mod, band, true);
            float shimmer = tables.oscillator(phase3, band, true) * 0.24f * vel_mod * mod_env;
            float scale = env * gain * 0.30f;
            out = {(body + shimmer) * scale, (body - shimmer * 0.82f) * scale};

            phase += inc;
            if (phase >= 1.f) phase -= 1.f;
            phase2 += std::min(inc * 2.0f, 0.45f);
            if (phase2 >= 1.f) phase2 -= 1.f;
            phase3 += std::min(inc * 3.004f, 0.45f);
            if (phase3 >= 1.f) phase3 -= 1.f;
        } else if (preset_id == 10) {
            // Prophet / Diva Supersaw Lead: lush stereo detuned saws + warm triangle core + filter pluck.
            float inc = std::min(increment * bend_ratio * (1.f + drift_inc), 0.45f);
            mod_env *= 0.99970f;
            filt_env *= filt_decay;

            float sl = tables.oscillator(phase2, band, false);
            float sr = tables.oscillator(phase3, band, false);
            float body = tables.triangle(phase, band) * 0.36f;
            float bright = 0.55f + 0.45f * mod_env;
            float scale = env * gain * 0.26f;
            out = {
                (body + (sl * 0.86f + sr * 0.14f) * bright) * scale,
                (body + (sr * 0.86f + sl * 0.14f) * bright) * scale,
            };

            phase += inc;
            if (phase >= 1.f) phase -= 1.f;
            phase2 += std::min(inc * 0.9942f, 0.45f);
            if (phase2 >= 1.f) phase2 -= 1.f;
            phase3 += std::min(inc * 1.0058f, 0.45f);
            if (phase3 >= 1.f) phase3 -= 1.f;
        } else if (preset_id == 11) {
            // Moog-Style Sub + Mid Bass: tight sine foundation + saturated resonant saw pluck.
            float inc = std::min(increment * bend_ratio * (1.f + drift_inc), 0.45f);
            filt_env *= filt_decay;

            float sub = tables.oscillator(phase, band, true);
            float saw = tables.oscillator(phase2, band, false);
            float warm_saw = std::tanh(1.6f * saw) * (0.38f + 0.25f * gain);
            float v = (sub * 0.72f + warm_saw) * env * gain * 0.28f;
            out = {v, v};

            phase += inc;
            if (phase >= 1.f) phase -= 1.f;
            phase2 += std::min(inc * 1.0012f, 0.45f);  // subtle analog phasing warmth
            if (phase2 >= 1.f) phase2 -= 1.f;
        } else if (preset_id == 13) {
            // Melodic House / Anjunadeep Pluck: wide detuned saws + warm triangle + snappy filter envelope.
            float inc = std::min(increment * bend_ratio, 0.45f);
            mod_env *= 0.99925f;
            filt_env *= filt_decay;
            unsigned oct_band = tables.band_for(std::min(inc * 2.f, 0.45f));

            float sl = tables.oscillator(phase2, band, false);
            float sr = tables.oscillator(phase3, band, false);
            float body = tables.triangle(phase2, band) * 0.35f;
            float oct = tables.oscillator(phase, oct_band, false) * 0.22f * mod_env;
            float scale = env * gain * 0.30f;
            out = {
                (body + sl * 0.78f + sr * 0.16f + oct) * scale,
                (body + sr * 0.78f + sl * 0.16f - oct * 0.45f) * scale,
            };

            phase += std::min(inc * 2.0f, 0.45f);
            if (phase >= 1.f) phase -= 1.f;
            phase2 += std::min(inc * 0.9942f, 0.45f);
            if (phase2 >= 1.f) phase2 -= 1.f;
            phase3 += std::min(inc * 1.0058f, 0.45f);
            if (phase3 >= 1.f) phase3 -= 1.f;
        } else if (preset_id == 14) {
            // Organic Acoustic Bell-Pluck (Marimba / Nylon Guitar hybrid): woody mallet transient + warm body.
            float inc = std::min(increment * bend_ratio, 0.45f);
            mod_env *= 0.99912f;
            filt_env *= filt_decay;

            float ping = tables.oscillator(phase3, band, true) * (2.2f * mod_env * mod_env);
            float p_mod = phase + ping * 0.22f;
            p_mod -= std::floor(p_mod);

            float body = tables.triangle(p_mod, band) * 0.76f + tables.oscillator(phase, band, true) * 0.24f;
            float overtone = tables.oscillator(phase2, band, true) * 0.34f * mod_env;
            float scale = env * gain * 0.32f;
            out = {(body + overtone) * scale, (body - overtone * 0.75f) * scale};

            phase += inc;
            if (phase >= 1.f) phase -= 1.f;
            phase2 += std::min(inc * 2.0f, 0.45f);
            if (phase2 >= 1.f) phase2 -= 1.f;
            phase3 += std::min(inc * 3.98f, 0.45f);
            if (phase3 >= 1.f) phase3 -= 1.f;
        } else if (preset_id == marimba_preset) {
            const float inc = std::min(increment * bend_ratio, 0.45f);
            const float body = tables.oscillator(phase, band, true);
            const float mallet = tables.oscillator(phase2, band, true) * mod_env;
            const float bar = (body + 0.5f * gain * mallet) * env * gain * 0.33f;
            out = {bar, bar};
            mod_env *= 0.99955f;
            phase += inc;
            phase2 += std::min(4.f * inc, 0.45f);
            if (phase >= 1.f) phase -= 1.f;
            if (phase2 >= 1.f) phase2 -= 1.f;
        } else if (preset_id == 18) {
            // Studio Grand Piano: percussive wooden hammer-felt knock + 3-string stretched unison partials!
            float inc = std::min(increment * bend_ratio, 0.45f);
            float t = float(age) / float(sample_rate);
            mod_env *= 0.99945f;
            filt_env *= filt_decay;

            noise ^= noise << 13;
            noise ^= noise >> 17;
            noise ^= noise << 5;
            float w = float(noise >> 8) * (2.f / 16777216.f) - 1.f;
            body_z1 += 0.24f * (w - body_z1);
            float hammer = body_z1 * std::exp(-165.f * t) * (0.20f + 0.45f * gain * gain);

            // Slightly stretched upper partials mimic real steel piano wire stiffness (inharmonicity).
            unsigned b2 = tables.band_for(std::min(inc * 2.0f, 0.45f));
            unsigned b3 = tables.band_for(std::min(inc * 3.0f, 0.45f));
            float p1_a = tables.oscillator(phase, band, true);
            float p1_b = tables.oscillator(phase2, band, true);
            float p2 = tables.oscillator(phase3, b2, true) * (0.42f * mod_env + 0.10f);
            float p3 = tables.oscillator(phase4, b3, true) * (0.22f * mod_env * mod_env);

            float l_str = 0.56f * p1_a + 0.34f * p1_b + p2 + p3 + hammer;
            float r_str = 0.34f * p1_a + 0.56f * p1_b + p2 * 0.92f - p3 * 0.65f + hammer;
            float scale = env * gain * 0.32f;
            out = {l_str * scale, r_str * scale};

            phase += inc;
            if (phase >= 1.f) phase -= 1.f;
            phase2 += std::min(inc * 1.0009f, 0.45f);  // +1.5 cents stereo piano unison wire
            if (phase2 >= 1.f) phase2 -= 1.f;
            phase3 += std::min(inc * 2.0012f, 0.45f);  // stretched 2nd harmonic
            if (phase3 >= 1.f) phase3 -= 1.f;
            phase4 += std::min(inc * 3.0042f, 0.45f);  // stretched 3rd harmonic
            if (phase4 >= 1.f) phase4 -= 1.f;
        } else if (use_waveguide) {
            // Karplus-Strong / Extended Waveguide Plucked Strings (Presets 19..23):
            //   19: Nylon Guitar, 20: Steel Guitar, 21: Electric Guitar, 22: Electric/Slap Bass, 23: Upright Bass
            float inc = std::max(increment * bend_ratio, 1.f / float(wg_size - 8));
            float period = std::clamp(1.f / inc - wg_filter_delay, 4.f, float(wg_size - 8));
            float read_pos = float(wg_write) + float(wg_size) - period;
            uint32_t i0 = uint32_t(read_pos) & (wg_size - 1);
            uint32_t i1 = (i0 + 1u) & (wg_size - 1);
            float frac = read_pos - std::floor(read_pos);
            float delayed = wg_buf_[i0] + (wg_buf_[i1] - wg_buf_[i0]) * frac;

            // Brightness-controlled 1-pole string loop damping (gentle finger = warm, fast snap = crisp).
            wg_lp = wg_damp * delayed + (1.f - wg_damp) * wg_lp;
            wg_buf_[wg_write] = std::clamp(wg_lp * wg_feedback, -2.0f, 2.0f);
            wg_write = (wg_write + 1u) & (wg_size - 1);

            // Acoustic wood body / pickup resonance sculpting per instrument.
            body_z1 += (preset_id == 19 ? 0.032f : 0.048f) * (delayed - body_z1);
            float sig = delayed + (preset_id == 19 || preset_id == 23 ? 0.45f : 0.25f) * body_z1;

            if (preset_id == 21) {
                // Electric Guitar: velocity-responsive warm tube overdrive + subtle stereo double-track!
                filt_env *= filt_decay;
                float drive = 1.25f + 2.85f * gain;
                float sat = std::tanh(drive * sig);
                uint32_t tap_r = (i0 + 19u) & (wg_size - 1);
                float sat_r = std::tanh(drive * (wg_buf_[tap_r] + 0.25f * body_z1));
                float scale = env * gain * 0.28f;
                out = {sat * scale, sat_r * scale};
            } else if (preset_id == 22 || preset_id == 23) {
                // Electric Fingered/Slap Bass (22) & Upright Acoustic Bass (23): tight sub-fundamental + slap pop!
                float sub = tables.oscillator(phase, band, true) * (preset_id == 23 ? 0.48f : 0.40f);
                float slap_pop = 0.f;
                if (preset_id == 22 && gain >= 0.76f) {
                    float t = float(age) / float(sample_rate);
                    slap_pop = tables.oscillator(phase2, 0, true) * std::exp(-130.f * t) * 0.35f;
                    phase2 += 1720.f / float(sample_rate);
                    if (phase2 >= 1.f) phase2 -= 1.f;
                }
                float v = std::tanh(1.45f * (sig * 0.75f + sub + slap_pop)) * env * gain * 0.36f;
                out = {v, v};
                phase += std::min(inc, 0.45f);
                if (phase >= 1.f) phase -= 1.f;
            } else {
                // Acoustic Nylon (19) & Steel-String (20) Guitars: natural stereo soundhole/body image!
                uint32_t tap_r = (i0 + 11u) & (wg_size - 1);
                float r_str = wg_buf_[tap_r] + 0.35f * body_z1;
                float scale = env * gain * 0.35f;
                out = {sig * scale, r_str * scale};
            }
        } else {
            float value = tables.oscillator(phase, band, is_sine) * env * gain * 0.18f;
            out = {value, value};
            phase += std::min(increment * bend_ratio, 0.45f);
            if (phase >= 1.f) phase -= 1.f;
        }

        if (use_vfilt) {
            // Update per-voice resonant filter coefficients every 16 samples (~0.33 ms).
            if ((age & 15u) == 0u) {
                float c = std::clamp(filt_base + filt_depth * filt_env, 120.f, 13500.f);
                vfilt_l.coefficients(c, filt_res);
                vfilt_r.coefficients(c, filt_res);
            }
            out.l = vfilt_l.next(out.l).low;
            out.r = vfilt_r.next(out.r).low;
        }

        ++age;
        if (age == max_age) {
            envelope.off();
        }
        if (!envelope.active()) {
            active = false;
        }
        return out;
    }
};

class VoicePool {
    std::array<Voice, voices_per_limb> voices_{};
    uint32_t hit_counter_ = 0;

public:
    uint32_t active_count() const noexcept {
        uint32_t count = 0;
        for (const auto& v : voices_) {
            if (v.active) {
                ++count;
            }
        }
        return count;
    }

    void note_on(
        uint8_t n,
        float value,
        unsigned preset,
        const Wavetables& t,
        SampleView sample,
        bool is_drum_kit = false
    ) noexcept {
        uint32_t seq = ++hit_counter_;

        // True acoustic Hi-Hat choke group: Closed/Pedal Hat (42/44) chokes ringing Open Hat (46)!
        if (is_drum_kit && (n == 42 || n == 44)) {
            for (auto& v : voices_) {
                if (v.active && v.note == 46) {
                    v.envelope.fast_release(18.f);
                }
            }
        }

        // Sympathetic string re-excitation for Karplus-Strong plucked instruments (Presets 19..23).
        if (!is_drum_kit && preset >= 19 && preset <= 23) {
            for (auto& v : voices_) {
                if (v.active && !v.envelope.releasing() && v.note == n && v.preset_id == preset) {
                    v.reexcite(value, t);
                    return;
                }
            }
        }

        // Prefer: (1) free voice, (2) oldest releasing voice (quietest -> zero click), (3) oldest active voice.
        Voice* selected = nullptr;
        Voice* oldest_rel = nullptr;
        Voice* oldest_any = &voices_[0];

        for (auto& v : voices_) {
            if (!v.active) {
                selected = &v;
                break;
            }
            if (v.envelope.releasing() && (!oldest_rel || v.age > oldest_rel->age)) {
                oldest_rel = &v;
            }
            if (v.age > oldest_any->age) {
                oldest_any = &v;
            }
        }

        if (!selected) {
            selected = oldest_rel ? oldest_rel : oldest_any;
        }
        selected->start(n, value, preset, t, sample, is_drum_kit, seq);
    }

    void note_off(uint8_t n) noexcept {
        for (auto& v : voices_) {
            if (v.active && v.note == n) {
                v.off();
            }
        }
    }

    void silence() noexcept {
        for (auto& v : voices_) {
            v.active = false;
        }
    }

    Stereo next(const Wavetables& tables, float bend_ratio) noexcept {
        Stereo sum{};
        for (auto& v : voices_) {
            auto x = v.next(tables, bend_ratio);
            sum.l += x.l;
            sum.r += x.r;
        }
        return sum;
    }
};

// Classic Juno-style Stereo Ensemble Chorus (fixed 1024-sample buffers, zero heap allocs, zero dry latency).
class StereoChorus {
    static constexpr uint32_t buf_size = 1024;
    std::array<float, buf_size> buf_l_{};
    std::array<float, buf_size> buf_r_{};
    uint32_t write_ = 0;
    float lfo_ = 0.f;

public:
    Stereo next(Stereo in, float mix = 0.26f) noexcept {
        buf_l_[write_] = in.l;
        buf_r_[write_] = in.r;

        lfo_ += 2.f * float(std::numbers::pi) * 0.42f / float(sample_rate);
        if (lfo_ >= 2.f * float(std::numbers::pi)) {
            lfo_ -= 2.f * float(std::numbers::pi);
        }

        float d_l = 240.f + 110.f * std::sin(lfo_);  // 5 ms +/- 2.3 ms quadrature modulation
        float d_r = 240.f + 110.f * std::cos(lfo_);

        auto tap = [&](const std::array<float, buf_size>& buf, float delay) {
            float pos = float(write_) + float(buf_size) - delay;
            uint32_t i0 = uint32_t(pos) & (buf_size - 1);
            uint32_t i1 = (i0 + 1) & (buf_size - 1);
            float frac = pos - std::floor(pos);
            return buf[i0] + (buf[i1] - buf[i0]) * frac;
        };

        float wl = tap(buf_l_, d_l);
        float wr = tap(buf_r_, d_r);
        write_ = (write_ + 1) & (buf_size - 1);

        return {
            in.l * (1.f - mix * 0.35f) + wl * mix,
            in.r * (1.f - mix * 0.35f) + wr * mix,
        };
    }
};

// Zero-latency Presence Bell EQ using CytomicSvf bandpass (brings musical mids to commercial clarity).
class PresenceEq {
    CytomicSvf fl_{};
    CytomicSvf fr_{};
    float boost_ = 0.35f;

public:
    explicit PresenceEq(float hz = 1450.f, float q = 0.85f, float boost = 0.38f)
        : boost_(boost) {
        fl_.coefficients(hz, q);
        fr_.coefficients(hz, q);
    }

    Stereo next(Stereo in) noexcept {
        return {
            in.l + fl_.next(in.l).band * boost_,
            in.r + fr_.next(in.r).band * boost_,
        };
    }
};

// Zero-latency Mono-Sub Crossover (<120 Hz tight mono + gentle stereo width above 120 Hz).
class MonoSubCrossover {
    float lp_l_ = 0.f;
    float lp_r_ = 0.f;
    float alpha_ = 0.f;

public:
    explicit MonoSubCrossover(float hz = 120.f) {
        alpha_ = 1.f - std::exp(-2.f * float(std::numbers::pi) * hz / float(sample_rate));
    }

    Stereo next(Stereo in, float high_width = 1.14f) noexcept {
        lp_l_ += alpha_ * (in.l - lp_l_);
        lp_r_ += alpha_ * (in.r - lp_r_);
        float sub_mono = 0.5f * (lp_l_ + lp_r_);

        float hi_l = in.l - lp_l_;
        float hi_r = in.r - lp_r_;
        float mid = 0.5f * (hi_l + hi_r);
        float side = 0.5f * (hi_l - hi_r) * high_width;
        return {sub_mono + mid + side, sub_mono + mid - side};
    }
};

// Feed-forward SSL-style Master Bus Glue Compressor (zero heap allocs, zero latency).
class MasterGlueCompressor {
    float env_ = 0.f;
    float att_ = 0.f;
    float rel_ = 0.f;

public:
    MasterGlueCompressor() {
        att_ = 1.f - std::exp(-1.f / (sample_rate * 0.012f));  // 12 ms attack preserves transients
        rel_ = 1.f - std::exp(-1.f / (sample_rate * 0.110f));  // 110 ms musical release
    }

    Stereo next(Stereo in) noexcept {
        float peak = std::max(std::abs(in.l), std::abs(in.r));
        float coeff = (peak > env_) ? att_ : rel_;
        env_ += coeff * (peak - env_);

        constexpr float thresh = 0.28f;  // ~ -11 dBFS
        float gr = 1.f;
        if (env_ > thresh) {
            // Smooth 2.4:1 compression ratio above threshold.
            gr = std::pow(env_ / thresh, -0.58f);
        }

        constexpr float makeup = 1.22f;
        return {in.l * gr * makeup, in.r * gr * makeup};
    }
};

// 4-channel Hadamard FDN Stereo Reverb with 1-pole low-pass damping (zero heap allocs).
class Reverb {
    std::array<float, 2069> d0_{};
    std::array<float, 2741> d1_{};
    std::array<float, 3511> d2_{};
    std::array<float, 4373> d3_{};
    std::array<float, 4> lp_{};
    unsigned i0_ = 0;
    unsigned i1_ = 0;
    unsigned i2_ = 0;
    unsigned i3_ = 0;

public:
    Stereo next(Stereo input) noexcept {
        float y0 = d0_[i0_];
        float y1 = d1_[i1_];
        float y2 = d2_[i2_];
        float y3 = d3_[i3_];

        // Silky 1-pole lowpass damping inside feedback loop (warm studio hall, zero high-frequency hiss).
        constexpr float damp = 0.22f;
        constexpr float fb = 0.72f;
        lp_[0] += damp * (y0 - lp_[0]);
        lp_[1] += damp * (y1 - lp_[1]);
        lp_[2] += damp * (y2 - lp_[2]);
        lp_[3] += damp * (y3 - lp_[3]);

        float a = lp_[0];
        float b = lp_[1];
        float c = lp_[2];
        float d = lp_[3];

        // Normalized 4x4 Hadamard orthogonal mixing matrix (factor 0.5).
        float f0 = 0.5f * (a + b + c + d) * fb;
        float f1 = 0.5f * (a - b + c - d) * fb;
        float f2 = 0.5f * (a + b - c - d) * fb;
        float f3 = 0.5f * (a - b - c + d) * fb;

        d0_[i0_] = input.l + f0;
        d1_[i1_] = input.r + f1;
        d2_[i2_] = input.l * 0.7f + input.r * 0.3f + f2;
        d3_[i3_] = input.r * 0.7f + input.l * 0.3f + f3;

        if (++i0_ == d0_.size()) i0_ = 0;
        if (++i1_ == d1_.size()) i1_ = 0;
        if (++i2_ == d2_.size()) i2_ = 0;
        if (++i3_ == d3_.size()) i3_ = 0;

        return {0.5f * (y0 + y2), 0.5f * (y1 + y3)};
    }
};

// Tempo-synced Stereo Ping-Pong Delay (fixed 1-second stereo buffer, zero heap allocs).
class StereoDelay {
    static constexpr uint32_t max_delay = sample_rate;
    std::array<float, max_delay> left_{};
    std::array<float, max_delay> right_{};
    uint32_t write_ = 0;
    float lp_l_ = 0.f;
    float lp_r_ = 0.f;

public:
    Stereo next(Stereo input, float bpm) noexcept {
        // Dotted-eighth note delay (3/16 of a bar = 0.75 * 60 / bpm seconds).
        float seconds = std::clamp(45.f / std::clamp(bpm, 60.f, 200.f), 0.08f, 0.95f);
        uint32_t delay_samples = std::clamp(uint32_t(seconds * sample_rate), 1u, max_delay - 1);
        uint32_t read = (write_ + max_delay - delay_samples) % max_delay;

        float dl = left_[read];
        float dr = right_[read];

        constexpr float damp = 0.30f;
        constexpr float fb = 0.36f;
        lp_l_ += damp * (dl - lp_l_);
        lp_r_ += damp * (dr - lp_r_);

        left_[write_] = input.l + lp_r_ * fb;
        right_[write_] = input.r + lp_l_ * fb;
        if (++write_ == max_delay) {
            write_ = 0;
        }
        return {dl, dr};
    }
};

inline float soft_clip(float x) noexcept {
    if (!finite(x)) {
        return 0.f;
    }
    x = std::clamp(x, -3.f, 3.f);
    float square = x * x;
    return std::clamp(x * (27.f + square) / (27.f + 9.f * square), -1.f, 1.f);
}

inline void limit_stereo(float* samples, uint32_t frames) noexcept {
    unsigned n = 0;
#if defined(__aarch64__)
    // Four independent samples = two stereo frames per NEON iteration.
    const auto lo = vdupq_n_f32(-3.f);
    const auto hi = vdupq_n_f32(3.f);
    const auto c27 = vdupq_n_f32(27.f);
    const auto c9 = vdupq_n_f32(9.f);

    for (; n + 4 <= frames * 2; n += 4) {
        auto x = vld1q_f32(samples + n);
        auto bits = vreinterpretq_u32_f32(x);
        auto normal = vcltq_u32(vandq_u32(bits, vdupq_n_u32(0x7f800000)), vdupq_n_u32(0x7f800000));
        x = vbslq_f32(normal, x, vdupq_n_f32(0.f));
        x = vminq_f32(hi, vmaxq_f32(lo, x));
        auto square = vmulq_f32(x, x);
        auto y = vdivq_f32(vmulq_f32(x, vaddq_f32(c27, square)), vaddq_f32(c27, vmulq_f32(c9, square)));
        vst1q_f32(samples + n, vminq_f32(vdupq_n_f32(1.f), vmaxq_f32(vdupq_n_f32(-1.f), y)));
    }
#endif
    for (; n < frames * 2; ++n) {
        samples[n] = soft_clip(samples[n]);
    }
}

}  // namespace cv_daw
