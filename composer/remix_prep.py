"""Offline & CLI Song Pack Preparer + Built-in 4-Stem Studio Demo Generator.

Prepares any `.wav` / `.mp3` / `.m4a` / `.flac` audio file into a CV-DAW 4-stem Song Pack
(`drums.wav`, `bass.wav`, `vocals.wav`, `other.wav`, `song.json`) ready for real-time playback
and body remixing on BOTH macOS and STM32MP257F-DK (zero heavy runtime dependencies!).

Usage:
  python -m composer.remix_prep --demo songs/sunset_groove
  python -m composer.remix_prep my_song.mp3 -o songs/my_song
  python -m composer.remix_prep my_song.wav -o songs/my_song --fast --bpm 108
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import shutil
import subprocess
import tempfile
import wave
import numpy as np

RATE = 48_000
PITCH_NAMES = ('C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B')
MAJOR_SCALE = (0, 2, 4, 5, 7, 9, 11)
MINOR_SCALE = (0, 2, 3, 5, 7, 8, 10)

# Krumhansl-Schmuckler tonal key profiles (Major & Minor).
_KS_MAJOR = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88], dtype=np.float64)
_KS_MINOR = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17], dtype=np.float64)


def _write_stereo_wav(path: Path, stereo: np.ndarray, sample_rate: int = RATE) -> None:
    """Write `(N, 2)` float32 [-1, 1] array to 16-bit PCM stereo WAV."""
    path.parent.mkdir(parents=True, exist_ok=True)
    clipped = np.clip(np.asarray(stereo, dtype=np.float32), -1.0, 1.0)
    pcm = np.rint(clipped * 32767.0).astype('<i2')
    with wave.open(str(path), 'wb') as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())


def _read_wav_stereo_48k(path: Path) -> np.ndarray:
    """Decode a WAV file into `(N, 2)` float32 at 48 kHz using stdlib `wave` + `numpy`."""
    with wave.open(str(path), 'rb') as wf:
        ch = wf.getnchannels()
        sw = wf.getsampwidth()
        sr = wf.getframerate()
        n_frames = wf.getnframes()
        raw = wf.readframes(n_frames)

    if sw == 2:
        data = np.frombuffer(raw, dtype='<i2').astype(np.float32) / 32768.0
    elif sw == 1:
        data = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif sw == 3:
        b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3)
        vals = (b[:, 0].astype(np.int32) | (b[:, 1].astype(np.int32) << 8) | (b[:, 2].astype(np.int32) << 16))
        vals = np.where(vals >= 0x800000, vals - 0x1000000, vals)
        data = vals.astype(np.float32) / 8388608.0
    elif sw == 4:
        data = np.frombuffer(raw, dtype='<i4').astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f'Unsupported WAV sample width: {sw} bytes')

    if ch == 1:
        stereo = np.stack([data, data], axis=1)
    else:
        stereo = data.reshape(-1, ch)[:, :2]

    if sr != RATE and len(stereo) > 1:
        new_len = max(1, int(round(len(stereo) * (RATE / float(sr)))))
        old_x = np.linspace(0.0, 1.0, len(stereo), dtype=np.float64)
        new_x = np.linspace(0.0, 1.0, new_len, dtype=np.float64)
        out = np.empty((new_len, 2), dtype=np.float32)
        out[:, 0] = np.interp(new_x, old_x, stereo[:, 0])
        out[:, 1] = np.interp(new_x, old_x, stereo[:, 1])
        stereo = out
    return stereo


def _decode_any_audio_to_wav(src: Path, tmp_dir: Path) -> Path:
    """Convert `.mp3`/`.m4a`/`.flac`/`.ogg`/`.wav` into a clean 48 kHz 16-bit stereo WAV."""
    if src.suffix.lower() == '.wav':
        return src
    dst = tmp_dir / 'decoded_48k.wav'
    ffmpeg = shutil.which('ffmpeg')
    if ffmpeg:
        res = subprocess.run(
            [ffmpeg, '-y', '-i', str(src), '-ar', str(RATE), '-ac', '2', '-c:a', 'pcm_s16le', str(dst)],
            capture_output=True, text=True, check=False,
        )
        if res.returncode == 0 and dst.is_file():
            return dst
    afconvert = shutil.which('afconvert')
    if afconvert:
        res = subprocess.run(
            [afconvert, '-f', 'WAVE', '-d', f'LEI16@{RATE}', '-c', '2', str(src), str(dst)],
            capture_output=True, text=True, check=False,
        )
        if res.returncode == 0 and dst.is_file():
            return dst
    raise RuntimeError(
        f'Cannot decode {src.name}: install ffmpeg (or pass a .wav file directly).'
    )


def estimate_bpm(stereo: np.ndarray, sample_rate: int = RATE) -> float:
    """Estimate musical tempo (`72..164 BPM`) via high-frequency onset flux autocorrelation."""
    mono = 0.5 * (stereo[:, 0] + stereo[:, 1])
    # Limit analysis to first 60s for instant startup.
    mono = mono[: min(len(mono), sample_rate * 60)]
    hop = 512
    n_frames = len(mono) // hop
    if n_frames < 80:
        return 112.0
    blocks = mono[: n_frames * hop].reshape(n_frames, hop)
    rms = np.sqrt(np.mean(blocks * blocks, axis=1) + 1e-12)
    flux = np.maximum(0.0, np.diff(rms, prepend=rms[0]))
    flux -= np.mean(flux)
    if float(np.std(flux)) < 1e-6:
        return 112.0

    fps = sample_rate / float(hop)
    min_lag = max(2, int(round(fps * 60.0 / 168.0)))
    max_lag = min(len(flux) // 2 - 1, int(round(fps * 60.0 / 68.0)))
    if max_lag <= min_lag + 2:
        return 112.0

    best_lag = min_lag
    best_corr = -1e9
    for lag in range(min_lag, max_lag + 1):
        a = flux[lag:]
        b = flux[:-lag]
        c = float(np.dot(a, b)) / (float(np.linalg.norm(a) * np.linalg.norm(b)) + 1e-12)
        # Gentle prior favoring danceable 85..138 BPM over half/double harmonics.
        cand_bpm = 60.0 * fps / lag
        prior = 1.0 + 0.08 * math.exp(-((cand_bpm - 110.0) / 32.0) ** 2)
        if c * prior > best_corr:
            best_corr = c * prior
            best_lag = lag

    bpm = 60.0 * fps / float(best_lag)
    while bpm < 72.0:
        bpm *= 2.0
    while bpm > 164.0:
        bpm *= 0.5
    return round(float(bpm), 1)


def estimate_key(stereo: np.ndarray, sample_rate: int = RATE) -> tuple[int, tuple[int, ...], str]:
    """Estimate tonic MIDI (`48..59`), scale intervals, and key label via 12-bin chroma correlation."""
    mono = 0.5 * (stereo[:, 0] + stereo[:, 1])
    mono = mono[: min(len(mono), sample_rate * 45)]
    n_fft = 4096
    hop = 2048
    n_frames = max(0, (len(mono) - n_fft) // hop)
    if n_frames < 4:
        return 57, MINOR_SCALE, 'Am'

    win = np.hanning(n_fft).astype(np.float32)
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sample_rate)
    valid = (freqs >= 65.0) & (freqs <= 2400.0)
    v_freqs = freqs[valid]
    midi_bins = np.rint(69.0 + 12.0 * np.log2(v_freqs / 440.0)).astype(np.int32) % 12

    chroma = np.zeros(12, dtype=np.float64)
    step = max(1, n_frames // 96)
    for i in range(0, n_frames, step):
        seg = mono[i * hop : i * hop + n_fft] * win
        mag = np.abs(np.fft.rfft(seg))[valid]
        np.add.at(chroma, midi_bins, mag)

    if float(np.sum(chroma)) < 1e-6:
        return 57, MINOR_SCALE, 'Am'
    chroma = (chroma - np.mean(chroma)) / (np.std(chroma) + 1e-9)

    best_score = -1e9
    best_root = 9  # A
    best_minor = True
    for root in range(12):
        maj_p = np.roll(_KS_MAJOR, root)
        min_p = np.roll(_KS_MINOR, root)
        maj_s = float(np.corrcoef(chroma, maj_p)[0, 1])
        min_s = float(np.corrcoef(chroma, min_p)[0, 1])
        if maj_s > best_score:
            best_score, best_root, best_minor = maj_s, root, False
        if min_s > best_score:
            best_score, best_root, best_minor = min_s, root, True

    base_midi = 48 + best_root
    scale = MINOR_SCALE if best_minor else MAJOR_SCALE
    name = f'{PITCH_NAMES[best_root]}{"m" if best_minor else ""}'
    return base_midi, scale, name


def _default_progression(base_midi: int, is_minor: bool) -> tuple[list[dict], dict, dict]:
    root_pc = base_midi % 12
    scale = MINOR_SCALE if is_minor else MAJOR_SCALE

    def cname(deg: int, suffix: str) -> str:
        pc = (root_pc + scale[deg % len(scale)]) % 12
        return f'{PITCH_NAMES[pc]}{suffix}'

    if is_minor:
        prog = [
            {'degree': 0, 'name': cname(0, 'm9'), 'voicing': [0, 2, 4, 6]},
            {'degree': 5, 'name': cname(5, 'maj7'), 'voicing': [0, 2, 4, 6]},
            {'degree': 2, 'name': cname(2, 'maj9'), 'voicing': [0, 2, 4, 8]},
            {'degree': 6, 'name': cname(6, '6'), 'voicing': [0, 2, 4, 5]},
        ]
        bright = {'degree': 2, 'name': cname(2, 'maj9'), 'voicing': [0, 2, 4, 8]}
        tension = {'degree': 4, 'name': cname(4, 'm7'), 'voicing': [0, 2, 4, 6]}
    else:
        prog = [
            {'degree': 0, 'name': cname(0, 'maj9'), 'voicing': [0, 2, 4, 8]},
            {'degree': 4, 'name': cname(4, '6'), 'voicing': [0, 2, 4, 5]},
            {'degree': 5, 'name': cname(5, 'm7'), 'voicing': [0, 2, 4, 6]},
            {'degree': 3, 'name': cname(3, 'maj7'), 'voicing': [0, 2, 4, 6]},
        ]
        bright = {'degree': 3, 'name': cname(3, 'maj9'), 'voicing': [0, 2, 4, 8]}
        tension = {'degree': 4, 'name': cname(4, '9'), 'voicing': [0, 2, 4, 8]}
    return prog, bright, tension


def separate_stems_numpy(stereo: np.ndarray, sample_rate: int = RATE) -> dict[str, np.ndarray]:
    """Fast pure-NumPy 4-stem separator (HPSS + Mid/Side Vocal + Sub-Bass crossover).

    Produces phase-coherent `(N, 2)` float32 `drums`, `bass`, `vocals`, and `other` stems
    whose sum reconstructs the original mix cleanly without requiring PyTorch/Demucs.
    """
    n_samples = len(stereo)
    n_fft = 2048
    hop = 512
    pad = n_fft // 2
    padded = np.pad(stereo, ((pad, pad + hop), (0, 0)), mode='reflect')
    n_frames = 1 + (len(padded) - n_fft) // hop
    win = np.hanning(n_fft).astype(np.float32)

    # Vectorized framing via stride tricks (zero Python sample loops).
    idx = np.arange(n_fft)[None, :] + np.arange(n_frames)[:, None] * hop
    fl = padded[idx, 0] * win[None, :]
    fr = padded[idx, 1] * win[None, :]
    spec_l = np.fft.rfft(fl, axis=1)
    spec_r = np.fft.rfft(fr, axis=1)

    mag_sum = 0.5 * (np.abs(spec_l) + np.abs(spec_r)) + 1e-9
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sample_rate)

    # 1) Fast Harmonic-Percussive separation via sliding median approximations (5-frame / 7-bin).
    def _smooth_time(m: np.ndarray, k: int = 9) -> np.ndarray:
        r = k // 2
        p = np.pad(m, ((r, r), (0, 0)), mode='edge')
        # Fast median over 5 strided temporal taps.
        stack = np.stack([p[0:len(m)], p[r // 2:len(m) + r // 2], p[r:len(m) + r],
                          p[r + r // 2:len(m) + r + r // 2], p[2 * r:len(m) + 2 * r]], axis=0)
        return np.median(stack, axis=0)

    def _smooth_freq(m: np.ndarray, k: int = 11) -> np.ndarray:
        r = k // 2
        p = np.pad(m, ((0, 0), (r, r)), mode='edge')
        stack = np.stack([p[:, 0:m.shape[1]], p[:, r // 2:m.shape[1] + r // 2], p[:, r:m.shape[1] + r],
                          p[:, r + r // 2:m.shape[1] + r + r // 2], p[:, 2 * r:m.shape[1] + 2 * r]], axis=0)
        return np.median(stack, axis=0)

    harm_e = _smooth_time(mag_sum)
    perc_e = _smooth_freq(mag_sum)
    hp_denom = harm_e * harm_e + perc_e * perc_e + 1e-12
    mask_perc = (perc_e * perc_e) / hp_denom
    mask_harm = 1.0 - mask_perc

    # 2) Smooth spectral crossovers for Bass (< 195 Hz) and Vocal center band (210..4600 Hz).
    bass_band = (1.0 / (1.0 + (freqs / 185.0) ** 6)).astype(np.float32)[None, :]
    vocal_band = (
        (1.0 / (1.0 + (210.0 / np.maximum(freqs, 1.0)) ** 6))
        * (1.0 / (1.0 + (freqs / 4600.0) ** 6))
    ).astype(np.float32)[None, :]

    # Center-panned Mid vs Stereo Side energy for vocal isolation.
    spec_mid = 0.5 * (spec_l + spec_r)
    spec_side = 0.5 * (spec_l - spec_r)
    mid_e = np.abs(spec_mid)
    side_e = np.abs(spec_side)
    center_ratio = np.clip((mid_e - 0.65 * side_e) / (mid_e + side_e + 1e-9), 0.0, 1.0)

    # Construct 4 complementary masks summing cleanly to 1.0 per bin/channel!
    m_bass = bass_band * (0.72 * mask_harm + 0.28)
    m_drums = np.clip(mask_perc * (1.0 - 0.65 * bass_band), 0.0, 1.0)
    rem = np.clip(1.0 - m_bass - m_drums, 0.0, 1.0)
    m_vocals = rem * vocal_band * center_ratio
    m_other = np.clip(rem - m_vocals, 0.0, 1.0)

    def _istft_stereo(sl: np.ndarray, sr: np.ndarray) -> np.ndarray:
        tl = np.fft.irfft(sl, n=n_fft, axis=1) * win[None, :]
        tr = np.fft.irfft(sr, n=n_fft, axis=1) * win[None, :]
        out = np.zeros((len(padded), 2), dtype=np.float32)
        norm = np.zeros(len(padded), dtype=np.float32)
        w2 = win * win
        for i in range(n_frames):
            s0 = i * hop
            out[s0 : s0 + n_fft, 0] += tl[i]
            out[s0 : s0 + n_fft, 1] += tr[i]
            norm[s0 : s0 + n_fft] += w2
        norm = np.maximum(norm, 1e-6)
        out[:, 0] /= norm
        out[:, 1] /= norm
        return out[pad : pad + n_samples]

    return {
        'drums': _istft_stereo(spec_l * m_drums, spec_r * m_drums),
        'bass': _istft_stereo(spec_l * m_bass, spec_r * m_bass),
        'vocals': _istft_stereo(spec_mid * m_vocals, spec_mid * m_vocals),
        'other': _istft_stereo(spec_l * m_other + spec_side * m_vocals, spec_r * m_other - spec_side * m_vocals),
    }


def generate_demo_song_pack(output_dir: Path, *, title: str = 'Sunset Groove (Demo)') -> Path:
    """Synthesize a vibrant 16-bar Latin-Pop/House 4-stem studio song pack (104 BPM, Am) in pure NumPy."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    bpm = 104.0
    beat_s = 60.0 / bpm
    step_s = beat_s / 4.0
    total_bars = 16
    total_steps = total_bars * 16
    n_samples = int(round(total_steps * step_s * RATE))

    drums = np.zeros((n_samples, 2), dtype=np.float32)
    bass = np.zeros((n_samples, 2), dtype=np.float32)
    vocals = np.zeros((n_samples, 2), dtype=np.float32)
    other = np.zeros((n_samples, 2), dtype=np.float32)

    rng = np.random.default_rng(42)

    def _add_mono(buf: np.ndarray, start: int, sig: np.ndarray, pan: float = 0.0) -> None:
        end = min(n_samples, start + len(sig))
        if end <= start:
            return
        seg = sig[: end - start]
        lg = math.sqrt(0.5 * (1.0 - pan)) * 1.4142
        rg = math.sqrt(0.5 * (1.0 + pan)) * 1.4142
        buf[start:end, 0] += seg * lg
        buf[start:end, 1] += seg * rg

    # Pre-synthesize crisp drum hits.
    t_k = np.arange(int(0.32 * RATE), dtype=np.float32) / RATE
    kick_sig = (0.78 * np.sin(2 * np.pi * (48.0 * t_k - 125.0 / 55.0 * np.exp(-55.0 * t_k))) * np.exp(-10.5 * t_k)
                + 0.20 * rng.standard_normal(len(t_k)).astype(np.float32) * np.exp(-160.0 * t_k))
    kick_sig = np.tanh(1.5 * kick_sig).astype(np.float32) * 0.72

    t_s = np.arange(int(0.22 * RATE), dtype=np.float32) / RATE
    sn_n = rng.standard_normal(len(t_s)).astype(np.float32)
    snare_sig = (0.38 * np.sin(2 * np.pi * 205.0 * t_s) * np.exp(-22.0 * t_s)
                 + 0.52 * (sn_n - np.roll(sn_n, 1) * 0.65) * np.exp(-18.0 * t_s))
    snare_sig = np.tanh(1.4 * snare_sig).astype(np.float32) * 0.56

    t_h = np.arange(int(0.08 * RATE), dtype=np.float32) / RATE
    h_n = rng.standard_normal(len(t_h)).astype(np.float32)
    hat_sig = (h_n - np.roll(h_n, 1) * 0.85) * np.exp(-55.0 * t_h) * 0.24

    t_oh = np.arange(int(0.26 * RATE), dtype=np.float32) / RATE
    oh_n = rng.standard_normal(len(t_oh)).astype(np.float32)
    ohat_sig = (oh_n - np.roll(oh_n, 1) * 0.85) * np.exp(-11.0 * t_oh) * 0.24

    # Am9 -> Fmaj7 -> Cmaj9 -> G6 progression (MIDI notes).
    chords = [
        (45, (57, 60, 64, 67, 71), 'Am9'),
        (41, (53, 57, 60, 64, 67), 'Fmaj7'),
        (48, (60, 64, 67, 71, 74), 'Cmaj9'),
        (43, (55, 59, 62, 64, 67), 'G6'),
    ]
    vocal_hooks = [
        [(0, 69, 3), (3, 72, 3), (6, 71, 2), (10, 69, 4), (14, 67, 2)],
        [(0, 69, 4), (6, 72, 2), (8, 74, 4), (12, 72, 4)],
        [(0, 76, 3), (3, 74, 3), (6, 72, 2), (10, 71, 4), (14, 69, 2)],
        [(0, 71, 4), (6, 69, 2), (8, 67, 4), (12, 69, 4)],
    ]

    for bar in range(total_bars):
        b_root, c_notes, _ = chords[bar % 4]
        bar_start = int(round(bar * 16 * step_s * RATE))
        is_chorus = (bar >= 4)

        # 1) Drums: Dembow / Latin-House pocket!
        for slot in range(16):
            st = int(round((bar * 16 + slot) * step_s * RATE))
            if slot in (0, 4, 8, 12):
                _add_mono(drums, st, kick_sig, 0.0)
            if slot in (3, 6, 11, 14):
                _add_mono(drums, st, snare_sig * (0.92 if slot in (6, 14) else 0.72), 0.08 if slot % 2 else -0.08)
            if is_chorus and slot % 2 == 0:
                _add_mono(drums, st, ohat_sig if slot == 14 else hat_sig, -0.15 if slot % 4 else 0.15)
            elif slot in (2, 6, 10, 14):
                _add_mono(drums, st, hat_sig * 0.85, 0.12)

        # 2) Bass: Deep syncopated sub + warm saw fundamental.
        for slot, semi_off, dur_steps in ((0, 0, 5), (6, 0, 2), (8, 7, 3), (12, 0, 3), (15, 12, 1)):
            st = int(round((bar * 16 + slot) * step_s * RATE))
            dur = int(round(dur_steps * step_s * 0.90 * RATE))
            t = np.arange(dur, dtype=np.float32) / RATE
            freq = 440.0 * (2.0 ** ((b_root + semi_off - 69.0) / 12.0))
            env = np.minimum(1.0, t / 0.008) * np.exp(-3.2 * t)
            sig = np.tanh(1.5 * (0.72 * np.sin(2 * np.pi * freq * t) + 0.28 * np.sin(4 * np.pi * freq * t))) * env * 0.54
            _add_mono(bass, st, sig.astype(np.float32), 0.0)

        # 3) Other: Strummed warm guitar/Rhodes chords on syncopated comping slots.
        for c_slot, c_dur_s, c_vel in ((0, 1.35, 0.42), (6, 0.55, 0.30), (10, 0.95, 0.36)):
            base_st = int(round((bar * 16 + c_slot) * step_s * RATE))
            dur = int(round(c_dur_s * RATE))
            t = np.arange(dur, dtype=np.float32) / RATE
            for idx, midi in enumerate(c_notes):
                st = base_st + idx * int(0.018 * RATE)
                freq = 440.0 * (2.0 ** ((midi - 69.0) / 12.0))
                env = np.minimum(1.0, t / 0.006) * np.exp(-2.8 * t)
                tone = (0.65 * np.sin(2 * np.pi * freq * t)
                        + 0.25 * np.sin(4 * np.pi * freq * t) * np.exp(-6.0 * t)
                        + 0.12 * np.sin(6 * np.pi * freq * t) * np.exp(-10.0 * t)) * env * (c_vel / len(c_notes)) * 1.45
                _add_mono(other, st, tone.astype(np.float32), -0.35 + 0.17 * idx)

        # 4) Vocals: Expressive formant vocal-chop hook + lush harmony choir!
        for v_slot, v_midi, v_steps in vocal_hooks[bar % 4]:
            st = int(round((bar * 16 + v_slot) * step_s * RATE))
            dur = int(round(v_steps * step_s * 0.94 * RATE))
            t = np.arange(dur, dtype=np.float32) / RATE
            f0 = 440.0 * (2.0 ** ((v_midi - 69.0) / 12.0))
            vib = 1.0 + 0.008 * np.sin(2 * np.pi * 5.4 * t) * np.minimum(1.0, t / 0.18)
            ph = np.cumsum(2 * np.pi * f0 * vib / RATE)
            # Vowel-like harmonic stack (rich 1st, 2nd, 3rd, 5th formants) + silky breath envelope.
            env = np.minimum(1.0, t / 0.032) * np.minimum(1.0, np.maximum(0.0, (t[-1] - t) / 0.055))
            v_wave = (0.55 * np.sin(ph) + 0.34 * np.sin(2 * ph) + 0.18 * np.sin(3 * ph) + 0.08 * np.sin(5 * ph))
            sig = np.tanh(1.15 * v_wave) * env * 0.38
            _add_mono(vocals, st, sig.astype(np.float32), 0.14 if (bar % 2 == 0) else -0.14)
            if is_chorus:
                # Lush +3rd / octave airy backing vocal layer in chorus bars.
                f_h = 440.0 * (2.0 ** ((v_midi + 3 - 69.0) / 12.0))
                ph_h = np.cumsum(2 * np.pi * f_h * vib / RATE)
                h_sig = (0.65 * np.sin(ph_h) + 0.25 * np.sin(2 * ph_h)) * env * 0.16
                _add_mono(vocals, st, h_sig.astype(np.float32), -0.35 if (bar % 2 == 0) else 0.35)

    for name, arr in (('drums', drums), ('bass', bass), ('vocals', vocals), ('other', other)):
        _write_stereo_wav(out / f'{name}.wav', arr)

    meta = {
        'title': title,
        'bpm': bpm,
        'base_midi': 57,
        'scale': list(MINOR_SCALE),
        'key_name': 'Am',
        'duration_s': round(n_samples / float(RATE), 2),
        'progression': [
            {'degree': 0, 'name': 'Am9', 'voicing': [0, 2, 4, 6]},
            {'degree': 5, 'name': 'Fmaj7', 'voicing': [0, 2, 4, 6]},
            {'degree': 2, 'name': 'Cmaj9', 'voicing': [0, 2, 4, 8]},
            {'degree': 6, 'name': 'G6', 'voicing': [0, 2, 4, 5]},
        ],
        'bright_chord': {'degree': 2, 'name': 'Cmaj9', 'voicing': [0, 2, 4, 8]},
        'tension_chord': {'degree': 4, 'name': 'Em7', 'voicing': [0, 2, 4, 6]},
        'separator': 'studio_synth_demo',
    }
    (out / 'song.json').write_text(json.dumps(meta, indent=2) + '\n', encoding='utf-8')
    return out


def prepare_song_pack(
    source_path: Path | str,
    output_dir: Path | str,
    *,
    bpm: float | None = None,
    fast: bool = False,
    title: str | None = None,
) -> Path:
    """Convert any audio file into a 4-stem CV-DAW Song Pack (`drums, bass, vocals, other + song.json`)."""
    src = Path(source_path).resolve()
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    if not src.is_file():
        raise FileNotFoundError(f'Audio file not found: {src}')

    with tempfile.TemporaryDirectory(prefix='cvdaw_song_') as tmp:
        tmp_path = Path(tmp)
        wav_path = _decode_any_audio_to_wav(src, tmp_path)
        stereo = _read_wav_stereo_48k(wav_path)
        est_bpm = float(bpm) if bpm is not None else estimate_bpm(stereo)
        base_midi, scale, key_name = estimate_key(stereo)
        is_minor = (scale == MINOR_SCALE)
        prog, bright, tension = _default_progression(base_midi, is_minor)

        used_sep = 'numpy_hpss_ms'
        demucs_bin = None if fast else shutil.which('demucs')
        if demucs_bin:
            res = subprocess.run(
                [demucs_bin, '-n', 'htdemucs', '-o', str(tmp_path / 'demucs_out'), str(wav_path)],
                capture_output=True, text=True, check=False,
            )
            stem_dir = tmp_path / 'demucs_out' / 'htdemucs' / wav_path.stem
            if res.returncode == 0 and all((stem_dir / f'{s}.wav').is_file() for s in ('drums', 'bass', 'vocals', 'other')):
                for s in ('drums', 'bass', 'vocals', 'other'):
                    _write_stereo_wav(out / f'{s}.wav', _read_wav_stereo_48k(stem_dir / f'{s}.wav'))
                used_sep = 'htdemucs'

        if used_sep != 'htdemucs':
            stems = separate_stems_numpy(stereo)
            for s in ('drums', 'bass', 'vocals', 'other'):
                _write_stereo_wav(out / f'{s}.wav', stems[s])

        meta = {
            'title': title or src.stem.replace('_', ' ').replace('-', ' ').strip(),
            'bpm': est_bpm,
            'base_midi': int(base_midi),
            'scale': list(scale),
            'key_name': key_name,
            'duration_s': round(len(stereo) / float(RATE), 2),
            'progression': prog,
            'bright_chord': bright,
            'tension_chord': tension,
            'separator': used_sep,
            'source_hash': hashlib.sha1(str(src).encode('utf-8')).hexdigest()[:10],
        }
        (out / 'song.json').write_text(json.dumps(meta, indent=2) + '\n', encoding='utf-8')
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description='CV-DAW Song Pack Preparer (4-stem WAV + song.json)')
    parser.add_argument('source', nargs='?', help='Ruta a archivo de audio (.wav, .mp3, .m4a, .flac)')
    parser.add_argument('-o', '--output', type=Path, default=None, help='Carpeta de salida del Song Pack')
    parser.add_argument('--demo', nargs='?', const='songs/sunset_groove', default=None,
                        help='Genera el Song Pack demo de 4 stems listo para mezclar (por defecto: songs/sunset_groove)')
    parser.add_argument('--bpm', type=float, default=None, help='Forzar BPM manual (opcional)')
    parser.add_argument('--fast', action='store_true', help='Usar separador NumPy ultrarrápido (omite Demucs)')
    parser.add_argument('--title', type=str, default=None, help='Título personalizado en HUD')
    args = parser.parse_args()

    if args.demo is not None:
        out_dir = Path(args.output or args.demo)
        pack = generate_demo_song_pack(out_dir, title=args.title or 'Sunset Groove (Demo)')
        meta = json.loads((pack / 'song.json').read_text(encoding='utf-8'))
        print(f'[SongPack] Demo listo -> {pack} ({meta["title"]}, {meta["bpm"]} BPM, {meta["key_name"]}, {meta["duration_s"]}s)')
        return

    if not args.source:
        parser.error('Indica un archivo de audio o usa --demo para generar un Song Pack de prueba.')
    src = Path(args.source)
    out_dir = args.output or (Path('songs') / src.stem)
    pack = prepare_song_pack(src, out_dir, bpm=args.bpm, fast=args.fast, title=args.title)
    meta = json.loads((pack / 'song.json').read_text(encoding='utf-8'))
    print(
        f'[SongPack] Listo -> {pack} ({meta["title"]} | {meta["bpm"]} BPM | {meta["key_name"]} | '
        f'separador={meta["separator"]} | {meta["duration_s"]}s)'
    )


if __name__ == '__main__':
    main()
