# Playing and voicing custom moves

A left hip drop plays a phone chime (MIDI 64). A right drop plays a phonk cowbell (56). Both add a tamborzão hit (62) on the drum bus and a short chord-root sub on the bass bus. Face the camera with both hips and shoulders visible. Lower either hip, lift it, and drop it again. Alternating sides also works. The first drop is playable as soon as the tracker has a previous torso pose. Knees and ankles can be outside the frame.

Each drop starts a six-sixteenth-note syncopated kick and rim-click pattern that the next drop extends. Recognizing a full `quadradinho` clip holds that pocket for the profile’s phrase length. The shipped quadradinho profile works for individual drops immediately. To recognize the full phrase, record examples under `datasets/moves/quadradinho/` and enable DTW or train a TCN containing that label.

## Give a recorded move its own sound

Place `profile.json` beside the recordings in `datasets/moves/<label>/`. Restart the app after editing. The composer loads shipped profiles at startup. Passing `--dtw-dir /path/to/moves` also loads profiles beside that dataset’s clips. A directional label such as `turn_left` can have its own profile or inherit the one for `turn`. Editing JSON leaves recorded clips and trained weights intact.

For example, the shipped `kakaka` signature is a handclap followed by four scale degrees over a bright three-bar progression.

```json
{
  "riff": [0, 2, 4, 2],
  "percussion": 39,
  "mood": "bright",
  "bars": 3,
  "filter_hz": 1350,
  "reverb": 0.20,
  "sidechain": 0.16
}
```

| Field | Values and effect |
| --- | --- |
| `riff` | Up to eight integer scale-degree offsets, each from −14 to 14. Notes start one sixteenth apart relative to the current chord. An empty list leaves the lead free. |
| `percussion` | MIDI note on the full move’s quantized chord transition. Defaults to open hat (46). |
| `mood` | `bright`, `tension`, or `drop` selects the harmonic and groove variation. The default `auto` uses the existing label-based variation. |
| `bars` | Integer 1–8. Defaults to 3. |
| `filter_hz` | Signed pad and lead cutoff offset at full strength, −3000 to 3000 Hz. Defaults to 800. |
| `reverb`, `sidechain` | Additional send depth at full strength. Ranges are 0–1 and 0–0.78, with defaults of 0.14 and 0.10. Existing mixer limits apply. |
| `left_hit`, `right_hit`, `layer_hit` | Quadradinho’s per-side and shared percussion notes. Defaults are 64, 56, and 62. Choosing the same side and layer note produces one strike. |
| `sub` | Quadradinho’s 100 ms chord-root bass accent on each drop. Defaults to `true`. |

Supported percussion notes are 36, 37, 38, 39, 41, 42, 45, 46, 48, 49, 51, 56, 60, 61, 62, 64, and 83. The kick (36) shares the composer’s 190 ms kick guard. Dedicated synthesis for the expanded percussion notes comes from the instruments branch. The pre-merge engine plays its fallback articulation.

An unprofiled label keeps the three-bar groove, transition chord, and open hat. An invalid profile produces a startup warning and falls back to the available defaults. Audio updates perform in-memory lookups.

## Timing and priority

The tracker measures left-minus-right hip height in torso lengths, corrects for shoulder roll, and requires the descending hip to move relative to the shoulders. The onset threshold is 0.09 torso lengths of tilt and 0.40 torso lengths per second of tilt velocity. A 0.065 reversal rearms the same side. The tracker also reports lateral pelvis excursion in torso lengths and the phase angle in radians about the slowly adapting shoulder-relative center. Losing the visible torso resets the detector. The first frame after reacquisition establishes a new baseline.

Hip drops use the existing lower-body move channel. The composer schedules a qualifying hit 160 audio frames (3.3 ms at 48 kHz) beyond the supplied engine frame. Camera capture, pose inference, and the output device add their own latency.

DTW scores each template’s two-dimensional shoulder, elbow, wrist, knee, hip-elevation, and torso-lean signals. The score combines the fraction active (55%), movement span (25%), and directional reversals (20%). A label uses its median template score. The TCN measures the current recognition window using the same score, so existing exported models work without retraining.

Complexity maps to custom priority 90–96 and a 0.75–1.0 s upper-body spotlight. At complexity 0.50 or higher, a recognized custom move also protects against incidental foot steps. A forming move gains that protection at confidence 0.48. Distinct hip-drop accents still play on the lower channel. Before completion, custom confidence above 0.32 gradually opens the profile’s filter, reverb, and sidechain envelopes and shapes groove drive. Fluency rises with a 110 ms time constant and releases over 300 ms.
