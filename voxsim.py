#!/usr/bin/env python3
"""voxsim - Vox Continental style organ simulator: plays a MIDI file to a WAV file.

Twelve oscillators and their octave dividers, drawbar mixtures measured on a
recording, one vibrato per oscillator. The measured values are in voxsim_data.npz.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d

__version__ = "1.0.0"
SR = 22050              # sample rate, Hz
HOP = 11                # samples between two envelope points
LOW, KEYS = 36, 49      # C2..C6
SONG_LENGTH = 248.546   # seconds, for --song
VIB_RATE = 7.7          # Hz
MAX_LENGTH = 1800       # seconds, longest MIDI file accepted


def load_data():
    here = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent))
    with np.load(here / "voxsim_data.npz") as z:
        return {k: z[k] for k in z.files}


def play(notes, data, registration=5, vibrato=True, song=False, gate_ms=2.5, tail=0.5):
    """notes: list of (start s, end s, MIDI key). Returns mono float samples, peak 0.8."""
    notes = [n for n in notes if LOW <= n[2] < LOW + KEYS]
    if not notes:
        raise ValueError("no note between C2 and C6")
    np_ = len(data["freq"])
    length = SONG_LENGTH if song else max(b for _, b, _ in notes) + tail
    n = int(length * SR)
    m = n // HOP + 1
    tt = np.arange(m) * HOP / SR
    t = np.arange(n) / SR

    # which keys are down
    g = np.zeros((KEYS, m), np.float32)
    for a, b, k in notes:
        i = int(a * SR / HOP)
        g[k - LOW, i:max(i + 1, int(b * SR / HOP))] = 1

    # keys -> level of every generator, through the drawbars
    if song:
        starts, base, harm = data["song_t"], data["song_base"], data["song_harm"]
    else:
        r = registration - 1
        starts, base, harm = np.zeros(1), data["reg_base"][r:r + 1], data["reg_harm"][r:r + 1]
    idx = np.clip(np.searchsorted(starts, tt + 1e-6) - 1, 0, None)
    A = np.zeros((np_, m), np.float32)
    for i in np.unique(idx):
        q = idx == i
        A[:, q] = np.sqrt((base[i].T @ g[:, q]) ** 2 + harm[i].T @ g[:, q])
    A = gaussian_filter1d(A, gate_ms / 1000 * SR / HOP / 2, axis=1)

    # vibrato, as a time shift of the oscillators
    if song:
        D = np.interp(t, data["song_vib_t"], data["song_vib"])
        D[:int(72.3 * SR)] = 0
    elif vibrato:
        psi = 2 * np.pi * VIB_RATE * t
        D = data["vib_scale"] * sum(a * np.cos(h * psi) + b * np.sin(h * psi)
                                    for h, a, b in data["vib_shape"])
    else:
        D = np.zeros(n)

    y = np.zeros(n, np.float32)
    th = np.random.default_rng(3).uniform(0, 2 * np.pi, 12)
    for j in range(np_):
        if A[j].max() < 1e-4:
            continue
        p = LOW + j
        a = np.interp(t, tt, A[j]).astype(np.float32)
        ph = (2 * np.pi * data["freq"][j] * (t - data["vib_depth"][p % 12] * D)
              + data["phase"][j] + th[j % 12] * 2 ** (j // 12))
        y += a * np.cos(ph).astype(np.float32)
        if p < 96:
            y += a * 0.10 * np.cos(3 * ph).astype(np.float32)
        if p < 84:
            y += a * 0.04 * np.cos(5 * ph).astype(np.float32)
    if song:
        y *= np.where(t > 247.3, np.clip((248.49 - t) / 1.2, 0, 1), 1)
    peak = np.abs(y).max()
    return y * (0.8 / peak) if peak > 0 else y


def read_midi(path, channel=None):
    """Notes of a MIDI file, drums (channel 10) left out. Overlaps of a key are merged."""
    import mido
    now, down, notes = 0.0, {}, []
    midi = mido.MidiFile(path)
    if midi.type == 2:
        raise ValueError("MIDI type 2 is not supported")
    if not 0 < midi.ticks_per_beat < 0x8000:
        raise ValueError("this MIDI time division is not supported")
    for msg in midi:
        now += msg.time
        if now > MAX_LENGTH:
            raise ValueError(f"longer than {MAX_LENGTH // 60} minutes")
        if msg.type not in ("note_on", "note_off"):
            continue
        ch = msg.channel + 1
        if ch != channel if channel else ch == 10:
            continue
        k = msg.note
        if msg.type == "note_on" and msg.velocity:
            start, count = down.get(k, (now, 0))
            down[k] = (start, count + 1)
        elif k in down:
            start, count = down[k]
            if count > 1:
                down[k] = (start, count - 1)
            else:
                notes.append((start, now, k))
                del down[k]
    notes += [(start, now, k) for k, (start, _) in down.items()]
    return sorted(notes)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="voxsim", description=__doc__.split("\n")[0])
    ap.add_argument("midi", help="input MIDI file")
    ap.add_argument("-o", "--output", help="output WAV file (default: next to the MIDI file)")
    ap.add_argument("-r", "--registration", type=int, choices=range(1, 10), default=5,
                    metavar="1-9", help="drawbar setting, 1 to 9 (default 5)")
    ap.add_argument("--no-vibrato", action="store_true", help="switch the vibrato off")
    ap.add_argument("--song", action="store_true",
                    help="use the drawbar changes and vibrato measured through the reference "
                         "recording (length fixed to 4:08.5); needs a MIDI file aligned to it")
    ap.add_argument("--channel", type=int, choices=range(1, 17), metavar="1-16",
                    help="play only this MIDI channel (default: all but 10)")
    ap.add_argument("--version", action="version", version=__version__)
    a = ap.parse_args(argv)
    out = a.output or str(Path(a.midi).with_suffix(".wav"))
    try:
        try:
            notes = read_midi(a.midi, a.channel)
        except (EOFError, KeyError, IndexError, TypeError, ZeroDivisionError) as e:
            raise ValueError("damaged MIDI file") from e
        except Exception as e:
            if type(e).__module__.startswith("mido"):
                raise ValueError("damaged MIDI file") from e
            raise
        y = play(notes, load_data(), a.registration, not a.no_vibrato, a.song)
        import soundfile as sf
        sf.write(out, y, SR)
    except (OSError, ValueError, TypeError, RuntimeError) as e:
        print(f"voxsim: {a.midi}: {str(e) or type(e).__name__}", file=sys.stderr)
        return 1
    print(f"{out}: {len(notes)} notes, {len(y) / SR:.1f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
