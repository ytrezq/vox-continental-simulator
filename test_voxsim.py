#!/usr/bin/env python3
"""Tests for voxsim: python test_voxsim.py"""
import contextlib
import io
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import mido
import numpy as np
import soundfile as sf
from scipy.signal import hilbert

import voxsim

SR = voxsim.SR
DATA = voxsim.load_data()


def on(key, time=0, channel=0):
    return mido.Message("note_on", note=key, velocity=64, time=time, channel=channel)


def off(key, time=0, channel=0):
    return mido.Message("note_off", note=key, velocity=0, time=time, channel=channel)


def cents(f, ref):
    return 1200 * np.log2(f / ref)


def partial(y, freq):
    """Exact frequency of the strongest partial within a semitone of freq."""
    n = 1 << 19
    s = np.abs(np.fft.rfft(y * np.hanning(len(y)), n))
    f = np.fft.rfftfreq(n, 1 / SR)
    s[(f < freq * 2 ** (-1 / 12)) | (f > freq * 2 ** (1 / 12))] = 0
    return f[s.argmax()]


class Base(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)

    def midi(self, events, name="in.mid", type=0, ticks=480):
        """480 ticks at the default tempo = 0.5 s."""
        m = mido.MidiFile(type=type, ticks_per_beat=ticks)
        m.tracks.append(mido.MidiTrack(events))
        m.save(self.dir / name)
        return self.dir / name

    def raw(self, data, name="raw.mid"):
        (self.dir / name).write_bytes(data)
        return self.dir / name

    def cli(self, path, *args):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = voxsim.main([str(path), *map(str, args)])
        return code, out.getvalue(), err.getvalue()

    def render(self, path, *args):
        wav = self.dir / "out.wav"
        code, _, err = self.cli(path, "-o", wav, *args)
        self.assertEqual(code, 0, err)
        y, sr = sf.read(wav)
        self.assertEqual((sr, y.ndim), (SR, 1))
        self.assertTrue(np.isfinite(y).all())
        self.assertAlmostEqual(np.abs(y).max(), 0.8, places=3)
        return y

    def assert_clean_error(self, path, *args):
        """Exit code 1 and one line that says something after the file name."""
        code, _, err = self.cli(path, *args)
        self.assertEqual(code, 1)
        self.assertEqual(len(err.strip().splitlines()), 1, err)
        self.assertTrue(err.startswith(f"voxsim: {path}: "), err)
        self.assertTrue(err[len(f"voxsim: {path}: "):].strip(), "empty message")


class Sound(Base):
    def test_every_registration(self):
        path = self.midi([on(69), off(69, 1920)])
        seen = []
        for r in range(1, 10):
            for extra in ([], ["--no-vibrato"]):
                with self.subTest(registration=r, extra=extra):
                    y = self.render(path, "-r", r, *extra)
                    self.assertEqual(len(y), int(2.5 * SR))
                    if extra:
                        self.assertTrue(0 < cents(partial(y[:2 * SR], 440), 440) < 45)
                        seen.append(y)
        for i in range(9):
            for j in range(i):
                self.assertGreater(np.abs(seen[i] - seen[j]).max(), 1e-3, (i + 1, j + 1))

    def test_every_key_in_tune(self):
        for key in range(voxsim.LOW, voxsim.LOW + voxsim.KEYS):
            y = voxsim.play([(0, 1, key)], DATA, vibrato=False)
            ref = 440 * 2 ** ((key - 69) / 12)
            # the 8' partial can be weak: accept the 16', 8' or 4' one
            best = min(abs(cents(partial(y[:SR], ref * m), ref * m)) for m in (.5, 1, 2))
            self.assertLess(best, 50, key)

    def test_vibrato_rate(self):
        def wobble(vibrato):
            y = voxsim.play([(0, 4, 69)], DATA, vibrato=vibrato)[:4 * SR]
            s = np.fft.fft(y)
            f = np.fft.fftfreq(len(y), 1 / SR)
            s[np.abs(np.abs(f) - 445) > 60] = 0
            phase = np.unwrap(np.angle(hilbert(np.fft.ifft(s).real)))
            inst = (np.diff(phase) * SR / 2 / np.pi)[SR // 2:-SR // 2]
            inst = inst - inst.mean()
            spec = np.abs(np.fft.rfft(inst * np.hanning(len(inst)), 1 << 19))
            f = np.fft.rfftfreq(1 << 19, 1 / SR)
            return f[spec.argmax()], spec[np.abs(f - 7.7) < 0.3].max()

        rate, depth = wobble(True)
        self.assertAlmostEqual(rate, 7.7, delta=0.1)
        self.assertGreater(depth, 10 * wobble(False)[1])    # and none without vibrato

    def test_silence_between_notes(self):
        y = self.render(self.midi([on(60), off(60, 480), on(64, 960), off(64, 480)]))
        self.assertEqual(np.abs(y[int(.52 * SR):int(1.48 * SR)]).max(), 0)
        self.assertEqual(np.abs(y[int(2.02 * SR):]).max(), 0)
        self.assertGreater(np.abs(y[int(1.6 * SR):int(1.9 * SR)]).max(), .1)

    def test_very_short_and_zero_length(self):
        for ticks in (0, 1):
            with self.subTest(ticks=ticks):
                self.render(self.midi([on(69), off(69, ticks)]))

    def test_song_mode_with_short_file(self):
        y = self.render(self.midi([on(69), off(69, 960)]), "--song")
        self.assertEqual(len(y), int(voxsim.SONG_LENGTH * SR))
        self.assertEqual(np.abs(y[int(1.1 * SR):]).max(), 0)


class Reading(Base):
    def notes(self, events, **kw):
        return [(round(a, 4), round(b, 4), k)
                for a, b, k in voxsim.read_midi(self.midi(events), **kw)]

    def test_overlap_across_channels(self):
        ev = [on(60), on(60, 480, 1), off(60, 480, 0), off(60, 480, 1)]
        self.assertEqual(self.notes(ev), [(0, 1.5, 60)])
        self.assertEqual(self.notes(ev, channel=1), [(0, 1, 60)])
        self.assertEqual(self.notes(ev, channel=2), [(.5, 1.5, 60)])

    def test_channel_10(self):
        ev = [on(60), on(40, 0, 9), off(40, 480, 9), off(60, 480)]
        self.assertEqual(self.notes(ev), [(0, 1, 60)])
        self.assertEqual(self.notes(ev, channel=10), [(0, .5, 40)])

    def test_tempo_change(self):
        ev = [on(60), off(60, 480), mido.MetaMessage("set_tempo", tempo=1000000),
              on(62), off(62, 480)]
        self.assertEqual(self.notes(ev), [(0, .5, 60), (.5, 1.5, 62)])

    def test_velocity_zero_stray_off_and_unreleased(self):
        ev = [off(50), on(60), mido.Message("note_on", note=60, velocity=0, time=480),
              on(62), off(61, 480)]
        self.assertEqual(self.notes(ev), [(0, .5, 60), (.5, 1, 62)])

    def test_out_of_range(self):
        self.assert_clean_error(self.midi([on(35), off(35, 480), on(85), off(85, 480)]))
        a = self.render(self.midi([on(36), on(20), off(36, 480), off(20)]))
        b = self.render(self.midi([on(36), off(36, 480)]))
        np.testing.assert_array_equal(a, b)
        self.render(self.midi([on(84), off(84, 480)]))


class Errors(Base):
    def test_missing_empty_garbage(self):
        good = self.midi([on(69), off(69, 480)]).read_bytes()
        self.assert_clean_error(self.dir / "missing.mid")
        self.assert_clean_error(self.midi([], "nothing.mid"))
        self.assert_clean_error(self.raw(b"\xf3\x11 not a midi file" * 20))
        self.assert_clean_error(self.raw(good[:22] + b"\x00\xff\xfe\x90\xff\xff" * 9))
        for n in (0, 3, 10, 14, 20, len(good) - 6):
            with self.subTest(bytes=n):
                self.assert_clean_error(self.raw(good[:n]))

    def test_unsupported_headers(self):
        good = self.midi([on(69), off(69, 480)]).read_bytes()
        self.assert_clean_error(self.midi([on(69), off(69, 480)], type=2))
        for division in (0, 0xE728):        # 0, and SMPTE time code
            with self.subTest(division=division):
                self.assert_clean_error(
                    self.raw(good[:12] + struct.pack(">H", division) + good[14:]))

    def test_bad_key_signature(self):
        track = b"\x00\xff\x59\x02\x5f\x00\x00\xff\x2f\x00"
        self.assert_clean_error(self.raw(
            b"MThd" + struct.pack(">IHHH", 6, 0, 1, 480) +
            b"MTrk" + struct.pack(">I", len(track)) + track))

    def test_bad_output(self):
        path = self.midi([on(69), off(69, 480)])
        for out in ("no/such/dir/x.wav", "x.unknown", "noextension", "."):
            with self.subTest(out=out):
                self.assert_clean_error(path, "-o", self.dir / out)

    def test_absurd_length_is_refused_before_synthesis(self):
        path = self.midi([on(69), off(69, 0x0FFFFFFF)])
        with mock.patch.object(voxsim, "play", side_effect=AssertionError("play called")) as p:
            self.assert_clean_error(path)
        p.assert_not_called()

    def test_default_output_and_exit_codes(self):
        path = self.midi([on(69), off(69, 480)])
        script = str(Path(voxsim.__file__).resolve())
        r = subprocess.run([sys.executable, script, str(path)], capture_output=True, text=True)
        self.assertEqual((r.returncode, r.stderr), (0, ""))
        self.assertTrue(path.with_suffix(".wav").exists())
        r = subprocess.run([sys.executable, script, str(self.raw(b""))],
                           capture_output=True, text=True)
        self.assertEqual(r.returncode, 1)
        self.assertNotIn("Traceback", r.stderr)


if __name__ == "__main__":
    unittest.main()
