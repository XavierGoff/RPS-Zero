"""FileAudio must give the same events as `python audio/cadence.py --file`, at the
times they would arrive live. Uses the laptop clip if it is there (data/ is
gitignored), on a SimClock so it runs in a second rather than 31 s."""

import unittest
from pathlib import Path

from audio.cadence import ShootDetector
from audio.sources import FileAudio, load_wav
from clock import SimClock

CLIP = (Path(__file__).resolve().parents[2] / "data" / "laptop_audio" / "p00"
        / "voice_20261111-190512.wav")


@unittest.skipUnless(CLIP.exists(), f"needs {CLIP.name} in data/laptop_audio/p00/")
class FileAudioReplay(unittest.TestCase):
    def setUp(self):
        clock = SimClock(100.0)                       # any start time: events are relative to it
        audio = FileAudio(CLIP, clock)
        audio.start()
        self.arrivals = []                            # (arrived at, event), times from the start
        while True:
            event = audio.get(timeout=0.05)
            if event is None:
                continue
            if event[0] == "end":
                break
            relative = list(event)
            relative[1] -= 100.0
            if event[0] == "shoot":
                relative[2] -= 100.0                  # detected_at is a time too
            self.arrivals.append((clock.now() - 100.0, tuple(relative)))

    def cadence_events(self):
        """What cadence.py's own --file mode finds, the same way it runs it."""
        audio, sr = load_wav(CLIP)
        events = []
        det = ShootDetector(sr, on_beat=lambda t, n, p: events.append(("beat", t, n)),
                            on_shoot=lambda t, at: events.append(("shoot", t, at)),
                            on_reject=lambda t, why: events.append(("reject", t, why)))
        for i in range(0, len(audio) - det.frame_len + 1, det.frame_len):
            det.process(audio[i:i + det.frame_len], i / sr)
        return events

    def test_same_events_as_cadence(self):
        ours = [(e[0], round(e[1], 6)) + ((e[2],) if e[0] == "beat" else ())
                for _, e in self.arrivals]
        theirs = [(e[0], round(e[1], 6)) + ((e[2],) if e[0] == "beat" else ())
                  for e in self.cadence_events()]
        self.assertEqual(ours, theirs)
        self.assertEqual(sum(e[0] == "shoot" for _, e in self.arrivals), 6)

    def test_events_arrive_when_they_would_live(self):
        for arrived, event in self.arrivals:
            if event[0] == "shoot":
                self.assertAlmostEqual(arrived, event[2], delta=0.011)  # at detected_at
            elif event[0] == "beat":
                self.assertTrue(0.07 <= arrived - event[1] <= 0.12, arrived - event[1])


if __name__ == "__main__":
    unittest.main()
