"""Where the game's audio events come from: the live mic, or a recording.

Both give the same event tuples as cadence.Listener, timed with the game's clock:
    ("beat", t, n, predicted_shoot), ("shoot", t, detected_at), ("reject", t, reason)
and a recording adds ("end", t) when it runs out. get(timeout) returns the next
event, or None if nothing arrives within timeout seconds.

cadence.py is used as it is: LiveAudio wraps its Listener, FileAudio feeds its
ShootDetector (strict "sh" check, the default in both).
"""

import queue
import wave
from collections import deque

import numpy as np

from audio.cadence import EYE_NAME, ShootDetector
from clock import Clock


class LiveAudio:
    """The PS3 Eye mic (or the default mic if it isn't plugged in), via cadence.Listener."""

    def __init__(self, say=print):
        from audio.cadence import Listener  # needs sounddevice, so only imported for live audio
        self.listener = Listener(EYE_NAME, fallback_to_default=True)
        if self.listener.used_default:
            say(f"PS3 Eye mic not found, using the default input: {self.listener.name}")

    def start(self):
        self.listener.start()

    def stop(self):
        self.listener.stop()

    def get(self, timeout):
        try:
            return self.listener.events.get(timeout=timeout)
        except queue.Empty:
            return None


def load_wav(path):
    """Read a 16-bit WAV and mix it to mono float (-1..1), as the live mode does."""
    with wave.open(str(path), "rb") as w:
        if w.getsampwidth() != 2:
            raise ValueError(f"{path}: only 16-bit PCM WAV is supported")
        channels, sr = w.getnchannels(), w.getframerate()
        raw = w.readframes(w.getnframes())
    audio = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    return audio.reshape(-1, channels).mean(axis=1), sr


class FileAudio:
    """Replays a WAV through cadence's ShootDetector at real-time pace.

    There is no thread: get() feeds the detector each 10 ms frame once the clock
    reaches the moment that frame would have finished arriving live, so events
    come out when they would have live (a beat ~90 ms after it starts). The
    file's first sample is at the time start() is called.
    """

    def __init__(self, path, clock=None):
        self.clock = clock or Clock()
        self.audio, sr = load_wav(path)
        self.events = deque()
        self.detector = ShootDetector(
            sr,
            on_beat=lambda t, n, predicted: self.events.append(("beat", t, n, predicted)),
            on_shoot=lambda t, detected_at: self.events.append(("shoot", t, detected_at)),
            on_reject=lambda t, reason: self.events.append(("reject", t, reason)))
        self.frame_len = self.detector.frame_len
        self.frame_s = self.frame_len / sr
        self.n_frames = len(self.audio) // self.frame_len
        self.duration_s = len(self.audio) / sr
        self.next_frame = 0
        self.t0 = None
        self.ended = False

    def start(self):
        self.t0 = self.clock.now()

    def stop(self):
        pass

    def get(self, timeout):
        deadline = self.clock.now() + timeout
        while not self.events:
            if self.next_frame >= self.n_frames:
                if not self.ended:
                    self.ended = True
                    return ("end", self.clock.now())
                self.clock.sleep(deadline - self.clock.now())
                return None
            i = self.next_frame
            ready_at = self.t0 + (i + 1) * self.frame_s  # when frame i has fully arrived
            if ready_at > deadline:
                self.clock.sleep(deadline - self.clock.now())
                return None
            self.clock.sleep(ready_at - self.clock.now())
            self.detector.process(self.audio[i * self.frame_len:(i + 1) * self.frame_len],
                                  self.t0 + i * self.frame_s)
            self.next_frame += 1
        return self.events.popleft()
