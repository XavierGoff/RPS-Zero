"""Audio onset trigger using the PS3 Eye mic array.

Detects a loud onset (a clap, or "shoot!") by comparing the energy of each
short audio block to an adaptive background noise floor.

Test on the Pi (from the pi/ folder, venv active):
    python audio/trigger.py --ratio 4 --refractory 1
"""

import argparse
import queue
import time

import numpy as np
import sounddevice as sd


def find_input_device(name_contains="USB Camera", fallback_index=None):
    """Return the index of the first input device whose name matches, else the fallback."""
    for index, dev in enumerate(sd.query_devices()):
        if name_contains in dev["name"] and dev["max_input_channels"] > 0:
            return index
    if fallback_index is not None:
        return fallback_index
    raise RuntimeError(f"No input device matching {name_contains!r}:\n{sd.query_devices()}")


class Trigger:
    """Fires once per loud onset, delivering the time.monotonic() timestamp.

    Detections go into self.events (a queue) and, if given, to on_trigger(t).
    on_trigger runs on the audio thread, so keep it quick.
    """

    def __init__(self, on_trigger=None, device_name="USB Camera", fallback_index=None,
                 samplerate=16000, blocksize=256, ratio=4.0, refractory=1.0,
                 floor_adapt=0.05, min_floor=1e-4):
        """Find the mic and set up the detector. Call start() to begin listening."""
        self.device = find_input_device(device_name, fallback_index)
        # Use up to 4 channels: the PS3 Eye has 4, a plain USB mic may have 1.
        self.channels = min(4, sd.query_devices(self.device)["max_input_channels"])
        self.samplerate = samplerate
        self.blocksize = blocksize      # 256 samples at 16 kHz = 16 ms per block
        self.ratio = ratio              # fire when RMS > ratio * noise floor
        self.refractory = refractory    # seconds to ignore after a trigger
        self.floor_adapt = floor_adapt  # how fast the noise floor follows quiet sound
        self.min_floor = min_floor      # stops the floor reaching zero in silence

        self.on_trigger = on_trigger
        self.events = queue.Queue()
        self.floor = min_floor
        self.rms = 0.0
        self.clipped_blocks = 0
        self._last_trigger = -float("inf")
        self._stream = None

    def _callback(self, indata, frames, time_info, status):
        """Called by sounddevice for every block: measure energy and detect onsets."""
        now = time.monotonic()
        mono = indata.mean(axis=1)  # mix channels to mono

        # Shouting can clip at +/-1.0. A clipped block is still clearly loud, so
        # it can still trigger, but we count it and keep it out of the noise floor.
        clipped = np.abs(mono).max() >= 0.99
        if clipped:
            self.clipped_blocks += 1

        self.rms = float(np.sqrt(np.mean(mono ** 2)))
        loud = self.rms > self.ratio * self.floor

        if loud and now - self._last_trigger > self.refractory:
            self._last_trigger = now
            # Timestamp is when this block reached us; true onset is up to one
            # block (16 ms) plus audio buffer latency earlier.
            self.events.put(now)
            if self.on_trigger:
                self.on_trigger(now)

        # Only quiet, unclipped blocks update the floor, so a shout doesn't raise it.
        if not loud and not clipped:
            self.floor += self.floor_adapt * (self.rms - self.floor)
            self.floor = max(self.floor, self.min_floor)

    def start(self):
        """Open the input stream and start listening."""
        self._stream = sd.InputStream(device=self.device, channels=self.channels,
                                      samplerate=self.samplerate, blocksize=self.blocksize,
                                      dtype="float32", callback=self._callback)
        self._stream.start()

    def stop(self):
        """Stop listening and close the stream."""
        if self._stream is not None:
            self._stream.stop()
            self._stream.close()
            self._stream = None

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, *exc):
        self.stop()


if __name__ == "__main__":
    # Tuning test: clap or say "shoot" and watch the levels.
    parser = argparse.ArgumentParser(description="Tune the audio onset trigger.")
    parser.add_argument("--ratio", type=float, default=4.0,
                        help="fire when RMS > ratio * noise floor (default 4.0)")
    parser.add_argument("--refractory", type=float, default=1.0,
                        help="seconds to ignore after a trigger (default 1.0)")
    args = parser.parse_args()

    with Trigger(on_trigger=lambda t: print(f"TRIGGER at {t:.3f}"),
                 ratio=args.ratio, refractory=args.refractory) as trig:
        print(f"Listening on device {trig.device} "
              f"({sd.query_devices(trig.device)['name']}), {trig.channels} ch. Ctrl+C to stop.")
        try:
            while True:
                time.sleep(0.5)
                print(f"rms {trig.rms:.4f}  floor {trig.floor:.4f}  "
                      f"threshold {trig.ratio * trig.floor:.4f}  clipped {trig.clipped_blocks}")
        except KeyboardInterrupt:
            pass
