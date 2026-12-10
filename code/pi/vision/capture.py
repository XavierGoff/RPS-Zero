"""Low-latency PS3 Eye capture for the Raspberry Pi.

A background thread reads frames as fast as the camera delivers them and keeps
only the newest one, so whoever calls read() never works on a stale frame.

Test on the Pi (from the pi/ folder, venv active):
    python vision/capture.py
"""

import subprocess
import threading
import time

import cv2

# Manual exposure settings from DECISIONS.md (Decision 2). Order matters:
# auto modes must be switched off before the manual values will stick.
DEFAULT_CONTROLS = {
    "auto_exposure": 1,          # 1 = manual exposure
    "gain_automatic": 0,         # 0 = manual gain
    "exposure": 60,              # 4 Dec: was 30; 60 with the lamp + white background, still sharp
    "gain": 63,                  # 4 Dec: was 20; 63 is the maximum
    "power_line_frequency": 1,   # 1 = 50 Hz (UK mains), avoids light flicker
}


def set_controls(device, controls):
    """Apply each v4l2 control in order with v4l2-ctl."""
    for name, value in controls.items():
        subprocess.run(["v4l2-ctl", "-d", device, f"--set-ctrl={name}={value}"],
                       check=True)


def get_controls(device, names):
    """Read controls back with v4l2-ctl; returns {name: value} as ints."""
    out = subprocess.run(["v4l2-ctl", "-d", device, f"--get-ctrl={','.join(names)}"],
                         check=True, capture_output=True, text=True).stdout
    # Output looks like "exposure: 30" or, for menu controls,
    # "power_line_frequency: 1 (50 Hz)" - so keep only the first token.
    return {k.strip(): int(v.split()[0])
            for k, v in (line.split(":", 1) for line in out.splitlines())}


class Camera:
    """PS3 Eye camera with a background thread that keeps only the latest frame."""

    def __init__(self, device="/dev/video0", width=320, height=240, fps=187,
                 controls=None, warmup_frames=30):
        """Open the camera, apply manual controls, discard warm-up frames, start the thread."""
        self.device = device
        self.controls = dict(DEFAULT_CONTROLS if controls is None else controls)

        self.cap = cv2.VideoCapture(device, cv2.CAP_V4L2)
        if not self.cap.isOpened():
            raise RuntimeError(f"Could not open camera {device}")
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"YUYV"))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.cap.set(cv2.CAP_PROP_FPS, fps)

        # Must come AFTER opening: OpenCV opening the device can reset controls.
        set_controls(device, self.controls)

        for _ in range(warmup_frames):  # let the sensor settle on the new settings
            self.cap.read()

        # Shared state, guarded by a condition so read() can wait for new frames.
        self._cond = threading.Condition()
        self._frame, self._timestamp, self._frame_id = None, 0.0, -1
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self):
        """Background thread: read frames forever, overwriting the previous one."""
        while self._running:
            ok, frame = self.cap.read()
            t = time.monotonic()  # time the frame was read (same clock as audio)
            if not ok:
                continue
            with self._cond:
                self._frame, self._timestamp = frame, t
                self._frame_id += 1
                self._cond.notify_all()

    def read(self, newer_than=None, timeout=1.0):
        """Return (frame, timestamp, frame_id) for the latest frame.

        Pass the last frame_id you processed as newer_than to wait for a fresh
        frame instead of getting the same one twice.
        """
        last = -1 if newer_than is None else newer_than
        with self._cond:
            if not self._cond.wait_for(lambda: self._frame_id > last, timeout):
                raise TimeoutError("No new frame from camera")
            return self._frame, self._timestamp, self._frame_id

    def close(self):
        """Stop the thread and release the camera."""
        self._running = False
        self._thread.join(timeout=1.0)
        self.cap.release()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


if __name__ == "__main__":
    # Hardware test: delivered fps, brightness and whether the controls stuck.
    with Camera() as cam:
        frame, _, start_id = cam.read()
        print(f"Frame shape: {frame.shape}")

        start = time.monotonic()
        brightness, last_id = [], start_id
        while time.monotonic() - start < 5.0:
            frame, _, last_id = cam.read(newer_than=last_id)
            brightness.append(frame.mean())
        elapsed = time.monotonic() - start

        print(f"Delivered fps: {(last_id - start_id) / elapsed:.1f}")
        print(f"Mean brightness (0-255): {sum(brightness) / len(brightness):.1f}")

        actual = get_controls(cam.device, list(cam.controls))
        for name, wanted in cam.controls.items():
            status = "OK" if actual.get(name) == wanted else "MISMATCH"
            print(f"  {name}: wanted {wanted}, got {actual.get(name)}  {status}")
