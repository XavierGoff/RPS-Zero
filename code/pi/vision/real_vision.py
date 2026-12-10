"""RealVision: the PS3 Eye and the trained model behind the Vision interface.

The model is pi/vision/model_hog_lr.npz, trained on the laptop by
training/train_final.py (HogModel reads it, save_model() writes it). start()
opens vision.capture.Camera() and runs a background thread:

    frame, t, frame_id = camera.read(newer_than=last_id)  # waits for a NEW frame
    grey = greyscale, as tools/record_pi.py saved the training clips
    x = hog(downsample(grey))                             # vision/features.py
    probs = softmax(coef @ ((x - mean) / scale) + intercept)
    latest = GesturePrediction.from_probs(probs, t_capture=t)

t is the frame's own time.monotonic() from Camera, not when inference finished,
so the game can tell how old a reading is. Camera keeps only the newest frame, so
when inference is slower than the camera the frames in between are skipped.
latest() returns the newest prediction (None before the first) and
latest_frame() the frame it was made from, both without waiting; rates() gives
the camera's and the model's frame rates over the last frames (for the camera
window, vision/display.py). stop() stops the thread, closes the camera and says
the mean inference time (features + model) and the frames processed per second.
With model_path=None there is no model: only the frames (tools/camera_view.py
--no-model). Only numpy and OpenCV here: no scikit-learn or scikit-image on the Pi.

Check it on the Pi (needs the camera and the model, moves nothing):
    cd pi
    RPS_REAL_VISION=1 python -m unittest tests.test_vision_contract -v
and play with:  python pi/main.py --vision real
"""

import threading
import time
from collections import deque
from pathlib import Path

import numpy as np

from vision.features import N_FEATURES, downsample, hog
from vision.gesture import LABELS, GesturePrediction, Vision

MODEL_PATH = Path(__file__).resolve().parent / "model_hog_lr.npz"
READ_TIMEOUT_S = 0.5  # wait this long for a new frame, then check whether to stop
RATE_FRAMES = 60      # rates() counts over the last this many frames


def save_model(path, mean, scale, coef, intercept, labels, window, persons, clips, date):
    """Write a model file as HogModel reads it (training/train_final.py does this).
    labels: the class of each row of coef; persons and clips: who it was trained on
    and how many clips of each; window: (from, to) in s after SHOOT."""
    np.savez_compressed(path, mean=mean, scale=scale, coef=coef, intercept=intercept,
                        labels=np.array(labels), window=np.array(window, dtype=float),
                        persons=np.array(persons), clips=np.array(clips, dtype=int),
                        date=np.array(date))


class HogModel:
    """The trained model: standardise the HOG features, then multinomial logistic
    regression (dot + softmax), with the numbers training/train_final.py exported."""

    def __init__(self, path=MODEL_PATH):
        self.path = Path(path)
        try:
            z = np.load(self.path, allow_pickle=False)
        except FileNotFoundError:
            raise FileNotFoundError(f"no model at {self.path}: train one on the laptop with "
                                    "python training/train_final.py and copy it here") from None
        with z:
            self.mean, self.scale = z["mean"], z["scale"]
            self.coef, self.intercept = z["coef"], z["intercept"]
            self.labels = [str(label) for label in z["labels"]]
            self.window = tuple(float(t) for t in z["window"])
            self.persons = [str(person) for person in z["persons"]]
            self.clips = [int(n) for n in z["clips"]]
            self.date = str(z["date"])
        if sorted(self.labels) != sorted(LABELS) or self.coef.shape != (len(LABELS), N_FEATURES):
            raise ValueError(f"{self.path} has labels {self.labels} and coefficients "
                             f"{self.coef.shape}; the game needs {list(LABELS)} and "
                             f"{(len(LABELS), N_FEATURES)}")

    def predict(self, x):
        """Probabilities in self.labels' order, for one feature vector (or one per row)."""
        logits = ((x - self.mean) / self.scale) @ self.coef.T + self.intercept
        e = np.exp(logits - logits.max(axis=-1, keepdims=True))
        return e / e.sum(axis=-1, keepdims=True)

    def probs(self, grey):
        """{label: probability} for one 240x320 greyscale frame."""
        return dict(zip(self.labels, self.predict(hog(downsample(grey))).tolist()))

    def describe(self):
        trained = ", ".join(f"{p} {n}" for p, n in zip(self.persons, self.clips))
        return (f"{self.path.name}, trained {self.date} on {sum(self.clips)} clips ({trained}), "
                f"frames SHOOT +{self.window[0]:.2f} to +{self.window[1]:.2f} s")


def grey(frame):
    """The camera's BGR frame in greyscale, converted as tools/record_pi.py saved the
    training clips. A greyscale frame (e.g. a recorded one) is used as it is."""
    if frame.ndim == 2:
        return frame
    import cv2  # the Pi has OpenCV (the camera needs it); the laptop tests don't
    return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)


class RealVision(Vision):
    """PS3 Eye + HogModel. main.py passes only say. camera: anything with
    read(newer_than, timeout) and close() like vision.capture.Camera (the tests pass
    a fake); without one, start() opens the PS3 Eye."""

    def __init__(self, model_path=MODEL_PATH, camera=None, say=None):
        # loaded now, so a missing model stops main.py at once; None: no model, frames only
        self.model = None if model_path is None else HogModel(model_path)
        self.camera = camera
        self.say = say or (lambda message: print(f"[vision] {message}"))
        self._lock = threading.Lock()
        self._latest = None        # the newest prediction (always None without a model)
        self._latest_frame = None  # (the frame it was made from, that frame's capture time)
        self._recent = deque(maxlen=RATE_FRAMES)  # (capture time, frame id) of the last frames
        self._running = False
        self._thread = None
        self.frames = 0      # frames turned into predictions
        self.skipped = 0     # camera frames that came and went while inference was busy
        self.infer_s = 0.0   # time spent on features + model, in total
        self.first_t = self.last_t = None  # capture times of the first and last of them

    def start(self):
        if self.camera is None:
            from vision.capture import Camera  # OpenCV: only on the Pi
            self.camera = Camera()
        self.say(f"model {self.model.describe()}" if self.model else "no model: frames only")
        self._running = True
        self._thread = threading.Thread(target=self._loop, name="vision", daemon=True)
        self._thread.start()

    def _loop(self):
        last_id = None
        while self._running:
            try:
                frame, t, frame_id = self.camera.read(newer_than=last_id, timeout=READ_TIMEOUT_S)
            except TimeoutError:
                continue  # no new frame: latest() keeps the last prediction, going stale
            if last_id is not None:
                self.skipped += frame_id - last_id - 1
            last_id = frame_id
            started = time.perf_counter()
            prediction = (GesturePrediction.from_probs(self.model.probs(grey(frame)), t_capture=t)
                          if self.model else None)
            self.infer_s += time.perf_counter() - started
            with self._lock:
                self._latest, self._latest_frame = prediction, (frame, t)
                self._recent.append((t, frame_id))
            self.frames += 1
            if self.first_t is None:
                self.first_t = t
            self.last_t = t

    def latest(self):
        with self._lock:
            return self._latest

    def latest_frame(self):
        """(frame, t_capture): the frame the newest prediction was made from, as the
        camera gave it, and its capture time. None before the first. Never waits."""
        with self._lock:
            return self._latest_frame

    def rates(self):
        """(camera fps, model fps) over the last RATE_FRAMES frames: how fast the camera
        delivers frames, and how many of them get a prediction (None without a model).
        (None, None) until there are two frames."""
        with self._lock:
            recent = list(self._recent)
        span = recent[-1][0] - recent[0][0] if len(recent) > 1 else 0.0
        if span <= 0:
            return None, None
        camera = (recent[-1][1] - recent[0][1]) / span
        return camera, ((len(recent) - 1) / span if self.model else None)

    def stop(self):
        """Stop the thread, close the camera and say how fast it ran. Safe to call twice."""
        if self._thread is None:
            return  # never started, or stopped already
        self._running = False
        self._thread.join(timeout=2 * READ_TIMEOUT_S)
        self._thread = None
        self.camera.close()
        self.say(self.timing())

    def infer_ms(self):
        """Mean features + model time per frame, in ms."""
        return self.infer_s / self.frames * 1000 if self.frames else 0.0

    def fps(self):
        """Frames processed per second, over the camera times of the first and last."""
        span = self.last_t - self.first_t if self.frames > 1 else 0.0
        return (self.frames - 1) / span if span > 0 else 0.0

    def timing(self):
        work = (f"inference {self.infer_ms():.1f} ms per frame on average" if self.model
                else "no model")
        return (f"{self.frames} frames processed, {self.fps():.1f} per second; {work}; "
                f"{self.skipped} camera frames skipped while it was busy")
