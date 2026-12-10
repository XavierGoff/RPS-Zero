"""The vision interface: what the game needs from any gesture recogniser.

FakeVision (fake_vision.py) and RealVision (real_vision.py) both implement
Vision, and tests/test_vision_contract.py checks that they follow the same rules.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass

LABELS = ("rock", "paper", "scissors", "none")


@dataclass(frozen=True)
class GesturePrediction:
    """One vision result.

    label       one of LABELS: the most likely class
    probs       {label: probability} for every one of LABELS, summing to 1
    confidence  probs[label]
    t_capture   time.monotonic() when the FRAME was captured (not when the model
                finished with it), so the game knows how old the reading is

    Build one with from_probs() (a model that outputs probabilities) or
    from_label() (one that only outputs a label and a score), which keep the
    fields consistent.
    """
    label: str
    probs: dict
    confidence: float
    t_capture: float

    @classmethod
    def from_probs(cls, probs, t_capture):
        """Prediction from class probabilities: the label is the most likely one."""
        probs = {k: float(probs[k]) for k in LABELS}
        label = max(LABELS, key=probs.get)
        return cls(label, probs, probs[label], t_capture)

    @classmethod
    def from_label(cls, label, confidence, t_capture):
        """Prediction from a label and its confidence; the rest is shared equally."""
        if label not in LABELS:
            raise ValueError(f"unknown label {label!r}, expected one of {LABELS}")
        if not 1 / len(LABELS) < confidence <= 1:
            raise ValueError(f"confidence {confidence} must be above {1 / len(LABELS)} "
                             "and at most 1")
        rest = (1 - confidence) / (len(LABELS) - 1)
        probs = {k: (confidence if k == label else rest) for k in LABELS}
        return cls(label, probs, confidence, t_capture)


class Vision(ABC):
    """A gesture recogniser that keeps predicting in the background.

    Rules for every implementation (checked by tests/test_vision_contract.py):
      - latest() never waits for the camera or the model: it returns the newest
        prediction at once, or None before the first one.
      - t_capture uses time.monotonic(), like the audio, and never goes backwards.
      - stop() can be called twice.
    """

    @abstractmethod
    def start(self):
        """Open the camera and start predicting in the background."""

    @abstractmethod
    def stop(self):
        """Stop predicting and release the camera."""

    @abstractmethod
    def latest(self):
        """Return the newest GesturePrediction, or None if there isn't one yet."""
