"""Camera + glove: one reading for the decision policy.

fuse() is the rule, on plain probabilities. fused_reading() applies it to what
the game has each poll (the camera's GesturePrediction and the glove's
GloveReading) and keeps both inputs, so they can be logged with the round.
"""

from dataclasses import dataclass

from config import CONFIG, GESTURES
from vision.gesture import GesturePrediction


def fuse(camera, glove, glove_confidence, glove_fault, min_glove_conf=CONFIG.glove_min_conf,
         weight=CONFIG.glove_weight, floor=CONFIG.glove_floor):
    """Combine the camera's probabilities with the glove's scores.

    camera            {label: probability} for rock, paper and scissors (and "none",
                      if the camera has it), or None if vision is off or has no
                      prediction yet
    glove             {gesture: score} for rock, paper and scissors, summing to 1
    glove_confidence  the glove's confidence, 0..1
    glove_fault       True if the glove's reading can't be trusted (a wiring fault,
                      an I2C error, or no recent sample)
    weight, floor     glove_weight (1.0) and glove_floor (0.05), see below

    The glove's scores are sharp, not calibrated probabilities: two fingers
    through a fixed formula (glove/flex.py, scores_of), so a fully open hand
    scores rock ~0.02, or exactly 0 at the clamp. Each score is first tempered:
        max(score, floor) ** weight
    The floor stops a single glove score from ruling a gesture out (a 0 would
    veto it whatever the camera sees); the weight says how far to trust the
    scores (1 = as they are, below 1 softer, 0 = ignore the glove).

    The rule:
      1. A faulted glove, or one less confident than min_glove_conf
         (glove_min_conf, 0.3), is left out: the camera's probabilities come back
         unchanged (None if there are none).
      2. No camera prediction: the glove's tempered scores alone, renormalised.
      3. Otherwise multiply: fused ~ camera * max(glove, floor) ** weight, per
         gesture, renormalised. Where the two agree the result is surer than
         either; where they disagree it is less sure (the hand may fall back), and
         the surer of the two can win. The glove can't tell whether a hand is in
         view, only which shape the fingers make, so the camera's "none" share is
         kept as it is and only its rock/paper/scissors share is redistributed.
         If the product is 0 for every gesture (only possible with floor 0, or a
         camera with nothing on rock/paper/scissors), there is nothing to
         combine: the camera's probabilities, unchanged.

    Returns a new dict (the inputs are not changed), or None.
    """
    if glove_fault or glove_confidence < min_glove_conf:
        return None if camera is None else dict(camera)
    tempered = {g: max(glove[g], floor) ** weight for g in GESTURES}
    if camera is None:
        total = sum(tempered.values())
        return {g: t / total for g, t in tempered.items()}
    product = {g: camera[g] * tempered[g] for g in GESTURES}
    total = sum(product.values())
    if total <= 0:
        return dict(camera)
    share = sum(camera[g] for g in GESTURES)  # the camera's rock + paper + scissors
    fused = dict(camera)
    fused.update({g: share * p / total for g, p in product.items()})
    return fused


@dataclass(frozen=True)
class Fused:
    """One poll's inputs, and what the policy is given."""
    reading: GesturePrediction | None  # for the policy: the fused prediction
    camera: GesturePrediction | None   # vision.latest()
    glove: object                      # glove.latest(): a GloveReading, or None
    glove_fault: str                   # why the glove can't be trusted ("" if it can)
    glove_used: bool                   # did the glove change the reading?

    @property
    def source(self):
        """Where the reading came from: "camera", "glove", "camera+glove", or ""."""
        if self.reading is None:
            return ""
        if not self.glove_used:
            return "camera"
        return "glove" if self.camera is None else "camera+glove"

    def describe(self):
        """For the DECIDE line, e.g. "camera paper 0.55 + glove paper 0.80 (conf 0.90)
        -> paper 0.80", or why the glove was left out."""
        if self.glove_fault:
            return f"glove left out: {self.glove_fault}"
        g = self.glove
        shape = max(GESTURES, key=g.scores.get)
        glove = f"glove {shape} {g.scores[shape]:.2f} (conf {g.confidence:.2f})"
        if not self.glove_used:
            return f"{glove} left out: below glove_min_conf"
        camera = (f"camera {self.camera.label} {self.camera.confidence:.2f}"
                  if self.camera else "no camera")
        return f"{camera} + {glove} -> {self.reading.label} {self.reading.confidence:.2f}"


def glove_problem(glove, now, config=CONFIG):
    """Why this GloveReading can't be trusted at `now`, or "" if it can."""
    if glove is None:
        return "no glove reading yet"
    age_ms = (now - glove.t_ns / 1e9) * 1000
    if age_ms > config.stale_ms or age_ms < 0:  # e.g. a hung I2C bus
        return f"stale glove reading ({age_ms:.0f} ms old)"
    return "; ".join(f"{finger}: {why}" for finger, why in glove.faults.items() if why)


def fused_reading(camera, glove, now, config=CONFIG):
    """Fuse vision.latest() and glove.latest() at `now` (time.monotonic()). Returns a
    Fused, whose .reading is what the decision policy acts on:
      - camera only: the camera's GesturePrediction itself, unchanged
      - fused: a new one with the fused probabilities, at the camera frame's
        t_capture (so the policy's holds still count camera frames)
      - glove alone: one from the glove's scores ("none" 0), at the sample's time
      - None if there is neither
    """
    fault = glove_problem(glove, now, config)
    usable = not fault and glove.confidence >= config.glove_min_conf
    if not usable:
        return Fused(camera, camera, glove, fault, False)
    probs = fuse(camera.probs if camera else None, glove.scores, glove.confidence, False,
                 config.glove_min_conf, config.glove_weight, config.glove_floor)
    t = camera.t_capture if camera else glove.t_ns / 1e9
    reading = GesturePrediction.from_probs({"none": 0.0, **probs}, t)
    return Fused(reading, camera, glove, "", True)
