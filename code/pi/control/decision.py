"""Decision policies: when to commit to a move, and which move to throw.

From beat 3 (ARMED) the game reads vision.latest() every poll_ms and passes it to
the policy's update(). update() returns a Decision once, at the moment the policy
commits, and None otherwise. The game then throws at once - unless that would
land the hand before the predicted SHOOT, in which case it waits.

HoldPolicy (the default) reads the throw as it forms. The human pumps a fist on
every beat and only forms their gesture around SHOOT, so it waits for that:
  - It commits as soon as one gesture is seen, usable (fresh, confident, not
    "none"), on every frame for hold_ms.
  - A fist only counts as rock once the pump is over, i.e. on frames captured
    after SHOOT was confirmed. Before that a fist is just the pump. Every throw
    also starts as a fist, so rock needs a longer hold: rock_hold_ms.
  - If nothing has been held by the deadline (pred + deadline_ms), it commits on
    the latest reading, or the fallback move if that reading isn't usable.
  - Early rock (with a glove, start_round(early_rock=True)): if the reading still
    shows a fist at pred - rock_commit_ms and nothing is committed, it commits
    rock then ("early rock"), so the hand starts paper in time. Until pred +
    rock_revise_ms it keeps counting: paper or scissors held for hold_ms gives one
    more Decision, which revises it (Decision.revises = "rock"). Paper and
    scissors are decided as before.

The holds are set in ms and counted in frames, so the policy measures the frame
rate each round (the median gap between new frames): 25 ms is 3 frames at
120 fps, 4 at 147 fps. It is the rate the policy actually gets frames at, so a
slower model or a skipped frame is taken into account.

FixedOffsetPolicy reads vision once, at pred + fixed_offset_ms. It was the first
design and is kept for comparison: before SHOOT it mostly sees the pumping fist.
"""

import dataclasses
import statistics
from abc import ABC, abstractmethod
from dataclasses import dataclass

from config import GESTURES

BEATS = {"rock": "paper", "paper": "scissors", "scissors": "rock"}  # gesture -> what beats it


@dataclass
class Decision:
    """A committed move, and what it was based on."""
    move: str           # what the hand throws
    reading: object     # the GesturePrediction it came from (None if there was none)
    t: float            # when the policy committed
    how: str            # e.g. "paper on 3 frames in a row (...)", "deadline: fallback"
    fallback: str = ""  # why the fallback move was used ("" if it wasn't)
    revises: str = ""   # the gesture this corrects ("rock": an early rock), or "" 


def problem_with(reading, now, config):
    """Why a vision reading can't be used, or "" if it can."""
    if reading is None:
        return "no reading yet"
    age_ms = (now - reading.t_capture) * 1000
    if age_ms > config.stale_ms or age_ms < 0:
        return f"stale ({age_ms:.0f} ms old)"
    if reading.label == "none":
        return "no gesture seen ('none')"
    if reading.confidence < config.min_confidence:
        return f"low confidence ({reading.confidence:.2f})"
    return ""


class DecisionPolicy(ABC):
    """Base class: the shared bookkeeping. Subclasses say when to commit."""

    name = ""
    deadline_name = "deadline"

    def __init__(self, config, rng):
        self.cfg, self.rng = config, rng
        self.start_round(pred=0.0)

    def start_round(self, pred, early_rock=False):
        """Beat 3: a new round, with SHOOT predicted at pred. early_rock: commit a fist
        still showing at pred - rock_commit_ms (HoldPolicy, with a glove)."""
        self.pred = pred
        self.early_rock = early_rock
        self.pump_over_at = None     # set by shoot_confirmed()
        self.first_readable = None   # capture time of the first frame that showed the throw
        self.first_readable_label = ""
        self.decided = False
        self._last_frame = None
        self._gaps = []              # seconds between the new frames seen this round

    def fps(self):
        """The frame rate vision delivered this round (from the median gap between
        new frames), or None until the second frame."""
        return 1 / statistics.median(self._gaps) if self._gaps else None

    def shoot_confirmed(self, t):
        """SHOOT was confirmed at t: the pump is over, so from now on a fist means rock."""
        self.pump_over_at = t

    def shows_throw(self, reading, now):
        """Does this reading show the human's throw? Usable, and a fist only after the pump."""
        if problem_with(reading, now, self.cfg):
            return False
        if reading.label == "rock":
            return self.pump_over_at is not None and reading.t_capture >= self.pump_over_at
        return True

    def update(self, now, reading):
        """Called every poll_ms with vision.latest(). Returns the Decision when the
        policy commits, else None. (It keeps noting the first readable frame after
        committing too, so the log can show how early or late the commit was.)"""
        new_frame = reading is not None and reading.t_capture != self._last_frame
        if new_frame:
            if self._last_frame is not None and reading.t_capture > self._last_frame:
                self._gaps.append(reading.t_capture - self._last_frame)
            self._last_frame = reading.t_capture
            if self.first_readable is None and self.shows_throw(reading, now):
                self.first_readable, self.first_readable_label = reading.t_capture, reading.label
        if self.decided:
            return self.revise(now, reading) if new_frame else None
        decision = self.on_new_frame(now, reading) if new_frame else None
        if decision is None:
            decision = self.early(now, reading)
        if decision is None and now >= self.deadline():
            decision = self.decide_on(reading, now, self.deadline_name)
        self.decided = decision is not None
        return decision

    @abstractmethod
    def deadline(self):
        """The time by which the policy commits, whatever it has seen."""

    def on_new_frame(self, now, reading):
        """A new frame arrived: commit on it? (Default: no, wait for the deadline.)"""
        return None

    def early(self, now, reading):
        """Commit before the deadline on something else? (Default: no.)"""
        return None

    def revise(self, now, reading):
        """After committing, a new frame: a Decision that corrects it? (Default: no.)"""
        return None

    def decide_on(self, reading, now, why):
        """Commit on this reading if it is usable, else on the fallback move."""
        problem = problem_with(reading, now, self.cfg)
        if problem:
            return Decision(self.fallback_move(), reading, now, f"{why}: fallback", problem)
        return Decision(BEATS[reading.label], reading, now, f"{why}: {reading.label}")

    def fallback_move(self):
        if self.cfg.fallback_move == "random":
            return self.rng.choice(GESTURES)
        return self.cfg.fallback_move


class HoldPolicy(DecisionPolicy):
    """Commit once the human's throw is readable and steady, or at the deadline."""

    name = "hold"

    def start_round(self, pred, early_rock=False):
        super().start_round(pred, early_rock)
        self.streak_label, self.streak = None, 0
        self.fist_looked_for = False  # early rock: checked at pred - rock_commit_ms
        self.revisable = False        # early rock committed, not corrected yet

    def deadline(self):
        return self.pred + self.cfg.deadline_ms / 1000

    def on_new_frame(self, now, reading):
        if not self.shows_throw(reading, now):
            self.streak_label, self.streak = None, 0  # e.g. the pumping fist: count again
            return None
        if reading.label == self.streak_label:
            self.streak += 1
        else:
            self.streak_label, self.streak = reading.label, 1
        fps = self.fps()
        if fps is None or self.streak < self.frames_needed(reading.label, fps):
            return None
        return Decision(BEATS[reading.label], reading, now,
                        f"{reading.label} on {self.streak} frames in a row "
                        f"({self.streak * 1000 / fps:.0f} ms at {fps:.0f} fps)")

    def early(self, now, reading):
        """Early rock: a fist still showing at pred - rock_commit_ms, looked at once."""
        if (not self.early_rock or self.cfg.rock_commit_ms is None or self.fist_looked_for
                or now < self.pred - self.cfg.rock_commit_ms / 1000):
            return None
        self.fist_looked_for = True
        if problem_with(reading, now, self.cfg) or reading.label != "rock":
            return None
        self.revisable = True
        return Decision(BEATS["rock"], reading, now, "early rock")

    def revise(self, now, reading):
        """After an early rock, until pred + rock_revise_ms: paper or scissors held for
        the normal hold corrects it, once."""
        if not self.revisable or now > self.pred + self.cfg.rock_revise_ms / 1000:
            return None
        d = self.on_new_frame(now, reading)
        if d is None or d.reading.label == "rock":
            return None
        self.revisable = False
        return dataclasses.replace(d, revises="rock")

    def frames_needed(self, label, fps):
        """hold_ms (rock_hold_ms for rock) as frames at fps, to the nearest frame."""
        ms = self.cfg.rock_hold_ms if label == "rock" else self.cfg.hold_ms
        return max(1, int(ms * fps / 1000 + 0.5))  # not round(): that rounds 2.5 down to 2


class FixedOffsetPolicy(DecisionPolicy):
    """Read vision once at pred + fixed_offset_ms (the first design, for comparison)."""

    name = "fixed"
    deadline_name = "fixed time"

    def deadline(self):
        return self.pred + self.cfg.fixed_offset_ms / 1000


POLICIES = {"hold": HoldPolicy, "fixed": FixedOffsetPolicy}


def make_policy(config, rng):
    """The policy named by config.policy."""
    return POLICIES[config.policy](config, rng)
