"""The hand interface: what the game needs from the robotic hand.

This file is the spec for the real hand (control/real_hand.py); the full
version, with timings, is in control/README.md ("Hand interface spec").
FakeHand and RealHand both implement Hand, and tests/test_hand_contract.py
checks that they follow the same rules.

Poses:
    READY   fist, wrist closed, elbow at the top of the pump: ready to pump
    REST    relaxed: hand open, wrist closed, elbow at the raised end
    rock / paper / scissors: the throws (finger and wrist angles are yours to choose)

The elbow and the fingers move separately: pumps on the beats, then shoot() - the
elbow's full stroke, which the game starts from the beat timing so that it lands
at SHOOT - and throw(gesture), the fingers and wrist, as soon as the game decides.

Rules:
  1. Commands start a motion and return at once (within 20 ms); they don't wait
     for it to finish. Only start() and safe_stop() may block.
  2. A new command replaces the one in progress: the hand heads straight for the
     new target (e.g. throw() during a pump, ready_pose() during a throw).
  3. safe_stop() never raises, works from any state (mid-move, before start(),
     called twice) and returns only once the hand is still.
"""

from abc import ABC, abstractmethod

from config import GESTURES  # ("rock", "paper", "scissors")


class Hand(ABC):
    """The robotic hand, as the game sees it."""

    @abstractmethod
    def start(self):
        """Connect to the servos, power them and go to REST. May block (called once)."""

    @abstractmethod
    def ready_pose(self):
        """Go to READY. Returns at once."""

    @abstractmethod
    def pump(self, down_s=None):
        """One short elbow pump in time with a beat: down and back up to READY, the
        up-stroke down_s after the down-stroke (the game passes half a beat; None: the
        hand's own default). Returns at once."""

    @abstractmethod
    def shoot(self):
        """The elbow's full stroke, from the top of the pump to the shoot end; the
        fingers and wrist stay as they are. The game starts it
        estimated_shoot_time_s() before SHOOT, whether or not it has decided yet.
        Returns at once."""

    @abstractmethod
    def throw(self, gesture):
        """Form gesture with the fingers and wrist together, in one update; the elbow
        stays as it is.

        gesture is one of GESTURES; anything else raises ValueError. Returns at once.
        """

    @abstractmethod
    def beckon(self):
        """The hand beckons back - "challenge accepted" (main.py --start duel): palm up,
        elbow at the top of the pump, the fingers curl and open twice, then READY.
        Returns at once; it takes estimated_beckon_time_s()."""

    @abstractmethod
    def dismiss(self):
        """The hand has won the match (main.py --first-to): READY, then the wrist to its
        paper position with the fingers still closed, then the fingers open and close
        four times, ending open, then READY. Returns at once; it takes
        estimated_dismiss_time_s(), and a newer command cancels the rest."""

    @abstractmethod
    def reset(self):
        """Stop whatever is in progress and go to REST. Returns at once."""

    @abstractmethod
    def safe_stop(self):
        """Shut down safely: go to REST, wait until the hand is still, then release
        (or hold) the servos. Never raises; fine before start(), mid-move, or twice.
        Returns only once the hand is still - never cut power mid-move."""

    @abstractmethod
    def estimated_move_time_s(self, gesture):
        """Seconds from throw(gesture) until the fingers and wrist have formed the
        gesture, from the fist.

        The game plans the throw with this, so measure it. Pure: no hardware access.
        Raises ValueError for anything not in GESTURES.
        """

    @abstractmethod
    def estimated_beckon_time_s(self):
        """Seconds from beckon() until the hand is back at READY. Pure: no hardware."""

    @abstractmethod
    def estimated_dismiss_time_s(self):
        """Seconds from dismiss() until the hand is back at READY. Pure: no hardware."""

    @abstractmethod
    def estimated_shoot_time_s(self):
        """Seconds the shoot() stroke takes. The game starts the stroke this long before
        SHOOT. Pure: no hardware access."""
