"""The hand counts the rounds itself: a metronome as the game's beat source.

Metronome has the same interface as audio/sources.LiveAudio and
glove/imu_beats.ImuBeats (start(), stop(), get(timeout)) and gives the same
event tuples, timed with the game's clock. Each round, one beat apart:
    ("beat", t, 1, None), ("beat", t, 2, None), ("beat", t, 3, shoot_t),
    ("shoot", shoot_t, shoot_t)    at shoot_t, one beat after beat 3
then round_gap_s from SHOOT to the next round's beat 1. As the times are known,
it also warns the player: ("ready", t, beat_1) two beats before each beat 1
(the cue's READY; the game itself does nothing with it). The first beat 1 comes
two beats after start(), so the first READY comes at start(). next_round() is
the wait between rounds, for the camera window's bar.

There is no thread: like FileAudio, get() returns the next event once the clock
reaches its time, so the tests can run it on a SimClock.

Main: python pi/main.py --beats metronome [--bpm 120] [--round-gap-s 3.0]
"""

import math

from clock import Clock

READY_BEATS = 2  # READY comes this many beats before beat 1


class Metronome:
    def __init__(self, bpm=120, round_gap_s=3.0, clock=None):
        self.beat_s = 60 / bpm
        if round_gap_s < READY_BEATS * self.beat_s:
            raise ValueError(f"round_gap_s {round_gap_s:g} is less than {READY_BEATS} beats: "
                             "READY would come before the last round's SHOOT")
        self.round_s = 3 * self.beat_s + round_gap_s  # from one beat 1 to the next
        self.clock = clock or Clock()
        self.start_t = self.first_beat = None
        self.given = 0  # events given out so far

    def start(self):
        self.start_t = self.clock.now()
        self.first_beat = self.start_t + READY_BEATS * self.beat_s

    def restart(self):
        """Start the count again from now: READY now, beat 1 two beats later
        (main.py --start fist/duel: the metronome starts at the fist)."""
        self.given = 0
        self.start()

    def stop(self):
        pass

    def get(self, timeout):
        """The next event once the clock reaches its time, or None if that is more
        than timeout seconds away (after waiting timeout seconds)."""
        t, event = self._next()
        if t > self.clock.now() + timeout:
            self.clock.sleep(timeout)
            return None
        self.clock.sleep(t - self.clock.now())
        self.given += 1
        return event

    def next_round(self):
        """Between rounds, (when the wait began, when the next beat 1 comes): the
        wait begins at start() or at the last round's SHOOT. None during a round."""
        if self.first_beat is None:
            return None
        now = self.clock.now()
        k = max(0, math.ceil((now - self.first_beat) / self.round_s))  # the next round
        beat_1 = self.first_beat + k * self.round_s
        since = self.start_t if k == 0 else beat_1 - self.round_s + 3 * self.beat_s
        return (since, beat_1) if since <= now else None

    def _next(self):
        """(time, event) for the next event: 5 per round, READY, beats 1-3, SHOOT."""
        round_no, i = divmod(self.given, 5)
        beat_1 = self.first_beat + round_no * self.round_s
        if i == 0:
            t = beat_1 - READY_BEATS * self.beat_s
            return t, ("ready", t, beat_1)
        t, shoot_t = beat_1 + (i - 1) * self.beat_s, beat_1 + 3 * self.beat_s
        if i < 3:
            return t, ("beat", t, i, None)
        if i == 3:
            return t, ("beat", t, 3, shoot_t)
        return t, ("shoot", t, t)
