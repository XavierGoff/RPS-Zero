"""Shared pieces for the tests: scripted audio, a scripted glove, a chant builder
and a game factory.

Everything runs on a SimClock, so a round takes milliseconds and times are exact.
"""

import math
import random
from collections import deque
from types import SimpleNamespace

from clock import SimClock
from config import GESTURES, Config
from control.cue import Cue
from control.decision import make_policy
from control.fake_hand import FakeHand
from control.round_log import RoundLog
from control.state_machine import Game, run
from glove.flex import FINGERS, NO_INFORMATION, GloveReading
from vision.fake_vision import FakeVision
from vision.no_vision import NoVision  # noqa: F401 (the tests import it from here)

# How cadence.py reports a chant (measured on the laptop clips):
BEAT_DELAY = 0.09       # a beat is reported ~90 ms after it starts
CONFIRM_DELAY = 0.08    # SHOOT is confirmed ~80 ms after its vowel starts
SH_LEAD = 0.15          # the "sh" of "shoot" starts ~150 ms before its vowel


class ScriptedAudio:
    """Audio events at set times on a SimClock, then ("end", t).

    items: (arrives_at, event) pairs. An event that is an exception instance
    (e.g. KeyboardInterrupt()) is raised at that time instead.
    """

    def __init__(self, clock, items):
        self.clock = clock
        self.items = deque(sorted(items, key=lambda item: item[0]))  # stable: keeps ties in order
        self.ended = False

    def start(self):
        pass

    def stop(self):
        pass

    def get(self, timeout):
        if self.items and self.items[0][0] <= self.clock.now() + timeout:
            at, event = self.items.popleft()
            self.clock.advance_to(at)
            if isinstance(event, BaseException):
                raise event
            return event
        if not self.items and not self.ended:
            self.ended = True
            return ("end", self.clock.now())
        self.clock.sleep(timeout)
        return None


RING_FAULT = "0.02 V < 0.3 V: sensor disconnected?"


def glove_reading(shape, score=0.8, confidence=0.9, t=0.0, bends=None):
    """A GloveReading sampled at t (seconds): `shape` gets `score` and the other two
    gestures share the rest. shape "fault": the ring sensor is disconnected, so the
    scores carry no information (as flex.Glove reports it). bends: (index, ring),
    0 open .. 1 closed (default 0.5 each)."""
    t_ns = math.floor(t * 1e9)  # never a hair after t, so it is never "from the future"
    if shape == "fault":
        faults, scores = {"index": "", "ring": RING_FAULT}, dict(NO_INFORMATION)
    else:
        faults = {finger: "" for finger in FINGERS}
        scores = {g: score if g == shape else (1 - score) / 2 for g in GESTURES}
    return GloveReading(t_ns, {finger: 1.5 for finger in FINGERS}, faults,
                        dict(zip(FINGERS, bends or (0.5, 0.5))),
                        {finger: "bent" for finger in FINGERS},
                        shape, confidence, scores, t_ns, None, None, 200.0)


class ScriptedGlove:
    """Stands in for glove.flex.Glove on a SimClock. rows: (time_s, shape, score,
    confidence[, (index bend, ring bend)]), as in glove_reading(). latest() is a fresh
    sample of the newest row that has started (None before the first), like the real
    glove's ~200 Hz."""

    def __init__(self, clock, rows):
        self.clock, self.rows = clock, sorted(rows, key=lambda row: row[0])
        self.started = self.stopped = False

    def start(self):
        self.started = True

    def stop(self):
        self.stopped = True

    def latest(self):
        now = self.clock.now()
        rows = [row for row in self.rows if row[0] <= now]
        if not rows:
            return None
        row = rows[-1]
        return glove_reading(*row[1:4], t=now, bends=row[4] if len(row) > 4 else None)


def chant(start=1.0, gap=0.5, fourth="shoot"):
    """One round as cadence.py reports it. Returns (items, pred, confirmed_at).

    Beats at start, start + gap, start + 2 gap; the 4th word lands on time at
    pred = start + 3 gap. fourth: "shoot", "paper" (a wrong word) or None (silence).
    """
    beats = [start + k * gap for k in range(3)]
    pred = start + 3 * gap
    items = [(beats[0] + BEAT_DELAY, ("beat", beats[0], 1, None)),
             (beats[1] + BEAT_DELAY, ("beat", beats[1], 2, beats[1] + 2 * gap)),
             (beats[2] + BEAT_DELAY, ("beat", beats[2], 3, pred))]
    confirmed = pred + CONFIRM_DELAY
    if fourth == "shoot":
        items += [(confirmed, ("beat", pred, 4, pred)),
                  (confirmed, ("shoot", pred - SH_LEAD, confirmed))]
    elif fourth == "paper":
        items += [(confirmed, ("beat", pred, 4, pred)),
                  (confirmed, ("reject", pred, "not sh (0 sh-like, 4 s-like of 6 loud frames)"))]
    return items, pred, confirmed


def make_game(script, audio_items, vision=None, glove_rows=None, beat_source="AUDIO",
              judge="camera", cue=False, quiet=False, beat_s=None, start="now",
              challenge_from=None, restart_beats=None, first_to=0, **config_changes):
    """A Game with FakeHand, scripted FakeVision and ScriptedAudio on one SimClock.

    script: FakeVision rows (time_s, label, confidence); glove_rows: ScriptedGlove
    rows (time_s, shape, score, confidence), or None for no glove (--glove off);
    beat_source: the beats' log label ("IMU" for --beats imu); judge: who judges the
    result (main.py --judge, after "auto" is resolved); cue, quiet: main.py --cue on
    and --quiet; beat_s: a known beat interval (the metronome's); start, restart_beats:
    main.py --start and the beat source's restart; first_to: main.py --first-to;
    challenge_from(clock, glove): makes
    the --start duel challenge; config_changes: Config fields. Every printed line goes to .lines;
    each cue line also goes to .cues as (time printed, line).
    """
    config = Config(**{"seed": 1, **config_changes})
    clock = SimClock()
    lines, cues = [], []
    log = RoundLog(clock, 0.0, out=lines.append, quiet=quiet)

    def show(line):
        cues.append((clock.now(), line))
        lines.append(line)

    hand = FakeHand(config, clock, say=lambda message: log.say("HAND", message))
    if vision is None:
        vision = FakeVision("scripted", script, config, clock, t0=0.0,
                            say=lambda message: log.say("VISION", message))
    glove = None if glove_rows is None else ScriptedGlove(clock, glove_rows)
    game = Game(hand, vision, make_policy(config, random.Random(config.seed)), log, config, clock,
                glove=glove, beat_source=beat_source, judge=judge,
                cue=Cue(out=show, clock=clock) if cue else None, beat_s=beat_s, start=start,
                challenge=challenge_from(clock, glove) if challenge_from else None,
                restart_beats=restart_beats, first_to=first_to)
    audio = ScriptedAudio(clock, audio_items)
    return SimpleNamespace(game=game, hand=hand, vision=vision, glove=glove, log=log, clock=clock,
                           audio=audio, lines=lines, cues=cues, config=config)


def play(g):
    """Run the whole main loop (with its safety net) until the audio ends."""
    run(g.game, g.audio, g.hand, g.vision, g.log)


def play_metronome(g, metro, rounds=1, until_s=30):
    """run()'s loop with a control.metronome.Metronome (which never ends) until rounds
    rounds are logged."""
    g.hand.start()
    g.game.start()
    g.vision.start()
    metro.start()
    while len(g.log.rounds) < rounds and g.clock.now() < until_s:
        event = metro.get(timeout=g.game.wait_s())
        if event is not None:
            g.game.handle(event)
        g.game.tick()


def hand_commands(g):
    """The FakeHand commands in order, without their times."""
    return [command for _, command in g.hand.history]


def first_time(g, command):
    """When the hand was first sent this command (None if never)."""
    return next((t for t, c in g.hand.history if c == command), None)
