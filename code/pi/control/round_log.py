"""Timing log: a console line per event and, for each round, a CSV row plus a
short readable summary.

Times are seconds from the start of the run (t0), so with --audio file they
match the times inside the recording. The CSV columns are listed in FIELDS and
explained in control/README.md.
"""

import csv
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Round:
    """What happened in one round, from beat 3 on (all times time.monotonic())."""
    number: int
    policy: str
    pred: float                         # predicted SHOOT (start of the vowel), from beat 3
    sh: float | None = None             # start of the "sh" of "shoot" (on_shoot t)
    vowel: float | None = None          # start of the 4th word (beat 4)
    confirmed: float | None = None      # when SHOOT was confirmed (on_shoot detected_at)
    first_readable: float | None = None  # capture time of the first frame showing the throw
    readable_label: str = ""
    decision: object = None             # control.decision.Decision: the first commit
    revision: object = None             # the Decision that corrected an early rock, or None
    revised: str = ""                   # "rock->paper" / "rock->scissors" (the human's), or ""
    fusion: object = None               # fusion.Fused at the commit (None with --glove off)
    vision_fps: float | None = None     # the frame rate the policy measured, at the commit
    throw_sent: float | None = None     # when hand.throw() was called (the fingers start)
    est_finish: float | None = None     # throw_sent + hand.estimated_move_time_s() (they land)
    glove_first: float | None = None    # sample time of the first glove reading showing the throw
    elbow_start: float | None = None    # when hand.shoot() was called (the elbow's stroke)
    elbow_land: float | None = None     # elbow_start + hand.estimated_shoot_time_s()
    human_tempo: float | None = None    # seconds between the human's pumps (this count)
    pump_lag: float | None = None       # hand.pump() sent minus the detected pump, mean
    human_throw: str = ""               # what the judge (--judge) saw when the result was judged
    result: str = ""                    # win / draw / lose / unclear, against human_throw
    outcome: str = ""                   # the result, or why the round ended without one
    note: str = ""
    match_score: str = ""               # --first-to, the round that ends a match: "5-3"
    match_winner: str = ""              # (the hand's points first), and "hand" or "human"

    @property
    def final_decision(self):
        """The Decision the hand ended on: the revision, if there was one."""
        return self.revision or self.decision

    @property
    def move(self):
        """The move the hand ended on ("" if it never decided)."""
        return self.final_decision.move if self.final_decision else ""


LOUD = ("ERROR", "WAIT", "STOP", "OLED", "MATCH")  # main.py --quiet still prints these (the OLED
                                          # only speaks when it isn't there)

FIELDS = [
    "round", "policy", "outcome",
    "predicted_shoot_s", "sh_s", "vowel_s", "confirmed_s",
    "first_readable_s", "readable_gesture", "commit_s", "commit_how",
    "gesture", "confidence", "vision_age_ms", "vision_fps",
    "p_rock", "p_paper", "p_scissors", "p_none",
    "fallback", "move", "revised", "revise_ms", "throw_s", "est_finish_s",
    "readable_after_vowel_ms", "commit_after_readable_ms",
    "finish_after_sh_ms", "finish_after_vowel_ms", "finish_after_predicted_ms",
    "human_throw", "note",
    # the chain, in ms from the predicted SHOOT (the time the elbow is aimed at)
    "glove_first_read_ms", "decision_ms", "elbow_start_ms", "elbow_land_ms",
    "fingers_start_ms", "fingers_land_ms",
    # the pumps: the human's tempo, and how far behind each one the hand's began
    "human_tempo_ms", "pump_lag_ms",
    # --first-to: on the round that ends a match, its score (hand-human) and winner
    "match_score", "match_winner",
]


def _ms(a, b):
    """(a - b) in whole ms, or "" if either is missing."""
    return "" if a is None or b is None else round((a - b) * 1000)


class RoundLog:
    """Prints events with their time, and writes one CSV row per round."""

    def __init__(self, clock, t0, csv_path=None, out=print, quiet=False):
        self.clock, self.t0, self.out = clock, t0, out
        self.quiet = quiet          # main.py --quiet: print only LOUD lines (the cue shows)
        self.rounds = []            # every Round written, for the tests
        self.csv_path = csv_path
        self._file = self._csv = None
        if csv_path is not None:
            Path(csv_path).parent.mkdir(parents=True, exist_ok=True)
            self._file = open(csv_path, "w", newline="", encoding="utf-8")  # closed in close()
            self._csv = csv.DictWriter(self._file, FIELDS)
            self._csv.writeheader()

    def rel(self, t):
        """A time as seconds from the start of the run, for printing."""
        return "-" if t is None else f"{t - self.t0:.3f}s"

    def say(self, tag, message):
        """Print one event line, stamped with the current time (when quiet, only the
        LOUD ones: errors, waits for missing hardware, why the game stopped, a
        missing OLED, and the end of a match)."""
        if self.quiet and tag not in LOUD:
            return
        self.out(f"[{self.clock.now() - self.t0:8.3f}s] {tag:<7}{message}")

    def write(self, r):
        """Log a finished round: the CSV row and the readable summary."""
        self.rounds.append(r)
        if self._csv is not None:
            self._csv.writerow(self.row(r))
            self._file.flush()
        if not self.quiet:
            for line in self.summary(r):
                self.out(line)

    def close(self):
        if self._file is not None:
            self._file.close()
            self._file = None

    # ------------------------------------------------------------------ formats
    def _s(self, t):
        return "" if t is None else round(t - self.t0, 3)

    def row(self, r):
        """The CSV row for a round."""
        d = r.decision
        reading = d.reading if d else None
        probs = reading.probs if reading else {}
        return {
            "round": r.number, "policy": r.policy, "outcome": r.outcome,
            "predicted_shoot_s": self._s(r.pred), "sh_s": self._s(r.sh),
            "vowel_s": self._s(r.vowel), "confirmed_s": self._s(r.confirmed),
            "first_readable_s": self._s(r.first_readable), "readable_gesture": r.readable_label,
            "commit_s": self._s(d.t) if d else "", "commit_how": d.how if d else "",
            "gesture": reading.label if reading else "",
            "confidence": round(reading.confidence, 3) if reading else "",
            "vision_age_ms": _ms(d.t, reading.t_capture) if reading else "",
            "vision_fps": round(r.vision_fps, 1) if r.vision_fps else "",
            **{f"p_{k}": round(probs[k], 3) if probs else "" for k in
               ("rock", "paper", "scissors", "none")},
            "fallback": d.fallback if d else "", "move": r.move, "revised": r.revised,
            "revise_ms": _ms(r.revision.t, r.pred) if r.revision else "",
            "throw_s": self._s(r.throw_sent), "est_finish_s": self._s(r.est_finish),
            "readable_after_vowel_ms": _ms(r.first_readable, r.vowel),
            "commit_after_readable_ms": _ms(d.t if d else None, r.first_readable),
            "finish_after_sh_ms": _ms(r.est_finish, r.sh),
            "finish_after_vowel_ms": _ms(r.est_finish, r.vowel),
            "finish_after_predicted_ms": _ms(r.est_finish, r.pred),
            "human_throw": r.human_throw, "note": r.note,
            **{f"{name}_ms": _ms(t, r.pred) for name, t in self.chain(r)},
            "human_tempo_ms": _ms(r.human_tempo, 0), "pump_lag_ms": _ms(r.pump_lag, 0),
            "match_score": r.match_score, "match_winner": r.match_winner,
        }

    @staticmethod
    def chain(r):
        """(name, time) of each step from the glove to the hand landing, in order."""
        return [("glove_first_read", r.glove_first),
                ("decision", r.decision.t if r.decision else None),
                ("elbow_start", r.elbow_start), ("elbow_land", r.elbow_land),
                ("fingers_start", r.throw_sent), ("fingers_land", r.est_finish)]

    def summary(self, r):
        """A few readable lines for a round."""
        def ms(a, b):
            value = _ms(a, b)
            return "-" if value == "" else f"{value:+d} ms"

        rel = self.rel
        title = f"---- ROUND {r.number} ({r.policy} policy): {r.outcome.upper()}"
        lines = [title + (f" - {r.note}" if r.note else ""),
                 f"  SHOOT   predicted {rel(r.pred)} | 'sh' {rel(r.sh)} | vowel {rel(r.vowel)}"
                 f" | confirmed {rel(r.confirmed)}",
                 "  timing  vs SHOOT: " + " | ".join(f"{name.replace('_', ' ')} {ms(t, r.pred)}"
                                                     for name, t in self.chain(r))]
        if r.human_tempo is not None or r.pump_lag is not None:
            lines.append(f"  pumps   human tempo {ms(r.human_tempo, 0).lstrip('+')} between "
                         f"pumps | hand down-stroke {ms(r.pump_lag, 0)} after each pump")
        d = r.decision
        readable = "never"
        if r.first_readable is not None:
            readable = (f"{r.readable_label} at {rel(r.first_readable)} "
                        f"({ms(r.first_readable, r.vowel)} vs vowel)")
        if d is None:
            lines.append(f"  vision  throw readable: {readable} | no commit")
        else:
            seen = "no reading"
            if d.reading:
                seen = (f"{d.reading.label} {d.reading.confidence:.2f}, "
                        f"{(d.t - d.reading.t_capture) * 1000:.0f} ms old")
            after = (f" ({ms(d.t, r.first_readable)} after readable)"
                     if r.first_readable is not None else "")
            lines.append(f"  vision  throw readable: {readable} | committed {rel(d.t)}{after}"
                         f" on {seen}: {d.how}")
            fallback = f" (fallback: {d.fallback})" if d.fallback else ""
            if r.revision:
                fallback += (f" (early rock revised, {r.revised}, at "
                             f"{ms(r.revision.t, r.pred)} vs SHOOT)")
            if r.throw_sent is None:
                lines.append(f"  hand    {r.move}{fallback} chosen, never thrown")
            else:
                lines.append(f"  hand    throw({r.move}){fallback} at {rel(r.throw_sent)}"
                             f" | est. finish {rel(r.est_finish)} = {ms(r.est_finish, r.sh)}"
                             f" after 'sh', {ms(r.est_finish, r.vowel)} after vowel")
        if r.human_throw:
            lines.append(f"  result  human threw: {r.human_throw} -> {r.result}")
        return lines
