"""The game: a state machine driven by audio events and a timer.

    IDLE -> LISTENING -> ARMED -> THROWING -> RESULT -> IDLE

    IDLE       waiting, the hand in its idle pose (config.idle_pose)
    LISTENING  beat 1 or 2 heard: pump along
    ARMED      beat 3 heard, so SHOOT is predicted: read vision every poll_ms and let
               the decision policy (decision.py) choose when to commit
    THROWING   hand.throw() sent (the fingers); waiting for SHOOT to be confirmed

The elbow doesn't wait for the decision: at beat 3 the game schedules the hand's
shoot() stroke to start hand.estimated_shoot_time_s() before the predicted SHOOT,
so it lands at SHOOT. The decision only sets the fingers and wrist (hand.throw()),
timed to finish with the elbow, or at once if it comes too late for that.
    RESULT     thrown and SHOOT confirmed: hold the throw, log the round, then IDLE

With main.py --start duel or fist, the round starts from the glove instead:

    WAIT_CHALLENGE -> ACCEPT -> WAIT_FIST -> COUNTING -> LISTENING -> ... -> RESULT -> WAIT_FIST

    WAIT_CHALLENGE  (duel) "Challenge me": wait for the human to beckon, palm up
                    (glove/beckon.py: the challenge object)
    ACCEPT          hand.beckon() - "Challenge accepted" - for its
                    estimated_beckon_time_s()
    WAIT_FIST       (--start fist begins here) "Make a fist": the glove reads rock
                    for FIST_HOLD_S
    COUNTING        the fist was held: the beat source starts counting again
                    (restart_beats), and the first beat after the fist is beat 1.
                    COUNTING is IDLE's part; the round goes on as below, and ends
                    in WAIT_FIST instead of IDLE.
Until COUNTING every beat-source event is ignored, and so is any stamped before
the fist. With --start now (the default) it is as before: IDLE.

With main.py --first-to N, a match: each round the hand or the human wins is a
point (draws and rounds without a result aren't). When the RESULT of the round
that gives one side N points is over:

    RESULT -> MATCH_OVER -> WAIT_CHALLENGE (duel), WAIT_FIST (fist) or IDLE (now)

    MATCH_OVER  the hand won: hand.dismiss(), and MATCH_OVER lasts its
                estimated_dismiss_time_s() + MATCH_END_EXTRA_S; the human won:
                MATCH_END_HUMAN_S, no gesture. The cue (the OLED) is told
                (cue.match_over), the log prints one MATCH line, and the deciding
                round's CSV row gets match_score and match_winner. Beat-source
                events are ignored, then the score goes back to 0-0 and the game
                to where it started.
With N = 0 (the default) there is no match: the rounds go on, as always.

An abort - no SHOOT in time, a wrong 4th word, or the chant starting again - goes
from ARMED or THROWING straight back to IDLE (WAIT_FIST). Every transition and every
fallback is logged.

With a glove (main.py --glove), each poll fuses vision.latest() with
glove.latest() (fusion.py) and the policy acts on the fused reading instead;
with --vision off the camera reading is always None, so the glove decides alone.
The result is judged by the camera, the glove alone, or both fused (--judge).
With a cue (main.py --cue, control/cue.py), each beat counted prints ROCK, PAPER
or SCISSORS, the first tick at the predicted SHOOT time prints SHOOT!, and the
judged result (or why there is none) prints in plain words. The cue is also told
each throw sent to the hand (cue.thrown: not printed; the OLED shows it).

Audio events are the tuples from audio/cadence.py, timed with time.monotonic():
    ("beat", t, n, predicted_shoot), ("shoot", t, detected_at), ("reject", t, reason)
With main.py --beats imu, glove/imu_beats.py gives the same beat and shoot tuples
from the arm pumps instead, and with --beats metronome, control/metronome.py
gives them on a fixed tempo, plus ("ready", t, beat_1) two beats before each
beat 1: the cue's READY. The game logs it and changes nothing else.

run() at the bottom is the main loop, with the safety net: whatever happens, the
hand ends with safe_stop().
"""

import math
import signal
import threading

from clock import Clock
from config import CONFIG
from control.decision import BEATS, problem_with
from control.round_log import Round
from fusion import fused_reading

IDLE, LISTENING, ARMED, THROWING, RESULT = "IDLE", "LISTENING", "ARMED", "THROWING", "RESULT"
WAIT_CHALLENGE, ACCEPT, WAIT_FIST, COUNTING = "WAIT_CHALLENGE", "ACCEPT", "WAIT_FIST", "COUNTING"
BEFORE_THE_COUNT = (WAIT_CHALLENGE, ACCEPT, WAIT_FIST)
MATCH_OVER = "MATCH_OVER"   # --first-to: the match is decided (beats ignored)
MATCH_END_EXTRA_S = 2.0     # the hand won: MATCH_OVER is its dismiss() and this long
MATCH_END_HUMAN_S = 3.0     # the human won: MATCH_OVER this long (no gesture)
FIST_HOLD_S = 0.3  # --start fist/duel: the glove reads rock this long to start the count
STATUS = {WAIT_CHALLENGE: "Challenge me", ACCEPT: "Challenge accepted",
          WAIT_FIST: "Make a fist"}  # on the cue line and the camera window
MIN_PUMP_DOWN_S = 0.1  # the hand's pump goes down for half a beat, never less than this
READY = {"AUDIO": "say 'rock, paper, scissors, shoot'",  # what to do, per beat source
         "IMU": "pump your fist on each beat, then throw on SHOOT",
         "METRO": "the hand counts ROCK, PAPER, SCISSORS: throw on SHOOT!"}


class Game:
    """Feed it audio events with handle() and call tick() at least every poll_ms.
    glove: a glove.flex.Glove (anything with latest(), start() and stop()), or None.
    beat_source: how beats and SHOOT are labelled in the log: "AUDIO", "IMU" or "METRO".
    judge: who judges the human's throw: "camera", "glove" or "fused" (needs a glove).
    cue: a control.cue.Cue (main.py --cue), or None.
    beat_s: the beat interval if the beat source knows it (the metronome: 60 / bpm);
    otherwise it is measured, from one beat to the next. The hand's pumps go down
    for half of it.
    start: "now" (IDLE, as always), "fist" (WAIT_FIST) or "duel" (WAIT_CHALLENGE);
    fist and duel need the glove, duel also challenge (glove/beckon.Challenge).
    restart_beats: called at the fist so the beat source counts from beat 1 again
    (ImuBeats.restart, Metronome.restart), or None.
    first_to: main.py --first-to: a match to this many rounds won (0: no match)."""

    def __init__(self, hand, vision, policy, log, config=CONFIG, clock=None, glove=None,
                 beat_source="AUDIO", judge="camera", cue=None, beat_s=None, start="now",
                 challenge=None, restart_beats=None, first_to=0):
        if judge != "camera" and glove is None:
            raise ValueError(f"judge {judge!r} needs a glove")
        if start not in ("now", "fist", "duel"):
            raise ValueError(f"start must be now, fist or duel, not {start!r}")
        if start != "now" and glove is None:
            raise ValueError(f"start {start!r} needs a glove (it reads the fist)")
        if start == "duel" and challenge is None:
            raise ValueError("start 'duel' needs a challenge (glove/beckon.Challenge)")
        self.challenge, self.restart_beats = challenge, restart_beats
        self.home = IDLE if start == "now" else WAIT_FIST        # between rounds
        self.ready_state = IDLE if start == "now" else COUNTING  # where beat 1 starts one
        self.count_from = -math.inf  # beats stamped before this (the fist) are ignored
        self.fist_since = None       # WAIT_FIST: when the glove began reading rock
        self.accept_until = None     # ACCEPT: when the hand's beckon is over
        self.pumps = []              # this count's (human pump t, hand pump sent) pairs
        self.hand, self.vision, self.policy, self.log = hand, vision, policy, log
        self.glove = glove
        self.beat_source = beat_source
        self.judge = judge
        self.cue = cue
        self.shoot_cued = False    # SHOOT! shown for the round in play
        self.beat_s = beat_s       # known beat interval, or None: measured_s
        self.measured_s = None     # the last interval between consecutive beats
        self._last_beat = None     # (n, t) of the last beat counted
        self.fusion = None         # the last poll's fusion.Fused (None without a glove)
        self.cfg = config
        self.clock = clock or Clock()
        self.state = {"now": IDLE, "fist": WAIT_FIST, "duel": WAIT_CHALLENGE}[start]
        self.start_state = self.state  # --first-to: where each new match starts
        self.first_to = first_to
        self.match = {"win": 0, "lose": 0}  # the hand's points and the human's
        self.match_until = None    # MATCH_OVER: when the next match begins
        self.round = None          # the Round in play, from beat 3 until it is logged
        self.rounds_played = 0
        self.last_beat = None      # when the last beat arrived (for the LISTENING timeout)
        self.throw_at = None       # when the committed move will be thrown (the fingers)
        self.shoot_at = None       # when the elbow's shoot stroke starts
        self.result_until = None   # when RESULT ends
        self.transitions = []      # (time, old state, new state), for the tests

    def start(self):
        """Put the hand in its idle pose (hand.start() has left it at REST)."""
        if self.cfg.idle_pose == "ready":
            self.hand.ready_pose()
        self._show_status()

    def wait_s(self):
        """How long the main loop may wait for audio before calling tick() again."""
        return self.cfg.poll_ms / 1000 if self.round else 0.02

    # ------------------------------------------------------------ audio events
    def handle(self, event):
        """One audio event from audio/sources.py."""
        if self.state in BEFORE_THE_COUNT or self.state == MATCH_OVER \
                or event[1] < self.count_from:
            return  # --start fist/duel: nothing counts until the fist (nor after a match)
        kind = event[0]
        if kind == "beat":
            self._on_beat(*event[1:])
        elif kind == "shoot":
            self._on_shoot(*event[1:])
        elif kind == "reject":
            self._on_reject(*event[1:])
        elif kind == "ready":
            self._on_ready(*event[1:])

    def _on_beat(self, t, n, predicted):
        expected = "" if predicted is None else f", SHOOT expected at {self.log.rel(predicted)}"
        self.log.say(self.beat_source, f"beat {n} (started {self.log.rel(t)}){expected}")
        if self.state in (ARMED, THROWING):
            if n == 4:
                self.round.vowel = t  # the 4th word, on time: SHOOT or a reject follows
                return
            self._abort("chant_restarted", f"beat {n} while waiting for SHOOT: "
                                           "the chant started again")
            if self.state != self.ready_state:
                return  # --start fist/duel: a new round needs a new fist
            # ...and carry on below, counting this beat in a new round
        if self.state == RESULT:
            self.log.say("IGNORE", f"beat {n}: still showing the last result")
            return
        if n > 3:
            self.log.say("IGNORE", f"beat {n} outside a round")
            return
        self.last_beat = self.clock.now()
        if self._last_beat is not None and n == self._last_beat[0] + 1:
            self.measured_s = t - self._last_beat[1]
        self._last_beat = (n, t)
        if self.cue is not None:
            self.cue.beat(n)
        if n == 1:
            self.pumps = []
        if self.state == self.ready_state and self.cfg.idle_pose == "rest":
            self.hand.ready_pose()  # wake up from REST; the pumping starts on the next beat
        elif n in self.cfg.pump_on_beats:
            self.hand.pump(down_s=self._pump_down_s(n, predicted))
            self.pumps.append((t, self.clock.now()))  # the human's pump, the hand's
        if n == 3:
            self._arm(predicted)
        elif self.state == self.ready_state:
            self._to(LISTENING, f"beat {n}")

    def _pump_down_s(self, n, predicted):
        """Half a beat (never under MIN_PUMP_DOWN_S), or None before any beat is known.
        Beat 3's pump is over by the time the shoot stroke starts: down for at most half
        the time until then, back up for the other half, so the stroke starts at the top."""
        beat = self.beat_s or self.measured_s
        down_s = None if beat is None else beat / 2
        if n == 3 and predicted is not None:
            room = (self._shoot_time(predicted) - self.clock.now()) / 2
            down_s = room if down_s is None else min(down_s, room)
        return None if down_s is None else max(MIN_PUMP_DOWN_S, down_s)

    def _shoot_time(self, pred):
        """When the shoot stroke must start for the elbow to land at SHOOT (+ land_offset)."""
        return pred + self.cfg.land_offset_ms / 1000 - self.hand.estimated_shoot_time_s()

    def _on_shoot(self, t, detected_at):
        cue = {"AUDIO": "its 'sh' started", "IMU": "seen"}.get(self.beat_source, "at")
        self.log.say(self.beat_source, f"SHOOT confirmed ({cue} {self.log.rel(t)})")
        r = self.round
        if r is None:
            self.log.say("IGNORE", "SHOOT before beat 3, so no SHOOT time was predicted")
            return
        if self.state == RESULT or r.confirmed is not None:
            self.log.say("IGNORE", "a second SHOOT in this round (double trigger)")
            return
        r.sh, r.confirmed = t, detected_at
        self.policy.shoot_confirmed(detected_at)
        if self.state == THROWING:
            self._show_result("SHOOT confirmed")

    def _on_ready(self, _t, beat_1):
        """The beat source knows when the next round starts (the metronome): only the
        player is warned, the game does nothing else."""
        self.log.say(self.beat_source, f"get ready: beat 1 at {self.log.rel(beat_1)}")
        if self.cue is not None:
            self.cue.ready(beat_1)

    def _on_reject(self, _t, reason):
        if self.beat_source == "AUDIO":
            self.log.say("AUDIO", f"not SHOOT: {reason}")
        else:  # the IMU (--count-start lift): a dip before the arm was lifted
            self.log.say(self.beat_source, f"dip ignored: {reason}")
        r = self.round
        if self.state in (ARMED, THROWING) and r.vowel is not None and r.confirmed is None:
            self._abort("wrong_word", "the 4th word was not 'shoot'")

    # ------------------------------------------------------------------ timer
    def tick(self):
        """Run the timers: vision polling, the throw, timeouts, the end of RESULT."""
        now = self.clock.now()
        if self.state == WAIT_CHALLENGE and self.challenge.update(now):
            self._accept(now)
        elif self.state == ACCEPT and now >= self.accept_until:
            self._to_home("the hand has accepted")
        elif self.state == WAIT_FIST:
            self._watch_fist(now)
        elif self.state == MATCH_OVER and now >= self.match_until:
            self._new_match()
        if self.state == LISTENING and now - self.last_beat > self.cfg.listen_timeout_ms / 1000:
            self._to_home("the chant stopped before beat 3")
        r = self.round
        if r is None:
            return
        if self.cue is not None and not self.shoot_cued and now >= r.pred:
            self.shoot_cued = True
            self.cue.shoot()
        if self.shoot_at is not None and now >= self.shoot_at:
            self._shoot_stroke(now)  # whether or not the policy has decided
        self._poll_vision(now)
        if self.throw_at is not None and now >= self.throw_at:
            self._throw()
        if (self.state in (ARMED, THROWING) and r.confirmed is None
                and now > r.pred + self.cfg.shoot_timeout_ms / 1000):
            self._abort("no_shoot", f"no SHOOT within {self.cfg.shoot_timeout_ms:.0f} ms "
                                    "of the predicted time")
        elif self.state == RESULT and now >= self.result_until:
            winner = self._count_point(r)  # --first-to: who won the match, if it is over
            if winner is None:
                self._to_home("round over")
            else:
                self._to(MATCH_OVER, f"the {winner} won the match")
            self._go_idle_pose()
            self._close_round(r.result or "unclear")
            if winner is not None:
                self._match_over(winner)

    def _poll_vision(self, now):
        """Read the camera (and the glove) every poll_ms until the result is judged."""
        r = self.round
        judge_at = self._judge_time()
        if judge_at is not None and now >= judge_at:
            if not r.human_throw:
                self._judge(now)
            return
        reading = self.vision.latest()
        if self.glove is not None:
            glove = self.glove.latest()
            self.fusion = fused_reading(reading, glove, now, self.cfg)
            if r.glove_first is None:  # the first glove reading that shows the throw alone
                alone = fused_reading(None, glove, now, self.cfg).reading
                if alone is not None and self.policy.shows_throw(alone, now):
                    r.glove_first = alone.t_capture
            reading = self.fusion.reading
        decision = self.policy.update(now, reading)
        if r.first_readable is None and self.policy.first_readable is not None:
            r.first_readable = self.policy.first_readable
            r.readable_label = self.policy.first_readable_label
            self.log.say("VISION", f"throw readable: {r.readable_label} "
                                   f"(frame captured {self.log.rel(r.first_readable)})")
        if decision is not None:
            if decision.revises:
                self._revise(decision)
            else:
                self._commit(decision)

    # ------------------------------------------------------------ the round
    def _arm(self, pred):
        """Beat 3: SHOOT is predicted, so start deciding.

        The one place a round starts. A later tempo-leading mode (the hand's pump
        sets the pace) would call this with its own known SHOOT time.
        """
        self.rounds_played += 1
        self.round = Round(self.rounds_played, self.policy.name, pred)
        human = [t for t, _ in self.pumps]
        if len(human) > 1:  # the human's tempo, from their pumps this count
            self.round.human_tempo = (human[-1] - human[0]) / (len(human) - 1)
        if self.pumps:  # how long after each detected pump the hand's down-stroke began
            self.round.pump_lag = sum(sent - t for t, sent in self.pumps) / len(self.pumps)
        self.throw_at = None
        self.shoot_at = self._shoot_time(pred)
        self.shoot_cued = False
        self.policy.start_round(pred, early_rock=self.glove is not None)
        self._to(ARMED, f"beat 3, SHOOT predicted at {self.log.rel(pred)}")

    # ------------------------------------------------------- before the count
    def _accept(self, now):
        """The human beckoned: the hand beckons back."""
        self.hand.beckon()
        self.accept_until = now + self.hand.estimated_beckon_time_s()
        self._to(ACCEPT, "beckoned, palm up")
        self._show_status()

    def _watch_fist(self, now):
        """WAIT_FIST: the glove reading rock for FIST_HOLD_S starts the count."""
        reading = self.glove.latest()
        if reading is None or reading.shape != "rock":
            self.fist_since = None
            return
        if self.fist_since is None:
            self.fist_since = now
        if now - self.fist_since >= FIST_HOLD_S:
            self.fist_since, self.count_from = None, now
            if self.restart_beats is not None:
                self.restart_beats()  # the next pump is beat 1 (the metronome: READY now)
            self._to(COUNTING, f"fist held {FIST_HOLD_S:g} s: counting")
            self._show_status()

    def _count_point(self, r):
        """--first-to: the round's point, if the hand or the human won it (draws and
        rounds without a result don't count). Returns "hand" or "human" once one of
        them has first_to points, and notes the match on the round's row."""
        if not self.first_to or r.result not in self.match:
            return None
        self.match[r.result] += 1
        if max(self.match.values()) < self.first_to:
            return None
        winner = "hand" if self.match["win"] >= self.first_to else "human"
        r.match_score, r.match_winner = f"{self.match['win']}-{self.match['lose']}", winner
        return winner

    def _match_over(self, winner):
        """The hand won: it dismisses the human (dismiss()), and the match is over once
        that is done and MATCH_END_EXTRA_S more. The human won: MATCH_END_HUMAN_S."""
        hand, human = self.match["win"], self.match["lose"]
        if winner == "hand":
            self.hand.dismiss()
            hold = self.hand.estimated_dismiss_time_s() + MATCH_END_EXTRA_S
        else:
            hold = MATCH_END_HUMAN_S
        self.match_until = self.clock.now() + hold
        self.log.say("MATCH", f"the {winner} wins the match {hand}-{human} (hand-human, "
                              f"first to {self.first_to})")
        if self.cue is not None:
            self.cue.match_over(winner, hand, human, hold)

    def _new_match(self):
        """After MATCH_OVER: 0-0, and back to where the game started (CHALLENGE ME with
        --start duel, MAKE A FIST with fist, IDLE with now)."""
        self.match = {"win": 0, "lose": 0}
        self.count_from = self.clock.now()  # nothing stamped during MATCH_OVER counts
        if self.challenge is not None and hasattr(self.challenge, "reset"):
            self.challenge.reset()  # a new beckon, from scratch
        self._to(self.start_state, "a new match")
        self._show_status()

    def _to_home(self, why):
        """Back to IDLE, or with --start fist/duel to WAIT_FIST: a fist starts the next."""
        self._to(self.home, why)
        self._show_status()

    def _show_status(self):
        """The state's line on the cue and the window, or none once counting."""
        if self.cue is not None and self.home != IDLE:
            self.cue.status(STATUS.get(self.state))

    def _shoot_stroke(self, now):
        """The elbow's stroke, timed from the beats to land at SHOOT."""
        r = self.round
        self.hand.shoot()
        self.shoot_at = None
        r.elbow_start, r.elbow_land = now, now + self.hand.estimated_shoot_time_s()
        self.log.say("ELBOW", f"shoot stroke, lands at {self.log.rel(r.elbow_land)} "
                              f"(SHOOT predicted at {self.log.rel(r.pred)})")

    def _commit(self, d):
        """The policy has chosen: set the fingers now, or wait so they finish with the
        elbow (at SHOOT), not before."""
        r = self.round
        r.decision, r.vision_fps, r.fusion = d, self.policy.fps(), self.fusion
        move_s = self.hand.estimated_move_time_s(d.move)
        self.throw_at = max(d.t, r.pred + self.cfg.land_offset_ms / 1000 - move_s)
        seen = (f"{d.reading.label} {d.reading.confidence:.2f}, "
                f"{(d.t - d.reading.t_capture) * 1000:.0f} ms old" if d.reading else "no reading")
        fused = f"; {r.fusion.describe()}" if r.fusion else ""
        fallback = f", fallback because: {d.fallback}" if d.fallback else ""
        wait = (f"; waiting {(self.throw_at - d.t) * 1000:.0f} ms so the fingers land at SHOOT"
                if self.throw_at > d.t else "")
        self.log.say("DECIDE", f"{d.how} ({seen}{fused}) -> {d.move}{fallback}{wait}")
        if self.throw_at <= d.t:
            self._throw()

    def _revise(self, d):
        """The early rock was wrong: paper or scissors was held in time, so the hand
        switches to the counter (the last command wins). Once a round."""
        r = self.round
        r.revision, r.revised = d, f"{d.revises}->{d.reading.label}"
        r.vision_fps, r.fusion = self.policy.fps(), self.fusion
        self.throw_at = max(d.t, r.pred + self.cfg.land_offset_ms / 1000
                            - self.hand.estimated_move_time_s(d.move))
        self.log.say("REVISE", f"{d.how} -> {d.move} instead of {r.decision.move} "
                               f"({r.revised}, {(d.t - r.pred) * 1000:+.0f} ms vs SHOOT)")
        if self.throw_at <= d.t:
            self._throw()

    def _throw(self):
        """Send the hand the move (r.move: after a revision, the counter), even mid-throw."""
        r = self.round
        now = self.clock.now()
        self.hand.throw(r.move)
        if self.cue is not None:
            self.cue.thrown(r.move)
        r.throw_sent = now
        r.est_finish = now + self.hand.estimated_move_time_s(r.move)
        self.throw_at = None
        if self.state != ARMED:  # a revision: the hand was already throwing
            if self.state == RESULT:
                self.result_until = max(now, r.est_finish) + self.cfg.result_hold_ms / 1000
            return
        self._to(THROWING, f"throw({r.move}), est. finish {self.log.rel(r.est_finish)}")
        if r.confirmed is not None:
            self._show_result("SHOOT already confirmed")

    def _show_result(self, why):
        now = self.clock.now()
        self.result_until = max(now, self.round.est_finish) + self.cfg.result_hold_ms / 1000
        self._to(RESULT, why)

    def _judge_time(self):
        """When to judge the result: judge_after_ms after the hand finishes or SHOOT
        is confirmed, whichever is later, so both hands are out. None until then."""
        r = self.round
        if r.est_finish is None or r.confirmed is None:
            return None
        return max(r.est_finish, r.confirmed) + self.cfg.judge_after_ms / 1000

    def _judge(self, now):
        """What did the human throw, as the judge (main.py --judge) sees it now, and
        did we win? The glove is left out, as in fusion.py, if faulted or unsure."""
        r = self.round
        reading, by, problem = self.vision.latest(), "camera", ""
        if self.judge != "camera":
            f = fused_reading(reading if self.judge == "fused" else None, self.glove.latest(),
                              now, self.cfg)
            reading = f.reading
            if f.glove_used:
                by = f.source                    # "glove", or "camera+glove"
            elif self.judge == "fused":
                by = f"camera ({f.describe()})"  # the camera alone
            else:
                by, problem = "glove", f.describe()
        problem = problem or problem_with(reading, now, self.cfg)
        human, ours = (None if problem else reading.label), r.move
        if problem:
            r.human_throw, r.result = f"unclear ({problem})", "unclear"
        else:
            r.human_throw = f"{human} {reading.confidence:.2f}"
            r.result = "win" if BEATS[human] == ours else "draw" if human == ours else "lose"
        self.log.say("JUDGE", f"{by}: the human shows {r.human_throw}; "
                              f"we threw {ours} -> {r.result}")
        if self.cue is not None:
            self.cue.result(human, ours, r.result)

    def _abort(self, outcome, why):
        """End the round early: the hand goes back to its idle pose."""
        self.log.say("ABORT", why)
        if self.cue is not None:
            self.cue.cancelled(why)
        self._to_home(outcome)
        self._go_idle_pose()
        self._close_round(outcome)

    def interrupt(self, why):
        """Ctrl+C or an error: log the round in play as interrupted. (run() then
        calls hand.safe_stop(); no other hand command is sent from here.)"""
        if self.round is not None:
            self.round.note = why
            self._close_round("interrupted")

    def _go_idle_pose(self):
        if self.cfg.idle_pose == "ready":
            self.hand.ready_pose()
        else:
            self.hand.reset()

    def _close_round(self, outcome):
        self.round.outcome = outcome
        self.log.write(self.round)
        self.round = None
        self.throw_at = self.shoot_at = None

    def _to(self, state, why):
        self.log.say("STATE", f"{self.state} -> {state} ({why})")
        self.transitions.append((self.clock.now(), self.state, state))
        self.state = state


def run(game, audio, hand, vision, log, after_round=None, window=None, parts=()):
    """The main loop: start the parts, feed audio events to the game, and stop
    everything safely whatever happens. It ends on Ctrl+C, on an error (raised
    again once the hand is safe), or when a recording has ended and the last
    round is over.

    after_round(round), if given, is called with each round once it is logged
    (main.py --play-test uses it to ask the player what they threw). It may take
    a while, so the audio heard meanwhile is thrown away afterwards.

    window, if given (main.py --show: a vision.display.CameraWindow), is updated
    each time round the loop, here in the main thread; q in it stops the game
    as Ctrl+C does. parts: anything else with start() and stop() to run alongside
    (main.py --start duel: the IMU, when it isn't the beat source)."""
    audio_ended = False
    rounds_seen = 0
    try:
        hand.start()
        game.start()
        vision.start()
        if game.glove is not None:
            game.glove.start()
        for part in parts:
            part.start()
        audio.start()
        stop = "Ctrl+C, or q in the camera window," if window and window.q_stops else "Ctrl+C"
        log.say("READY", f"{READY.get(game.beat_source, 'play')} ({stop} to stop)")
        while not (audio_ended and game.round is None):
            event = audio.get(timeout=game.wait_s())
            if event is not None and event[0] == "end":
                audio_ended = True
                log.say("AUDIO", "end of the recording")
            elif event is not None:
                game.handle(event)
            game.tick()
            if after_round is not None and len(log.rounds) > rounds_seen:
                for r in log.rounds[rounds_seen:]:
                    after_round(r)
                rounds_seen = len(log.rounds)
                audio_ended = drop_old_audio(audio) or audio_ended
            if window is not None and window.update():
                log.say("STOP", "q in the camera window")
                game.interrupt("q pressed")
                break
    except KeyboardInterrupt as e:  # Ctrl+C, or SIGTERM (main.py raises it for that too)
        why = e.args[0] if e.args else "Ctrl+C"
        log.say("STOP", why)
        game.interrupt(why)
    except Exception as e:
        log.say("ERROR", f"{type(e).__name__}: {e}")
        game.interrupt(f"error: {type(e).__name__}")
        raise
    finally:
        stop_safely(hand, vision, audio, log, game.glove, window, parts)


def drop_old_audio(audio):
    """Throw away the audio events that queued up while after_round() ran (e.g. the
    player's typing, or a chant started too early). True if the recording ended."""
    while True:
        event = audio.get(timeout=0)
        if event is None:
            return False
        if event[0] == "end":
            return True


def stop_safely(hand, vision, audio, log, glove=None, window=None, parts=()):
    """hand.safe_stop() first - a second Ctrl+C (or a SIGTERM) can't interrupt it -
    then the rest. A failing step is logged and the next one still runs."""
    in_main_thread = threading.current_thread() is threading.main_thread()
    old_handler = signal.signal(signal.SIGINT, signal.SIG_IGN) if in_main_thread else None
    old_term = signal.signal(signal.SIGTERM, signal.SIG_IGN) if in_main_thread else None
    steps = [("hand.safe_stop", hand.safe_stop), ("vision.stop", vision.stop),
             ("audio.stop", audio.stop)]
    if glove is not None:
        steps.append(("glove.stop", glove.stop))
    steps += [(f"{type(part).__name__}.stop", part.stop) for part in parts]
    if window is not None:
        steps.append(("window.close", window.close))
    try:
        for name, step in steps:
            try:
                step()
            except Exception as e:
                log.say("ERROR", f"{name}() failed: {type(e).__name__}: {e}")
    finally:
        if in_main_thread:
            signal.signal(signal.SIGINT, old_handler or signal.default_int_handler)
            signal.signal(signal.SIGTERM, old_term or signal.SIG_DFL)
        log.close()
