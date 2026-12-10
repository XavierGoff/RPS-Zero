"""RealHand: the servo hand behind the Hand interface (control/hand.py).

Each game command becomes one ServoHand command (servo_hand.py), which sends
pulses to the PCA9685 board. The spec is "Hand interface spec" in
control/README.md. In brief:
  - Every command except start() and safe_stop() starts the motion and returns
    at once. The pump goes from PUMP_TOP to PUMP_BOTTOM and back; its up-stroke
    is sent later by a timer, down_s after the down-stroke (the game passes
    half a beat). Between rounds the elbow rests at PUMP_TOP (READY).
  - The elbow and the fingers are separate commands, timed by the game:
    shoot() is the elbow's full stroke from PUMP_TOP to the shoot end, started
    from the beat timing so it lands at SHOOT whatever the decision; throw(g)
    sets the fingers and wrist together, in one update, once the decision is in.
  - A new command replaces the one in progress, and cancels a pending up-stroke
    (ServoHand's "last command wins" counter).
  - beckon() is the hand's "challenge accepted" (main.py --start duel): palm up,
    thumb, index and middle out, ring and pinky curled; index and middle curl and
    open three times, then READY - timers a newer command cancels.
  - dismiss() is the hand's "you lose" (main.py --first-to): READY; the wrist to
    its paper position, the fingers still closed; the fingers open and close four
    times, ending open; READY - the same kind of timers, made only of existing poses.
  - safe_stop() never raises, and returns once the hand is at REST with the PWM cut.

What to tune, and where:
  - pulse widths: control/calibration.json, with tools/servo_jog.py
  - finger and wrist positions of each pose: POSES and WRIST_POSES at the top
    of servo_hand.py
  - the elbow, timings and measured move times: below

Check it, from pi/ (the hand WILL move; without smbus2 or /dev/i2c-1, e.g. on a
laptop, it runs as a dry run that prints the pulses):
    RPS_REAL_HAND=1 python -m unittest tests.test_hand_contract -v
then play with:  python pi/main.py --hand real
"""

import time

from control.hand import GESTURES, Hand
from control.servo_hand import FINGERS, POSES, WRIST_OPEN, ServoHand, pose_targets

# The elbow, as a fraction of its calibrated travel (0 = open_us, 1 = closed_us, which is
# servo_jog's "gc"). The shoot stroke ends at closed_us; the other end is the raised one.
# The pump uses only the part between PUMP_TOP and PUMP_BOTTOM, near the raised end
# (fractions on the same scale; tune them).
ELBOW_RAISED = 0.0     # the end opposite the shoot end (REST)
ELBOW_SHOOT_END = 1.0  # closed_us: where the shoot stroke lands, and the throw is held
PUMP_TOP = 0.15        # pumps start and end here, and the elbow rests here between rounds
PUMP_BOTTOM = 0.6      # pumps dip this far towards the shoot end
PUMP_DOWN_S = 0.3    # pump(): down, then back up this long after, unless given down_s
ELBOW_SWING_S = 0.3  # TODO measure on the arm: seconds for the shoot stroke, PUMP_TOP to the end
BECKON_CURL = 0.7    # beckon(): index and middle close this far, then open...
BECKON_TIMES = 3     # ...this many times...
BECKON_STEP_S = 0.3  # ...this long each way (the wrist: calibration.json's palm_up_us)
DISMISS_WRIST_S = 0.4  # dismiss(): READY, and this long later the wrist to WRIST_OPEN...
DISMISS_TIMES = 4      # ...then the fingers open and close this many times, then open...
DISMISS_STEP_S = 0.3   # ...this long each step, then READY
SETTLE_S = 0.5       # start() / safe_stop(): no position feedback, so wait this long to be still
STAGGER_MS = 0       # space out the servos of each command (spreads current spikes); 0 = off.
#                      Above 0, a shoot stroke during a staggered throw cuts the throw short.
# TODO measure (rule 4 in the README): seconds from throw(g) until the fingers and wrist,
# moving together from the fist, have formed g, with the STAGGER_MS you play with.
MOVE_TIME_S = {"rock": 0.20, "paper": 0.25, "scissors": 0.25}


def _targets(pose, elbow):
    """A whole-hand target, in the order it is sent: elbow, wrist, then the fingers."""
    return {"elbow": elbow, **pose_targets(pose)}


READY = _targets("rock", PUMP_TOP)        # fist, wrist closed, elbow at the top of the pump
REST = _targets("relax", ELBOW_RAISED)    # relaxed, wrist closed, elbow at the raised end


class RealHand(Hand):
    """Servo-driven hand. main.py builds it with no arguments; the tests pass a
    ServoHand on a pretend driver, and a shorter settle time."""

    def __init__(self, servos=None, settle_s=SETTLE_S, say=None):
        self.say = say or (lambda message: print(f"[hand] {message}"))
        self.servos = servos  # a ServoHand; made in start() if not given
        self.settle_s = settle_s
        self.started = False

    def start(self):
        if self.servos is None:
            self.servos = ServoHand(stagger_ms=STAGGER_MS, say=self.say)
        self.started = True
        self.say(f"elbow: pumps {PUMP_TOP:g} to {PUMP_BOTTOM:g}, shoot stroke to "
                 f"{ELBOW_SHOOT_END:g} in "
                 f"ELBOW_SWING_S {ELBOW_SWING_S:g} s (still to be measured on the arm)")
        self.servos.move(REST, "start: REST")
        self._wait_until_still()

    def ready_pose(self):
        self._move(READY, "ready_pose")

    def pump(self, down_s=None):
        self._move(_targets("rock", PUMP_BOTTOM), "pump down")
        # The up-stroke is the second half of this command: a newer command before
        # then (the shoot stroke, safe_stop) cancels it, so it can't pull the elbow back.
        self.servos.after(PUMP_DOWN_S if down_s is None else down_s, {"elbow": PUMP_TOP},
                          "pump up")

    def shoot(self):
        self._move({"elbow": ELBOW_SHOOT_END}, "shoot stroke")  # the fingers are throw()'s

    def throw(self, gesture):
        if gesture not in GESTURES:
            raise ValueError(f"not a gesture: {gesture!r} (expected one of {GESTURES})")
        self._move(pose_targets(gesture), f"throw {gesture}")  # fingers + wrist, one update

    def beckon(self):
        # palm up, elbow at the top, thumb/index/middle out, ring and pinky curled; then
        # index and middle curl and open BECKON_TIMES times (the rest stay put); READY
        self._move({"wrist": "palm_up", "elbow": PUMP_TOP, "thumb": 0.0, "index": 0.0,
                    "middle": 0.0, "ring": 1.0, "pinky": 1.0}, "beckon: palm up")
        for i in range(1, 2 * BECKON_TIMES + 1):
            curl = BECKON_CURL if i % 2 else 0.0
            self.servos.after(i * BECKON_STEP_S, {"index": curl, "middle": curl}, "beckon")
        self.servos.after((2 * BECKON_TIMES + 1) * BECKON_STEP_S, READY, "beckon: back to READY")

    def dismiss(self):
        # READY (as before a round); the wrist to its paper position, the fingers still
        # closed; the fingers open and close DISMISS_TIMES times, ending open, the wrist
        # staying; READY again
        self._move(READY, "dismiss: READY")
        self.servos.after(DISMISS_WRIST_S, {"wrist": WRIST_OPEN}, "dismiss: wrist")
        steps = [POSES["paper"], POSES["rock"]] * DISMISS_TIMES + [POSES["paper"]]
        for i, fingers in enumerate(steps, 1):
            self.servos.after(DISMISS_WRIST_S + i * DISMISS_STEP_S, dict(fingers), "dismiss")
        self.servos.after(DISMISS_WRIST_S + (len(steps) + 1) * DISMISS_STEP_S, READY,
                          "dismiss: back to READY")

    def reset(self):
        self._move(REST, "reset")

    def safe_stop(self):
        # Blocks on purpose: the README exempts it from the 20 ms rule ("returns only
        # once the hand is still"), and the board keeps pulsing after the program
        # exits, so relax() must have been sent before this returns.
        try:
            if not self.started:
                self.say("safe_stop: not running, nothing to do")
                return
            self.servos.move(REST, "safe_stop: REST")  # also cancels a pending up-stroke
            self._wait_until_still()
            self.servos.relax()
            self.started = False
            self.say("safe_stop: still at REST, PWM off")
        except Exception as e:  # safe_stop must never raise
            self.say(f"safe_stop: error ignored: {e!r}")

    def estimated_move_time_s(self, gesture):
        if gesture not in GESTURES:
            raise ValueError(f"not a gesture: {gesture!r} (expected one of {GESTURES})")
        return float(MOVE_TIME_S[gesture])

    def estimated_shoot_time_s(self):
        return float(ELBOW_SWING_S)

    def estimated_beckon_time_s(self):
        # palm up, the curls and openings, READY sent, then READY's own move
        return float((2 * BECKON_TIMES + 2) * BECKON_STEP_S)

    def estimated_dismiss_time_s(self):
        # the wrist, the finger steps (open and close DISMISS_TIMES times, then open),
        # READY sent, then READY's own move
        return float(DISMISS_WRIST_S + (2 * DISMISS_TIMES + 3) * DISMISS_STEP_S)

    def _move(self, targets, label):
        if not self.started:
            raise RuntimeError("RealHand: call start() first")
        self.servos.move(targets, label)

    def _wait_until_still(self):
        """Sleep long enough for any move to finish (staggered writes included)."""
        time.sleep(self.settle_s + len(REST) * self.servos.stagger_ms / 1000)
