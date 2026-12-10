"""Every game setting in one place.

Times are in ms unless the name ends in _s. "pred" is the SHOOT time predicted
at beat 3: the start of the vowel of "shoot" (its "sh" starts ~150 ms earlier).

Not here, because they calibrate those parts rather than the game: the audio
thresholds (top of audio/cadence.py), the servo pulse widths
(control/calibration.json, tuned with tools/servo_jog.py), the finger and wrist
positions of each pose (POSES and WRIST_POSES, top of control/servo_hand.py), the
elbow, timings and measured move times of the real hand (top of control/real_hand.py),
the glove's ADC settings (top of glove/ads1115.py) and each person's glove
calibration (data/glove_calib/<pid>.json, made with tools/glove_live.py).

main.py uses CONFIG. The tests make their own with a few fields changed, e.g.
Config(stale_ms=50).
"""

from dataclasses import dataclass, field

GESTURES = ("rock", "paper", "scissors")


@dataclass(frozen=True)
class Config:
    """The game settings; see each comment."""

    # --- When to commit to a move (control/decision.py) ------------------------
    # "hold": read the throw as it forms (default). "fixed": read vision once at
    # pred + fixed_offset_ms (the first design, kept for comparison).
    policy: str = "hold"
    # hold: commit once paper or scissors has been seen this long, frame after
    # frame. The policy turns it into a number of frames at the frame rate vision
    # delivers, measured each round: 25 ms is 3 frames at 120 fps and 4 at the
    # camera's 147, and it stays 25 ms if the model makes vision slower.
    hold_ms: float = 25
    # hold: rock needs longer, counted only on frames captured after SHOOT. Every
    # throw starts as a fist, so only the fist staying closed says it's rock.
    rock_hold_ms: float = 100
    # With a glove: a fist still showing (in the fused reading) this long before SHOOT
    # is committed as rock then ("early rock"), so the hand starts paper in time
    # (None: no early rock)...
    rock_commit_ms: float | None = 150
    # ...and if paper or scissors is then held (hold_ms) by this long after SHOOT, the
    # hand switches to the counter, once a round.
    rock_revise_ms: float = 120
    # hold: commit by pred + this at the latest, on the latest reading.
    deadline_ms: float = 200
    # TODO: set hold_ms, rock_hold_ms and deadline_ms from the record_pi.py
    # training clips: how many ms after the on-screen SHOOT does each gesture become
    # recognisable? (tools/README.md, "gesture_onset"). These are placeholders until then.

    # fixed: when to read vision, relative to pred (negative = before).
    fixed_offset_ms: float = -300
    # Read vision.latest() this often while deciding (about every camera frame).
    poll_ms: float = 5
    # The hand never finishes before pred + this: an early commit waits before
    # throwing, a late one throws at once.
    land_offset_ms: float = 0

    # --- Is a vision reading usable? -----------------------------------------------
    stale_ms: float = 100           # older than this is stale (a frame comes every ~7 ms)
    min_confidence: float = 0.6     # below this the reading is too unsure to act on
    fallback_move: str = "random"   # when nothing usable was seen: "random" or a gesture

    # --- Round flow ------------------------------------------------------------------
    # Abort if SHOOT isn't confirmed by pred + this. cadence.py accepts a 4th beat
    # up to 0.4 beats late, then confirms it ~90 ms later.
    shoot_timeout_ms: float = 400
    listen_timeout_ms: float = 2000  # back to IDLE if the chant stops before beat 3
    pump_on_beats: tuple = (1, 2, 3)  # hand.pump() on these beats
    result_hold_ms: float = 1000    # hold the throw this long after the hand finishes
    # Win/lose is judged on the human's gesture this long after the hand finishes
    # (or after SHOOT, if later), when both hands are out.
    judge_after_ms: float = 300
    # Between rounds: "ready" (fist up, via ready_pose()) or "rest" (relaxed, via
    # reset(); then ready_pose() on beat 1).
    idle_pose: str = "ready"

    # --- The sensor glove (glove/flex.py) -----------------------------------------
    # Bend: 0 = this person's open hand .. 1 = their fist (from their calibration).
    # A finger becomes "bent" once its bend rises above glove_bent_above, and
    # "straight" again only once it falls below glove_straight_below. The gap
    # between the two (hysteresis) stops a finger held near the line flickering.
    glove_bent_above: float = 0.6
    glove_straight_below: float = 0.4
    # A glove shape is "decided" once it has held this long, sample after sample,
    # like hold_ms and rock_hold_ms above. Rock needs longer for the same reason:
    # every throw starts as the pumping fist.
    glove_hold_ms: float = 25
    glove_rock_hold_ms: float = 100
    # A shape only counts as held while the confidence is at least this. Below
    # it (a finger near the middle, i.e. moving) the hold restarts, and a decided
    # shape goes back to undecided until it has held again. Below it the game
    # also leaves the glove out of the decision (fusion.py, main.py --glove).
    glove_min_conf: float = 0.3
    # Camera + glove (fusion.py): fused ~ camera * max(glove, glove_floor) ** glove_weight,
    # renormalised. The glove's scores are sharp, not calibrated probabilities: they
    # come from two fingers through a fixed formula (flex.scores_of), so a hand held
    # fully open scores rock ~0.02, and exactly 0 at the clamp, however unsure the
    # reading really is. Multiplied in as they are, they outvote a confident camera,
    # and a 0 vetoes that gesture whatever the camera sees.
    # glove_floor: no glove score counts as less than this, so no single glove score
    # can rule a gesture out. glove_weight: how far to trust the scores; 1 = as they
    # are, below 1 softens them (0 = ignore the glove), above 1 sharpens them.
    # Tune both on play-test logs (the cam_p_*, glove_p_* and real_throw columns).
    glove_weight: float = 1.0
    glove_floor: float = 0.05
    # A reading outside this range is a wiring fault on that finger, and it is
    # never classified. Below: the flex sensor is disconnected (the 47k pulls the
    # input to 0 V). Above: the 47k is missing (the input floats up to 3.3 V).
    glove_fault_low_v: float = 0.3
    glove_fault_high_v: float = 3.1
    glove_calib_s: float = 2.0      # calibration: record the open hand, then the fist, this long each
    glove_min_span_v: float = 0.2   # refuse a calibration whose open and fist are closer than this

    # --- Fake parts ------------------------------------------------------------------
    fake_move_s: dict = field(default_factory=lambda: {"rock": 0.20, "paper": 0.25,
                                                       "scissors": 0.30})  # throw times
    fake_pump_s: float = 0.25       # FakeHand: one pump stroke
    fake_shoot_s: float = 0.30      # FakeHand: the elbow's shoot stroke
    fake_beckon_s: float = 1.8      # FakeHand: beckon() back to READY
    fake_dismiss_s: float = 3.7     # FakeHand: dismiss() back to READY (as RealHand's)
    fake_pose_s: float = 0.30       # FakeHand: start / ready_pose / reset / safe_stop
    fake_fps: float = 120           # FakeVision: frames per second
    fake_latency_ms: float = 15     # FakeVision: frame captured -> prediction ready
    fake_random_change_s: float = 0.4  # FakeVision random mode: a new gesture this often

    seed: int | None = None         # random seed (fallback move, random vision); None = new
    log_dir: str = "results"        # one CSV per run goes here (relative to the repo root)

    def __post_init__(self):
        if self.policy not in ("hold", "fixed"):
            raise ValueError(f"policy must be 'hold' or 'fixed', not {self.policy!r}")
        if self.idle_pose not in ("ready", "rest"):
            raise ValueError(f"idle_pose must be 'ready' or 'rest', not {self.idle_pose!r}")
        if self.fallback_move not in ("random",) + GESTURES:
            raise ValueError(f"fallback_move must be 'random' or a gesture, "
                             f"not {self.fallback_move!r}")
        if not 0 <= self.glove_straight_below < self.glove_bent_above <= 1:
            raise ValueError("need 0 <= glove_straight_below < glove_bent_above <= 1")
        if not 0 <= self.glove_min_conf <= 1:
            raise ValueError("glove_min_conf must be 0..1")
        if not self.glove_weight >= 0:
            raise ValueError("glove_weight must be 0 or more")
        if not 0 <= self.glove_floor < 1:
            raise ValueError("glove_floor must be 0 or more, and below 1")
        if not self.glove_fault_low_v < self.glove_fault_high_v:
            raise ValueError("need glove_fault_low_v < glove_fault_high_v")


CONFIG = Config()
