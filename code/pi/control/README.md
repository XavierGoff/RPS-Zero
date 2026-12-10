# pi/control/

The game state machine, the decision policies, the hand interface, the servo
control and the timing log. The servos are driven by a PCA9685 PWM board on I2C
bus 1 (address 0x40, 50 Hz), powered from a separate 5V 3A supply with shared
ground (see "Servos" below).

Files:
- `state_machine.py` – `Game`, the state machine below, and `run()`, the main
  loop with the safety net (whatever happens, the hand ends with `safe_stop()`)
- `decision.py` – when to commit to a move: `HoldPolicy` (default) and
  `FixedOffsetPolicy` (the first design, kept for comparison)
- `hand.py` – the `Hand` interface (abstract base class)
- `fake_hand.py` – `FakeHand`: prints each command with its time, pretends to move
- `real_hand.py` – `RealHand`: the servo hand; each game command becomes one
  `ServoHand` command. Elbow positions, timings and move times at the top
- `servo_hand.py` – `ServoHand`: the servos by name: `set_finger()`, `pose()`
  (`POSES` and `WRIST_POSES` at the top), `relax()`; "the last command wins";
  optional stagger
- `pca9685.py` – the register-level PCA9685 driver (smbus2 only), with a dry run
- `calibration.json` – per servo: channel, `open_us`, `closed_us`
  (tune with `tools/servo_jog.py`)
- `round_log.py` – console lines, and a CSV row + summary per round
  (`--quiet`: no console lines but errors)
- `cue.py` – `main.py --cue`: one big line with a beep for each beat counted
  (ROCK, PAPER, SCISSORS), SHOOT! when the clock reaches the predicted SHOOT
  time (the first `tick()` after it, so up to `poll_ms` late), and the judged
  result in plain words (or `NO RESULT` and why). It only prints, so it never
  delays the game loop. With the metronome, READY comes the same way two beats
  before each beat 1. It also keeps the current word and the last result for
  the camera window (`--show`), even with `--cue off`. `combine()` gives the
  game one cue made of several, each getting every event: the cue line and the
  robot's OLED (`--oled`, `pi/display/screen.py`). The game also tells the cue
  each throw it sends the hand (`thrown`, again after a revision): the cue line
  only notes it, the OLED shows it
- `play_test.py` – `main.py --play-test`: after each round, ask what the player
  really threw and score the camera (below)
- `metronome.py` – `main.py --beats metronome`: the hand counts the rounds
  itself (beats 1–3 and SHOOT on a fixed tempo, then `--round-gap-s`), with
  the same events as the audio, plus a READY event two beats before each
  beat 1 (the first beat 1 comes two beats after the start); the game only
  logs it and passes it to the cue. `next_round()` gives the wait between
  rounds for the camera window's bar
- `../fusion.py` – camera + glove → the one reading the policy acts on (below)

## The game

```
          beat 1/2               beat 3 (SHOOT time predicted)
  IDLE ------------> LISTENING -----------------------------> ARMED
   ^  \___________________ beat 3 ________________________/    | poll vision every 5 ms;
   |              LISTENING: no beat for 2 s -> IDLE            | the policy commits -> hand.throw()
   |                                                             v
   |      hold 1 s, then the idle pose                        THROWING
   +--------------------------------------------- RESULT <------+ SHOOT confirmed (and thrown)

  abort from ARMED/THROWING -> idle pose -> IDLE:
     no SHOOT by pred + 400 ms | wrong 4th word | the chant starts again (beat 1-3)
```

The hand pumps on beats 1–3 – short pumps, between `PUMP_TOP` and `PUMP_BOTTOM`
in `real_hand.py` – each going down for half a beat (`down_s`: from the
metronome's bpm, or the time between the last two beats; at least 0.1 s). Beat
3's pump is shortened if needed so it is back at the top when the shoot stroke
starts. **The elbow doesn't wait for the decision:** at beat 3 the game
schedules `hand.shoot()`, the full stroke from `PUMP_TOP` to the shoot end, to
start `estimated_shoot_time_s()` before `pred`, so it lands at SHOOT. The
decision only sets the fingers and wrist (`hand.throw()`), timed to finish with
the elbow, or at once if it comes later than that. Between rounds the elbow
rests at `PUMP_TOP`.

**Starting from the glove (`--start duel` / `fist`).** Before the round above:
`WAIT_CHALLENGE` ("Challenge me": the human beckons, palm up, `glove/beckon.py`)
→ `ACCEPT` (`hand.beckon()`, "Challenge accepted", for
`estimated_beckon_time_s()`) → `WAIT_FIST` ("Make a fist": the glove reads rock
for 0.3 s; `--start fist` begins here) → `COUNTING`, IDLE's part: the beat
source starts counting again (`ImuBeats.restart()`, `Metronome.restart()`), so
the first pump after the fist is beat 1. Until then every beat-source event is
ignored, and so is any stamped before the fist. Rounds and aborts end in
`WAIT_FIST`.

**Matches (`--first-to N`).** Each round the hand or the human wins is a point;
draws and rounds without a result aren't. When RESULT ends on the round that
gives one side N points, the game goes to `MATCH_OVER` instead of home: the
hand won: `hand.dismiss()`, for its `estimated_dismiss_time_s()` + 2 s; the human
won: 3 s, no gesture. The cue is told (`cue.match_over`: the OLED shows YOU
LOSE, or YOU WIN then ...REMATCH, with the final score), one `MATCH` line is
logged (shown even with `--quiet`), and that round's row gets `match_score`
(the hand's points first, e.g. `5-3`) and `match_winner` (`hand` or `human`).
Beat-source events are ignored in `MATCH_OVER`; then the score is 0-0 and the
game goes back to where it started: `WAIT_CHALLENGE` (a new beckon, the
challenge reset), `WAIT_FIST` or `IDLE`. `--first-to 0` (the default): no
matches. The hand pumps on each detected pump, down for half the measured
gap (beat 1: the last tempo, or `PUMP_DOWN_S`). `pred` is the SHOOT time predicted at beat 3: the
start of the vowel of "shoot" (its "sh" starts ~150 ms earlier). On the laptop
clips SHOOT is confirmed 0–70 ms after `pred`, and beat 3 arrives ~0.5 s before it.

**When to commit (`decision.py`).** The human pumps a fist on every beat and
only forms their throw around SHOOT, so reading vision early just sees the fist.
`HoldPolicy` reads the throw as it forms:
- commit as soon as paper or scissors is seen, usable, on every frame for
  `hold_ms` (25 ms);
- a fist only counts as rock on frames captured after SHOOT is confirmed, and
  needs `rock_hold_ms` (100 ms): every throw starts as a fist, so only the fist
  *staying* closed says it's rock;
- otherwise commit at `pred + deadline_ms` (200) on the latest reading, or the
  random fallback move if that reading is unusable.

The holds are counted in frames at the frame rate the policy measures each
round (the median gap between new frames): 25 ms is 3 frames at 120 fps, 4 at
the camera's 147. So they stay the same in ms if the model runs slower than
the camera.

**Camera + glove (`--glove fake|live`, `pi/fusion.py`).** With a glove, every
poll combines `vision.latest()` with `glove.latest()`, and `HoldPolicy` acts on
the result exactly as it would on a camera reading (same holds, same checks):
- the glove is left out, so the camera's reading is used unchanged, if it is
  faulted (a wiring fault on either finger, an I2C error, no sample yet, or a
  sample older than `stale_ms`) or its confidence is below `glove_min_conf` (0.3);
- if the camera has no prediction (`latest()` is None), the glove decides alone;
- otherwise `fused ∝ camera × max(glove, glove_floor) ^ glove_weight` per
  gesture, renormalised (defaults 0.05 and 1.0). The camera's `none` share is
  kept: the glove can't tell whether a hand is in view. The fused reading keeps
  the camera frame's `t_capture`, so the holds still count camera frames.

Why the floor and the weight: the glove's scores are sharp, not calibrated
probabilities. They come from two fingers through a fixed formula, so a fully
open hand scores rock ~0.02 (exactly 0 at the clamp) however unsure the reading
really is. Multiplied in raw, a confident glove outvoted a confident camera
(camera rock 0.92 × glove paper 0.91 gave paper 0.62), and a 0 vetoed that
gesture outright. `glove_floor` stops any one glove score ruling a gesture out;
`glove_weight` below 1 softens the glove (0 ignores it), above 1 sharpens it.
Both are in `pi/config.py`, next to `glove_min_conf`; tune them on play-test
logs. Agreement makes the reading surer; disagreement makes it less sure (it can
drop below `min_confidence`, so the hand falls back), and the surer of the two
can win. The DECIDE line shows both, e.g.
`camera paper 0.55 + glove paper 0.80 (conf 0.90) -> paper 0.80`.

With `--vision off` there is no camera reading, so the glove decides alone, and
the result is judged by `--judge` (default `auto`: the glove with `--vision off`,
fused with a camera and a glove, else the camera). A glove that is left out at
the judge leaves the camera alone (`fused`) or nothing (`glove`: "unclear").
The JUDGE line names who judged, e.g. `glove: the human shows paper 0.80`.

**Early rock (with a glove).** Rock used to come late: a fist only counts once
SHOOT is confirmed, and then needs `rock_hold_ms`, so the hand's paper landed
~350 ms after SHOOT. Now, with a glove, if the fused reading still shows a fist
at `pred - rock_commit_ms` (150 ms) and nothing is committed, rock is committed
then (`commit_how` "early rock") and the hand starts paper. Until `pred +
rock_revise_ms` (120 ms) the policy keeps counting: paper or scissors held for
the normal `hold_ms` revises it once, and the hand switches to the counter (the
last command wins; also while the result already shows). Paper and scissors
are decided as before, and the judging is unchanged (it judges the move the
hand ended on). `rock_commit_ms = None` turns it off; rounds without a glove
never use it.

**When a decision can come.** From beat 3 (`Game._arm()`) the policy is polled.
Paper and scissors have no earlier limit than their hold (`hold_ms`): seen
from the first frames, they commit ~20 ms after beat 3 is reported, i.e. about
one beat minus ~90 ms before `pred` (−390 ms at 0.5 s beats). Rock only counts on
readings captured once SHOOT is confirmed (`shows_throw()` in `decision.py`)
and then needs `rock_hold_ms`, so the earliest rock is ~confirmed + 92–95 ms
(the hold counts frames, the first at 0 ms). The deadline is `pred +
deadline_ms`. An early decision doesn't throw early: the hand waits so it
lands at `pred` (`_commit()`).
`--glove fake` plays its own throws, unrelated to the fake camera: it checks
the wiring, not the accuracy.

The hand throws at once, unless that would land it before `pred` (an early
commit waits). All settings are in `pi/config.py`; the defaults are placeholders
until the measurement in `tools/README.md` ("gesture_onset").

**Fallbacks**, each logged with its reason:

| Case | Detected by | What happens |
|---|---|---|
| No reading / stale | `latest()` is None, or older than 100 ms (or from the future) | fallback move at the deadline |
| Low confidence | below 0.6 | fallback move at the deadline |
| "none" | the label is none | fallback move at the deadline |
| SHOOT with no count | SHOOT before beat 3 | ignored; the hand doesn't move |
| Double trigger | a second SHOOT in a round | ignored |
| Wrong 4th word | beat 4, then a reject (not "sh") | abort |
| Chant restarts | beat 1–3 while waiting for SHOOT | abort, and count it as a new round |
| No SHOOT | none by `pred` + 400 ms | abort |
| Ctrl+C / any error | `run()` | `safe_stop()` (a 2nd Ctrl+C can't interrupt it), round logged `interrupted`, error re-raised |

**Later: the hand sets the tempo.** A round starts in one place,
`Game._arm(predicted_shoot)`, and the pump is sent from one place,
`Game._on_beat()`. A tempo-leading mode would schedule pumps at a fixed pace in
`tick()` and call `_arm()` with its own known SHOOT time, behind a config flag.

## Timing log

Each run writes `results/game_<date>.csv` (not committed) and prints a summary
per round. Times are seconds from the start of the run (with `--audio file`,
the same as in the recording); differences are in ms.

| Column | Meaning |
|---|---|
| `outcome` | win / draw / lose / unclear, or no_shoot / wrong_word / chant_restarted / interrupted |
| `predicted_shoot_s` | SHOOT predicted at beat 3 (the vowel) |
| `sh_s`, `vowel_s`, `confirmed_s` | the "sh" of "shoot", its vowel (beat 4), when SHOOT was confirmed |
| `first_readable_s`, `readable_gesture` | the first frame that showed the throw (rock: only after SHOOT) |
| `commit_s`, `commit_how` | when the policy committed, and why |
| `gesture`, `confidence`, `vision_age_ms`, `p_*` | the reading it committed on (with `--glove`: the fused reading; the play-test CSV has the camera and glove apart) |
| `vision_fps` | the frame rate the policy got frames at this round (used for the holds) |
| `revised`, `revise_ms` | an early rock corrected: "rock->paper" or "rock->scissors" (the human's), and when, in ms from the predicted SHOOT; blank if not |
| `fallback`, `move` | why the fallback was used (if it was), and the move the hand ended on (after a revision, the counter) |
| `throw_s`, `est_finish_s` | `hand.throw()` sent (the fingers); + `estimated_move_time_s()` |
| `readable_after_vowel_ms` | how late the human's throw became readable |
| `commit_after_readable_ms` | what the policy's hold cost |
| `finish_after_sh_ms`, `finish_after_vowel_ms`, `finish_after_predicted_ms` | **how late the hand lands compared with the human** |
| `human_throw` | what the camera saw 300 ms after the hand finished (the win/lose check, not ground truth) |
| `human_tempo_ms`, `pump_lag_ms` | the human's tempo (ms between their pumps this count), and how long after each detected pump the hand's down-stroke began, on average |
| `match_score`, `match_winner` | `--first-to`: on the round that ends a match, its score (the hand's points first, e.g. `5-3`) and who won it (`hand` or `human`); blank on every other round |
| `glove_first_read_ms`, `decision_ms`, `elbow_start_ms`, `elbow_land_ms`, `fingers_start_ms`, `fingers_land_ms` | the chain, in ms from the predicted SHOOT: the first glove reading that shows the throw by itself (the same test as the camera's "readable"; empty without a glove), the decision, the elbow's shoot stroke sent and landed, the fingers sent and landed. Each round's summary prints it as one `timing  vs SHOOT:` line, to see where a pause comes from |

## Play test (`--play-test`)

Scores the camera against what the player says they threw, which is ground
truth (`human_throw` is only the camera judging itself). From the repo root:

    python pi/main.py --vision real --audio live --hand fake --play-test --person p01

After each round it prints one line, then asks what you threw (r / p / s, Enter
to skip) and prints WIN / LOSS / DRAW for the hand:

    ROUND 1  camera: PAPER (0.90)  ->  hand: SCISSORS  |  decided -11 ms vs SHOOT
    ROUND 5  camera: no usable guess (stale (362 ms old))  ->  hand: SCISSORS (fallback)  |  decided +204 ms vs SHOOT
    ROUND 7  ABORTED: no SHOOT heard in time

"decided" is when the policy committed, in ms from the predicted SHOOT (`pred`;
negative = before it). Wait for the question before starting the next chant:
anything heard while it is open is thrown away. Each round is added to
`results/play_test_<date>.csv` (same date as that run's `game_<date>.csv`):

| Column | Meaning |
|---|---|
| `person`, `round` | from `--person`; the round number in the game log |
| `vision_guess`, `confidence` | the reading the hand acted on (empty after a fallback): the camera's, or the fused one with `--glove` |
| `decided_vs_shoot_ms` | when it committed, from the predicted SHOOT (negative = before) |
| `hand_move` | the counter the hand threw |
| `real_throw` | what you typed (empty if skipped) |
| `correct` | yes / no (a fallback counts as no); empty if skipped |
| `result` | win / loss / draw for the hand, or skipped / aborted |
| `note` | why it fell back, or why the round was aborted |
| `cam_p_rock` … `cam_p_none` | the camera's probabilities at the commit |
| `glove_p_rock`, `glove_p_paper`, `glove_p_scissors` | the glove's scores at the commit (empty without `--glove`) |
| `glove_conf`, `glove_fault` | the glove's confidence, and why it was faulted (empty if it wasn't) |
| `fused_p_rock` … `fused_p_none` | what the hand acted on (= the camera's if the glove was left out; empty without `--glove`) |

With `--glove`, `vision_guess`, `confidence` and `correct` are about the fused
reading, the round line says `camera+glove:` (or `glove:` with no camera) and
the totals say "camera+glove accuracy".

Ctrl+C prints the totals: rounds, the camera's accuracy and the hand's win rate
(over the rounds you answered), and the median and worst (latest) decision time
vs SHOOT. The game itself runs exactly as without the flag.

## Hand interface spec (for the servo side)

The game drives the hand through seven methods. `RealHand` in
`pi/control/real_hand.py` implements them (it subclasses `Hand` from
`pi/control/hand.py`) on top of `ServoHand`; `python pi/main.py --hand real`
uses it. `RealHand()` is created with no arguments, so its settings are at the
top of `real_hand.py`, the pulse widths in `calibration.json` and the finger
and wrist positions in `POSES` and `WRIST_POSES` in `servo_hand.py`.

### Poses

| Pose | Fingers | Wrist | Elbow |
|---|---|---|---|
| READY | fist | closed | `PUMP_TOP` |
| REST | open, relaxed | closed | the raised end (`ELBOW_RAISED`, open_us) |
| rock / scissors | your choice of angles | closed | the shoot end (`ELBOW_SHOOT_END`, closed_us), set by `shoot()` |
| paper | your choice of angles | open | the shoot end (`ELBOW_SHOOT_END`, closed_us), set by `shoot()` |

The wrist moves in the same command as the fingers (`WRIST_POSES` in
`servo_hand.py`; open/closed are its `open_us`/`closed_us`).

### Methods

| Method | When the game calls it | What it must do | Returns |
|---|---|---|---|
| `start()` | once, at startup | set up PWM, power the servos, go to REST | when ready (may block) |
| `ready_pose()` | after `start()` and at the end of each round | go to READY | at once |
| `pump(down_s=None)` | on beats 1, 2 and 3 of the chant | a short pump: elbow from `PUMP_TOP` to `PUMP_BOTTOM` and back, the up-stroke `down_s` after the down-stroke (the game passes half a beat; `None`: `PUMP_DOWN_S`) | at once |
| `shoot()` | `estimated_shoot_time_s()` before the predicted SHOOT, decided or not | the elbow's full stroke, `PUMP_TOP` to the shoot end; the fingers and wrist stay | at once |
| `throw(g)` | when the game has decided: at once, or so the fingers finish with the elbow | the fingers and wrist form `g` (`"rock"`, `"paper"` or `"scissors"`) together, in one update; the elbow stays; `ValueError` for anything else | at once |
| `beckon()` | `--start duel`, once the human has beckoned | palm up (the wrist's `palm_up_us` in `calibration.json`), elbow at `PUMP_TOP`, thumb, index and middle out, ring and pinky curled; then index and middle curl to `BECKON_CURL` (0.7) and open 3 times, `BECKON_STEP_S` (0.3 s) each way, while the others stay put; then READY. `estimated_beckon_time_s()` says how long | at once |
| `dismiss()` | `--first-to`, when the hand wins the match | READY (as before a round); after `DISMISS_WRIST_S` (0.4 s) the wrist alone to its paper position (`WRIST_OPEN`), the fingers still closed; then the fingers open and close `DISMISS_TIMES` (4) times, ending open, `DISMISS_STEP_S` (0.3 s) each step, the wrist staying; then READY. Made only of existing poses; a newer command cancels the rest. `estimated_dismiss_time_s()` says how long (3.7 s) | at once |
| `reset()` | end of round, only if `idle_pose = "rest"` | stop what's in progress, go to REST | at once |
| `safe_stop()` | on exit, Ctrl+C or any error | go to REST, wait until still, then stop the PWM (or hold) | only once the hand is still |
| `estimated_move_time_s(g)` | at every throw, to plan the timing | seconds from `throw(g)` until the fingers and wrist have formed `g`, from the fist (`RealHand`: `MOVE_TIME_S`) | a float, no hardware access |
| `estimated_shoot_time_s()` | at beat 3, to schedule `shoot()` | seconds the shoot stroke takes (`RealHand`: `ELBOW_SWING_S`) | a float, no hardware access |

(With `idle_pose = "rest"` the game also calls `ready_pose()` on beat 1, to
wake the hand up before it pumps.)

### Rules

1. **Commands don't wait.** Every command except `start()` and `safe_stop()`
   starts the motion and returns within 20 ms – no `time.sleep()` in them. The
   game has to keep listening while the hand moves. A two-part motion like
   `pump()` (down, then up) needs a `threading.Timer` or a background thread for
   its second half.
2. **The last command wins.** A new command replaces the one in progress, and
   the hand heads straight for the new target: `throw()` arrives during a pump,
   `ready_pose()` during a throw. Cancel any pending second half (the pump's
   up-stroke) when a new command comes in.
3. **`safe_stop()` is the safety net.** It must never raise (wrap it in
   `try/except`), must work before `start()`, mid-move and when called twice,
   and returns only once the hand is still. Never cut power mid-move.
4. **Measure `estimated_move_time_s(g)` and `estimated_shoot_time_s()`**, e.g.
   from slow-motion video: `throw(g)` from the fist to the gesture formed, and
   `shoot()` from `PUMP_TOP` to the shoot end. The game uses them to time
   the throw, and the log uses it to report how late the hand lands. Give each
   gesture its own time if they differ.
5. Use `time.monotonic()` for any timing (the same clock as the camera and audio).

### Timing budget

- Beats are ~0.3–0.6 s apart, and a pump takes half a beat down and half a beat
  back up, so it fits. Beat 3's has only until the shoot stroke starts:
  `beat - ELBOW_SWING_S` (0.2 s at 120 bpm; less with the chant, heard ~90 ms
  late), so it is shorter, never under 0.1 s.
- The elbow lands at SHOOT on its own schedule. What the decision decides is the
  fingers: when it comes after `pred - MOVE_TIME_S[g]`, they land late by the
  difference. Every ms saved there makes the hand look faster than the human;
  the `timing` line shows where the time goes.

### How to check it

On the Pi, from `pi/` with the venv active (**the hand will move**):

    RPS_REAL_HAND=1 python -m unittest tests.test_hand_contract -v

These are the same contract tests `FakeHand` passes. Off the Pi the same command
runs `RealHand` as a dry run (see "Servos"). `tests/test_servo_hand.py` checks
the driver, `ServoHand` and `RealHand` on a pretend driver every run, including
that a `throw()` or `safe_stop()` cancels the pump's pending up-stroke. Then try
a whole game with a recording and the fake vision:

    python pi/main.py --hand real --audio file <clip.wav> --vision-mode scripted

## Servos

PCA9685 on I2C bus 1 (`/dev/i2c-1`: GPIO2 SDA, GPIO3 SCL), address 0x40, 50 Hz.
`i2cdetect -y 1` should list `40`. The board's V+ comes from the 5V 3A supply,
never the Pi; VCC is the Pi's 3.3V; grounds shared. Its OE pin (low = outputs on)
is not wired to the Pi yet; it could be, with gpiozero, to cut every servo at once.

| Channel | 0 | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|---|
| Servo | thumb | index | middle | ring | pinky | wrist | elbow |

(The channels are set in `calibration.json`.)

**Calibration.** `python tools/servo_jog.py` (from the repo root): pick a servo,
nudge it ±10/±50 µs, set the current pulse as its `open_us` or `closed_us`, try
a pose, and save to `calibration.json`. Every position is a fraction of that
range: 0 = open, 1 = closed. For the elbow, the shoot stroke ends at closed_us
(servo_jog's "gc"; `ELBOW_SHOOT_END` in `real_hand.py`) and open_us is the
raised end (`ELBOW_RAISED`); the pumps stay between `PUMP_TOP` (0.15) and
`PUMP_BOTTOM` (0.6), near the raised end. The wrist goes to its open end
for paper and its closed end for every other pose (`WRIST_POSES` in
`servo_hand.py`), and to `palm_up_us` for the beckon. Every pulse is clamped to
400–3500 µs.

**The last command wins.** Each `ServoHand` command takes a new number from a
counter; a write still waiting from an older command (a staggered finger, the
pump's up-stroke) is dropped if a newer command has come in by then. One lock
guards the counter and the I2C bus.

**Stagger.** `STAGGER_MS` in `real_hand.py` (default 0) spaces out the servos of
each command to spread the current spikes. The writes then run in a background
thread, so commands still return at once, but the last servo starts
6 × `STAGGER_MS` late, which adds straight to the throw time. Use it only if the
supply sags when the hand moves.

**`safe_stop()` blocks.** It goes to REST, waits `SETTLE_S` (there is no
position feedback), then cuts the PWM. It is exempt from the 20 ms rule, and it
must not hand the wait to a background thread: the board keeps pulsing after
the program exits, so the PWM must be off before `safe_stop()` returns.

**Dry run.** Pulses are printed instead of sent when `--dry-run` is passed, or
automatically when this is not a Pi (smbus2 won't import, or there is no
`/dev/i2c-1`). On a Pi where nothing answers at 0x40 it stops with "PCA9685 not
found at 0x40: check SDA/SCL/VCC/GND", unless `--dry-run` was passed.

    python pi/control/pca9685.py --dry-run          # one channel around 1500 µs
    python pi/control/servo_hand.py --dry-run       # every pose, with its time in ms
    python tools/servo_jog.py --dry-run             # the calibration tool
