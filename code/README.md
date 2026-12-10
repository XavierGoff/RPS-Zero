# rps-hand

A robotic hand that plays rock-paper-scissors and always wins, by predicting the
opponent's throw from early hand motion.

## Architecture

Everything runs in Python on a Raspberry Pi 5. Training happens offline on a laptop.

```
 PS3 Eye camera              PS3 Eye mic array / USB mic
 (120 fps, 320x240)          "rock, paper, scissors, shoot"
        │ frames                        │ audio
        ▼                               ▼
┌───────────────────────────────────────────────────────────┐
│ Raspberry Pi 5 (Python)                                   │
│                                                           │
│  vision/                  audio/                          │
│  capture → preprocess →   cadence / onset detection       │
│  model inference                                          │
│        │ predicted throw        │ "shoot" timing          │
│        └──────────┬─────────────┘                         │
│                   ▼                                       │
│  control/  state machine:                                 │
│            idle → listening → armed → throwing → result   │
│            servo driver (hardware PWM on GPIO)            │
└───────────────────┬───────────────────────────────────────┘
        ▲           │ PWM
        │           ▼
        │      Servos → hand ◀── separate 5V 3A supply (shared ground)
        │ exported model
┌─────────────────────────┐
│ Laptop (Python)         │
│ offline training        │
└─────────────────────────┘
```

Power: the Pi runs on its own supply; the servos run on a separate 5V 3A supply
with a shared ground. A PCA9685 PWM board is the fallback if GPIO PWM timing
proves messy.

## Repo map

| Folder       | Purpose                                              |
|--------------|------------------------------------------------------|
| `pi/vision/` | Capture, preprocessing, inference                    |
| `pi/audio/`  | Cadence / onset detection                            |
| `pi/control/`| State machine, decision policies, hand interface     |
| `pi/display/`| The robot's OLED: driver (`oled.py`) and what it shows (`screen.py`) |
| `deploy/`    | Start the game on boot on the Pi, no laptop: `run_demo.sh` (the flags), the systemd service, install/uninstall (`deploy/README.md`) |
| `pi/tests/`  | Unit and contract tests                              |
| `training/`  | Dataset loader, model, train/eval, export            |
| `tools/`     | Data logger, labelling, latency measurement; `mirror_hand.py`: the real hand copies (or with `--counter` beats) the glove live, `python3 tools/mirror_hand.py --pid p01 [--counter] [--dry-run]` |
| `data/`      | Raw data (gitignored except `data/sample/`)          |
| `results/`   | Plots and measurement outputs                        |
| `AI_USE.md`  | Log of AI tool use                                   |
| `DECISIONS.md` | Design decision log                                |

## Setup

TODO

## How to run

The game runs fully on a laptop with fake parts. From the repo root, with the
venv active:

    # replay a recording in real time, with a scripted human (fake vision, fake hand)
    python pi/main.py --audio file data/laptop_audio/p00/voice_20261111-190512.wav --vision-mode scripted

    # live mic; press r/p/s around SHOOT
    python pi/main.py --vision-mode keyboard

    # the first, fixed-time decision, for comparison
    python pi/main.py --audio file data/laptop_audio/p00/voice_20261111-190512.wav --vision-mode scripted --policy fixed

    # on the Pi, once the real parts are written
    python pi/main.py --vision real --hand real

    # score the camera: after each round, type what you really threw
    python pi/main.py --vision real --audio live --hand fake --play-test --person p01

    # decide from the camera and the sensor glove together (pi/fusion.py)
    python pi/main.py --vision real --glove live --glove-pid p01
    python pi/main.py --audio file data/laptop_audio/p00/voice_20261111-190512.wav --vision-mode scripted --glove fake

    # no camera: the glove alone decides and judges (a fallback if the camera fails)
    python pi/main.py --vision off --glove live --glove-pid p01

    # beats and SHOOT from the arm pumps (the IMU on the hand) instead of the chant
    python pi/main.py --beats imu-fake                 # laptop: a fake IMU pumping every 0.5 s
    python pi/main.py --vision real --beats imu        # on the Pi: the MPU-6500

    # the hand counts the rounds itself, on a fixed tempo
    python pi/main.py --beats metronome --bpm 100 --round-gap-s 4

    # just the cue (ROCK, PAPER, SCISSORS, SHOOT! with a beep) and each result, no log lines
    python pi/main.py --beats metronome --quiet

    # on the Pi's screen: a camera window with the model's reading, the cue and the result
    python pi/main.py --vision real --beats metronome --show
    # over SSH with no monitor: the same picture in a laptop browser at http://<pi>:8000
    python pi/main.py --vision real --beats metronome --stream

    # the game on the robot's own 128x64 OLED (check the wiring first: tools/oled_test.py)
    python pi/main.py --hand real --beats metronome --oled ssd1306

    # the demo the robot plays on boot, with no laptop (install it: deploy/README.md)
    bash deploy/run_demo.sh

| Flag | Choices | Default |
|---|---|---|
| `--vision` | `fake`, `real`, `off` (no camera: the glove alone decides and judges; needs `--glove`) | `fake` |
| `--vision-mode` | `random`, `keyboard`, `scripted` (FakeVision) | `random` |
| `--vision-script` | CSV for scripted mode | the demo script for the clip above |
| `--hand` | `fake`, `real` | `fake` |
| `--beats` | where beats and SHOOT come from: `audio` (the chant), `imu` (arm pumps on the MPU-6500, `pi/glove/imu_beats.py`), `imu-fake` (a fake IMU pumping every 0.5 s), `metronome` (the hand counts the rounds, `pi/control/metronome.py`). Only `audio` opens the mic | `audio` |
| `--bpm` | `--beats metronome` only: beats per minute | `120` |
| `--round-gap-s` | `--beats metronome` only: seconds from SHOOT to the next beat 1. Must be longer than RESULT can last (`result_hold_ms` + `deadline_ms` + the slowest throw: 1.5 s with the fake hand), and at least two beats, as READY comes two beats before beat 1 | `3.0` |
| `--audio` | `--beats audio` only: `live` (PS3 Eye mic, else the default mic), or `file PATH` | `live` |
| `--policy` | `hold` (read the throw as it forms), `fixed` | `hold` |
| `--play-test` | ask what you threw after each round and score the camera (`pi/control/README.md`, "Play test") | off |
| `--person` | participant ID for `--play-test`, e.g. `p01` | – |
| `--glove` | `off`, `fake` (the fake glove plays throws by itself), `live` (the ADS1115 on I2C bus 1), fused with the camera (`pi/control/README.md`, "Camera + glove") | `off` |
| `--glove-pid` | whose glove calibration (`data/glove_calib/<pid>.json`); needed for `live` | the fake glove's own volts |
| `--cue` | `on`: on each beat the game counts, ROCK / PAPER / SCISSORS as one big line with a beep (`\a`; over SSH it plays on the laptop), SHOOT! when the clock reaches the predicted SHOOT time, and after each round the result in plain words, e.g. `YOU: rock   HAND: paper   -> HAND WINS` (`pi/control/cue.py`). With `--beats metronome`, also READY two beats before each beat 1 (the first round starts two beats after the game does); `off` | `on` with `--beats metronome`, else `off` |
| `--count-start` | `--beats imu` with `--start fist`/`duel`: after the fist, beat 1 is the first pump after the arm is lifted (`lift`: s = −accel y below −0.15 g for 10 ms, the top of the upward swing; a dip before that is logged and ignored; with no lift within 2 s, the first dip), or the first dip at all (`immediate`, the old way). Measured on the pump logs: `pi/glove/pump.py` | `lift` |
| `--first-to` | `N`: play matches, the first to win N rounds (draws and rounds without a result don't count). The hand wins the match: the OLED shows YOU LOSE with the final score while the hand does its `dismiss()` (READY, wrist to the paper position, fingers open and close four times ending open, READY) and 2 s more; the human wins: YOU WIN, then ...REMATCH with the final score, 3 s. Then 0-0, from where the game started (CHALLENGE ME with `--start duel`, MAKE A FIST with `fist`). One `MATCH` line is printed (also with `--quiet`), and the deciding round's CSV row gets `match_score` and `match_winner`. `0`: no matches | `0` |
| `--start` | how a round starts. `duel`: the human beckons the hand – palm up, both fingers curl and open twice within 2.5 s – the hand beckons back, then each count starts once the glove reads a fist for 0.3 s; `fist`: straight to the fist; `now`: the first beat, as always. With `duel`/`fist` the IMU's beats are ignored until the fist (the first pump after it is beat 1), the metronome starts at the fist, and the cue line and the window show "Challenge me", "Challenge accepted", "Make a fist". `duel` and `fist` need `--glove live`; `duel` also the glove's IMU and its palm calibration (`tools/calibrate_palm.py`) | `now` |
| `--quiet` | hide the log lines, so only the cue, the results and errors show (and the waits for missing hardware, why the game stopped, and a missing OLED); needs the cue on | off |
| `--wait-for-hardware` | if the glove (bus 2: the ADS1115, and the MPU-6500 when it is used) or the PCA9685 (bus 1) isn't there at the start, show NO GLOVE / NO HAND on the OLED and in the log and look again every 3 s instead of stopping; the OLED says BOOTING from the moment it opens until the game begins. For starting on boot (`deploy/`) | off |
| `--stream` | `--vision real` only: serves exactly what `--show` draws as an MJPEG stream at `http://<pi>:8000` (`pi/vision/stream.py`), so a laptop browser can be the demo screen; needs no screen. The game loop only hands the stream a picture to draw (at most every 33 ms), and the drawing and JPEG encoding run in the stream's thread. Stop with Ctrl+C. Anyone on the network can watch | off |
| `--show` | `--vision real` only: a camera window, scaled up 2x, with the model's top label and a bar per class, the cue word large while it is current, the last result and the camera and model fps (`pi/vision/display.py`); with `--beats metronome`, also READY and, between rounds, a thin bar that fills up until the next one starts. Drawn from the game loop at most every 33 ms; q in the window stops the game as Ctrl+C does. Needs a screen: the Pi's desktop, or `DISPLAY=:0` over SSH. Without the game: `tools/camera_view.py` | off |
| `--oled` | `ssd1306` or `sh1106` (the screen's controller): the game, with attitude, on the robot's 128x64 I2C OLED, on bus 1 at 0x3C beside the PCA9685 (`pi/display/`), drawn exactly as `tools/fake_game.py` draws (bright on the panel: 1-bit, no anti-aliasing, DejaVu Sans Bold). Waiting (at the start, between rounds, and in the `--start duel`/`fist` states): the outline evil face, grinning 0.8 s and squinting 0.4 s, with CHALLENGE ME / ACCEPTED / MAKE A FIST small underneath, or with `--start now` the score. Then ROCK / PAPER / SCISSORS / SHOOT! on the beats (READY with the metronome), the hand's throw once SHOOT! has shown for 0.25 s, and after the judge a line of banter (`LOLLL`, `SKILL ISSUE`, `LUCKY`, `...REMATCH`, ...: the `WIN`, `DRAW` and `LOSE` lists at the top of `pi/display/screen.py`), never the same twice in a row, held for the result time with the score small underneath (`HAND 3  YOU 1`). It gets the same events as the cue line (plus `thrown`, which the cue line doesn't print), so the game doesn't change; it draws and sends from threads of its own, sharing the bus lock with the PCA9685 32 bytes at a time. Without the screen (or smbus2 or Pillow) it warns once and plays on. Which controller, and the face: `tools/oled_test.py` | `off` |
| `--judge` | who judges the human's throw for win/lose: `camera`, `glove` (alone), `fused` (both, `pi/fusion.py`), or `auto`: the glove with `--vision off`, fused with a camera and a glove, else the camera. `glove`/`fused` need `--glove`; `camera`/`fused` need a camera | `auto` |

It prints every event (beats, state changes, decisions, hand commands), a summary
per round, and writes `results/game_<date>.csv` (columns in
`pi/control/README.md`). Ctrl+C stops it safely, and so does SIGTERM (`systemctl stop`,
a shutdown): the hand to REST, the OLED off, the CSV closed. All settings are in
`pi/config.py`.

Tests, no mic, camera or hand needed (from `pi/`):

    cd pi
    python -m unittest -v

## Swapping in a real part

`main.py` never changes: each real part is one file plus one flag.

1. **Write the class.** The hand is `RealHand` in `pi/control/real_hand.py`
   (spec: "Hand interface spec" in `pi/control/README.md`). Vision is
   `RealVision` in `pi/vision/real_vision.py`, written: it needs the model,
   trained on the laptop with `python training/train_final.py` and copied to
   `pi/vision/model_hog_lr.npz` on the Pi (`pi/vision/README.md`, "RealVision").
   Keep the constructor argument-free.
2. **Pass the contract tests on the Pi**, from `pi/`. They are the same tests
   the fakes pass:

       RPS_REAL_HAND=1 python -m unittest tests.test_hand_contract -v      # the hand WILL move
       RPS_REAL_VISION=1 python -m unittest tests.test_vision_contract -v

3. **Try it with the other part still fake**, e.g.
   `python pi/main.py --hand real --audio file <clip.wav> --vision-mode scripted`,
   and check the timing log.
4. **Set the timing.** For the hand, measure `estimated_move_time_s()`. For vision,
   measure when gestures become readable (`tools/README.md`, "gesture_onset")
   and set `hold_ms`, `rock_hold_ms` and `deadline_ms` in `pi/config.py`.
5. **Play** with `--hand real` / `--vision real`.
