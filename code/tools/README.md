# tools/

Helper scripts used during data collection and testing.

Files:
- `record_pi.py` – **the dataset recorder**. Runs on the Pi with the PS3 Eye
  (via `pi/vision/capture.Camera`) and an on-screen ROCK / PAPER / SCISSORS /
  SHOOT metronome; optional mic onsets via `pi/audio/trigger.Trigger`;
  `--headless` for SSH with no monitor (below)
- `record.py` – laptop-webcam prototype of the recorder (not for the real dataset)
- `calibrate_palm.py` – for `main.py --start duel`: the glove's IMU accel vector
  palm down (2 s) and palm up (2 s), averaged and saved in the person's glove
  calibration (`data/glove_calib/<pid>.json`, the finger calibration kept). They
  must be at least 70 degrees apart. `python tools/calibrate_palm.py --pid g01`
  (`--bus 2` by default; `--dry-run` with a pretend IMU)
- `camera_view.py` – the camera window without the game, for framing the
  scene (on the Pi's screen, or `DISPLAY=:0`): the model's reading, its bars
  and the fps on the live picture; `--no-model` shows the camera only (no
  model file needed); `--stream` serves the same live view at
  `http://<pi>:8000` for a laptop browser instead of a window; `--snapshot
  out.png` saves one frame with the overlay and exits. `--stream` and
  `--snapshot` work over plain SSH
- `fake_game.py` – a pretend game on the robot's OLED and hand (no glove, no
  camera): the evil face, five rounds of ROCK / PAPER / SCISSORS / SHOOT!, the
  hand's throw and a banter line each, then GG. The drawing that proved bright
  on the panel; `pi/display/screen.py` draws the same way. On the Pi:
  `python3 tools/fake_game.py` (`HAND = False` at its top: the screen only)
- `oled_test.py` – checks the robot's OLED without the game: a test pattern
  (border, cross, a checkerboard top left) for 3 s, then "RPS-ZERO" and the
  driver's name, left on. `python tools/oled_test.py --driver ssd1306` (or
  `sh1106`; `--address 0x3D`, `--bus`). The picture 2 px to the left with noise
  down the right edge means an SH1106; nothing at all with `sh1106`, most likely
  an SSD1306. Use the same choice for `main.py --oled`. `--face` shows the
  game's waiting face instead, grinning and squinting for 5 s
- `vision_replay.py` – runs recorded clips through the camera model without a
  camera: the same features and `pi/vision/model_hog_lr.npz` as `RealVision`.
  Every 20 ms from SHOOT −0.5 s to +0.9 s it prints the predicted label, its
  probability and the inference ms, then the clip's answer over the training
  window and the mean inference time.
  `python tools/vision_replay.py data/raw/p01/paper_000.npz [--model other.npz]`
- `eye_av_test.py` – checks whether the PS3 Eye's video (full fps) and mic can
  run together over USB: video only, audio only, then both, logging camera fps,
  audio blocks and overflows each second to `results/eye_av_test_<date>.csv`.
  Run `python tools/eye_av_test.py` (or `--seconds 30`) from the repo root.
- `score_all.py` – scores `pi/audio/cadence.py` on the labelled laptop clips
  in `data/laptop_audio/p00/` (soft and strict): real shoots caught, false
  SHOOTs, false beats. `--set MIN_GAP_MS=200` tries a threshold without editing
  the file; `--cadence old.py` scores another version
- `labelling` (planned) – label / check recorded clips
- `latency` (planned) – measure end-to-end latency (camera → prediction → servo)
- `gesture_onset` (planned, **TODO – sets the game's decision timing**) – from
  the `record_pi.py` clips, measure how many ms after the on-screen SHOOT
  (`cue_times["SHOOT"]`) each gesture becomes recognisable: the first frame
  from which the model (or hand labelling, before the model exists) reads the
  right label and keeps reading it. Report the spread per label and person.
  For rock, the fist is there all along, so measure when the pump stops (the
  hand stops moving down) instead. This sets `hold_ms`, `rock_hold_ms`
  and `deadline_ms` in `pi/config.py`: the deadline should cover most throws,
  and rock's hold should be longer than the time a fist takes to open into
  paper or scissors. Note the SHOOT cue is when the screen was told to show
  it; the game's clock is the voice, whose vowel lands near the cue.

## Recording on the Pi

On the Pi desktop (e.g. via Raspberry Pi Connect), from the repo root with the
pi/ venv active:

    python tools/record_pi.py --person p01                # 30 clips per label, 120 bpm
    python tools/record_pi.py --person p01 --reps 10 --bpm 100 --no-audio
    python tools/record_pi.py --person p01 --gain 30 --exposure 40   # defaults: 20, 30

Over SSH with no monitor (the glove clips are people g01, g02, ...):

    python tools/record_pi.py --person g01 --headless

`--headless` opens no window. Before each clip it prints `NEXT: show PAPER`;
every beat word (GET READY 3, 2, 1, ROCK, PAPER, SCISSORS, SHOOT) is printed as
a big line with the terminal bell at the moment the window would show it, and
`cue_times` are taken at the same point as with the window. The live picture,
with the word on it, is served at `http://<pi>:8000` for a browser on the laptop
(`pi/vision/stream.py`; the drawing and JPEG encoding run in the stream's
thread, so the recording never waits for it). Instead of the replay, each take
ends with one line (frames, fps, dropped frames, any warning) and a typed `k`
keep / `r` redo (`q` quits). The files saved are the same as with the window (a
test checks it). Without a screen and without `--headless` it stops with a
one-line hint instead of crashing in Qt.

Each round: `DO: <LABEL>` for 2 s → `GET READY` 3, 2, 1 → ROCK, PAPER, SCISSORS,
SHOOT, all on successive beats (pump your fist, throw on SHOOT; for idle keep
the hand still). The gesture name stays small in a corner after the DO prompt.

After each take the review screen loops a 0.25x replay from 0.7 s before to 0.4 s
after SHOOT, pausing briefly on the frame closest to the SHOOT cue (red border).
K keeps the clip (nothing is saved before this), R discards it and records the
same label again, SPACE restarts the replay, Q quits. Clips under 100 fps or
brightness 60 are flagged, and the number of redone takes is printed at the end.

Output: `data/raw/<person>/<label>_<NNN>.npz` with `frames` (N×240×320 uint8
greyscale), `timestamps`, `frame_ids`, `cue_times`, `audio_onsets` (all
`time.monotonic`), plus one line per clip in `data/raw/<person>/meta.jsonl`.

To line up clips recorded with different cue timings, align on the SHOOT cue:
`cue_times["SHOOT"]` in every clip's metadata, also stored as `shoot_time` in
clips recorded since the count-in was added. `prompt_time` is not comparable
between the two, because the gap from the prompt to ROCK changed.
