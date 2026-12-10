# pi/vision/

Captures frames from the PS3 Eye (320x240, YUYV, ~147 fps measured) and runs
the trained model on each one to read the throw as it forms.

Files:
- `capture.py` – `Camera` class: opens the PS3 Eye, applies manual exposure
  with `v4l2-ctl`, keeps only the latest frame in a background thread
- `gesture.py` – the `Vision` interface and `GesturePrediction`, what the game
  needs from any gesture recogniser
- `fake_vision.py` – `FakeVision`: random, keyboard or scripted gestures, so the
  game runs without a camera or model
- `no_vision.py` – `NoVision`: `main.py --vision off`, no camera at all
  (`latest()` is always None), so the glove decides and judges alone
- `features.py` – what the model sees of a frame, in plain numpy: the 2x2
  downsample to 120x160 and the HOG vector (5940 numbers), the same numbers as
  training (`training/baseline_lopo.py`, scikit-image's `hog`)
- `real_vision.py` – `RealVision`: camera + model, see [RealVision](#realvision);
  also `HogModel`, which reads the model file (and `save_model()`, which writes it)
- `display.py` – the camera window (`main.py --show`, `tools/camera_view.py`):
  `Display` draws a frame with the overlay, `CameraWindow` shows it from a loop
  at most every 33 ms, `StreamDisplay` serves it to a browser instead; see
  [The camera window](#the-camera-window)
- `stream.py` – `Stream`: a small MJPEG server (standard library `http.server`
  + OpenCV JPEG) serving the newest image at `http://<pi>:8000`. `put()` only
  swaps a reference, so it never slows the caller; each viewer gets the newest
  image at most 25 times a second, and the ones in between are dropped for it
- `model_hog_lr.npz` – the trained model, from `training/train_final.py` on the
  laptop. Not in git (`*.npz`): copy it here on the Pi
- `scripts/demo_190512.csv` – the scripted human for
  `data/laptop_audio/p00/voice_20261111-190512.wav`

## The Vision interface

The game only ever calls `start()`, `stop()` and `latest()`. `latest()` returns
the newest `GesturePrediction`, or None before the first:

| Field | Meaning |
|---|---|
| `label` | `rock`, `paper`, `scissors` or `none`: the most likely class |
| `probs` | a probability for each of the four labels, summing to 1 |
| `confidence` | `probs[label]` |
| `t_capture` | `time.monotonic()` when the **frame** was captured, not when inference finished |

Build one with `GesturePrediction.from_probs(probs, t)` (a model that outputs
probabilities) or `from_label(label, confidence, t)` (one that only outputs a
label). Rules every implementation follows, checked by
`tests/test_vision_contract.py`: `latest()` never waits for the camera or model;
`t_capture` is on `time.monotonic()` and never goes backwards; `stop()` can be
called twice.

The game reads `latest()` every 5 ms around SHOOT. A reading is unusable if it is
older than 100 ms, "none", or below 0.6 confidence (`pi/config.py`).

## FakeVision

`python pi/main.py --vision-mode random|keyboard|scripted` (from the repo root):

- `random` – a new random gesture every 0.4 s
- `keyboard` – r / p / s for rock / paper / scissors, n for none; it stays until
  the next key. Hold r (rock) through the chant like a pumping fist, and press
  p or s around SHOOT
- `scripted` – rows of `time_s,label,confidence` from a CSV (`--vision-script`;
  the default is the demo script). `time_s` counts from the start of the run,
  which with `--audio file` is the start of the recording. The label `freeze`
  stalls the camera until the next row, so the last frame goes stale.

Like the real camera it delivers frames at 120 fps, each ready 15 ms after
capture.

## RealVision

`python pi/main.py --vision real` (on the Pi, with `model_hog_lr.npz` here).
A background thread takes the newest frame from `Camera`, turns it greyscale
as `tools/record_pi.py` saved the training clips, computes `features.py`'s HOG
vector, and runs the model in numpy: standardise, dot, softmax. It stores
`GesturePrediction.from_probs(probs, t_capture=<the frame's timestamp>)`, which
`latest()` returns without waiting. When inference is slower than the camera,
the frames in between are skipped. `stop()` prints the frames processed per
second, the mean inference time (features + model) and how many camera frames
were skipped. About 3 ms a frame on the laptop; measure it on the Pi.

Only numpy and OpenCV run here: scikit-learn trains the model on the laptop
(`training/train_final.py`) and exports plain arrays. To get a new model onto
the Pi:

    python training/train_final.py                      # laptop, writes pi/vision/model_hog_lr.npz
    python tools/vision_replay.py data/raw/p01/paper_000.npz  # a clip through it, no camera

then copy `model_hog_lr.npz` to `pi/vision/` on the Pi. Check it there with the
camera plugged in, from `pi/` (moves nothing):

    RPS_REAL_VISION=1 python -m unittest tests.test_vision_contract -v

The tests (`tests/test_features.py`, `tests/test_real_vision.py`) need no
camera: a fake camera feeds recorded frames from `data/raw` through
`RealVision`. The comparison with scikit-image runs where scikit-image is
installed (the laptop).

`latest_frame()` gives the frame the newest prediction was made from (as the
camera gave it, with its capture time), and `rates()` the camera's and the
model's frame rates over the last 60 frames. `RealVision(model_path=None)` runs
without a model, frames only (`tools/camera_view.py --no-model`).

## The camera window

`python pi/main.py --vision real --show` (on the Pi's screen, or `DISPLAY=:0`
over SSH) opens a window showing the newest frame, scaled up 2x, with the
model's top label and probability, a bar per class, the cue word (ROCK /
PAPER / SCISSORS / SHOOT!) large in the centre while it is current, the last
round's result and the camera and model fps. With `--beats metronome`, whose
times are known, it also shows READY two beats before each beat 1 and, between
rounds, a thin bar along the bottom that fills up until the next round starts
(the IMU and the chant give no warning, so nothing extra). The game loop draws it from the
main thread at most every 33 ms (`cv2.waitKey(1)` each time); q in the window
stops the game as Ctrl+C does, and on stop it prints how long a `show()` took
on average. A test with a fake window checks that the game makes the same moves
at the same times with or without it.

`--stream` serves the same picture to a browser at `http://<pi>:8000` instead
(no screen needed, so it works over SSH): the game loop only hands the stream a
function that draws it, and the drawing and JPEG encoding happen in the
stream's thread when a browser wants a frame. A test checks that the game makes
the same moves at the same times with it.

To frame the scene without the game:

    python tools/camera_view.py                     # camera + model; q stops
    python tools/camera_view.py --no-model          # the camera only, no model file needed
    python tools/camera_view.py --snapshot out.png  # one frame with the overlay, for SSH
    python tools/camera_view.py --stream            # the live view in a browser, for SSH

## Test capture

Needs `v4l-utils` (`sudo apt install v4l-utils`). From the `pi/` folder with the
venv active:

    python vision/capture.py

Prints delivered fps over ~5 s, mean brightness, and whether each camera
control was applied.
