# pi/audio/

Listens for the "rock, paper, scissors, shoot" cadence using the PS3 Eye mic
array (or a USB mic), and reports when "shoot" happens.

Files:
- `trigger.py` – `Trigger` class: finds the PS3 Eye mic by name, detects loud
  onsets against an adaptive noise floor, delivers `time.monotonic()` timestamps
- `cadence.py` – voice trigger for the full "rock, paper, scissors, shoot" chant.
  `ShootDetector` (numpy only) counts the beats and decides SHOOT mainly by
  timing; `Listener` runs it live on the PS3 Eye mic (callback mode, low latency) and
  puts `("beat", t, n, predicted_shoot)`, `("shoot", t, detected_at)` and
  `("reject", t, reason)` on `listener.events`, timed with `time.monotonic()`
  like the camera. `trigger.py` stays as the simple onset detector used by
  `tools/record_pi.py`.
- `sources.py` – the audio events for the game (`pi/main.py --audio`):
  `LiveAudio` wraps `cadence.Listener`; `FileAudio` replays a WAV through
  `ShootDetector` at real-time pace, so events arrive when they would live (a
  beat ~90 ms after it starts). Both give the same tuples, with `get(timeout)`.

## Test the voice trigger

From the `pi/` folder with the venv active:

    python audio/cadence.py                        # live on the PS3 Eye
    python audio/cadence.py --record --person p01  # live, and save the raw audio
    python audio/cadence.py --file clip.wav        # replay a recording (numpy only)
    python audio/cadence.py --list                 # list input devices

Stay quiet for the first 0.5 s while it measures the noise floor. It prints
each beat, each SHOOT, and why a possible SHOOT was turned down, with the
features to tune against. `--record` asks for consent first, then saves 4-channel
16 kHz WAVs to `data/raw/<person>/voice_<date>.wav` (gitignored); running
`--file` on one reproduces what was printed live, and ends with a count of
possible beats turned down.

How beats and SHOOT are decided:
- A beat starts at a sharp rise in the 100-1000 Hz voice band (so a word
  counts even when the previous one hasn't died away), and must then hold for
  80 ms and sound like a voice: harmonics of a steady pitch standing clear of
  the background, with energy above 200 Hz. Keyboard clicks fail this: on the
  laptop they are thumps below 200 Hz without harmonics.
- After 3 beats, a 4th beat on time is SHOOT if the hiss before it sounds like
  "sh", so a wrong 4th word such as "paper" doesn't fire. `--soft-sh` lets
  timing decide and only turns SHOOT down for a clear "s"; on the laptop tests
  it also fired on "paper" as the 4th word. An on-time 4th beat with a long
  "sh" before it (8+ frames) only needs 2 harmonics, so a short or weak "oo"
  still counts.
- SHOOT is confirmed about 80 ms after the vowel of "shoot" starts (about
  200 ms after its "sh" starts); the reported time is the start of the "sh".

`--recover-missed-beat` also accepts SHOOT as the 3rd beat when one beat was
missed (always with the strict "sh" check): it is off by default until it has
been checked on recordings. The thresholds are at the top of `cadence.py`;
they were tuned on laptop-mic clips, so check them on the PS3 Eye.
`python tools/score_all.py` scores every labelled laptop clip in both modes
(`--set NAME=VALUE` to try a threshold).

## Test the trigger

Needs `libportaudio2` (`sudo apt install libportaudio2`). From the `pi/` folder
with the venv active:

    python audio/trigger.py                      # defaults: --ratio 4 --refractory 1
    python audio/trigger.py --ratio 6 --refractory 0.8

Prints the RMS level, noise floor and threshold twice a second, and
`TRIGGER at <t>` on each detection. Clap or say "shoot" and adjust `--ratio` (higher = less sensitive) and
`--refractory` (seconds ignored after each trigger).
