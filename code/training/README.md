# training/

Offline training on a laptop in Python. Produces the model that runs on the Pi.
Nothing in this folder runs on the Pi.

Files:
- `baseline_lopo.py` – the vision baseline: HOG features + logistic regression,
  scored leave-one-person-out on the clips in `data/raw/` (method and outputs in
  its docstring). Results go to `results/vision_baseline_<date>/`
- `test_baseline_lopo.py` – checks for it on made-up data
- `vision_v2_lopo.py` – follow-up to the baseline, same clips, windows, LOPO
  protocol and leak check (imported from `baseline_lopo.py`): a learning curve
  (training on 1, 2 or 3 people) and three feature variants (per-clip histogram
  equalisation, difference vs the frame at SHOOT −0.5 s, and that difference
  stacked over 3 frames 40 ms apart), each compared with the baseline per window
  and over time. Method in its docstring; results go to `results/vision_v2_<date>/`
  (`summary.md`, CSVs, PNGs)
- `test_vision_v2_lopo.py` – checks for it on made-up data
- `people.py` – which people's clips the two scripts below load: `--persons
  g01,g03` (a comma list) or `--prefix g` (everyone whose ID starts with g).
  The glove clips are people g01, g02, …, the old bare-hand ones p01–p05, and
  the two kinds are never mixed unless asked: with neither option, everyone is
  loaded only if they are all one kind, otherwise the script stops and asks.
  Both scripts print which people were loaded and how many clips of each label
- `test_people.py` – checks for it, and for both loaders' choice of people
- `train_final.py` – trains the model the Pi runs: the baseline's recipe
  (HOG + standardise + logistic regression, C = 1, rock / paper / scissors /
  none) on the clips in `data/raw/` of `--prefix g` or `--persons g01,g03`, using the frames
  in `--window` (default SHOOT +0.2 to +0.7 s) and the features from
  `pi/vision/features.py`. Prints the training frames per class and writes
  `pi/vision/model_hog_lr.npz` (gitignored: copy it to the Pi), then checks the
  Pi's numpy inference gives scikit-learn's probabilities
- `test_train_final.py` – checks for it on made-up clips
- `mark_landing.py` – when each throw lands (the hand stops and holds its
  shape, before or after SHOOT), from frame-difference motion; method and
  thresholds in its docstring. Writes `data/landing.csv` and prints
  landing − SHOOT per person;
  `--check <clip.npz>` saves a PNG to `results/landing_check/` to verify one by eye;
  `--mark <clip.npz>` steps through the frames to mark "shape readable" (R) and
  "shape complete" (C) by hand into `data/hand_marks.csv`; `--compare` prints
  detector landing minus those "complete" marks
- `label_sheet.py` – label audit: one contact sheet per throw label in
  `results/label_sheets/`, each clip's frame at landing (or SHOOT +300 ms)
- `label_corrections.py` – applies `data/label_corrections.csv` (file,
  old_label, new_label, reason) when clips are loaded; used by the three
  scripts above. The raw clips are never renamed
- `compare_baselines.py` – two `results/vision_baseline_<date>/` runs side by
  side: accuracy per window and test person, and the clips whose answer changed
- `requirements.txt` – Python dependencies for training

Run from the repo root with the Anaconda Python (it has numpy, scikit-image,
scikit-learn and matplotlib; the repo's `.venv` doesn't):

    python training/baseline_lopo.py --prefix g        # the glove clips; --prefix p: bare hand
    python training/vision_v2_lopo.py
    python training/compare_baselines.py results/vision_baseline_<old> results/vision_baseline_<new>
    python training/train_final.py --prefix g
    python -m unittest discover -s training

Planned files:
- `dataset` – dataset loader for recorded clips and labels
- `model` – small custom CNN definition
- `train` – training loop
- `eval` – evaluation metrics and plots

## Known issues with the recorded data

**`audio_onsets` in `tools/record_pi.py` clips don't mark the voice** (found
2026-11-18, not fixed). In all 76 clips in `data/raw/` (p01, p02, p03, p05), the
three `audio_onsets` (in the `.npz` and in `meta.jsonl`) are 1.021–1.027 s apart,
in every clip. The chant's beats are 0.5 s apart (120 bpm) or 0.67 s (90 bpm, p05),
so the onsets don't follow the player's voice. A likely cause, not verified:
`pi/audio/trigger.py` ignores sound for `refractory=1.0` s after each onset and
works in 16 ms blocks, so a sound that stays above its threshold fires again one
or two blocks after every refractory period, i.e. every ~1.02 s. Don't use
`audio_onsets` to line clips up; use the SHOOT cue (`cue_times`). That cue is
when it was *sent* to the screen over Raspberry Pi Connect, and the display
delay was never measured.
