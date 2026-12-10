# pi/

Everything that runs on the Raspberry Pi 5: vision, audio cadence detection,
the game state machine and servo control, all in Python.

Subfolders:
- `vision/` – capture, the `Vision` interface, fake and real recognisers
- `audio/` – cadence / onset detection, and the audio sources for the game
- `control/` – the game state machine, decision policies, the `Hand` interface,
  fake and real hands, the timing log
- `glove/` – the opponent's flex-sensor glove: ADS1115 driver, fake glove, and
  calibration, shape, confidence and hold time (in the game with `main.py --glove`)
- `display/` – the robot's 128x64 I2C OLED (`main.py --oled`): `oled.py`, a
  small SSD1306/SH1106 driver on smbus2 and Pillow that sends only the pages that
  changed, from its own thread; `screen.py`, the game on it (an evil grin while
  waiting, the count, the hand's throw, and a line of banter with the score after
  each round: the lines are the `WIN`, `DRAW` and `LOSE` lists at its top), drawn
  exactly as `tools/fake_game.py` draws. Wiring: VCC 3.3 V, GND, SDA pin 3, SCL pin 5, the
  same bus as the PCA9685; `i2cdetect -y 1` should list 3c and 40. A full screen
  is ~1 KB, ~100 ms at the Pi's default 100 kHz: `dtparam=i2c_arm_baudrate=400000`
  in `/boot/firmware/config.txt` makes it four times faster (the PCA9685 is fine
  with that). The text needs `sudo apt install fonts-dejavu-core` (Pillow's own
  font is small); check the screen with `tools/oled_test.py`
- `tests/` – unit and contract tests (no mic, camera or hand needed)

Files:
- `main.py` – starts vision, the beats (audio or IMU) and the hand and runs the
  game. Each part is picked with a flag (`--vision`, `--hand`, `--beats`,
  `--audio`, `--glove`, `--judge`); see the root README
- `config.py` – every game setting in one place
- `fusion.py` – combines the camera's probabilities with the glove's scores into
  the one reading the decision policy acts on (`--glove`)
- `clock.py` – `Clock` (`time.monotonic()`) and `SimClock`, a pretend clock that
  lets the tests run a whole round in milliseconds
- `requirements.txt` – Python dependencies for the Pi

Run the tests from this folder with the venv active:

    python -m unittest -v
