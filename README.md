# RPS-Zero

A robotic arm that plays rock-paper-scissors against you — and never loses. Built for Physical Computing (DESE50004) at Imperial College London (Design Engineering MEng, 2026–27), with [Ozan Kardes](https://www.linkedin.com/in/ozan-kardes-345302321/).

**Result: 98% win rate — 79 of 81 decided rounds.**

![RPS-Zero playing against the sensor glove](media/images/hero.jpg)

## Overview

The brief was an *unconventional gizmo*. RPS-Zero turns the fairest game there is into one you can't win: the player wears a **sensor glove** that feels like a controller but works as a spy. Two flex sensors and an IMU tell the arm what you're throwing the moment you throw it, and the arm plays the counter-move with five tendon-driven fingers — in time with your SHOOT.

Our first prototype watched the player with a camera and a trained model. It drew around 500 mA (not leaving enough for the servos) and added so much delay that the hand played too late, so we moved the sensing **onto the player** instead.

The arm has three motions: an MG90 **pumps** the forearm through a 3:1 gear reduction with a ball-bearing counterweight, an MG92B **twists** the palm through a 1:1.2 geared wrist, and five MG92Bs **shoot** the fingers closed on 0.4 mm Kevlar tendons, with elastics springing them back open.

`IDLE → BECKON → FIST → PUMPING → SHOOT → REVEAL → SCORE → IDLE`

| Index flex | Ring flex | You throw | Arm throws |
|---|---|---|---|
| Straight | Straight | Paper | Scissors |
| Bent | Bent | Rock | Paper |
| Straight | Bent | Scissors | Rock |
| Bent | Straight | Unknown — not a throw | No move (waits for a real shape) |

## Hardware

| Component | Purpose |
|---|---|
| Raspberry Pi 5 | Runs the whole game in Python — glove reading, decision, servos, OLED |
| PCA9685 16-ch PWM board | Generates all 7 servo signals over I²C (the Pi lacks enough hardware PWM) |
| 6× TowerPro MG92B | Five fingers and the wrist |
| 1× TowerPro MG90 | Forearm pump, through 3:1 gearing |
| SSD1306 128×64 OLED | The robot's face, count and banter |
| DSDE power board | 5 V servo rail, 2 A limit |
| Anker 165 W power bank | Separate outputs for the Pi and the servo rail, grounds joined |
| Glove: MPU-6500 IMU | Detects the pump rhythm, so the arm commits in time with SHOOT |
| Glove: ADS1115 ADC + 2 flex sensors | Index and ring bend, read through 47 kΩ dividers |
| 27 printed parts | PLA, 15% infill, Bambu Lab H2D |

The Pi and the servos never share a supply rail, so servo current spikes can't brown out the Pi. Under load the servo rail sagged only from 5.1 V to 4.8 V.

## Electronics

| Schematic | Pictorial wiring |
|---|---|
| ![KiCad schematic](electronics/schematic.png) | ![Wiring diagram](electronics/wiring-diagram.png) |

- [`electronics/schematic.png`](electronics/schematic.png) — full KiCad schematic
- [`electronics/wiring-diagram.png`](electronics/wiring-diagram.png) — pictorial wiring with wire colours and I²C addresses
- [`electronics/pinout.md`](electronics/pinout.md) — Pi pins, I²C buses and servo channels

## Code

Python on the Raspberry Pi 5, in [`code/`](code/). The game loop never changes — each part (glove, hand, beats, screen) is picked with a flag, and every part has a fake so the whole game runs and is tested on a laptop.

| Path | Role |
|---|---|
| `pi/main.py` | Entry point — wires the parts together and runs the game |
| `pi/control/` | State machine, decision policy, PCA9685 driver, servo hand and calibration |
| `pi/glove/` | ADS1115 and MPU-6500 drivers, flex calibration, pump and beckon detection |
| `pi/fusion.py` | Combines the glove readings into one move with a confidence score |
| `pi/display/` | OLED driver and the game drawn on it |
| `pi/config.py` | Every tunable number in one place |
| `pi/tests/` | Unit and contract tests — no hardware needed |
| `deploy/` | Starts the demo on boot as a systemd service |
| `tools/`, `training/` | Calibration, live views, logging, and the camera-model experiments |

Run the tests, then the demo the robot plays on boot:

```bash
cd code/pi && python -m unittest -v
cd .. && bash deploy/run_demo.sh
```

Ozan's full development notes — every flag, the camera prototype, and the hardware swap-in process — are in [`code/README.md`](code/README.md), with the design decision log in [`code/DECISIONS.md`](code/DECISIONS.md).

## CAD

| | | |
|---|---|---|
| ![Iso view](cad/screenshots/iso-view.png) | ![Exploded view](cad/screenshots/exploded-view.png) | ![Palm servo layout](cad/screenshots/palm-servo-layout.png) |

- [`cad/full-assembly.step`](cad/full-assembly.step) — the complete arm and base box
- [`cad/custom-parts/`](cad/custom-parts/) — every printed part as STL (fingers in [`custom-parts/fingers/`](cad/custom-parts/fingers/))
- [Open the model in Onshape](https://cad.onshape.com/documents/33a41c8d50b2ed0b941671a8/w/9d54d70f4a0dc0aa2dee1260/e/f0049674c43c44e642c42ded)

## Media

| File | What it shows |
|---|---|
| [final-film.mp4](media/videos/final-film.mp4) | The 60-second submission film |
| [exploded-view.mp4](media/videos/exploded-view.mp4) | Exploded-view animation, rendered in Blender from the Onshape model |
| [`media/images/`](media/images/) | Build, testing and demo-day photos |

The final A3 portfolio is in [`docs/RPS-Zero_Portfolio.pdf`](docs/RPS-Zero_Portfolio.pdf) and the demo presentation in [`docs/RPS-Zero_Presentation.pdf`](docs/RPS-Zero_Presentation.pdf).

## Lessons learned

**Sense the player, not the scene.** The camera looked like the obvious answer, but it was too slow and too power-hungry. Moving the sensing onto the player's hand made the read faster, cheaper and far more reliable — and turned the glove into the twist of the whole project.

**Design for assembly from the first version.** Most of the iterations weren't about strength — they were about getting a screwdriver in, spacing servos so they could be serviced, and tuning each finger's tension individually. Building that in from the start would have saved several reprints.

## Team & credits

- **Xavier Goff** — mechanical design and all CAD (Onshape), electronics
- **Ozan Kardes** — sensor glove and software, electronics
- Code originally developed in [OzanKardes/rps-hand](https://github.com/OzanKardes/rps-hand)

AI use is disclosed in [`code/AI_USE.md`](code/AI_USE.md): the code was written with Claude Code from prompts and designs we wrote, and reviewed and tested on the hardware by us. No AI was used for the CAD.

---

*Part of my engineering portfolio — see the [project page](https://xaviergoff.com/projects/rps-zero.html) and [more projects](https://github.com/XavierGoff).*
