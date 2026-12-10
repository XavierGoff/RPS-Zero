"""Check the robot's OLED, its wiring and the driver choice, without the game
(pi/display/oled.py).

Run on the Pi from the repo root, with the pi/ venv active:
    python tools/oled_test.py --driver ssd1306       # or --driver sh1106
    python tools/oled_test.py --driver sh1106 --address 0x3D
    python tools/oled_test.py --driver ssd1306 --face  # the game's waiting face, 5 s

It shows a test pattern for --pattern-s seconds - a 1-pixel border, a cross
through the middle and a checkerboard in the top-left corner - then "RPS-ZERO"
with the driver's name under it, and leaves that on. What it tells you:
  - the whole border, square corners, checkerboard top left: wiring and driver right
  - the picture 2 pixels to the left, a strip of noise down the right edge: it is
    an SH1106, so --driver sh1106 (and main.py --oled sh1106)
  - nothing at all with --driver sh1106: most likely an SSD1306 (its charge pump is
    never switched on), so --driver ssd1306
  - "no ... OLED at 0x3C": check SDA/SCL/VCC/GND; i2cdetect -y 1 should list 3c
    (and 40, the PCA9685)
With --face, instead: the evil grin the game shows while it waits, grinning and
squinting for FACE_S seconds as in the game, then left on.
"""

import argparse
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "pi"))
from PIL import Image, ImageDraw  # noqa: E402

from display.oled import ADDRESS, DRIVERS, HEIGHT, WIDTH, Oled  # noqa: E402
from display.screen import face as evil_face, face_frame, say  # noqa: E402

FACE_S = 5.0  # --face: this long


def pattern():
    """A 1-pixel border, a cross through the middle, a checkerboard top left."""
    image = Image.new("1", (WIDTH, HEIGHT))
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 0, WIDTH - 1, HEIGHT - 1), outline=255)
    draw.line((0, HEIGHT // 2, WIDTH - 1, HEIGHT // 2), fill=255)
    draw.line((WIDTH // 2, 0, WIDTH // 2, HEIGHT - 1), fill=255)
    for y in range(2, 18):
        for x in range(2, 18):
            if (x // 4 + y // 4) % 2 == 0:
                image.putpixel((x, y), 255)
    return image


def title(driver):
    return say("RPS-ZERO", small=driver.upper())


def show(oled, pattern_s):
    """The pattern for pattern_s, then the title, left on."""
    oled.show(pattern())
    time.sleep(pattern_s)
    oled.show(title(oled.driver))
    oled.close(off=False)  # send it, and leave it showing


def face(oled, seconds=FACE_S, clock=time.monotonic, sleep=time.sleep):
    """The waiting face, as in the game (RPS-ZERO under it), for `seconds`, left on."""
    start = clock()
    while clock() - start < seconds:
        oled.show(evil_face(face_frame(clock() - start), "RPS-ZERO"))
        sleep(0.05)  # only a new frame is sent: the grin 0.8 s, the squint 0.4 s
    oled.close(off=False)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--driver", choices=list(DRIVERS), default="ssd1306",
                    help="the screen's controller (default ssd1306)")
    ap.add_argument("--bus", type=int, default=1, help="I2C bus number (default 1)")
    ap.add_argument("--address", type=lambda s: int(s, 0), default=ADDRESS,
                    help=f"I2C address (default 0x{ADDRESS:02X})")
    ap.add_argument("--pattern-s", type=float, default=3.0,
                    help="seconds the test pattern shows (default 3)")
    ap.add_argument("--face", action="store_true",
                    help=f"show the game's waiting face for {FACE_S:g} s instead")
    args = ap.parse_args()
    oled = Oled(args.driver, bus=args.bus, address=args.address)
    if not oled.found:
        sys.exit(1)
    if args.face:
        face(oled)
        print(f"{args.driver}: the face for {FACE_S:g} s (left on)")
    else:
        show(oled, args.pattern_s)
        print(f"{args.driver}: test pattern for {args.pattern_s:g} s, then RPS-ZERO (left on)")


if __name__ == "__main__":
    main()
