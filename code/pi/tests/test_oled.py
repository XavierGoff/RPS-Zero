"""The robot's OLED (display/oled.py, display/screen.py, main.py --oled and
tools/oled_test.py), on a pretend I2C bus: no screen or Pi needed.

Run from pi/:  python -m unittest tests.test_oled -v
"""

import ast
import contextlib
import importlib
import io
import random
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

try:
    from PIL import Image, ImageChops, ImageDraw, ImageFont
except ImportError:  # Pillow is only needed for the OLED
    Image = None

if Image is not None:
    import display.oled
    from display.oled import ADDRESS, SH1106_INIT, SSD1306_INIT, Oled, pages
    from display.screen import (BANTER, DRAW, GESTURE_S, GRIN_S, LOSE, RESULT_S, SHOOT_S,
                                SQUINT_S, STATUS_WORDS, WIN, GameScreen, face_screen, font,
                                render, say_screen, small_line)

import main
from clock import SimClock
from control.cue import CUE_HOLD_S, Cue, Cues, combine
from control.pca9685 import PCA9685, lock_for
from control.state_machine import ACCEPT, STATUS, WAIT_CHALLENGE, WAIT_FIST
from tests.helpers import chant, make_game, play

TOOLS = Path(__file__).resolve().parents[2] / "tools"
# The game's timing tests, run again with the OLED on (test_duel reads game.cue.current(),
# which only the cue line has: the camera window's, not the OLED's)
TIMING_TESTS = ("tests.test_state_machine", "tests.test_early_rock", "tests.test_metronome",
                "tests.test_cue", "tests.test_match")
COMMAND, DATA = 0x00, 0x40


def quiet(message):
    pass


class FakeBus:
    """smbus2.SMBus's block write, pretending to be the controller: it records each
    write as (address, control byte, data) and keeps the display RAM (132 columns,
    as on an SH1106), so .screen(first_column) is what the panel shows.
    fail_from: from that write on (0: from the first), nothing answers (OSError).
    gate: a threading.Event that each RAM write waits for (set .entered first)."""

    def __init__(self, fail_from=None):
        self.writes = []
        self.fail_from = fail_from
        self.unlocked = 0  # writes made without the bus lock held
        self.gate, self.entered = None, threading.Event()
        self.ram = [bytearray(132) for _ in range(8)]
        self.page = self.column = 0

    def write_i2c_block_data(self, address, control, data):
        if not lock_for(1).locked():
            self.unlocked += 1
        if len(data) > 32:
            raise ValueError("smbus2 sends at most 32 bytes at a time")
        if self.fail_from is not None and len(self.writes) >= self.fail_from:
            raise OSError(121, "Remote I/O error")
        if control == DATA and self.gate is not None:
            self.entered.set()
            self.gate.wait(2)
        self.writes.append((address, control, bytes(data)))
        if control == COMMAND and len(data) == 3 and data[0] & 0xF8 == 0xB0:
            self.page, self.column = data[0] & 7, (data[1] & 0x0F) | (data[2] & 0x0F) << 4
        elif control == DATA:
            for byte in data:
                self.ram[self.page][self.column] = byte
                self.column += 1

    def write_byte_data(self, address, register, value):  # the PCA9685's single writes
        self.write_i2c_block_data(address, register, [value])

    def screen(self, first_column=0):
        return [bytes(page[first_column:first_column + 128]) for page in self.ram]

    def commands(self):
        return [b for _, control, data in self.writes if control == COMMAND for b in data]

    def pages_written(self):
        """The pages written to, in order (one per page write)."""
        return [data[0] & 7 for _, control, data in self.writes
                if control == COMMAND and len(data) == 3 and data[0] & 0xF8 == 0xB0]


def dots(*pixels):
    """A 128x64 picture with these (x, y) pixels lit."""
    image = Image.new("1", (128, 64))
    for xy in pixels:
        image.putpixel(xy, 1)
    return image


@unittest.skipIf(Image is None, "Pillow is not installed")
class TheDriver(unittest.TestCase):
    def oled(self, driver="ssd1306", bus=None, **kwargs):
        bus = bus or FakeBus()
        return Oled(driver, smbus=bus, say=quiet, thread=False, **kwargs), bus

    def test_the_init_sequence_per_driver(self):
        ssd1306 = [0xAE, 0xD5, 0x80, 0xA8, 0x3F, 0xD3, 0x00, 0x40, 0x8D, 0x14, 0x20, 0x02,
                   0xA1, 0xC8, 0xDA, 0x12, 0x81, 0xFF, 0xD9, 0xF1, 0xDB, 0x40, 0x2E, 0xA4, 0xA6]
        sh1106 = [0xAE, 0xD5, 0x80, 0xA8, 0x3F, 0xD3, 0x00, 0x40, 0xAD, 0x8B,
                  0xA1, 0xC8, 0xDA, 0x12, 0x81, 0xFF, 0xD9, 0x22, 0xDB, 0x35, 0xA4, 0xA6]
        self.assertEqual((SSD1306_INIT, SH1106_INIT), (ssd1306, sh1106))
        for driver, init, column in (("ssd1306", ssd1306, 0), ("sh1106", sh1106, 2)):
            with self.subTest(driver=driver):
                oled, bus = self.oled(driver)
                self.assertTrue(oled.found)
                # init, then the RAM cleared page by page from the first column, then on
                clear = [b for p in range(8) for b in (0xB0 | p, column, 0x10)]
                self.assertEqual(bus.commands(), init + clear + [0xAF])
                self.assertEqual(bus.writes[0], (ADDRESS, COMMAND, bytes(init)))
                self.assertEqual(bus.screen(column), [bytes(128)] * 8)
                self.assertEqual({address for address, _, _ in bus.writes}, {0x3C})

    def test_pixels_land_in_the_right_byte(self):
        p = pages(dots((3, 10), (127, 63)))
        self.assertEqual((p[1][3], p[7][127]), (0x04, 0x80))  # page 1 bit 2; page 7 bit 7
        self.assertEqual(sum(map(sum, p)), 0x04 + 0x80)

    def test_only_what_changed_is_sent(self):
        oled, bus = self.oled()
        bus.writes.clear()
        oled.show(dots())  # blank, as after the clear: nothing to send
        oled.show(dots((5, 44)))  # page 5 only
        self.assertEqual(bus.pages_written(), [5])
        self.assertEqual(sum(len(d) for _, c, d in bus.writes if c == DATA), 128)
        oled.show(dots((5, 44)))  # the same picture again (another image): nothing
        self.assertEqual(bus.pages_written(), [5])
        oled.show(dots((0, 0), (9, 60)))  # page 5 back to blank, pages 0 and 7 lit
        self.assertEqual(bus.pages_written(), [5, 0, 5, 7])
        self.assertEqual(bus.screen(), pages(dots((0, 0), (9, 60))))

    def test_sh1106_pages_start_at_column_2(self):
        oled, bus = self.oled("sh1106")
        bus.writes.clear()
        oled.show(dots((0, 20), (127, 20)))
        self.assertEqual(bus.commands(), [0xB2, 0x02, 0x10])  # page 2, from column 2
        self.assertEqual(bus.screen(2), pages(dots((0, 20), (127, 20))))
        self.assertEqual((bus.ram[2][2], bus.ram[2][129]), (0x10, 0x10))

    def test_the_latest_frame_wins_and_show_never_waits(self):
        bus = FakeBus()
        oled = Oled("ssd1306", smbus=bus, say=quiet)  # with its thread
        bus.writes.clear()
        bus.gate = threading.Event()
        oled.show(dots((0, 0)))         # A, page 0: the thread starts sending it...
        self.assertTrue(bus.entered.wait(2))
        start = time.perf_counter()
        oled.show(dots((0, 8)))         # ...B, page 1, while the bus is busy with A
        oled.show(dots((0, 16)))        # C, page 2
        self.assertLess(time.perf_counter() - start, 0.05)  # neither waited for the bus
        bus.gate.set()
        oled.close(off=False)           # sends what is left, and leaves it on
        self.assertEqual(bus.pages_written(), [0, 0, 2])  # A, then C over it: B never
        self.assertEqual(bus.screen(), pages(dots((0, 16))))
        self.assertNotIn(0xAE, bus.commands())

    def test_close_switches_the_panel_off(self):
        oled, bus = self.oled()
        oled.close()
        self.assertEqual(bus.writes[-1], (ADDRESS, COMMAND, bytes([0xAE])))
        oled.show(dots((1, 1)))  # too late: nothing
        self.assertEqual(bus.writes[-1], (ADDRESS, COMMAND, bytes([0xAE])))

    def test_every_write_holds_the_bus_lock_shared_with_the_pca9685(self):
        oled, bus = self.oled()
        oled.show(dots((1, 1)))
        self.assertEqual(bus.unlocked, 0)
        pca = PCA9685(dry_run=True, say=quiet)  # bus 1, as the OLED
        self.assertIs(pca.lock, oled.lock)
        self.assertIs(oled.lock, lock_for(1))
        self.assertIsNot(lock_for(2), lock_for(1))  # the glove's bus has its own
        pca.bus, pca.dry_run = FakeBus(), False  # as if on the Pi
        pca.set_pulse_us(0, 1500)
        pca.all_off()
        self.assertEqual((len(pca.bus.writes), pca.bus.unlocked), (2, 0))


@unittest.skipIf(Image is None, "Pillow is not installed")
class WithoutTheScreen(unittest.TestCase):
    def test_a_missing_screen_warns_once_and_carries_on(self):
        said, bus = [], FakeBus(fail_from=0)
        oled = Oled("ssd1306", smbus=bus, say=said.append)
        self.assertFalse(oled.found)
        for _ in range(3):
            oled.show(dots((1, 1)))  # nothing happens, nothing raised
        oled.close()
        self.assertEqual(len(said), 1)
        self.assertIn("no SSD1306 OLED at 0x3C on bus 1", said[0])
        self.assertIn("carrying on without the OLED", said[0])
        self.assertEqual(bus.writes, [])

    def test_no_smbus2(self):
        said = []
        with mock.patch.dict(sys.modules, {"smbus2": None}):  # import smbus2 fails
            oled = Oled("sh1106", say=said.append)
        oled.show(dots((1, 1)))
        self.assertFalse(oled.found)
        self.assertEqual(said, ["smbus2 is not installed; carrying on without the OLED"])

    def test_a_screen_that_stops_answering(self):
        said, bus = [], FakeBus()
        oled = Oled("ssd1306", smbus=bus, say=said.append, thread=False)
        bus.fail_from = len(bus.writes)  # a wire comes loose
        oled.show(dots((1, 1)))
        oled.show(dots((2, 2)))
        self.assertFalse(oled.found)
        self.assertEqual(len(said), 1)
        self.assertIn("the OLED stopped answering", said[0])


class Shown:
    """An Oled stand-in: the images shown."""

    def __init__(self):
        self.images, self.closed = [], False

    def show(self, image):
        self.images.append(image)

    def close(self, off=True):
        self.closed = True


def fake_game_drawing():
    """tools/fake_game.py's canvas(), fit(), say() and face(), lifted out of the file
    without its hardware (it opens the OLED and the hand when run): the font is
    screen.py's, and what they would show goes to the list returned with them."""
    tree = ast.parse((TOOLS / "fake_game.py").read_text(encoding="utf-8"))
    defs = [node for node in tree.body if isinstance(node, ast.FunctionDef)
            and node.name in ("canvas", "fit", "say", "face")]
    shown = []
    names = {"Image": Image, "ImageDraw": ImageDraw, "ImageFont": ImageFont,
             "F": font(30).path, "o": SimpleNamespace(show=shown.append)}
    exec(compile(ast.Module(body=defs, type_ignores=[]), "fake_game.py", "exec"), names)
    return names, shown


@unittest.skipIf(Image is None, "Pillow is not installed")
class WhatItShows(unittest.TestCase):
    def setUp(self):
        self.clock = SimClock(10.0)  # the face grins (10.0 % 1.2 = 0.4 < 0.8)
        self.screen = GameScreen(Shown(), self.clock, rng=random.Random(1))

    def shown(self):
        """The screen now, without the text size: ("say", text, small line) or
        ("face", squinting, small line)."""
        screen = self.screen.content()
        return (screen[0], screen[1], screen[3]) if screen[0] == "say" else screen

    def test_the_banter_lists(self):
        self.assertIn(f"WIN = {WIN!r}", (TOOLS / "fake_game.py").read_text(encoding="utf-8"))
        self.assertEqual(DRAW, ["AGAIN.", "LUCKY", "HMM..."])
        self.assertEqual(LOSE, ["...REMATCH", "GLITCH", "NOT FAIR"])
        self.assertEqual(BANTER, {"win": WIN, "draw": DRAW, "lose": LOSE,
                                  "unclear": ["NO RESULT"]})

    def test_waiting_the_face_with_the_state_or_the_score(self):
        self.assertEqual(self.screen.content(), ("face", False, "HAND 0  YOU 0"))  # --start now
        for state, word in ((WAIT_CHALLENGE, "CHALLENGE ME"), (ACCEPT, "ACCEPTED"),
                            (WAIT_FIST, "MAKE A FIST")):
            self.screen.status(STATUS[state])
            self.assertEqual(self.shown(), ("face", False, word))
        self.screen.status(None)  # counting: the score again
        self.assertEqual(self.shown(), ("face", False, "HAND 0  YOU 0"))

    def test_the_face_grins_then_squints(self):
        times = (0.0, 0.79, 0.81, 1.19, 1.21, 2.01, 2.41)
        self.assertEqual([self.screen.content(t)[1] for t in times],
                         [False, False, True, True, False, True, False])
        self.assertEqual((GRIN_S, SQUINT_S), (0.8, 0.4))  # fake_game.py's evil()
        grin, squint = (pages(render(("face", squint, None))) for squint in (False, True))
        self.assertNotEqual(grin, squint)

    def test_notices_over_everything(self):
        self.screen.beat(1)
        self.screen.notice("NO GLOVE")
        self.assertEqual(self.shown(), ("say", "NO GLOVE", None))
        self.screen.notice(None)
        self.assertEqual(self.shown(), ("say", "ROCK", None))

    def test_the_count(self):
        for n, word in ((1, "ROCK"), (2, "PAPER"), (3, "SCISSORS")):
            self.screen.beat(n)
            self.assertEqual(self.screen.content(), ("say", word, 30, None))
        self.screen.shoot()
        self.assertEqual(self.shown(), ("say", "SHOOT!", None))
        self.clock.sleep(CUE_HOLD_S + 0.01)  # nothing new for a while: the face
        self.assertEqual(self.shown()[0], "face")

    def test_ready_until_beat_1(self):
        self.screen.ready(self.clock.now() + 1.5)
        self.clock.sleep(1.4)
        self.assertEqual(self.shown(), ("say", "READY", None))
        self.clock.sleep(0.2)
        self.assertEqual(self.shown()[0], "face")

    def test_the_hands_throw_after_shoot(self):
        self.screen.beat(3)
        self.clock.sleep(0.25)
        self.screen.thrown("paper")  # sent before SHOOT
        self.assertEqual(self.shown(), ("say", "SCISSORS", None))  # no spoilers before SHOOT!
        self.clock.sleep(0.25)
        self.screen.shoot()
        self.clock.sleep(SHOOT_S - 0.01)
        self.assertEqual(self.shown(), ("say", "SHOOT!", None))
        self.clock.sleep(0.02)
        self.assertEqual(self.shown(), ("say", "PAPER", None))

    def test_a_throw_after_shoot_and_a_revision(self):
        self.screen.shoot()
        self.clock.sleep(0.1)
        self.screen.thrown("paper")  # decided after SHOOT: shows once SHOOT! has had SHOOT_S
        self.clock.sleep(SHOOT_S)
        self.assertEqual(self.shown(), ("say", "PAPER", None))
        self.screen.thrown("scissors")  # an early rock revised: the counter, at once
        self.assertEqual(self.shown(), ("say", "SCISSORS", None))

    def test_the_result_waits_for_the_throw_then_holds(self):
        self.screen.shoot()
        self.screen.thrown("scissors")  # shows from SHOOT + SHOOT_S
        self.clock.sleep(0.3)
        self.screen.result("paper", "scissors", "win")  # judged at SHOOT + 0.3
        self.assertEqual(self.shown(), ("say", "SCISSORS", None))  # the throw had 0.05 s
        self.clock.sleep(SHOOT_S + GESTURE_S - 0.3 + 0.001)
        kind, line, small = self.shown()
        self.assertEqual((kind, small), ("say", "HAND 1  YOU 0"))  # the score small under it
        self.assertIn(line, WIN)
        self.clock.sleep(RESULT_S - 0.01)
        self.assertEqual(self.shown(), ("say", line, "HAND 1  YOU 0"))  # held for the result time
        self.clock.sleep(0.02)
        self.assertEqual(self.shown()[0::2], ("face", "HAND 1  YOU 0"))

    def test_the_result_time_is_the_games(self):
        screen = GameScreen(Shown(), self.clock, result_s=2.5)
        screen.result("rock", "paper", "win")
        self.clock.sleep(2.49)
        self.assertIn(screen.content()[1], WIN)

    def test_banter_never_repeats_and_comes_from_its_outcomes_list(self):
        pick = random.Random(7)
        outcomes = [pick.choice(["win", "draw", "lose"]) for _ in range(300)] + ["draw"] * 30
        lines = []
        for outcome in outcomes:
            self.screen.result("rock", "paper", outcome)
            lines.append(self.shown()[1])
            self.assertIn(lines[-1], BANTER[outcome])
        self.assertEqual([a for a, b in zip(lines, lines[1:]) if a == b], [])
        for outcome in ("win", "draw", "lose"):  # and every line gets its turn
            self.assertEqual({line for line, o in zip(lines, outcomes) if o == outcome},
                             set(BANTER[outcome]))

    def test_no_result_and_the_score(self):
        self.screen.result(None, "rock", "unclear")
        self.assertEqual(self.shown(), ("say", "NO RESULT", "HAND 0  YOU 0"))  # not counted
        self.screen.result("rock", "rock", "draw")  # counted, not shown (as fake_game.py)
        self.screen.result("rock", "paper", "win")
        self.screen.result("scissors", "paper", "lose")
        self.screen.cancelled("no SHOOT heard")
        self.assertEqual(self.shown(), ("say", "NO RESULT", "HAND 1  YOU 1"))
        self.assertEqual(self.screen.score, {"win": 1, "draw": 1, "lose": 1})

    def test_a_late_result_keeps_the_next_ready(self):
        self.screen.ready(self.clock.now() + 2.0)
        self.screen.result("rock", "paper", "win")
        self.assertIn(self.shown()[1], WIN)
        self.clock.sleep(RESULT_S + 0.01)
        self.assertEqual(self.shown(), ("say", "READY", None))

    def test_the_newest_wins(self):
        self.screen.result("rock", "paper", "win")
        self.clock.sleep(0.3)
        self.screen.beat(1)  # the next count starts before the result is over
        self.assertEqual(self.shown(), ("say", "ROCK", None))

    def test_the_thread_draws_only_changes(self):
        oled = self.screen.oled
        self.screen.refresh()
        self.screen.refresh()
        self.assertEqual(len(oled.images), 1)  # nothing changed: drawn once
        self.screen.beat(1)
        self.screen.refresh()
        self.assertEqual(len(oled.images), 2)
        self.assertEqual((oled.images[1].size, oled.images[1].mode), ((128, 64), "1"))
        self.screen.start()
        self.screen.beat(2)
        for _ in range(100):  # the thread picks it up at once
            if len(oled.images) == 3:
                break
            time.sleep(0.01)
        self.screen.stop()
        self.assertEqual(len(oled.images), 3)
        self.assertTrue(oled.closed)


@unittest.skipIf(Image is None, "Pillow is not installed")
class TheDrawing(unittest.TestCase):
    """As tools/fake_game.py draws, which is proven bright on the panel."""

    def setUp(self):
        if not isinstance(font(30), ImageFont.FreeTypeFont):
            self.skipTest("no DejaVu Sans Bold (or Arial Bold) here")

    def test_exactly_as_fake_game(self):
        fake, shown = fake_game_drawing()
        texts = ["ROCK", "PAPER", "SCISSORS", "SHOOT!", "READY", "BOOTING", "NO GLOVE",
                 "NO HAND"] + [line for lines in BANTER.values() for line in lines]
        for text in texts:
            with self.subTest(text=text):
                fake["say"](text)
                self.assertEqual(render(say_screen(text)).tobytes(), shown[-1].tobytes())
                fake["say"](text, 30, "HAND 3  YOU 1")
                self.assertEqual(render(say_screen(text, "HAND 3  YOU 1")).tobytes(),
                                 shown[-1].tobytes())
        for squint in (False, True):
            with self.subTest(squint=squint):
                fake["face"](squint)
                self.assertEqual(render(face_screen(squint)).tobytes(), shown[-1].tobytes())

    def test_text_is_drawn_solid_on_the_1_bit_picture(self):
        modes = []
        real_init, real_text = ImageDraw.ImageDraw.__init__, ImageDraw.ImageDraw.text

        def old_pillow(draw, *args, **kwargs):  # before Pillow 10 (the Pi's): anti-aliased
            real_init(draw, *args, **kwargs)
            draw.fontmode = "L"

        def text(draw, *args, **kwargs):
            modes.append((draw.mode, draw.fontmode))
            return real_text(draw, *args, **kwargs)

        with mock.patch.object(ImageDraw.ImageDraw, "__init__", old_pillow), \
                mock.patch.object(ImageDraw.ImageDraw, "text", text):
            say_image = render(say_screen("PREDICTABLE", "HAND 1  YOU 0"))
            face_image = render(face_screen(False, "MAKE A FIST"))
        self.assertEqual((say_image.mode, face_image.mode), ("1", "1"))
        self.assertEqual(modes, [("1", "1")] * 3)  # no anti-aliasing, on any Pillow

    def test_the_grin_clears_the_line_under_it(self):
        for squint in (False, True):
            with self.subTest(squint=squint):
                line = Image.new("1", (128, 64))
                small_line(ImageDraw.Draw(line), "CHALLENGE ME")
                both = render(face_screen(squint, "CHALLENGE ME"))
                face_only = ImageChops.subtract(both.convert("L"), line.convert("L"))
                # at least one empty row between them (two with DejaVu, as on the Pi)
                self.assertGreaterEqual(line.getbbox()[1] - face_only.getbbox()[3], 1)

    def test_every_line_fits_the_width(self):
        screens = [say_screen(text, "HAND 10  YOU 10")
                   for text in ["SCISSORS"] + [line for lines in BANTER.values() for line in lines]]
        screens += [face_screen(False, word) for word in STATUS_WORDS.values()]
        for screen in screens:
            with self.subTest(screen=screen):
                box = render(screen).getbbox()
                self.assertTrue(box[0] >= 1 and box[2] <= 127, box)  # nothing cut off


class Events:
    """A cue stand-in that records every event as (name, time, arguments)."""

    def __init__(self, clock):
        self.clock, self.events = clock, []

    def __getattr__(self, name):
        if name not in ("status", "ready", "beat", "shoot", "thrown", "result", "cancelled"):
            raise AttributeError(name)
        return lambda *args: self.events.append((name, self.clock.now(), args))


@unittest.skipIf(Image is None, "Pillow is not installed")
class InTheGame(unittest.TestCase):
    """The OLED gets the cue's events (control.cue.combine) and changes nothing else."""

    def two_rounds(self, screen=None):
        items, _, _ = chant()
        later, _, _ = chant(start=5.0)
        g = make_game([(0.9, "rock", 0.95), (2.4, "paper", 0.9), (5.9, "scissors", 0.9)],
                      items + later, cue=True)
        if screen is not None:
            screen = screen(g.clock)
            g.game.cue = combine(g.game.cue, screen)
            screen.start()
        play(g)
        if screen is not None:
            screen.stop()
        return g, screen

    def test_the_timing_is_unchanged_with_the_oled(self):
        bus = FakeBus()
        old, _ = self.two_rounds()
        new, screen = self.two_rounds(
            lambda clock: GameScreen(Oled("ssd1306", smbus=bus, say=quiet), clock))
        self.assertEqual(new.hand.history, old.hand.history)  # same commands, same times
        self.assertEqual(new.game.transitions, old.game.transitions)
        self.assertEqual(new.cues, old.cues)  # the cue line too
        self.assertEqual([r.outcome for r in new.log.rounds], ["win", "win"])
        self.assertEqual(screen.score, {"win": 2, "draw": 0, "lose": 0})
        self.assertIn(screen.last_line, BANTER["win"])
        self.assertGreater(len(bus.writes), 42)  # frames went out after the init and clear
        self.assertEqual(bus.writes[-1], (ADDRESS, COMMAND, bytes([0xAE])))  # off at the end

    def test_the_game_tells_the_cue_each_throw(self):
        items, pred, _ = chant()
        g = make_game([(0.9, "rock", 0.95), (2.4, "paper", 0.9)], items, cue=True)
        events = Events(g.clock)
        g.game.cue = combine(g.game.cue, events)
        play(g)
        r = g.log.rounds[0]
        self.assertEqual([name for name, _, _ in events.events],
                         ["beat", "beat", "beat", "thrown", "shoot", "result"])
        thrown = next(e for e in events.events if e[0] == "thrown")
        self.assertEqual(thrown[1:], (r.throw_sent, ("scissors",)))  # as the hand was sent it
        self.assertEqual(g.game.cue.cues[0].hand_move, "scissors")  # the cue line: noted only
        self.assertFalse(any("SCISSORS" in line or "scissors" in line
                             for _, line in g.cues[:-1]))  # nothing printed until the result

    def test_a_revised_throw_is_told_again(self):
        items, pred, _ = chant()
        opens = pred - 0.05  # a fist through SHOOT - 150 ms (early rock), then paper
        g = make_game([(0.9, "rock", 0.95), (opens, "paper", 0.9)], items,
                      glove_rows=[(0.9, "rock", 0.8, 0.9), (opens, "paper", 0.8, 0.9)])
        events = Events(g.clock)
        g.game.cue = events
        play(g)
        self.assertEqual([args for name, _, args in events.events if name == "thrown"],
                         [("paper",), ("scissors",)])

    def test_combine(self):
        cue, other = Cue(out=None), Shown()
        self.assertIsNone(combine(None, None))
        self.assertIs(combine(cue, None), cue)
        self.assertIs(combine(None, other), other)
        both = combine(cue, GameScreen(other, SimClock()))
        self.assertIsInstance(both, Cues)
        both.beat(1)
        both.status("Make a fist")
        both.thrown("paper")
        self.assertEqual((cue.word, cue.hand_move, both.cues[1].move), ("ROCK", "paper", "paper"))
        self.assertEqual(both.cues[1].content(), ("say", "ROCK", 30, None))


@unittest.skipIf(Image is None, "Pillow is not installed")
class TheTimingTestsWithTheOled(unittest.TestCase):
    """The game's timing tests again, every game with an OLED as well: a GameScreen
    (with its thread) on an Oled (with its thread) on a pretend bus, given the
    cue's events as main.py --oled does. They must pass unchanged."""

    def test_they_pass_unchanged(self):
        screens = []

        def with_oled(make_game):
            def make(*args, **kwargs):
                g = make_game(*args, **kwargs)
                screen = GameScreen(Oled("ssd1306", smbus=FakeBus(), say=quiet), g.clock)
                g.game.cue = combine(g.game.cue, screen)
                screen.start()
                screens.append(screen)
                return g
            return make

        modules = [importlib.import_module(name) for name in TIMING_TESTS]
        suite = unittest.TestSuite(unittest.defaultTestLoader.loadTestsFromModule(m)
                                   for m in modules)
        result = unittest.TestResult()
        with contextlib.ExitStack() as stack:
            stack.enter_context(mock.patch.object(display.oled, "YIELD_S", 0))  # no servos
            for m in modules:
                stack.enter_context(mock.patch.object(m, "make_game", with_oled(m.make_game)))
            try:
                suite.run(result)
            finally:
                for screen in screens:
                    screen.stop()
        self.assertEqual(result.failures + result.errors, [])
        self.assertGreater(result.testsRun, 50)
        self.assertGreater(len(screens), 30)


class TheFlag(unittest.TestCase):
    def parse(self, *argv):
        with mock.patch.object(sys, "argv", ["main.py", *argv]):
            return main.parse_args()

    def test_choices(self):
        self.assertEqual(self.parse().oled, "off")
        self.assertEqual(self.parse("--oled", "sh1106").oled, "sh1106")
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            self.parse("--oled", "ssd1309")

    def run_main(self, *argv, screen=None):
        """main.main() with run() stubbed out; returns (run's arguments, printed text)."""
        out = io.StringIO()
        patches = [mock.patch.object(main, "make_screen", return_value=screen)] if screen else []
        with tempfile.TemporaryDirectory() as folder, \
                mock.patch.object(main, "REPO", Path(folder)), \
                mock.patch.object(main, "run") as run, \
                mock.patch.dict(sys.modules, {"smbus2": None}), \
                mock.patch.object(sys, "argv", ["main.py", "--beats", "metronome", *argv]), \
                contextlib.redirect_stdout(out), contextlib.ExitStack() as stack:
            for p in patches:
                stack.enter_context(p)
            main.main()
            run.call_args.args[0].log.close()  # run() would have, in stop_safely()
        return run.call_args, out.getvalue()

    @unittest.skipIf(Image is None, "Pillow is not installed")
    def test_no_screen_plays_on(self):
        call, out = self.run_main("--oled", "ssd1306")
        game = call.args[0]
        self.assertIsInstance(game.cue, Cue)  # the cue line alone, as with --oled off
        self.assertEqual(call.kwargs["parts"], [])
        self.assertEqual(out.count("carrying on without the OLED"), 1)
        self.assertIn("oled ssd1306 (not found)", out)

    def test_a_screen_gets_the_cue_and_runs_as_a_part(self):
        screen = GameScreen(Shown(), SimClock()) if Image else mock.Mock()
        call, _ = self.run_main("--oled", "sh1106", screen=screen)
        game = call.args[0]
        self.assertEqual(call.kwargs["parts"], [screen])  # started and stopped by run()
        self.assertIsInstance(game.cue, Cues)
        self.assertIsInstance(game.cue.cues[0], Cue)
        self.assertIs(game.cue.cues[1], screen)
        call, _ = self.run_main("--oled", "sh1106", "--cue", "off", screen=screen)
        self.assertIs(call.args[0].cue, screen)  # the OLED alone


@unittest.skipIf(Image is None, "Pillow is not installed")
class TheTestTool(unittest.TestCase):
    def test_pattern_then_the_title_left_on(self):
        sys.path.insert(0, str(TOOLS))
        import oled_test
        bus = FakeBus()
        oled = Oled("sh1106", smbus=bus, say=quiet)
        oled_test.show(oled, pattern_s=0)
        self.assertEqual(bus.screen(2), pages(oled_test.title("sh1106")))
        self.assertNotIn(0xAE, bus.commands()[len(SH1106_INIT):])  # left on
        pattern = pages(oled_test.pattern())
        self.assertEqual((pattern[0][0], pattern[7][127]), (0xFF, 0xFF))  # the border's corners

    def test_face_for_five_seconds(self):
        sys.path.insert(0, str(TOOLS))
        import oled_test
        t, oled = [0.0], Shown()

        def sleep(seconds):
            t[0] += seconds

        oled_test.face(oled, clock=lambda: t[0], sleep=sleep)
        self.assertAlmostEqual(t[0], 5.0, delta=0.06)
        changes = [image.tobytes() for i, image in enumerate(oled.images)
                   if i == 0 or image.tobytes() != oled.images[i - 1].tobytes()]
        self.assertEqual(len(changes), 9)  # grin 0.8 s, squint 0.4 s, grin...: 9 in 5 s
        self.assertEqual(len(set(changes)), 2)  # just the two frames
        self.assertTrue(all(a != b for a, b in zip(changes, changes[1:])))
        self.assertTrue(oled.closed)


if __name__ == "__main__":
    unittest.main()
