"""Starting on boot (deploy/): SIGTERM stops the game as Ctrl+C does, main.py
--wait-for-hardware waits for the glove and the PCA9685, and run_demo.sh's flags and
the systemd unit are sound. Pretend devices only.

Run from pi/:  python -m unittest tests.test_deploy -v
"""

import configparser
import contextlib
import io
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import main
from clock import SimClock
from config import CONFIG
from control.fake_hand import FakeHand
from control.round_log import RoundLog
from control.state_machine import stop_safely
from glove.mpu6500 import FakeMPU6500

try:
    from display.oled import Oled
    from display.screen import GameScreen
    from tests.test_oled import FakeBus
except ImportError:  # no Pillow
    Oled = None

DEPLOY = Path(__file__).resolve().parents[2] / "deploy"
UP = (0.0, 0.0, -1.0)
OFF = (0x3C, 0x00, bytes([0xAE]))  # the OLED's last write: display off


def quiet(message):
    pass


def demo_flags():
    """The flags in run_demo.sh's FLAGS=( ... ), as bash reads them (comments out)."""
    text = (DEPLOY / "run_demo.sh").read_text(encoding="utf-8")
    return shlex.split(re.search(r"^FLAGS=\((.*?)^\)", text, re.S | re.M).group(1),
                       comments=True)


class Glove:
    """glove.flex.Glove, as far as main.py uses it."""
    cal = SimpleNamespace(pid="p01", palm_up=UP)

    def latest(self):
        return None


class SigtermAfter:
    """A beat source whose get() sends this process SIGTERM on its nth call, as
    systemctl stop would during the game."""

    def __init__(self, n):
        self.n, self.calls = n, 0

    def start(self):
        pass

    def stop(self):
        pass

    def get(self, timeout):
        self.calls += 1
        if self.calls == self.n:
            signal.raise_signal(signal.SIGTERM)
        return None


@unittest.skipIf(Oled is None, "Pillow is not installed")
class Main(unittest.TestCase):
    """main.main() with pretend parts: what is left behind is what matters."""

    def setUp(self):
        self.bus = FakeBus()
        self.screens = []
        self.sigterm_before = signal.getsignal(signal.SIGTERM)

    def tearDown(self):
        signal.signal(signal.SIGTERM, self.sigterm_before)

    def make_screen(self, driver, clock, config, say):
        screen = GameScreen(Oled(driver, smbus=self.bus, say=quiet), clock)
        self.screens.append(screen)
        return screen

    def run_main(self, argv, run=None, **patches):
        """main.main() on argv, the OLED on a pretend bus, and run() wrapped so its
        arguments can be looked at (or run, a stand-in for it); patches: main's
        functions to replace. Returns (run's mock, printed text)."""
        out = io.StringIO()
        with tempfile.TemporaryDirectory() as folder, contextlib.ExitStack() as stack:
            stack.enter_context(mock.patch.object(main, "REPO", Path(folder)))
            stack.enter_context(mock.patch.object(main, "make_screen", self.make_screen))
            run = stack.enter_context(mock.patch.object(main, "run", run or
                                                        mock.Mock(wraps=main.run)))
            for name, value in patches.items():
                stack.enter_context(mock.patch.object(main, name, value))
            stack.enter_context(mock.patch.object(sys, "argv", ["main.py", *argv]))
            stack.enter_context(contextlib.redirect_stdout(out))
            main.main()
        # (the CSV must be closed by now, or the folder couldn't be removed on Windows)
        return run, out.getvalue()

    def test_sigterm_during_the_game_puts_the_hand_at_rest(self):
        hand = FakeHand(CONFIG, SimClock(), say=quiet)
        with mock.patch.object(hand, "safe_stop", wraps=hand.safe_stop) as safe_stop:
            run, out = self.run_main(
                ["--hand", "fake", "--beats", "metronome", "--oled", "ssd1306", "--quiet"],
                make_hand=mock.Mock(return_value=hand),
                make_beats=mock.Mock(return_value=SigtermAfter(3)))
        safe_stop.assert_called_once()
        self.assertEqual(hand.history[-1][1], "release")  # still at REST, servos released
        self.assertEqual(self.bus.writes[-1], OFF)         # the OLED off
        self.assertIsNone(run.call_args.args[4]._file)    # the CSV closed
        self.assertRegex(out, r"STOP +SIGTERM")           # in the journal, even with --quiet
        self.assertIs(signal.getsignal(signal.SIGTERM), self.sigterm_before)  # put back

    def test_sigterm_while_waiting_for_hardware(self):
        def sigterm(seconds):  # systemctl stop during the 3 s wait
            signal.raise_signal(signal.SIGTERM)

        make_hand = mock.Mock()
        run, out = self.run_main(
            ["--glove", "live", "--glove-pid", "p01", "--beats", "metronome",
             "--oled", "ssd1306", "--wait-for-hardware", "--quiet"],
            make_glove=mock.Mock(side_effect=RuntimeError("ADS1115 not found at 0x48")),
            make_hand=make_hand, need=self.need_sleeping_with(sigterm))
        self.assertRegex(out, r"WAIT +NO GLOVE: ADS1115 not found at 0x48")
        self.assertRegex(out, r"STOP +SIGTERM before the game began")
        make_hand.assert_not_called()
        run.assert_not_called()
        self.assertEqual(self.screens[0].notice_text, "NO GLOVE")  # what it showed last
        self.assertEqual(self.bus.writes[-1], OFF)

    def need_sleeping_with(self, sleep):
        real = main.need
        return lambda *args, **kwargs: real(*args, sleep=sleep, **kwargs)

    def test_wait_for_hardware_retries_until_the_devices_answer(self):
        hand = FakeHand(CONFIG, SimClock(), say=quiet)
        sleeps = []
        missing_glove = RuntimeError("ADS1115 not found at 0x48 on bus 2: check SDA/SCL/VCC/GND")
        make_glove = mock.Mock(side_effect=[missing_glove, missing_glove, Glove()])
        make_hand = mock.Mock(side_effect=[RuntimeError("PCA9685 not found at 0x40"), hand])
        notices = []
        real_make_screen = self.make_screen

        def make_screen(*args):
            screen = real_make_screen(*args)
            real_notice = screen.notice
            screen.notice = lambda text: (notices.append(text), real_notice(text))
            return screen

        self.make_screen = make_screen
        run, out = self.run_main(
            ["--vision", "off", "--glove", "live", "--glove-pid", "p01", "--beats", "imu",
             "--start", "duel", "--hand", "real", "--oled", "ssd1306", "--quiet",
             "--wait-for-hardware"],
            make_glove=make_glove, make_imu=mock.Mock(return_value=FakeMPU6500()),
            make_hand=make_hand, need=self.need_sleeping_with(sleeps.append), run=mock.Mock())
        self.assertEqual(sleeps, [3.0, 3.0, 3.0])  # twice for the glove, once for the hand
        self.assertIs(run.call_args.args[2], hand)  # then the game, with what answered
        shown = [n for i, n in enumerate(notices) if i == 0 or n != notices[i - 1]]
        self.assertEqual(shown, ["BOOTING", "NO GLOVE", "BOOTING", "NO HAND", "BOOTING", None])
        waits = re.findall(r"WAIT +(.*)", out)  # in the journal, even with --quiet
        self.assertEqual(waits, [f"NO GLOVE: {missing_glove} (looking again every 3 s)",
                                 "glove found after ~6 s",
                                 "NO HAND: PCA9685 not found at 0x40 (looking again every 3 s)",
                                 "hand found after ~3 s"])
        self.assertEqual(self.bus.writes[-1], OFF)

    def test_without_the_flag_a_missing_device_stops_main_as_before(self):
        with self.assertRaisesRegex(SystemExit, "no ADS1115 to read here"):
            self.run_main(["--glove", "live", "--glove-pid", "p01", "--oled", "ssd1306"],
                          make_glove=mock.Mock(side_effect=main.Missing(
                              "--glove live: no ADS1115 to read here")))
        self.assertEqual(self.bus.writes[-1], OFF)  # and still: the OLED off, the CSV closed


class Need(unittest.TestCase):
    def test_tries_again_every_3_s_then_returns_the_device(self):
        notices, said, sleeps = [], [], []
        screen = SimpleNamespace(notice=notices.append)
        log = SimpleNamespace(say=lambda tag, message: said.append((tag, message)))
        make = mock.Mock(side_effect=[OSError(121, "Remote I/O error"),
                                      main.Missing("no /dev/i2c-2"), "the glove"])
        args = SimpleNamespace(wait_for_hardware=True)
        self.assertEqual(main.need(make, "NO GLOVE", args, screen, log, sleep=sleeps.append),
                         "the glove")
        self.assertEqual(sleeps, [main.RETRY_S] * 2)
        self.assertEqual(main.RETRY_S, 3.0)
        self.assertEqual(notices, ["NO GLOVE", "NO GLOVE", "BOOTING"])
        self.assertEqual([tag for tag, _ in said], ["WAIT"] * 3)  # each reason, then found
        self.assertIn("no /dev/i2c-2", said[1][1])

    def test_without_the_flag_it_only_makes(self):
        args = SimpleNamespace(wait_for_hardware=False)
        with self.assertRaises(RuntimeError):
            main.need(mock.Mock(side_effect=RuntimeError("PCA9685 not found")), "NO HAND",
                      args, None, None, sleep=self.fail)

    def test_a_real_hand_without_its_board(self):
        def parse(*argv):
            with mock.patch.object(sys, "argv", ["main.py", *argv]):
                return main.parse_args()

        with mock.patch.dict(sys.modules, {"smbus2": None}):  # no I2C here
            with self.assertRaisesRegex(main.Missing, "no PCA9685"):
                main.make_hand(parse("--hand", "real", "--wait-for-hardware"), CONFIG,
                               SimClock(), quiet)
            hand = main.make_hand(parse("--hand", "real"), CONFIG, SimClock(), quiet)
        self.assertTrue(hand.servos.driver.dry_run)  # without the flag: a dry run, as before


class Cleanup(unittest.TestCase):
    def test_a_sigterm_cannot_interrupt_safe_stop(self):
        before = signal.getsignal(signal.SIGTERM)
        seen = []
        hand = SimpleNamespace(safe_stop=lambda: seen.append(signal.getsignal(signal.SIGTERM)))
        nothing = SimpleNamespace(stop=lambda: None)
        stop_safely(hand, nothing, nothing, RoundLog(SimClock(), 0.0, out=quiet))
        self.assertEqual(seen, [signal.SIG_IGN])
        self.assertEqual(signal.getsignal(signal.SIGTERM), before)


class TheDeployFiles(unittest.TestCase):
    def test_run_demo_flags_parse(self):
        flags = demo_flags()
        with mock.patch.object(sys, "argv", ["main.py", *flags]):
            args = main.parse_args()  # argparse would stop on a bad one
        self.assertTrue(args.wait_for_hardware)  # on boot, nothing may be plugged in yet
        text = (DEPLOY / "run_demo.sh").read_text(encoding="utf-8")
        self.assertIn('exec python3 -u pi/main.py "${FLAGS[@]}" "$@"', text)

    def test_the_demo_today(self):
        self.assertEqual(demo_flags(), [
            "--vision", "off", "--glove", "live", "--glove-pid", "p01", "--beats", "imu",
            "--start", "duel", "--first-to", "5", "--hand", "real", "--oled", "ssd1306",
            "--quiet", "--wait-for-hardware"])

    def test_the_service(self):
        unit = configparser.ConfigParser(interpolation=None)
        unit.optionxform = str  # systemd's keys are case-sensitive
        unit.read(DEPLOY / "rps-zero.service", encoding="utf-8")
        service = unit["Service"]
        self.assertEqual((service["User"], service["WorkingDirectory"]),
                         ("rpszero", "/home/rpszero/rps-hand-glove"))
        self.assertEqual(service["ExecStart"],
                         "/bin/bash /home/rpszero/rps-hand-glove/deploy/run_demo.sh")
        self.assertEqual((service["Restart"], service["RestartSec"]), ("on-failure", "3"))
        self.assertEqual((service["StandardOutput"], service["StandardError"]),
                         ("journal", "journal"))
        self.assertNotIn("network", unit["Unit"]["After"])  # no network needed
        self.assertEqual(unit["Install"]["WantedBy"], "multi-user.target")
        install = (DEPLOY / "install.sh").read_text(encoding="utf-8")
        self.assertIn(f"EXPECTED={service['WorkingDirectory']}", install)

    def test_line_endings_for_bash_and_systemd(self):
        for path in DEPLOY.iterdir():
            with self.subTest(path.name):
                self.assertNotIn(b"\r", path.read_bytes())

    @unittest.skipUnless(os.name == "posix" and shutil.which("bash"), "needs bash (on the Pi)")
    def test_the_scripts_are_bash(self):
        for name in ("run_demo.sh", "install.sh", "uninstall.sh"):
            with self.subTest(name):
                subprocess.run(["bash", "-n", str(DEPLOY / name)], check=True)


if __name__ == "__main__":
    unittest.main()
