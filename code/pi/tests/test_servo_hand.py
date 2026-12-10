"""The PCA9685 driver, ServoHand and RealHand, with no I2C: pretend buses and a
pretend driver that records every pulse. The timer tests run in real time (~2 s).

Run from pi/:  python -m unittest tests.test_servo_hand -v
"""

import sys
import time
import types
import unittest
from unittest import mock

from control.hand import GESTURES
from control.pca9685 import ALL_LED_OFF_H, FULL_OFF, LED0_ON_L, MAX_US, MIN_US, PRE_SCALE, PCA9685
from control.real_hand import (ELBOW_RAISED, ELBOW_SHOOT_END, ELBOW_SWING_S, MOVE_TIME_S,
                               PUMP_BOTTOM, PUMP_DOWN_S, PUMP_TOP, RealHand)
from control.servo_hand import FINGERS, POSES, SERVOS, WRIST_POSES, ServoHand
from tests.test_hand_contract import HandContract

CAL = {name: {"channel": ch, "open_us": 1000, "closed_us": 2000} for ch, name in enumerate(SERVOS)}
CAL["wrist"]["palm_up_us"] = 2900  # beckon(): a named position, past closed_us
ELBOW = CAL["elbow"]["channel"]
WRIST = CAL["wrist"]["channel"]

# Where the wrist goes in each pose, written out here rather than read from
# servo_hand.py: paper turns it to its open_us, every other pose to its closed_us.
EXPECTED_WRIST = {"open": "closed_us", "rock": "closed_us", "paper": "open_us",
                  "scissors": "closed_us", "relax": "closed_us"}


def quiet(message):
    pass


def pulse(fraction):
    """The pulse CAL gives for a fraction."""
    return round(1000 + 1000 * fraction)


class Recorder:
    """Stands in for the PCA9685: records (time, channel, us); channel None = all off."""

    def __init__(self):
        self.writes = []

    def set_pulse_us(self, channel, us):
        us = round(max(MIN_US, min(MAX_US, us)))
        self.writes.append((time.monotonic(), channel, us))
        return us

    def all_off(self):
        self.writes.append((time.monotonic(), None, None))

    def last(self, channel):
        return [us for _, ch, us in self.writes if ch == channel][-1]


class FakeBus:
    """Stands in for smbus2.SMBus: records register writes. answers=False: no board."""

    def __init__(self, bus=1, answers=True):
        self.answers = answers
        self.writes = []

    def read_byte_data(self, address, register):
        if not self.answers:
            raise OSError(121, "Remote I/O error")
        return 0

    def write_byte_data(self, address, register, value):
        self.writes.append((register, value))

    def write_i2c_block_data(self, address, register, data):
        self.writes.append((register, list(data)))

    def close(self):
        pass


class TestPCA9685(unittest.TestCase):
    def dry(self):
        return PCA9685(dry_run=True, say=quiet)

    def test_register_writes(self):
        pca = self.dry()
        pca.bus, pca.dry_run = FakeBus(), False  # send to the pretend bus instead
        pca.set_frequency(50)
        self.assertIn((PRE_SCALE, 121), pca.bus.writes)
        pca.set_pulse_us(3, 1500)  # 1500 us of a 19988 us period = 307 counts = 0x133
        self.assertEqual(pca.bus.writes[-1], (LED0_ON_L + 4 * 3, [0, 0, 0x33, 0x01]))
        pca.all_off()
        self.assertEqual(pca.bus.writes[-1], (ALL_LED_OFF_H, FULL_OFF))

    def test_pulses_are_clamped(self):
        pca = self.dry()
        self.assertEqual(pca.set_pulse_us(0, MAX_US + 500), MAX_US)
        self.assertEqual(pca.set_pulse_us(0, MIN_US - 100), MIN_US)
        self.assertEqual(pca.set_pulse_us(0, 1234.4), 1234)
        with self.assertRaises(ValueError):
            pca.set_pulse_us(16, 1500)

    def test_dry_run_without_smbus2(self):
        with mock.patch.dict(sys.modules, {"smbus2": None}):  # "import smbus2" fails
            self.assertTrue(PCA9685(say=quiet).dry_run)

    def test_dry_run_without_dev_i2c(self):
        smbus2 = types.SimpleNamespace(SMBus=FakeBus)
        with mock.patch.dict(sys.modules, {"smbus2": smbus2}), \
                mock.patch("os.path.exists", return_value=False):
            self.assertTrue(PCA9685(say=quiet).dry_run)

    def test_no_board_on_a_pi_raises(self):
        smbus2 = types.SimpleNamespace(SMBus=lambda bus: FakeBus(bus, answers=False))
        with mock.patch.dict(sys.modules, {"smbus2": smbus2}), \
                mock.patch("os.path.exists", return_value=True):
            with self.assertRaisesRegex(RuntimeError, r"^PCA9685 not found at 0x40: "
                                                      r"check SDA/SCL/VCC/GND$"):
                PCA9685(say=quiet)
            self.assertTrue(PCA9685(dry_run=True, say=quiet).dry_run)  # unless asked for

    def test_board_found(self):
        smbus2 = types.SimpleNamespace(SMBus=FakeBus)
        with mock.patch.dict(sys.modules, {"smbus2": smbus2}), \
                mock.patch("os.path.exists", return_value=True):
            pca = PCA9685(say=quiet)
        self.assertFalse(pca.dry_run)
        self.assertIn((PRE_SCALE, 121), pca.bus.writes)


class TestServoHand(unittest.TestCase):
    def make(self, stagger_ms=0, cal=CAL):
        self.rec = Recorder()
        return ServoHand(cal, stagger_ms=stagger_ms, say=quiet, driver=self.rec)

    def test_fractions_to_pulses(self):
        hand = self.make()
        for fraction, us in ((0, 1000), (1, 2000), (0.5, 1500), (1.5, 2000), (-1, 1000)):
            hand.set_finger("index", fraction)
            self.assertEqual(self.rec.last(1), us)

    def test_a_servo_mounted_the_other_way_round(self):
        hand = self.make(cal={**CAL, "ring": {"channel": 3, "open_us": 2000, "closed_us": 1000}})
        hand.set_finger("ring", 0.25)
        self.assertEqual(self.rec.last(3), 1750)

    def test_a_pose_in_pulses(self):
        hand = self.make()
        hand.pose("scissors")
        sent = {ch: us for _, ch, us in self.rec.writes}
        self.assertEqual(sent, {0: 2000, 1: 1000, 2: 1000, 3: 2000, 4: 2000, WRIST: 2000})

    def test_each_pose_moves_the_wrist_with_the_fingers(self):
        self.assertEqual(set(EXPECTED_WRIST), set(POSES))  # a new pose needs its wrist above
        # The wrist's own calibration, different from the fingers', must be the one used.
        cal = {**CAL, "wrist": {"channel": WRIST, "open_us": 1200, "closed_us": 1800}}
        for name in POSES:
            with self.subTest(pose=name):
                hand = self.make(cal=cal)
                with mock.patch.object(hand, "move", wraps=hand.move) as move:
                    hand.pose(name)
                move.assert_called_once()  # one command: the wrist and the fingers together
                self.assertEqual(set(move.call_args.args[0]), {"wrist", *FINGERS})
                sent = {ch: us for _, ch, us in self.rec.writes}
                expected = {CAL[f]["channel"]: pulse(POSES[name][f]) for f in FINGERS}
                expected[WRIST] = cal["wrist"][EXPECTED_WRIST[name]]
                self.assertEqual(sent, expected)  # and nothing else (not the elbow)

    def test_bad_names_move_nothing(self):
        hand = self.make()
        for bad in (lambda: hand.pose("lizard"), lambda: hand.set_finger("elbow", 0),
                    lambda: hand.set_servo("knee", 0), lambda: hand.move({"index": 1, "x": 0})):
            with self.assertRaises(ValueError):
                bad()
        self.assertEqual(self.rec.writes, [])
        hand.set_servo("elbow", 1)  # the wrist and the elbow: a position, nothing more
        self.assertEqual(self.rec.last(ELBOW), 2000)

    def test_relax_cuts_the_pwm(self):
        hand = self.make()
        hand.pose("rock")
        hand.relax()
        self.assertEqual(self.rec.writes[-1][1:], (None, None))

    def test_stagger_returns_at_once_and_spaces_the_servos(self):
        hand = self.make(stagger_ms=20)
        start = time.perf_counter()
        hand.pose("rock")
        self.assertLess(time.perf_counter() - start, 0.005)
        time.sleep(0.2)
        times = [t for t, _, _ in self.rec.writes]
        self.assertEqual(len(times), len(FINGERS) + 1)  # and the wrist
        for a, b in zip(times, times[1:]):
            self.assertGreater(b - a, 0.015)

    def test_a_newer_command_cancels_the_rest_of_a_staggered_one(self):
        hand = self.make(stagger_ms=30)
        hand.pose("rock")
        hand.pose("paper")
        time.sleep(0.3)
        for ch in range(len(FINGERS)):
            self.assertEqual(self.rec.last(ch), 1000)  # every finger ends open
        rock = [us for _, _, us in self.rec.writes].count(2000)
        self.assertLessEqual(rock, 1)  # at most the first servo of rock went out

    def test_after_is_dropped_by_a_newer_command(self):
        hand = self.make()
        hand.set_servo("elbow", 1)
        hand.after(0.05, {"elbow": 0})
        hand.set_finger("index", 1)  # a newer command
        time.sleep(0.15)
        self.assertEqual(self.rec.last(ELBOW), 2000)


class Servos:
    """Stands in for ServoHand in the RealHand tests, with no timers: records each
    command, and holds an after() until fire(), dropping it if a newer command came
    in first ("the last command wins")."""

    stagger_ms = 0

    def __init__(self):
        self.commands, self._pending, self._count = [], [], 0

    def move(self, targets, label=None):
        self._count += 1
        self.commands.append(("move", dict(targets)))

    def after(self, delay_s, targets, label=None):
        self._pending.append((self._count, delay_s, dict(targets)))

    def fire(self):
        """Run the after()s whose command is still the newest. Returns their delays."""
        delays = [delay_s for count, delay_s, _ in self._pending if count == self._count]
        self.commands += [("after", targets) for count, _, targets in self._pending
                          if count == self._count]
        self._pending = []
        return delays

    def relax(self):
        self._count += 1
        self.commands.append(("relax", {}))

    def elbow(self, since=0):
        """The elbow positions sent, from command number since on."""
        return [t["elbow"] for _, t in self.commands[since:] if "elbow" in t]


class TestRealHandElbow(unittest.TestCase):
    """Short pumps between PUMP_TOP and PUMP_BOTTOM, the shoot stroke to the shoot end,
    the fingers and wrist in one update. No timers: Servos holds the up-strokes."""

    def setUp(self):
        self.servos = Servos()
        self.lines = []
        self.hand = RealHand(self.servos, settle_s=0, say=self.lines.append)
        self.hand.start()
        self.started = len(self.servos.commands)  # after start()'s REST

    def test_pump_limits_are_inside_the_range(self):
        # from the raised end towards the shoot end (closed_us); neither limit is an end
        self.assertEqual((ELBOW_RAISED, ELBOW_SHOOT_END), (0.0, 1.0))
        self.assertTrue(ELBOW_RAISED < PUMP_TOP < PUMP_BOTTOM < ELBOW_SHOOT_END)

    def test_ready_pose_rests_the_elbow_at_the_top(self):
        self.hand.ready_pose()
        self.assertEqual(self.servos.elbow(self.started), [PUMP_TOP])

    def test_pumps_stay_between_top_and_bottom(self):
        self.hand.ready_pose()
        for down_s in (None, 0.1, 0.25):
            with self.subTest(down_s=down_s):
                self.hand.pump(down_s=down_s)
                self.assertEqual(self.servos.fire(), [PUMP_DOWN_S if down_s is None else down_s])
        self.assertEqual(self.servos.elbow(self.started),
                         [PUMP_TOP] + [PUMP_BOTTOM, PUMP_TOP] * 3)

    def test_shoot_is_the_full_stroke_and_drops_a_pending_up_stroke(self):
        self.hand.ready_pose()
        self.hand.pump()
        self.hand.shoot()
        self.assertEqual(self.servos.fire(), [])  # the up-stroke never comes
        self.assertEqual(self.servos.commands[-1], ("move", {"elbow": ELBOW_SHOOT_END}))

    def test_fingers_and_wrist_move_in_one_update(self):
        for g in GESTURES:
            with self.subTest(gesture=g):
                before = len(self.servos.commands)
                self.hand.throw(g)
                (kind, targets), = self.servos.commands[before:]  # exactly one command
                self.assertEqual(kind, "move")
                self.assertEqual(set(targets), set(SERVOS) - {"elbow"})  # the elbow stays
                self.assertEqual(self.servos.fire(), [])  # nothing later
                self.assertEqual(targets["wrist"], WRIST_POSES[g])  # paper: the wrist turns too

    def test_safe_stop_drops_a_pending_up_stroke(self):
        self.hand.pump()
        self.hand.safe_stop()
        self.assertEqual(self.servos.fire(), [])
        self.assertEqual(self.servos.commands[-1][0], "relax")

    def test_move_times(self):
        for g in GESTURES:
            self.assertEqual(self.hand.estimated_move_time_s(g), MOVE_TIME_S[g])  # the fingers
        self.assertEqual(self.hand.estimated_shoot_time_s(), ELBOW_SWING_S)

    def test_start_says_the_elbow_settings(self):
        self.assertEqual(self.lines[0], f"elbow: pumps {PUMP_TOP:g} to {PUMP_BOTTOM:g}, shoot "
                                        f"stroke to {ELBOW_SHOOT_END:g} in ELBOW_SWING_S "
                                        f"{ELBOW_SWING_S:g} s (still to be measured on the arm)")


class TestRealHandElbowPulses(unittest.TestCase):
    """On the pretend driver: the shoot stroke ends at the elbow's closed_us, REST at
    its open_us, and the pumps stay near the open (raised) end."""

    def test_the_ends_in_microseconds(self):
        rec = Recorder()
        hand = RealHand(ServoHand(CAL, say=quiet, driver=rec), settle_s=0, say=quiet)
        e = CAL["elbow"]
        hand.start()
        self.assertEqual(rec.last(ELBOW), e["open_us"])  # REST: the raised end
        hand.ready_pose()
        hand.pump()
        hand.shoot()
        pulses = [us for _, ch, us in rec.writes if ch == ELBOW][1:]
        span = e["closed_us"] - e["open_us"]
        self.assertEqual(pulses, [e["open_us"] + PUMP_TOP * span,       # READY
                                  e["open_us"] + PUMP_BOTTOM * span,    # the pump's dip
                                  e["closed_us"]])                      # the shoot end
        hand.safe_stop()


class TestRealHandWrist(unittest.TestCase):
    """The game's commands move the wrist with the fingers (a throw: the fingers and wrist
    only, in one command; the elbow is shoot()'s)."""

    def setUp(self):
        self.rec = Recorder()
        self.servos = ServoHand(CAL, say=quiet, driver=self.rec)
        self.hand = RealHand(self.servos, settle_s=0.01, say=quiet)
        self.hand.start()

    def tearDown(self):
        self.hand.safe_stop()

    def one_command(self, command, *args):
        """The targets of the single ServoHand command that command(*args) sends."""
        with mock.patch.object(self.servos, "move", wraps=self.servos.move) as move:
            command(*args)
        move.assert_called_once()
        return move.call_args.args[0]

    def test_each_throw_moves_the_wrist(self):
        for gesture in GESTURES:
            with self.subTest(gesture=gesture):
                self.assertEqual(set(self.one_command(self.hand.throw, gesture)),
                                 set(SERVOS) - {"elbow"})
                self.assertEqual(self.rec.last(WRIST), CAL["wrist"][EXPECTED_WRIST[gesture]])

    def test_ready_and_reset_close_the_wrist(self):
        for command in (self.hand.ready_pose, self.hand.reset):
            with self.subTest(command=command.__name__):
                self.hand.throw("paper")  # wrist open
                self.assertEqual(set(self.one_command(command)), set(SERVOS))
                self.assertEqual(self.rec.last(WRIST), CAL["wrist"]["closed_us"])


class TestRealHandOnRecorder(HandContract, unittest.TestCase):
    """The Hand contract, on RealHand with a pretend driver (every run, no hardware)."""

    def make_hand(self):
        return RealHand(ServoHand(CAL, say=quiet, driver=Recorder()), settle_s=0.02, say=quiet)


if __name__ == "__main__":
    unittest.main()
