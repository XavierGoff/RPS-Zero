"""The glove: the ADS1115 driver on a pretend bus, the flex logic, the fake glove
and the sampler thread. No hardware needed. The thread tests run in real time (<1 s).

Run from pi/:  python -m unittest tests.test_glove -v
"""

import json
import random
import sys
import tempfile
import threading
import time
import types
import unittest
from unittest import mock

from config import CONFIG, Config
from glove.ads1115 import ADS1115, CONFIG_REG, CONVERSION_REG, config_word
from glove.fake_glove import FIST_V, OPEN_V, FakeGlove
from glove.flex import (FINGERS, Finger, Glove, fault_in, load_calibration, make_calibration,
                        measure, save_calibration, scores_of)

MS = 1_000_000  # ns


def quiet(message):
    pass


def volts_for(bend, open_v=OPEN_V, fist_v=FIST_V):
    return open_v + bend * (fist_v - open_v)


FALLING = make_calibration("p01", {f: OPEN_V for f in FINGERS}, {f: FIST_V for f in FINGERS})
RISING = make_calibration("p02", {f: FIST_V for f in FINGERS}, {f: OPEN_V for f in FINGERS})


def classify(index_bend, ring_bend, cal=FALLING):
    """One sample on a fresh Glove, from bends."""
    return Glove(None, cal).update({"index": volts_for(index_bend), "ring": volts_for(ring_bend)}, 0)


class Ticks:
    """A pretend time.monotonic_ns() that only moves when told to."""

    def __init__(self):
        self.t = 0

    def __call__(self):
        return self.t


# --- The driver ----------------------------------------------------------------------

class FakeBus:
    """Stands in for smbus2.SMBus with an ADS1115 on it. counts: the result each input
    gives. answers=False: no chip. done=False: a conversion that never finishes."""

    def __init__(self, bus=1, answers=True, counts=None, done=True):
        self.answers, self.done = answers, done
        self.counts = counts or {}
        self.writes = []
        self.channel = None

    def read_i2c_block_data(self, address, register, length):
        if not self.answers:
            raise OSError(121, "Remote I/O error")
        if register == CONFIG_REG:
            return [0x80 if self.done else 0x00, 0x00]  # bit 15: 1 = done
        count = self.counts.get(self.channel, 0) & 0xFFFF
        return [count >> 8, count & 0xFF]

    def write_i2c_block_data(self, address, register, data):
        self.writes.append((register, list(data)))
        self.channel = (data[0] >> 4) & 0b11  # mux bits 14-12: 100 = A0 .. 111 = A3

    def close(self):
        pass


def on_a_pi(bus_factory, exists=True):
    """Pretend smbus2 is installed and /dev/i2c-N exists (or not)."""
    smbus2 = types.SimpleNamespace(SMBus=bus_factory)
    return (mock.patch.dict(sys.modules, {"smbus2": smbus2}),
            mock.patch("os.path.exists", return_value=exists))


class TestADS1115(unittest.TestCase):
    def adc(self, bus):
        adc = ADS1115(dry_run=True, say=quiet)
        adc.bus = bus  # read from the pretend bus instead
        return adc

    def test_config_words(self):
        # start | A0 vs GND | +-4.096 V | single-shot | 860 SPS | comparator off
        self.assertEqual(config_word(0), 0xC3E3)
        self.assertEqual(config_word(1), 0xD3E3)

    def test_read_volts(self):
        bus = FakeBus(counts={0: 17200, 1: 8800, 2: -800})
        adc = self.adc(bus)
        self.assertAlmostEqual(adc.read_volts(0), 2.150)  # 17200 counts * 125 uV
        self.assertEqual(bus.writes[-1], (CONFIG_REG, [0xC3, 0xE3]))
        self.assertAlmostEqual(adc.read_volts(1), 1.100)
        self.assertEqual(bus.writes[-1], (CONFIG_REG, [0xD3, 0xE3]))
        self.assertAlmostEqual(adc.read_volts(2), -0.100)  # a negative count
        with self.assertRaises(ValueError):
            adc.read_volts(4)

    def test_a_conversion_that_never_finishes_times_out(self):
        with self.assertRaises(TimeoutError):  # an OSError, like any I2C error
            self.adc(FakeBus(done=False)).read_volts(0)

    def test_dry_run_without_smbus2(self):
        with mock.patch.dict(sys.modules, {"smbus2": None}):  # "import smbus2" fails
            adc = ADS1115(say=quiet)
        self.assertTrue(adc.dry_run)
        with self.assertRaises(RuntimeError):
            adc.read_volts(0)  # nothing to read

    def test_dry_run_without_dev_i2c(self):
        modules, exists = on_a_pi(FakeBus, exists=False)
        with modules, exists as patched:
            self.assertTrue(ADS1115(bus=3, say=quiet).dry_run)
        patched.assert_called_with("/dev/i2c-3")  # the bus number is used

    def test_no_chip_on_a_pi_raises(self):
        modules, exists = on_a_pi(lambda bus: FakeBus(bus, answers=False))
        with modules, exists:
            with self.assertRaisesRegex(RuntimeError, r"^ADS1115 not found at 0x48 on bus 3: "
                                                      r"check SDA/SCL/VDD/GND/ADDR$"):
                ADS1115(bus=3, say=quiet)
            self.assertTrue(ADS1115(bus=3, dry_run=True, say=quiet).dry_run)  # unless asked for

    def test_chip_found(self):
        opened = []
        modules, exists = on_a_pi(lambda bus: opened.append(bus) or FakeBus(bus, counts={0: 8800}))
        with modules, exists:
            adc = ADS1115(bus=4, say=quiet)
        self.assertFalse(adc.dry_run)
        self.assertEqual(opened, [4])
        self.assertAlmostEqual(adc.read_volts(0), 1.100)


# --- The logic --------------------------------------------------------------------------

class TestClassification(unittest.TestCase):
    def test_truth_table(self):
        for index, ring, shape in ((0.0, 0.0, "paper"), (0.0, 1.0, "scissors"),
                                   (1.0, 1.0, "rock"), (1.0, 0.0, "unknown")):
            with self.subTest(index=index, ring=ring):
                self.assertEqual(classify(index, ring).shape, shape)

    def test_hysteresis(self):
        finger = Finger()
        self.assertEqual(finger.update(0.1), "straight")
        for bend in (0.55, 0.45, 0.59, 0.6):  # not past 0.6: stays straight
            self.assertEqual(finger.update(bend), "straight")
        self.assertEqual(finger.update(0.61), "bent")
        for bend in (0.45, 0.41, 0.55, 0.4):  # not below 0.4: stays bent
            self.assertEqual(finger.update(bend), "bent")
        self.assertEqual(finger.update(0.39), "straight")

    def test_no_flicker_around_the_threshold(self):
        rng = random.Random(0)
        for start in (0.1, 0.9):  # from straight, and from bent
            glove = Glove(None, FALLING)
            glove.update({"index": volts_for(start), "ring": volts_for(0.0)}, 0)
            shapes = set()
            for i in range(1, 2000):  # index wobbling 0.42-0.58, around the 0.5 midpoint
                bend = 0.5 + rng.uniform(-0.08, 0.08)
                r = glove.update({"index": volts_for(bend), "ring": volts_for(0.0)}, i * 3 * MS)
                shapes.add(r.shape)
            self.assertEqual(shapes, {"paper" if start < 0.5 else "unknown"})
            self.assertEqual(r.shape_since_ns, 0)  # it never changed

    def test_first_reading_is_judged_against_the_midpoint(self):
        self.assertEqual(Finger().update(0.49), "straight")
        self.assertEqual(Finger().update(0.51), "bent")

    def test_confidence(self):
        self.assertAlmostEqual(classify(0.0, 1.0).confidence, 1.0)  # both fully clear
        self.assertAlmostEqual(classify(0.5, 1.0).confidence, 0.0)  # index right at the middle
        self.assertAlmostEqual(classify(0.9, 0.8).confidence, 0.6)  # the less clear finger counts

    def test_scores(self):
        for index in (0.0, 0.1, 0.3, 0.5, 0.7, 1.0):
            for ring in (0.0, 0.2, 0.5, 0.9, 1.0):
                self.assertAlmostEqual(sum(scores_of(index, ring).values()), 1.0)
        self.assertAlmostEqual(classify(1.0, 1.0).scores["rock"], 1.0)
        self.assertAlmostEqual(classify(0.0, 0.0).scores["paper"], 1.0)
        self.assertAlmostEqual(classify(0.0, 1.0).scores["scissors"], 1.0)
        for score in classify(1.0, 0.0).scores.values():  # a clear "unknown": no information
            self.assertAlmostEqual(score, 1 / 3)
        mostly_rock = classify(0.9, 0.8).scores
        self.assertEqual(max(mostly_rock, key=mostly_rock.get), "rock")

    def test_config_checks_the_thresholds(self):
        with self.assertRaises(ValueError):
            Config(glove_straight_below=0.7, glove_bent_above=0.6)
        with self.assertRaises(ValueError):
            Config(glove_fault_low_v=3.2)


class TestCalibration(unittest.TestCase):
    def test_voltage_falling_as_the_finger_bends(self):
        self.assertAlmostEqual(FALLING.bend("index", OPEN_V), 0.0)
        self.assertAlmostEqual(FALLING.bend("index", FIST_V), 1.0)
        self.assertAlmostEqual(FALLING.bend("index", (OPEN_V + FIST_V) / 2), 0.5)

    def test_voltage_rising_as_the_finger_bends(self):
        self.assertAlmostEqual(RISING.bend("ring", FIST_V), 0.0)  # its open hand
        self.assertAlmostEqual(RISING.bend("ring", OPEN_V), 1.0)  # its fist
        self.assertAlmostEqual(RISING.bend("ring", (OPEN_V + FIST_V) / 2), 0.5)
        r = Glove(None, RISING).update({"index": FIST_V, "ring": OPEN_V}, 0)
        self.assertEqual(r.shape, "scissors")

    def test_bend_is_clamped(self):
        self.assertEqual(FALLING.bend("index", 2.5), 0.0)  # straighter than the open hand
        self.assertEqual(FALLING.bend("index", 0.8), 1.0)  # tighter than the fist
        self.assertEqual(RISING.bend("ring", 0.8), 0.0)
        self.assertEqual(RISING.bend("ring", 2.5), 1.0)

    def test_a_finger_that_barely_moved_is_refused(self):
        with self.assertRaisesRegex(ValueError, "^ring: .* only 100 mV apart"):
            make_calibration("p01", {"index": 2.15, "ring": 2.15}, {"index": 1.10, "ring": 2.05})

    def test_save_and_load(self):
        with tempfile.TemporaryDirectory() as folder:
            path = save_calibration(FALLING, folder)
            self.assertEqual(path.name, "p01.json")
            data = json.loads(path.read_text())
            self.assertEqual((data["index"]["channel"], data["ring"]["channel"]), (0, 1))
            self.assertEqual(load_calibration("p01", folder), FALLING)
            with self.assertRaisesRegex(FileNotFoundError, "calibrate --pid p09"):
                load_calibration("p09", folder)
            for bad in ("../p01", "P01", "p01.json", "", None):
                with self.assertRaises(ValueError):
                    load_calibration(bad, folder)

    def test_measure_takes_the_median(self):
        clock = Ticks()
        fake = FakeGlove(seed=1, conversion_s=0, now_ns=clock)
        fake.hold("rock")

        def tick():  # every call moves the pretend clock on by 1 ms
            clock.t += MS
            return clock.t

        clock.t += 300 * MS  # the fist is formed
        medians, spreads = measure(fake, 2.0, now_ns=tick)
        for finger in FINGERS:
            self.assertAlmostEqual(medians[finger], FIST_V, delta=0.16)  # bent 0.85-1.0
            self.assertLess(spreads[finger], 0.03)  # just the noise

    def test_measure_refuses_a_fault(self):
        fake = FakeGlove(seed=1, conversion_s=0, fault=("index", "no_resistor"))
        with self.assertRaisesRegex(ValueError, "^index: .*resistor missing"):
            measure(fake, 0.01)


class TestFaults(unittest.TestCase):
    def test_thresholds(self):
        self.assertIn("disconnected", fault_in(0.29))
        self.assertIn("resistor missing", fault_in(3.11))
        self.assertEqual(fault_in(0.31), "")
        self.assertEqual(fault_in(3.09), "")

    def test_a_faulty_finger_is_never_classified(self):
        glove = Glove(None, FALLING)
        for ring_v, why in ((0.02, "disconnected"), (3.28, "resistor missing")):
            r = glove.update({"index": volts_for(0.0), "ring": ring_v}, 0)
            self.assertIn(why, r.faults["ring"])
            self.assertEqual(r.faults["index"], "")
            self.assertEqual((r.shape, r.confidence, r.decided), ("fault", 0.0, False))
            self.assertEqual(r.scores, {"rock": 1 / 3, "paper": 1 / 3, "scissors": 1 / 3})
            self.assertEqual((r.bends["ring"], r.fingers["ring"]), (None, None))
            self.assertEqual((r.bends["index"], r.fingers["index"]), (0.0, "straight"))
        r = glove.update({"index": volts_for(0.0), "ring": volts_for(1.0)}, 0)
        self.assertEqual(r.shape, "scissors")  # works again once the fault is gone

    def test_an_i2c_error_is_a_fault_on_both_fingers(self):
        class BrokenBus:
            def read_volts(self, channel):
                raise OSError(121, "Remote I/O error")

        r = Glove(BrokenBus(), FALLING).step()
        self.assertEqual(r.shape, "fault")
        for finger in FINGERS:
            self.assertIn("i2c error", r.faults[finger])

    def test_the_fake_glove_fault_comes_and_goes(self):
        clock = Ticks()
        fake = FakeGlove(seed=1, conversion_s=0, now_ns=clock, fault=("ring", "disconnected"),
                         fault_every_s=6, fault_for_s=2)
        faulty = []
        for clock.t in range(0, 12_000 * MS, 500 * MS):
            faulty.append(fault_in(fake.read_volts(1)) != "")
        self.assertFalse(fake.read_volts(0) < 0.3)  # the index still works
        # faulty from 2 s to 4 s in every 6 s
        self.assertEqual(faulty, [t % 6 in (2, 2.5, 3, 3.5) for t in [i / 2 for i in range(24)]])


# --- Hold time and timestamps, on the fake glove ------------------------------------------------

class TestHoldTime(unittest.TestCase):
    STEP_NS = 3 * MS  # one sample every 3 ms, ~330 Hz, like the dry run
    MIN_CONF = CONFIG.glove_min_conf

    def run_fake(self, seconds, seed=7, lag_ms=None):
        """Sample a FakeGlove every STEP_NS for `seconds`. Returns (fake, readings)."""
        clock = Ticks()
        fake = FakeGlove(seed=seed, conversion_s=0, lag_ms=lag_ms, now_ns=clock)
        cal = make_calibration("p01", {f: OPEN_V for f in FINGERS}, {f: FIST_V for f in FINGERS})
        glove = Glove(fake, cal, now_ns=clock)
        readings = []
        while clock.t < seconds * 1e9:
            clock.t += self.STEP_NS
            readings.append(glove.step())
        return fake, readings

    @staticmethod
    def move_at(fake, t_ns):
        """The scripted move going on at t_ns."""
        return next(m for m in reversed(fake.moves) if m.start_ns <= t_ns)

    @staticmethod
    def finished_moves(fake, readings):
        """The scripted throws after the first that were fully formed and held in the run."""
        return [m for m in fake.moves[1:] if m.start_ns + m.ramp_ns + 300 * MS < readings[-1].t_ns]

    def check_decided_on_time(self, readings, move):
        """`move` is decided at the first sample after it has held, with confidence
        >= glove_min_conf, for its hold time. Returns the first sample showing it."""
        first = next(r for r in readings if r.t_ns >= move.start_ns and r.shape == move.shape)
        self.assertEqual(first.shape_since_ns, first.t_ns)
        confident = next(r for r in readings
                         if r.t_ns >= first.t_ns and r.confidence >= self.MIN_CONF)
        decided = next(r for r in readings if r.t_ns >= first.t_ns and r.decided)
        self.assertEqual(decided.shape_since_ns, first.t_ns)     # the shape never flickered
        self.assertEqual(decided.held_since_ns, confident.t_ns)  # held from confidence >= min
        hold_ns = (100 if move.shape == "rock" else 25) * MS
        self.assertGreaterEqual(decided.decided_ns - confident.t_ns, hold_ns)
        self.assertLess(decided.decided_ns - confident.t_ns, hold_ns + self.STEP_NS)
        self.assertEqual(decided.decided_ns, decided.t_ns)
        return first

    def test_decided_goes_back_when_confidence_drops(self):
        glove = Glove(None, FALLING)

        def at(ms, index_bend):  # paper, with the index at this bend
            return glove.update({"index": volts_for(index_bend), "ring": volts_for(0.0)}, ms * MS)

        at(0, 0.0)
        self.assertTrue(at(25, 0.0).decided)  # paper, held 25 ms
        r = at(28, 0.45)  # the index near the middle: still paper, but confidence 0.1
        self.assertEqual((r.shape, r.decided, r.held_since_ns), ("paper", False, None))
        self.assertEqual(r.shape_since_ns, 0)  # still the first sample of paper
        self.assertFalse(at(31, 0.0).decided)  # held again from 31 ms...
        r = at(56, 0.0)
        self.assertTrue(r.decided)  # ...and decided 25 ms later
        self.assertEqual((r.shape_since_ns, r.held_since_ns, r.decided_ns), (0, 31 * MS, 56 * MS))

    def test_decided_after_the_hold_time(self):
        fake, readings = self.run_fake(6)
        moves = self.finished_moves(fake, readings)
        for move in moves:
            first = self.check_decided_on_time(readings, move)
            # the first sample showing the new shape comes while the fingers are moving
            self.assertLessEqual(first.t_ns, move.start_ns + move.ramp_ns)
        self.assertGreaterEqual(len(moves), 4)

    def test_a_clean_scissors_is_decided_on_time(self):
        # rock -> scissors only straightens the index, so nothing passes on the way
        checked = 0
        for seed in range(10):
            fake, readings = self.run_fake(3.5, seed=seed)
            for move in self.finished_moves(fake, readings):
                if move.shape == "scissors":
                    self.check_decided_on_time(readings, move)
                    checked += 1
        self.assertGreaterEqual(checked, 8)

    def scissors_on_the_way_to_rock(self, ring_lead_ms):
        """Paper -> rock with the ring leading the index by ring_lead_ms, over 20
        seeds (ramps of 100-200 ms): the samples that showed scissors on the way."""
        passing = []
        for seed in range(20):
            fake, readings = self.run_fake(2.6, seed=seed, lag_ms={"index": ring_lead_ms})
            passing += [r for r in readings
                        if r.shape == "scissors" and self.move_at(fake, r.t_ns).shape == "rock"]
        return passing

    def test_ring_leading_by_40_ms_never_decides_scissors(self):
        passing = self.scissors_on_the_way_to_rock(40)
        self.assertTrue(passing)  # scissors does show on the way
        self.assertFalse(any(r.decided for r in passing))

    @unittest.expectedFailure
    def test_ring_leading_by_80_ms_never_decides_scissors(self):
        """KNOWN GAP, not fixed by glove_min_conf: with the ring 80 ms ahead, it has
        finished bending before the index has moved much, so the glove sees a clear,
        confident scissors (both fingers far from the middle) for up to ~54 ms,
        longer than glove_hold_ms. Remove expectedFailure once this is fixed."""
        passing = self.scissors_on_the_way_to_rock(80)
        self.assertTrue(passing)
        self.assertFalse(any(r.decided for r in passing))

    def test_mid_transition_low_confidence_is_never_decided(self):
        fake, readings = self.run_fake(6)
        low = [r for r in readings if r.confidence < self.MIN_CONF]
        # e.g. "paper conf 0.01": on the way to rock, both fingers passing the
        # middle, still paper by hysteresis (it was decided paper just before)
        self.assertTrue(any(r.shape == "paper" and r.confidence < 0.05 for r in low))
        self.assertFalse(any(r.decided for r in low))

    def test_a_passing_shape_is_never_decided(self):
        # Paper -> rock bends both fingers, so one crosses its threshold a few ms
        # before the other: "unknown" or "scissors" shows for a moment. Only the
        # throw being formed, or the one before it (its fingers have only just
        # started moving), may ever be decided.
        fake, readings = self.run_fake(6)
        passing = set()
        for r in readings:
            i = max(i for i, m in enumerate(fake.moves) if m.start_ns <= r.t_ns)
            scripted = {fake.moves[i].shape, fake.moves[max(0, i - 1)].shape}
            if r.shape not in scripted:
                passing.add(r.shape)
                self.assertFalse(r.decided)
        self.assertTrue(passing)  # (the script does show some)

    def test_rate(self):
        _, readings = self.run_fake(2)
        self.assertAlmostEqual(readings[-1].rate_hz, 1000 / 3, delta=1)


# --- The background thread ----------------------------------------------------------------

class TestThread(unittest.TestCase):
    def test_latest_never_waits_for_the_adc(self):
        class StuckADC:
            """Answers the first sample, then hangs like a stuck I2C bus."""
            def __init__(self):
                self.reads = 0
                self.stuck = threading.Event()
                self.release = threading.Event()

            def read_volts(self, channel):
                self.reads += 1
                if self.reads > 2:
                    self.stuck.set()
                    self.release.wait(5)
                return OPEN_V

        adc = StuckADC()
        glove = Glove(adc, FALLING)
        self.assertIsNone(glove.latest())  # nothing yet, and no waiting either
        glove.start()
        try:
            self.assertTrue(adc.stuck.wait(1))
            worst = 0
            for _ in range(200):
                start = time.perf_counter()
                r = glove.latest()
                worst = max(worst, time.perf_counter() - start)
            self.assertEqual(r.shape, "paper")  # the last finished sample
            self.assertLess(worst, 0.005)
        finally:
            adc.release.set()
            glove.stop()

    def test_the_thread_samples_the_fake_glove(self):
        samples = []
        glove = Glove(FakeGlove(seed=1), FALLING, on_sample=samples.append)
        glove.start()
        time.sleep(0.3)
        glove.stop()
        self.assertFalse(glove._thread.is_alive())
        r = glove.latest()
        self.assertEqual(r.shape, "paper")  # the script starts with paper
        self.assertGreater(r.rate_hz, 50)   # ~330 Hz on a laptop; it only has to be running
        self.assertIs(samples[-1], r)       # on_sample got every reading, the latest last


if __name__ == "__main__":
    unittest.main()
