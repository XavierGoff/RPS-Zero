"""The MPU-6500 driver on a pretend bus: start-up order, WHO_AM_I, decoding and
a missing chip. No hardware needed.

Run from pi/:  python -m unittest tests.test_mpu6500 -v
"""

import sys
import types
import unittest
from unittest import mock

from glove.mpu6500 import MPU6500


def quiet(message):
    pass


def be16(n):
    """n as two bytes, high byte first, two's complement (as the chip sends it)."""
    return [(n >> 8) & 0xFF, n & 0xFF]


class FakeBus:
    """Stands in for smbus2.SMBus with an MPU-6500 on it. Every call goes in `calls`.
    who_am_i: the chip's ID. answers=False: no chip. data: what a burst read returns."""

    def __init__(self, calls, who_am_i=0x70, answers=True, data=None):
        self.calls, self.who_am_i, self.answers = calls, who_am_i, answers
        self.data = data or [0] * 14

    def write_byte_data(self, address, register, value):
        if not self.answers:
            raise OSError(121, "Remote I/O error")
        self.calls.append(("write", address, register, value))

    def read_byte_data(self, address, register):
        self.calls.append(("read", address, register))
        return self.who_am_i if register == 0x75 else 0

    def read_i2c_block_data(self, address, register, length):
        self.calls.append(("burst", address, register, length))
        return list(self.data)

    def close(self):
        pass


def open_chip(**bus_options):
    """MPU6500(bus=1) on a pretend Pi. Returns (imu, calls); the 100 ms wait is a call too."""
    calls = []
    smbus2 = types.SimpleNamespace(SMBus=lambda bus: FakeBus(calls, **bus_options))
    with mock.patch.dict(sys.modules, {"smbus2": smbus2}), \
            mock.patch("os.path.exists", return_value=True), \
            mock.patch("time.sleep", lambda s: calls.append(("sleep", s))):
        return MPU6500(bus=1, say=quiet), calls


class TestMPU6500(unittest.TestCase):
    def test_start_up_order(self):
        imu, calls = open_chip()
        self.assertFalse(imu.dry_run)
        self.assertEqual(calls, [
            ("write", 0x68, 0x6B, 0x01),  # PWR_MGMT_1: wake, PLL clock
            ("sleep", 0.1),
            ("read", 0x68, 0x75),         # WHO_AM_I
            ("write", 0x68, 0x1A, 0x03),  # CONFIG: gyro filter 41 Hz
            ("write", 0x68, 0x1D, 0x03),  # ACCEL_CONFIG2: accel filter 44.8 Hz
            ("write", 0x68, 0x19, 4),     # SMPLRT_DIV: 1 kHz / 5 = 200 Hz
            ("write", 0x68, 0x1C, 0x10),  # ACCEL_CONFIG: +-8 g
            ("write", 0x68, 0x1B, 0x18),  # GYRO_CONFIG: +-2000 deg/s
        ])
        imu.read()
        self.assertEqual(calls[-1], ("burst", 0x68, 0x3B, 14))  # one 14-byte read

    def test_who_am_i(self):
        for chip in (0x70, 0x71, 0x73):  # MPU-6500, MPU-9250, MPU-9255
            with self.subTest(accept=hex(chip)):
                self.assertFalse(open_chip(who_am_i=chip)[0].dry_run)
        for chip in (0x68, 0x00, 0xFF):  # MPU-6050, nothing, a floating bus
            with self.subTest(reject=hex(chip)):
                with self.assertRaisesRegex(RuntimeError, f"WHO_AM_I = 0x{chip:02X}, expected 0x70"):
                    open_chip(who_am_i=chip)

    def test_signed_big_endian_decoding(self):
        data = (be16(4096) + be16(-4096) + be16(-32768)   # accel x, y, z
                + be16(3339)                              # temperature
                + be16(32767) + be16(-1) + be16(164))     # gyro x, y, z
        self.assertEqual(data[2:6], [0xF0, 0x00, 0x80, 0x00])  # the top bit set: negative
        s = open_chip(data=data)[0].read()
        self.assertEqual(s.accel, (1.0, -1.0, -8.0))  # 4096 counts per g
        self.assertAlmostEqual(s.gyro[0], 32767 / 16.4)
        self.assertAlmostEqual(s.gyro[1], -1 / 16.4)  # FF FF is -1, not 65535
        self.assertAlmostEqual(s.gyro[2], 10.0)       # 16.4 counts per deg/s
        # The MPU-6500's formula, count / 333.87 + 21 = 31.0 C; the MPU-6050's
        # (count / 340 + 36.53) would give 46.3 C.
        self.assertAlmostEqual(s.temp_c, 31.0, places=2)
        self.assertIsInstance(s.t_ns, int)

    def test_missing_chip(self):
        with self.assertRaisesRegex(RuntimeError, r"^MPU-6500 not found at 0x68 on bus 1: "
                                                  r"check SDA/SCL/VCC/GND$"):
            open_chip(answers=False)


if __name__ == "__main__":
    unittest.main()
