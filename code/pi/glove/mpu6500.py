"""A minimal driver for the MPU-6500 IMU (accelerometer + gyro), over I2C with smbus2.

Only what the glove needs: wake the chip, set its ranges, filters and sample
rate once, then read accel, gyro and temperature. The MPU-9250 and MPU-9255
contain the same accel/gyro chip, so they work too. Register names, numbers,
filters, scale factors and the temperature formula were checked against the
MPU-9250 Register Map (RM-MPU-9250A-00 rev 1.6, "RM" below) and Product
Specification (PS-MPU-9250A-01 rev 1.0, "PS"), which describe that same chip.

How one reading works: the chip samples continuously, 200 times a second here,
and keeps the newest sample in 14 bytes starting at ACCEL_XOUT_H (0x3B): accel
x, y, z, temperature, gyro x, y, z, each a signed 16-bit number, high byte
first. One burst read of all 14 means all seven come from the same sample (the
chip doesn't update them during a read). Reading faster than 200 Hz just
returns the same sample again.

Dry run: when dry_run=True, or when this is not a Pi (smbus2 won't import, or
there is no /dev/i2c-<bus>), nothing is opened and read() raises: there is no
chip to read. The tools then use FakeMPU6500 (below) instead. On a Pi where
nothing answers at the address, it raises unless dry_run=True.

Try it:
    python tools/imu_live.py [--bus 1] [--dry-run]
"""

import math
import os
import random
import struct
import time
from dataclasses import dataclass

# --- Registers (register map, chapter 4) -----------------------------------------
SMPLRT_DIV = 0x19     # sample rate = internal rate / (1 + this)
CONFIG = 0x1A         # gyro (and temperature) low-pass filter
GYRO_CONFIG = 0x1B    # gyro range
ACCEL_CONFIG = 0x1C   # accel range
ACCEL_CONFIG2 = 0x1D  # accel low-pass filter (on the MPU-6050 CONFIG did both; here it's separate)
ACCEL_XOUT_H = 0x3B   # the first of the 14 data bytes
PWR_MGMT_1 = 0x6B     # sleep and clock source
WHO_AM_I = 0x75       # the chip's ID

# --- The values written to them ---------------------------------------------------
WAKE_PLL = 0x01         # PWR_MGMT_1: awake (SLEEP = 0), clocked by the gyro's PLL once it runs
GYRO_DLPF_41HZ = 0x03   # CONFIG: gyro filter 41 Hz (5.9 ms delay), internal rate 1 kHz (RM p. 13)
ACCEL_DLPF_44HZ = 0x03  # ACCEL_CONFIG2: accel filter 44.8 Hz (4.88 ms delay); reset 0x00 = 218 Hz (RM p. 15)
DIV_200HZ = 4           # SMPLRT_DIV: 1 kHz / (1 + 4) = 200 Hz
# The widest ranges: at +-4 g and +-500 deg/s, arm-pump logs clipped at -4 g and -500 deg/s.
ACCEL_8G = 0x10         # ACCEL_CONFIG bits 4-3 = 10: +-8 g
GYRO_2000DPS = 0x18     # GYRO_CONFIG bits 4-3 = 11: +-2000 deg/s (bits 1-0 = 00 keep the filter on)

SAMPLE_HZ = 200
ACCEL_LSB_PER_G = 4096.0         # counts per g at +-8 g (PS p. 9)
GYRO_LSB_PER_DPS = 16.4          # counts per deg/s at +-2000 deg/s (PS p. 8)
TEMP_LSB_PER_C = 333.87          # temperature in C = count / 333.87 + 21 (PS p. 12, RM p. 33),
TEMP_AT_ZERO_C = 21.0            # not the MPU-6050's count / 340 + 36.53
WAKE_S = 0.100                   # wait after waking it, before talking to it again

CHIP_IDS = {0x70: "MPU-6500", 0x71: "MPU-9250", 0x73: "MPU-9255"}  # WHO_AM_I values accepted


@dataclass(frozen=True)
class ImuSample:
    t_ns: int      # time.monotonic_ns() just after the read
    accel: tuple   # (x, y, z) in g
    gyro: tuple    # (x, y, z) in deg/s
    temp_c: float  # the chip's own temperature (a few degrees above the room's)


def decode(data, t_ns):
    """The 14 bytes read from ACCEL_XOUT_H, as an ImuSample.

    ">7h" = seven numbers, big-endian (high byte first), each a signed 16-bit
    "h" (two's complement: bytes FF FF are -1, not 65535).
    """
    ax, ay, az, temp, gx, gy, gz = struct.unpack(">7h", bytes(data))
    return ImuSample(t_ns,
                     (ax / ACCEL_LSB_PER_G, ay / ACCEL_LSB_PER_G, az / ACCEL_LSB_PER_G),
                     (gx / GYRO_LSB_PER_DPS, gy / GYRO_LSB_PER_DPS, gz / GYRO_LSB_PER_DPS),
                     temp / TEMP_LSB_PER_C + TEMP_AT_ZERO_C)


class MPU6500:
    """One MPU-6500. dry_run is True if there is no chip to read (see above)."""

    def __init__(self, bus=1, address=0x68, dry_run=False, say=None):
        self.address = address
        self.say = say or (lambda message: print(f"[mpu6500] {message}"))
        self.bus = None  # the smbus2 connection (None in a dry run)
        self.dry_run = dry_run
        if dry_run:
            self.say("DRY RUN (asked for): no IMU is read")
        else:
            self._open(bus)

    def _open(self, bus):
        """Connect over I2C, wake and configure the chip, or fall back to a dry run."""
        device = f"/dev/i2c-{bus}"
        try:
            from smbus2 import SMBus
        except ImportError:
            return self._fall_back("smbus2 is not installed")
        if not os.path.exists(device):
            return self._fall_back(f"no {device} (on a Pi: enable I2C in raspi-config)")
        self.bus = SMBus(bus)
        try:
            self.bus.write_byte_data(self.address, PWR_MGMT_1, WAKE_PLL)
            time.sleep(WAKE_S)
            chip_id = self.bus.read_byte_data(self.address, WHO_AM_I)
        except OSError as e:
            self.close()
            raise RuntimeError(f"MPU-6500 not found at 0x{self.address:02X} on bus {bus}: "
                               f"check SDA/SCL/VCC/GND") from e
        if chip_id not in CHIP_IDS:
            self.close()
            expected = ", ".join(f"0x{i:02X} ({name})" for i, name in CHIP_IDS.items())
            raise RuntimeError(f"the chip at 0x{self.address:02X} says WHO_AM_I = 0x{chip_id:02X}, "
                               f"expected {expected}. A different chip? (0x68 = MPU-6050)")
        for register, value in ((CONFIG, GYRO_DLPF_41HZ), (ACCEL_CONFIG2, ACCEL_DLPF_44HZ),
                                (SMPLRT_DIV, DIV_200HZ), (ACCEL_CONFIG, ACCEL_8G),
                                (GYRO_CONFIG, GYRO_2000DPS)):
            self.bus.write_byte_data(self.address, register, value)
        self.say(f"{CHIP_IDS[chip_id]} at 0x{self.address:02X} on bus {bus}: "
                 f"+-8 g, +-2000 deg/s, {SAMPLE_HZ} Hz, ~44 Hz filters")

    def _fall_back(self, why):
        self.dry_run = True
        self.say(f"DRY RUN ({why}): no IMU is read")

    def read(self):
        """The newest sample. One 14-byte read: ~1.6 ms on a 100 kHz bus.

        Raises OSError on an I2C error, and RuntimeError in a dry run.
        """
        if self.bus is None:
            raise RuntimeError("dry run: there is no IMU to read (use FakeMPU6500)")
        data = self.bus.read_i2c_block_data(self.address, ACCEL_XOUT_H, 14)
        return decode(data, time.monotonic_ns())

    def close(self):
        if self.bus:
            self.bus.close()
            self.bus = None


# --- The fake, for dry runs ------------------------------------------------------------

ACCEL_NOISE_G = 0.003  # noise on every accel reading (standard deviation), about the real chip's
GYRO_NOISE_DPS = 0.1   # ... and on every gyro reading
FAKE_TEMP_C = 30.0


class FakeMPU6500:
    """A pretend IMU with read() and close(), like MPU6500.

    It lies still, chip side up: +1 g on z, nothing on x and y, no rotation,
    plus a little noise. pump_axis="z" (or "x", "y") adds an arm pump on that
    axis: pump_g * sin(2 pi pump_hz t). The default 1 g at 2 Hz is a hand going
    about 12 cm up and down. The tests can pass their own clock (now_ns).
    """

    def __init__(self, seed=None, pump_axis=None, pump_hz=2.0, pump_g=1.0,
                 now_ns=time.monotonic_ns):
        if pump_axis not in (None, "x", "y", "z"):
            raise ValueError(f"pump_axis must be None, 'x', 'y' or 'z', not {pump_axis!r}")
        self.rng = random.Random(seed)
        self.pump_axis, self.pump_hz, self.pump_g = pump_axis, pump_hz, pump_g
        self.now_ns = now_ns
        self.t0 = now_ns()

    def read(self):
        t = self.now_ns()
        accel = [0.0, 0.0, 1.0]
        if self.pump_axis:
            phase = 2 * math.pi * self.pump_hz * (t - self.t0) / 1e9
            accel["xyz".index(self.pump_axis)] += self.pump_g * math.sin(phase)
        noise = self.rng.gauss
        return ImuSample(t,
                         tuple(a + noise(0, ACCEL_NOISE_G) for a in accel),
                         tuple(noise(0, GYRO_NOISE_DPS) for _ in range(3)),
                         FAKE_TEMP_C + noise(0, 0.05))

    def close(self):
        pass
