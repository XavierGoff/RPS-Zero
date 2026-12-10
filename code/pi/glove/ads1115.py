"""A minimal driver for the ADS1115 16-bit ADC, over I2C with smbus2.

Only what the glove needs: measure one input (A0-A3) once and return it in
volts. Register names and numbers are from the TI ADS1115 datasheet (section 8.6).

How one reading works ("single-shot" mode): the chip sleeps until it is told to
measure. We write its config register: which input to measure, the voltage
range, the speed, and the top bit set, which means "start now". The chip
measures once (1/860 s at 860 samples per second), puts the result in its
conversion register and goes back to sleep. We wait, check it is done, and read
the result: a signed 16-bit count, where each count is 4.096 V / 32768 = 125 uV.
The chip has one converter with a switch (the "mux") in front of it that picks
the input, so measuring one input at a time lets the glove alternate A0 and A1.

Dry run: when dry_run=True, or when this is not a Pi (smbus2 won't import, or
there is no /dev/i2c-<bus>), nothing is opened and read_volts() raises: there is
no chip to read. The glove tools then use FakeGlove (fake_glove.py) instead. On
a Pi where nothing answers at the address, it raises unless dry_run=True.

Try it (on the Pi, with the glove connected):
    python pi/glove/ads1115.py [--bus 1]
"""

import argparse
import os
import time

# --- Registers (datasheet section 8.6) ------------------------------------------
CONVERSION_REG = 0x00  # the result of the last conversion
CONFIG_REG = 0x01      # what to measure, and how (16 bits, sent high byte first)

# --- Bits of the config register --------------------------------------------------
START = 0x8000         # bit 15 "OS": write 1 = start one conversion; reads 1 = done (idle)
MUX = {0: 0x4000, 1: 0x5000, 2: 0x6000, 3: 0x7000}  # bits 14-12: input An measured against GND
RANGE_4V096 = 0x0200   # bits 11-9: range +-4.096 V, the smallest that covers 0-3.3 V
SINGLE_SHOT = 0x0100   # bit 8: one conversion, then back to sleep
RATE_860SPS = 0x00E0   # bits 7-5: 860 samples per second, the fastest
COMPARATOR_OFF = 0x0003  # bits 1-0: the comparator (ALERT pin) is not used

VOLTS_PER_COUNT = 4.096 / 32768  # 125 uV at this range
CONVERSION_S = 1 / 860           # one conversion takes ~1.16 ms
TIMEOUT_S = 0.010                # a conversion not done after this is an error


def config_word(channel):
    """The config register value that starts one conversion of input A<channel>."""
    return START | MUX[channel] | RANGE_4V096 | SINGLE_SHOT | RATE_860SPS | COMPARATOR_OFF


class ADS1115:
    """One ADS1115. dry_run is True if there is no chip to read (see above)."""

    def __init__(self, bus=1, address=0x48, dry_run=False, say=None):
        self.address = address
        self.say = say or (lambda message: print(f"[ads1115] {message}"))
        self.bus = None  # the smbus2 connection (None in a dry run)
        self.dry_run = dry_run
        if dry_run:
            self.say("DRY RUN (asked for): no ADC is read")
        else:
            self._open(bus)

    def _open(self, bus):
        """Connect over I2C, or fall back to a dry run if this isn't a Pi."""
        device = f"/dev/i2c-{bus}"
        try:
            from smbus2 import SMBus
        except ImportError:
            return self._fall_back("smbus2 is not installed")
        if not os.path.exists(device):
            return self._fall_back(f"no {device} (on a Pi: enable I2C in raspi-config)")
        self.bus = SMBus(bus)
        try:
            self.bus.read_i2c_block_data(self.address, CONFIG_REG, 2)  # does anything answer?
        except OSError as e:
            self.bus.close()
            self.bus = None
            raise RuntimeError(f"ADS1115 not found at 0x{self.address:02X} on bus {bus}: "
                               f"check SDA/SCL/VDD/GND/ADDR") from e

    def _fall_back(self, why):
        self.dry_run = True
        self.say(f"DRY RUN ({why}): no ADC is read")

    def read_volts(self, channel):
        """Measure input A<channel> (0-3) once, in volts. Takes ~1.5-2 ms.

        Raises TimeoutError (a kind of OSError, like any I2C error) if the chip
        never finishes, and RuntimeError in a dry run.
        """
        if channel not in MUX:
            raise ValueError(f"channel must be 0-3, not {channel!r}")
        if self.bus is None:
            raise RuntimeError("dry run: there is no ADC to read (use FakeGlove)")
        word = config_word(channel)
        self.bus.write_i2c_block_data(self.address, CONFIG_REG, [word >> 8, word & 0xFF])
        time.sleep(CONVERSION_S)  # the conversion is (nearly) done by now
        give_up = time.monotonic() + TIMEOUT_S
        # The chip's clock can be a few % slow, so check the "done" bit (bit 15,
        # the top bit of the high byte) before reading the result.
        while not self.bus.read_i2c_block_data(self.address, CONFIG_REG, 2)[0] & 0x80:
            if time.monotonic() > give_up:
                raise TimeoutError(f"ADS1115: A{channel} not converted after "
                                   f"{TIMEOUT_S * 1000:.0f} ms")
        high, low = self.bus.read_i2c_block_data(self.address, CONVERSION_REG, 2)
        count = (high << 8) | low
        if count >= 0x8000:  # the top bit set means a negative number (two's complement)
            count -= 0x10000
        return count * VOLTS_PER_COUNT

    def close(self):
        if self.bus:
            self.bus.close()
            self.bus = None


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Read A0 and A1 ten times.")
    ap.add_argument("--bus", type=int, default=1, help="I2C bus number (default 1)")
    ap.add_argument("--dry-run", action="store_true", help="don't open the I2C bus")
    args = ap.parse_args()
    adc = ADS1115(bus=args.bus, dry_run=args.dry_run)
    if adc.dry_run:
        print("Nothing to read in a dry run. Try:  python tools/glove_live.py --dry-run")
    else:
        for _ in range(10):
            start = time.perf_counter()
            a0, a1 = adc.read_volts(0), adc.read_volts(1)
            ms = (time.perf_counter() - start) * 1000
            print(f"A0 {a0:.4f} V   A1 {a1:.4f} V   ({ms:.1f} ms for both)")
            time.sleep(0.2)
        adc.close()
