"""A minimal driver for the PCA9685 16-channel PWM board, over I2C with smbus2.

Only what the hand needs: set the PWM frequency, set one channel's pulse width
in microseconds, and switch every output off. Register names and numbers are
from the NXP PCA9685 datasheet (section 7.3).

How the chip makes a pulse: it counts 0 to 4095 over and over, once per PWM
period (20 ms at 50 Hz, so one count is ~4.9 us). Each channel has an ON count
(output goes high) and an OFF count (output goes low). A servo only cares how
long the pulse is, so ON is always 0 and OFF is the pulse length in counts.
The board keeps sending the pulses by itself, even after this program exits,
until it is told otherwise (all_off()).

The bus is shared with the OLED (display/oled.py, at 0x3C), and the hand writes
from more than one thread, so each write holds the bus's lock (lock_for(bus)) for
that one transfer.

Dry run: nothing is sent and each pulse is printed instead, when dry_run=True
or when this is not a Pi (smbus2 won't import, or there is no /dev/i2c-1). On a
Pi where nothing answers at the address, it raises unless dry_run=True.

Try it (on a real board the servo on that channel WILL move):
    python pi/control/pca9685.py --dry-run [--channel 0]
"""

import argparse
import os
import threading
import time

# --- Registers (datasheet section 7.3) -------------------------------------------
MODE1 = 0x00          # mode register 1: sleep, auto-increment, restart
MODE2 = 0x01          # mode register 2: how the outputs are driven
LED0_ON_L = 0x06      # the first of channel 0's 4 registers; channel n's start at 0x06 + 4*n
ALL_LED_OFF_H = 0xFD  # writing here writes the OFF_H register of all 16 channels at once
PRE_SCALE = 0xFE      # the frequency divider (can only be changed while asleep)

# --- Bits in those registers -------------------------------------------------------
RESTART = 0x80   # MODE1: write 1 to restart the channels that were running before a sleep
AI = 0x20        # MODE1: auto-increment, so one multi-byte write fills consecutive registers
SLEEP = 0x10     # MODE1: low-power mode: oscillator stopped, no pulses
OUTDRV = 0x04    # MODE2: totem-pole outputs (drive both high and low), what servos want
FULL_OFF = 0x10  # bit 4 of a channel's OFF_H register: output held low, no pulses

OSC_HZ = 25_000_000  # the internal oscillator. Real chips can be a few % off, so a
                     # commanded 1500 us may come out at ~1450-1550 us. Calibrating in
                     # commanded values absorbs this; recalibrate after swapping the board.
MIN_US, MAX_US = 400, 3500  # every pulse is clamped to this range

_BUS_LOCKS = {}
_BUS_LOCKS_GUARD = threading.Lock()


def lock_for(bus):
    """The lock for I2C bus number `bus`, shared by every driver on it (this one and
    display/oled.py), so that their writes never overlap. Hold it for one transfer."""
    with _BUS_LOCKS_GUARD:
        return _BUS_LOCKS.setdefault(bus, threading.Lock())


class PCA9685:
    """One PCA9685 board. dry_run is True if pulses are printed instead of sent."""

    def __init__(self, bus=1, address=0x40, freq_hz=50, dry_run=False, say=None):
        self.address = address
        self.lock = lock_for(bus)  # shared with the OLED on the same bus
        self.say = say or (lambda message: print(f"[pca9685] {message}"))
        self.bus = None  # the smbus2 connection (None in a dry run)
        self.dry_run = dry_run
        if dry_run:
            self.say("DRY RUN (asked for): pulses are printed, not sent")
        else:
            self._open(bus)
        self.set_frequency(freq_hz)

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
            with self.lock:
                self.bus.read_byte_data(self.address, MODE1)  # does anything answer here?
        except OSError as e:
            self.bus.close()
            self.bus = None
            raise RuntimeError(f"PCA9685 not found at 0x{self.address:02X}: "
                               f"check SDA/SCL/VCC/GND") from e

    def _fall_back(self, why):
        self.dry_run = True
        self.say(f"DRY RUN ({why}): pulses are printed, not sent")

    def _write(self, register, value):
        """Write one byte to one register (nothing is sent in a dry run)."""
        if self.bus:
            with self.lock:
                self.bus.write_byte_data(self.address, register, value)

    def set_frequency(self, hz):
        """Set the PWM frequency: 50 Hz for servos, i.e. one pulse every 20 ms."""
        # Datasheet equation 1: the oscillator is divided by (prescale + 1) * 4096.
        prescale = max(3, min(255, round(OSC_HZ / (4096 * hz)) - 1))  # 121 for 50 Hz
        self.period_us = (prescale + 1) * 4096 / OSC_HZ * 1e6  # the period we really get
        # Go to sleep: the prescaler can only be changed while the oscillator is
        # stopped. Keep auto-increment on. (This also turns off "all-call", a
        # shared address for talking to several boards at once, which we don't use.)
        self._write(MODE1, SLEEP | AI)
        self._write(PRE_SCALE, prescale)  # the new divider
        self._write(MODE2, OUTDRV)        # totem-pole outputs (the power-on default anyway)
        self._write(MODE1, AI)            # wake up: SLEEP = 0
        time.sleep(0.0005)                # the oscillator needs up to 500 us to start
        self._write(MODE1, AI | RESTART)  # restart the channels that were running before the sleep
        if self.dry_run:
            self.say(f"{hz} Hz (prescale {prescale}, period {self.period_us:.0f} us)")

    def set_pulse_us(self, channel, us):
        """Send a pulse of `us` microseconds on `channel` (0-15) every period.

        Clamped to 500-2500 us. Returns the pulse width used.
        """
        if not 0 <= channel <= 15:
            raise ValueError(f"channel must be 0-15, not {channel!r}")
        us = round(max(MIN_US, min(MAX_US, us)))
        off = round(us * 4096 / self.period_us)  # the pulse length in counts (~4.9 us each)
        if self.dry_run:
            self.say(f"ch {channel:2d} -> {us} us ({off} counts)")
        else:
            # The channel's 4 registers in one write (auto-increment): ON_L, ON_H,
            # OFF_L, OFF_H. Turn on at count 0, off at count `off` (split into its low
            # and high byte). Writing OFF_H also clears FULL_OFF if all_off() set it.
            with self.lock:
                self.bus.write_i2c_block_data(self.address, LED0_ON_L + 4 * channel,
                                              [0, 0, off & 0xFF, off >> 8])
        return us

    def all_off(self):
        """Stop the pulses on every channel: the servos go limp."""
        self._write(ALL_LED_OFF_H, FULL_OFF)  # set FULL_OFF on all 16 channels in one write
        if self.dry_run:
            self.say("all channels off")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Move one channel around 1500 us, then all off.")
    ap.add_argument("--channel", type=int, default=0, help="channel 0-15 (default 0)")
    ap.add_argument("--dry-run", action="store_true", help="print the pulses instead of sending")
    args = ap.parse_args()
    pca = PCA9685(dry_run=args.dry_run)
    for us in (1500, 1400, 1600, 1500):
        pca.set_pulse_us(args.channel, us)
        time.sleep(0.5)
    pca.all_off()
