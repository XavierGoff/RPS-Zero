"""A 128x64 I2C OLED, SSD1306 or SH1106, with smbus2 and Pillow only (no OLED library).

show(image) takes a Pillow image (128x64; lit pixels are white) and returns at once:
a thread of its own sends it, and only the pages that changed since the last one
sent. (The display RAM is 8 pages, each a 128-byte strip 8 pixels tall, a byte per
column.) If images come faster than they can be sent, the newest one is sent next
and the ones in between are dropped: the latest frame wins.

The two controllers differ in what this has to know:
  - SSD1306: 128 columns of display RAM; its charge pump (0x8D 0x14) must be
    switched on, or the panel stays dark.
  - SH1106: 132 columns, of which the panel shows 2..129, so every page is written
    from column 2. It has no horizontal addressing mode, so the frame goes page by
    page (here both do: it is what lets only the changed pages be sent), and its
    charge pump is the DC-DC converter (0xAD 0x8B).
The wrong choice shows: an SH1106 driven as ssd1306 shows the picture 2 pixels to
the left with a strip of noise down the right edge; an SSD1306 driven as sh1106
most likely stays dark. tools/oled_test.py shows a pattern to check with.

The bus is shared with the PCA9685 (bus 1: the PCA9685 at 0x40, the OLED at 0x3C),
so every write holds the same lock (control.pca9685.lock_for). It holds it for one
transfer of at most 32 bytes (~3 ms at the Pi's default 100 kHz, under 1 ms at 400
kHz), then pauses YIELD_S so that a servo write waiting for the bus goes first.

If nothing answers at the address (or this isn't a Pi), it warns once and carries
on without the screen: show() then does nothing. The same if it stops answering.
"""

import os
import threading
import time

from PIL import Image

from control.pca9685 import lock_for

WIDTH, HEIGHT = 128, 64
PAGES = HEIGHT // 8
ADDRESS = 0x3C       # the usual address (0x3D on some boards, with the address jumper moved)
COMMAND, DATA = 0x00, 0x40  # the control byte before each transfer: commands, or display RAM
CHUNK = 32           # bytes per transfer at most (smbus2's block write limit)
YIELD_S = 0.001      # the pause after each transfer, so a servo write is never kept waiting
DISPLAY_ON = 0xAF

# Sent once at the start, then the RAM is cleared and DISPLAY_ON follows (the RAM is
# random at power-up, so the panel stays off until then).
SSD1306_INIT = [
    0xAE,        # display off
    0xD5, 0x80,  # display clock: divide ratio 1, oscillator frequency the default
    0xA8, 0x3F,  # multiplex ratio: 64 rows
    0xD3, 0x00,  # display offset: none
    0x40,        # display start line 0
    0x8D, 0x14,  # charge pump on: the panel's high voltage, made from 3.3 V
    0x20, 0x02,  # page addressing mode: one page at a time, as on the SH1106
    0xA1,        # segment remap: column 127 at SEG0 (with 0xC8: the right way up)
    0xC8,        # COM scan from the last row to the first
    0xDA, 0x12,  # COM pins: alternative layout, for 64 rows
    0x81, 0xFF,  # contrast: the brightest
    0xD9, 0xF1,  # pre-charge period
    0xDB, 0x40,  # VCOMH deselect level
    0x2E,        # no scrolling
    0xA4,        # show the RAM (not every pixel on)
    0xA6,        # normal, not inverted
]
SH1106_INIT = [
    0xAE,        # display off
    0xD5, 0x80,  # display clock
    0xA8, 0x3F,  # multiplex ratio: 64 rows
    0xD3, 0x00,  # display offset: none
    0x40,        # display start line 0
    0xAD, 0x8B,  # DC-DC converter (the charge pump) on
    0xA1,        # segment remap
    0xC8,        # COM scan from the last row to the first
    0xDA, 0x12,  # COM pins: alternative layout
    0x81, 0xFF,  # contrast: the brightest
    0xD9, 0x22,  # pre-charge period (the SH1106's default)
    0xDB, 0x35,  # VCOM deselect level (its default)
    0xA4,        # show the RAM
    0xA6,        # normal, not inverted
]
DRIVERS = {"ssd1306": (SSD1306_INIT, 0), "sh1106": (SH1106_INIT, 2)}  # init, first column
ROTATE_270 = getattr(Image, "Transpose", Image).ROTATE_270  # Pillow >= 9.1, and older
NO_DITHER = getattr(Image, "Dither", Image).NONE


def pages(image):
    """The image as the controller's 8 pages: 128 bytes each, a byte per column, bit 0
    the top pixel of the 8."""
    if image.size != (WIDTH, HEIGHT):
        raise ValueError(f"the OLED is {WIDTH}x{HEIGHT}, not {image.size[0]}x{image.size[1]}")
    if image.mode != "1":
        image = image.convert("1", dither=NO_DITHER)  # a plain threshold, no dots
    # Turned a quarter clockwise, each 8-pixel column of a strip is a row of 8 bits,
    # with the top pixel last: exactly one byte per column, bit 0 at the top.
    return [image.crop((0, 8 * p, WIDTH, 8 * p + 8)).transpose(ROTATE_270).tobytes()
            for p in range(PAGES)]


class Oled:
    """One 128x64 OLED. found: False if it isn't there (show() then does nothing).
    smbus: an open smbus2.SMBus or a stand-in (tests); else bus is opened.
    thread=False sends in show() itself (tests)."""

    def __init__(self, driver="ssd1306", bus=1, address=ADDRESS, say=None, smbus=None,
                 thread=True):
        if driver not in DRIVERS:
            raise ValueError(f"driver must be one of {', '.join(DRIVERS)}, not {driver!r}")
        self.driver, self.bus_number, self.address = driver, bus, address
        self.init, self.column = DRIVERS[driver]
        self.say = say or (lambda message: print(f"[oled] {message}", flush=True))
        self.lock = lock_for(bus)  # the PCA9685's too
        self.found = False
        self._sent = None          # the pages on the screen now
        self._next = None          # the newest image not sent yet
        self._closing = False
        self._cond = threading.Condition()
        self._thread = None
        self.bus = smbus if smbus is not None else self._open(bus)
        if self.bus is None:
            return
        try:
            self._command(*self.init)
            for page in range(PAGES):  # clear the RAM, which is random at power-up
                self._write_page(page, bytes(WIDTH))
            self._command(DISPLAY_ON)
        except OSError as e:
            return self._carry_on(f"no {driver.upper()} OLED at 0x{address:02X} on bus {bus} "
                                  f"({e}): check SDA/SCL/VCC/GND; i2cdetect -y {bus} "
                                  f"should list {address:02x}")
        self.found = True
        self._sent = [bytes(WIDTH)] * PAGES
        if thread:
            self._thread = threading.Thread(target=self._run, name="oled", daemon=True)
            self._thread.start()

    def show(self, image):
        """Put image on the screen (soon, from the thread). Never waits for the bus."""
        if not self.found or self._closing:
            return
        if self._thread is None:
            return self._send(image)
        with self._cond:
            self._next = image.copy()  # the caller may draw on it again
            self._cond.notify()

    def close(self, off=True):
        """Stop the thread (show() does nothing after this). off: drop an image not
        sent yet and switch the panel off; else send it first and leave it showing."""
        with self._cond:
            self._closing = True
            if off:
                self._next = None
            self._cond.notify()
        if self._thread is not None:
            self._thread.join(timeout=2)
            self._thread = None
        if off and self.found:
            try:
                self._command(0xAE)  # display off
            except OSError:
                pass

    # --- Inside ---------------------------------------------------------------------

    def _open(self, bus):
        """The smbus2 connection, or None (after one warning) if there can't be one."""
        try:
            from smbus2 import SMBus
        except ImportError:
            return self._carry_on("smbus2 is not installed")
        if not os.path.exists(f"/dev/i2c-{bus}"):
            return self._carry_on(f"no /dev/i2c-{bus} (on a Pi: enable I2C in raspi-config)")
        try:
            return SMBus(bus)
        except OSError as e:
            return self._carry_on(f"can't open I2C bus {bus}: {e}")

    def _carry_on(self, why):
        self.found = False
        self.say(f"{why}; carrying on without the OLED")

    def _run(self):
        """The thread: send the newest image whenever there is one."""
        while True:
            with self._cond:
                self._cond.wait_for(lambda: self._next is not None or self._closing)
                image, self._next = self._next, None
            if image is None:
                return
            self._send(image)

    def _send(self, image):
        """Write the pages that differ from what is on the screen."""
        try:
            for page, data in enumerate(pages(image)):
                if data != self._sent[page]:
                    self._write_page(page, data)
                    self._sent[page] = data
        except OSError as e:
            if self.found:
                self._carry_on(f"the OLED stopped answering ({e})")

    def _write_page(self, page, data):
        """One page: point the RAM address at its first column, then its 128 bytes."""
        self._command(0xB0 | page, self.column & 0x0F, 0x10 | self.column >> 4)
        for i in range(0, len(data), CHUNK):
            self._write(DATA, data[i:i + CHUNK])

    def _command(self, *commands):
        for i in range(0, len(commands), CHUNK):
            self._write(COMMAND, commands[i:i + CHUNK])

    def _write(self, control, data):
        """One transfer: the control byte, then data. Holds the bus lock for it alone."""
        with self.lock:
            self.bus.write_i2c_block_data(self.address, control, list(data))
        time.sleep(YIELD_S)
