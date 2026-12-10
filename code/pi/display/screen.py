"""What the OLED on the robot shows (main.py --oled): the game, with some attitude.

It draws exactly as tools/fake_game.py does, which is proven bright on the panel:
a mode "1" canvas with ImageDraw's fontmode "1" (no grey, no anti-aliasing),
DejaVu Sans Bold, and fake_game.py's fit(), say() and face().

  - waiting (at the start, between rounds, and in the --start duel/fist states):
    the outline evil face, grinning GRIN_S then squinting SQUINT_S, with the state
    small underneath (CHALLENGE ME, ACCEPTED, MAKE A FIST) or, with --start now,
    the score
  - BOOTING, NO GLOVE, NO HAND while main.py finds its parts (notice())
  - the count: ROCK, PAPER, SCISSORS, then SHOOT! (READY before beat 1 with the
    metronome)
  - the hand's throw ("PAPER"), once SHOOT! has shown for SHOOT_S
  - the result: a line of banter (WIN, DRAW, LOSE below: edit away), never the same
    twice in a row, held for the result time, with the score small underneath. It
    waits until the hand's throw has shown for GESTURE_S.
  - the end of a match (main.py --first-to): the hand won: YOU LOSE with the final
    score, while the hand dismisses the human and 2 s more; the human won: YOU WIN,
    then ...REMATCH with the final score, 3 s in all. Then the score is 0-0 again.

GameScreen takes the same events as the cue line (control/cue.py): main.py hands
the game both (control.cue.combine), so the game itself doesn't change. An event
only notes what happened, so the game loop is never kept waiting: a thread of the
screen's own draws the picture and hands it to the OLED (display/oled.py), whose
own thread sends it. It draws only when the picture changes.

The font: fake_game.py's DejaVu Sans Bold (sudo apt install fonts-dejavu-core),
else Arial Bold (a laptop), else Pillow's own.
"""

import functools
import random
import threading

from PIL import Image, ImageDraw, ImageFont

from clock import Clock
from control.cue import CUE_HOLD_S, WORDS
from display.oled import HEIGHT, WIDTH

# The result's line, picked at random from the outcome's list, never the same line
# twice in a row. Edit freely (capitals read best).
WIN = ["LOLLL", "TOO SLOW", "EZ", "READ YOU", "CALLED IT", "SKILL ISSUE", "GG NO RE",
       "PREDICTABLE"]                    # the hand wins (fake_game.py's)
DRAW = ["AGAIN.", "LUCKY", "HMM..."]
LOSE = ["...REMATCH", "GLITCH", "NOT FAIR"]  # the human wins
NO_RESULT = ["NO RESULT"]               # the judge couldn't tell, or no result at all
BANTER = {"win": WIN, "draw": DRAW, "lose": LOSE, "unclear": NO_RESULT}

RESULT_S = 1.0       # the result shows this long (main.py: the game's result_hold_ms)
SHOOT_S = 0.25       # SHOOT! shows at least this long before the hand's throw
GESTURE_S = 0.4      # the hand's throw shows at least this long before the result
GRIN_S, SQUINT_S = 0.8, 0.4  # the face: fake_game.py's evil(), over and over
REFRESH_S = 0.05     # the thread looks this often whether the picture should change
SAY_SIZE = 30        # say(): the big text's size, made smaller (by 2s) until it fits...
MAX_W = 124          # ...this wide
SMALL_SIZE, SMALL_Y = 11, 50  # the small line under it
FACE_UP = 10         # the face moves up this far for a small line: its grin clears the
                     # line by 2 pixels (8, as say() moves its text, would touch it)
STATUS_WORDS = {"Challenge me": "CHALLENGE ME", "Challenge accepted": "ACCEPTED",
                "Make a fist": "MAKE A FIST"}  # the game's states (state_machine.STATUS)
FONTS = ("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",  # fake_game.py's
         "DejaVuSans-Bold.ttf", "arialbd.ttf")                     # else by name


def say_screen(text, small=None, size=SAY_SIZE):
    """A screen of big text (and a small line under it): what content() returns."""
    return ("say", text, size, small)


def face_screen(squint, small=None):
    return ("face", squint, small)


def face_frame(now):
    """Is the face squinting at `now`? Grins for GRIN_S, then squints for SQUINT_S."""
    return now % (GRIN_S + SQUINT_S) >= GRIN_S


READY_SCREEN = say_screen("READY")


class GameScreen:
    """The game on an display.oled.Oled. start()/stop() run its thread (main.py passes
    it to run() as a part). rng picks the banter (a random.Random)."""

    def __init__(self, oled, clock=None, result_s=RESULT_S, rng=None):
        self.oled, self.clock = oled, clock or Clock()
        self.result_s = result_s
        self.rng = rng or random.Random()
        self.items = []             # (start, until, screen): the latest started shows
        self.shoot_at = None        # this round: when SHOOT! showed,
        self.move = None            # the hand's throw,
        self.gesture_at = None      # and when that shows
        self.status_text = None     # the game's state, as shown ("MAKE A FIST"), or None
        self.score = {"win": 0, "draw": 0, "lose": 0}  # the hand's
        self.last_line = None       # the last banter line
        self.notice_text = None     # over everything until cleared: "BOOTING", "NO GLOVE"
        self.shown = None           # the screen showing
        self._lock = threading.Lock()
        self._wake = threading.Event()
        self._stopping = False
        self._thread = None

    # --- The cue's events (control/cue.Cue), from the game loop -------------------

    def status(self, text):
        with self._lock:
            self.status_text = None if text is None else STATUS_WORDS.get(text, text.upper())
        self._wake.set()

    def ready(self, beat_1):
        with self._lock:
            self._new_round()
            self._add(self.clock.now(), beat_1, READY_SCREEN)
        self._wake.set()

    def beat(self, n):
        now = self.clock.now()
        with self._lock:
            if n == 1:
                self._new_round()
            self._add(now, now + CUE_HOLD_S, say_screen(WORDS[n]))
        self._wake.set()

    def shoot(self):
        now = self.clock.now()
        with self._lock:
            self.shoot_at = now
            self._add(now, now + CUE_HOLD_S, say_screen("SHOOT!"))
            if self.move is not None:  # already sent: it shows after SHOOT!
                self._gesture(now)
        self._wake.set()

    def thrown(self, move):
        """The hand was sent its throw (again, after a revision): show it once SHOOT!
        has shown for SHOOT_S (not before SHOOT!: no spoilers)."""
        with self._lock:
            self.move = move
            if self.shoot_at is not None:
                self._gesture(self.clock.now())
        self._wake.set()

    def result(self, human, hand, result):
        """As Cue.result: result is the hand's (win, lose, draw or unclear)."""
        with self._lock:
            if result in self.score:
                self.score[result] += 1
            self._result(BANTER.get(result, NO_RESULT), wait_for_gesture=True)
        self._wake.set()

    def cancelled(self, why):
        with self._lock:
            self._result(NO_RESULT, wait_for_gesture=False)
        self._wake.set()

    def match_over(self, winner, hand, human, hold_s):
        """--first-to: the match is over, hand-human; the next one starts in hold_s."""
        now = self.clock.now()
        final = f"HAND {hand}  YOU {human}"
        with self._lock:
            self.score = {"win": 0, "draw": 0, "lose": 0}  # the next match: 0-0
            if winner == "hand":
                self._add(now, now + hold_s, say_screen("YOU LOSE", small=final))
            else:
                self._add(now, now + hold_s / 2, say_screen("YOU WIN"))
                self._add(now + hold_s / 2, now + hold_s, say_screen("...REMATCH", small=final))
        self._wake.set()

    def notice(self, text):
        """Show text big over everything ("BOOTING", "NO GLOVE", "NO HAND": main.py
        while it finds its parts) until notice(None)."""
        with self._lock:
            self.notice_text = text
        self._wake.set()

    # --- What it shows --------------------------------------------------------------

    def content(self, now=None):
        """The screen at `now`: ("say", text, size, small) or ("face", squint, small)."""
        now = self.clock.now() if now is None else now
        with self._lock:
            if self.notice_text:
                return say_screen(self.notice_text)
            latest = None
            for start, until, screen in self.items:  # the latest started, while it lasts
                if start <= now <= until and (latest is None or start >= latest[0]):
                    latest = (start, screen)
            if latest is not None:
                return latest[1]
            return face_screen(face_frame(now), self.status_text or self._score())

    def start(self):
        """Start the thread (once: main.py starts it early, run() again)."""
        if self._thread is None and not self._stopping:
            self._thread = threading.Thread(target=self._run, name="oled screen", daemon=True)
            self._thread.start()

    def stop(self):
        """Stop the thread and switch the screen off (once)."""
        if self._stopping:
            return
        self._stopping = True
        self._wake.set()
        if self._thread is not None:
            self._thread.join(timeout=1)
        self.oled.close()

    def refresh(self):
        """Draw and show the screen if it has changed (the thread calls this)."""
        screen = self.content()
        if screen != self.shown:
            self.oled.show(render(screen))
            self.shown = screen

    # --- Inside (call with the lock held) ---------------------------------------------

    def _add(self, start, until, screen):
        now = self.clock.now()
        self.items = [item for item in self.items if item[1] >= now] + [(start, until, screen)]

    def _new_round(self):
        """A count starts: forget the last round's throw, and anything still to come."""
        now = self.clock.now()
        self.items = [item for item in self.items if item[0] <= now]
        self.shoot_at = self.move = self.gesture_at = None

    def _gesture(self, now):
        self.gesture_at = max(now, self.shoot_at + SHOOT_S)
        self._add(self.gesture_at, self.gesture_at + 3.0, say_screen(self.move.upper()))

    def _result(self, lines, wait_for_gesture):
        """A line from lines (not the last one shown), held for result_s, with the
        score; after the hand's throw has shown for GESTURE_S, if it has."""
        line = self.rng.choice([one for one in lines if one != self.last_line] or lines)
        self.last_line = line
        start = self.clock.now()
        if wait_for_gesture and self.gesture_at is not None:
            start = max(start, self.gesture_at + GESTURE_S)
        # what shows until then ends there (but READY, as on the cue line: a late result
        # doesn't end the next round's READY), and anything still to come is dropped
        self.items = [(s, u if screen == READY_SCREEN else min(u, start), screen)
                      for s, u, screen in self.items if s <= start]
        self._add(start, start + self.result_s, say_screen(line, small=self._score()))
        self.shoot_at = self.move = self.gesture_at = None

    def _score(self):
        """As fake_game.py: the hand's wins and the human's (draws don't fit at 11 px)."""
        return f"HAND {self.score['win']}  YOU {self.score['lose']}"

    def _run(self):
        while not self._stopping:
            self._wake.clear()
            self.refresh()
            self._wake.wait(REFRESH_S)


# --- Drawing: tools/fake_game.py's, returning the picture instead of showing it ------

def render(screen):
    """The 128x64 1-bit picture of a screen from content()."""
    if screen[0] == "face":
        return face(screen[1], screen[2])
    _, text, size, small = screen
    return say(text, size, small)


def canvas():
    img = Image.new("1", (WIDTH, HEIGHT))
    d = ImageDraw.Draw(img)
    d.fontmode = "1"
    return img, d


def fit(d, text, maxsize, maxw=MAX_W):
    s = maxsize
    while s > 10 and d.textlength(text, font=font(s)) > maxw:
        s -= 2
    return font(s), s


def say(text, size=SAY_SIZE, small=None):
    """Big centred text, raised 8 pixels for a small line at SMALL_Y under it."""
    img, d = canvas()
    f, s = fit(d, text, size)
    y = (HEIGHT - s) // 2 - (8 if small else 0)
    d.text(((WIDTH - d.textlength(text, font=f)) // 2, y), text, font=f, fill=255)
    if small:
        small_line(d, small)
    return img


def small_line(d, text):
    g = font(SMALL_SIZE)
    d.text(((WIDTH - d.textlength(text, font=g)) // 2, SMALL_Y), text, font=g, fill=255)


def face(squint, small=None):
    """fake_game.py's evil face; with a small line under it, raised FACE_UP pixels
    so the grin clears the line."""
    img, d = canvas()
    up = FACE_UP if small else 0

    def at(*xy):  # (x, y, x, y, ...), moved up
        return tuple(v - up if i % 2 else v for i, v in enumerate(xy))

    d.line(at(28, 8, 54, 17), fill=255, width=3)
    d.line(at(100, 8, 74, 17), fill=255, width=3)
    if squint:
        d.line(at(36, 25, 52, 25), fill=255, width=3)
        d.line(at(76, 25, 92, 25), fill=255, width=3)
    else:
        d.ellipse(at(38, 21, 50, 30), outline=255, width=2)
        d.ellipse(at(78, 21, 90, 30), outline=255, width=2)
        d.ellipse(at(42, 24, 46, 28), fill=255)
        d.ellipse(at(82, 24, 86, 28), fill=255)
    d.arc(at(22, 14, 106, 60), 20, 160, fill=255, width=3)
    d.line(at(32, 44, 96, 44), fill=255, width=2)
    for x in range(40, 96, 10):
        d.line(at(x, 44, x, 52), fill=255, width=1)
    if small:
        small_line(d, small)
    return img


@functools.lru_cache(maxsize=None)
def font(size):
    for name in FONTS:
        try:
            return ImageFont.truetype(name, size)
        except (OSError, ImportError):  # not there, or Pillow without FreeType
            pass
    try:
        return ImageFont.load_default(size)  # Pillow 10.1+: a font that scales
    except TypeError:
        return ImageFont.load_default()      # older: one small size only
