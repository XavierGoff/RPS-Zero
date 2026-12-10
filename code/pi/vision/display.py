"""The camera window: main.py --show and tools/camera_view.py. OpenCV only.

Display draws one camera frame, scaled up 2x, with what the game knows: the
model's top label and its probability in big text, a small bar per class (rock,
paper, scissors, none), the cue word (ROCK / PAPER / SCISSORS / SHOOT!) large in
the centre while it is current, the last round's result line, the camera's
and the model's frame rates, and, between rounds when the next one's start is
known (the metronome), a thin bar along the bottom that fills up until it
starts. draw() makes the image (tools/camera_view.py
--snapshot saves it, no screen needed); show() puts it in the window.

StreamDisplay serves the same picture to a browser (vision/stream.py) instead of
a window: no screen needed, and show() only hands the stream a function that
draws it, so drawing and JPEG encoding happen in the stream's thread.

CameraWindow calls Display.show() from a loop - the game's, in the main thread -
at most every 33 ms of the loop's clock, so it never waits beyond show()'s
cv2.waitKey(1). update() returns True once q is pressed in the window; close()
says how long show() took on average.
"""

import os
import time

try:
    import cv2  # the Pi has it (python3-opencv); CameraWindow works without (the tests)
except ImportError:
    cv2 = None

from vision.gesture import LABELS

SHOW_EVERY_S = 0.033  # CameraWindow: one show() at most this often
SCALE = 2             # the frame is shown this many times bigger
NAME = "rps-hand camera"
WHITE, BLACK, GREY, DARK = (255, 255, 255), (0, 0, 0), (160, 160, 160), (60, 60, 60)
BAR = (214, 120, 42)    # BGR of #2a78d6: one hue for every class's bar
SHOOT = (48, 114, 244)  # BGR of #f47230: SHOOT! stands out from the beat words
WAIT = (122, 175, 27)   # BGR of #1baf7a: the wait bar's fill, seen on light and dark scenes
FONT = 0                # cv2.FONT_HERSHEY_SIMPLEX


def has_screen():
    """Is there a screen for a window (DISPLAY or WAYLAND_DISPLAY set)?"""
    return bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))


def text(image, s, org, scale, thick, colour=WHITE):
    """s with a black outline, so it reads on any background."""
    cv2.putText(image, s, org, FONT, scale, BLACK, thick + 4, cv2.LINE_AA)
    cv2.putText(image, s, org, FONT, scale, colour, thick, cv2.LINE_AA)


def fit(s, scale, thick, width):
    """(scale, text width, text height): scale, or less so that s is at most width wide."""
    (w, h), _ = cv2.getTextSize(s, FONT, scale, thick)
    if w > width:
        scale *= width / w
        (w, h), _ = cv2.getTextSize(s, FONT, scale, thick)
    return scale, w, h


class Display:
    """One OpenCV window named name."""

    takes_keys = True  # q in the window stops the loop

    def __init__(self, name=NAME):
        if cv2 is None:
            raise ImportError("the camera window needs OpenCV (on the Pi: "
                              "sudo apt install python3-opencv)")
        self.name = name
        self.opened = False
        # the bars start after the widest class name, whichever font this OpenCV draws
        self.bar_x = 28 + max(cv2.getTextSize(label, FONT, 0.55, 1)[0][0] for label in LABELS)

    def draw(self, frame, prediction=None, cue=None, result=None, fps=(None, None), wait=None):
        """The window's image: frame (BGR or greyscale) scaled up 2x, with drawn on it
        prediction (a GesturePrediction, or None), cue (the word that is current, or
        None), result (the last round's result line, or None), fps ((camera, model),
        either None if unknown) and wait (how far through the wait for the next round,
        0 to 1, or None for no bar). frame itself is left as it is."""
        image = frame if frame.ndim == 3 else cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
        image = cv2.resize(image, None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_NEAREST)
        h, w = image.shape[:2]
        if prediction is not None:
            text(image, f"{prediction.label.upper()} {prediction.confidence:.2f}", (16, 46), 1.3, 3)
            x = self.bar_x
            for i, label in enumerate(LABELS):  # rock, paper, scissors, none
                y, p = 62 + 24 * i, prediction.probs[label]
                text(image, label, (16, y + 15), 0.55, 1)
                cv2.rectangle(image, (x, y + 3), (x + 150, y + 17), GREY, 1)  # 0 to 1
                cv2.rectangle(image, (x, y + 3), (x + round(150 * p), y + 17), BAR, -1)
                text(image, f"{p:.2f}", (x + 160, y + 15), 0.55, 1)
        rates = [f"{name} {value:.0f} fps"
                 for name, value in zip(("camera", "model"), fps) if value]
        for i, rate in enumerate(rates):  # top right, one per line
            _, tw, _ = fit(rate, 0.55, 1, w)
            text(image, rate, (w - 16 - tw, 26 + 22 * i), 0.55, 1)
        if cue:
            scale, tw, th = fit(cue, 3.2, 8, w - 40)
            text(image, cue, ((w - tw) // 2, (h + th) // 2), scale, 8,
                 SHOOT if cue == "SHOOT!" else WHITE)
        if result:
            scale, _, _ = fit(result, 0.8, 2, w - 32)
            text(image, result, (16, h - 18), scale, 2)
        if wait is not None:  # thin, along the bottom, filling up until the next round
            cv2.rectangle(image, (0, h - 8), (w - 1, h - 1), DARK, -1)
            cv2.rectangle(image, (0, h - 8), (round((w - 1) * min(max(wait, 0.0), 1.0)), h - 1),
                          WAIT, -1)
        return image

    def show(self, frame, prediction=None, cue=None, result=None, fps=(None, None), wait=None):
        """Draw into the window. Returns the key pressed (cv2.waitKey(1)), or None."""
        cv2.imshow(self.name, self.draw(frame, prediction, cue, result, fps, wait))
        self.opened = True
        key = cv2.waitKey(1)
        return None if key == -1 else chr(key & 0xFF)

    def close(self):
        if self.opened:
            try:
                cv2.destroyWindow(self.name)
                cv2.waitKey(1)
            except cv2.error:
                pass  # closed already, e.g. with its own close button
            self.opened = False


class StreamDisplay:
    """Display's picture, served by stream (a vision.stream.Stream) instead of shown in
    a window. show() never waits: the picture is drawn in the stream's thread when a
    browser wants a frame. There is no key to press (stop with Ctrl+C)."""

    takes_keys = False

    def __init__(self, stream, display=None):
        self.stream, self.display = stream, display or Display()

    def show(self, frame, prediction=None, cue=None, result=None, fps=(None, None), wait=None):
        self.stream.put(lambda: self.display.draw(frame, prediction, cue, result, fps, wait))
        return None

    def close(self):
        self.stream.stop()


class CameraWindow:
    """Shows the newest frame of vision (RealVision: latest_frame(), latest(),
    rates()) in display, with cue's word and result line (a control.cue.Cue, or
    None) and, if rounds knows when the next round starts (the Metronome:
    next_round()), the bar for the wait. update() is called each time round a
    loop; clock is that loop's."""

    def __init__(self, display, vision, clock, cue=None, rounds=None, say=print):
        self.display, self.vision, self.clock, self.cue, self.say = display, vision, clock, cue, say
        self.rounds = rounds
        self.next_t = None  # when the next show() is due
        self.shows = 0      # show() calls
        self.show_s = 0.0   # time spent in them, in total

    @property
    def q_stops(self):
        """Does q (in the window) stop the loop? Not for a stream."""
        return getattr(self.display, "takes_keys", True)

    def update(self):
        """Show the newest frame if SHOW_EVERY_S has passed since the last show().
        True once q is pressed in the window: then stop, as on Ctrl+C."""
        now = self.clock.now()
        latest = self.vision.latest_frame()
        if latest is None or (self.next_t is not None and now < self.next_t):
            return False
        self.next_t = now + SHOW_EVERY_S
        cue, result = (self.cue.current(), self.cue.result_line) if self.cue else (None, None)
        gap = self.rounds.next_round() if self.rounds is not None else None
        wait = None if gap is None else (now - gap[0]) / max(gap[1] - gap[0], 1e-9)
        started = time.perf_counter()
        key = self.display.show(latest[0], self.vision.latest(), cue, result, self.vision.rates(),
                                wait)
        self.show_s += time.perf_counter() - started
        self.shows += 1
        return key in ("q", "Q")

    def close(self):
        """Close the window and say how long show() took."""
        self.display.close()
        mean = self.show_s / self.shows * 1000 if self.shows else 0.0
        self.say(f"{self.shows} frames shown, {mean:.1f} ms per show() on average")
