"""The beat cue (main.py --cue): what the player sees and hears as a round goes.

Game calls it: one big line on its own for each beat it counts (ROCK, PAPER,
SCISSORS) and for SHOOT! once the clock reaches the predicted SHOOT time, each
followed by the terminal bell (\\a), so a beep plays (over SSH, on the laptop).
With the metronome, whose times are known, READY comes the same way two beats
before each beat 1.
When the hand is sent its throw, nothing is printed (thrown() only remembers the
move, for the OLED's sake: it shows it). Once the result is judged, one line in
plain words:

    YOU: rock   HAND: paper   -> HAND WINS

(or NO RESULT and why, if the round ended without one). It only prints, flushed
at once and never waiting, so the game loop isn't delayed; main.py --quiet hides
the log lines but not these. It also remembers them for the camera window
(main.py --show): current() is the big word while it is current, result_line
the last round's result. With out=None it only remembers (--show with --cue off).

The game has one cue; combine() makes one of several (main.py: the cue line and
the OLED on the robot, display/screen.py), each getting every event.
"""

from clock import Clock

WORDS = {1: "ROCK", 2: "PAPER", 3: "SCISSORS"}
VERDICTS = {"win": "HAND WINS", "lose": "YOU WIN", "draw": "DRAW"}  # the result is the hand's
WIDTH = 50        # of the big lines
CUE_HOLD_S = 1.0  # current(): a big word is current for at most this long


def show(line):
    print(line, flush=True)  # flushed, so it shows now even when the output is piped


def big(word, bell=True):
    """word as a big cue line, with the bell: "==  R O C K  ==" (WIDTH wide) + \\a."""
    return f"  {' '.join(word)}  ".center(WIDTH, "=") + ("\a" if bell else "")


class Cue:
    def __init__(self, out=show, clock=None):
        self.out, self.clock = out, clock or Clock()
        self.word = self.word_until = None  # the last big word, and until when it is current
        self.result_line = None             # the last round's result line
        self.status_text = None             # --start fist/duel: "Make a fist", ... or None
        self.hand_move = None               # the throw the hand was last sent
        self.match_result = None            # --first-to: (winner, hand, human), the last

    def current(self):
        """The big word while it is current: from its cue until the next cue line (the
        next word, or the round's result), at most CUE_HOLD_S (READY: until beat 1).
        Otherwise the status ("Make a fist", ...), or None."""
        if self.word is None or self.clock.now() > self.word_until:
            return self.status_text
        return self.word

    def status(self, text):
        """--start fist/duel: the state, as a big line (no bell) shown until the next;
        None clears it (the count has begun)."""
        if text is not None and text != self.status_text:
            self._print(big(text.upper(), bell=False))
        self.status_text = text

    def ready(self, beat_1):
        """The next round's beat 1 comes at beat_1 (known with the metronome): READY."""
        self._big("READY", until=beat_1)

    def beat(self, n):
        """Beat 1, 2 or 3: ROCK, PAPER or SCISSORS."""
        self._big(WORDS[n])

    def shoot(self):
        self._big("SHOOT!")

    def thrown(self, move):
        """The hand was sent its throw (again, after a revision). Not printed."""
        self.hand_move = move

    def match_over(self, winner, hand, human, hold_s):
        """--first-to: the match is over ("hand" or "human" won it, hand-human), and
        the next one starts in hold_s. Not printed: the log's MATCH line says it."""
        self.match_result = (winner, hand, human)

    def result(self, human, hand, result):
        """human: the throw the judge saw (None if it couldn't tell); hand: the move
        thrown; result: the round's result, the hand's (win, lose, draw or unclear)."""
        verdict = VERDICTS.get(result, "NO RESULT (your throw wasn't clear)")
        self._result(f"YOU: {human or '?'}   HAND: {hand}   -> {verdict}")

    def cancelled(self, why):
        """The round ended without a result."""
        self._result(f"NO RESULT: {why}")

    def _big(self, word, until=None):
        self.word = word
        self.word_until = self.clock.now() + CUE_HOLD_S if until is None else until
        self._print(big(word))

    def _result(self, line):
        if self.word != "READY":  # a late result doesn't end the next round's READY
            self.word = None
        self.result_line = line
        self._print(line)

    def _print(self, line):
        if self.out is not None:
            self.out(line)


def combine(*cues):
    """The cues given (None for one that isn't there) as the game's one cue: None if
    there are none, the one if there is one, else Cues of them."""
    cues = [cue for cue in cues if cue is not None]
    return None if not cues else cues[0] if len(cues) == 1 else Cues(cues)


class Cues:
    """Several cues as one: each of the game's cue events goes to every one, in order."""

    def __init__(self, cues):
        self.cues = list(cues)

    def status(self, text):
        self._each("status", text)

    def ready(self, beat_1):
        self._each("ready", beat_1)

    def beat(self, n):
        self._each("beat", n)

    def shoot(self):
        self._each("shoot")

    def thrown(self, move):
        self._each("thrown", move)

    def match_over(self, winner, hand, human, hold_s):
        self._each("match_over", winner, hand, human, hold_s)

    def result(self, human, hand, result):
        self._each("result", human, hand, result)

    def cancelled(self, why):
        self._each("cancelled", why)

    def _each(self, event, *args):
        for cue in self.cues:
            getattr(cue, event)(*args)
