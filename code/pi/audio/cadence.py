"""Voice trigger: counts "rock, paper, scissors" and confirms "shoot".

How it works, on 10 ms frames mixed to mono:
    1. Measure the background for the first 0.5 s: the noise floor (RMS, overall
       and in the 100-1000 Hz voice band) and its spectrum. Keep following them:
       quickly when it gets quieter, slowly when it gets louder.
    2. A possible beat starts where the voice-band level rises sharply, even if
       the last word hasn't died away (in a quick chant "scissors" runs straight
       into "shoot"). It only counts as a beat if it then holds within HOLD_DB of
       its peak for MIN_BEAT_MS and sounds like a voice: energy spread over
       harmonics above 200 Hz, not a keyboard thump below it. Once the tempo is
       known, onsets sooner than GAP_FRACTION of a beat are ignored, so
       "pa-per" and "scis-sors" count once.
    3. After 3 beats, a 4th beat that lands near its predicted time is SHOOT if
       the hiss just before it sounds like "sh" (many zero crossings, energy at
       2-5 kHz rather than above 5 kHz), so "paper" on the 4th beat doesn't
       fire. strict_sh=False (--soft-sh) only turns SHOOT down for a clear "s".
    4. A SHOOT is followed by a short lockout, so the end of the word can't
       start a new count.

SHOOT is confirmed MIN_BEAT_MS after the vowel of "shoot" starts.

ShootDetector needs only numpy. Listener runs it live on the PS3 Eye mic with
sounddevice, in the audio callback thread, and puts what it hears on a queue.

Run from the pi/ folder with the venv active:
    python audio/cadence.py                        # live, PS3 Eye found by name
    python audio/cadence.py --device "USB Audio"   # another mic (name substring)
    python audio/cadence.py --record --person p01  # live, and save the raw audio
    python audio/cadence.py --file clip.wav        # offline test on a recording
    python audio/cadence.py --list                 # list audio input devices
"""

import argparse
import queue
import sys
import time
import wave
from collections import deque
from datetime import datetime
from pathlib import Path

import numpy as np

PI = Path(__file__).resolve().parent.parent  # the pi/ folder
REPO = PI.parent
sys.path.insert(0, str(PI))  # so "audio.trigger" imports whether run as a script or imported

# ----------------------------- TUNABLES ------------------------------------
EYE_NAME = "USB Camera"    # how the PS3 Eye's mic is named on the Pi
SAMPLE_RATE = 16000        # PS3 Eye is natively 16 kHz
FRAME_MS = 10              # analysis frame length (one audio block)
CALIBRATE_MS = 500         # initial quiet period to measure the background

VOICE_BAND_HZ = (100, 1000)  # beats are found in this band, where a voice's harmonics are
ONSET_RATIO = 4.0          # a beat can start when the voice-band RMS > its floor * this...
RISE_RATIO = 3.0           # ...and has risen this much (~9.5 dB) from its lowest in RISE_MS
RISE_MS = 80
RELEASE_RATIO = 2.0        # "clearly above the background": floor * this
ABS_MIN_RMS = 0.003        # ignore anything quieter than this (float audio, -1..1)
NOISE_FALL = 0.05          # per frame: floors follow quieter sound quickly (~0.2 s)...
NOISE_RISE = 0.004         # ...and louder sound slowly (~2.5 s), so speech can't raise them
MIN_NOISE = 1e-5           # stops a floor reaching zero in digital silence

MIN_BEAT_MS = 80           # a beat must hold within HOLD_DB of its peak for this long;
HOLD_DB = 9.0              # (laptop tests: words hold >= 100 ms; the voice check below
                           # is what rejects keyboard clicks, which can hold this long)
VOICE_MS = 70              # the start of a beat that must sound like a voice:
LOW_SPLIT_HZ = 200         #   at least VOICE_SHARE_MIN of its 80-1000 Hz energy above
VOICE_SHARE_MIN = 0.2      #   LOW_SPLIT_HZ (a keyboard thump sits below it)...
HARMONICS_MIN = 4          #   ...and this many of the 2nd to HARMONIC_LAST-th harmonics of an
F0_RANGE_HZ = (85, 300)    #   F0_RANGE_HZ pitch that stand HARMONIC_SNR_DB above the
HARMONIC_SNR_DB = 15.0     #   background spectrum (so steady hum can't count) and
HARMONIC_PEAK_DB = 6.0     #   HARMONIC_PEAK_DB above the spectrum halfway between them
HARMONIC_LAST = 8          # the same harmonics are checked for every pitch, low or high
VOICE_NFFT = 2048          # FFT size for that check (~8 Hz resolution)

MIN_GAP_MS = 200           # shortest gap between beats, at any tempo (laptop tests: fewer
                           # second syllables counted; the fastest real words were 270 ms apart)
GAP_FRACTION = 0.6         # once known, ignore onsets sooner than this x the beat gap
RESET_MS = 1500            # forget the count if nobody chants for this long
TIMING_TOL = 0.4           # SHOOT must land within this x the beat gap of its predicted time
LOCKOUT_MS = 800           # ignore all onsets for this long after a SHOOT

BEATS_BEFORE_SHOOT = 3     # rock, paper, scissors
PRE_ROLL_FRAMES = 15       # frames before a beat's onset checked for its "sh" (the "sh"
                           # of "shoot" comes 120-160 ms before its vowel)
SH_MIN_FRAMES = 2          # strict check: "sh"-like frames needed, and more than "s"-like
SH_STRONG_FRAMES = 8       # an on-time 4th beat after this many "sh"-like frames (and more
RELAXED_HARMONICS_MIN = 2  # than "s"-like) needs only this many harmonics: the "sh" vouches
                           # for it when the "oo" is short or weak
S_CLEAR_MIN = 3            # --soft-sh: reject only if this many "s"-like frames outnumber "sh"
ZCR_MIN = 0.25             # zero crossings per sample (vowels ~0.05-0.15, "sh" ~0.3+)
SH_LOW_HZ = 2000           # "sh" has most of its energy between SH_LOW_HZ...
S_SPLIT_HZ = 5000          # ...and S_SPLIT_HZ; "s" has most of its energy above it
SH_RATIO_MIN = 0.5         # fraction of a frame's energy that must be in that band
# ---------------------------------------------------------------------------


def frame_kind(x, window, freqs):
    """Classify one frame as "sh", "s" or "other", and return its features for tuning."""
    zcr = float(np.mean(np.abs(np.diff(np.sign(x)))) / 2.0)
    spec = np.abs(np.fft.rfft(x * window)) ** 2
    total = spec.sum() + 1e-12
    sh = float(spec[(freqs >= SH_LOW_HZ) & (freqs < S_SPLIT_HZ)].sum() / total)
    s = float(spec[freqs >= S_SPLIT_HZ].sum() / total)
    if zcr < ZCR_MIN:
        kind = "other"  # voiced sound (a vowel) or hum
    elif s >= sh and sh + s >= SH_RATIO_MIN:
        kind = "s"      # hiss mostly above S_SPLIT_HZ, as at the start of "scissors"
    elif sh >= SH_RATIO_MIN:
        kind = "sh"
    else:
        kind = "other"
    return kind, zcr, sh, s


class VoiceCheck:
    """Decides whether the start of a beat sounds like a voice, against the background."""

    def __init__(self, sr):
        """Precompute the window, frequency bins and harmonic index tables."""
        n = sr * VOICE_MS // 1000
        self.window = np.hanning(n)
        self.freqs = np.fft.rfftfreq(VOICE_NFFT, 1.0 / sr)
        f = self.freqs
        self.low = (f >= 80) & (f < VOICE_BAND_HZ[1])
        self.high = (f >= LOW_SPLIT_HZ) & (f < VOICE_BAND_HZ[1])
        # One row per candidate pitch: bins of harmonics 2..HARMONIC_LAST and of the points
        # halfway after them.
        f0 = np.arange(F0_RANGE_HZ[0], F0_RANGE_HZ[1], 1.0)[:, None]
        k = np.arange(2, HARMONIC_LAST + 1)[None, :]
        hz = sr / VOICE_NFFT
        self.on = np.round(k * f0 / hz).astype(int)
        self.off = np.round((k + 0.5) * f0 / hz).astype(int)

    def power(self, x):
        """Power spectrum of a VOICE_MS chunk."""
        return np.abs(np.fft.rfft((x - x.mean()) * self.window, VOICE_NFFT)) ** 2 + 1e-20

    def check(self, x, background):
        """Return (voiced, share above LOW_SPLIT_HZ, harmonics found) for a VOICE_MS chunk."""
        S = self.power(x)
        share = float(S[self.high].sum() / S[self.low].sum())
        ls, lb = 10 * np.log10(S), 10 * np.log10(background)
        good = ((ls[self.on] - lb[self.on] >= HARMONIC_SNR_DB)
                & (ls[self.on] - ls[self.off] >= HARMONIC_PEAK_DB))
        harmonics = int(good.sum(axis=1).max())  # best pitch
        return share >= VOICE_SHARE_MIN and harmonics >= HARMONICS_MIN, share, harmonics


class ShootDetector:
    """Counts beats and confirms SHOOT. Feed it frames in time order with process().

    Callbacks, all optional, with times on whatever clock process() is given:
        on_beat(t, n, predicted_shoot)  beat n started at t. predicted_shoot is None
                                        until the tempo is known (for beat 4 it is t).
        on_shoot(t, detected_at)        "shoot" started at about t (its "sh" if heard)
                                        and was confirmed at detected_at.
        on_reject(t, reason)            a possible SHOOT at t was turned down (for tuning).

    strict_sh: SHOOT needs a clear "sh" before it (the default). With False, timing
    decides and the hiss only turns SHOOT down if it is clearly "s"; on the laptop
    tests that also fired on "paper" said as the 4th word.

    recover_missed_beat: also accept SHOOT as the 3rd beat, if it is on time and
    has a clear "sh" (always the strict check), for when one beat was too quiet
    to count. Off by default until checked on recordings.

    rejected_onsets counts possible beats turned down as too short or not voiced.
    """

    def __init__(self, sr, on_beat=None, on_shoot=None, on_reject=None,
                 recover_missed_beat=False, strict_sh=True):
        """Set up an empty detector for audio at sample rate sr."""
        self.sr = sr
        self.frame_len = sr * FRAME_MS // 1000
        self.on_beat = on_beat or (lambda t, n, predicted_shoot: None)
        self.on_shoot = on_shoot or (lambda t, detected_at: None)
        self.on_reject = on_reject or (lambda t, reason: None)
        self.recover_missed_beat = recover_missed_beat
        self.strict_sh = strict_sh
        self.window = np.hanning(self.frame_len)
        self.freqs = np.fft.rfftfreq(self.frame_len, 1.0 / sr)
        self.voice_bins = (self.freqs >= VOICE_BAND_HZ[0]) & (self.freqs < VOICE_BAND_HZ[1])
        self.voice = VoiceCheck(sr)
        self.voice_frames = VOICE_MS // FRAME_MS
        # A beat is decided once it has held long enough for both checks.
        self.beat_frames = max(MIN_BEAT_MS, VOICE_MS) // FRAME_MS
        self.rise_frames = RISE_MS // FRAME_MS

        self.noise = None          # overall noise floor RMS; None while calibrating
        self.voice_noise = None    # voice-band noise floor RMS
        self.background = None     # background power spectrum, for the voice check
        self.calib = []
        self.last_onset = -np.inf
        self.lockout_until = -np.inf
        self.beats = []            # onset times of the beats counted so far
        self.recent = deque(maxlen=max(PRE_ROLL_FRAMES, self.rise_frames, self.voice_frames))
        self.candidate = None      # frames of a possible beat still being checked
        self.rejected_onsets = 0

    def process(self, x, t):
        """Feed one mono frame of frame_len samples whose first sample was captured at time t."""
        if len(x) != self.frame_len:
            raise ValueError(f"expected {self.frame_len} samples, got {len(x)}")
        x = x - x.mean()  # remove any DC offset, which would hide zero crossings
        e = float(np.sqrt(np.mean(x ** 2)))
        spec = np.abs(np.fft.rfft(x * self.window)) ** 2
        v = e * float(np.sqrt(spec[self.voice_bins].sum() / (spec.sum() + 1e-20)))
        frame = (t, x, e, v)  # time, samples, overall RMS, voice-band RMS

        # 1. Background calibration.
        if self.noise is None:
            self.calib.append(frame)
            if len(self.calib) >= CALIBRATE_MS // FRAME_MS:
                self._calibrate()
            self.recent.append(frame)
            return

        # 2. A possible beat: keep checking it, or start one on a sharp rise.
        threshold = max(self.voice_noise * ONSET_RATIO, ABS_MIN_RMS)
        if self.candidate is not None:
            self._grow_candidate(frame)
        elif v > threshold and len(self.recent) >= self.rise_frames:
            lowest = min(f[3] for f in list(self.recent)[-self.rise_frames:])
            if (v >= RISE_RATIO * lowest and t >= self.lockout_until
                    and t - self.last_onset >= self._min_gap()):
                self.candidate = {"pre": list(self.recent)[-PRE_ROLL_FRAMES:],
                                  "frames": [frame], "peak": v}

        # 3. Quiet frames update the floors (fast down, slow up) and the background spectrum.
        if e <= self.noise * ONSET_RATIO:
            self.noise = self._follow(self.noise, e)
        if v <= threshold:
            self.voice_noise = self._follow(self.voice_noise, v)
        self.recent.append(frame)
        last = list(self.recent)[-self.voice_frames:]
        if self.candidate is None and all(f[3] <= threshold for f in last):
            S = self.voice.power(np.concatenate([f[1] for f in last]))
            rate = NOISE_FALL * 4 if S.sum() < self.background.sum() else NOISE_FALL
            self.background += rate * (S - self.background)

    @staticmethod
    def _follow(floor, level):
        """Move a floor towards level: quickly if quieter, slowly if louder."""
        rate = NOISE_FALL if level < floor else NOISE_RISE
        return max(floor + rate * (level - floor), MIN_NOISE)

    def _calibrate(self):
        """Set the floors and background spectrum from the calibration frames."""
        self.noise = max(float(np.median([f[2] for f in self.calib])), MIN_NOISE)
        self.voice_noise = max(float(np.median([f[3] for f in self.calib])), MIN_NOISE)
        n = self.voice_frames
        chunks = [np.concatenate([f[1] for f in self.calib[i:i + n]])
                  for i in range(0, len(self.calib) - n + 1, 2)]
        self.background = np.mean([self.voice.power(c) for c in chunks], axis=0)

    def _mean_gap(self):
        """Mean time between the beats counted so far, or None with fewer than 2."""
        return float(np.mean(np.diff(self.beats))) if len(self.beats) >= 2 else None

    def _min_gap(self):
        """Shortest allowed time between beats, in seconds."""
        gap = self._mean_gap()
        return MIN_GAP_MS / 1000 if gap is None else max(MIN_GAP_MS / 1000, GAP_FRACTION * gap)

    def _grow_candidate(self, frame):
        """Add a frame to the possible beat; confirm it once it has held long enough."""
        c = self.candidate
        c["frames"].append(frame)
        c["peak"] = max(c["peak"], frame[3])
        held = (frame[3] >= c["peak"] * 10 ** (-HOLD_DB / 20)
                and frame[3] >= self.voice_noise * RELEASE_RATIO)
        if not held:
            self._drop_candidate(f"too short ({(len(c['frames']) - 1) * FRAME_MS} ms, a click?)")
        elif len(c["frames"]) >= self.beat_frames:
            chunk = np.concatenate([f[1] for f in c["frames"][:self.voice_frames]])
            voiced, share, harmonics = self.voice.check(chunk, self.background)
            if not voiced and self._strong_sh_shoot(c):
                voiced = share >= VOICE_SHARE_MIN and harmonics >= RELAXED_HARMONICS_MIN
            if voiced:
                self.candidate = None
                self._beat(c, detected_at=frame[0] + FRAME_MS / 1000)
            else:
                self._drop_candidate(f"not voiced ({share:.0%} above {LOW_SPLIT_HZ} Hz, "
                                     f"{harmonics} harmonics)")

    def _strong_sh_shoot(self, c):
        """Is this possible beat an on-time 4th beat with a strong "sh" just before it?"""
        if len(self.beats) != BEATS_BEFORE_SHOOT or not self._on_time(c["frames"][0][0]):
            return False
        sh_times, n_s, _ = self._hiss(c["pre"])
        return len(sh_times) >= SH_STRONG_FRAMES and len(sh_times) > n_s

    def _hiss(self, frames):
        """Times of the "sh"-like frames, the number of "s"-like ones, and all frame kinds."""
        # Only frames clearly above the background say anything about the hiss.
        loud = [(t, x) for t, x, e, _ in frames if e >= self.noise * RELEASE_RATIO]
        kinds = [(t,) + frame_kind(x, self.window, self.freqs) for t, x in loud]
        sh_times = [k[0] for k in kinds if k[1] == "sh"]
        return sh_times, sum(k[1] == "s" for k in kinds), kinds

    def _drop_candidate(self, reason):
        """Turn down a possible beat; report it if it would have been SHOOT."""
        t = self.candidate["frames"][0][0]
        self.candidate = None
        self.rejected_onsets += 1
        if len(self.beats) == BEATS_BEFORE_SHOOT and self._on_time(t):
            self.on_reject(t, f"not a beat: {reason}")

    def _on_time(self, t):
        """Is t within TIMING_TOL of the next predicted beat?"""
        gap = self._mean_gap()
        return gap is not None and abs(t - (self.beats[-1] + gap)) <= TIMING_TOL * gap

    def _beat(self, c, detected_at):
        """Count a confirmed beat, and decide SHOOT if it could be one."""
        t = c["frames"][0][0]
        if self.beats and (t - self.beats[-1]) * 1000 > RESET_MS:
            self.beats = []  # nobody chanted for a while: start counting again
        n = len(self.beats) + 1

        # A possible SHOOT is beat 4 (or beat 3 with recovery on) and must be on time.
        might_be_shoot = n == BEATS_BEFORE_SHOOT + 1 or (
            self.recover_missed_beat and n == BEATS_BEFORE_SHOOT)
        if might_be_shoot and not self._on_time(t):
            might_be_shoot = False
            if n == BEATS_BEFORE_SHOOT + 1:
                off_by = t - (self.beats[-1] + self._mean_gap())
                self.on_reject(t, f"off the beat by {off_by * 1000:+.0f} ms")
                self.beats, n = [], 1  # the chant broke: count this as a new beat 1

        self.beats.append(t)
        self.last_onset = t
        gap = self._mean_gap()
        predicted = None if gap is None else t + (BEATS_BEFORE_SHOOT + 1 - n) * gap
        self.on_beat(t, n, predicted)
        if might_be_shoot:
            self._check_shoot(c["pre"] + c["frames"], strict=self.strict_sh
                              or n == BEATS_BEFORE_SHOOT, detected_at=detected_at)

    def _check_shoot(self, frames, strict, detected_at):
        """Decide SHOOT from the hiss around an on-time beat; fire on_shoot or on_reject."""
        onset = self.beats[-1]
        sh_times, n_s, kinds = self._hiss(frames)
        n_sh = len(sh_times)
        if strict:
            ok = n_sh >= SH_MIN_FRAMES and n_sh > n_s
        else:
            ok = not (n_s >= S_CLEAR_MIN and n_s > n_sh)  # only a clear "s" says no

        if ok:
            self.beats = []
            self.lockout_until = detected_at + LOCKOUT_MS / 1000
            self.on_shoot(sh_times[0] if sh_times else onset, detected_at)
            return

        if kinds:  # mean features of the loud frames, to help tune the thresholds
            zcr, sh, s = np.mean([k[2:] for k in kinds], axis=0)
            features = f"; mean zcr {zcr:.2f}, 2-5 kHz {sh:.2f}, >5 kHz {s:.2f}"
        else:
            features = ""
        what = "not sh" if strict else "clearly s"
        self.on_reject(onset, f"{what} ({n_sh} sh-like, {n_s} s-like of {len(kinds)} loud "
                              f"frames{features})")
        # Keep the last 3 beats, so the next on-time beat can be SHOOT.
        self.beats = self.beats[-BEATS_BEFORE_SHOOT:]


class Listener:
    """Runs a ShootDetector live on the PS3 Eye mic, in sounddevice's callback thread.

    What it hears goes on self.events as tuples, timed with time.monotonic() (the
    same clock as vision.capture.Camera):
        ("beat", t, n, predicted_shoot)
        ("shoot", t, detected_at)
        ("reject", t, reason)
    The callbacks only put items on the queue, so the audio thread is never held up.
    With keep_raw=True every raw block also goes on self.raw (for --record).
    """

    def __init__(self, device_name="USB Camera", fallback_index=None,
                 recover_missed_beat=False, keep_raw=False, fallback_to_default=False,
                 strict_sh=True):
        """Find the mic and set up the detector. Call start() to begin listening.

        With fallback_to_default=True, a missing device_name (e.g. no PS3 Eye on a
        laptop) falls back to the system's default input and sets used_default.
        """
        import sounddevice as sd  # imported here so --file works with numpy only
        from audio.trigger import find_input_device
        self._sd = sd
        self.used_default = False
        try:
            self.device = find_input_device(device_name, fallback_index)
        except RuntimeError:
            if not fallback_to_default:
                raise
            self.device = sd.default.device[0]  # -1 if the system has no default input
            if self.device is None or self.device < 0:
                raise RuntimeError(f"No input device matching {device_name!r} "
                                   "and no default input device") from None
            self.used_default = True
        info = sd.query_devices(self.device)
        self.name = info["name"]
        # Use up to 4 channels: the PS3 Eye has 4, a plain USB mic may have 1.
        self.channels = min(4, info["max_input_channels"])
        self.events = queue.Queue()
        self.raw = queue.Queue() if keep_raw else None
        self.detector = ShootDetector(
            SAMPLE_RATE,
            on_beat=lambda t, n, predicted: self.events.put(("beat", t, n, predicted)),
            on_shoot=lambda t, detected_at: self.events.put(("shoot", t, detected_at)),
            on_reject=lambda t, reason: self.events.put(("reject", t, reason)),
            recover_missed_beat=recover_missed_beat, strict_sh=strict_sh)
        self.blocks = 0      # audio blocks received (100 per second if none are lost)
        self.overflows = 0   # blocks flagged by PortAudio as coming after dropped audio
        self._stream = None

    def _callback(self, indata, frames, time_info, status):
        """Called by sounddevice for every 10 ms block: timestamp it and run the detector."""
        now = time.monotonic()
        self.blocks += 1
        if status.input_overflow:
            self.overflows += 1
        # How long ago was this block's first sample captured? PortAudio gives both
        # times on its own clock, so their difference carries over to time.monotonic().
        ago = time_info.currentTime - time_info.inputBufferAdcTime
        if not 0 < ago < 0.5:  # some drivers report 0 for both: estimate from the latency
            ago = frames / SAMPLE_RATE + self._stream.latency
        if self.raw is not None:
            self.raw.put(indata.copy())
        self.detector.process(indata.mean(axis=1), now - ago)

    def start(self):
        """Open the input stream (low latency, callback mode) and start listening."""
        self._stream = self._sd.InputStream(
            device=self.device, channels=self.channels, samplerate=SAMPLE_RATE,
            blocksize=self.detector.frame_len, dtype="float32", latency="low",
            callback=self._callback)
        self._stream.start()

    def stop(self):
        """Stop listening and close the stream."""
        if self._stream is not None:
            self._stream.stop()
            self._stream.close()
            self._stream = None

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, *exc):
        self.stop()


# ----------------------------- command line --------------------------------
def describe(event, t0):
    """Return one printable line for a queue event, with times relative to t0."""
    kind, t = event[0], event[1] - t0
    if kind == "beat":
        predicted = event[3]
        when = "" if predicted is None else f", SHOOT expected at {predicted - t0:.3f}s"
        return f"[{t:7.3f}s] beat {event[2]}{when}"
    if kind == "shoot":
        delay = (event[2] - event[1]) * 1000
        return f"[{t:7.3f}s] >>> SHOOT (confirmed {delay:.0f} ms after the 'sh' started)"
    return f"[{t:7.3f}s] not SHOOT: {event[2]}"


def confirm_consent(person):
    """Ask for consent before recording; exit if it isn't given (as in tools/record_pi.py)."""
    answer = input(f"Does {person} consent to having their voice recorded "
                   "for this project? (y/n): ")
    if answer.strip().lower() != "y":
        print("No consent given - exiting without recording.")
        sys.exit(0)


def run_file(path, recover_missed_beat, strict_sh=True):
    """Run the detector over a 16-bit WAV file and print what it hears."""
    with wave.open(path, "rb") as w:
        sr, ch, width = w.getframerate(), w.getnchannels(), w.getsampwidth()
        raw = w.readframes(w.getnframes())
    if width != 2:
        sys.exit("Only 16-bit PCM WAV supported.")
    audio = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    audio = audio.reshape(-1, ch).mean(axis=1)  # mix to mono, as the live mode does
    print(f"[file] {path}: {sr} Hz, {ch} ch, {len(audio) / sr:.2f}s")

    events = []
    det = ShootDetector(sr, recover_missed_beat=recover_missed_beat, strict_sh=strict_sh,
                        on_beat=lambda t, n, p: events.append(("beat", t, n, p)),
                        on_shoot=lambda t, at: events.append(("shoot", t, at)),
                        on_reject=lambda t, why: events.append(("reject", t, why)))
    n = det.frame_len
    for i in range(0, len(audio) - n + 1, n):  # times are seconds from the file start
        det.process(audio[i:i + n], i / sr)
    print(f"[calib] noise floor RMS = {det.noise:.5f}" if det.noise else "[calib] file too short")
    for event in events:
        print(describe(event, 0.0))
    print(f"[file] {sum(e[0] == 'beat' for e in events)} beats, "
          f"{sum(e[0] == 'shoot' for e in events)} SHOOTs; {det.rejected_onsets} possible beats "
          "turned down as too short or not voiced")


def to_int16(block):
    """Convert a float32 block (-1..1) to 16-bit PCM bytes for the WAV file."""
    return np.round(np.clip(block, -1.0, 1.0) * 32767).astype("<i2").tobytes()


def run_live(args):
    """Listen on the mic, print beats and SHOOTs, and optionally record the raw audio."""
    if args.record:
        confirm_consent(args.person)  # before the mic is opened
    # Without --device, look for the PS3 Eye and fall back to the default mic if it's
    # missing (e.g. testing on a laptop). A device asked for by name must exist.
    listener = Listener(args.device or EYE_NAME, recover_missed_beat=args.recover_missed_beat,
                        keep_raw=args.record, fallback_to_default=args.device is None,
                        strict_sh=not args.soft_sh)
    if listener.used_default:
        print(f"[warn] PS3 Eye (no input device named {EYE_NAME!r}) not found - "
              f"using the default input instead: {listener.name}")
    print(f"[live] {listener.name} | {listener.channels} ch @ {SAMPLE_RATE} Hz | Ctrl+C to stop")

    wav, path = None, None
    if args.record:
        folder = Path(args.out) / args.person
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"voice_{datetime.now():%Y%m%d-%H%M%S}.wav"
        wav = wave.open(str(path), "wb")
        wav.setnchannels(listener.channels)  # keep every mic channel, not just the mix
        wav.setsampwidth(2)
        wav.setframerate(SAMPLE_RATE)
        print(f"[record] saving to {path}")

    print(f"[live] stay quiet for {CALIBRATE_MS} ms while calibrating...")
    t0 = time.monotonic()
    floor_shown, overflows_shown = False, 0
    try:
        with listener:
            try:
                while True:
                    try:
                        print(describe(listener.events.get(timeout=0.1), t0))
                    except queue.Empty:
                        pass
                    while wav is not None and not listener.raw.empty():
                        wav.writeframes(to_int16(listener.raw.get()))
                    if not floor_shown and listener.detector.noise is not None:
                        print(f"[calib] noise floor RMS = {listener.detector.noise:.5f}")
                        floor_shown = True
                    if listener.overflows > overflows_shown:
                        overflows_shown = listener.overflows
                        print(f"[warn] input overflow (dropped audio), {overflows_shown} so far")
            except KeyboardInterrupt:
                print("\nstopped.")
    finally:
        if wav is not None:
            while not listener.raw.empty():  # blocks that arrived just before the stream stopped
                wav.writeframes(to_int16(listener.raw.get()))
            seconds = wav.getnframes() / SAMPLE_RATE
            wav.close()
            gaps = (f"; {listener.overflows} overflows, so the file has gaps"
                    if listener.overflows else "")
            print(f"[record] saved {seconds:.1f}s to {path}{gaps}")


def list_devices():
    """Print the audio input devices; * marks the default one."""
    import sounddevice as sd
    default = sd.default.device[0]
    for i, d in enumerate(sd.query_devices()):
        if d["max_input_channels"] > 0:
            # Windows lists each mic once per host API (MME, WASAPI, ...), so show which.
            api = sd.query_hostapis(d["hostapi"])["name"]
            print(f"{i:3d}{'*' if i == default else ' '} {d['name']}  "
                  f"({d['max_input_channels']} ch, {d['default_samplerate']:.0f} Hz, {api})")


def main():
    """Parse the command line and run the chosen mode."""
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--file", help="16-bit WAV file to analyse offline (numpy only)")
    ap.add_argument("--device",
                    help="substring of the input device name (default: the PS3 Eye, "
                         "or the default mic if it isn't plugged in)")
    ap.add_argument("--list", action="store_true", help="list input devices")
    ap.add_argument("--record", action="store_true",
                    help="also save the raw audio as a WAV (asks for consent first)")
    ap.add_argument("--person", help="participant ID for --record, e.g. p01")
    ap.add_argument("--out", default=str(REPO / "data" / "raw"),
                    help="output root folder for --record (default data/raw)")
    ap.add_argument("--recover-missed-beat", action="store_true",
                    help="also accept SHOOT as beat 3 if one beat was missed (experimental)")
    ap.add_argument("--soft-sh", action="store_true",
                    help="timing decides SHOOT and only a clear 's' turns it down (default: "
                         "SHOOT must start with a clear 'sh')")
    args = ap.parse_args()
    if args.record and not args.person:
        ap.error("--record needs --person")
    if args.record and args.file:
        ap.error("--record works in live mode only")

    if args.list:
        list_devices()
    elif args.file:
        run_file(args.file, args.recover_missed_beat, not args.soft_sh)
    else:
        run_live(args)


if __name__ == "__main__":
    main()
