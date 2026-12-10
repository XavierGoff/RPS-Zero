"""Play rock-paper-scissors: hear the chant, read the throw, move the hand.

Run from the repo root with the venv active:
    python pi/main.py --audio file data/laptop_audio/p00/voice_20261111-190512.wav \\
        --vision-mode scripted                         # replay a recording, scripted human
    python pi/main.py --vision-mode keyboard           # live mic; press r/p/s around SHOOT
    python pi/main.py --vision real --hand real        # on the Pi, once the real parts exist
    python pi/main.py --vision real --beats metronome --show   # with the camera window (q stops)
    python pi/main.py --vision real --beats metronome --stream # the same, in a laptop browser
    python pi/main.py --vision real --play-test --person p01
        # score the camera: after each round, type what you threw (control/play_test.py)
    python pi/main.py --vision real --glove live --glove-pid p01
        # decide from the camera and p01's sensor glove together (fusion.py)
    python pi/main.py --vision off --glove fake        # no camera: the glove decides and judges
    python pi/main.py --beats imu-fake                 # beats from (fake) arm pumps, no mic
    python pi/main.py --beats metronome --bpm 100      # the hand counts the rounds itself
    python pi/main.py --beats metronome --quiet        # only the cue (ROCK ... SHOOT!) and results
    python pi/main.py --start duel --beats imu --glove live --glove-pid g01
        # the human beckons, palm up; the hand beckons back; each fist starts a count
    python pi/main.py --hand real --beats metronome --oled ssd1306
        # the state, ROCK ... SHOOT!, the result and the score on the robot's OLED
    bash deploy/run_demo.sh
        # the demo the robot plays on boot (deploy/README.md): --wait-for-hardware
        # shows NO GLOVE / NO HAND on the OLED until they answer

SIGTERM (systemctl stop, a shutdown) stops the game as Ctrl+C does: the hand goes
to REST and relaxes, the OLED goes off, the CSV is closed.

Each part is chosen with a flag. The real ones are only imported when their flag
asks for them, so swapping a real part in means writing its file and passing the
flag - never editing this one. Settings are in config.py.
"""

import argparse
import dataclasses
import random
import signal
import sys
import time
from datetime import datetime
from pathlib import Path

PI = Path(__file__).resolve().parent
REPO = PI.parent
sys.path.insert(0, str(PI))  # so "control.x", "vision.x" and "audio.x" import from anywhere

from clock import Clock  # noqa: E402
from config import CONFIG  # noqa: E402
from control.cue import Cue, combine  # noqa: E402
from control.decision import make_policy  # noqa: E402
from control.round_log import RoundLog  # noqa: E402
from control.state_machine import Game, run  # noqa: E402

DEMO_SCRIPT = PI / "vision" / "scripts" / "demo_190512.csv"
RETRY_S = 3.0  # --wait-for-hardware: look for a missing device again this often
GLOVE_BUS = 2  # the glove's own I2C bus (Pi pins 7 SDA, 29 SCL; dtoverlay=i2c2-pi5,pins_4_5). The PCA9685 stays on bus 1


class Missing(SystemExit):
    """A device that isn't there. Uncaught, it stops main.py with its message, as
    sys.exit() does; with --wait-for-hardware, need() looks again every RETRY_S."""


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--vision", choices=["fake", "real", "off"], default="fake",
                    help="gesture recogniser; 'off' plays from the glove alone (needs --glove). "
                         "Default: fake")
    ap.add_argument("--vision-mode", choices=["random", "keyboard", "scripted"], default="random",
                    help="FakeVision mode (default: random)")
    ap.add_argument("--vision-script", default=str(DEMO_SCRIPT),
                    help="CSV for --vision-mode scripted (default: the demo script that matches "
                         "voice_20261111-190512.wav)")
    ap.add_argument("--hand", choices=["fake", "real"], default="fake",
                    help="robotic hand (default: fake)")
    ap.add_argument("--beats", choices=["audio", "imu", "imu-fake", "metronome"],
                    default="audio",
                    help="where the beats and SHOOT come from: 'audio' (the chant, see "
                         "--audio), 'imu' (arm pumps on the MPU-6500, glove/imu_beats.py), "
                         "'imu-fake' (a fake IMU pumping on y every 0.5 s) or 'metronome' "
                         "(the hand counts the rounds, control/metronome.py). Default: audio")
    ap.add_argument("--bpm", type=float,
                    help="--beats metronome: beats per minute (default 120)")
    ap.add_argument("--round-gap-s", type=float,
                    help="--beats metronome: seconds from SHOOT to the next beat 1 (default 3.0)")
    ap.add_argument("--audio", nargs="+", metavar="SOURCE",
                    help="--beats audio: 'live' (PS3 Eye mic, or the default mic) or "
                         "'file PATH' (replay a 16-bit WAV in real time). Default: live")
    ap.add_argument("--policy", choices=["hold", "fixed"], default=CONFIG.policy,
                    help=f"decision policy (default: {CONFIG.policy})")
    ap.add_argument("--play-test", action="store_true",
                    help="after each round, show the camera's guess, ask what you threw, and "
                         "log it to results/play_test_<date>.csv; totals on Ctrl+C")
    ap.add_argument("--person", help="--play-test: participant ID, e.g. p01")
    ap.add_argument("--glove", choices=["off", "fake", "live"], default="off",
                    help="the opponent's sensor glove, fused with the camera (fusion.py): "
                         "'fake' plays throws by itself, 'live' reads the ADS1115 "
                         "(default: off)")
    ap.add_argument("--glove-pid",
                    help="--glove: whose calibration to use (data/glove_calib/<pid>.json, "
                         "from tools/glove_live.py calibrate). Needed for live; without it "
                         "the fake glove uses its own volts")
    ap.add_argument("--judge", choices=["auto", "camera", "glove", "fused"], default="auto",
                    help="who judges the human's throw for the result: the camera, the glove "
                         "alone, or both fused (fusion.py). 'auto': the glove with --vision "
                         "off, fused with a camera and a glove, else the camera. Default: auto")
    ap.add_argument("--cue", choices=["on", "off"],
                    help="show ROCK, PAPER and SCISSORS big, with a beep, on each beat the game "
                         "counts, SHOOT! at the predicted SHOOT time, and the result after each "
                         "round (control/cue.py). Default: on with --beats metronome, else off")
    ap.add_argument("--count-start", choices=["lift", "immediate"], default="lift",
                    help="--beats imu with --start fist/duel: after the fist, beat 1 is the "
                         "first pump after the arm is lifted (lift: a small dip before the "
                         "lift is ignored; with no lift within listen_timeout_ms, the first "
                         "dip, as immediate), or the first dip at all (immediate, the old "
                         "way). Default: lift")
    ap.add_argument("--first-to", type=int, default=0, metavar="N",
                    help="play matches: the first to win N rounds (draws and rounds without "
                         "a result don't count) wins the match. The hand won: YOU LOSE on the "
                         "OLED and the hand's dismiss(); the human won: YOU WIN, ...REMATCH. "
                         "Then 0-0, from the start again (CHALLENGE ME with --start duel). "
                         "Default: 0, no matches: the rounds go on")
    ap.add_argument("--start", choices=["duel", "fist", "now"], default="now",
                    help="how a round starts. duel: the human beckons the hand, palm up "
                         "(glove/beckon.py), the hand beckons back, then a fist held 0.3 s "
                         "starts each count; fist: straight to the fist; now: the first beat, "
                         "as always (default). duel and fist need --glove live; duel also the "
                         "glove's IMU and its palm calibration (tools/calibrate_palm.py)")
    ap.add_argument("--oled", choices=["ssd1306", "sh1106", "off"], default="off",
                    help="show the game on the robot's 128x64 I2C OLED (bus 1, 0x3C, beside the "
                         "PCA9685), with this controller: the state, ROCK ... SHOOT!, the result "
                         "and the score (display/screen.py). Without the screen it warns once "
                         "and plays on. Check the wiring first: tools/oled_test.py. Default: off")
    ap.add_argument("--wait-for-hardware", action="store_true",
                    help="if the glove (bus 2) or the PCA9685 (bus 1) isn't there at the start, "
                         "show NO GLOVE / NO HAND on the OLED and in the log and look again "
                         f"every {RETRY_S:g} s instead of stopping (for starting on boot: "
                         "deploy/). The OLED says BOOTING until then")
    ap.add_argument("--quiet", action="store_true",
                    help="hide the log lines, so only the cue, the results and errors show")
    ap.add_argument("--stream", action="store_true",
                    help="--vision real: serve what --show draws at http://<pi>:8000 for a "
                         "browser (vision/stream.py), instead of a window; no screen needed")
    ap.add_argument("--show", action="store_true",
                    help="--vision real: a camera window with the model's reading, the cue and "
                         "the last result (vision/display.py); q in it stops the game. Needs a "
                         "screen: the Pi's desktop, or DISPLAY=:0 over SSH")
    args = ap.parse_args()
    if (args.show or args.stream) and args.vision != "real":
        ap.error(f"--{'show' if args.show else 'stream'} shows the camera, so it needs "
                 "--vision real")
    if args.show and args.stream:
        ap.error("--show and --stream are two ways to see the same picture: choose one "
                 "(--stream needs no screen)")
    if args.show:
        from vision.display import has_screen
        if not has_screen():
            ap.error("--show needs a screen, and there is none here (no DISPLAY or "
                     "WAYLAND_DISPLAY): run it on the Pi's desktop, or over SSH with "
                     "DISPLAY=:0 python pi/main.py ...")
    if args.start != "now" and args.glove != "live":
        ap.error(f"--start {args.start} needs the glove, which reads the fist: add "
                 "--glove live --glove-pid <pid>")
    args.cue = args.cue or ("on" if args.beats == "metronome" or args.start != "now" else "off")
    if args.quiet and args.cue == "off":
        ap.error("--quiet hides everything but the cue, and the cue is off: add --cue on")
    if args.audio is not None and args.beats != "audio":
        ap.error("--audio is only used with --beats audio")
    args.audio = args.audio or ["live"]
    if (args.bpm is not None or args.round_gap_s is not None) and args.beats != "metronome":
        ap.error("--bpm and --round-gap-s are only used with --beats metronome")
    if args.first_to < 0:
        ap.error("--first-to: N is how many rounds win a match (0: no matches), not "
                 f"{args.first_to}")
    args.bpm = 120.0 if args.bpm is None else args.bpm
    args.round_gap_s = 3.0 if args.round_gap_s is None else args.round_gap_s
    if args.bpm <= 0:
        ap.error("--bpm must be more than 0")
    if args.beats == "metronome" and args.round_gap_s <= min_round_gap_s(args.hand):
        ap.error(f"--round-gap-s {args.round_gap_s:g} is too short: the next beat 1 would "
                 f"come while the last result is still showing. Use more than "
                 f"{min_round_gap_s(args.hand):g} s")
    if args.beats == "metronome":
        from control.metronome import READY_BEATS
        ready_s = READY_BEATS * 60 / args.bpm
        if args.round_gap_s < ready_s:
            ap.error(f"--round-gap-s {args.round_gap_s:g} is too short at {args.bpm:g} bpm: READY "
                     f"comes {READY_BEATS} beats ({ready_s:g} s) before beat 1, after the last "
                     f"SHOOT. Use at least {ready_s:g} s")
    if args.audio != ["live"] and not (len(args.audio) == 2 and args.audio[0] == "file"):
        ap.error("--audio must be 'live' or 'file PATH'")
    if args.play_test and not args.person:
        ap.error("--play-test needs --person, e.g. --person p01")
    if args.person and not args.play_test:
        ap.error("--person is only used with --play-test")
    if args.play_test and args.vision == "fake" and args.vision_mode == "keyboard":
        ap.error("--play-test asks you to type your throw, so it can't share the keyboard "
                 "with --vision-mode keyboard")
    if args.glove == "live" and not args.glove_pid:
        ap.error("--glove live needs --glove-pid, e.g. --glove-pid p01 (calibrate first: "
                 "python tools/glove_live.py calibrate --pid p01)")
    if args.glove_pid and args.glove == "off":
        ap.error("--glove-pid is only used with --glove fake or --glove live")
    add_glove = "add --glove fake, or --glove live --glove-pid p01"
    if args.vision == "off" and args.glove == "off":
        ap.error(f"--vision off leaves nothing to see the throw: {add_glove}")
    if args.judge == "auto":
        args.judge = ("glove" if args.vision == "off" else
                      "fused" if args.glove != "off" else "camera")
    if args.judge in ("glove", "fused") and args.glove == "off":
        ap.error(f"--judge {args.judge} needs a glove: {add_glove}")
    if args.judge in ("camera", "fused") and args.vision == "off":
        ap.error(f"--judge {args.judge} needs a camera, but --vision is off: "
                 "use --judge glove (or auto)")
    return args


def min_round_gap_s(hand):
    """How long RESULT can last after SHOOT: a throw finishes at most deadline_ms + the
    slowest move after SHOOT, and the result is held result_hold_ms after that."""
    if hand == "real":
        from control.real_hand import MOVE_TIME_S as move_s
    else:
        move_s = CONFIG.fake_move_s
    return (CONFIG.deadline_ms + CONFIG.result_hold_ms) / 1000 + max(move_s.values())


def beat_interval_s(args):
    """The beat interval when the beat source knows it (the metronome), else None: the
    game then measures it from one beat to the next."""
    return 60 / args.bpm if args.beats == "metronome" else None


def make_hand(args, config, clock, say):
    """The hand. The real one's PCA9685 is looked for now, so a missing board stops
    main.py here (or is waited for, need()), not once the game has begun."""
    if args.hand == "real":
        from control.real_hand import STAGGER_MS, RealHand
        from control.servo_hand import ServoHand
        servos = ServoHand(stagger_ms=STAGGER_MS, say=say)  # RuntimeError: nothing at 0x40
        if servos.driver.dry_run and args.wait_for_hardware:
            raise Missing("no PCA9685 to drive here (no smbus2 or no /dev/i2c-1, see above)")
        return RealHand(servos, say=say)
    from control.fake_hand import FakeHand
    return FakeHand(config, clock, say)


def make_screen(driver, clock, config, say):
    """--oled: the game on the robot's OLED (display/screen.py), or None, after one
    warning, if there is no screen to show it on."""
    try:
        from display.oled import Oled
        from display.screen import GameScreen
    except ImportError as e:  # no Pillow
        say(f"{e}; carrying on without the OLED (pip install pillow)")
        return None
    oled = Oled(driver, say=say)
    if not oled.found:
        return None
    return GameScreen(oled, clock, result_s=config.result_hold_ms / 1000)


def make_vision(args, config, clock, say):
    if args.vision == "off":
        from vision.no_vision import NoVision
        return NoVision()
    if args.vision == "real":
        from vision.real_vision import RealVision
        try:
            return RealVision(say=say)
        except (FileNotFoundError, ValueError) as e:  # no model file, or one that doesn't fit
            sys.exit(f"--vision real: {e}")
    from vision.fake_vision import FakeVision, load_script
    script = load_script(args.vision_script) if args.vision_mode == "scripted" else None
    return FakeVision(args.vision_mode, script, config, clock, say=say)


def make_glove(args, config):
    """The glove's background sampler (glove/flex.py), not started yet, or None.
    Stops with a hint if there is no ADS1115 or no calibration for --glove-pid."""
    if args.glove == "off":
        return None
    from glove.flex import FINGERS, Glove, load_calibration, make_calibration
    if args.glove == "live":
        from glove.ads1115 import ADS1115
        source = ADS1115(bus=GLOVE_BUS)
        if source.dry_run:
            raise Missing("--glove live: no ADS1115 to read here (see above). "
                          "For a dry run use --glove fake")
        cal = None  # parse_args() makes sure there is a --glove-pid
    else:
        from glove.fake_glove import FIST_V, OPEN_V, FakeGlove
        source = FakeGlove()
        cal = make_calibration("fake", {f: OPEN_V for f in FINGERS},  # its own volts
                               {f: FIST_V for f in FINGERS}, config)
    if args.glove_pid:
        try:
            cal = load_calibration(args.glove_pid, config=config)
        except (FileNotFoundError, ValueError) as e:
            sys.exit(f"--glove-pid: {e}")
    return Glove(source, cal, config)


def make_imu(args):
    """The IMU for --beats imu or imu-fake, or for --start duel's palm-up (None
    otherwise). Stops with a hint if the MPU-6500 isn't there."""
    if args.beats not in ("imu", "imu-fake") and args.start != "duel":
        return None
    from glove.mpu6500 import MPU6500, FakeMPU6500
    if args.beats == "imu-fake":
        return FakeMPU6500(pump_axis="y", pump_g=2.5)
    imu = MPU6500(bus=GLOVE_BUS)
    if imu.dry_run:
        need = "--beats imu" if args.beats == "imu" else "--start duel (palm up)"
        raise Missing(f"{need}: no MPU-6500 to read here (see above). "
                      "For a dry run use --beats imu-fake")
    return imu


def make_beats(args, imu, clock, say, config=CONFIG):
    """The beat source: the metronome, the IMU's arm pumps, or the audio chant."""
    if args.beats == "metronome":
        from control.metronome import Metronome
        return Metronome(args.bpm, args.round_gap_s, clock)
    if args.beats in ("imu", "imu-fake"):
        from glove.imu_beats import ImuBeats
        return ImuBeats(imu, say, count_start=args.count_start,
                        lift_timeout_s=config.listen_timeout_ms / 1000)
    if args.audio == ["live"]:
        from audio.sources import LiveAudio
        return LiveAudio(say)
    from audio.sources import FileAudio
    return FileAudio(args.audio[1], clock)


def need(make, shown, args, screen, log, sleep=time.sleep):
    """make() a device. Without --wait-for-hardware that is all: if the device is
    missing, main.py stops as it always has. With it, `shown` ("NO GLOVE") goes on
    the OLED and in the log, and make() is tried again every RETRY_S until the
    device answers."""
    if not args.wait_for_hardware:
        return make()
    waited, said = 0.0, None
    while True:
        try:
            device = make()
        except (Missing, RuntimeError, OSError) as e:
            if str(e) != said:  # once, and again only if the reason changes
                log.say("WAIT", f"{shown}: {e} (looking again every {RETRY_S:g} s)")
                said = str(e)
            if screen is not None:
                screen.notice(shown)
            sleep(RETRY_S)
            waited += RETRY_S
            continue
        if said is not None:
            log.say("WAIT", f"{shown.split()[-1].lower()} found after ~{waited:g} s")
        if screen is not None:
            screen.notice("BOOTING")
        return device


def stop_on_sigterm():
    """SIGTERM (systemctl stop, a shutdown) stops the game as Ctrl+C does: run()
    then puts the hand at REST, switches the OLED off and closes the CSV. Only the
    first one: it can't interrupt that. Returns the handler it replaces."""
    def handler(signum, frame):
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        raise KeyboardInterrupt("SIGTERM")
    return signal.signal(signal.SIGTERM, handler)


def main():
    args = parse_args()
    config = dataclasses.replace(CONFIG, policy=args.policy)
    clock = Clock()
    stamp = f"{datetime.now():%Y%m%d-%H%M%S}"
    csv_path = REPO / config.log_dir / f"game_{stamp}.csv"
    log = RoundLog(clock, clock.now(), csv_path, quiet=args.quiet)
    old_sigterm = stop_on_sigterm()
    screen = None  # --oled: opened first, to say BOOTING (or NO GLOVE, NO HAND) at once
    try:
        if args.oled != "off":
            screen = make_screen(args.oled, clock, config,
                                 lambda message: log.say("OLED", message))
            if screen is not None:
                screen.notice("BOOTING")
                screen.start()
        play(args, config, clock, log, csv_path, stamp, screen)
    except KeyboardInterrupt as e:  # Ctrl+C, or SIGTERM, before the game began
        log.say("STOP", f"{e.args[0] if e.args else 'Ctrl+C'} before the game began")
    finally:
        if screen is not None:
            screen.stop()  # the OLED off (run() has, if the game began)
        log.close()
        signal.signal(signal.SIGTERM, old_sigterm)


def play(args, config, clock, log, csv_path, stamp, screen):
    """Find the parts (waiting for missing ones with --wait-for-hardware), then play."""
    glove = need(lambda: make_glove(args, config), "NO GLOVE", args, screen, log)
    imu = need(lambda: make_imu(args), "NO GLOVE", args, screen, log)  # on the glove's bus
    if args.start == "duel" and glove.cal.palm_up is None:
        sys.exit(f"--start duel: {glove.cal.pid} has no palm calibration. Make one with:  "
                 f"python tools/calibrate_palm.py --pid {glove.cal.pid}")
    hand = need(lambda: make_hand(args, config, clock, lambda message: log.say("HAND", message)),
                "NO HAND", args, screen, log)
    vision = make_vision(args, config, clock, lambda message: log.say("VISION", message))
    beat_source = {"audio": "AUDIO", "metronome": "METRO"}.get(args.beats, "IMU")
    beats = make_beats(args, imu, clock, lambda message: log.say(beat_source, message), config)
    policy = make_policy(config, random.Random(config.seed))
    cue = None  # the window shows the cue even when it isn't printed (--cue off)
    if args.cue == "on" or args.show or args.stream:
        cue = Cue(clock=clock) if args.cue == "on" else Cue(out=None, clock=clock)
    challenge, parts = None, []  # --start duel: the beckon, and the IMU sampler if separate
    if args.start == "duel":
        from glove.beckon import Challenge
        from glove.imu_beats import ImuBeats
        palm = beats if isinstance(beats, ImuBeats) else ImuBeats(
            imu, lambda message: log.say("PALM", message), emit=False)
        if palm is not beats:
            parts.append(palm)
        challenge = Challenge(palm, glove, glove.cal.palm_up)
    if screen is not None:  # --oled: gets the cue's events too, and runs alongside as a part
        parts.append(screen)
    game = Game(hand, vision, policy, log, config, clock, glove=glove, beat_source=beat_source,
                judge=args.judge, cue=combine(cue, screen), beat_s=beat_interval_s(args),
                start=args.start,
                challenge=challenge,
                restart_beats=getattr(beats, "restart", None) if args.start != "now" else None,
                first_to=args.first_to)

    # Count time from here: vision and the beats start right after this (inside run()),
    # so with --audio file the printed times match the times in the recording.
    log.t0 = clock.now()
    vision_name = args.vision + (f" ({args.vision_mode})" if args.vision == "fake" else "")
    glove_name = args.glove + (f" ({glove.cal.pid})" if glove else "")
    beats_name = args.beats + {"audio": f" ({' '.join(args.audio)})",
                               "metronome": f" ({args.bpm:g} bpm, {args.round_gap_s:g} s gap)",
                               }.get(args.beats, "")
    oled_name = args.oled if screen or args.oled == "off" else f"{args.oled} (not found)"
    log.say("START", f"start {args.start}, vision {vision_name}, hand {args.hand}, "
                     f"beats {beats_name}, glove {glove_name}, judge {args.judge}, "
                     f"cue {args.cue}, oled {oled_name}, policy {config.policy}, "
                     + (f"first to {args.first_to}" if args.first_to else "no matches"))
    log.say("START", f"timing log: {csv_path}")
    window = None
    if args.show or args.stream:
        from vision.display import CameraWindow, Display, StreamDisplay
        display = Display()
        if args.stream:
            from vision.stream import Stream
            try:
                stream = Stream().start()
            except OSError as e:
                sys.exit(f"--stream: {e}")
            display = StreamDisplay(stream, display)
            print(f"The game is at {stream.url()} (or the Pi's IP address, port {stream.port})",
                  flush=True)  # printed even with --quiet
        window = CameraWindow(display, vision, clock, cue,
                              rounds=beats if args.beats == "metronome" else None,
                              say=lambda message: log.say("STREAM" if args.stream else "WINDOW",
                                                          message))
    play_test = None
    if args.play_test:
        from control.play_test import PlayTest
        play_test = PlayTest(args.person, REPO / config.log_dir / f"play_test_{stamp}.csv",
                             guesser="glove" if args.vision == "off" else
                             "camera+glove" if glove else "camera")
        log.say("START", f"play test for {args.person}: after each round, type what you threw")
    if screen is not None:
        screen.notice(None)  # BOOTING is over: the game shows
    try:
        run(game, beats, hand, vision, log,
            after_round=play_test.after_round if play_test else None, window=window,
            parts=parts)
        if not args.quiet:
            log.out(f"{len(log.rounds)} rounds logged to {csv_path}")
    finally:
        if play_test:
            play_test.finish()  # the totals, also after Ctrl+C or an error


if __name__ == "__main__":
    main()
