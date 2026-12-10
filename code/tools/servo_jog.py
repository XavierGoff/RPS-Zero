"""Calibrate the hand's servos one at a time, by typing commands (input() only).

Run from the repo root, with the pi/ venv active:
    python tools/servo_jog.py              # on the Pi, with the PCA9685 connected
    python tools/servo_jog.py --dry-run    # anywhere: prints the pulses instead

For each finger: nudge it until it is fully open and type o, then until it is
fully closed and type c. s saves to pi/control/calibration.json. The first
time, start with the tendon slack (or the horn off), so a wrong guess can't
strain anything. open may be above or below closed (a servo mounted the other
way round). For the elbow, open = up and closed = down (see real_hand.py); for
the wrist, the two ends of its travel: p paper turns it to open, every other
pose to closed (WRIST_POSES in servo_hand.py), with the open/closed you have
set, saved or not.
"""

import argparse
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "pi"))
from control.servo_hand import (CALIBRATION, POSES, SERVOS, ServoHand,  # noqa: E402
                                load_calibration, save_calibration)

HELP = f"""Commands:
  {' / '.join(SERVOS)}, or 0-{len(SERVOS) - 1}: pick a servo
  + / -      nudge 10 us          ++ / --    nudge 50 us
  o / c      the pulse now is this servo's open / closed
  go / gc    jump to its open / closed
  p <pose>   try a pose (fingers + wrist): {', '.join(POSES)}
  r          relax: cut the PWM to every servo
  s          save to calibration.json
  h          this help            q          quit"""

NUDGES = {"+": 10, "-": -10, "++": 50, "--": -50}


def status(hand, name):
    c = hand.cal[name]
    return (f"{name} (ch {c['channel']}): {hand.pulses.get(name, '?')} us    "
            f"open {c['open_us']}    closed {c['closed_us']}")


def jog(hand):
    """The command loop, until q."""
    name = None
    while True:
        words = input(f"{name or 'servo'}> ").strip().lower().split()
        if not words:
            continue
        cmd = words[0]
        if cmd in SERVOS or (cmd.isdigit() and int(cmd) < len(SERVOS)):
            name = cmd if cmd in SERVOS else SERVOS[int(cmd)]
            c = hand.cal[name]
            # Stay where it is if it has been moved already; else start halfway.
            hand.set_pulse(name, hand.pulses.get(name, (c["open_us"] + c["closed_us"]) / 2))
        elif cmd == "q":
            return
        elif cmd in ("h", "?"):
            print(HELP)
            continue
        elif cmd == "r":
            hand.relax()
            print("PWM off: every servo is limp (the next command turns it back on)")
            continue
        elif cmd == "s":
            save_calibration(hand.cal)
            print(f"saved to {CALIBRATION}")
            continue
        elif cmd == "p":
            if len(words) < 2 or words[1] not in POSES:
                print(f"p <pose>, with pose one of: {', '.join(POSES)}")
                continue
            hand.pose(words[1])
        elif cmd in NUDGES or cmd in ("o", "c", "go", "gc"):
            if name is None:
                print("pick a servo first (h for help)")
                continue
            key = "open_us" if cmd in ("o", "go") else "closed_us"
            if cmd in NUDGES:
                hand.set_pulse(name, hand.pulses[name] + NUDGES[cmd])
            elif cmd in ("o", "c"):
                hand.cal[name][key] = hand.pulses[name]
            else:
                hand.set_pulse(name, hand.cal[name][key])
        else:
            print(f"unknown command {cmd!r} (h for help)")
            continue
        if name:
            print(status(hand, name))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true", help="print the pulses instead of sending")
    args = ap.parse_args()
    hand = ServoHand(dry_run=args.dry_run)
    print(HELP)
    try:
        jog(hand)
    except (KeyboardInterrupt, EOFError):
        print()
    finally:
        hand.relax()  # nothing left pushing against an end stop
        print("PWM off.")
    if hand.cal != load_calibration():  # changed since the last save
        try:
            if input("Save the changes first? [y/n] ").strip().lower().startswith("y"):
                save_calibration(hand.cal)
                print(f"saved to {CALIBRATION}")
            else:
                print("Not saved.")
        except (KeyboardInterrupt, EOFError):
            print("\nNot saved.")


if __name__ == "__main__":
    main()
