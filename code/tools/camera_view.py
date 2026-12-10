"""The camera window without the game, for framing the scene (pi/vision/display.py).

Run on the Pi from the repo root, with the pi/ venv active:
    python tools/camera_view.py                     # camera + model: label, bars, fps; q stops
    python tools/camera_view.py --no-model          # the camera only: no model file needed
    python tools/camera_view.py --snapshot out.png  # one frame with the overlay, saved, then exit
    python tools/camera_view.py --stream            # the live view at http://<pi>:8000 instead

The window needs a screen: the Pi's desktop, or DISPLAY=:0 over SSH. --snapshot
and --stream don't, so they work over plain SSH: --stream serves the same live
view to a browser on the laptop (pi/vision/stream.py); Ctrl+C stops it.
"""

import argparse
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "pi"))
from clock import Clock  # noqa: E402
from vision.display import CameraWindow, Display, StreamDisplay, has_screen  # noqa: E402
from vision.real_vision import MODEL_PATH, RealVision  # noqa: E402
from vision.stream import Stream  # noqa: E402

FIRST_FRAMES_S = 1.0  # --snapshot: let the frames (and the fps) come this long first


def snapshot(vision, display, path, wait_s=FIRST_FRAMES_S):
    """Save the newest frame with the overlay drawn on it as path, after wait_s."""
    import cv2
    time.sleep(wait_s)
    latest = vision.latest_frame()
    if latest is None:
        sys.exit("no frame from the camera yet")
    if not cv2.imwrite(str(path), display.draw(latest[0], vision.latest(), fps=vision.rates())):
        sys.exit(f"could not write {path} (is it a .png or .jpg in a folder that exists?)")
    print(f"saved {path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--no-model", action="store_true",
                    help="the camera only, without the model (no model file needed)")
    ap.add_argument("--snapshot", type=Path, metavar="OUT.png",
                    help="save one frame with the overlay and exit (needs no screen)")
    ap.add_argument("--stream", action="store_true",
                    help="serve the live view at http://<pi>:8000 for a browser instead of a "
                         "window (needs no screen)")
    args = ap.parse_args()
    if args.snapshot and args.stream:
        ap.error("choose one of --snapshot and --stream")
    if args.snapshot is None and not args.stream and not has_screen():
        ap.error("no screen here (no DISPLAY or WAYLAND_DISPLAY): run it on the Pi's desktop, "
                 "over SSH with DISPLAY=:0, or use --stream (a browser) or --snapshot out.png")
    try:
        vision = RealVision(model_path=None if args.no_model else MODEL_PATH)
    except (FileNotFoundError, ValueError) as e:
        sys.exit(f"{e}\n(to look without the model: --no-model)")
    display = Display()
    if args.stream:
        try:
            stream = Stream().start()
        except OSError as e:
            sys.exit(str(e))
        display = StreamDisplay(stream, display)
        print(f"The camera is at {stream.url()} (or the Pi's IP address, port {stream.port})")
    try:
        vision.start()
    except RuntimeError as e:  # vision.capture.Camera: could not open the camera
        sys.exit(f"{e}: is the PS3 Eye plugged in?")
    window = None
    try:
        if args.snapshot:
            snapshot(vision, display, args.snapshot)
        else:
            window = CameraWindow(display, vision, Clock())
            print("q in the window, or Ctrl+C, to stop" if window.q_stops else "Ctrl+C to stop")
            while not window.update():
                time.sleep(0.005)
    except KeyboardInterrupt:
        pass
    finally:
        vision.stop()
        if window is not None:
            window.close()


if __name__ == "__main__":
    main()
