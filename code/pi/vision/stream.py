"""The newest image as an MJPEG stream over HTTP, so a browser on the laptop can be
the screen (no monitor on the Pi needed).

    stream = Stream().start()          # http://<pi>:8000 in a browser on the same network
    stream.put(image)                  # any time, from any thread: never waits
    stream.put(lambda: draw(...))      # or a function that makes the image: it is called
                                       # in the stream's thread, only when a viewer needs it
    stream.stop()

put() only swaps one reference, so the caller - the recording, the game - is
never slowed. Each viewer has its own thread that sends the newest image at most
MAX_FPS times a second (one JPEG encoding per image, shared by all viewers);
images that come in between are dropped for the viewer, never for the caller.
Standard library http.server, and OpenCV's JPEG encoder. Anyone on the network
can watch while it runs.
"""

import itertools
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PORT = 8000
MAX_FPS = 25  # per viewer
PAGE = (b"<!doctype html><title>rps-hand camera</title><body style='margin:0;background:#000'>"
        b"<img src='/stream' style='width:100vw;height:100vh;object-fit:contain'>")


def jpeg(image, quality=80):
    """An image (BGR or greyscale) as JPEG bytes."""
    import cv2  # the Pi has it (python3-opencv)
    ok, data = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise ValueError("JPEG encoding failed")
    return data.tobytes()


class Stream:
    def __init__(self, port=PORT, encode=jpeg, max_fps=MAX_FPS, host=""):
        """host "": every network interface (so the laptop can connect)."""
        self.port, self.encode, self.period, self.host = port, encode, 1 / max_fps, host
        self._count = itertools.count(1)
        self._latest = (0, None)    # (version, image or function), swapped whole by put()
        self._encoded = (0, b"")    # (version, JPEG) of the last image encoded
        self._encode_lock = threading.Lock()  # between viewers only, never the caller
        self.sent = 0               # frames sent to viewers, in total
        self.stopped = False
        self._server = None

    def put(self, item):
        """Make item (an image, or a function returning one) the newest. Never waits."""
        self._latest = (next(self._count), item)

    def start(self):
        """Serve at self.port (0: any free port). Returns self."""
        try:
            self._server = ThreadingHTTPServer((self.host, self.port), _Viewer)
        except OSError as e:
            raise OSError(f"can't serve the stream on port {self.port}: {e} "
                          "(is another stream running?)") from None
        self._server.daemon_threads = True
        self._server.stream = self
        self.port = self._server.server_address[1]
        threading.Thread(target=self._server.serve_forever, name="stream", daemon=True).start()
        return self

    def url(self):
        return f"http://{socket.gethostname()}.local:{self.port}"

    def stop(self):
        """Stop serving. Safe to call twice."""
        self.stopped = True
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None

    def _jpeg(self):
        """(version, JPEG) of the newest image, encoded at most once; (0, b"") before one."""
        version, item = self._latest
        if version == 0:
            return 0, b""
        with self._encode_lock:
            if self._encoded[0] != version:
                self._encoded = (version, self.encode(item() if callable(item) else item))
            return self._encoded


class _Viewer(BaseHTTPRequestHandler):
    """One browser: the page at /, the MJPEG stream at /stream."""

    def do_GET(self):
        stream = self.server.stream
        if self.path == "/":
            self._reply("text/html", PAGE)
            return
        if self.path != "/stream":
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        seen = 0
        try:
            while not stream.stopped:
                version, data = stream._jpeg()
                if version != seen:
                    seen = version
                    self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                     + str(len(data)).encode() + b"\r\n\r\n" + data + b"\r\n")
                    stream.sent += 1
                time.sleep(stream.period)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass  # the viewer closed the page

    def _reply(self, content_type, body):
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass  # no line per request
