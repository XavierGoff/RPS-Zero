"""vision/stream.py: put() never waits, viewers get the newest image (the ones in
between are dropped for them), and the page and the JPEG stream are served.

A fake encoder stands in for OpenCV's JPEG, so this runs anywhere; the real JPEG
check needs OpenCV (the Pi has it). The server listens on localhost only here.

Run from pi/:  python -m unittest tests.test_stream -v
"""

import time
import unittest
import urllib.error
import urllib.request

import numpy as np

from vision.stream import Stream, jpeg

try:
    import cv2
except ImportError:
    cv2 = None


def read_part(response):
    """One part of the MJPEG stream: its image bytes."""
    assert response.readline() == b"--frame\r\n"
    headers = {}
    while (line := response.readline()) != b"\r\n":
        name, value = line.decode().split(":", 1)
        headers[name.strip().lower()] = value.strip()
    assert headers["content-type"] == "image/jpeg"
    data = response.read(int(headers["content-length"]))
    response.readline()  # the \r\n after the image
    return data


class Serving(unittest.TestCase):
    def setUp(self):
        self.stream = Stream(port=0, encode=lambda image: image, host="127.0.0.1").start()
        self.addCleanup(self.stream.stop)
        self.url = f"http://127.0.0.1:{self.stream.port}"

    def test_put_never_waits(self):
        def slow():  # a picture that takes 200 ms to draw
            time.sleep(0.2)
            return b"slow"

        self.stream.put(slow)
        viewer = urllib.request.urlopen(self.url + "/stream", timeout=5)  # starts the drawing
        self.addCleanup(viewer.close)
        started = time.perf_counter()
        for i in range(1000):
            self.stream.put(slow if i % 2 else b"image")
        self.assertLess(time.perf_counter() - started, 0.05)  # 1000 puts: well under 50 ms

    def test_the_newest_image_and_the_rest_dropped(self):
        self.stream.put(b"first")
        with urllib.request.urlopen(self.url + "/stream", timeout=5) as viewer:
            self.assertEqual(read_part(viewer), b"first")
            for i in range(500):  # many puts between two frames: only the last one is sent
                self.stream.put(f"image {i}".encode())
            self.assertEqual(read_part(viewer), b"image 499")
        self.assertLess(self.stream.sent, 10)

    def test_a_function_is_called_only_for_a_viewer(self):
        calls = []
        self.stream.put(lambda: calls.append(1) or b"drawn")
        time.sleep(0.1)
        self.assertEqual(calls, [])  # nobody is watching: never drawn
        with urllib.request.urlopen(self.url + "/stream", timeout=5) as viewer:
            self.assertEqual(read_part(viewer), b"drawn")
        self.assertEqual(calls, [1])

    def test_the_page_and_a_wrong_address(self):
        with urllib.request.urlopen(self.url + "/", timeout=5) as page:
            self.assertIn(b"<img src='/stream'", page.read())
        with self.assertRaises(urllib.error.HTTPError) as caught:
            urllib.request.urlopen(self.url + "/nothing", timeout=5)
        self.assertEqual(caught.exception.code, 404)

    def test_stop_twice(self):
        self.stream.stop()
        self.stream.stop()


@unittest.skipUnless(cv2, "needs OpenCV (the Pi has it)")
class Jpeg(unittest.TestCase):
    def test_a_frame_round_trips(self):
        frame = np.random.default_rng(0).integers(0, 256, (240, 320, 3), dtype=np.uint8)
        data = jpeg(frame)
        self.assertEqual(data[:2], b"\xff\xd8")  # a JPEG
        decoded = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        self.assertEqual(decoded.shape, (240, 320, 3))


if __name__ == "__main__":
    unittest.main()
