"""main.py --vision off: no camera, so the game plays from the glove alone.

NoVision has the Vision interface but never predicts: latest() is always None,
which fusion.py reads as "no camera prediction", so the glove decides alone.
"""

from vision.gesture import Vision


class NoVision(Vision):
    """A camera that never has a prediction: latest() is always None."""

    def start(self):
        pass

    def stop(self):
        pass

    def latest(self):
        return None
