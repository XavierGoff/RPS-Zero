"""Tests for the game. No mic, camera or hand needed. From the pi/ folder:

    python -m unittest -v
"""

import sys
from pathlib import Path

PI = Path(__file__).resolve().parent.parent
if str(PI) not in sys.path:
    sys.path.insert(0, str(PI))  # so "control.x", "vision.x" and "audio.x" import
