"""What the model sees of one camera frame, in plain numpy (the Pi has no scikit-image).

    small = downsample(grey)   # 240x320 greyscale -> 120x160, each 2x2 block averaged
    x = hog(small)             # -> 5940 numbers: the edge directions in 10x10 cells

Both match training/baseline_lopo.py: the same downsample numbers, and
scikit-image's hog(small, orientations=9, pixels_per_cell=(10, 10),
cells_per_block=(2, 2)) with its defaults (L2-Hys block norm, no square root).
tests/test_features.py checks both on recorded frames: downsample exactly, hog to
within 1e-4 of scikit-image (which adds up each cell in 32-bit floats, this in
64-bit; measured 1.3e-7). training/train_final.py trains on these two functions
and vision/real_vision.py runs them on every camera frame, so training and the Pi
can't drift apart. About 2 ms a frame on the laptop.
"""

import numpy as np

ORIENTATIONS = 9  # orientation bins over 0-180 degrees, 20 degrees each
CELL = 10         # pixels per cell, both ways; blocks are 2x2 cells
EPS = 1e-5        # scikit-image's block-norm epsilon
CLIP = 0.2        # L2-Hys: normalise each block, clip at 0.2, normalise again
N_FEATURES = 11 * 15 * 2 * 2 * ORIENTATIONS  # 11x15 blocks of 2x2 cells (12x16 cells)


def downsample(frame):
    """One 240x320 greyscale frame -> 120x160, each 2x2 block averaged. For uint8
    frames (the camera's, the clips') exactly the numbers of baseline_lopo.py's
    frame.reshape(120, 2, 160, 2).mean(axis=(1, 3)), five times faster."""
    if frame.shape != (240, 320):
        raise ValueError(f"expected a 240x320 greyscale frame, got {frame.shape}")
    return (frame[::2, ::2].astype(np.float64) + frame[::2, 1::2] + frame[1::2, ::2]
            + frame[1::2, 1::2]) / 4


def hog(small):
    """One 120x160 image -> its HOG vector (5940 numbers), as skimage.feature.hog:
      1. gradients: central differences, 0 on the border rows and columns
      2. per 10x10 cell, each pixel adds its gradient magnitude to the bin of its
         orientation (9 bins over 0-180 degrees); divided by the 100 pixels
      3. per block of 2x2 cells (overlapping, one cell apart), L2-Hys: normalise,
         clip at 0.2, normalise again; the blocks row by row, one after another
    """
    image = np.asarray(small, dtype=np.float64)
    g_row = np.zeros_like(image)
    g_row[1:-1] = image[2:] - image[:-2]
    g_col = np.zeros_like(image)
    g_col[:, 1:-1] = image[:, 2:] - image[:, :-2]
    magnitude = np.hypot(g_col, g_row)
    # Each pixel's bin of rad2deg(arctan2(g_row, g_col)) % 180, exactly as scikit-image
    # bins it but twice as fast (numpy's % and // on floats are slow): adding 180 to a
    # negative angle is what % 180 does to it, truncating a number >= 0 floors it, and
    # % ORIENTATIONS puts 180 (an angle of exactly pi) in bin 0, where % 180 puts it.
    orientation = np.rad2deg(np.arctan2(g_row, g_col))  # -180..180 degrees
    orientation += 180 * (orientation < 0)
    bins = (orientation / (180 / ORIENTATIONS)).astype(np.intp) % ORIENTATIONS

    rows, cols = image.shape[0] // CELL, image.shape[1] // CELL  # whole cells only
    h, w = rows * CELL, cols * CELL
    cell = (np.arange(h)[:, None] // CELL) * cols + np.arange(w) // CELL  # each pixel's cell
    hist = np.bincount((cell * ORIENTATIONS + bins[:h, :w]).ravel(),
                       weights=magnitude[:h, :w].ravel(), minlength=rows * cols * ORIENTATIONS)
    hist = hist.reshape(rows, cols, ORIENTATIONS) / CELL ** 2

    # block (r, c) holds cells (r, c), (r, c+1), (r+1, c), (r+1, c+1), in that order
    blocks = np.stack([hist[:-1, :-1], hist[:-1, 1:], hist[1:, :-1], hist[1:, 1:]], axis=2)
    blocks = blocks / np.sqrt((blocks ** 2).sum(axis=(2, 3), keepdims=True) + EPS ** 2)
    blocks = np.minimum(blocks, CLIP)
    blocks = blocks / np.sqrt((blocks ** 2).sum(axis=(2, 3), keepdims=True) + EPS ** 2)
    return blocks.ravel()
