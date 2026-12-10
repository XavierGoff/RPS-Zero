#!/bin/bash
# The game the robot plays on boot (deploy/rps-zero.service runs this; see
# deploy/README.md). Edit the flags here, then: sudo systemctl restart rps-zero
# By hand, to try it: bash deploy/run_demo.sh   (Ctrl+C stops it)
set -euo pipefail
cd "$(dirname "$0")/.."  # the repo

FLAGS=(
    --vision off                    # no camera: the glove decides and judges
    --glove live --glove-pid p01    # whose glove calibration (data/glove_calib/p01.json)
    --beats imu                     # the beat from the glove's arm pumps
    --start duel                    # beckon the hand, palm up, to start
    --first-to 5                    # matches: the first to win 5 rounds (draws don't count)
    --hand real
    --oled ssd1306
    --quiet                         # the journal gets the results, waits and errors only
    --wait-for-hardware             # NO GLOVE / NO HAND on the OLED until they answer
)

# exec: python takes this process's place, so systemd's SIGTERM goes straight to it
exec python3 -u pi/main.py "${FLAGS[@]}" "$@"
