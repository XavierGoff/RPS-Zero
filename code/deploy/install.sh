#!/bin/bash
# Make the robot start its game on every boot. On the Pi: sudo bash deploy/install.sh
set -euo pipefail
UNIT=rps-zero.service
HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(cd "$HERE/.." && pwd)"
EXPECTED=/home/rpszero/rps-hand-glove

if [ "$(id -u)" -ne 0 ]; then
    echo "needs root: sudo bash deploy/install.sh" >&2
    exit 1
fi
if [ "$REPO" != "$EXPECTED" ]; then
    echo "warning: $UNIT runs $EXPECTED, but this repo is $REPO:"
    echo "         edit WorkingDirectory and ExecStart in $HERE/$UNIT, then run this again"
fi

install -m 644 "$HERE/$UNIT" "/etc/systemd/system/$UNIT"
echo "1. copied $HERE/$UNIT to /etc/systemd/system/$UNIT"
systemctl daemon-reload
echo "2. systemd reloaded its unit files"
systemctl enable "$UNIT"
echo "3. enabled $UNIT: it starts on every boot"
echo "Start it now with: sudo systemctl start rps-zero   (or reboot)"
echo "Watch it with:     journalctl -u rps-zero -f"
