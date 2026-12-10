#!/bin/bash
# Stop the robot starting its game on boot. On the Pi: sudo bash deploy/uninstall.sh
set -euo pipefail
UNIT=rps-zero.service

if [ "$(id -u)" -ne 0 ]; then
    echo "needs root: sudo bash deploy/uninstall.sh" >&2
    exit 1
fi

if systemctl is-active --quiet "$UNIT"; then
    systemctl stop "$UNIT"
    echo "1. stopped $UNIT (the hand went to REST)"
else
    echo "1. $UNIT was not running"
fi
if systemctl is-enabled --quiet "$UNIT" 2>/dev/null; then
    systemctl disable "$UNIT"
    echo "2. disabled $UNIT: it no longer starts on boot"
else
    echo "2. $UNIT was not enabled"
fi
if [ -f "/etc/systemd/system/$UNIT" ]; then
    rm "/etc/systemd/system/$UNIT"
    echo "3. removed /etc/systemd/system/$UNIT"
else
    echo "3. /etc/systemd/system/$UNIT was already gone"
fi
systemctl daemon-reload
echo "4. systemd reloaded its unit files"
