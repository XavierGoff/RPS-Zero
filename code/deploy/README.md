# deploy/

Start the game on boot, on the Pi, with no laptop: user `rpszero`, the repo at
`/home/rpszero/rps-hand-glove`, the system `python3`.

- `run_demo.sh` – runs `pi/main.py` with the demo's flags, all in one list at
  its top: `--vision off --glove live --glove-pid p01 --beats imu --start duel
  --first-to 5 --hand real --oled ssd1306 --quiet --wait-for-hardware`. Edit
  them there.
- `rps-zero.service` – the systemd service that runs `run_demo.sh` as
  `rpszero` once the base system is up (no network needed), restarts it 3 s
  after a crash, and sends its output to the journal.
- `install.sh`, `uninstall.sh` – put the service in place and enable it, or
  stop, disable and remove it. Each prints what it did.

## Commands

    sudo bash deploy/install.sh          # install and enable: it starts on every boot
    sudo systemctl start rps-zero        # start it now (or reboot)
    systemctl status rps-zero            # running? since when? the last lines
    journalctl -u rps-zero -f            # follow its output (Ctrl+C stops following)
    journalctl -u rps-zero -b            # everything since this boot
    sudo systemctl restart rps-zero      # after editing run_demo.sh or a git pull
    sudo systemctl stop rps-zero         # stop it: the hand goes to REST, the OLED off
    sudo systemctl disable rps-zero      # don't start on boot (still installed)
    sudo bash deploy/uninstall.sh        # stop, disable and remove the service

After editing `rps-zero.service` itself, run `install.sh` again. Stop the
service before using a tool that drives the hand or reads the glove
(`tools/servo_jog.py`, `tools/glove_live.py`, `tools/calibrate_palm.py`, ...):
both would talk to the same devices. To try the demo by hand instead, with the
service stopped: `bash deploy/run_demo.sh` (Ctrl+C stops it).

## On boot

The OLED says BOOTING as soon as it opens. If the glove (bus 2: the ADS1115
and the MPU-6500) or the PCA9685 (bus 1) doesn't answer, it says NO GLOVE or
NO HAND, and so does the journal, and the game looks again every 3 s. Plug it
in and the game goes on by itself: the evil grin and CHALLENGE ME. Without an
OLED it carries on regardless, and the journal still says what it is waiting for.

`systemctl stop` and a shutdown (the power button) send SIGTERM, which the game
handles as Ctrl+C: the hand goes to REST and relaxes, the OLED goes off, and the
round's CSV (`results/game_<date>.csv`) is closed. With `--quiet` the journal
gets the results, the waits for hardware, errors and why it stopped.

## Once, before installing

- I2C on: bus 1 (`dtparam=i2c_arm=on`) and the glove's bus 2
  (`dtoverlay=i2c2-pi5,pins_4_5`) in `/boot/firmware/config.txt`.
  `i2cdetect -y 1` should list 3c (the OLED) and 40 (the PCA9685);
  `i2cdetect -y 2` 48 (the ADS1115) and 68 (the MPU-6500).
- `rpszero` in the `i2c` group: `groups rpszero` (else
  `sudo usermod -aG i2c rpszero`, then log in again).
- The system Python's packages:
  `sudo apt install python3-numpy python3-smbus2 python3-pil fonts-dejavu-core`;
  check with `python3 -c "import numpy, smbus2, PIL"`.
- p01's glove calibration with its palm calibration:
  `data/glove_calib/p01.json` (`python3 tools/glove_live.py calibrate --pid p01`, then
  `python3 tools/calibrate_palm.py --pid p01`). Without it the game stops at
  the start, and systemd tries again every 3 s: see `journalctl -u rps-zero`.
- Try it by hand once: `bash deploy/run_demo.sh`.
