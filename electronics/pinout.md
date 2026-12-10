# Pinout

## Raspberry Pi 5

| Pi pin | GPIO | Connects to |
|---|---|---|
| 1 | 3V3 | Logic power — PCA9685 VDD, OLED, glove (ADS1115, MPU-6500, flex dividers) |
| 3 | GPIO2 · SDA1 | I²C bus 1 — PCA9685, OLED |
| 5 | GPIO3 · SCL1 | I²C bus 1 — PCA9685, OLED |
| 29 | GPIO5 · SDA2 | I²C bus 2 — glove (ADS1115, MPU-6500) |
| 7 | GPIO4 · SCL2 | I²C bus 2 — glove (ADS1115, MPU-6500) |
| 6 | GND | Common ground with the servo rail |

## I²C devices

| Bus | Device | Address | Role |
|---|---|---|---|
| 1 | PCA9685 | `0x40` | 16-channel servo PWM, 50 Hz |
| 1 | SSD1306 OLED | `0x3C` | 128×64 display |
| 2 | ADS1115 | `0x48` | Flex sensors — A0 index, A1 ring |
| 2 | MPU-6500 | `0x68` | Pump and beckon detection |

## Servo channels (PCA9685)

From [`code/pi/control/calibration.json`](../code/pi/control/calibration.json):

| Servo | Channel | Model |
|---|---|---|
| Thumb | 9 | MG92B |
| Index | 15 | MG92B |
| Middle | 2 | MG92B |
| Ring | 8 | MG92B |
| Pinky | 4 | MG92B |
| Wrist | 6 | MG92B |
| Elbow (pump) | 7 | MG90 |

Servo V+ comes from the DSDE power board's 5 V output (2 A limit), not from the Pi.

## Glove flex sensors

Each flex sensor sits in a divider from 3.3 V with a 47 kΩ resistor to ground; the midpoint goes to the ADS1115 (index → A0, ring → A1). Readings below 0.3 V or above 3.1 V are treated as a wiring fault and never classified.
