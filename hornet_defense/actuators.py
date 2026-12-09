"""Turret drivers - everything runs on the Raspberry Pi 5, no microcontroller.

Steering (default): two digital servos on the Pi 5's *hardware* PWM (RP1 PWM0, GPIO18 and
GPIO19) through the kernel sysfs interface. The hardware generates the pulses, so Python
jitter does not move the servos, and the resolution is ~20 ns - far finer than any servo's
dead-band. (A PCA9685 board is NOT recommended: 12 bits at 50 Hz = 4.9 us steps = ~0.9 deg,
which alone is a 6 mm error at 40 cm.)

    /boot/firmware/config.txt:   dtoverlay=pwm-2chan,pin=18,func=2,pin2=19,func2=2

Laser: one GPIO into a HARDWARE pulse limiter (555 monostable, see docs/turret.md), in
series with a key switch and an e-stop that cut the laser supply. Software only *requests*
a pulse; the 555 guarantees the beam cannot stay on, even if the Pi hangs with the pin high.

Command units for servos are microseconds of pulse width; LaserRig.gain/offset (fitted by
scripts/calibrate_laser.py) map beam angles to microseconds.
"""
from __future__ import annotations

import glob
import os
import threading
import time
from dataclasses import dataclass, field

import numpy as np


class Steering:
    def set_command(self, cmd: np.ndarray) -> None: ...
    def close(self) -> None: ...


class Laser:
    def pulse(self, duration_s: float) -> None: ...
    def off(self) -> None: ...
    def close(self) -> None: ...


# ----------------------------------------------------------------- servo dynamics model
@dataclass
class ServoModel:
    """Open-loop estimate of where the servos actually are (hobby servos give no feedback).

    Rate limit + first-order lag, per axis, in *beam angle* (rad). Used by the fire control
    to only fire once the turret has caught up with the target. Measure `rate` and `tau` on
    your servos (film the laser spot at 240 fps, or use the camera at 120 fps).
    """

    rate_rad_s: float = np.radians(500)   # ~0.12 s / 60 deg, typical fast digital servo @ 6 V
    tau_s: float = 0.015                  # residual settling after the rate-limited part
    pos: np.ndarray = field(default_factory=lambda: np.zeros(2))
    _lagged: np.ndarray = field(default_factory=lambda: np.zeros(2))

    def step(self, cmd: np.ndarray, dt: float) -> np.ndarray:
        if dt <= 0:
            return self.pos
        cmd = np.asarray(cmd, float)
        d = np.clip(cmd - self._lagged, -self.rate_rad_s * dt, self.rate_rad_s * dt)
        self._lagged = self._lagged + d
        a = 1 - np.exp(-dt / self.tau_s) if self.tau_s > 0 else 1.0
        self.pos = self.pos + a * (self._lagged - self.pos)
        return self.pos

    def predict(self, cmd: np.ndarray, dt: float) -> np.ndarray:
        """Where we will be after `dt` if `cmd` is held (does not change state)."""
        saved = (self.pos.copy(), self._lagged.copy())
        n = max(1, int(np.ceil(dt / 0.002)))
        for _ in range(n):
            self.step(cmd, dt / n)
        out = self.pos.copy()
        self.pos, self._lagged = saved
        return out


# ----------------------------------------------------------------- Pi 5 hardware PWM
class PiHardwarePwm:
    """One channel of a sysfs PWM chip."""

    def __init__(self, chip: int, channel: int, freq_hz: float):
        self.base = f"/sys/class/pwm/pwmchip{chip}"
        self.path = f"{self.base}/pwm{channel}"
        if not os.path.isdir(self.path):
            self._w(f"{self.base}/export", channel)
            for _ in range(50):  # udev needs a moment to fix permissions
                if os.access(f"{self.path}/period", os.W_OK):
                    break
                time.sleep(0.02)
        self.period_ns = int(round(1e9 / freq_hz))
        self._w(f"{self.path}/duty_cycle", 0)
        self._w(f"{self.path}/period", self.period_ns)
        self._w(f"{self.path}/enable", 1)
        self._duty = open(f"{self.path}/duty_cycle", "w")

    @staticmethod
    def _w(path, val):
        with open(path, "w") as f:
            f.write(str(val))

    def set_pulse_us(self, us: float):
        self._duty.write(str(int(round(us * 1000))))
        self._duty.flush()

    def close(self):
        self._duty.close()
        self._w(f"{self.path}/enable", 0)


def find_rp1_pwm_chip() -> int:
    """The Pi 5 header PWM (RP1 PWM0, 4 channels). Chip numbering differs between kernels."""
    for p in sorted(glob.glob("/sys/class/pwm/pwmchip*")):
        try:
            if int(open(f"{p}/npwm").read()) == 4 and "1f00098000" in os.path.realpath(p):
                return int(p.rsplit("pwmchip", 1)[1])
        except OSError:
            continue
    raise RuntimeError("RP1 PWM chip not found - is dtoverlay=pwm-2chan enabled?")


class PiServoPanTilt(Steering):
    """Pan on GPIO18 (RP1 PWM0 channel 2), tilt on GPIO19 (channel 3).

    `freq_hz`: 333 Hz for digital servos that support it (3 ms frame -> lower latency);
    use 50 Hz for analog servos. Pulse limits protect the mechanics.
    """

    def __init__(self, chip: int | None = None, channels=(2, 3), freq_hz: float = 333,
                 limits_us=((900, 2100), (900, 2100))):
        chip = find_rp1_pwm_chip() if chip is None else chip
        self.ch = [PiHardwarePwm(chip, c, freq_hz) for c in channels]
        self.limits = limits_us
        self.set_command(np.array([1500.0, 1500.0]))

    def set_command(self, cmd):
        for pwm, c, (lo, hi) in zip(self.ch, cmd, self.limits):
            pwm.set_pulse_us(float(np.clip(c, lo, hi)))

    def close(self):
        for pwm in self.ch:
            pwm.close()


# ----------------------------------------------------------------- galvo upgrade path
class GalvoMCP4922(Steering):
    """Optional upgrade: ILDA galvos via MCP4922 SPI DAC + op-amp stage. Codes 0..4095."""

    def __init__(self, bus: int = 0, device: int = 0, speed_hz: int = 10_000_000,
                 limits=((200, 3895), (200, 3895))):
        import spidev

        self.spi = spidev.SpiDev()
        self.spi.open(bus, device)
        self.spi.max_speed_hz = speed_hz
        self.limits = limits
        self.set_command(np.array([2048, 2048]))

    def set_command(self, cmd):
        for ch, (c, (lo, hi)) in enumerate(zip(cmd, self.limits)):
            code = int(np.clip(round(c), lo, hi))
            word = (ch << 15) | (1 << 13) | (1 << 12) | code  # A/B, 1x gain, active
            self.spi.xfer2([word >> 8, word & 0xFF])

    def close(self):
        self.set_command(np.array([2048, 2048]))
        self.spi.close()


# ----------------------------------------------------------------- laser
class GpioLaser(Laser):
    """Rising edge on `pin` triggers the 555 one-shot. Non-blocking: the main loop keeps
    running during the pulse. The software max is a second line of defence only."""

    def __init__(self, pin: int = 17, max_pulse_s: float = 0.05):
        from gpiozero import DigitalOutputDevice

        self.dev = DigitalOutputDevice(pin, active_high=True, initial_value=False)
        self.max_pulse = max_pulse_s
        self._timer: threading.Timer | None = None

    def pulse(self, duration_s):
        if self._timer and self._timer.is_alive():
            return
        self.dev.on()
        self._timer = threading.Timer(min(duration_s, self.max_pulse), self.dev.off)
        self._timer.start()

    def off(self):
        if self._timer:
            self._timer.cancel()
        self.dev.off()

    def close(self):
        self.off()
        self.dev.close()


# ----------------------------------------------------------------- dry run
class LogSteering(Steering):
    def __init__(self):
        self.last = None

    def set_command(self, cmd):
        self.last = np.asarray(cmd, dtype=float)


class LogLaser(Laser):
    def __init__(self):
        self.pulses = []

    def pulse(self, duration_s):
        self.pulses.append((time.monotonic(), duration_s))
