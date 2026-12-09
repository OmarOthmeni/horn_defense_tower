"""Frame sources: Pi cameras (Picamera2) or a video file (for replaying recorded footage).

Camera Module 3 (IMX708) runs 1536x864 @ up to 120 fps. Use a SHORT exposure (<= 2 ms)
to freeze wing / body motion blur; outdoors in daylight that is fine with modest gain.
"""
from __future__ import annotations

import time

import numpy as np


class PiCamera:
    def __init__(self, index: int = 0, size=(1536, 864), fps: float = 120,
                 exposure_us: int | None = 1500, gain: float | None = None):
        from picamera2 import Picamera2

        self.cam = Picamera2(index)
        controls = {"FrameRate": fps}
        if exposure_us:
            controls["ExposureTime"] = exposure_us
            controls["AnalogueGain"] = gain or 4.0
        # "RGB888" in Picamera2 is BGR byte order -> directly usable by OpenCV
        cfg = self.cam.create_video_configuration(main={"size": size, "format": "RGB888"},
                                                  controls=controls, buffer_count=4)
        self.cam.configure(cfg)
        self.cam.start()

    def read(self) -> tuple[np.ndarray, float]:
        """(frame, timestamp_s). Timestamp is the sensor timestamp (start of exposure)."""
        req = self.cam.capture_request()
        try:
            frame = req.make_array("main")
            ts = req.get_metadata()["SensorTimestamp"] * 1e-9
        finally:
            req.release()
        return frame, ts

    def close(self):
        self.cam.stop()
        self.cam.close()


class StereoPiCamera:
    """Two free-running cameras on the Pi 5's two CSI ports, paired by sensor timestamp.

    Without hardware sync the pair is offset by up to half a frame (4 ms @ 120 fps) - a
    hornet at 0.2 m/s moves 0.8 mm in that time, which is acceptable. For better results
    use libcamera's software camera sync (recent Raspberry Pi OS) or an XVS sync wire.
    """

    def __init__(self, max_skew_s: float = 0.005, **kw):
        self.left, self.right = PiCamera(0, **kw), PiCamera(1, **kw)
        self.max_skew = max_skew_s

    def read(self):
        fl, tl = self.left.read()
        fr, tr = self.right.read()
        for _ in range(3):  # resync if one stream fell behind
            if abs(tl - tr) <= self.max_skew:
                break
            if tl < tr:
                fl, tl = self.left.read()
            else:
                fr, tr = self.right.read()
        return fl, fr, tl

    def close(self):
        self.left.close()
        self.right.close()


class VideoSource:
    def __init__(self, path: str):
        import cv2

        self.cap = cv2.VideoCapture(path)
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 30.0
        self.k = 0

    def read(self):
        ok, frame = self.cap.read()
        if not ok:
            raise EOFError
        self.k += 1
        return frame, self.k / self.fps

    def close(self):
        self.cap.release()


def now() -> float:
    return time.monotonic()
