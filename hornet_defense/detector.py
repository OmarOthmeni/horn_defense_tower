"""Object detectors. Heavy dependencies are imported lazily so the core runs anywhere.

- HailoDetector       : YOLO compiled to .hef for the Hailo-8L (Raspberry Pi AI Kit / HAT)
- UltralyticsDetector : same model as .pt/.onnx on a PC, for development and evaluation
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

CLASSES = ["vespa_velutina", "apis_mellifera", "vespa_crabro", "other_insect"]


@dataclass
class Detection:
    box: tuple[float, float, float, float]  # x1, y1, x2, y2 (pixels, full frame)
    score: float
    class_id: int

    @property
    def center(self) -> tuple[float, float]:
        x1, y1, x2, y2 = self.box
        return (x1 + x2) / 2, (y1 + y2) / 2

    @property
    def length_px(self) -> float:
        x1, y1, x2, y2 = self.box
        return max(x2 - x1, y2 - y1)

    def class_probs(self, n: int = len(CLASSES)) -> np.ndarray:
        """Detectors give one score for the winning class; spread the rest uniformly."""
        p = np.full(n, (1 - self.score) / (n - 1))
        p[self.class_id] = self.score
        return p


def letterbox(img: np.ndarray, size: int):
    """Resize keeping aspect, pad to size x size. Returns (img, scale, pad_x, pad_y)."""
    import cv2

    h, w = img.shape[:2]
    s = size / max(h, w)
    nw, nh = round(w * s), round(h * s)
    out = np.full((size, size, 3), 114, np.uint8)
    px, py = (size - nw) // 2, (size - nh) // 2
    out[py:py + nh, px:px + nw] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    return out, s, px, py


class HailoDetector:
    """Runs a YOLOv8/YOLO11 .hef compiled *with on-chip NMS* (the hailo model-zoo default).

    Output layout for such HEFs: one list per class of arrays [ymin, xmin, ymax, xmax, score],
    normalized to the network input. Checked against HailoRT 4.x python API; if your HailoRT
    version differs, compare with hailo-ai/hailo-rpi5-examples (basic_pipelines).
    """

    def __init__(self, hef_path: str, conf: float = 0.4):
        from contextlib import ExitStack

        from hailo_platform import (HEF, ConfigureParams, FormatType, HailoStreamInterface,
                                    InferVStreams, InputVStreamParams, OutputVStreamParams,
                                    VDevice)

        self.conf = conf
        hef = HEF(hef_path)
        self._stack = ExitStack()
        self.vdevice = self._stack.enter_context(VDevice())
        params = ConfigureParams.create_from_hef(hef, interface=HailoStreamInterface.PCIe)
        ng = self.vdevice.configure(hef, params)[0]
        in_p = InputVStreamParams.make(ng, format_type=FormatType.UINT8)
        out_p = OutputVStreamParams.make(ng, format_type=FormatType.FLOAT32)
        info = hef.get_input_vstream_infos()[0]
        self.input_name = info.name
        self.size = info.shape[0]  # (H, W, C), square
        self.output_name = hef.get_output_vstream_infos()[0].name
        self.pipe = self._stack.enter_context(InferVStreams(ng, in_p, out_p))
        self._stack.enter_context(ng.activate(ng.create_params()))

    def __call__(self, frame_bgr: np.ndarray) -> list[Detection]:
        import cv2

        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        inp, s, px, py = letterbox(rgb, self.size)
        out = self.pipe.infer({self.input_name: inp[None]})[self.output_name][0]
        dets = []
        for cls, arr in enumerate(out):
            for ymin, xmin, ymax, xmax, score in np.asarray(arr).reshape(-1, 5):
                if score < self.conf:
                    continue
                box = ((xmin * self.size - px) / s, (ymin * self.size - py) / s,
                       (xmax * self.size - px) / s, (ymax * self.size - py) / s)
                dets.append(Detection(box, float(score), cls))
        return dets

    def close(self):
        self._stack.close()


class UltralyticsDetector:
    def __init__(self, weights: str, conf: float = 0.4, imgsz: int = 640):
        from ultralytics import YOLO

        self.model, self.conf, self.imgsz = YOLO(weights), conf, imgsz

    def __call__(self, frame_bgr: np.ndarray) -> list[Detection]:
        r = self.model(frame_bgr, imgsz=self.imgsz, conf=self.conf, verbose=False)[0]
        return [Detection(tuple(map(float, b.xyxy[0])), float(b.conf), int(b.cls)) for b in r.boxes]

    def close(self):
        pass
