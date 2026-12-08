"""
live/detector.py
Pretrained YOLOv8n person detector and head-region cropping helper.
Runs on GPU if available, otherwise CPU. Never trains or modifies existing models.
"""
import os
import tempfile
from pathlib import Path
from typing import List, Optional, Tuple

# Prevent Ultralytics from writing outside temp in restricted environments
os.environ.setdefault("YOLO_CONFIG_DIR", os.path.join(tempfile.gettempdir(), "ultralytics_cfg"))

import numpy as np
import torch
import cv2
from ultralytics import YOLO

LIVE_DIR = Path(__file__).resolve().parent
_FACE_CASCADE_PATH = getattr(cv2.data, "haarcascades", "") + "haarcascade_frontalface_default.xml"
_FACE_CASCADE = cv2.CascadeClassifier(_FACE_CASCADE_PATH) if os.path.exists(_FACE_CASCADE_PATH) else None


class PersonDetector:
    """Wraps pretrained YOLOv8n to detect 'person' (COCO class 0) bounding boxes."""

    def __init__(
        self,
        model_path: Optional[str] = None,
        conf: float = 0.35,
        imgsz: int = 416,
    ):
        if model_path is None:
            local_weights = LIVE_DIR / "yolov8n.pt"
            model_path = str(local_weights) if (local_weights.exists() and local_weights.stat().st_size > 100_000) else "yolov8n.pt"

        self.device = "cuda:0" if torch.cuda.is_available() else "cpu"
        self.conf = float(conf)
        self.imgsz = int(imgsz)
        self.model = YOLO(model_path)

    def detect_persons(self, frame_bgr: np.ndarray) -> List[Tuple[int, int, int, int, float]]:
        """
        Detect person bounding boxes in a BGR OpenCV frame.
        Returns a list of (x1, y1, x2, y2, confidence) tuples clipped to frame bounds.
        """
        if frame_bgr is None or frame_bgr.size == 0:
            return []

        h, w = frame_bgr.shape[:2]
        with torch.no_grad():
            results = self.model.predict(
                frame_bgr,
                classes=[0],  # COCO class 0 == 'person'
                conf=self.conf,
                imgsz=self.imgsz,
                device=self.device,
                verbose=False,
            )

        boxes: List[Tuple[int, int, int, int, float]] = []
        if not results or results[0].boxes is None:
            return boxes

        xyxy_arr = results[0].boxes.xyxy.cpu().numpy()
        conf_arr = results[0].boxes.conf.cpu().numpy()
        for (x1, y1, x2, y2), c in zip(xyxy_arr, conf_arr):
            ix1 = max(0, min(w - 1, int(round(x1))))
            iy1 = max(0, min(h - 1, int(round(y1))))
            ix2 = max(ix1 + 1, min(w, int(round(x2))))
            iy2 = max(iy1 + 1, min(h, int(round(y2))))
            if (ix2 - ix1) >= 16 and (iy2 - iy1) >= 24:
                boxes.append((ix1, iy1, ix2, iy2, float(c)))
        return boxes


def get_head_crop(
    frame_bgr: np.ndarray,
    box: Tuple[int, int, int, int],
    head_frac: float = 0.30,
) -> Tuple[Optional[np.ndarray], Tuple[int, int, int, int]]:
    """
    Extract the worker's head region from a YOLO person box.
    Uses fast frontal face localization inside the person ROI when visible (prevents
    off-center crops on wide webcam upper-body frames with extended arms), and
    falls back cleanly to the top `head_frac` fraction for distant/profile workers.
    Returns (head_crop_bgr, (hx1, hy1, hx2, hy2)).
    """
    if frame_bgr is None or frame_bgr.size == 0:
        return None, (0, 0, 0, 0)

    h_img, w_img = frame_bgr.shape[:2]
    x1, y1, x2, y2 = [int(v) for v in box[:4]]
    x1 = max(0, min(w_img - 1, x1))
    y1 = max(0, min(h_img - 1, y1))
    x2 = max(x1 + 1, min(w_img, x2))
    y2 = max(y1 + 1, min(h_img, y2))

    frac = float(np.clip(head_frac, 0.10, 0.65))
    box_h = max(1, y2 - y1)
    box_w = max(1, x2 - x1)

    # Try frontal face anchor inside the upper 80% of the person box (handles close-up webcams)
    if _FACE_CASCADE is not None and not _FACE_CASCADE.empty() and box_w >= 60 and box_h >= 60:
        search_y1 = max(0, y1 - int(round(0.08 * box_h)))
        search_y2 = min(h_img, y1 + int(round(0.85 * box_h)))
        roi = frame_bgr[search_y1:search_y2, x1:x2]
        if roi.size > 0:
            gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
            faces = _FACE_CASCADE.detectMultiScale(
                gray,
                scaleFactor=1.1,
                minNeighbors=4,
                minSize=(28, 28),
            )
            if len(faces) > 0:
                # Choose largest / upper-most face in ROI
                fx, fy, fw, fh = max(faces, key=lambda f: f[2] * f[3])
                abs_fx = x1 + int(fx)
                abs_fy = search_y1 + int(fy)
                pad_top = 0.55 * (frac / 0.30)
                hx1 = max(0, int(round(abs_fx - 0.25 * fw)))
                hx2 = min(w_img, int(round(abs_fx + 1.25 * fw)))
                hy1 = max(0, int(round(abs_fy - pad_top * fh)))
                hy2 = min(h_img, int(round(abs_fy + 1.05 * fh)))
                if hx2 > hx1 and hy2 > hy1:
                    return frame_bgr[hy1:hy2, hx1:hx2].copy(), (hx1, hy1, hx2, hy2)

    # Fallback: top `head_frac` of person bounding box (profiles, rear views, distant workers)
    head_h = max(12, int(round(box_h * frac)))
    if box_w > head_h * 1.6:
        margin_x = int(round((box_w - head_h * 1.35) * 0.5))
        hx1 = max(x1, x1 + max(0, margin_x))
        hx2 = min(x2, x2 - max(0, margin_x))
    else:
        hx1, hx2 = x1, x2

    hy1 = y1
    hy2 = min(y2, y1 + head_h)
    if hx2 <= hx1 or hy2 <= hy1:
        return None, (hx1, hy1, hx2, hy2)

    crop = frame_bgr[hy1:hy2, hx1:hx2].copy()
    return crop, (hx1, hy1, hx2, hy2)
