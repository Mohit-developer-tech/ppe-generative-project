"""
live/pipeline.py
Main Live PPE Monitor loop:
  capture (webcam 0/1/2 with DSHOW on Windows, or backup video)
  -> optional horizontal mirror
  -> YOLO person detection (class 'person')
  -> top head_frac crop -> AE (256-d) + Balanced RBF SVM ('head' vs 'helmet')
  -> annotate REAL frame (FPS, HELMET OK / NO HELMET, N-frame persistence bar)
  -> N-consecutive-frame persistence + per-camera cooldown
  -> save real frame + send Telegram alert + log to live/events.jsonl
  -> cleanly release camera on exit.
"""
import argparse
import os
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from live.alerts import send_alert
from live.classifier import PPEHeadClassifier
from live.detector import PersonDetector, get_head_crop

LIVE_DIR = Path(__file__).resolve().parent
CAPTURES_DIR = LIVE_DIR / "captures"


def open_video_source(source: str) -> Tuple[Optional[cv2.VideoCapture], str]:
    """
    Open a webcam index (with CAP_DSHOW and 0/1/2 fallback on Windows) or a video file.
    Sets capture size to 640x480 for low-latency CPU processing.
    Returns (cap, resolved_description) or (None, reason).
    """
    src_str = str(source).strip()
    is_cam = src_str.isdigit()

    if is_cam:
        base_idx = int(src_str)
        candidate_indices = [base_idx] + [i for i in (0, 1, 2) if i != base_idx]
        backends = [cv2.CAP_DSHOW, cv2.CAP_ANY] if os.name == "nt" else [cv2.CAP_ANY]

        for idx in candidate_indices:
            for backend in backends:
                cap = cv2.VideoCapture(idx, backend)
                if cap is not None and cap.isOpened():
                    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                    ok, test_frame = cap.read()
                    if ok and test_frame is not None and test_frame.size > 0:
                        return cap, f"webcam:{idx}"
                    cap.release()
        return None, f"No webcam opened (tried indexes {candidate_indices})."

    video_path = Path(src_str)
    if not video_path.exists() and not video_path.is_absolute():
        alt = LIVE_DIR / src_str
        if alt.exists():
            video_path = alt

    if not video_path.exists():
        return None, f"Video source not found: {src_str}"

    cap = cv2.VideoCapture(str(video_path))
    if cap is not None and cap.isOpened():
        return cap, f"video:{video_path.name}"
    if cap is not None:
        cap.release()
    return None, f"Failed to open video file: {video_path}"


class PPEMonitorEngine:
    """Stateful per-camera pipeline with N-frame persistence, cooldown, and HUD overlay."""

    def __init__(
        self,
        *,
        camera_id: str = "cam0",
        persist: int = 10,
        cooldown: float = 30.0,
        head_frac: float = 0.30,
        mirror: bool = False,
        enable_telegram: bool = True,
        use_restore: bool = False,
        stride: int = 1,
        detector: Optional[PersonDetector] = None,
        classifier: Optional[PPEHeadClassifier] = None,
    ):
        self.camera_id = camera_id
        self.persist = max(1, int(persist))
        self.cooldown = max(0.0, float(cooldown))
        self.head_frac = float(np.clip(head_frac, 0.10, 0.65))
        self.mirror = bool(mirror)
        self.enable_telegram = bool(enable_telegram)
        self.use_restore = bool(use_restore)
        self.stride = max(1, int(stride))

        self.detector = detector or PersonDetector(conf=0.35, imgsz=384)
        self.classifier = classifier or PPEHeadClassifier(use_restore=self.use_restore)

        self.frame_idx = 0
        self.consec_violations = 0
        self.last_alert_ts = -1e9
        self.alerts_sent = 0
        self._last_detections: List[Dict[str, Any]] = []
        self._fps_ema = 0.0
        self._prev_time = None

    def process_frame(self, frame_bgr: np.ndarray) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Process one BGR frame, annotate boxes/HUD, and trigger persistent alerts."""
        t_start = time.perf_counter()

        frame = cv2.flip(frame_bgr, 1) if self.mirror else frame_bgr.copy()
        run_inference = (self.frame_idx % self.stride == 0) or (len(self._last_detections) == 0)
        self.frame_idx += 1

        if run_inference:
            detections: List[Dict[str, Any]] = []
            person_boxes = self.detector.detect_persons(frame)
            for pbox in person_boxes:
                crop_bgr, hbox = get_head_crop(frame, pbox, head_frac=self.head_frac)
                if crop_bgr is None:
                    continue
                label, score = self.classifier.predict(crop_bgr, restore=self.use_restore)
                detections.append({
                    "person_box": pbox[:4],
                    "person_conf": pbox[4],
                    "head_box": hbox,
                    "label": label,
                    "score": float(score),
                })
            self._last_detections = detections
        else:
            detections = self._last_detections

        t_end = time.perf_counter()
        dt = max(1e-3, (t_end - self._prev_time) if self._prev_time is not None else (t_end - t_start))
        self._prev_time = t_end
        inst_fps = min(120.0, 1.0 / dt)
        self._fps_ema = inst_fps if self._fps_ema == 0.0 else (0.8 * self._fps_ema + 0.2 * inst_fps)

        violation_scores = [d["score"] for d in detections if d["label"] == "head"]
        has_violation = len(violation_scores) > 0
        has_helmet = any(d["label"] == "helmet" for d in detections)

        if has_violation:
            self.consec_violations += 1
            status_text = "NO HELMET"
            status_color = (0, 0, 235)  # Red BGR
        elif has_helmet:
            self.consec_violations = 0
            status_text = "HELMET OK"
            status_color = (0, 195, 0)  # Green BGR
        else:
            self.consec_violations = 0
            status_text = "MONITORING"
            status_color = (200, 160, 40)

        annotated = self._draw_overlay(
            frame=frame,
            detections=detections,
            status_text=status_text,
            status_color=status_color,
            now_mono=time.monotonic(),
        )

        # Persistence + cooldown alert rule
        alert_event = None
        now_mono = time.monotonic()
        if has_violation and self.consec_violations >= self.persist:
            elapsed = now_mono - self.last_alert_ts
            if elapsed >= self.cooldown:
                self.last_alert_ts = now_mono
                self.alerts_sent += 1
                ts_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                file_ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
                CAPTURES_DIR.mkdir(parents=True, exist_ok=True)
                img_path = CAPTURES_DIR / f"alert_{file_ts}.jpg"
                cv2.imwrite(str(img_path), annotated)

                top_score = max(violation_scores)
                msg = f"PPE VIOLATION: no helmet detected, {ts_str}"
                alert_event = send_alert(
                    str(img_path),
                    msg,
                    label="head",
                    score=top_score,
                    timestamp=ts_str,
                    camera_id=self.camera_id,
                    enable_telegram=self.enable_telegram,
                )

        info = {
            "status": status_text,
            "consec_violations": self.consec_violations,
            "persist_target": self.persist,
            "fps": round(self._fps_ema, 1),
            "detections": len(detections),
            "alert_triggered": alert_event is not None,
            "alert_event": alert_event,
        }
        return annotated, info

    def _draw_overlay(
        self,
        frame: np.ndarray,
        detections: List[Dict[str, Any]],
        status_text: str,
        status_color: Tuple[int, int, int],
        now_mono: float,
    ) -> np.ndarray:
        vis = frame.copy()

        # Draw worker + head crop boxes
        for det in detections:
            px1, py1, px2, py2 = det["person_box"]
            hx1, hy1, hx2, hy2 = det["head_box"]
            label = det["label"]
            score = det["score"]
            color = (0, 0, 255) if label == "head" else (0, 200, 0)

            cv2.rectangle(vis, (px1, py1), (px2, py2), (180, 180, 180), 1)
            cv2.rectangle(vis, (hx1, hy1), (hx2, hy2), color, 2)

            tag = f"{label.upper()} ({score:.2f})"
            (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
            ty = max(th + 8, hy1)
            cv2.rectangle(vis, (hx1, ty - th - 8), (hx1 + tw + 10, ty), color, -1)
            cv2.putText(vis, tag, (hx1 + 5, ty - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)

        # HUD panel top-left
        cv2.rectangle(vis, (10, 10), (345, 108), (18, 22, 30), -1)
        cv2.rectangle(vis, (10, 10), (345, 108), status_color, 2)
        cv2.putText(vis, status_text, (20, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.85, status_color, 2)
        cv2.putText(vis, f"FPS: {self._fps_ema:.1f}", (230, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (235, 240, 245), 1)

        # Persistence progress bar (0 -> N)
        ratio = min(1.0, self.consec_violations / float(self.persist))
        bar_x, bar_y, bar_w, bar_h = 20, 52, 200, 16
        cv2.rectangle(vis, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (55, 65, 81), -1)
        fill_w = int(round(bar_w * ratio))
        if fill_w > 0:
            bar_col = (0, 0, 255) if self.consec_violations >= self.persist else (0, 165, 255)
            cv2.rectangle(vis, (bar_x, bar_y), (bar_x + fill_w, bar_y + bar_h), bar_col, -1)
        cv2.putText(
            vis,
            f"{self.consec_violations}/{self.persist}",
            (bar_x + bar_w + 10, bar_y + 13),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (235, 240, 245),
            1,
        )

        # Cooldown & alert counter line
        rem = max(0.0, self.cooldown - (now_mono - self.last_alert_ts))
        cd_str = f"Cooldown: {rem:.0f}s" if rem > 0.1 and self.alerts_sent > 0 else "Cooldown: READY"
        cv2.putText(
            vis,
            f"Alerts: {self.alerts_sent}  |  {cd_str}",
            (20, 94),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (200, 210, 225),
            1,
        )
        return vis


def run_pipeline(
    source: str = "0",
    persist: int = 10,
    cooldown: float = 30.0,
    head_frac: float = 0.30,
    mirror: bool = False,
    no_alert: bool = False,
    show: bool = False,
    restore: bool = False,
    stride: Optional[int] = None,
    max_frames: int = 0,
) -> int:
    """Run the Live PPE Monitor loop end-to-end and release camera cleanly on exit."""
    cap, resolved = open_video_source(source)
    if cap is None:
        print(f"[live.pipeline] {resolved} Exiting cleanly.", flush=True)
        return 0

    eff_stride = stride if stride is not None else (2 if str(source).strip().isdigit() else 1)
    engine = PPEMonitorEngine(
        camera_id=resolved,
        persist=persist,
        cooldown=cooldown,
        head_frac=head_frac,
        mirror=mirror,
        enable_telegram=(not no_alert),
        use_restore=restore,
        stride=eff_stride,
    )

    print(
        f"[live.pipeline] Started on {resolved} | persist={persist} | cooldown={cooldown}s "
        f"| head_frac={head_frac} | stride={eff_stride} | telegram={not no_alert} | restore={restore}",
        flush=True,
    )

    frames_seen = 0
    gui_ok = bool(show)
    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            frames_seen += 1
            annotated, info = engine.process_frame(frame)

            if frames_seen % 15 == 0 or info["alert_triggered"]:
                print(
                    f"[frame {frames_seen}] status={info['status']} "
                    f"persist={info['consec_violations']}/{info['persist_target']} "
                    f"fps={info['fps']} detections={info['detections']}",
                    flush=True,
                )

            if gui_ok:
                try:
                    cv2.imshow("PPE-VisionAI Live Monitor (q to quit)", annotated)
                    if (cv2.waitKey(1) & 0xFF) in (ord("q"), 27):
                        break
                except cv2.error as exc:
                    print(f"[live.pipeline] OpenCV display unavailable ({exc}); continuing headless.", flush=True)
                    gui_ok = False

            if max_frames > 0 and frames_seen >= max_frames:
                break
    except KeyboardInterrupt:
        print("\n[live.pipeline] Interrupted by user.", flush=True)
    finally:
        cap.release()
        try:
            cv2.destroyAllWindows()
        except Exception:
            pass
        print(
            f"[live.pipeline] Camera released cleanly. Processed {frames_seen} frames, alerts_sent={engine.alerts_sent}.",
            flush=True,
        )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Live PPE Monitor (YOLOv8n person + ConvAE-SVM head/helmet)")
    parser.add_argument("--source", default="0", help="Webcam index (0, 1, 2) or backup video path (e.g. demo.mp4)")
    parser.add_argument("--persist", type=int, default=10, help="Consecutive violation frames before alert (default: 10)")
    parser.add_argument("--cooldown", type=float, default=30.0, help="Seconds between alerts per camera (default: 30)")
    parser.add_argument("--head-frac", type=float, default=0.30, help="Top fraction of person box cropped as head (default: 0.30)")
    parser.add_argument("--mirror", action="store_true", help="Flip webcam frame horizontally")
    parser.add_argument("--no-alert", action="store_true", help="Disable Telegram sending (log + console only)")
    parser.add_argument("--show", action="store_true", help="Show OpenCV annotated preview window")
    parser.add_argument("--restore", action="store_true", help="Enable Diffusion restoration on blurry head crops before classification")
    parser.add_argument("--stride", type=int, default=None, help="Run inference every Nth frame (default: 2 for webcam, 1 for video)")
    parser.add_argument("--max-frames", type=int, default=0, help="Optional frame limit (0 = unlimited)")
    args = parser.parse_args()

    return run_pipeline(
        source=args.source,
        persist=args.persist,
        cooldown=args.cooldown,
        head_frac=args.head_frac,
        mirror=args.mirror,
        no_alert=args.no_alert,
        show=args.show,
        restore=args.restore,
        stride=args.stride,
        max_frames=args.max_frames,
    )


if __name__ == "__main__":
    raise SystemExit(main())
