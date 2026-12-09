"""
live/server.py
FastAPI router for the Live PPE Monitor:
  - GET /live/stream          : MJPEG annotated live webcam (or demo video) stream
  - GET /live/events          : Last 20 logged alert events + violation counter JSON
  - GET /live/capture/{name}  : Saved real frame image for an alert event
  - GET /live                 : Standalone Live Monitor HTML view
"""
import asyncio
import os
import time
from pathlib import Path
from typing import Any, Dict, Iterator, Optional

import cv2
import numpy as np
from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse

from live.alerts import DEFAULT_LOG_PATH, read_events
from live.pipeline import CAPTURES_DIR, LIVE_DIR, PPEMonitorEngine, open_video_source

router = APIRouter(tags=["live"])

# Lazy cached runtime state (initialized only when /live/stream starts)
_SHARED_DETECTOR = None
_SHARED_CLASSIFIER = None
_LIVE_TELEMETRY: Dict[str, Any] = {
    "active": False,
    "source": "idle",
    "status": "IDLE",
    "consec_violations": 0,
    "persist_target": 10,
    "fps": 0.0,
}


def _get_engine(
    *,
    source_desc: str,
    persist: int,
    cooldown: float,
    head_frac: float,
    mirror: bool,
    enable_telegram: bool,
    restore: bool,
    stride: int,
) -> PPEMonitorEngine:
    global _SHARED_DETECTOR, _SHARED_CLASSIFIER
    if _SHARED_DETECTOR is None:
        from live.detector import PersonDetector

        _SHARED_DETECTOR = PersonDetector(conf=0.35, imgsz=384)
    if _SHARED_CLASSIFIER is None:
        from live.classifier import PPEHeadClassifier

        _SHARED_CLASSIFIER = PPEHeadClassifier(use_restore=restore)

    return PPEMonitorEngine(
        camera_id=source_desc,
        persist=persist,
        cooldown=cooldown,
        head_frac=head_frac,
        mirror=mirror,
        enable_telegram=enable_telegram,
        use_restore=restore,
        stride=stride,
        detector=_SHARED_DETECTOR,
        classifier=_SHARED_CLASSIFIER,
    )


def _status_card_jpeg(title: str, subtitle: str) -> bytes:
    """Render an informative status JPEG over the clean site preview if no camera/video exists."""
    placeholder_path = LIVE_DIR.parent / "dashboard" / "static" / "assets" / "placeholder_site.jpg"
    if placeholder_path.exists():
        img = cv2.imread(str(placeholder_path))
        img = cv2.resize(img, (640, 480), interpolation=cv2.INTER_AREA) if img is not None else np.zeros((480, 640, 3), dtype=np.uint8)
    else:
        img = np.zeros((480, 640, 3), dtype=np.uint8)
        img[:] = (22, 27, 38)
    overlay = img.copy()
    cv2.rectangle(overlay, (0, 360), (640, 480), (15, 23, 42), -1)
    cv2.addWeighted(overlay, 0.82, img, 0.18, 0, img)
    cv2.putText(img, f"PPE-VisionAI Live Monitor | {title}", (20, 398), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (129, 140, 248), 2)
    cv2.putText(img, subtitle, (20, 430), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (226, 232, 240), 1)
    cv2.putText(
        img,
        "Run CLI: python live/pipeline.py --source 0 --mirror --show",
        (20, 458),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.46,
        (148, 163, 184),
        1,
    )
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 88])
    return buf.tobytes() if ok else b""


def _mjpeg_generator(
    *,
    source: str,
    persist: int,
    cooldown: float,
    head_frac: float,
    mirror: bool,
    no_alert: bool,
    restore: bool,
    max_frames: int,
) -> Iterator[bytes]:
    cap, resolved = open_video_source(source)

    # Automatic fallback to backup demo video if webcam is unavailable
    if cap is None:
        for fallback_name in ("demo.mp4", str(LIVE_DIR / "demo.mp4")):
            if Path(fallback_name).exists():
                cap, resolved = open_video_source(fallback_name)
                if cap is not None:
                    break

    if cap is None:
        _LIVE_TELEMETRY.update({"active": False, "source": "unavailable", "status": "NO CAMERA", "fps": 0.0})
        frame_bytes = _status_card_jpeg(
            "Webcam not detected (tried indexes 0, 1, 2)",
            "Connect a webcam or pass ?source=live/demo.mp4",
        )
        sent = 0
        try:
            while max_frames <= 0 or sent < max_frames:
                yield (
                    b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + frame_bytes + b"\r\n"
                )
                sent += 1
                time.sleep(0.5)
        finally:
            _LIVE_TELEMETRY["active"] = False
        return

    is_cam = resolved.startswith("webcam:")
    engine = _get_engine(
        source_desc=resolved,
        persist=persist,
        cooldown=cooldown,
        head_frac=head_frac,
        mirror=mirror,
        enable_telegram=(not no_alert),
        restore=restore,
        stride=(2 if is_cam else 1),
    )
    _LIVE_TELEMETRY.update({
        "active": True,
        "source": resolved,
        "status": "MONITORING",
        "consec_violations": 0,
        "persist_target": persist,
        "fps": 0.0,
    })

    frames_sent = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                if not is_cam and cap.get(cv2.CAP_PROP_POS_FRAMES) > 0:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue
                break

            annotated, info = engine.process_frame(frame)
            _LIVE_TELEMETRY.update({
                "active": True,
                "source": resolved,
                "status": info["status"],
                "consec_violations": info["consec_violations"],
                "persist_target": info["persist_target"],
                "fps": info["fps"],
            })

            enc_ok, buf = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 82])
            if enc_ok:
                yield (
                    b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + buf.tobytes() + b"\r\n"
                )
                frames_sent += 1
                if max_frames > 0 and frames_sent >= max_frames:
                    break
            if not is_cam:
                time.sleep(0.03)
    finally:
        cap.release()
        _LIVE_TELEMETRY["active"] = False


@router.get("/live/stream")
async def live_stream(
    source: str = Query("0", description="Webcam index (0, 1, 2) or video file path"),
    persist: int = Query(10, ge=1, le=120),
    cooldown: float = Query(30.0, ge=0.0, le=600.0),
    head_frac: float = Query(0.30, ge=0.10, le=0.65),
    mirror: bool = Query(False),
    no_alert: bool = Query(False),
    restore: bool = Query(False),
    max_frames: int = Query(0, ge=0),
):
    """MJPEG annotated live video stream."""
    gen = _mjpeg_generator(
        source=source,
        persist=persist,
        cooldown=cooldown,
        head_frac=head_frac,
        mirror=mirror,
        no_alert=no_alert,
        restore=restore,
        max_frames=max_frames,
    )
    return StreamingResponse(gen, media_type="multipart/x-mixed-replace; boundary=frame")


@router.get("/live/events")
def live_events(limit: int = Query(20, ge=1, le=100)):
    """Return latest logged PPE alert events and total violation counter."""
    data = read_events(limit=limit, log_path=DEFAULT_LOG_PATH)
    tg_ok = bool(os.environ.get("TELEGRAM_BOT_TOKEN", "").strip() and os.environ.get("TELEGRAM_CHAT_ID", "").strip())
    return {
        "status": "success",
        "total_violations": data["total_violations"],
        "events": data["events"],
        "live_status": dict(_LIVE_TELEMETRY),
        "telegram_configured": tg_ok,
    }


@router.get("/live/capture/{filename}")
def live_capture_image(filename: str):
    """Serve saved real camera frame for a logged violation."""
    safe_name = os.path.basename(filename)
    target = CAPTURES_DIR / safe_name
    if not target.exists():
        raise HTTPException(status_code=404, detail="Capture image not found")
    return FileResponse(str(target), media_type="image/jpeg")


@router.get("/live", response_class=HTMLResponse)
def live_monitor_page():
    """Standalone Live PPE Monitor HTML page."""
    return """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <title>Live PPE Monitor — PPE-VisionAI</title>
  <style>
    body { font-family: system-ui, sans-serif; background:#0f172a; color:#f1f5f9; margin:0; padding:24px; }
    .wrap { max-width:1120px; margin:0 auto; }
    .card { background:#1e293b; border:1px solid #334155; border-radius:12px; padding:16px; margin-bottom:16px; }
    .grid { display:grid; grid-template-columns: 2fr 1fr; gap:16px; }
    @media(max-width:900px){ .grid{ grid-template-columns:1fr; } }
    img { width:100%; border-radius:8px; background:#020617; }
    table { width:100%; border-collapse:collapse; font-size:13px; }
    th, td { text-align:left; padding:8px; border-bottom:1px solid #334155; }
    .pill { display:inline-block; padding:4px 10px; border-radius:999px; font-size:12px; font-weight:700; }
    .red { background:#7f1d1d; color:#fecaca; }
    .green { background:#14532d; color:#bbf7d0; }
  </style>
</head>
<body>
  <div class="wrap">
    <h2>Live PPE Monitor (YOLOv8n + AE-SVM) &mdash; <a href="/" style="color:#818cf8">Back to Main Dashboard</a></h2>
    <div class="grid">
      <div class="card">
        <img id="stream" src="/live/stream?source=0" alt="Live PPE Stream" />
      </div>
      <div class="card">
        <div>Violations Logged: <strong id="vcount" style="font-size:28px; color:#f87171;">0</strong></div>
        <div style="margin:8px 0;">Status: <span id="status" class="pill green">IDLE</span></div>
        <h3>Latest Alerts</h3>
        <table>
          <thead><tr><th>Time</th><th>Label</th><th>Score</th><th>Photo</th></tr></thead>
          <tbody id="tbody"><tr><td colspan="4">Loading...</td></tr></tbody>
        </table>
      </div>
    </div>
  </div>
  <script>
    async function refresh() {
      const r = await fetch('/live/events');
      const d = await r.json();
      document.getElementById('vcount').textContent = d.total_violations ?? 0;
      const st = (d.live_status && d.live_status.status) || 'IDLE';
      const el = document.getElementById('status');
      el.textContent = st;
      el.className = 'pill ' + (st.includes('NO HELMET') ? 'red' : 'green');
      const rows = (d.events || []).map(ev => {
        const fname = (ev.image_path || '').split('/').pop();
        const link = fname ? `<a href="/live/capture/${fname}" target="_blank" style="color:#818cf8">View</a>` : '-';
        return `<tr><td>${ev.timestamp || ''}</td><td>${ev.label || ''}</td><td>${Number(ev.score||0).toFixed(2)}</td><td>${link}</td></tr>`;
      }).join('');
      document.getElementById('tbody').innerHTML = rows || '<tr><td colspan="4">No violations logged yet.</td></tr>';
    }
    refresh();
    setInterval(refresh, 2000);
  </script>
</body>
</html>"""
