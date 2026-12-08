"""
live/alerts.py
Alert delivery via Telegram Bot API (sendPhoto) + structured JSONL event logging.
Never raises on missing credentials, network errors, or missing image files.
"""
import json
import os
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import requests

LIVE_DIR = Path(__file__).resolve().parent
DEFAULT_LOG_PATH = LIVE_DIR / "events.jsonl"


def _append_event(event: Dict[str, Any], log_path: Path = DEFAULT_LOG_PATH) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(event, ensure_ascii=False) + "\n")


def send_alert(
    image_path: str,
    text: str,
    *,
    label: str = "head",
    score: float = 0.0,
    timestamp: Optional[str] = None,
    camera_id: str = "cam0",
    enable_telegram: bool = True,
    log_path: Path = DEFAULT_LOG_PATH,
) -> Dict[str, Any]:
    """
    Send a PPE violation alert with the REAL annotated camera frame via Telegram
    and append a record to live/events.jsonl.
    Falls back cleanly to console + JSONL log if Telegram credentials or network are unavailable.
    """
    ts = timestamp or datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
    chat_id = os.environ.get("TELEGRAM_CHAT_ID", "").strip()

    telegram_sent = False
    telegram_status = "disabled (--no-alert)"

    if enable_telegram:
        if not token or not chat_id:
            telegram_status = "skipped (TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID not set)"
        elif not image_path or not os.path.exists(image_path):
            telegram_status = f"skipped (image missing: {image_path})"
        else:
            url = f"https://api.telegram.org/bot{token}/sendPhoto"
            try:
                with open(image_path, "rb") as photo_file:
                    resp = requests.post(
                        url,
                        data={"chat_id": chat_id, "caption": text},
                        files={"photo": photo_file},
                        timeout=8,
                    )
                if resp.ok:
                    telegram_sent = True
                    telegram_status = "sent"
                else:
                    telegram_status = f"http_{resp.status_code}: {resp.text[:120]}"
            except Exception as exc:
                telegram_status = f"network_error: {exc}"

    rel_img = str(image_path)
    try:
        rel_img = str(Path(image_path).resolve().relative_to(LIVE_DIR.parent)).replace("\\", "/")
    except Exception:
        rel_img = str(image_path).replace("\\", "/")

    event = {
        "timestamp": ts,
        "label": label,
        "score": round(float(score), 4),
        "image_path": rel_img,
        "camera_id": camera_id,
        "message": text,
        "telegram_sent": telegram_sent,
        "telegram_status": telegram_status,
    }
    _append_event(event, log_path=log_path)
    print(f"[ALERT] {text} | score={score:.2f} | image={rel_img} | telegram={telegram_status}", flush=True)
    return event


def read_events(limit: int = 20, log_path: Path = DEFAULT_LOG_PATH) -> Dict[str, Any]:
    """Return total violation count and up to `limit` latest events (newest first)."""
    if not log_path.exists():
        return {"total_violations": 0, "events": []}

    records: List[Dict[str, Any]] = []
    with open(log_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                continue

    latest = list(reversed(records[-max(1, int(limit)) :]))
    return {
        "total_violations": len(records),
        "events": latest,
    }
