# Live PPE Monitor — Quickstart & Viva Guide

## How to Run (5 Lines)
1. `pip install -r live/requirements_live.txt`
2. Set optional Telegram alerts: `set TELEGRAM_BOT_TOKEN=...` and `set TELEGRAM_CHAT_ID=...`
3. Start the webcam pipeline: `python live/pipeline.py --source 0 --mirror --show`
4. Or run with backup video / optional crop denoising: `python live/pipeline.py --source demo.mp4 --show` (add `--restore` to denoise blurry crops)
5. Or open the dashboard `python run_server.py` and click **Live Monitor** at `http://127.0.0.1:8000` (or `http://127.0.0.1:8000/live`)

## How It Works (For Viva — 5 Lines)
1. **Person Detection**: Pretrained `YOLOv8n` (`yolov8n.pt`, COCO class `0` = `person`) locates worker bounding boxes in 640×480 frames.
2. **Head Crop & Model 1 Preprocessing**: The top `head-frac` (`0.30`) of each worker box is resized with `PIL LANCZOS` to `64×64` RGB `[0, 1]`—matching the Model 1 dashboard pipeline exactly.
3. **Feature Encoding & SVM Classification**: Our frozen Model 1 ConvAE (`artifacts/autoencoder/ae_best.pt`) encodes each crop into a `256-d` latent vector, standardized via `scaler.joblib` and classified (`head` vs `helmet`) by the balanced RBF `svm_model.joblib`.
4. **Persistence & Cooldown**: To avoid single-frame flicker, an alert triggers only after `N` (`10`) consecutive `"head"` frames and respects a per-camera cooldown (`30s`).
5. **Real-Frame Alerting**: When triggered, the real annotated camera frame (never GAN/diffusion-generated) is saved under `live/captures/`, logged to `live/events.jsonl`, and sent via Telegram Bot `sendPhoto` (with graceful offline fallback).
