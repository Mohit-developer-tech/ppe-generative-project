"""
live/classifier.py
Reuses the existing Model 1 trained ConvAE encoder (256-d latent) + StandardScaler
+ balanced RBF SVM in read-only eval() mode with torch.no_grad().

Exact preprocessing matches dashboard/app.py (/api/predict):
  BGR -> RGB -> PIL LANCZOS resize (64, 64) -> torchvision ToTensor() [0, 1]
  -> ConvAE latent (256-d) -> StandardScaler -> balanced RBF SVM + decision softmax.

Optional restore=True runs the existing Diffusion Restoration model on the 64x64
head crop prior to encoding (disabled by default; alerts always use the real frame).
"""
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import joblib
import numpy as np
import torch
from PIL import Image
from torchvision import transforms

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dashboard.model_def import ConvAE


class PPEHeadClassifier:
    """Loads existing read-only ConvAE + StandardScaler + RBF SVM checkpoints."""

    def __init__(self, use_restore: bool = False):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.use_restore = bool(use_restore)
        self.to_tensor = transforms.ToTensor()

        artifacts_dir = PROJECT_ROOT / "artifacts" / "autoencoder"
        results_dir = PROJECT_ROOT / "results" / "autoencoder"

        # 1. Config & class names
        cfg_path = results_dir / "model_config.json"
        if cfg_path.exists():
            with open(cfg_path, "r", encoding="utf-8") as f:
                cfg = json.load(f)
        else:
            cfg = {"latent_dim": 256}
        latent_dim = int(cfg.get("latent_dim", 256))

        cls_path = results_dir / "class_names.json"
        if cls_path.exists():
            with open(cls_path, "r", encoding="utf-8") as f:
                raw_cls = json.load(f)
                self.class_names: List[str] = (
                    [raw_cls[str(i)] for i in range(len(raw_cls))]
                    if isinstance(raw_cls, dict)
                    else list(raw_cls)
                )
        else:
            self.class_names = ["head", "helmet", "vest"]

        # 2. Load ConvAE checkpoint in read-only eval mode
        ae_path = artifacts_dir / "ae_best.pt"
        if not ae_path.exists():
            ae_path = results_dir / "ae_best.pt"
        if not ae_path.exists():
            raise FileNotFoundError(f"Autoencoder checkpoint not found in {artifacts_dir} or {results_dir}")

        self.ae_model = ConvAE(in_channels=3, latent_dim=latent_dim).to(self.device)
        ckpt = torch.load(str(ae_path), map_location=self.device)
        state = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
        self.ae_model.load_state_dict(state)
        self.ae_model.eval()

        # 3. Load Scaler & Balanced RBF SVM
        scaler_path = artifacts_dir / "scaler.joblib"
        svm_path = artifacts_dir / "svm_model.joblib"
        if not scaler_path.exists() or not svm_path.exists():
            raise FileNotFoundError(f"Scaler/SVM not found in {artifacts_dir}")

        self.scaler = joblib.load(str(scaler_path))
        self.svm = joblib.load(str(svm_path))

        # 4. Lazy Diffusion restorer (only loaded when --restore is requested)
        self._restorer_loaded = False
        self._diff_model = None
        self._reg_model = None
        self._diff_schedule = None
        if self.use_restore:
            self._init_restorer()

    def _init_restorer(self) -> None:
        if self._restorer_loaded:
            return
        try:
            from common.diffusion import (
                ConditionalUNet,
                DiffusionSchedule,
                RegressionUNet,
                sample_ddim,
            )

            diff_dir = PROJECT_ROOT / "artifacts" / "diffusion"
            diff_cfg = PROJECT_ROOT / "results" / "diffusion" / "model_config.json"
            base_ch = 32
            if diff_cfg.exists():
                with open(diff_cfg, "r", encoding="utf-8") as f:
                    base_ch = int(json.load(f).get("base_channels", 32))

            diff_ckpt = diff_dir / "diffusion_best.pt"
            reg_ckpt = diff_dir / "regression_best.pt"
            if not diff_ckpt.exists() or not reg_ckpt.exists():
                print("[live.classifier] Diffusion weights not found; continuing without --restore.")
                self._restorer_loaded = True
                return

            self._diff_model = ConditionalUNet(in_channels=6, out_channels=3, base_channels=base_ch).to(self.device)
            d_obj = torch.load(str(diff_ckpt), map_location=self.device)
            d_state = d_obj.get("ema_state_dict", d_obj.get("model_state_dict", d_obj))
            self._diff_model.load_state_dict(d_state, strict=False)
            self._diff_model.eval()

            self._reg_model = RegressionUNet(base_channels=base_ch).to(self.device)
            r_obj = torch.load(str(reg_ckpt), map_location=self.device)
            r_state = r_obj.get("model_state_dict", r_obj) if isinstance(r_obj, dict) and "model_state_dict" in r_obj else r_obj
            self._reg_model.load_state_dict(r_state, strict=False)
            self._reg_model.eval()

            self._diff_schedule = DiffusionSchedule(timesteps=1000, device=self.device)
            self._sample_ddim = sample_ddim
        except Exception as exc:
            print(f"[live.classifier] Could not initialize Diffusion restorer ({exc}); running raw crop.")
            self._diff_model = None
        finally:
            self._restorer_loaded = True

    def _preprocess_bgr(self, crop_bgr: np.ndarray) -> torch.Tensor:
        """Exact Model 1 preprocessing: BGR -> RGB -> PIL 64x64 LANCZOS -> ToTensor [0, 1]."""
        rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb)
        pil_64 = pil_img.resize((64, 64), Image.Resampling.LANCZOS)
        return self.to_tensor(pil_64).unsqueeze(0).to(self.device)

    def _restore_crop_tensor(self, x_01: torch.Tensor) -> torch.Tensor:
        """Run anchored DDIM restoration on a 64x64 [0, 1] crop tensor."""
        if not self._restorer_loaded:
            self._init_restorer()
        if self._diff_model is None or self._diff_schedule is None:
            return x_01
        deg_m11 = x_01 * 2.0 - 1.0
        with torch.no_grad():
            if self._reg_model is not None:
                reg_m11 = self._reg_model(deg_m11)
                anchor_t = min(90, self._diff_schedule.timesteps - 1)
                t_t = torch.full((deg_m11.size(0),), anchor_t, device=self.device, dtype=torch.long)
                abar = self._diff_schedule._extract(self._diff_schedule.alphas_cumprod, t_t, reg_m11.shape)
                x = torch.sqrt(abar) * reg_m11
                restored_m11 = x
                steps = np.flip(np.linspace(0, anchor_t, 8, dtype=int))
                for i, t_idx in enumerate(steps):
                    prev_t = steps[i + 1] if i + 1 < len(steps) else -1
                    t = torch.full((deg_m11.size(0),), int(t_idx), device=self.device, dtype=torch.long)
                    eps = self._diff_model(restored_m11, deg_m11, t)
                    ab_t = self._diff_schedule._extract(self._diff_schedule.alphas_cumprod, t, restored_m11.shape)
                    if prev_t >= 0:
                        t_p = torch.full((deg_m11.size(0),), int(prev_t), device=self.device, dtype=torch.long)
                        ab_p = self._diff_schedule._extract(self._diff_schedule.alphas_cumprod, t_p, restored_m11.shape)
                    else:
                        ab_p = torch.ones_like(ab_t)
                    x0 = torch.clamp((restored_m11 - torch.sqrt(1.0 - ab_t) * eps) / torch.sqrt(ab_t), -1.0, 1.0)
                    restored_m11 = torch.sqrt(ab_p) * x0 + torch.sqrt(torch.clamp(1.0 - ab_p, min=0.0)) * eps
                return torch.clamp((restored_m11 + 1.0) / 2.0, 0.0, 1.0).to(self.device)
            restored_01 = self._sample_ddim(self._diff_model, deg_m11, self._diff_schedule, steps=10, device=self.device)
        return restored_01.to(self.device)

    def predict_detailed(self, crop_bgr: np.ndarray, restore: Optional[bool] = None) -> Tuple[str, float, Dict[str, float]]:
        """
        Predict 3-class label & softmax scores matching dashboard/app.py (/api/predict).
        Returns (predicted_class, top_score, class_scores_dict).
        """
        if crop_bgr is None or crop_bgr.size == 0:
            return "head", 0.0, {c: 0.0 for c in self.class_names}

        x = self._preprocess_bgr(crop_bgr)
        should_restore = self.use_restore if restore is None else bool(restore)
        if should_restore:
            x = self._restore_crop_tensor(x)

        with torch.no_grad():
            _, z = self.ae_model(x)
        z_np = z.cpu().numpy()

        z_scaled = self.scaler.transform(z_np)
        pred_idx = int(self.svm.predict(z_scaled)[0])
        pred_class = self.class_names[pred_idx]

        decision = self.svm.decision_function(z_scaled)[0]
        exp_d = np.exp(decision - np.max(decision))
        softmax_scores = exp_d / np.sum(exp_d)
        class_scores = {c: round(float(s), 4) for c, s in zip(self.class_names, softmax_scores)}
        return pred_class, float(class_scores[pred_class]), class_scores

    def predict(self, crop_bgr: np.ndarray, restore: Optional[bool] = None) -> Tuple[str, float]:
        """
        Classify a BGR head crop into ('head' | 'helmet', score).
        If the 3-class SVM predicts 'head' or 'helmet', returns that exact label and score.
        If background/torso triggers 'vest' on a head box, maps cleanly between 'head' and 'helmet'
        by their relative SVM decision scores.
        """
        pred_class, score, class_scores = self.predict_detailed(crop_bgr, restore=restore)
        if pred_class in ("head", "helmet"):
            return pred_class, score

        h_score = class_scores.get("head", 0.0)
        hl_score = class_scores.get("helmet", 0.0)
        denom = max(1e-8, h_score + hl_score)
        if h_score >= hl_score:
            return "head", round(float(h_score / denom), 4)
        return "helmet", round(float(hl_score / denom), 4)


_DEFAULT_CLASSIFIER: Optional[PPEHeadClassifier] = None


def get_classifier(use_restore: bool = False) -> PPEHeadClassifier:
    global _DEFAULT_CLASSIFIER
    if _DEFAULT_CLASSIFIER is None:
        _DEFAULT_CLASSIFIER = PPEHeadClassifier(use_restore=use_restore)
    elif use_restore and not _DEFAULT_CLASSIFIER.use_restore:
        _DEFAULT_CLASSIFIER.use_restore = True
        _DEFAULT_CLASSIFIER._init_restorer()
    return _DEFAULT_CLASSIFIER


def predict(crop_bgr: np.ndarray, restore: bool = False) -> Tuple[str, float]:
    """Module-level helper: predict(crop_bgr) -> (label, score)."""
    return get_classifier(use_restore=restore).predict(crop_bgr, restore=restore)


def _run_self_test() -> int:
    """Self-test: classify known test crops and verify exact match with dashboard /api/predict."""
    from fastapi.testclient import TestClient
    from dashboard.app import app

    clf = PPEHeadClassifier(use_restore=False)
    client = TestClient(app)

    samples = []
    for cls_name in ("head", "helmet"):
        folder = PROJECT_ROOT / "crops_64" / "test" / cls_name
        files = sorted(folder.glob("*.png"))
        if files:
            samples.append((cls_name, files[0]))

    if not samples:
        print("[self-test] No test crops found in crops_64/test/{head,helmet}.")
        return 1

    all_match = True
    for expected, img_path in samples:
        bgr = cv2.imread(str(img_path))
        pred_cls, pred_score, all_scores = clf.predict_detailed(bgr)

        with open(img_path, "rb") as f:
            resp = client.post("/api/predict", files={"file": (img_path.name, f, "image/png")})
        dash = resp.json()
        dash_cls = dash["predicted_class"]
        dash_scores = dash["class_scores"]

        matched = (pred_cls == dash_cls) and (abs(pred_score - dash_scores[dash_cls]) < 1e-4)
        all_match = all_match and matched
        print(
            f"[self-test] {img_path.relative_to(PROJECT_ROOT)} | "
            f"live=({pred_cls}, {pred_score:.4f}) | "
            f"dashboard=({dash_cls}, {dash_scores[dash_cls]:.4f}) | "
            f"match={matched}"
        )

    return 0 if all_match else 1


if __name__ == "__main__":
    raise SystemExit(_run_self_test())
