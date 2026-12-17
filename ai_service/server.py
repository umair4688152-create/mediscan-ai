"""
Standalone AI Inference & Explainability Microservice (Port 8001).

Completely decoupled from the main backend application. Communicates over HTTP
JSON with internal service-token authentication. Loads versioned trained
artifacts from `model_registry/`, performs image quality assessment, runs
model inference + OOD checks, and generates Grad-CAM / Occlusion heatmaps.
"""

from __future__ import annotations

import base64
import io
import json
import os
import pickle
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
from PIL import Image

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from ai_service.model_core import (
    CLASSES,
    SpatialGAPCNN,
    compute_occlusion_map,
    extract_radiomics_features,
    preprocess_image_array,
)
from ai_service.quality import assess_image_quality

REGISTRY_DIR = ROOT_DIR / "model_registry"
SERVICE_TOKEN = os.environ.get("AI_SERVICE_TOKEN", "mediscan-internal-service-token-change-me")
CONFIDENCE_UNCERTAIN_THRESHOLD = float(os.environ.get("CONFIDENCE_UNCERTAIN_THRESHOLD", "0.60"))
OOD_DISTANCE_THRESHOLD = float(os.environ.get("OOD_DISTANCE_THRESHOLD", "3.20"))


def _apply_jet_colormap(heat_01: np.ndarray) -> np.ndarray:
    """Map normalized [0, 1] 2D activation map to RGB uint8 (H, W, 3) Jet-like palette."""
    v = np.clip(heat_01, 0.0, 1.0)
    r = np.clip(1.5 - np.abs(4.0 * v - 3.0), 0.0, 1.0)
    g = np.clip(1.5 - np.abs(4.0 * v - 2.0), 0.0, 1.0)
    b = np.clip(1.5 - np.abs(4.0 * v - 1.0), 0.0, 1.0)
    rgb = np.stack([r, g, b], axis=-1)
    return (rgb * 255.0).astype(np.uint8)


def _render_explainability_images(gray_u8: np.ndarray, heat_128: np.ndarray) -> Tuple[str, str, Dict]:
    """Render standalone heatmap PNG and blended X-ray overlay PNG as base64 strings."""
    h, w = gray_u8.shape[:2]
    heat_pil = Image.fromarray((np.clip(heat_128, 0, 1) * 255).astype(np.uint8), mode="L").resize(
        (w, h), Image.Resampling.BICUBIC
    )
    heat_full = np.asarray(heat_pil, dtype=np.float32) / 255.0
    heat_rgb = _apply_jet_colormap(heat_full)

    base_rgb = np.stack([gray_u8, gray_u8, gray_u8], axis=-1).astype(np.float32)
    alpha = (0.15 + 0.55 * heat_full)[:, :, np.newaxis]
    overlay_rgb = np.clip(base_rgb * (1.0 - alpha) + heat_rgb.astype(np.float32) * alpha, 0, 255).astype(np.uint8)

    buf_h = io.BytesIO()
    Image.fromarray(heat_rgb, mode="RGB").save(buf_h, format="PNG")
    buf_o = io.BytesIO()
    Image.fromarray(overlay_rgb, mode="RGB").save(buf_o, format="PNG")

    # Compute anatomical zone attention summary
    mid_h, mid_w = heat_full.shape[0] // 2, heat_full.shape[1] // 2
    quads = {
        "upper_right_lung_field": float(heat_full[:mid_h, :mid_w].mean()),
        "upper_left_lung_field": float(heat_full[:mid_h, mid_w:].mean()),
        "lower_right_lung_field": float(heat_full[mid_h:, :mid_w].mean()),
        "lower_left_lung_field": float(heat_full[mid_h:, mid_w:].mean()),
    }
    peak_region = max(quads, key=quads.get)
    high_attn_pct = round(float(np.mean(heat_full >= 0.55) * 100.0), 1)
    summary = {
        "peak_attention_region": peak_region,
        "high_attention_area_pct": high_attn_pct,
        "quadrant_mean_attention": {k: round(v, 3) for k, v in quads.items()},
    }
    return (
        base64.b64encode(buf_h.getvalue()).decode("ascii"),
        base64.b64encode(buf_o.getvalue()).decode("ascii"),
        summary,
    )


class ModelRegistryManager:
    def __init__(self, registry_dir: Path = REGISTRY_DIR):
        self.registry_dir = registry_dir
        self.models: Dict[str, Dict] = {}
        self.reload()

    def reload(self) -> None:
        self.models.clear()
        if not self.registry_dir.exists():
            return
        for card_path in sorted(self.registry_dir.glob("*/*/model_card.json")):
            card = json.loads(card_path.read_text(encoding="utf-8"))
            key = f"{card['model_key']}:{card['version']}"
            artifact_path = card_path.parent / card["artifact_file"]
            if not artifact_path.exists():
                continue
            if card["model_key"] == "mediscan-cxr-gapcnn":
                loaded = SpatialGAPCNN.load_npz(str(artifact_path))
            elif card["model_key"] == "mediscan-cxr-radiomics":
                with open(artifact_path, "rb") as fh:
                    loaded = pickle.load(fh)
            else:
                continue
            self.models[key] = {"card": card, "artifact": loaded, "artifact_path": str(artifact_path)}

    def list_cards(self) -> list:
        return [entry["card"] for entry in self.models.values()]

    def infer(self, gray_u8: np.ndarray, model_key: str = "mediscan-cxr-gapcnn", version: str = "1.0.0") -> Dict:
        t0 = time.perf_counter()
        quality = assess_image_quality(gray_u8)
        if quality["quality_status"] == "reject":
            return {
                "status": "quality_rejected",
                "quality": quality,
                "predicted_class": "inconclusive_quality_rejected",
                "confidence_score": 0.0,
                "class_probabilities": {c: 0.0 for c in CLASSES},
                "uncertainty_flag": True,
                "ood_score": 0.0,
                "inference_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "message": "Image failed quality gates and was flagged for human review without forcing a prediction.",
            }

        lookup = f"{model_key}:{version}"
        if lookup not in self.models:
            # Fallback to first matching model_key
            matches = [k for k in self.models if k.startswith(f"{model_key}:")]
            if not matches:
                raise KeyError(f"Model '{lookup}' not found in registry.")
            lookup = matches[0]

        entry = self.models[lookup]
        card = entry["card"]
        artifact = entry["artifact"]
        x_single = preprocess_image_array(gray_u8)[np.newaxis, :, :, :]  # (1, 1, 128, 128)

        if card["model_key"] == "mediscan-cxr-gapcnn":
            probs, heat_map, ood_score = artifact.predict_with_gradcam(x_single)
            method = "Grad-CAM (GAP Spatial Activation)"
        else:
            feats = extract_radiomics_features(x_single)
            pipe = artifact["pipeline"]
            probs = pipe.predict_proba(feats)[0]
            pred_idx = int(np.argmax(probs))
            heat_map = compute_occlusion_map(pipe, x_single, pred_idx, grid_size=8)
            scaled = pipe.named_steps["scaler"].transform(feats)[0]
            z_dist = np.abs((scaled - artifact["feat_mean"]) / (artifact["feat_std"] + 1e-4))
            ood_score = float(np.sqrt(np.mean(z_dist ** 2)))
            method = "Spatial Occlusion Sensitivity (8x8)"

        pred_idx = int(np.argmax(probs))
        predicted_class = CLASSES[pred_idx]
        confidence = float(probs[pred_idx])
        class_probs = {c: round(float(p), 4) for c, p in zip(CLASSES, probs)}

        uncertain = confidence < CONFIDENCE_UNCERTAIN_THRESHOLD or ood_score > OOD_DISTANCE_THRESHOLD
        status = "inconclusive" if uncertain else "completed"

        heatmap_b64, overlay_b64, attn_summary = _render_explainability_images(gray_u8, heat_map)
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        return {
            "status": status,
            "model_key": card["model_key"],
            "model_version": card["version"],
            "model_display_name": card["display_name"],
            "validation_status": card["validation_status"],
            "quality": quality,
            "predicted_class": predicted_class,
            "confidence_score": round(confidence, 4),
            "class_probabilities": class_probs,
            "uncertainty_flag": bool(uncertain),
            "ood_score": round(ood_score, 3),
            "inference_ms": elapsed_ms,
            "explainability": {
                "method": method,
                "heatmap_png_b64": heatmap_b64,
                "overlay_png_b64": overlay_b64,
                "attention_summary": attn_summary,
                "disclaimer": (
                    "Explainability maps highlight regions influencing the model's mathematical output only. "
                    "They are NOT proof of disease and must be interpreted by a qualified radiologist."
                ),
            },
        }


REGISTRY = ModelRegistryManager()


class AIHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, format, *args):
        return  # Keep service logs clean

    def _send_json(self, status_code: int, payload: Dict) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status_code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _check_auth(self) -> bool:
        token = self.headers.get("X-Service-Token", "")
        if token != SERVICE_TOKEN:
            self._send_json(401, {"error": "Unauthorized internal AI service request."})
            return False
        return True

    def do_GET(self):
        if self.path == "/v1/health":
            self._send_json(
                200,
                {
                    "status": "ok",
                    "service": "mediscan-ai-inference",
                    "loaded_models": len(REGISTRY.models),
                },
            )
            return
        if self.path == "/v1/models":
            if not self._check_auth():
                return
            self._send_json(200, {"models": REGISTRY.list_cards()})
            return
        self._send_json(404, {"error": "Not found"})

    def do_POST(self):
        if not self._check_auth():
            return
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0 or length > 25 * 1024 * 1024:
            self._send_json(400, {"error": "Invalid payload size."})
            return
        raw = self.rfile.read(length)
        try:
            data = json.loads(raw.decode("utf-8"))
        except Exception:
            self._send_json(400, {"error": "Malformed JSON payload."})
            return

        if self.path == "/v1/reload":
            REGISTRY.reload()
            self._send_json(200, {"reloaded": True, "count": len(REGISTRY.models)})
            return

        if self.path == "/v1/predict":
            try:
                img_bytes = base64.b64decode(data["image_png_b64"])
                pil = Image.open(io.BytesIO(img_bytes)).convert("L")
                gray_u8 = np.asarray(pil, dtype=np.uint8)
                model_key = data.get("model_key", "mediscan-cxr-gapcnn")
                version = data.get("version", "1.0.0")
                result = REGISTRY.infer(gray_u8, model_key=model_key, version=version)
                self._send_json(200, result)
            except KeyError as exc:
                self._send_json(404, {"error": str(exc)})
            except Exception as exc:
                self._send_json(400, {"error": f"Inference failed: {exc}"})
            return

        self._send_json(404, {"error": "Not found"})


def run_ai_service(host: str = "127.0.0.1", port: int = 8001) -> ThreadingHTTPServer:
    REGISTRY.reload()
    server = ThreadingHTTPServer((host, port), AIHandler)
    return server


if __name__ == "__main__":
    host = os.environ.get("AI_SERVICE_HOST", "127.0.0.1")
    port = int(os.environ.get("AI_SERVICE_PORT", "8001"))
    srv = run_ai_service(host, port)
    print(f"MediScan AI Inference Microservice listening on http://{host}:{port} ({len(REGISTRY.models)} models loaded)")
    srv.serve_forever()
