"""
Medical Image Ingestion, Format Validation, PII Scrubbing, Storage Isolation,
and Decoupled AI Inference Client.
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import re
import urllib.error
import urllib.request
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
from PIL import Image, ImageOps

from backend.config import (
    AI_SERVICE_TOKEN,
    AI_SERVICE_URL,
    HEATMAPS_DIR,
    MAX_UPLOAD_SIZE_BYTES,
    ORIGINALS_DIR,
    OVERLAYS_DIR,
    ensure_storage_dirs,
)
from backend.db import new_uuid, utcnow_iso
from backend.dicom_utils import is_dicom_bytes, parse_dicom_bytes


def sanitize_filename(name: str) -> str:
    base = Path(name or "upload.png").name
    clean = re.sub(r"[^A-Za-z0-9._-]", "_", base)
    return clean[:120] or "upload.png"


def decode_and_validate_image(raw_bytes: bytes, filename: str) -> Tuple[str, np.ndarray, Dict]:
    """
    Validate size, magic bytes, and pixel integrity for PNG, JPEG, and DICOM.
    Strips EXIF/PII metadata before saving normalized grayscale pixels.
    """
    if not raw_bytes:
        raise ValueError("Uploaded file is empty.")
    if len(raw_bytes) > MAX_UPLOAD_SIZE_BYTES:
        raise ValueError(f"File exceeds maximum allowed size ({MAX_UPLOAD_SIZE_BYTES // (1024 * 1024)} MB).")

    if is_dicom_bytes(raw_bytes):
        gray_u8, dicom_meta = parse_dicom_bytes(raw_bytes)
        return "DICOM", gray_u8, dicom_meta

    is_png = raw_bytes.startswith(b"\x89PNG\r\n\x1a\n")
    is_jpeg = raw_bytes.startswith(b"\xff\xd8\xff")
    if not (is_png or is_jpeg):
        raise ValueError(
            "Unsupported or corrupted image format. Only valid PNG, JPEG, or uncompressed DICOM (.dcm) files are accepted."
        )

    fmt = "PNG" if is_png else "JPEG"
    try:
        with Image.open(io.BytesIO(raw_bytes)) as pil:
            pil.verify()
        with Image.open(io.BytesIO(raw_bytes)) as pil2:
            pil2 = ImageOps.exif_transpose(pil2).convert("L")
            gray_u8 = np.asarray(pil2, dtype=np.uint8)
    except Exception as exc:
        raise ValueError(f"Corrupted or unreadable {fmt} image file: {exc}")

    if gray_u8.ndim != 2 or gray_u8.shape[0] < 32 or gray_u8.shape[1] < 32:
        raise ValueError("Image dimensions are invalid or too small (< 32x32).")

    meta = {
        "dicom_modality": None,
        "study_date": None,
        "photometric_interpretation": "MONOCHROME2",
        "bits_allocated": 8,
        "pixel_spacing": None,
        "pii_scrubbed": True,
        "scrubbed_tags": ["EXIF/APP_MARKERS_STRIPPED"],
        "raw_safe_metadata": {"source_format": fmt, "width": int(gray_u8.shape[1]), "height": int(gray_u8.shape[0])},
    }
    return fmt, gray_u8, meta


def call_ai_inference_service(gray_u8: np.ndarray, model_key: str, version: str) -> Dict:
    """Call standalone AI inference microservice over HTTP JSON."""
    buf = io.BytesIO()
    Image.fromarray(gray_u8, mode="L").save(buf, format="PNG")
    payload = json.dumps(
        {
            "image_png_b64": base64.b64encode(buf.getvalue()).decode("ascii"),
            "model_key": model_key,
            "version": version,
        }
    ).encode("utf-8")

    req = urllib.request.Request(
        f"{AI_SERVICE_URL}/v1/predict",
        data=payload,
        method="POST",
        headers={
            "Content-Type": "application/json",
            "X-Service-Token": AI_SERVICE_TOKEN,
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="ignore")
        raise RuntimeError(f"AI service returned HTTP {exc.code}: {detail}")
    except Exception as exc:
        raise RuntimeError(f"AI inference service unreachable at {AI_SERVICE_URL}: {exc}")


def ingest_and_analyze_image(
    conn,
    *,
    examination_id: str,
    uploaded_by: str,
    raw_bytes: bytes,
    filename: str,
    model_key: str = "mediscan-cxr-gapcnn",
    model_version: str = "1.0.0",
    is_synthetic_demo: bool = False,
) -> Dict:
    """
    Full processing pipeline:
      1. Decode & validate image (PNG/JPEG/DICOM) + scrub PII/EXIF
      2. Save sanitized original grayscale PNG to isolated originals storage
      3. Persist `medical_images` & `image_metadata`
      4. Call separate AI Inference Microservice (quality + prediction + Grad-CAM)
      5. Store `model_predictions` & separately identifiable `explainability_results`
    """
    ensure_storage_dirs()
    fmt, gray_u8, meta = decode_and_validate_image(raw_bytes, filename)
    h, w = gray_u8.shape[:2]

    image_id = new_uuid()
    orig_path = ORIGINALS_DIR / f"{image_id}.png"
    buf = io.BytesIO()
    Image.fromarray(gray_u8, mode="L").save(buf, format="PNG")
    sanitized_png_bytes = buf.getvalue()
    orig_path.write_bytes(sanitized_png_bytes)

    checksum = hashlib.sha256(sanitized_png_bytes).hexdigest()
    now = utcnow_iso()

    # Run AI service (includes Image Quality Assessment)
    ai_res = call_ai_inference_service(gray_u8, model_key=model_key, version=model_version)
    quality = ai_res["quality"]

    conn.execute(
        """
        INSERT INTO medical_images (
            id, examination_id, uploaded_by, original_filename_sanitized, file_format,
            storage_path, sha256_checksum, file_size_bytes, width, height,
            quality_status, quality_score, quality_flags_json, is_synthetic_demo, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            image_id,
            examination_id,
            uploaded_by,
            sanitize_filename(filename),
            fmt,
            str(orig_path),
            checksum,
            len(sanitized_png_bytes),
            w,
            h,
            quality["quality_status"],
            float(quality["quality_score"]),
            json.dumps(quality["flags"]),
            1 if is_synthetic_demo else 0,
            now,
        ),
    )

    conn.execute(
        """
        INSERT INTO image_metadata (
            id, image_id, dicom_modality, study_date, photometric_interpretation,
            bits_allocated, pixel_spacing, pii_scrubbed, scrubbed_tags_json,
            raw_safe_metadata_json, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            new_uuid(),
            image_id,
            meta["dicom_modality"],
            meta["study_date"],
            meta["photometric_interpretation"],
            meta["bits_allocated"],
            meta["pixel_spacing"],
            1 if meta["pii_scrubbed"] else 0,
            json.dumps(meta["scrubbed_tags"]),
            json.dumps(meta["raw_safe_metadata"]),
            now,
        ),
    )

    # Lookup ai_models row
    actual_key = ai_res.get("model_key", model_key)
    actual_ver = ai_res.get("model_version", model_version)
    model_row = conn.execute(
        "SELECT id FROM ai_models WHERE model_key = ? AND version = ?",
        (actual_key, actual_ver),
    ).fetchone()
    if not model_row:
        model_row = conn.execute("SELECT id FROM ai_models LIMIT 1").fetchone()
    if not model_row:
        raise RuntimeError("No AI model registered in database.")

    pred_id = new_uuid()
    conn.execute(
        """
        INSERT INTO model_predictions (
            id, image_id, ai_model_id, predicted_class, confidence_score,
            class_probabilities_json, uncertainty_flag, ood_score, status, inference_ms, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            pred_id,
            image_id,
            model_row["id"],
            ai_res["predicted_class"],
            float(ai_res["confidence_score"]),
            json.dumps(ai_res["class_probabilities"]),
            1 if ai_res["uncertainty_flag"] else 0,
            float(ai_res.get("ood_score", 0.0)),
            ai_res["status"],
            float(ai_res.get("inference_ms", 0.0)),
            now,
        ),
    )

    explain_id: Optional[str] = None
    if "explainability" in ai_res and ai_res["status"] != "quality_rejected":
        exp = ai_res["explainability"]
        heat_path = HEATMAPS_DIR / f"{pred_id}_heatmap.png"
        over_path = OVERLAYS_DIR / f"{pred_id}_overlay.png"
        heat_path.write_bytes(base64.b64decode(exp["heatmap_png_b64"]))
        over_path.write_bytes(base64.b64decode(exp["overlay_png_b64"]))
        explain_id = new_uuid()
        conn.execute(
            """
            INSERT INTO explainability_results (
                id, prediction_id, method, heatmap_storage_path, overlay_storage_path,
                attention_summary_json, disclaimer_text, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                explain_id,
                pred_id,
                exp["method"],
                str(heat_path),
                str(over_path),
                json.dumps(exp["attention_summary"]),
                exp["disclaimer"],
                now,
            ),
        )

    new_exam_status = "quality_flagged" if ai_res["status"] == "quality_rejected" else "analyzed_pending_review"
    conn.execute(
        "UPDATE examinations SET status = ?, updated_at = ? WHERE id = ?",
        (new_exam_status, now, examination_id),
    )

    return {
        "image_id": image_id,
        "prediction_id": pred_id,
        "explainability_id": explain_id,
        "file_format": fmt,
        "quality": quality,
        "prediction": {
            "status": ai_res["status"],
            "predicted_class": ai_res["predicted_class"],
            "confidence_score": ai_res["confidence_score"],
            "class_probabilities": ai_res["class_probabilities"],
            "uncertainty_flag": ai_res["uncertainty_flag"],
            "ood_score": ai_res.get("ood_score", 0.0),
            "inference_ms": ai_res.get("inference_ms", 0.0),
        },
    }
