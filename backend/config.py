"""
MediScan AI Backend Configuration.
Loads settings from environment variables with safe local development defaults.
"""

from __future__ import annotations

import os
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
STORAGE_DIR = Path(os.environ.get("MEDISCAN_STORAGE_DIR", str(ROOT_DIR / "storage")))
ORIGINALS_DIR = STORAGE_DIR / "originals"
HEATMAPS_DIR = STORAGE_DIR / "heatmaps"
OVERLAYS_DIR = STORAGE_DIR / "overlays"
REPORTS_DIR = STORAGE_DIR / "reports"

DATABASE_URL = os.environ.get("DATABASE_URL", f"sqlite:///{(STORAGE_DIR / 'mediscan.db').as_posix()}")

HOST = os.environ.get("MEDISCAN_HOST", "127.0.0.1")
PORT = int(os.environ.get("MEDISCAN_PORT", "8000"))

AI_SERVICE_URL = os.environ.get("AI_SERVICE_URL", "http://127.0.0.1:8001").rstrip("/")
AI_SERVICE_TOKEN = os.environ.get("AI_SERVICE_TOKEN", "mediscan-internal-service-token-change-me")

JWT_SECRET_KEY = os.environ.get("JWT_SECRET_KEY", "mediscan-dev-jwt-secret-change-in-production-2026")
JWT_EXPIRES_MINUTES = int(os.environ.get("JWT_EXPIRES_MINUTES", "480"))
DATA_ENCRYPTION_KEY = os.environ.get("DATA_ENCRYPTION_KEY", "mediscan-dev-enc-key-change-in-production-2026")

MAX_UPLOAD_SIZE_BYTES = int(os.environ.get("MAX_UPLOAD_SIZE_MB", "20")) * 1024 * 1024
DATA_RETENTION_DAYS = int(os.environ.get("DATA_RETENTION_DAYS", "365"))


def ensure_storage_dirs() -> None:
    for d in (STORAGE_DIR, ORIGINALS_DIR, HEATMAPS_DIR, OVERLAYS_DIR, REPORTS_DIR):
        d.mkdir(parents=True, exist_ok=True)
