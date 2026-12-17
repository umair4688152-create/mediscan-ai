"""
Database Connection, Schema Initialization, Role/Model Sync, and Audit Logging.
Uses SQLite locally (matching the 12-table PostgreSQL DDL in database/postgres_schema.sql).
"""

from __future__ import annotations

import json
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Iterator, Optional

from backend.config import DATABASE_URL, ROOT_DIR, ensure_storage_dirs
from backend.security import ROLE_PERMISSIONS, hash_password


def utcnow_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def new_uuid() -> str:
    return str(uuid.uuid4())


def _resolve_sqlite_path() -> Path:
    if DATABASE_URL.startswith("sqlite:///"):
        rel = DATABASE_URL[len("sqlite:///") :]
        p = Path(rel)
        return p if p.is_absolute() else ROOT_DIR / p
    return ROOT_DIR / "storage" / "mediscan.db"


DB_PATH = _resolve_sqlite_path()


@contextmanager
def get_conn() -> Iterator[sqlite3.Connection]:
    ensure_storage_dirs()
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(DB_PATH), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db() -> None:
    schema_path = ROOT_DIR / "database" / "sqlite_schema.sql"
    schema_sql = schema_path.read_text(encoding="utf-8")
    with get_conn() as conn:
        conn.executescript(schema_sql)
        now = utcnow_iso()

        # Seed normalized roles
        role_descriptions = {
            "administrator": "Platform administrator: user/role management, AI model versions, settings, and audit logs.",
            "radiologist": "Qualified radiologist: image review, heatmap inspection, clinical sign-off, and final report generation.",
            "healthcare_staff": "Healthcare staff: patient registration, exam management, image upload, and status tracking.",
        }
        for rname, perms in ROLE_PERMISSIONS.items():
            conn.execute(
                """
                INSERT OR IGNORE INTO roles (name, description, permissions_json, created_at)
                VALUES (?, ?, ?, ?)
                """,
                (rname, role_descriptions[rname], json.dumps(perms), now),
            )

        # Ensure default demo accounts exist (idempotent)
        default_users = [
            ("admin@mediscan.local", "Dr. Amina Rahman (Admin)", "administrator", "Admin@1234!", "ADM-0001", "Radiology Informatics"),
            ("radiologist@mediscan.local", "Dr. Tariq Mahmood, MD", "radiologist", "Radio@1234!", "RAD-88421", "Thoracic Radiology"),
            ("staff@mediscan.local", "Sara Khan, RT(R)", "healthcare_staff", "Staff@1234!", "TEC-44109", "Diagnostic Imaging"),
        ]
        for email, full_name, role_name, pwd, lic, dept in default_users:
            existing = conn.execute("SELECT id FROM users WHERE email = ?", (email,)).fetchone()
            if not existing:
                role_row = conn.execute("SELECT id FROM roles WHERE name = ?", (role_name,)).fetchone()
                conn.execute(
                    """
                    INSERT INTO users (id, role_id, email, full_name, password_hash, license_number, department, is_active, created_at, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, 1, ?, ?)
                    """,
                    (new_uuid(), role_row["id"], email, full_name, hash_password(pwd), lic, dept, now, now),
                )

        # Sync registered AI models from model_registry/
        sync_ai_models_from_registry(conn)


def sync_ai_models_from_registry(conn: sqlite3.Connection) -> None:
    registry_dir = ROOT_DIR / "model_registry"
    if not registry_dir.exists():
        return
    now = utcnow_iso()
    for card_path in sorted(registry_dir.glob("*/*/model_card.json")):
        card = json.loads(card_path.read_text(encoding="utf-8"))
        artifact_path = str((card_path.parent / card["artifact_file"]).resolve())
        existing = conn.execute(
            "SELECT id FROM ai_models WHERE model_key = ? AND version = ?",
            (card["model_key"], card["version"]),
        ).fetchone()
        if existing:
            conn.execute(
                """
                UPDATE ai_models
                SET display_name = ?, architecture = ?, task_scope = ?, validation_status = ?,
                    supported_classes_json = ?, limitations_text = ?, eval_metrics_json = ?, artifact_path = ?
                WHERE id = ?
                """,
                (
                    card["display_name"],
                    card["architecture"],
                    card["task_scope"],
                    card["validation_status"],
                    json.dumps(card["supported_classes"]),
                    card["limitations"],
                    json.dumps(card["eval_metrics"]),
                    artifact_path,
                    existing["id"],
                ),
            )
        else:
            conn.execute(
                """
                INSERT INTO ai_models (
                    id, model_key, version, display_name, architecture, task_scope,
                    validation_status, is_active, supported_classes_json, limitations_text,
                    eval_metrics_json, artifact_path, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, 1, ?, ?, ?, ?, ?)
                """,
                (
                    new_uuid(),
                    card["model_key"],
                    card["version"],
                    card["display_name"],
                    card["architecture"],
                    card["task_scope"],
                    card["validation_status"],
                    json.dumps(card["supported_classes"]),
                    card["limitations"],
                    json.dumps(card["eval_metrics"]),
                    artifact_path,
                    now,
                ),
            )


def log_audit(
    conn: sqlite3.Connection,
    *,
    user: Optional[Dict],
    action: str,
    resource_type: str,
    resource_id: Optional[str] = None,
    ip_address: str = "127.0.0.1",
    status: str = "success",
    details: Optional[Dict] = None,
) -> None:
    conn.execute(
        """
        INSERT INTO audit_logs (
            user_id, user_email, role_name, action, resource_type, resource_id,
            ip_address, status, details_json, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            user.get("sub") if user else None,
            user.get("email") if user else None,
            user.get("role") if user else None,
            action,
            resource_type,
            resource_id,
            ip_address,
            status,
            json.dumps(details or {}),
            utcnow_iso(),
        ),
    )
