"""
MediScan AI Main Backend Server (Port 8000).

Implements:
  - JWT Authentication & Role-Based Access Control (Admin, Radiologist, Healthcare Staff)
  - Patient & Examination Management (with encrypted clinical notes)
  - Secure Medical Image Ingestion (PNG, JPEG, DICOM) -> Decoupled AI Microservice
  - Authenticated Binary Serving (Originals, Heatmaps, Overlays, PDF Reports)
  - Radiologist Review & Sign-Off Workflow
  - Live Database-Driven Dashboard Analytics
  - Guardrailed Healthcare Info AI Assistant
  - Static Hosting for the 13-Page Medical SaaS Frontend (`web/`)
"""

from __future__ import annotations

import base64
import json
import mimetypes
import os
import sys
import urllib.parse
from email.parser import BytesParser
from email.policy import default as email_default_policy
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Dict, List, Optional, Tuple

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from backend.assistant import answer_healthcare_info_query
from backend.config import HOST, MAX_UPLOAD_SIZE_BYTES, PORT, ROOT_DIR, STORAGE_DIR
from backend.db import get_conn, init_db, log_audit, new_uuid, sync_ai_models_from_registry, utcnow_iso
from backend.image_pipeline import ingest_and_analyze_image
from backend.report_generator import generate_medical_report_pdf
from backend.security import (
    ROLE_PERMISSIONS,
    create_jwt,
    decode_jwt,
    decrypt_text,
    encrypt_text,
    has_permission,
    hash_password,
    verify_password,
)

WEB_DIR = ROOT_DIR / "web"
SETTINGS_FILE = STORAGE_DIR / "app_settings.json"

DEFAULT_SETTINGS = {
    "platform_name": "MediScan AI",
    "institution_label": "Clinical Imaging Research Unit",
    "default_model_key": "mediscan-cxr-gapcnn",
    "default_model_version": "1.0.0",
    "confidence_uncertain_threshold": 0.60,
    "ood_distance_threshold": 3.20,
    "data_retention_days": 365,
    "require_radiologist_signoff_for_final_report": True,
    "research_demo_banner_enabled": True,
}


def load_settings() -> Dict:
    if SETTINGS_FILE.exists():
        try:
            data = json.loads(SETTINGS_FILE.read_text(encoding="utf-8"))
            return {**DEFAULT_SETTINGS, **data}
        except Exception:
            pass
    return dict(DEFAULT_SETTINGS)


def save_settings(new_data: Dict) -> Dict:
    current = load_settings()
    for k, v in new_data.items():
        if k in DEFAULT_SETTINGS:
            current[k] = v
    SETTINGS_FILE.parent.mkdir(parents=True, exist_ok=True)
    SETTINGS_FILE.write_text(json.dumps(current, indent=2), encoding="utf-8")
    return current


def parse_multipart_form(content_type: str, body: bytes) -> Tuple[Dict[str, str], Dict[str, Tuple[str, bytes]]]:
    """Parse multipart/form-data cleanly using stdlib email parser."""
    header_bytes = f"Content-Type: {content_type}\r\nMIME-Version: 1.0\r\n\r\n".encode("utf-8")
    msg = BytesParser(policy=email_default_policy).parsebytes(header_bytes + body)
    fields: Dict[str, str] = {}
    files: Dict[str, Tuple[str, bytes]] = {}
    if not msg.is_multipart():
        return fields, files
    for part in msg.iter_parts():
        cd = part.get("Content-Disposition", "")
        if not cd:
            continue
        name = part.get_param("name", header="content-disposition")
        filename = part.get_filename()
        payload = part.get_payload(decode=True) or b""
        if filename is not None:
            files[name or "file"] = (filename, payload)
        elif name:
            fields[name] = payload.decode("utf-8", errors="replace")
    return fields, files


def _row_to_dict(row) -> Optional[Dict]:
    return dict(row) if row is not None else None


class MediScanHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, format, *args):
        return

    def _client_ip(self) -> str:
        return self.client_address[0] if self.client_address else "127.0.0.1"

    def _send_json(self, code: int, data: Dict) -> None:
        raw = json.dumps(data).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.end_headers()
        self.wfile.write(raw)

    def _send_bytes(self, code: int, data: bytes, content_type: str, download_name: Optional[str] = None) -> None:
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "private, no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        if download_name:
            self.send_header("Content-Disposition", f'inline; filename="{download_name}"')
        self.end_headers()
        self.wfile.write(data)

    def _read_json_body(self) -> Optional[Dict]:
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0 or length > MAX_UPLOAD_SIZE_BYTES + 1024 * 1024:
            self._send_json(400, {"error": "Invalid request body size."})
            return None
        try:
            return json.loads(self.rfile.read(length).decode("utf-8"))
        except Exception:
            self._send_json(400, {"error": "Invalid JSON body."})
            return None

    def _authenticate(self, required_perms: Optional[List[str]] = None) -> Optional[Dict]:
        auth = self.headers.get("Authorization", "")
        if not auth.startswith("Bearer "):
            self._send_json(401, {"error": "Authentication required (Bearer token missing)."})
            return None
        claims = decode_jwt(auth[7:])
        if not claims:
            self._send_json(401, {"error": "Invalid or expired session token."})
            return None

        # Verify user still active in DB
        with get_conn() as conn:
            u = conn.execute(
                """
                SELECT u.id, u.email, u.full_name, u.is_active, r.name AS role_name
                FROM users u JOIN roles r ON u.role_id = r.id
                WHERE u.id = ?
                """,
                (claims.get("sub"),),
            ).fetchone()
            if not u or not u["is_active"]:
                self._send_json(401, {"error": "Account disabled or not found."})
                return None
            claims["role"] = u["role_name"]
            claims["name"] = u["full_name"]

            if required_perms and not has_permission(claims["role"], required_perms):
                log_audit(
                    conn,
                    user=claims,
                    action="rbac_denied",
                    resource_type="endpoint",
                    resource_id=self.path,
                    ip_address=self._client_ip(),
                    status="denied",
                    details={"required_any": required_perms},
                )
                self._send_json(403, {"error": f"Role '{claims['role']}' lacks permission for this action."})
                return None
        return claims

    def do_GET(self):
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        query = urllib.parse.parse_qs(parsed.query)

        if path == "/api/health":
            self._handle_health()
            return
        if path == "/api/auth/me":
            user = self._authenticate()
            if user:
                self._send_json(200, {"user": user, "permissions": ROLE_PERMISSIONS.get(user["role"], [])})
            return
        if path == "/api/dashboard/summary":
            user = self._authenticate(["dashboard:read"])
            if user:
                self._handle_dashboard_summary()
            return
        if path == "/api/patients":
            user = self._authenticate(["patients:read"])
            if user:
                self._handle_list_patients()
            return
        if path.startswith("/api/patients/") and path.endswith("/history"):
            user = self._authenticate(["patients:read"])
            if user:
                pid = path.split("/")[3]
                self._handle_patient_history(pid)
            return
        if path == "/api/examinations":
            user = self._authenticate(["examinations:read"])
            if user:
                self._handle_list_examinations()
            return
        if path.startswith("/api/examinations/"):
            user = self._authenticate(["examinations:read"])
            if user:
                eid = path.split("/")[3]
                self._handle_get_examination(eid)
            return
        if path.startswith("/api/images/") and path.endswith("/file"):
            user = self._authenticate(["images:read"])
            if user:
                iid = path.split("/")[3]
                self._handle_serve_image(iid)
            return
        if path.startswith("/api/explainability/") and (path.endswith("/heatmap") or path.endswith("/overlay")):
            user = self._authenticate(["predictions:read"])
            if user:
                parts = path.split("/")
                self._handle_serve_explainability(parts[3], parts[4])
            return
        if path == "/api/models":
            user = self._authenticate(["dashboard:read"])
            if user:
                self._handle_list_models()
            return
        if path == "/api/reports":
            user = self._authenticate(["reports:read"])
            if user:
                self._handle_list_reports()
            return
        if path.startswith("/api/reports/") and path.endswith("/download"):
            user = self._authenticate(["reports:read"])
            if user:
                rid = path.split("/")[3]
                self._handle_download_report(rid, user)
            return
        if path == "/api/admin/users":
            user = self._authenticate(["users:manage"])
            if user:
                self._handle_list_users()
            return
        if path == "/api/admin/audit-logs":
            user = self._authenticate(["audit:read"])
            if user:
                limit = min(int(query.get("limit", ["100"])[0]), 500)
                self._handle_audit_logs(limit)
            return
        if path == "/api/admin/settings":
            user = self._authenticate(["settings:manage"])
            if user:
                self._send_json(200, {"settings": load_settings()})
            return

        # Serve static frontend
        self._serve_static(path)

    def do_POST(self):
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path

        if path == "/api/auth/login":
            self._handle_login()
            return
        if path == "/api/auth/register":
            self._handle_register()
            return
        if path == "/api/patients":
            user = self._authenticate(["patients:write"])
            if user:
                self._handle_create_patient(user)
            return
        if path == "/api/examinations":
            user = self._authenticate(["examinations:write"])
            if user:
                self._handle_create_examination(user)
            return
        if path == "/api/images/upload":
            user = self._authenticate(["images:upload"])
            if user:
                self._handle_upload_image(user)
            return
        if path == "/api/predictions/reanalyze":
            user = self._authenticate(["predictions:run"])
            if user:
                self._handle_reanalyze(user)
            return
        if path == "/api/reviews":
            user = self._authenticate(["reviews:write"])
            if user:
                self._handle_submit_review(user)
            return
        if path == "/api/reports/generate":
            user = self._authenticate(["reports:generate", "reports:generate_preliminary"])
            if user:
                self._handle_generate_report(user)
            return
        if path == "/api/assistant/ask":
            user = self._authenticate(["dashboard:read"])
            if user:
                self._handle_assistant_ask()
            return
        if path == "/api/admin/users":
            user = self._authenticate(["users:manage"])
            if user:
                self._handle_admin_create_user(user)
            return

        self._send_json(404, {"error": "Endpoint not found."})

    def do_PATCH(self):
        path = urllib.parse.urlparse(self.path).path
        if path.startswith("/api/admin/users/"):
            user = self._authenticate(["users:manage"])
            if user:
                uid = path.split("/")[4]
                self._handle_admin_update_user(user, uid)
            return
        if path.startswith("/api/models/"):
            user = self._authenticate(["models:manage"])
            if user:
                mid = path.split("/")[3]
                self._handle_toggle_model(user, mid)
            return
        self._send_json(404, {"error": "Endpoint not found."})

    def do_PUT(self):
        path = urllib.parse.urlparse(self.path).path
        if path == "/api/admin/settings":
            user = self._authenticate(["settings:manage"])
            if user:
                body = self._read_json_body()
                if body is None:
                    return
                updated = save_settings(body)
                with get_conn() as conn:
                    log_audit(conn, user=user, action="settings_updated", resource_type="settings", ip_address=self._client_ip(), details=body)
                self._send_json(200, {"settings": updated})
            return
        self._send_json(404, {"error": "Endpoint not found."})

    # ------------------------------------------------------------------ Handlers
    def _handle_health(self):
        import urllib.request
        from backend.config import AI_SERVICE_URL

        ai_status = "unreachable"
        loaded_models = 0
        try:
            with urllib.request.urlopen(f"{AI_SERVICE_URL}/v1/health", timeout=2) as r:
                d = json.loads(r.read().decode("utf-8"))
                ai_status = d.get("status", "ok")
                loaded_models = d.get("loaded_models", 0)
        except Exception:
            pass
        self._send_json(
            200,
            {
                "status": "ok",
                "service": "mediscan-backend",
                "ai_service_status": ai_status,
                "ai_loaded_models": loaded_models,
            },
        )

    def _handle_login(self):
        body = self._read_json_body()
        if body is None:
            return
        email = (body.get("email") or "").strip().lower()
        password = body.get("password") or ""
        with get_conn() as conn:
            row = conn.execute(
                """
                SELECT u.*, r.name AS role_name
                FROM users u JOIN roles r ON u.role_id = r.id
                WHERE lower(u.email) = ?
                """,
                (email,),
            ).fetchone()
            if not row or not row["is_active"] or not verify_password(password, row["password_hash"]):
                log_audit(
                    conn,
                    user={"sub": row["id"] if row else None, "email": email, "role": row["role_name"] if row else None},
                    action="login_failed",
                    resource_type="auth",
                    ip_address=self._client_ip(),
                    status="denied",
                )
                self._send_json(401, {"error": "Invalid email or password."})
                return

            token = create_jwt(
                {
                    "sub": row["id"],
                    "email": row["email"],
                    "name": row["full_name"],
                    "role": row["role_name"],
                    "department": row["department"],
                }
            )
            log_audit(conn, user={"sub": row["id"], "email": row["email"], "role": row["role_name"]}, action="login_success", resource_type="auth", ip_address=self._client_ip())
            self._send_json(
                200,
                {
                    "access_token": token,
                    "token_type": "bearer",
                    "user": {
                        "id": row["id"],
                        "email": row["email"],
                        "full_name": row["full_name"],
                        "role": row["role_name"],
                        "license_number": row["license_number"],
                        "department": row["department"],
                    },
                    "permissions": ROLE_PERMISSIONS.get(row["role_name"], []),
                },
            )

    def _handle_register(self):
        body = self._read_json_body()
        if body is None:
            return
        email = (body.get("email") or "").strip().lower()
        full_name = (body.get("full_name") or "").strip()
        password = body.get("password") or ""
        department = (body.get("department") or "Diagnostic Imaging").strip()
        license_no = (body.get("license_number") or "").strip()
        # Security: public registration NEVER grants administrator; defaults to healthcare_staff (or radiologist only if admin approves)
        requested_role = "healthcare_staff"

        if not email or "@" not in email or not full_name:
            self._send_json(400, {"error": "Valid email and full name are required."})
            return
        try:
            pwd_hash = hash_password(password)
        except ValueError as exc:
            self._send_json(400, {"error": str(exc)})
            return

        with get_conn() as conn:
            if conn.execute("SELECT id FROM users WHERE lower(email) = ?", (email,)).fetchone():
                self._send_json(409, {"error": "An account with this email already exists."})
                return
            role_row = conn.execute("SELECT id FROM roles WHERE name = ?", (requested_role,)).fetchone()
            uid = new_uuid()
            now = utcnow_iso()
            conn.execute(
                """
                INSERT INTO users (id, role_id, email, full_name, password_hash, license_number, department, is_active, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, 1, ?, ?)
                """,
                (uid, role_row["id"], email, full_name, pwd_hash, license_no, department, now, now),
            )
            log_audit(conn, user={"sub": uid, "email": email, "role": requested_role}, action="user_self_registered", resource_type="user", resource_id=uid, ip_address=self._client_ip())
            self._send_json(201, {"message": "Account created with Healthcare Staff role.", "user_id": uid, "role": requested_role})

    def _handle_dashboard_summary(self):
        with get_conn() as conn:
            total_images = conn.execute("SELECT COUNT(*) FROM medical_images").fetchone()[0]
            completed_analyses = conn.execute("SELECT COUNT(*) FROM model_predictions WHERE status IN ('completed', 'inconclusive')").fetchone()[0]
            pending_reviews = conn.execute("SELECT COUNT(*) FROM examinations WHERE status IN ('pending_analysis', 'analyzed_pending_review')").fetchone()[0]
            attention_required = conn.execute(
                """
                SELECT COUNT(DISTINCT e.id)
                FROM examinations e
                JOIN medical_images mi ON mi.examination_id = e.id
                LEFT JOIN model_predictions mp ON mp.image_id = mi.id
                WHERE e.status = 'quality_flagged'
                   OR (e.status = 'analyzed_pending_review' AND (mp.uncertainty_flag = 1 OR mp.predicted_class != 'normal'))
                """
            ).fetchone()[0]

            review_breakdown_rows = conn.execute(
                "SELECT status, COUNT(*) AS cnt FROM examinations GROUP BY status"
            ).fetchall()
            review_breakdown = {r["status"]: r["cnt"] for r in review_breakdown_rows}

            activity_rows = conn.execute(
                """
                SELECT substr(created_at, 1, 10) AS day, COUNT(*) AS cnt
                FROM model_predictions
                GROUP BY substr(created_at, 1, 10)
                ORDER BY day ASC
                LIMIT 14
                """
            ).fetchall()
            activity_series = [{"date": r["day"], "analyses": r["cnt"]} for r in activity_rows]

            category_rows = conn.execute(
                "SELECT file_format, COUNT(*) AS cnt FROM medical_images GROUP BY file_format"
            ).fetchall()
            image_formats = {r["file_format"]: r["cnt"] for r in category_rows}

            # Clearly labeled preliminary AI pattern counts (NOT confirmed disease stats)
            pattern_rows = conn.execute(
                "SELECT predicted_class, COUNT(*) AS cnt FROM model_predictions GROUP BY predicted_class"
            ).fetchall()
            preliminary_ai_patterns = {r["predicted_class"]: r["cnt"] for r in pattern_rows}

            recent_rows = conn.execute(
                """
                SELECT e.id AS examination_id, e.exam_ref_id, e.exam_date, e.status AS exam_status,
                       p.patient_ref_id, mi.id AS image_id, mi.file_format, mi.quality_status, mi.is_synthetic_demo,
                       mp.id AS prediction_id, mp.predicted_class, mp.confidence_score, mp.uncertainty_flag, mp.status AS pred_status, mp.created_at AS analyzed_at,
                       am.display_name AS model_name, am.version AS model_version
                FROM examinations e
                JOIN patients p ON p.id = e.patient_id
                LEFT JOIN medical_images mi ON mi.examination_id = e.id
                LEFT JOIN model_predictions mp ON mp.image_id = mi.id
                LEFT JOIN ai_models am ON am.id = mp.ai_model_id
                ORDER BY COALESCE(mp.created_at, e.created_at) DESC
                LIMIT 10
                """
            ).fetchall()

            models = [
                {
                    "model_key": m["model_key"],
                    "version": m["version"],
                    "display_name": m["display_name"],
                    "validation_status": m["validation_status"],
                    "eval_metrics": json.loads(m["eval_metrics_json"]),
                }
                for m in conn.execute("SELECT * FROM ai_models WHERE is_active = 1").fetchall()
            ]

        self._send_json(
            200,
            {
                "kpis": {
                    "total_images": total_images,
                    "completed_analyses": completed_analyses,
                    "pending_reviews": pending_reviews,
                    "attention_required": attention_required,
                },
                "charts": {
                    "activity_series": activity_series,
                    "image_formats": image_formats,
                    "review_status_breakdown": review_breakdown,
                    "preliminary_ai_patterns_note": "Preliminary research AI outputs only; NOT confirmed clinical diagnoses.",
                    "preliminary_ai_patterns": preliminary_ai_patterns,
                },
                "recent_analyses": [dict(r) for r in recent_rows],
                "models": models,
            },
        )

    def _handle_list_patients(self):
        with get_conn() as conn:
            rows = conn.execute(
                """
                SELECT p.*, COUNT(e.id) AS exam_count
                FROM patients p
                LEFT JOIN examinations e ON e.patient_id = p.id
                GROUP BY p.id
                ORDER BY p.created_at DESC
                """
            ).fetchall()
            patients = []
            for r in rows:
                d = dict(r)
                enc = d.pop("clinical_notes_encrypted", "")
                try:
                    d["clinical_notes"] = decrypt_text(enc) if enc else ""
                except Exception:
                    d["clinical_notes"] = "[Encrypted - key mismatch]"
                patients.append(d)
        self._send_json(200, {"patients": patients})

    def _handle_create_patient(self, user: Dict):
        body = self._read_json_body()
        if body is None:
            return
        ref = (body.get("patient_ref_id") or "").strip().upper()
        age_group = (body.get("age_group") or "").strip()
        sex = (body.get("biological_sex") or "U").strip().upper()
        notes = (body.get("clinical_notes") or "").strip()

        if not ref or not age_group or sex not in ("M", "F", "O", "U"):
            self._send_json(400, {"error": "patient_ref_id, age_group, and biological_sex (M/F/O/U) are required."})
            return

        pid = new_uuid()
        now = utcnow_iso()
        with get_conn() as conn:
            if conn.execute("SELECT id FROM patients WHERE patient_ref_id = ?", (ref,)).fetchone():
                self._send_json(409, {"error": f"Patient reference ID '{ref}' already exists."})
                return
            conn.execute(
                """
                INSERT INTO patients (id, patient_ref_id, age_group, biological_sex, clinical_notes_encrypted, created_by, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (pid, ref, age_group, sex, encrypt_text(notes), user["sub"], now, now),
            )
            log_audit(conn, user=user, action="patient_created", resource_type="patient", resource_id=pid, ip_address=self._client_ip(), details={"patient_ref_id": ref})
        self._send_json(201, {"patient_id": pid, "patient_ref_id": ref})

    def _handle_patient_history(self, patient_id: str):
        with get_conn() as conn:
            p = conn.execute("SELECT * FROM patients WHERE id = ? OR patient_ref_id = ?", (patient_id, patient_id)).fetchone()
            if not p:
                self._send_json(404, {"error": "Patient not found."})
                return
            patient_dict = dict(p)
            enc = patient_dict.pop("clinical_notes_encrypted", "")
            patient_dict["clinical_notes"] = decrypt_text(enc) if enc else ""

            exams = conn.execute(
                """
                SELECT e.*, mi.id AS image_id, mi.file_format, mi.width, mi.height, mi.quality_status, mi.quality_score, mi.is_synthetic_demo,
                       mp.id AS prediction_id, mp.predicted_class, mp.confidence_score, mp.uncertainty_flag, mp.status AS pred_status,
                       am.display_name AS model_name, am.version AS model_version,
                       rr.id AS review_id, rr.review_decision, rr.confirmed_finding, rr.signed_off, rr.signed_off_at,
                       mr.id AS report_id, mr.report_ref_id, mr.report_status
                FROM examinations e
                LEFT JOIN medical_images mi ON mi.examination_id = e.id
                LEFT JOIN model_predictions mp ON mp.image_id = mi.id
                LEFT JOIN ai_models am ON am.id = mp.ai_model_id
                LEFT JOIN radiologist_reviews rr ON rr.examination_id = e.id
                LEFT JOIN medical_reports mr ON mr.examination_id = e.id
                WHERE e.patient_id = ?
                ORDER BY e.exam_date DESC, e.created_at DESC
                """,
                (p["id"],),
            ).fetchall()
        self._send_json(200, {"patient": patient_dict, "history": [dict(r) for r in exams]})

    def _handle_list_examinations(self):
        with get_conn() as conn:
            rows = conn.execute(
                """
                SELECT e.*, p.patient_ref_id, p.age_group, p.biological_sex,
                       mi.id AS image_id, mi.file_format, mi.quality_status, mi.quality_score, mi.is_synthetic_demo,
                       mp.id AS prediction_id, mp.predicted_class, mp.confidence_score, mp.uncertainty_flag, mp.status AS pred_status,
                       am.model_key, am.display_name AS model_name, am.version AS model_version,
                       rr.id AS review_id, rr.review_decision, rr.confirmed_finding, rr.signed_off,
                       mr.id AS report_id, mr.report_ref_id, mr.report_status
                FROM examinations e
                JOIN patients p ON p.id = e.patient_id
                LEFT JOIN medical_images mi ON mi.id = (SELECT id FROM medical_images WHERE examination_id = e.id ORDER BY created_at DESC LIMIT 1)
                LEFT JOIN model_predictions mp ON mp.id = (SELECT id FROM model_predictions WHERE image_id = mi.id ORDER BY created_at DESC LIMIT 1)
                LEFT JOIN ai_models am ON am.id = mp.ai_model_id
                LEFT JOIN radiologist_reviews rr ON rr.id = (SELECT id FROM radiologist_reviews WHERE examination_id = e.id ORDER BY updated_at DESC LIMIT 1)
                LEFT JOIN medical_reports mr ON mr.id = (SELECT id FROM medical_reports WHERE examination_id = e.id ORDER BY created_at DESC LIMIT 1)
                ORDER BY e.exam_date DESC, e.created_at DESC
                """
            ).fetchall()
        self._send_json(200, {"examinations": [dict(r) for r in rows]})

    def _handle_create_examination(self, user: Dict):
        body = self._read_json_body()
        if body is None:
            return
        patient_id = (body.get("patient_id") or "").strip()
        exam_date = (body.get("exam_date") or utcnow_iso()[:10]).strip()
        modality = (body.get("modality") or "CR/DX").strip()
        body_part = (body.get("body_part") or "CHEST").strip().upper()
        indication = (body.get("clinical_indication") or "Chest radiograph evaluation").strip()

        with get_conn() as conn:
            p = conn.execute("SELECT id, patient_ref_id FROM patients WHERE id = ? OR patient_ref_id = ?", (patient_id, patient_id)).fetchone()
            if not p:
                self._send_json(404, {"error": "Patient not found."})
                return
            eid = new_uuid()
            exam_ref = (body.get("exam_ref_id") or f"EXM-{eid[:8].upper()}").strip().upper()
            now = utcnow_iso()
            conn.execute(
                """
                INSERT INTO examinations (id, exam_ref_id, patient_id, ordered_by, exam_date, modality, body_part, clinical_indication, status, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'pending_analysis', ?, ?)
                """,
                (eid, exam_ref, p["id"], user["sub"], exam_date, modality, body_part, indication, now, now),
            )
            log_audit(conn, user=user, action="examination_created", resource_type="examination", resource_id=eid, ip_address=self._client_ip(), details={"exam_ref_id": exam_ref})
        self._send_json(201, {"examination_id": eid, "exam_ref_id": exam_ref})

    def _handle_get_examination(self, exam_id: str):
        with get_conn() as conn:
            exam = conn.execute("SELECT * FROM examinations WHERE id = ? OR exam_ref_id = ?", (exam_id, exam_id)).fetchone()
            if not exam:
                self._send_json(404, {"error": "Examination not found."})
                return
            patient = dict(conn.execute("SELECT * FROM patients WHERE id = ?", (exam["patient_id"],)).fetchone())
            enc = patient.pop("clinical_notes_encrypted", "")
            patient["clinical_notes"] = decrypt_text(enc) if enc else ""

            images = [dict(r) for r in conn.execute("SELECT * FROM medical_images WHERE examination_id = ? ORDER BY created_at DESC", (exam["id"],)).fetchall()]
            for img in images:
                img["quality_flags"] = json.loads(img["quality_flags_json"])
                meta = conn.execute("SELECT * FROM image_metadata WHERE image_id = ?", (img["id"],)).fetchone()
                img["metadata"] = dict(meta) if meta else None

            predictions = [
                dict(r)
                for r in conn.execute(
                    """
                    SELECT mp.*, am.model_key, am.version AS model_version, am.display_name AS model_display_name,
                           am.validation_status, am.limitations_text
                    FROM model_predictions mp
                    JOIN medical_images mi ON mi.id = mp.image_id
                    JOIN ai_models am ON am.id = mp.ai_model_id
                    WHERE mi.examination_id = ?
                    ORDER BY mp.created_at DESC
                    """,
                    (exam["id"],),
                ).fetchall()
            ]
            for pred in predictions:
                pred["class_probabilities"] = json.loads(pred["class_probabilities_json"])
                exp = conn.execute("SELECT * FROM explainability_results WHERE prediction_id = ?", (pred["id"],)).fetchone()
                if exp:
                    exp_d = dict(exp)
                    exp_d["attention_summary"] = json.loads(exp_d["attention_summary_json"])
                    pred["explainability"] = exp_d
                else:
                    pred["explainability"] = None

            reviews = [
                dict(r)
                for r in conn.execute(
                    """
                    SELECT rr.*, u.full_name AS reviewer_name, u.license_number AS reviewer_license
                    FROM radiologist_reviews rr
                    JOIN users u ON u.id = rr.reviewer_id
                    WHERE rr.examination_id = ?
                    ORDER BY rr.updated_at DESC
                    """,
                    (exam["id"],),
                ).fetchall()
            ]
            reports = [dict(r) for r in conn.execute("SELECT * FROM medical_reports WHERE examination_id = ? ORDER BY created_at DESC", (exam["id"],)).fetchall()]

            # Prior examinations for the same patient (for Longitudinal Comparison System)
            priors = [
                dict(r)
                for r in conn.execute(
                    """
                    SELECT e.id AS examination_id, e.exam_ref_id, e.exam_date, e.status,
                           mi.id AS image_id, mp.id AS prediction_id, mp.predicted_class, mp.confidence_score
                    FROM examinations e
                    LEFT JOIN medical_images mi ON mi.examination_id = e.id
                    LEFT JOIN model_predictions mp ON mp.image_id = mi.id
                    WHERE e.patient_id = ? AND e.id != ?
                    ORDER BY e.exam_date DESC
                    LIMIT 5
                    """,
                    (exam["patient_id"], exam["id"]),
                ).fetchall()
            ]

        self._send_json(
            200,
            {
                "examination": dict(exam),
                "patient": patient,
                "images": images,
                "predictions": predictions,
                "reviews": reviews,
                "reports": reports,
                "prior_examinations": priors,
            },
        )

    def _handle_upload_image(self, user: Dict):
        ct = self.headers.get("Content-Type", "")
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0 or length > MAX_UPLOAD_SIZE_BYTES + 2 * 1024 * 1024:
            self._send_json(400, {"error": f"Upload body missing or exceeds max size ({MAX_UPLOAD_SIZE_BYTES // (1024*1024)} MB)."})
            return
        raw_body = self.rfile.read(length)

        settings = load_settings()
        if "multipart/form-data" in ct:
            fields, files = parse_multipart_form(ct, raw_body)
            if "file" not in files:
                self._send_json(400, {"error": "Multipart form field 'file' is required."})
                return
            filename, file_bytes = files["file"]
            patient_ref = (fields.get("patient_ref_id") or "").strip().upper()
            exam_id = (fields.get("examination_id") or "").strip()
            exam_date = (fields.get("exam_date") or utcnow_iso()[:10]).strip()
            image_type = (fields.get("image_type") or "CHEST_XRAY").strip()
            indication = (fields.get("clinical_indication") or "Chest X-ray analysis research").strip()
            model_key = fields.get("model_key") or settings["default_model_key"]
            model_version = fields.get("model_version") or settings["default_model_version"]
            is_demo = fields.get("is_synthetic_demo", "false").lower() == "true"
        else:
            try:
                body = json.loads(raw_body.decode("utf-8"))
            except Exception:
                self._send_json(400, {"error": "Invalid JSON or multipart payload."})
                return
            filename = body.get("filename") or "upload.png"
            try:
                file_bytes = base64.b64decode(body.get("file_b64") or "")
            except Exception:
                self._send_json(400, {"error": "Invalid base64 image payload."})
                return
            patient_ref = (body.get("patient_ref_id") or "").strip().upper()
            exam_id = (body.get("examination_id") or "").strip()
            exam_date = (body.get("exam_date") or utcnow_iso()[:10]).strip()
            image_type = (body.get("image_type") or "CHEST_XRAY").strip()
            indication = (body.get("clinical_indication") or "Chest X-ray analysis research").strip()
            model_key = body.get("model_key") or settings["default_model_key"]
            model_version = body.get("model_version") or settings["default_model_version"]
            is_demo = bool(body.get("is_synthetic_demo", False))

        with get_conn() as conn:
            # Resolve or auto-create examination if patient_ref_id was supplied
            if not exam_id:
                if not patient_ref:
                    self._send_json(400, {"error": "Either examination_id or patient_ref_id must be provided."})
                    return
                p = conn.execute("SELECT id FROM patients WHERE patient_ref_id = ? OR id = ?", (patient_ref, patient_ref)).fetchone()
                if not p:
                    self._send_json(404, {"error": f"Patient '{patient_ref}' not found. Register the patient first."})
                    return
                exam_id = new_uuid()
                now = utcnow_iso()
                conn.execute(
                    """
                    INSERT INTO examinations (id, exam_ref_id, patient_id, ordered_by, exam_date, modality, body_part, clinical_indication, status, created_at, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'pending_analysis', ?, ?)
                    """,
                    (exam_id, f"EXM-{exam_id[:8].upper()}", p["id"], user["sub"], exam_date, "CR/DX", image_type, indication, now, now),
                )
            else:
                if not conn.execute("SELECT id FROM examinations WHERE id = ?", (exam_id,)).fetchone():
                    self._send_json(404, {"error": "Examination not found."})
                    return

            try:
                result = ingest_and_analyze_image(
                    conn,
                    examination_id=exam_id,
                    uploaded_by=user["sub"],
                    raw_bytes=file_bytes,
                    filename=filename,
                    model_key=model_key,
                    model_version=model_version,
                    is_synthetic_demo=is_demo,
                )
            except ValueError as exc:
                log_audit(conn, user=user, action="image_upload_rejected", resource_type="medical_image", ip_address=self._client_ip(), status="error", details={"reason": str(exc)})
                self._send_json(400, {"error": str(exc)})
                return
            except Exception as exc:
                self._send_json(502, {"error": str(exc)})
                return

            log_audit(
                conn,
                user=user,
                action="image_uploaded_and_analyzed",
                resource_type="examination",
                resource_id=exam_id,
                ip_address=self._client_ip(),
                details={"image_id": result["image_id"], "quality": result["quality"]["quality_status"], "pred_status": result["prediction"]["status"]},
            )
            self._send_json(201, {"examination_id": exam_id, **result})

    def _handle_reanalyze(self, user: Dict):
        body = self._read_json_body()
        if body is None:
            return
        image_id = body.get("image_id")
        model_key = body.get("model_key", "mediscan-cxr-radiomics")
        version = body.get("model_version", "1.0.0")
        with get_conn() as conn:
            img = conn.execute("SELECT * FROM medical_images WHERE id = ?", (image_id,)).fetchone()
            if not img:
                self._send_json(404, {"error": "Image not found."})
                return
            raw_bytes = Path(img["storage_path"]).read_bytes()
            from PIL import Image
            import io, numpy as np
            from backend.image_pipeline import call_ai_inference_service
            from backend.config import HEATMAPS_DIR, OVERLAYS_DIR

            gray_u8 = np.asarray(Image.open(io.BytesIO(raw_bytes)).convert("L"), dtype=np.uint8)
            ai_res = call_ai_inference_service(gray_u8, model_key=model_key, version=version)
            model_row = conn.execute("SELECT id FROM ai_models WHERE model_key = ? AND version = ?", (ai_res["model_key"], ai_res["model_version"])).fetchone()
            pred_id = new_uuid()
            now = utcnow_iso()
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
            if "explainability" in ai_res and ai_res["status"] != "quality_rejected":
                exp = ai_res["explainability"]
                heat_path = HEATMAPS_DIR / f"{pred_id}_heatmap.png"
                over_path = OVERLAYS_DIR / f"{pred_id}_overlay.png"
                heat_path.write_bytes(base64.b64decode(exp["heatmap_png_b64"]))
                over_path.write_bytes(base64.b64decode(exp["overlay_png_b64"]))
                conn.execute(
                    """
                    INSERT INTO explainability_results (
                        id, prediction_id, method, heatmap_storage_path, overlay_storage_path,
                        attention_summary_json, disclaimer_text, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (new_uuid(), pred_id, exp["method"], str(heat_path), str(over_path), json.dumps(exp["attention_summary"]), exp["disclaimer"], now),
                )
            log_audit(conn, user=user, action="multi_model_reanalysis", resource_type="prediction", resource_id=pred_id, ip_address=self._client_ip(), details={"model_key": model_key})
        self._send_json(201, {"prediction_id": pred_id, "ai_result": ai_res})

    def _handle_serve_image(self, image_id: str):
        with get_conn() as conn:
            img = conn.execute("SELECT storage_path FROM medical_images WHERE id = ?", (image_id,)).fetchone()
        if not img or not Path(img["storage_path"]).exists():
            self._send_json(404, {"error": "Image file not found."})
            return
        self._send_bytes(200, Path(img["storage_path"]).read_bytes(), "image/png")

    def _handle_serve_explainability(self, pred_id: str, kind: str):
        with get_conn() as conn:
            exp = conn.execute("SELECT heatmap_storage_path, overlay_storage_path FROM explainability_results WHERE prediction_id = ?", (pred_id,)).fetchone()
        if not exp:
            self._send_json(404, {"error": "Explainability artifact not found."})
            return
        p = Path(exp["heatmap_storage_path"] if kind == "heatmap" else exp["overlay_storage_path"])
        if not p.exists():
            self._send_json(404, {"error": "Explainability PNG missing on disk."})
            return
        self._send_bytes(200, p.read_bytes(), "image/png")

    def _handle_submit_review(self, user: Dict):
        body = self._read_json_body()
        if body is None:
            return
        pred_id = body.get("prediction_id")
        exam_id = body.get("examination_id")
        decision = body.get("review_decision")
        confirmed = (body.get("confirmed_finding") or "").strip()
        agrees = bool(body.get("agrees_with_ai", False))
        obs = (body.get("clinical_observations") or "").strip()
        corr = (body.get("correction_notes") or "").strip()
        sign_off = bool(body.get("signed_off", False))

        if decision not in ("confirmed", "modified", "rejected", "needs_repeat") or not confirmed or not obs:
            self._send_json(400, {"error": "review_decision, confirmed_finding, and clinical_observations are required."})
            return
        if sign_off and not has_permission(user["role"], ["reviews:signoff"]):
            self._send_json(403, {"error": "Only qualified radiologists may sign off clinical findings."})
            return

        now = utcnow_iso()
        rid = new_uuid()
        with get_conn() as conn:
            if not conn.execute("SELECT id FROM examinations WHERE id = ?", (exam_id,)).fetchone():
                self._send_json(404, {"error": "Examination not found."})
                return
            conn.execute(
                """
                INSERT INTO radiologist_reviews (
                    id, prediction_id, examination_id, reviewer_id, review_decision,
                    confirmed_finding, agrees_with_ai, clinical_observations, correction_notes,
                    signed_off, signed_off_at, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    rid,
                    pred_id,
                    exam_id,
                    user["sub"],
                    decision,
                    confirmed,
                    1 if agrees else 0,
                    obs,
                    corr,
                    1 if sign_off else 0,
                    now if sign_off else None,
                    now,
                    now,
                ),
            )
            conn.execute(
                "UPDATE examinations SET status = ?, updated_at = ? WHERE id = ?",
                ("finalized" if sign_off else "reviewed", now, exam_id),
            )
            log_audit(conn, user=user, action="radiologist_review_submitted", resource_type="review", resource_id=rid, ip_address=self._client_ip(), details={"decision": decision, "signed_off": sign_off})
        self._send_json(201, {"review_id": rid, "signed_off": sign_off})

    def _handle_generate_report(self, user: Dict):
        body = self._read_json_body()
        if body is None:
            return
        exam_id = body.get("examination_id")
        requested_final = bool(body.get("finalize", False))

        if requested_final and not has_permission(user["role"], ["reports:finalize"]):
            self._send_json(403, {"error": "Only authorized radiologists can finalize clinical reports."})
            return

        with get_conn() as conn:
            exam = _row_to_dict(conn.execute("SELECT * FROM examinations WHERE id = ?", (exam_id,)).fetchone())
            if not exam:
                self._send_json(404, {"error": "Examination not found."})
                return
            patient = _row_to_dict(conn.execute("SELECT * FROM patients WHERE id = ?", (exam["patient_id"],)).fetchone())
            image = _row_to_dict(conn.execute("SELECT * FROM medical_images WHERE examination_id = ? ORDER BY created_at DESC LIMIT 1", (exam_id,)).fetchone())
            if not image:
                self._send_json(400, {"error": "Cannot generate report before an image is uploaded."})
                return
            pred = _row_to_dict(conn.execute("SELECT * FROM model_predictions WHERE image_id = ? ORDER BY created_at DESC LIMIT 1", (image["id"],)).fetchone())
            ai_model = _row_to_dict(conn.execute("SELECT * FROM ai_models WHERE id = ?", (pred["ai_model_id"],)).fetchone())
            exp = _row_to_dict(conn.execute("SELECT * FROM explainability_results WHERE prediction_id = ?", (pred["id"],)).fetchone())
            review = _row_to_dict(
                conn.execute(
                    """
                    SELECT rr.*, u.full_name AS reviewer_name, u.license_number AS reviewer_license
                    FROM radiologist_reviews rr JOIN users u ON u.id = rr.reviewer_id
                    WHERE rr.examination_id = ? ORDER BY rr.updated_at DESC LIMIT 1
                    """,
                    (exam_id,),
                ).fetchone()
            )
            if requested_final and (not review or not review["signed_off"]):
                self._send_json(400, {"error": "A signed-off radiologist review is required before finalizing a report."})
                return

            report_status = "finalized" if requested_final else "preliminary"
            report_id = new_uuid()
            report_ref = f"RPT-{report_id[:8].upper()}"
            now = utcnow_iso()

            pdf_path = generate_medical_report_pdf(
                report_ref_id=report_ref,
                exam=exam,
                patient=patient,
                image=image,
                prediction=pred,
                ai_model=ai_model,
                explainability=exp,
                review=review,
                generated_by_name=user["name"],
                report_status=report_status,
                created_at=now,
            )

            conn.execute(
                """
                INSERT INTO medical_reports (
                    id, report_ref_id, examination_id, review_id, generated_by,
                    pdf_storage_path, report_status, ai_disclaimer_included, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, 1, ?)
                """,
                (report_id, report_ref, exam_id, review["id"] if review else None, user["sub"], str(pdf_path), report_status, now),
            )
            log_audit(conn, user=user, action="report_generated", resource_type="report", resource_id=report_id, ip_address=self._client_ip(), details={"report_ref_id": report_ref, "status": report_status})
        self._send_json(201, {"report_id": report_id, "report_ref_id": report_ref, "report_status": report_status})

    def _handle_list_reports(self):
        with get_conn() as conn:
            rows = conn.execute(
                """
                SELECT mr.*, e.exam_ref_id, e.exam_date, p.patient_ref_id, u.full_name AS generated_by_name
                FROM medical_reports mr
                JOIN examinations e ON e.id = mr.examination_id
                JOIN patients p ON p.id = e.patient_id
                JOIN users u ON u.id = mr.generated_by
                ORDER BY mr.created_at DESC
                """
            ).fetchall()
        self._send_json(200, {"reports": [dict(r) for r in rows]})

    def _handle_download_report(self, report_id: str, user: Dict):
        with get_conn() as conn:
            r = conn.execute("SELECT * FROM medical_reports WHERE id = ? OR report_ref_id = ?", (report_id, report_id)).fetchone()
            if not r or not Path(r["pdf_storage_path"]).exists():
                self._send_json(404, {"error": "Report PDF not found."})
                return
            log_audit(conn, user=user, action="report_downloaded", resource_type="report", resource_id=r["id"], ip_address=self._client_ip())
            pdf_bytes = Path(r["pdf_storage_path"]).read_bytes()
        self._send_bytes(200, pdf_bytes, "application/pdf", download_name=f"{r['report_ref_id']}.pdf")

    def _handle_list_models(self):
        with get_conn() as conn:
            sync_ai_models_from_registry(conn)
            rows = conn.execute("SELECT * FROM ai_models ORDER BY created_at DESC").fetchall()
            models = []
            for r in rows:
                d = dict(r)
                d["supported_classes"] = json.loads(d["supported_classes_json"])
                d["eval_metrics"] = json.loads(d["eval_metrics_json"])
                models.append(d)
        self._send_json(200, {"models": models})

    def _handle_toggle_model(self, user: Dict, model_id: str):
        body = self._read_json_body()
        if body is None:
            return
        active = 1 if body.get("is_active", True) else 0
        with get_conn() as conn:
            if not conn.execute("SELECT id FROM ai_models WHERE id = ?", (model_id,)).fetchone():
                self._send_json(404, {"error": "AI model not found."})
                return
            conn.execute("UPDATE ai_models SET is_active = ? WHERE id = ?", (active, model_id))
            log_audit(conn, user=user, action="ai_model_toggled", resource_type="ai_model", resource_id=model_id, ip_address=self._client_ip(), details={"is_active": bool(active)})
        self._send_json(200, {"updated": True, "is_active": bool(active)})

    def _handle_assistant_ask(self):
        body = self._read_json_body()
        if body is None:
            return
        question = body.get("question", "")
        model_key = body.get("model_key")
        prediction_id = body.get("prediction_id")
        model_card = None
        prediction = None
        with get_conn() as conn:
            if model_key:
                m = conn.execute("SELECT * FROM ai_models WHERE model_key = ? LIMIT 1", (model_key,)).fetchone()
                if m:
                    model_card = dict(m)
            if prediction_id:
                p = conn.execute("SELECT * FROM model_predictions WHERE id = ?", (prediction_id,)).fetchone()
                if p:
                    prediction = dict(p)
        res = answer_healthcare_info_query(question, model_card=model_card, prediction=prediction)
        self._send_json(200, res)

    def _handle_list_users(self):
        with get_conn() as conn:
            rows = conn.execute(
                """
                SELECT u.id, u.email, u.full_name, u.license_number, u.department, u.is_active, u.created_at,
                       r.name AS role_name
                FROM users u JOIN roles r ON u.role_id = r.id
                ORDER BY u.created_at DESC
                """
            ).fetchall()
        self._send_json(200, {"users": [dict(r) for r in rows]})

    def _handle_admin_create_user(self, user: Dict):
        body = self._read_json_body()
        if body is None:
            return
        email = (body.get("email") or "").strip().lower()
        full_name = (body.get("full_name") or "").strip()
        role_name = (body.get("role_name") or "healthcare_staff").strip()
        password = body.get("password") or ""
        license_no = (body.get("license_number") or "").strip()
        dept = (body.get("department") or "").strip()

        if role_name not in ROLE_PERMISSIONS:
            self._send_json(400, {"error": "Invalid role_name."})
            return
        try:
            pwd_hash = hash_password(password)
        except ValueError as exc:
            self._send_json(400, {"error": str(exc)})
            return

        with get_conn() as conn:
            if conn.execute("SELECT id FROM users WHERE lower(email) = ?", (email,)).fetchone():
                self._send_json(409, {"error": "Email already exists."})
                return
            role_id = conn.execute("SELECT id FROM roles WHERE name = ?", (role_name,)).fetchone()["id"]
            uid = new_uuid()
            now = utcnow_iso()
            conn.execute(
                """
                INSERT INTO users (id, role_id, email, full_name, password_hash, license_number, department, is_active, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, 1, ?, ?)
                """,
                (uid, role_id, email, full_name, pwd_hash, license_no, dept, now, now),
            )
            log_audit(conn, user=user, action="admin_user_created", resource_type="user", resource_id=uid, ip_address=self._client_ip(), details={"role_name": role_name})
        self._send_json(201, {"user_id": uid, "role_name": role_name})

    def _handle_admin_update_user(self, user: Dict, target_id: str):
        body = self._read_json_body()
        if body is None:
            return
        with get_conn() as conn:
            target = conn.execute("SELECT * FROM users WHERE id = ?", (target_id,)).fetchone()
            if not target:
                self._send_json(404, {"error": "User not found."})
                return
            is_active = 1 if body.get("is_active", bool(target["is_active"])) else 0
            role_name = body.get("role_name")
            role_id = target["role_id"]
            if role_name:
                if role_name not in ROLE_PERMISSIONS:
                    self._send_json(400, {"error": "Invalid role_name."})
                    return
                role_id = conn.execute("SELECT id FROM roles WHERE name = ?", (role_name,)).fetchone()["id"]
            conn.execute(
                "UPDATE users SET is_active = ?, role_id = ?, updated_at = ? WHERE id = ?",
                (is_active, role_id, utcnow_iso(), target_id),
            )
            log_audit(conn, user=user, action="admin_user_updated", resource_type="user", resource_id=target_id, ip_address=self._client_ip(), details={"is_active": bool(is_active), "role_name": role_name})
        self._send_json(200, {"updated": True})

    def _handle_audit_logs(self, limit: int):
        with get_conn() as conn:
            rows = conn.execute("SELECT * FROM audit_logs ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
        self._send_json(200, {"logs": [dict(r) for r in rows]})

    def _serve_static(self, url_path: str):
        if url_path in ("/", ""):
            rel = "index.html"
        else:
            rel = url_path.lstrip("/")
        target = (WEB_DIR / rel).resolve()
        if not str(target).startswith(str(WEB_DIR.resolve())) or not target.is_file():
            target = WEB_DIR / "index.html"
        mime, _ = mimetypes.guess_type(str(target))
        if target.suffix == ".js":
            mime = "application/javascript; charset=utf-8"
        elif target.suffix == ".css":
            mime = "text/css; charset=utf-8"
        self._send_bytes(200, target.read_bytes(), mime or "application/octet-stream")


def run_backend_server(host: str = HOST, port: int = PORT) -> ThreadingHTTPServer:
    init_db()
    return ThreadingHTTPServer((host, port), MediScanHandler)


if __name__ == "__main__":
    srv = run_backend_server(HOST, PORT)
    print(f"MediScan AI Backend & Web UI listening on http://{HOST}:{PORT}")
    srv.serve_forever()
