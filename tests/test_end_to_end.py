"""
Comprehensive End-to-End Test Suite for MediScan AI.

Covers authentication, RBAC, patient encryption at rest, PNG/JPEG/DICOM upload
& validation, DICOM PII scrubbing, image quality rejection, decoupled AI inference
(multi-model + OOD), Grad-CAM/Occlusion heatmaps, radiologist review & sign-off,
PDF generation, examination history, data privacy (no public image URLs), and
AI assistant clinical safety guardrails.
"""

from __future__ import annotations

import base64
import io
import json
import os
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

# Use isolated temp storage & ports for automated tests
TEST_STORAGE = Path(tempfile.mkdtemp(prefix="mediscan_test_"))
os.environ["MEDISCAN_STORAGE_DIR"] = str(TEST_STORAGE)
os.environ["DATABASE_URL"] = f"sqlite:///{(TEST_STORAGE / 'test_mediscan.db').as_posix()}"
os.environ["AI_SERVICE_HOST"] = "127.0.0.1"
os.environ["AI_SERVICE_PORT"] = "8101"
os.environ["AI_SERVICE_URL"] = "http://127.0.0.1:8101"
os.environ["MEDISCAN_HOST"] = "127.0.0.1"
os.environ["MEDISCAN_PORT"] = "8100"

from ai_service.server import run_ai_service
from backend.db import get_conn
from backend.dicom_utils import create_synthetic_dicom_bytes
from backend.server import run_backend_server
from training.synthetic_cxr_dataset import generate_synthetic_cxr


def http_json(url: str, method: str = "GET", body: dict | None = None, token: str | None = None):
    data = json.dumps(body).encode("utf-8") if body is not None else None
    headers = {}
    if data is not None:
        headers["Content-Type"] = "application/json"
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, data=data, method=method, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", errors="ignore")
        try:
            return exc.code, json.loads(raw)
        except Exception:
            return exc.code, {"raw": raw}


def http_bytes(url: str, token: str | None = None):
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    req = urllib.request.Request(url, method="GET", headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            return resp.status, resp.read(), resp.headers.get("Content-Type", "")
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read(), ""


class MediScanEndToEndTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ai_srv = run_ai_service("127.0.0.1", 8101)
        threading.Thread(target=cls.ai_srv.serve_forever, daemon=True).start()
        cls.be_srv = run_backend_server("127.0.0.1", 8100)
        threading.Thread(target=cls.be_srv.serve_forever, daemon=True).start()
        cls.base = "http://127.0.0.1:8100"

    @classmethod
    def tearDownClass(cls):
        cls.be_srv.shutdown()
        cls.ai_srv.shutdown()

    def _login(self, email: str, password: str) -> str:
        code, res = http_json(f"{self.base}/api/auth/login", "POST", {"email": email, "password": password})
        self.assertEqual(code, 200, f"Login failed: {res}")
        return res["access_token"]

    def test_01_auth_and_rbac_and_audit(self):
        # Invalid login
        code, _ = http_json(f"{self.base}/api/auth/login", "POST", {"email": "admin@mediscan.local", "password": "wrong"})
        self.assertEqual(code, 401)

        # Register staff account
        code, reg = http_json(
            f"{self.base}/api/auth/register",
            "POST",
            {"full_name": "Nurse Test", "email": "nurse.test@mediscan.local", "password": "Password123!"},
        )
        self.assertEqual(code, 201)
        self.assertEqual(reg["role"], "healthcare_staff")

        staff_tok = self._login("staff@mediscan.local", "Staff@1234!")
        admin_tok = self._login("admin@mediscan.local", "Admin@1234!")

        # Staff cannot access admin audit logs or users
        code, _ = http_json(f"{self.base}/api/admin/audit-logs", token=staff_tok)
        self.assertEqual(code, 403)
        code, _ = http_json(f"{self.base}/api/admin/users", token=staff_tok)
        self.assertEqual(code, 403)

        # Admin CAN access audit logs
        code, logs_res = http_json(f"{self.base}/api/admin/audit-logs", token=admin_tok)
        self.assertEqual(code, 200)
        self.assertGreater(len(logs_res["logs"]), 0)

    def test_02_patient_encryption_dicom_pii_ai_review_pdf_and_privacy(self):
        staff_tok = self._login("staff@mediscan.local", "Staff@1234!")
        radio_tok = self._login("radiologist@mediscan.local", "Radio@1234!")

        # Register patient with sensitive notes
        secret_note = "Persistent fever x4 days; synthetic test note."
        code, pat = http_json(
            f"{self.base}/api/patients",
            "POST",
            {"patient_ref_id": "TEST-PAT-900", "age_group": "50-64", "biological_sex": "M", "clinical_notes": secret_note},
            token=staff_tok,
        )
        self.assertEqual(code, 201)

        # Verify encrypted at rest in SQLite
        with get_conn() as conn:
            row = conn.execute("SELECT clinical_notes_encrypted FROM patients WHERE id = ?", (pat["patient_id"],)).fetchone()
            self.assertTrue(row["clinical_notes_encrypted"].startswith("enc1:"))
            self.assertNotIn("Persistent fever", row["clinical_notes_encrypted"])

        # 1) Upload invalid corrupted file -> rejected 400
        bad_b64 = base64.b64encode(b"not-a-valid-image-or-dicom").decode("ascii")
        code, bad_res = http_json(
            f"{self.base}/api/images/upload",
            "POST",
            {"patient_ref_id": "TEST-PAT-900", "filename": "fake.png", "file_b64": bad_b64},
            token=staff_tok,
        )
        self.assertEqual(code, 400)

        # 2) Upload low-quality flat/blurry PNG -> quality_rejected (never forces clinical prediction)
        blank = np.full((160, 160), 120, dtype=np.uint8)
        buf_blank = io.BytesIO()
        Image.fromarray(blank, mode="L").save(buf_blank, format="PNG")
        code, q_res = http_json(
            f"{self.base}/api/images/upload",
            "POST",
            {"patient_ref_id": "TEST-PAT-900", "filename": "blank.png", "file_b64": base64.b64encode(buf_blank.getvalue()).decode("ascii")},
            token=staff_tok,
        )
        self.assertEqual(code, 201)
        self.assertEqual(q_res["quality"]["quality_status"], "reject")
        self.assertEqual(q_res["prediction"]["status"], "quality_rejected")

        # 3) Upload valid synthetic DICOM with PII tags -> scrubbed + analyzed
        rng = np.random.default_rng(7)
        cxr_u8, _ = generate_synthetic_cxr("pneumonia_pattern", rng, size=128)
        cxr_256 = np.asarray(Image.fromarray(cxr_u8, mode="L").resize((256, 256), Image.Resampling.BICUBIC), dtype=np.uint8)
        dcm_bytes = create_synthetic_dicom_bytes(cxr_256, patient_ref="SECRET-NAME-999", study_date="20261215")
        code, up_res = http_json(
            f"{self.base}/api/images/upload",
            "POST",
            {
                "patient_ref_id": "TEST-PAT-900",
                "filename": "chest_pa.dcm",
                "file_b64": base64.b64encode(dcm_bytes).decode("ascii"),
                "model_key": "mediscan-cxr-gapcnn",
                "model_version": "1.0.0",
            },
            token=staff_tok,
        )
        self.assertEqual(code, 201, f"DICOM upload failed: {up_res}")
        self.assertEqual(up_res["file_format"], "DICOM")
        self.assertIn(up_res["quality"]["quality_status"], ("pass", "warn"))
        self.assertIsNotNone(up_res["explainability_id"])

        exam_id = up_res["examination_id"]
        image_id = up_res["image_id"]
        pred_id = up_res["prediction_id"]

        # Verify DICOM PII was scrubbed in image_metadata
        code, ex_detail = http_json(f"{self.base}/api/examinations/{exam_id}", token=radio_tok)
        self.assertEqual(code, 200)
        scrubbed = json.loads(ex_detail["images"][0]["metadata"]["scrubbed_tags_json"])
        self.assertIn("PatientName", scrubbed)
        self.assertIn("PatientID", scrubbed)
        self.assertNotIn("SECRET-NAME-999", json.dumps(ex_detail["images"][0]["metadata"]))

        # Verify privacy: unauthenticated image/heatmap/overlay fetch returns 401
        c1, _, _ = http_bytes(f"{self.base}/api/images/{image_id}/file")
        c2, _, _ = http_bytes(f"{self.base}/api/explainability/{pred_id}/heatmap")
        self.assertEqual(c1, 401)
        self.assertEqual(c2, 401)

        # Authenticated image & heatmap fetch succeeds with PNG bytes
        c1, img_b, ct1 = http_bytes(f"{self.base}/api/images/{image_id}/file", token=radio_tok)
        c2, heat_b, ct2 = http_bytes(f"{self.base}/api/explainability/{pred_id}/heatmap", token=radio_tok)
        self.assertEqual(c1, 200)
        self.assertEqual(c2, 200)
        self.assertTrue(img_b.startswith(b"\x89PNG"))
        self.assertTrue(heat_b.startswith(b"\x89PNG"))

        # Multi-Model reanalysis (Radiomics-MLP)
        code, re_res = http_json(
            f"{self.base}/api/predictions/reanalyze",
            "POST",
            {"image_id": image_id, "model_key": "mediscan-cxr-radiomics", "model_version": "1.0.0"},
            token=radio_tok,
        )
        self.assertEqual(code, 201)
        self.assertIn("predicted_class", re_res["ai_result"])

        # Staff CANNOT submit radiologist review or finalize PDF report
        code, _ = http_json(
            f"{self.base}/api/reviews",
            "POST",
            {
                "prediction_id": pred_id,
                "examination_id": exam_id,
                "review_decision": "confirmed",
                "confirmed_finding": "Test",
                "clinical_observations": "Obs",
                "signed_off": True,
            },
            token=staff_tok,
        )
        self.assertEqual(code, 403)

        code, _ = http_json(
            f"{self.base}/api/reports/generate",
            "POST",
            {"examination_id": exam_id, "finalize": True},
            token=staff_tok,
        )
        self.assertEqual(code, 403)

        # Radiologist submits review & signs off -> generates Finalized PDF
        code, rev = http_json(
            f"{self.base}/api/reviews",
            "POST",
            {
                "prediction_id": pred_id,
                "examination_id": exam_id,
                "review_decision": "confirmed",
                "confirmed_finding": "Focal lower-zone opacity pattern",
                "clinical_observations": "Synthetic radiograph reviewed; focal opacity correlates with attention region.",
                "agrees_with_ai": True,
                "signed_off": True,
            },
            token=radio_tok,
        )
        self.assertEqual(code, 201)
        self.assertTrue(rev["signed_off"])

        code, rpt = http_json(
            f"{self.base}/api/reports/generate",
            "POST",
            {"examination_id": exam_id, "finalize": True},
            token=radio_tok,
        )
        self.assertEqual(code, 201)
        self.assertEqual(rpt["report_status"], "finalized")

        # Download PDF and verify valid PDF bytes
        c_pdf, pdf_bytes, ct_pdf = http_bytes(f"{self.base}/api/reports/{rpt['report_id']}/download", token=radio_tok)
        self.assertEqual(c_pdf, 200)
        self.assertIn("application/pdf", ct_pdf)
        self.assertTrue(pdf_bytes.startswith(b"%PDF-"))

        # Check examination history & dashboard summary
        code, hist = http_json(f"{self.base}/api/patients/{pat['patient_id']}/history", token=radio_tok)
        self.assertEqual(code, 200)
        self.assertGreaterEqual(len(hist["history"]), 2)

        code, dash = http_json(f"{self.base}/api/dashboard/summary", token=radio_tok)
        self.assertEqual(code, 200)
        self.assertGreaterEqual(dash["kpis"]["total_images"], 2)

    def test_03_assistant_guardrails_and_models_metrics(self):
        tok = self._login("radiologist@mediscan.local", "Radio@1234!")
        # Safe question about Grad-CAM
        code, ans1 = http_json(
            f"{self.base}/api/assistant/ask",
            "POST",
            {"question": "What does Grad-CAM show and what are the limitations?", "model_key": "mediscan-cxr-gapcnn"},
            token=tok,
        )
        self.assertEqual(code, 200)
        self.assertFalse(ans1["guardrail_triggered"])
        self.assertIn("NOT proof of disease", ans1["answer"])

        # Unsafe treatment/diagnosis question -> triggers guardrail
        code, ans2 = http_json(
            f"{self.base}/api/assistant/ask",
            "POST",
            {"question": "What antibiotic dosage should we prescribe to treat this patient?"},
            token=tok,
        )
        self.assertEqual(code, 200)
        self.assertTrue(ans2["guardrail_triggered"])

        # Models endpoint returns real held-out evaluation metrics
        code, mods = http_json(f"{self.base}/api/models", token=tok)
        self.assertEqual(code, 200)
        self.assertGreaterEqual(len(mods["models"]), 2)
        for m in mods["models"]:
            self.assertIn("roc_curves", m["eval_metrics"])
            self.assertIn("confusion_matrix", m["eval_metrics"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
