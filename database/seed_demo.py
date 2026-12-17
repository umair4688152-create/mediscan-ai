"""
Deterministic Synthetic Demo Data Seeder.

Populates realistic synthetic demonstration patients, longitudinal examinations,
PNG and DICOM radiographs, genuine AI microservice predictions & Grad-CAM maps,
one signed-off radiologist review + finalized PDF report, and pending reviews.
All seeded records are explicitly flagged `is_synthetic_demo = 1`.
"""

from __future__ import annotations

import io
import sys
import threading
import time
from pathlib import Path

import numpy as np
from PIL import Image

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from ai_service.server import run_ai_service
from backend.db import get_conn, init_db, log_audit, new_uuid, utcnow_iso
from backend.dicom_utils import create_synthetic_dicom_bytes
from backend.image_pipeline import ingest_and_analyze_image
from backend.report_generator import generate_medical_report_pdf
from backend.security import encrypt_text
from training.synthetic_cxr_dataset import generate_synthetic_cxr


def seed_demo_records() -> None:
    init_db()
    with get_conn() as conn:
        existing_demo = conn.execute("SELECT COUNT(*) FROM medical_images WHERE is_synthetic_demo = 1").fetchone()[0]
        if existing_demo > 0:
            print(f"Demo records already seeded ({existing_demo} synthetic demo images present).")
            return

    # Start temporary AI microservice if not already listening
    srv = None
    try:
        import urllib.request
        urllib.request.urlopen("http://127.0.0.1:8001/v1/health", timeout=1)
    except Exception:
        srv = run_ai_service("127.0.0.1", 8001)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        time.sleep(0.3)

    rng = np.random.default_rng(2026)
    try:
        with get_conn() as conn:
            staff = conn.execute("SELECT id, email, full_name FROM users WHERE email = 'staff@mediscan.local'").fetchone()
            radio = conn.execute("SELECT id, email, full_name, license_number FROM users WHERE email = 'radiologist@mediscan.local'").fetchone()

            demo_specs = [
                ("DEMO-PAT-001", "50-64", "M", "Synthetic demo patient: cough and fever workup.", [
                    ("2026-11-18", "pneumonia_pattern", "PNG", "Initial fever & productive cough evaluation", True),
                    ("2026-12-10", "normal", "DICOM", "Follow-up post-antibiotic radiograph (synthetic demo)", False),
                ]),
                ("DEMO-PAT-002", "65+", "F", "Synthetic demo patient: mild dyspnea screening.", [
                    ("2026-12-12", "lung_opacity_pattern", "PNG", "Bilateral dyspnea and crackles assessment", False),
                ]),
                ("DEMO-PAT-003", "35-49", "M", "Synthetic demo patient: routine pre-op clearance.", [
                    ("2026-12-14", "normal", "DICOM", "Pre-operative chest radiograph", True),
                ]),
            ]

            for pref, age_grp, sex, notes, exams in demo_specs:
                pid = new_uuid()
                now = utcnow_iso()
                conn.execute(
                    """
                    INSERT INTO patients (id, patient_ref_id, age_group, biological_sex, clinical_notes_encrypted, created_by, created_at, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (pid, pref, age_grp, sex, encrypt_text(notes), staff["id"], now, now),
                )

                for idx, (ex_date, pattern, fmt, indication, do_review) in enumerate(exams):
                    eid = new_uuid()
                    eref = f"DEMO-{pref[-3:]}-{idx + 1}"
                    conn.execute(
                        """
                        INSERT INTO examinations (id, exam_ref_id, patient_id, ordered_by, exam_date, modality, body_part, clinical_indication, status, created_at, updated_at)
                        VALUES (?, ?, ?, ?, ?, ?, 'CHEST', ?, 'pending_analysis', ?, ?)
                        """,
                        (eid, eref, pid, staff["id"], ex_date, "DX" if fmt == "DICOM" else "CR/DX", indication, now, now),
                    )
                    img_u8, _ = generate_synthetic_cxr(pattern, rng, size=128)
                    # Upscale to 256x256 for crisp viewer presentation
                    img_256 = np.asarray(Image.fromarray(img_u8, mode="L").resize((256, 256), Image.Resampling.BICUBIC), dtype=np.uint8)
                    if fmt == "DICOM":
                        raw_bytes = create_synthetic_dicom_bytes(img_256, patient_ref=pref, study_date=ex_date.replace("-", ""))
                        fname = f"{eref.lower()}.dcm"
                    else:
                        buf = io.BytesIO()
                        Image.fromarray(img_256, mode="L").save(buf, format="PNG")
                        raw_bytes = buf.getvalue()
                        fname = f"{eref.lower()}.png"

                    res = ingest_and_analyze_image(
                        conn,
                        examination_id=eid,
                        uploaded_by=staff["id"],
                        raw_bytes=raw_bytes,
                        filename=fname,
                        model_key="mediscan-cxr-gapcnn",
                        model_version="1.0.0",
                        is_synthetic_demo=True,
                    )

                    if do_review:
                        rid = new_uuid()
                        finding = "Focal alveolar-like opacity pattern" if pattern == "pneumonia_pattern" else "Clear bilateral lung fields (synthetic demo)"
                        obs = "Synthetic demonstration radiograph reviewed. Lung fields, mediastinal contours, and costophrenic angles evaluated."
                        conn.execute(
                            """
                            INSERT INTO radiologist_reviews (
                                id, prediction_id, examination_id, reviewer_id, review_decision,
                                confirmed_finding, agrees_with_ai, clinical_observations, correction_notes,
                                signed_off, signed_off_at, created_at, updated_at
                            ) VALUES (?, ?, ?, ?, 'confirmed', ?, 1, ?, 'Synthetic demo sign-off', 1, ?, ?, ?)
                            """,
                            (rid, res["prediction_id"], eid, radio["id"], finding, obs, now, now, now),
                        )
                        conn.execute("UPDATE examinations SET status = 'finalized', updated_at = ? WHERE id = ?", (now, eid))

                        exam_row = dict(conn.execute("SELECT * FROM examinations WHERE id = ?", (eid,)).fetchone())
                        pat_row = dict(conn.execute("SELECT * FROM patients WHERE id = ?", (pid,)).fetchone())
                        img_row = dict(conn.execute("SELECT * FROM medical_images WHERE id = ?", (res["image_id"],)).fetchone())
                        pred_row = dict(conn.execute("SELECT * FROM model_predictions WHERE id = ?", (res["prediction_id"],)).fetchone())
                        mod_row = dict(conn.execute("SELECT * FROM ai_models WHERE id = ?", (pred_row["ai_model_id"],)).fetchone())
                        exp_row = dict(conn.execute("SELECT * FROM explainability_results WHERE prediction_id = ?", (res["prediction_id"],)).fetchone())
                        rev_row = dict(conn.execute("SELECT rr.*, u.full_name AS reviewer_name, u.license_number AS reviewer_license FROM radiologist_reviews rr JOIN users u ON u.id = rr.reviewer_id WHERE rr.id = ?", (rid,)).fetchone())

                        rpt_id = new_uuid()
                        rpt_ref = f"RPT-{rpt_id[:8].upper()}"
                        pdf_path = generate_medical_report_pdf(
                            report_ref_id=rpt_ref,
                            exam=exam_row,
                            patient=pat_row,
                            image=img_row,
                            prediction=pred_row,
                            ai_model=mod_row,
                            explainability=exp_row,
                            review=rev_row,
                            generated_by_name=radio["full_name"],
                            report_status="finalized",
                            created_at=now,
                        )
                        conn.execute(
                            """
                            INSERT INTO medical_reports (
                                id, report_ref_id, examination_id, review_id, generated_by,
                                pdf_storage_path, report_status, ai_disclaimer_included, created_at
                            ) VALUES (?, ?, ?, ?, ?, ?, 'finalized', 1, ?)
                            """,
                            (rpt_id, rpt_ref, eid, rid, radio["id"], str(pdf_path), now),
                        )

            log_audit(conn, user=None, action="demo_data_seeded", resource_type="system", status="success", details={"patients_seeded": len(demo_specs)})
            print("Successfully seeded synthetic demonstration patients, DICOM/PNG exams, AI predictions, and PDF reports.")
    finally:
        if srv is not None:
            srv.shutdown()


if __name__ == "__main__":
    seed_demo_records()
