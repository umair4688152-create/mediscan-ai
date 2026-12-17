-- =============================================================================
-- MediScan AI - Normalized SQLite Runtime Schema (Mirror of PostgreSQL DDL)
-- =============================================================================

PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS roles (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL UNIQUE CHECK (name IN ('administrator', 'radiologist', 'healthcare_staff')),
    description TEXT NOT NULL,
    permissions_json TEXT NOT NULL DEFAULT '[]',
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS users (
    id TEXT PRIMARY KEY,
    role_id INTEGER NOT NULL REFERENCES roles(id) ON DELETE RESTRICT,
    email TEXT NOT NULL UNIQUE,
    full_name TEXT NOT NULL,
    password_hash TEXT NOT NULL,
    license_number TEXT,
    department TEXT,
    is_active INTEGER NOT NULL DEFAULT 1,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_users_role_id ON users(role_id);
CREATE INDEX IF NOT EXISTS idx_users_email ON users(email);

CREATE TABLE IF NOT EXISTS patients (
    id TEXT PRIMARY KEY,
    patient_ref_id TEXT NOT NULL UNIQUE,
    age_group TEXT NOT NULL,
    biological_sex TEXT NOT NULL CHECK (biological_sex IN ('M', 'F', 'O', 'U')),
    clinical_notes_encrypted TEXT,
    created_by TEXT NOT NULL REFERENCES users(id) ON DELETE RESTRICT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_patients_ref ON patients(patient_ref_id);

CREATE TABLE IF NOT EXISTS examinations (
    id TEXT PRIMARY KEY,
    exam_ref_id TEXT NOT NULL UNIQUE,
    patient_id TEXT NOT NULL REFERENCES patients(id) ON DELETE CASCADE,
    ordered_by TEXT NOT NULL REFERENCES users(id) ON DELETE RESTRICT,
    exam_date TEXT NOT NULL,
    modality TEXT NOT NULL DEFAULT 'CR/DX',
    body_part TEXT NOT NULL DEFAULT 'CHEST',
    clinical_indication TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'pending_analysis'
        CHECK (status IN ('pending_analysis', 'analyzed_pending_review', 'quality_flagged', 'reviewed', 'finalized')),
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_exams_patient ON examinations(patient_id);
CREATE INDEX IF NOT EXISTS idx_exams_status ON examinations(status);
CREATE INDEX IF NOT EXISTS idx_exams_date ON examinations(exam_date DESC);

CREATE TABLE IF NOT EXISTS medical_images (
    id TEXT PRIMARY KEY,
    examination_id TEXT NOT NULL REFERENCES examinations(id) ON DELETE CASCADE,
    uploaded_by TEXT NOT NULL REFERENCES users(id) ON DELETE RESTRICT,
    original_filename_sanitized TEXT NOT NULL,
    file_format TEXT NOT NULL CHECK (file_format IN ('PNG', 'JPEG', 'DICOM')),
    storage_path TEXT NOT NULL,
    sha256_checksum TEXT NOT NULL,
    file_size_bytes INTEGER NOT NULL CHECK (file_size_bytes > 0),
    width INTEGER NOT NULL CHECK (width > 0),
    height INTEGER NOT NULL CHECK (height > 0),
    quality_status TEXT NOT NULL CHECK (quality_status IN ('pass', 'warn', 'reject')),
    quality_score REAL NOT NULL,
    quality_flags_json TEXT NOT NULL DEFAULT '[]',
    is_synthetic_demo INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_images_exam ON medical_images(examination_id);
CREATE INDEX IF NOT EXISTS idx_images_quality ON medical_images(quality_status);

CREATE TABLE IF NOT EXISTS image_metadata (
    id TEXT PRIMARY KEY,
    image_id TEXT NOT NULL UNIQUE REFERENCES medical_images(id) ON DELETE CASCADE,
    dicom_modality TEXT,
    study_date TEXT,
    photometric_interpretation TEXT,
    bits_allocated INTEGER,
    pixel_spacing TEXT,
    pii_scrubbed INTEGER NOT NULL DEFAULT 1,
    scrubbed_tags_json TEXT NOT NULL DEFAULT '[]',
    raw_safe_metadata_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS ai_models (
    id TEXT PRIMARY KEY,
    model_key TEXT NOT NULL,
    version TEXT NOT NULL,
    display_name TEXT NOT NULL,
    architecture TEXT NOT NULL,
    task_scope TEXT NOT NULL,
    validation_status TEXT NOT NULL DEFAULT 'research_demo_only',
    is_active INTEGER NOT NULL DEFAULT 1,
    supported_classes_json TEXT NOT NULL,
    limitations_text TEXT NOT NULL,
    eval_metrics_json TEXT NOT NULL,
    artifact_path TEXT NOT NULL,
    created_at TEXT NOT NULL,
    UNIQUE (model_key, version)
);

CREATE TABLE IF NOT EXISTS model_predictions (
    id TEXT PRIMARY KEY,
    image_id TEXT NOT NULL REFERENCES medical_images(id) ON DELETE CASCADE,
    ai_model_id TEXT NOT NULL REFERENCES ai_models(id) ON DELETE RESTRICT,
    predicted_class TEXT NOT NULL,
    confidence_score REAL NOT NULL CHECK (confidence_score >= 0.0 AND confidence_score <= 1.0),
    class_probabilities_json TEXT NOT NULL,
    uncertainty_flag INTEGER NOT NULL DEFAULT 0,
    ood_score REAL NOT NULL DEFAULT 0.0,
    status TEXT NOT NULL CHECK (status IN ('completed', 'inconclusive', 'quality_rejected', 'failed')),
    inference_ms REAL NOT NULL DEFAULT 0.0,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_predictions_image ON model_predictions(image_id);
CREATE INDEX IF NOT EXISTS idx_predictions_model ON model_predictions(ai_model_id);

CREATE TABLE IF NOT EXISTS explainability_results (
    id TEXT PRIMARY KEY,
    prediction_id TEXT NOT NULL UNIQUE REFERENCES model_predictions(id) ON DELETE CASCADE,
    method TEXT NOT NULL,
    heatmap_storage_path TEXT NOT NULL,
    overlay_storage_path TEXT NOT NULL,
    attention_summary_json TEXT NOT NULL DEFAULT '{}',
    disclaimer_text TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS radiologist_reviews (
    id TEXT PRIMARY KEY,
    prediction_id TEXT NOT NULL REFERENCES model_predictions(id) ON DELETE CASCADE,
    examination_id TEXT NOT NULL REFERENCES examinations(id) ON DELETE CASCADE,
    reviewer_id TEXT NOT NULL REFERENCES users(id) ON DELETE RESTRICT,
    review_decision TEXT NOT NULL CHECK (review_decision IN ('confirmed', 'modified', 'rejected', 'needs_repeat')),
    confirmed_finding TEXT NOT NULL,
    agrees_with_ai INTEGER NOT NULL,
    clinical_observations TEXT NOT NULL,
    correction_notes TEXT,
    signed_off INTEGER NOT NULL DEFAULT 0,
    signed_off_at TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_reviews_exam ON radiologist_reviews(examination_id);
CREATE INDEX IF NOT EXISTS idx_reviews_reviewer ON radiologist_reviews(reviewer_id);

CREATE TABLE IF NOT EXISTS medical_reports (
    id TEXT PRIMARY KEY,
    report_ref_id TEXT NOT NULL UNIQUE,
    examination_id TEXT NOT NULL REFERENCES examinations(id) ON DELETE CASCADE,
    review_id TEXT REFERENCES radiologist_reviews(id) ON DELETE SET NULL,
    generated_by TEXT NOT NULL REFERENCES users(id) ON DELETE RESTRICT,
    pdf_storage_path TEXT NOT NULL,
    report_status TEXT NOT NULL CHECK (report_status IN ('preliminary', 'finalized')),
    ai_disclaimer_included INTEGER NOT NULL DEFAULT 1,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_reports_exam ON medical_reports(examination_id);

CREATE TABLE IF NOT EXISTS audit_logs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id TEXT REFERENCES users(id) ON DELETE SET NULL,
    user_email TEXT,
    role_name TEXT,
    action TEXT NOT NULL,
    resource_type TEXT NOT NULL,
    resource_id TEXT,
    ip_address TEXT,
    status TEXT NOT NULL CHECK (status IN ('success', 'denied', 'error')),
    details_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_audit_created ON audit_logs(created_at DESC);
CREATE INDEX IF NOT EXISTS idx_audit_user ON audit_logs(user_id);
CREATE INDEX IF NOT EXISTS idx_audit_action ON audit_logs(action);
