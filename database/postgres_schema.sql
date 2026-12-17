-- =============================================================================
-- MediScan AI - Normalized PostgreSQL Database Schema (12 Core Tables)
-- Clinical Decision-Support & Medical Imaging Research Platform
-- =============================================================================

CREATE EXTENSION IF NOT EXISTS "pgcrypto";

-- 1. Roles
CREATE TABLE IF NOT EXISTS roles (
    id SERIAL PRIMARY KEY,
    name VARCHAR(32) NOT NULL UNIQUE CHECK (name IN ('administrator', 'radiologist', 'healthcare_staff')),
    description TEXT NOT NULL,
    permissions_json JSONB NOT NULL DEFAULT '[]'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- 2. Users
CREATE TABLE IF NOT EXISTS users (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    role_id INTEGER NOT NULL REFERENCES roles(id) ON DELETE RESTRICT,
    email VARCHAR(255) NOT NULL UNIQUE,
    full_name VARCHAR(160) NOT NULL,
    password_hash TEXT NOT NULL,
    license_number VARCHAR(64),
    department VARCHAR(120),
    is_active BOOLEAN NOT NULL DEFAULT TRUE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_users_role_id ON users(role_id);
CREATE INDEX IF NOT EXISTS idx_users_email ON users(email);

-- 3. Patients (De-identified reference records; sensitive clinical notes encrypted)
CREATE TABLE IF NOT EXISTS patients (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    patient_ref_id VARCHAR(64) NOT NULL UNIQUE,
    age_group VARCHAR(32) NOT NULL,
    biological_sex VARCHAR(16) NOT NULL CHECK (biological_sex IN ('M', 'F', 'O', 'U')),
    clinical_notes_encrypted TEXT,
    created_by UUID NOT NULL REFERENCES users(id) ON DELETE RESTRICT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_patients_ref ON patients(patient_ref_id);

-- 4. Examinations
CREATE TABLE IF NOT EXISTS examinations (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    exam_ref_id VARCHAR(64) NOT NULL UNIQUE,
    patient_id UUID NOT NULL REFERENCES patients(id) ON DELETE CASCADE,
    ordered_by UUID NOT NULL REFERENCES users(id) ON DELETE RESTRICT,
    exam_date DATE NOT NULL,
    modality VARCHAR(32) NOT NULL DEFAULT 'CR/DX',
    body_part VARCHAR(64) NOT NULL DEFAULT 'CHEST',
    clinical_indication TEXT NOT NULL,
    status VARCHAR(32) NOT NULL DEFAULT 'pending_analysis'
        CHECK (status IN ('pending_analysis', 'analyzed_pending_review', 'quality_flagged', 'reviewed', 'finalized')),
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_exams_patient ON examinations(patient_id);
CREATE INDEX IF NOT EXISTS idx_exams_status ON examinations(status);
CREATE INDEX IF NOT EXISTS idx_exams_date ON examinations(exam_date DESC);

-- 5. Medical Images (Originals stored isolated from heatmaps & reports)
CREATE TABLE IF NOT EXISTS medical_images (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    examination_id UUID NOT NULL REFERENCES examinations(id) ON DELETE CASCADE,
    uploaded_by UUID NOT NULL REFERENCES users(id) ON DELETE RESTRICT,
    original_filename_sanitized VARCHAR(255) NOT NULL,
    file_format VARCHAR(16) NOT NULL CHECK (file_format IN ('PNG', 'JPEG', 'DICOM')),
    storage_path TEXT NOT NULL,
    sha256_checksum VARCHAR(64) NOT NULL,
    file_size_bytes BIGINT NOT NULL CHECK (file_size_bytes > 0),
    width INTEGER NOT NULL CHECK (width > 0),
    height INTEGER NOT NULL CHECK (height > 0),
    quality_status VARCHAR(24) NOT NULL CHECK (quality_status IN ('pass', 'warn', 'reject')),
    quality_score DOUBLE PRECISION NOT NULL,
    quality_flags_json JSONB NOT NULL DEFAULT '[]'::jsonb,
    is_synthetic_demo BOOLEAN NOT NULL DEFAULT FALSE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_images_exam ON medical_images(examination_id);
CREATE INDEX IF NOT EXISTS idx_images_quality ON medical_images(quality_status);

-- 6. Image Metadata (DICOM tags & PII scrubbing ledger)
CREATE TABLE IF NOT EXISTS image_metadata (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    image_id UUID NOT NULL UNIQUE REFERENCES medical_images(id) ON DELETE CASCADE,
    dicom_modality VARCHAR(32),
    study_date VARCHAR(32),
    photometric_interpretation VARCHAR(64),
    bits_allocated INTEGER,
    pixel_spacing VARCHAR(64),
    pii_scrubbed BOOLEAN NOT NULL DEFAULT TRUE,
    scrubbed_tags_json JSONB NOT NULL DEFAULT '[]'::jsonb,
    raw_safe_metadata_json JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- 7. AI Models (Versioned registry with validation status & limitations)
CREATE TABLE IF NOT EXISTS ai_models (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    model_key VARCHAR(80) NOT NULL,
    version VARCHAR(32) NOT NULL,
    display_name VARCHAR(160) NOT NULL,
    architecture VARCHAR(120) NOT NULL,
    task_scope VARCHAR(160) NOT NULL,
    validation_status VARCHAR(48) NOT NULL DEFAULT 'research_demo_only',
    is_active BOOLEAN NOT NULL DEFAULT TRUE,
    supported_classes_json JSONB NOT NULL,
    limitations_text TEXT NOT NULL,
    eval_metrics_json JSONB NOT NULL,
    artifact_path TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (model_key, version)
);

-- 8. Model Predictions (Never treated as autonomous diagnosis)
CREATE TABLE IF NOT EXISTS model_predictions (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    image_id UUID NOT NULL REFERENCES medical_images(id) ON DELETE CASCADE,
    ai_model_id UUID NOT NULL REFERENCES ai_models(id) ON DELETE RESTRICT,
    predicted_class VARCHAR(64) NOT NULL,
    confidence_score DOUBLE PRECISION NOT NULL CHECK (confidence_score >= 0.0 AND confidence_score <= 1.0),
    class_probabilities_json JSONB NOT NULL,
    uncertainty_flag BOOLEAN NOT NULL DEFAULT FALSE,
    ood_score DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    status VARCHAR(32) NOT NULL CHECK (status IN ('completed', 'inconclusive', 'quality_rejected', 'failed')),
    inference_ms DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_predictions_image ON model_predictions(image_id);
CREATE INDEX IF NOT EXISTS idx_predictions_model ON model_predictions(ai_model_id);

-- 9. Explainability Results (Separately identifiable heatmaps & overlays)
CREATE TABLE IF NOT EXISTS explainability_results (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    prediction_id UUID NOT NULL UNIQUE REFERENCES model_predictions(id) ON DELETE CASCADE,
    method VARCHAR(64) NOT NULL,
    heatmap_storage_path TEXT NOT NULL,
    overlay_storage_path TEXT NOT NULL,
    attention_summary_json JSONB NOT NULL DEFAULT '{}'::jsonb,
    disclaimer_text TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- 10. Radiologist Reviews
CREATE TABLE IF NOT EXISTS radiologist_reviews (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    prediction_id UUID NOT NULL REFERENCES model_predictions(id) ON DELETE CASCADE,
    examination_id UUID NOT NULL REFERENCES examinations(id) ON DELETE CASCADE,
    reviewer_id UUID NOT NULL REFERENCES users(id) ON DELETE RESTRICT,
    review_decision VARCHAR(32) NOT NULL CHECK (review_decision IN ('confirmed', 'modified', 'rejected', 'needs_repeat')),
    confirmed_finding VARCHAR(120) NOT NULL,
    agrees_with_ai BOOLEAN NOT NULL,
    clinical_observations TEXT NOT NULL,
    correction_notes TEXT,
    signed_off BOOLEAN NOT NULL DEFAULT FALSE,
    signed_off_at TIMESTAMPTZ,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_reviews_exam ON radiologist_reviews(examination_id);
CREATE INDEX IF NOT EXISTS idx_reviews_reviewer ON radiologist_reviews(reviewer_id);

-- 11. Medical Reports
CREATE TABLE IF NOT EXISTS medical_reports (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    report_ref_id VARCHAR(64) NOT NULL UNIQUE,
    examination_id UUID NOT NULL REFERENCES examinations(id) ON DELETE CASCADE,
    review_id UUID REFERENCES radiologist_reviews(id) ON DELETE SET NULL,
    generated_by UUID NOT NULL REFERENCES users(id) ON DELETE RESTRICT,
    pdf_storage_path TEXT NOT NULL,
    report_status VARCHAR(24) NOT NULL CHECK (report_status IN ('preliminary', 'finalized')),
    ai_disclaimer_included BOOLEAN NOT NULL DEFAULT TRUE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_reports_exam ON medical_reports(examination_id);

-- 12. Audit Logs (Immutable event trail)
CREATE TABLE IF NOT EXISTS audit_logs (
    id BIGSERIAL PRIMARY KEY,
    user_id UUID REFERENCES users(id) ON DELETE SET NULL,
    user_email VARCHAR(255),
    role_name VARCHAR(32),
    action VARCHAR(80) NOT NULL,
    resource_type VARCHAR(64) NOT NULL,
    resource_id VARCHAR(128),
    ip_address VARCHAR(64),
    status VARCHAR(24) NOT NULL CHECK (status IN ('success', 'denied', 'error')),
    details_json JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_audit_created ON audit_logs(created_at DESC);
CREATE INDEX IF NOT EXISTS idx_audit_user ON audit_logs(user_id);
CREATE INDEX IF NOT EXISTS idx_audit_action ON audit_logs(action);
