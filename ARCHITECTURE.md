# MediScan AI – System Architecture & Development Roadmap

> **Important Clinical & Research Notice**: MediScan AI is a clinical decision-support and educational research platform. It is **NOT** an autonomous diagnostic or treatment system. In environments without an independently validated clinical model checkpoint, models run in clearly labeled **Research / Synthetic-Trained Demo Mode**, and AI outputs must never be presented as confirmed diagnoses.

---

## 1. High-Level System Architecture

```
+-----------------------------------------------------------------------------------+
|                        Client Browser (Medical SaaS UI)                           |
|  13 Pages: Login, Dashboard, Patients, Upload, Viewer, Results, Heatmap, Review,  |
|  Reports, History, Model Performance, User Mgmt, Settings + AI Info Assistant     |
+-----------------------------------------+-----------------------------------------+
                                          | HTTPS / REST JSON + JWT Bearer Auth
                                          v
+-----------------------------------------------------------------------------------+
|                   Main Application Backend (Port 8000)                            |
|  - Auth & RBAC (Admin, Radiologist, Healthcare Staff) - PBKDF2-HMAC-SHA256 + JWT   |
|  - Input Validation & Audit Logging (append-only audit_logs)                      |
|  - Patient & Examination Management                                               |
|  - Medical Image Ingestion (PNG, JPEG, DICOM Part-10 w/ PII scrubbing)            |
|  - Encrypted-at-rest / Isolated File Storage (originals vs. heatmaps vs. reports) |
|  - Radiologist Review Workflow & Clinical Sign-Off                                |
|  - Professional PDF Report Generator (Matplotlib Vector+Raster PDF)               |
|  - Relational Database (PostgreSQL DDL + SQLite Runtime Adapter)                  |
+-----------------------------------------+-----------------------------------------+
                                          | Internal Service REST API (X-Service-Token)
                                          v
+-----------------------------------------------------------------------------------+
|                   AI Inference Microservice (Port 8001)                           |
|  - Completely decoupled from main backend                                         |
|  - Image Quality Assessment (blur/Laplacian variance, contrast, clipping, size)   |
|  - Out-of-Distribution (OOD) & Uncertainty Detection (cosine/Mahalanobis/entropy) |
|  - Multi-Model Registry:                                                          |
|      1) mediscan-cxr-gapcnn-v1  (Spatial Conv + GAP Classifier + Exact CAM/GradCAM)|
|      2) mediscan-cxr-radiomics-v1 (Gabor/Texture Radiomics + MLP + Occlusion Map) |
|      * Optional PyTorch DenseNet-121 / EfficientNet-B0 adapter when torch present |
|  - Explainable AI Engine (Grad-CAM / CAM heatmap + blended overlay PNG output)    |
+-----------------------------------------------------------------------------------+
                                          ^
                                          | Versioned Model Artifacts + Eval Metrics
+-----------------------------------------+-----------------------------------------+
|                   Offline Model Training & Evaluation Pipeline                    |
|  - Patient-level Train / Validation / Test split (zero patient leakage)           |
|  - Dataset documentation, cleaning, label verification, imbalance analysis        |
|  - Training, Confusion Matrix, ROC Curves, AUROC, Sensitivity, Specificity, F1    |
|  - Versioned artifacts saved to model_registry/<model_id>/<version>/              |
+-----------------------------------------------------------------------------------+
```

---

## 2. Project Folder Structure

```text
mediscan-ai/
├── README.md                          # Local setup, architecture, limitations, and usage
├── .env.example                       # Sample environment configuration
├── requirements.txt                   # Python dependencies (runtime + optional ML stack)
├── docker-compose.yml                 # Production multi-service stack (Postgres, AI, Backend)
├── run_all.py                         # Single-command launcher for AI Service + Main Backend
├── database/
│   ├── postgres_schema.sql            # Normalized 12-table PostgreSQL DDL schema
│   ├── sqlite_schema.sql              # Matching normalized 12-table SQLite runtime schema
│   └── seed_demo.py                   # Deterministic synthetic demo patients, exams & X-rays
├── training/
│   ├── dataset_docs.md                # Dataset provenance, bias, leakage & validation limits
│   ├── synthetic_cxr_dataset.py       # Patient-level synthetic CXR research dataset generator
│   ├── train_models.py                # Offline training + patient-split evaluation pipeline
│   └── torch_densenet_reference.py    # Reference PyTorch DenseNet121 + Grad-CAM trainer
├── ai_service/
│   ├── server.py                      # Standalone AI Inference HTTP Service (Port 8001)
│   ├── fastapi_app.py                 # FastAPI router adapter (when FastAPI/Uvicorn installed)
│   ├── quality.py                     # Image quality & OOD assessment module
│   ├── models.py                      # Multi-model inference & CAM/Grad-CAM explainability
│   └── tests/
│       └── test_ai_service.py
├── backend/
│   ├── server.py                      # Main Backend HTTP Server + Static UI Host (Port 8000)
│   ├── fastapi_app.py                 # FastAPI app wrapper (when FastAPI/Uvicorn installed)
│   ├── config.py                      # Environment & security settings
│   ├── security.py                    # Password hashing, JWT HS256, RBAC, encryption helper
│   ├── db.py                          # Database connection & repository layer
│   ├── dicom_utils.py                 # Pure-Python DICOM Part-10 parser & PII anonymizer
│   ├── image_pipeline.py              # Upload validation, storage isolation, quality & AI client
│   ├── report_generator.py            # Professional multi-section PDF clinical report generator
│   ├── assistant.py                   # Guardrailed Healthcare Information AI Assistant
│   └── routes/                        # Modular route handlers (auth, patients, exams, etc.)
├── web/                               # Offline-capable Medical SaaS Frontend (13 Pages)
│   ├── index.html
│   ├── css/styles.css
│   └── js/
│       ├── api.js
│       ├── charts.js                  # Interactive SVG charts (activity, categories, ROC)
│       ├── viewer.js                  # Zoom/Pan/Contrast/Heatmap Overlay/Comparison viewer
│       ├── assistant.js               # Floating AI Info Assistant drawer
│       └── app.js                     # Router & all 13 role-aware pages
├── frontend/                          # React + TypeScript + Tailwind + Recharts reference app
│   ├── package.json
│   └── src/
├── docs/
│   ├── API_DOCUMENTATION.md           # Complete REST API specification
│   ├── AI_LIMITATIONS_AND_VALIDATION.md
│   └── DEPLOYMENT.md
├── model_registry/                    # Versioned trained model weights & evaluation reports
├── storage/                           # Isolated secure storage (originals, heatmaps, reports)
└── tests/
    └── test_end_to_end.py             # Comprehensive auth, RBAC, upload, AI, review, PDF tests
```

---

## 3. Normalized 12-Table Database Architecture

1. `roles` (`id`, `name`, `description`, `permissions_json`, `created_at`)
2. `users` (`id`, `role_id` FK, `email`, `full_name`, `password_hash`, `license_number`, `department`, `is_active`, `created_at`, `updated_at`)
3. `patients` (`id`, `patient_ref_id` UNIQUE, `age_group`, `biological_sex`, `clinical_notes_encrypted`, `created_by` FK, `created_at`, `updated_at`)
4. `examinations` (`id`, `exam_ref_id` UNIQUE, `patient_id` FK, `ordered_by` FK, `exam_date`, `modality`, `body_part`, `clinical_indication`, `status`, `created_at`, `updated_at`)
5. `medical_images` (`id`, `examination_id` FK, `uploaded_by` FK, `original_filename_sanitized`, `file_format`, `storage_path`, `sha256_checksum`, `file_size_bytes`, `width`, `height`, `quality_status`, `quality_score`, `quality_flags_json`, `is_synthetic_demo`, `created_at`)
6. `image_metadata` (`id`, `image_id` FK UNIQUE, `dicom_modality`, `study_date`, `photometric_interpretation`, `bits_allocated`, `pixel_spacing`, `pii_scrubbed`, `scrubbed_tags_json`, `raw_safe_metadata_json`, `created_at`)
7. `ai_models` (`id`, `model_key`, `version`, `display_name`, `architecture`, `task_scope`, `validation_status`, `is_active`, `supported_classes_json`, `limitations_text`, `eval_metrics_json`, `artifact_path`, `created_at`)
8. `model_predictions` (`id`, `image_id` FK, `ai_model_id` FK, `predicted_class`, `confidence_score`, `class_probabilities_json`, `uncertainty_flag`, `ood_score`, `status`, `inference_ms`, `created_at`)
9. `explainability_results` (`id`, `prediction_id` FK UNIQUE, `method`, `heatmap_storage_path`, `overlay_storage_path`, `attention_summary_json`, `disclaimer_text`, `created_at`)
10. `radiologist_reviews` (`id`, `prediction_id` FK, `examination_id` FK, `reviewer_id` FK, `review_decision`, `confirmed_finding`, `agrees_with_ai`, `clinical_observations`, `correction_notes`, `signed_off`, `signed_off_at`, `created_at`, `updated_at`)
11. `medical_reports` (`id`, `report_ref_id` UNIQUE, `examination_id` FK, `review_id` FK, `generated_by` FK, `pdf_storage_path`, `report_status`, `ai_disclaimer_included`, `created_at`)
12. `audit_logs` (`id`, `user_id` FK NULL, `user_email`, `role_name`, `action`, `resource_type`, `resource_id`, `ip_address`, `status`, `details_json`, `created_at`)

---

## 4. Development Phases

- **Phase 1**: Architecture, folder structure, configuration, environment template, database schemas.
- **Phase 2**: Database layer, password hashing, JWT authentication, RBAC, audit logging.
- **Phase 3**: Patient management, examination management, DICOM/PNG/JPEG upload & validation.
- **Phase 4**: Medical image processing pipeline (quality checks, normalization, PII scrubbing).
- **Phase 5**: Separate AI training pipeline (`training/`) + standalone AI inference microservice (`ai_service/`).
- **Phase 6**: Explainable AI (CAM/Grad-CAM + occlusion heatmaps, overlays, interactive viewer).
- **Phase 7**: Radiologist review workflow & professional PDF medical report generator.
- **Phase 8**: Dashboard analytics (computed exclusively from stored DB records & test evaluations) + 13-page UI.
- **Phase 9**: Security hardening, encryption-at-rest wrapper, automated unit & E2E test suite.
- **Phase 10**: Complete API, AI limitations, deployment, and local setup documentation.
