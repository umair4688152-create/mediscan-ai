# MediScan AI – Intelligent Medical Image Analysis Platform

A full-stack, security-hardened **clinical decision-support and medical imaging research platform** built with a decoupled AI inference microservice, relational database architecture, explainable AI (Grad-CAM & Spatial Occlusion), DICOM Part-10 PII scrubbing, radiologist sign-off workflow, and PDF report generation.

> **Disclaimer**: MediScan AI is a clinical decision-support and educational research tool, **not** an autonomous diagnostic system. Local models run in clearly labeled **Research / Synthetic-Trained Demo Mode**.

---

## Features Implemented

- **3 Role-Based Access Profiles**:
  - **Administrator**: User/radiologist management, AI model governance, platform settings, immutable audit logs.
  - **Radiologist**: Image & Grad-CAM review, confirm/modify/reject AI findings, clinical observations, sign-off, finalized PDF reports.
  - **Healthcare Staff**: Patient registration, examination management, PNG/JPEG/DICOM image upload, preliminary status tracking.
- **Decoupled AI Inference Microservice (`ai_service/`, Port `8001`)**:
  - Multi-model registry (`mediscan-cxr-gapcnn` v1.0.0 with exact **Grad-CAM**, and `mediscan-cxr-radiomics` v1.0.0 with **Spatial Occlusion Sensitivity**).
  - Image Quality Assessment (resolution, blur/Laplacian variance, contrast, saturation clipping).
  - Out-of-Distribution (OOD) & low-confidence `inconclusive` flagging.
- **Offline Training & Patient-Split Evaluation Pipeline (`training/`)**:
  - Zero-leakage patient-level Train/Val/Test splitting.
  - Real held-out test metrics (Accuracy, Precision, Recall, F1, Sensitivity, Specificity, Macro AUROC, Confusion Matrix, ROC Curves).
  - Reference PyTorch `DenseNet-121` + `Grad-CAM` trainer (`training/torch_densenet_reference.py`).
- **DICOM & Image Security (`backend/dicom_utils.py`, `backend/security.py`)**:
  - Pure-Python DICOM Part-10 parser with automatic PII tag scrubbing (`PatientName`, `PatientID`, `PatientBirthDate`, `InstitutionName`, etc.) and EXIF stripping.
  - PBKDF2-HMAC-SHA256 password hashing, HS256 JWT authentication, Encrypt-then-MAC encrypted clinical notes at rest, and authenticated-only image/heatmap/PDF streaming.
- **13-Page Medical SaaS Web Interface (`web/`)**:
  - Login/Register, Dashboard (live DB KPIs & SVG charts), Patient Management, Drag-and-Drop Image Upload, Interactive Zoom/Pan/Contrast Image Viewer, AI Analysis Results, Heatmap Visualization & Comparison, Radiologist Review, PDF Report Generation, Examination History, Model Performance (ROC curves & Confusion Matrix), User & Audit Management, Settings, plus Guardrailed Healthcare AI Info Assistant.

---

## Local Installation & Running Instructions

### 1. Environment Setup
From the workspace root (`c:\Users\Admin\Desktop\AI Assignment`), using the local Python 3.11 runtime (`.\py311\python.exe`):

```powershell
# Optional: copy sample environment configuration
Copy-Item .\mediscan-ai\.env.example .\mediscan-ai\.env
```

### 2. Train Models & Generate Evaluation Artifacts
```powershell
.\py311\python.exe .\mediscan-ai\training\train_models.py
```

### 3. Seed Synthetic Demonstration Data
```powershell
.\py311\python.exe .\mediscan-ai\database\seed_demo.py
```

### 4. Start Both Services (AI Microservice + Main Backend & Web UI)
```powershell
.\py311\python.exe .\mediscan-ai\run_all.py
```
Open **`http://127.0.0.1:8000`** in your browser.

### Demo Research Credentials
| Role | Email | Password |
|---|---|---|
| Radiologist | `radiologist@mediscan.local` | `Radio@1234!` |
| Healthcare Staff | `staff@mediscan.local` | `Staff@1234!` |
| Administrator | `admin@mediscan.local` | `Admin@1234!` |

### 5. Run Automated End-to-End Tests
```powershell
.\py311\python.exe -m unittest discover -s .\mediscan-ai\tests -v
```

### Production PostgreSQL / Docker Deployment
- PostgreSQL 12-table normalized schema: `database/postgres_schema.sql`
- Containerized multi-service orchestration: `docker-compose.yml`
- Complete REST API spec: `docs/API_DOCUMENTATION.md`
- AI Limitations & Validation Guide: `docs/AI_LIMITATIONS_AND_VALIDATION.md`
