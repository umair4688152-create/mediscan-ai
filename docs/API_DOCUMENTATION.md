# MediScan AI – Complete REST API Documentation

Base URL (Main Backend): `http://127.0.0.1:8000`  
Internal AI Microservice URL: `http://127.0.0.1:8001` (Protected by `X-Service-Token`)

All protected backend endpoints require `Authorization: Bearer <jwt_token>`.

---

## 1. Authentication & Session

| Method | Endpoint | Access | Description |
|---|---|---|---|
| `GET` | `/api/health` | Public | Returns backend & AI microservice health + loaded model count. |
| `POST` | `/api/auth/login` | Public | Body: `{email, password}`. Returns HS256 JWT + user + permissions. |
| `POST` | `/api/auth/register` | Public | Body: `{full_name, email, password, department, license_number}`. Creates `healthcare_staff` account. |
| `GET` | `/api/auth/me` | Authenticated | Returns active user claims and RBAC permission list. |

---

## 2. Dashboard & Analytics

| Method | Endpoint | Required Permission | Description |
|---|---|---|---|
| `GET` | `/api/dashboard/summary` | `dashboard:read` | Live DB KPIs, analysis activity by date, review status breakdown, preliminary AI pattern counts, recent analyses, and held-out model metrics. |

---

## 3. Patients & Examination History

| Method | Endpoint | Required Permission | Description |
|---|---|---|---|
| `GET` | `/api/patients` | `patients:read` | List de-identified patient records with decrypted clinical notes. |
| `POST` | `/api/patients` | `patients:write` | Body: `{patient_ref_id, age_group, biological_sex, clinical_notes}`. Encrypts notes at rest. |
| `GET` | `/api/patients/{patient_id}/history` | `patients:read` | Returns longitudinal exam history, images, AI predictions, reviews, and reports. |

---

## 4. Examinations, Image Upload & Viewer

| Method | Endpoint | Required Permission | Description |
|---|---|---|---|
| `GET` | `/api/examinations` | `examinations:read` | List examinations with latest image, prediction, review, and report summary. |
| `POST` | `/api/examinations` | `examinations:write` | Body: `{patient_id, exam_date, modality, body_part, clinical_indication}`. |
| `GET` | `/api/examinations/{exam_id}` | `examinations:read` | Full examination bundle including `image_metadata`, `explainability`, `reviews`, `reports`, and `prior_examinations`. |
| `POST` | `/api/images/upload` | `images:upload` | Accepts `multipart/form-data` (`file`, `patient_ref_id` or `examination_id`, `exam_date`, `image_type`, `clinical_indication`, `model_key`, `model_version`) or JSON `{filename, file_b64, ...}`. Validates PNG/JPEG/DICOM, scrubs PII/EXIF, calls AI service, stores isolated artifacts. |
| `GET` | `/api/images/{image_id}/file` | `images:read` | Authenticated PNG byte stream (never public URL). |
| `GET` | `/api/explainability/{prediction_id}/heatmap` | `predictions:read` | Authenticated standalone attention heatmap PNG. |
| `GET` | `/api/explainability/{prediction_id}/overlay` | `predictions:read` | Authenticated blended radiograph + attention overlay PNG. |
| `POST` | `/api/predictions/reanalyze` | `predictions:run` | Body: `{image_id, model_key, model_version}`. Runs a secondary model on an existing image. |

---

## 5. Radiologist Review & PDF Reports

| Method | Endpoint | Required Permission | Description |
|---|---|---|---|
| `POST` | `/api/reviews` | `reviews:write` (+ `reviews:signoff` if `signed_off=true`) | Body: `{prediction_id, examination_id, review_decision, confirmed_finding, agrees_with_ai, clinical_observations, correction_notes, signed_off}`. |
| `GET` | `/api/reports` | `reports:read` | List generated PDF medical reports. |
| `POST` | `/api/reports/generate` | `reports:generate` or `reports:generate_preliminary` (`reports:finalize` if `finalize=true`) | Generates PDF in `storage/reports/`. Finalization requires `radiologist` role and signed-off review. |
| `GET` | `/api/reports/{report_id}/download` | `reports:read` | Authenticated `application/pdf` stream; logged in `audit_logs`. |

---

## 6. AI Models & Healthcare Info Assistant

| Method | Endpoint | Required Permission | Description |
|---|---|---|---|
| `GET` | `/api/models` | `dashboard:read` | Lists registered AI models, limitations, confusion matrices, and ROC curves from held-out test evaluations. |
| `PATCH` | `/api/models/{model_id}` | `models:manage` | Body: `{is_active}`. Admin toggle for model availability. |
| `POST` | `/api/assistant/ask` | `dashboard:read` | Body: `{question, model_key, prediction_id}`. Guardrailed explanation of models/scores/Grad-CAM; refuses diagnosis/treatment queries. |

---

## 7. Administration (Administrator Role Only)

| Method | Endpoint | Required Permission | Description |
|---|---|---|---|
| `GET` | `/api/admin/users` | `users:manage` | List all platform accounts. |
| `POST` | `/api/admin/users` | `users:manage` | Create user with assigned role (`administrator`, `radiologist`, `healthcare_staff`). |
| `PATCH` | `/api/admin/users/{id}` | `users:manage` | Update `is_active` or `role_name`. |
| `GET` | `/api/admin/audit-logs` | `audit:read` | View immutable security & workflow audit trail. |
| `GET` / `PUT` | `/api/admin/settings` | `settings:manage` | View or update platform & uncertainty threshold configuration. |

---

## 8. Internal AI Inference Microservice (`:8001`)

| Method | Endpoint | Header | Description |
|---|---|---|---|
| `GET` | `/v1/health` | None | Health check & loaded model count. |
| `GET` | `/v1/models` | `X-Service-Token` | Model cards & evaluation summaries. |
| `POST` | `/v1/predict` | `X-Service-Token` | Body: `{image_png_b64, model_key, version}`. Runs quality gates, preprocessing, inference, OOD scoring, and Grad-CAM/Occlusion rendering. |
