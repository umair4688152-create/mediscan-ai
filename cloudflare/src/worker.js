/**
 * MediScan AI - Cloudflare Worker Entrypoint (API + D1 + Edge AI + Static Assets).
 */
import { decodePngToGray, encodePng, isDicomBytes, parseDicomBytes, runGapCnnInference } from "./imaging.js";
import { MODEL_CARDS } from "./model_data.js";
import { generatePdfReportBytes } from "./pdf.js";

const ROLE_PERMISSIONS = {
  administrator: [
    "users:manage", "settings:manage", "models:manage", "audit:read",
    "dashboard:read", "patients:read", "examinations:read", "images:read", "predictions:read", "reports:read",
  ],
  radiologist: [
    "dashboard:read", "patients:read", "examinations:read", "examinations:write",
    "images:upload", "images:read", "predictions:read", "predictions:run",
    "reviews:write", "reviews:signoff", "reports:generate", "reports:finalize", "reports:read",
  ],
  healthcare_staff: [
    "dashboard:read", "patients:read", "patients:write", "examinations:read",
    "examinations:write", "images:upload", "images:read", "predictions:read",
    "predictions:run", "reports:generate_preliminary", "reports:read",
  ],
};

const DEFAULT_SETTINGS = {
  platform_name: "MediScan AI",
  institution_label: "Clinical Imaging Research Unit (Cloudflare Edge)",
  default_model_key: "mediscan-cxr-gapcnn",
  default_model_version: "1.0.0",
  confidence_uncertain_threshold: 0.60,
  ood_distance_threshold: 3.20,
  data_retention_days: 365,
  require_radiologist_signoff_for_final_report: true,
  research_demo_banner_enabled: true,
};

const enc = new TextEncoder();
const dec = new TextDecoder();

function b64uEncode(bytes) {
  let bin = "";
  for (let i = 0; i < bytes.length; i++) bin += String.fromCharCode(bytes[i]);
  return btoa(bin).replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/g, "");
}

function b64uDecode(str) {
  const pad = "=".repeat((4 - (str.length % 4)) % 4);
  const bin = atob(str.replace(/-/g, "+").replace(/_/g, "/") + pad);
  const out = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
  return out;
}

function bytesToB64(bytes) {
  let bin = "";
  const chunk = 0x8000;
  for (let i = 0; i < bytes.length; i += chunk) {
    bin += String.fromCharCode(...bytes.subarray(i, i + chunk));
  }
  return btoa(bin);
}

function b64ToBytes(b64) {
  const bin = atob(b64);
  const out = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
  return out;
}

function bytesToHex(bytes) {
  return Array.from(bytes).map((b) => b.toString(16).padStart(2, "0")).join("");
}

function hexToBytes(hex) {
  const out = new Uint8Array(hex.length / 2);
  for (let i = 0; i < out.length; i++) out[i] = parseInt(hex.slice(i * 2, i * 2 + 2), 16);
  return out;
}

async function sha256Hex(bytes) {
  const digest = await crypto.subtle.digest("SHA-256", bytes);
  return bytesToHex(new Uint8Array(digest));
}

async function hashPassword(password, iterations = 100000) {
  if (!password || password.length < 8) throw new Error("Password must be at least 8 characters long.");
  const saltBytes = new Uint8Array(16);
  crypto.getRandomValues(saltBytes);
  const saltHex = bytesToHex(saltBytes);
  const key = await crypto.subtle.importKey("raw", enc.encode(password), "PBKDF2", false, ["deriveBits"]);
  const bits = await crypto.subtle.deriveBits(
    { name: "PBKDF2", salt: enc.encode(saltHex), iterations, hash: "SHA-256" },
    key,
    256
  );
  return `pbkdf2_sha256$${iterations}$${saltHex}$${bytesToHex(new Uint8Array(bits))}`;
}

async function verifyPassword(password, storedHash) {
  try {
    const [alg, iterStr, saltHex, expectedHex] = storedHash.split("$");
    if (alg !== "pbkdf2_sha256") return false;
    const key = await crypto.subtle.importKey("raw", enc.encode(password), "PBKDF2", false, ["deriveBits"]);
    const bits = await crypto.subtle.deriveBits(
      { name: "PBKDF2", salt: enc.encode(saltHex), iterations: parseInt(iterStr, 10), hash: "SHA-256" },
      key,
      256
    );
    return crypto.subtle.timingSafeEqual(new Uint8Array(bits), hexToBytes(expectedHex));
  } catch {
    return false;
  }
}

async function createJwt(payload, secret, expiresMinutes = 480) {
  const now = Math.floor(Date.now() / 1000);
  const claims = { ...payload, iat: now, exp: now + expiresMinutes * 60 };
  const hdr = b64uEncode(enc.encode(JSON.stringify({ alg: "HS256", typ: "JWT" })));
  const bdy = b64uEncode(enc.encode(JSON.stringify(claims)));
  const input = `${hdr}.${bdy}`;
  const key = await crypto.subtle.importKey("raw", enc.encode(secret), { name: "HMAC", hash: "SHA-256" }, false, ["sign"]);
  const sig = await crypto.subtle.sign("HMAC", key, enc.encode(input));
  return `${input}.${b64uEncode(new Uint8Array(sig))}`;
}

async function decodeJwt(token, secret) {
  try {
    const parts = token.trim().split(".");
    if (parts.length !== 3) return null;
    const input = `${parts[0]}.${parts[1]}`;
    const key = await crypto.subtle.importKey("raw", enc.encode(secret), { name: "HMAC", hash: "SHA-256" }, false, ["verify"]);
    const valid = await crypto.subtle.verify("HMAC", key, b64uDecode(parts[2]), enc.encode(input));
    if (!valid) return null;
    const claims = JSON.parse(dec.decode(b64uDecode(parts[1])));
    if ((claims.exp || 0) < Math.floor(Date.now() / 1000)) return null;
    return claims;
  } catch {
    return null;
  }
}

async function deriveAesKey(secret) {
  const digest = await crypto.subtle.digest("SHA-256", enc.encode(secret));
  return crypto.subtle.importKey("raw", digest, "AES-GCM", false, ["encrypt", "decrypt"]);
}

async function encryptText(plaintext, secret) {
  if (!plaintext) return "";
  const iv = new Uint8Array(12);
  crypto.getRandomValues(iv);
  const key = await deriveAesKey(secret);
  const ct = new Uint8Array(await crypto.subtle.encrypt({ name: "AES-GCM", iv }, key, enc.encode(plaintext)));
  const packed = new Uint8Array(12 + ct.length);
  packed.set(iv, 0);
  packed.set(ct, 12);
  return "gcm1:" + bytesToB64(packed);
}

async function decryptText(ciphertext, secret) {
  if (!ciphertext) return "";
  if (!ciphertext.startsWith("gcm1:")) return ciphertext;
  try {
    const packed = b64ToBytes(ciphertext.slice(5));
    const key = await deriveAesKey(secret);
    const pt = await crypto.subtle.decrypt({ name: "AES-GCM", iv: packed.subarray(0, 12) }, key, packed.subarray(12));
    return dec.decode(pt);
  } catch {
    return "[Encrypted]";
  }
}

function jsonResp(data, status = 200) {
  return new Response(JSON.stringify(data), {
    status,
    headers: {
      "Content-Type": "application/json; charset=utf-8",
      "Cache-Control": "no-store",
      "X-Content-Type-Options": "nosniff",
      "X-Frame-Options": "DENY",
    },
  });
}

function hasPermission(role, required) {
  const perms = new Set(ROLE_PERMISSIONS[role] || []);
  return required.some((p) => perms.has(p));
}

async function ensureSeeded(db) {
  const existingRole = await db.prepare("SELECT id FROM roles LIMIT 1").first();
  const now = new Date().toISOString();
  if (!existingRole) {
    const descs = {
      administrator: "Platform administrator: user/role management, AI model versions, settings, and audit logs.",
      radiologist: "Qualified radiologist: image review, heatmap inspection, clinical sign-off, and final report generation.",
      healthcare_staff: "Healthcare staff: patient registration, exam management, image upload, and status tracking.",
    };
    for (const [name, perms] of Object.entries(ROLE_PERMISSIONS)) {
      await db.prepare("INSERT OR IGNORE INTO roles (name, description, permissions_json, created_at) VALUES (?, ?, ?, ?)")
        .bind(name, descs[name], JSON.stringify(perms), now).run();
    }
  }

  const userCount = await db.prepare("SELECT COUNT(*) AS cnt FROM users").first();
  if (!userCount || userCount.cnt === 0) {
    const defaults = [
      ["admin@mediscan.local", "Dr. Amina Rahman (Admin)", "administrator", "Admin@1234!", "ADM-0001", "Radiology Informatics"],
      ["radiologist@mediscan.local", "Dr. Tariq Mahmood, MD", "radiologist", "Radio@1234!", "RAD-88421", "Thoracic Radiology"],
      ["staff@mediscan.local", "Sara Khan, RT(R)", "healthcare_staff", "Staff@1234!", "TEC-44109", "Diagnostic Imaging"],
    ];
    for (const [email, fullName, roleName, pwd, lic, dept] of defaults) {
      const r = await db.prepare("SELECT id FROM roles WHERE name = ?").bind(roleName).first();
      const hash = await hashPassword(pwd);
      await db.prepare(
        "INSERT OR IGNORE INTO users (id, role_id, email, full_name, password_hash, license_number, department, is_active, created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?, 1, ?, ?)"
      ).bind(crypto.randomUUID(), r.id, email, fullName, hash, lic, dept, now, now).run();
    }
  }

  const modelCount = await db.prepare("SELECT COUNT(*) AS cnt FROM ai_models").first();
  if (!modelCount || modelCount.cnt === 0) {
    for (const card of MODEL_CARDS) {
      await db.prepare(
        `INSERT OR IGNORE INTO ai_models (
          id, model_key, version, display_name, architecture, task_scope, validation_status,
          is_active, supported_classes_json, limitations_text, eval_metrics_json, artifact_path, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, 1, ?, ?, ?, ?, ?)`
      ).bind(
        crypto.randomUUID(), card.model_key, card.version, card.display_name, card.architecture,
        card.task_scope, card.validation_status, JSON.stringify(card.supported_classes),
        card.limitations, JSON.stringify(card.eval_metrics), `edge://${card.model_key}/${card.version}`, now
      ).run();
    }
  }
}

async function logAudit(db, { user, action, resourceType, resourceId = null, ip = "0.0.0.0", status = "success", details = {} }) {
  await db.prepare(
    "INSERT INTO audit_logs (user_id, user_email, role_name, action, resource_type, resource_id, ip_address, status, details_json, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)"
  ).bind(
    user?.sub || null, user?.email || null, user?.role || null,
    action, resourceType, resourceId, ip, status, JSON.stringify(details), new Date().toISOString()
  ).run();
}

async function authenticate(request, env, requiredPerms = null) {
  const auth = request.headers.get("Authorization") || "";
  if (!auth.startsWith("Bearer ")) return { error: jsonResp({ error: "Authentication required (Bearer token missing)." }, 401) };
  const secret = env.JWT_SECRET_KEY || "mediscan-edge-fallback-secret";
  const claims = await decodeJwt(auth.slice(7), secret);
  if (!claims) return { error: jsonResp({ error: "Invalid or expired session token." }, 401) };

  const u = await env.DB.prepare(
    "SELECT u.id, u.email, u.full_name, u.is_active, r.name AS role_name FROM users u JOIN roles r ON u.role_id = r.id WHERE u.id = ?"
  ).bind(claims.sub).first();
  if (!u || !u.is_active) return { error: jsonResp({ error: "Account disabled or not found." }, 401) };

  const user = { ...claims, role: u.role_name, name: u.full_name };
  if (requiredPerms && !hasPermission(user.role, requiredPerms)) {
    await logAudit(env.DB, {
      user, action: "rbac_denied", resourceType: "endpoint",
      resourceId: new URL(request.url).pathname, ip: request.headers.get("CF-Connecting-IP") || "unknown",
      status: "denied", details: { required_any: requiredPerms },
    });
    return { error: jsonResp({ error: `Role '${user.role}' lacks permission for this action.` }, 403) };
  }
  return { user };
}

async function loadSettings(env) {
  const row = await env.DB.prepare("SELECT value_json FROM app_settings WHERE setting_key = 'global'").first();
  if (row) {
    try { return { ...DEFAULT_SETTINGS, ...JSON.parse(row.value_json) }; } catch {}
  }
  return { ...DEFAULT_SETTINGS };
}

function answerAssistant(question, modelCard, prediction) {
  const q = (question || "").trim();
  const qLow = q.toLowerCase();
  const triggers = ["prescribe", "medication", "antibiotic", "dosage", "dose", "treat ", "treatment plan", "what medicine", "cure", "diagnose this patient", "does this patient have", "should we discharge", "surgery"];
  if (!q) return { guardrail_triggered: false, answer: "Ask about model scope, confidence scores, Grad-CAM heatmaps, or known AI limitations." };
  if (triggers.some((t) => qLow.includes(t))) {
    return {
      guardrail_triggered: true,
      answer: "Clinical Safety Guardrail: MediScan AI cannot diagnose patients, confirm disease, or recommend medications or treatment plans. This platform provides preliminary decision-support research outputs only. All clinical diagnoses and treatment decisions must be made by a qualified radiologist and treating physician.",
    };
  }
  const parts = [];
  if (qLow.includes("grad-cam") || qLow.includes("heatmap") || qLow.includes("explain") || qLow.includes("attention")) {
    parts.push("What Grad-CAM / Attention Heatmaps Represent: Grad-CAM weights the final spatial convolutional feature maps by their influence on the predicted class score. Warm colors (red/yellow) show regions increasing the model's score for that pattern. Attention is NOT proof of disease—a qualified radiologist must always inspect the original radiograph.");
  }
  if (qLow.includes("confidence") || qLow.includes("score") || qLow.includes("uncertain") || qLow.includes("inconclusive")) {
    parts.push("What Confidence Scores Mean: The confidence score (0%–100%) is the model's softmax probability across trained classes only—NOT clinical disease probability. Outputs below 60% confidence or with elevated Out-of-Distribution (OOD) distance are flagged 'Inconclusive' for mandatory human review.");
  }
  if (qLow.includes("limit") || qLow.includes("bias") || qLow.includes("validat") || qLow.includes("model") || !parts.length) {
    parts.push(modelCard
      ? `Selected Model (${modelCard.display_name} v${modelCard.version}): Scope: ${modelCard.task_scope}. Validation: ${modelCard.validation_status}. Limitations: ${modelCard.limitations_text}`
      : "Model Scope & Limitations: MediScan AI evaluates three research chest X-ray patterns (normal, pneumonia_pattern, lung_opacity_pattern) in Research Demo Mode and is not clinically validated.");
  }
  if (prediction) {
    parts.push(`Current Analysis Context (Decision-Support Only): Pattern '${prediction.predicted_class}' at ${(prediction.confidence_score * 100).toFixed(1)}% confidence (status: ${prediction.status}).`);
  }
  return { guardrail_triggered: false, answer: parts.join("\n\n") };
}

export default {
  async fetch(request, env, ctx) {
    const url = new URL(request.url);
    const path = url.pathname;
    const method = request.method;
    const ip = request.headers.get("CF-Connecting-IP") || "unknown";

    if (!path.startsWith("/api/")) {
      return env.ASSETS.fetch(request);
    }

    console.log(JSON.stringify({ message: "api_request", method, path }));

    try {
      await ensureSeeded(env.DB);
      const jwtSecret = env.JWT_SECRET_KEY || "mediscan-edge-fallback-secret";
      const encSecret = env.DATA_ENCRYPTION_KEY || "mediscan-edge-fallback-enc-key";

      if (path === "/api/health" && method === "GET") {
        const mc = await env.DB.prepare("SELECT COUNT(*) AS cnt FROM ai_models WHERE is_active = 1").first();
        return jsonResp({ status: "ok", service: "mediscan-cloudflare-worker", ai_service_status: "ok (edge)", ai_loaded_models: mc?.cnt || 0 });
      }

      if (path === "/api/auth/login" && method === "POST") {
        const body = await request.json();
        const email = (body.email || "").trim().toLowerCase();
        const row = await env.DB.prepare("SELECT u.*, r.name AS role_name FROM users u JOIN roles r ON u.role_id = r.id WHERE lower(u.email) = ?").bind(email).first();
        if (!row || !row.is_active || !(await verifyPassword(body.password || "", row.password_hash))) {
          await logAudit(env.DB, { user: row ? { sub: row.id, email, role: row.role_name } : { email }, action: "login_failed", resourceType: "auth", ip, status: "denied" });
          return jsonResp({ error: "Invalid email or password." }, 401);
        }
        const token = await createJwt({ sub: row.id, email: row.email, name: row.full_name, role: row.role_name, department: row.department }, jwtSecret);
        ctx.waitUntil(logAudit(env.DB, { user: { sub: row.id, email: row.email, role: row.role_name }, action: "login_success", resourceType: "auth", ip }));
        return jsonResp({
          access_token: token,
          token_type: "bearer",
          user: { id: row.id, email: row.email, full_name: row.full_name, role: row.role_name, license_number: row.license_number, department: row.department },
          permissions: ROLE_PERMISSIONS[row.role_name] || [],
        });
      }

      if (path === "/api/auth/register" && method === "POST") {
        const body = await request.json();
        const email = (body.email || "").trim().toLowerCase();
        const fullName = (body.full_name || "").trim();
        if (!email.includes("@") || !fullName) return jsonResp({ error: "Valid email and full name are required." }, 400);
        const existing = await env.DB.prepare("SELECT id FROM users WHERE lower(email) = ?").bind(email).first();
        if (existing) return jsonResp({ error: "An account with this email already exists." }, 409);
        const hash = await hashPassword(body.password || "");
        const roleRow = await env.DB.prepare("SELECT id FROM roles WHERE name = 'healthcare_staff'").first();
        const uid = crypto.randomUUID();
        const now = new Date().toISOString();
        await env.DB.prepare("INSERT INTO users (id, role_id, email, full_name, password_hash, license_number, department, is_active, created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?, 1, ?, ?)")
          .bind(uid, roleRow.id, email, fullName, hash, body.license_number || "", body.department || "Diagnostic Imaging", now, now).run();
        ctx.waitUntil(logAudit(env.DB, { user: { sub: uid, email, role: "healthcare_staff" }, action: "user_self_registered", resourceType: "user", resourceId: uid, ip }));
        return jsonResp({ message: "Account created with Healthcare Staff role.", user_id: uid, role: "healthcare_staff" }, 201);
      }

      if (path === "/api/auth/me" && method === "GET") {
        const auth = await authenticate(request, env);
        if (auth.error) return auth.error;
        return jsonResp({ user: auth.user, permissions: ROLE_PERMISSIONS[auth.user.role] || [] });
      }

      if (path === "/api/dashboard/summary" && method === "GET") {
        const auth = await authenticate(request, env, ["dashboard:read"]);
        if (auth.error) return auth.error;
        const totImg = (await env.DB.prepare("SELECT COUNT(*) AS c FROM medical_images").first()).c;
        const compAn = (await env.DB.prepare("SELECT COUNT(*) AS c FROM model_predictions WHERE status IN ('completed', 'inconclusive')").first()).c;
        const pendRev = (await env.DB.prepare("SELECT COUNT(*) AS c FROM examinations WHERE status IN ('pending_analysis', 'analyzed_pending_review')").first()).c;
        const attnReq = (await env.DB.prepare("SELECT COUNT(DISTINCT e.id) AS c FROM examinations e JOIN medical_images mi ON mi.examination_id = e.id LEFT JOIN model_predictions mp ON mp.image_id = mi.id WHERE e.status = 'quality_flagged' OR (e.status = 'analyzed_pending_review' AND (mp.uncertainty_flag = 1 OR mp.predicted_class != 'normal'))").first()).c;

        const rbRows = (await env.DB.prepare("SELECT status, COUNT(*) AS cnt FROM examinations GROUP BY status").all()).results;
        const actRows = (await env.DB.prepare("SELECT substr(created_at, 1, 10) AS day, COUNT(*) AS cnt FROM model_predictions GROUP BY substr(created_at, 1, 10) ORDER BY day ASC LIMIT 14").all()).results;
        const fmtRows = (await env.DB.prepare("SELECT file_format, COUNT(*) AS cnt FROM medical_images GROUP BY file_format").all()).results;
        const patRows = (await env.DB.prepare("SELECT predicted_class, COUNT(*) AS cnt FROM model_predictions GROUP BY predicted_class").all()).results;
        const recent = (await env.DB.prepare(`
          SELECT e.id AS examination_id, e.exam_ref_id, e.exam_date, e.status AS exam_status, p.patient_ref_id,
                 mi.id AS image_id, mi.file_format, mi.quality_status, mi.is_synthetic_demo,
                 mp.id AS prediction_id, mp.predicted_class, mp.confidence_score, mp.uncertainty_flag, mp.status AS pred_status, mp.created_at AS analyzed_at,
                 am.display_name AS model_name, am.version AS model_version
          FROM examinations e JOIN patients p ON p.id = e.patient_id
          LEFT JOIN medical_images mi ON mi.examination_id = e.id
          LEFT JOIN model_predictions mp ON mp.image_id = mi.id
          LEFT JOIN ai_models am ON am.id = mp.ai_model_id
          ORDER BY COALESCE(mp.created_at, e.created_at) DESC LIMIT 10
        `).all()).results;
        const modRows = (await env.DB.prepare("SELECT * FROM ai_models WHERE is_active = 1").all()).results;

        return jsonResp({
          kpis: { total_images: totImg, completed_analyses: compAn, pending_reviews: pendRev, attention_required: attnReq },
          charts: {
            activity_series: actRows.map((r) => ({ date: r.day, analyses: r.cnt })),
            image_formats: Object.fromEntries(fmtRows.map((r) => [r.file_format, r.cnt])),
            review_status_breakdown: Object.fromEntries(rbRows.map((r) => [r.status, r.cnt])),
            preliminary_ai_patterns_note: "Preliminary research AI outputs only; NOT confirmed clinical diagnoses.",
            preliminary_ai_patterns: Object.fromEntries(patRows.map((r) => [r.predicted_class, r.cnt])),
          },
          recent_analyses: recent,
          models: modRows.map((m) => ({ model_key: m.model_key, version: m.version, display_name: m.display_name, validation_status: m.validation_status, eval_metrics: JSON.parse(m.eval_metrics_json) })),
        });
      }

      if (path === "/api/patients" && method === "GET") {
        const auth = await authenticate(request, env, ["patients:read"]);
        if (auth.error) return auth.error;
        const rows = (await env.DB.prepare("SELECT p.*, COUNT(e.id) AS exam_count FROM patients p LEFT JOIN examinations e ON e.patient_id = p.id GROUP BY p.id ORDER BY p.created_at DESC").all()).results;
        const patients = await Promise.all(rows.map(async (r) => {
          const { clinical_notes_encrypted, ...rest } = r;
          rest.clinical_notes = await decryptText(clinical_notes_encrypted, encSecret);
          return rest;
        }));
        return jsonResp({ patients });
      }

      if (path === "/api/patients" && method === "POST") {
        const auth = await authenticate(request, env, ["patients:write"]);
        if (auth.error) return auth.error;
        const body = await request.json();
        const ref = (body.patient_ref_id || "").trim().toUpperCase();
        const ageGroup = (body.age_group || "").trim();
        const sex = (body.biological_sex || "U").trim().toUpperCase();
        if (!ref || !ageGroup || !["M", "F", "O", "U"].includes(sex)) return jsonResp({ error: "patient_ref_id, age_group, and biological_sex (M/F/O/U) are required." }, 400);
        if (await env.DB.prepare("SELECT id FROM patients WHERE patient_ref_id = ?").bind(ref).first()) return jsonResp({ error: `Patient '${ref}' already exists.` }, 409);
        const pid = crypto.randomUUID();
        const now = new Date().toISOString();
        const encNotes = await encryptText((body.clinical_notes || "").trim(), encSecret);
        await env.DB.prepare("INSERT INTO patients (id, patient_ref_id, age_group, biological_sex, clinical_notes_encrypted, created_by, created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)")
          .bind(pid, ref, ageGroup, sex, encNotes, auth.user.sub, now, now).run();
        ctx.waitUntil(logAudit(env.DB, { user: auth.user, action: "patient_created", resourceType: "patient", resourceId: pid, ip, details: { patient_ref_id: ref } }));
        return jsonResp({ patient_id: pid, patient_ref_id: ref }, 201);
      }

      if (path.startsWith("/api/patients/") && path.endsWith("/history") && method === "GET") {
        const auth = await authenticate(request, env, ["patients:read"]);
        if (auth.error) return auth.error;
        const pid = path.split("/")[3];
        const p = await env.DB.prepare("SELECT * FROM patients WHERE id = ? OR patient_ref_id = ?").bind(pid, pid).first();
        if (!p) return jsonResp({ error: "Patient not found." }, 404);
        const { clinical_notes_encrypted, ...patient } = p;
        patient.clinical_notes = await decryptText(clinical_notes_encrypted, encSecret);
        const history = (await env.DB.prepare(`
          SELECT e.*, mi.id AS image_id, mi.file_format, mi.width, mi.height, mi.quality_status, mi.quality_score, mi.is_synthetic_demo,
                 mp.id AS prediction_id, mp.predicted_class, mp.confidence_score, mp.uncertainty_flag, mp.status AS pred_status,
                 am.display_name AS model_name, am.version AS model_version,
                 rr.id AS review_id, rr.review_decision, rr.confirmed_finding, rr.signed_off, rr.signed_off_at,
                 mr.id AS report_id, mr.report_ref_id, mr.report_status
          FROM examinations e LEFT JOIN medical_images mi ON mi.examination_id = e.id
          LEFT JOIN model_predictions mp ON mp.image_id = mi.id LEFT JOIN ai_models am ON am.id = mp.ai_model_id
          LEFT JOIN radiologist_reviews rr ON rr.examination_id = e.id LEFT JOIN medical_reports mr ON mr.examination_id = e.id
          WHERE e.patient_id = ? ORDER BY e.exam_date DESC, e.created_at DESC
        `).bind(p.id).all()).results;
        return jsonResp({ patient, history });
      }

      if (path === "/api/examinations" && method === "GET") {
        const auth = await authenticate(request, env, ["examinations:read"]);
        if (auth.error) return auth.error;
        const examinations = (await env.DB.prepare(`
          SELECT e.*, p.patient_ref_id, p.age_group, p.biological_sex,
                 mi.id AS image_id, mi.file_format, mi.quality_status, mi.quality_score, mi.is_synthetic_demo,
                 mp.id AS prediction_id, mp.predicted_class, mp.confidence_score, mp.uncertainty_flag, mp.status AS pred_status,
                 am.model_key, am.display_name AS model_name, am.version AS model_version,
                 rr.id AS review_id, rr.review_decision, rr.confirmed_finding, rr.signed_off,
                 mr.id AS report_id, mr.report_ref_id, mr.report_status
          FROM examinations e JOIN patients p ON p.id = e.patient_id
          LEFT JOIN medical_images mi ON mi.id = (SELECT id FROM medical_images WHERE examination_id = e.id ORDER BY created_at DESC LIMIT 1)
          LEFT JOIN model_predictions mp ON mp.id = (SELECT id FROM model_predictions WHERE image_id = mi.id ORDER BY created_at DESC LIMIT 1)
          LEFT JOIN ai_models am ON am.id = mp.ai_model_id
          LEFT JOIN radiologist_reviews rr ON rr.id = (SELECT id FROM radiologist_reviews WHERE examination_id = e.id ORDER BY updated_at DESC LIMIT 1)
          LEFT JOIN medical_reports mr ON mr.id = (SELECT id FROM medical_reports WHERE examination_id = e.id ORDER BY created_at DESC LIMIT 1)
          ORDER BY e.exam_date DESC, e.created_at DESC
        `).all()).results;
        return jsonResp({ examinations });
      }

      if (path.startsWith("/api/examinations/") && method === "GET") {
        const auth = await authenticate(request, env, ["examinations:read"]);
        if (auth.error) return auth.error;
        const eid = path.split("/")[3];
        const exam = await env.DB.prepare("SELECT * FROM examinations WHERE id = ? OR exam_ref_id = ?").bind(eid, eid).first();
        if (!exam) return jsonResp({ error: "Examination not found." }, 404);
        const pRow = await env.DB.prepare("SELECT * FROM patients WHERE id = ?").bind(exam.patient_id).first();
        const { clinical_notes_encrypted, ...patient } = pRow;
        patient.clinical_notes = await decryptText(clinical_notes_encrypted, encSecret);

        const images = (await env.DB.prepare("SELECT * FROM medical_images WHERE examination_id = ? ORDER BY created_at DESC").bind(exam.id).all()).results;
        for (const img of images) {
          img.quality_flags = JSON.parse(img.quality_flags_json);
          img.metadata = await env.DB.prepare("SELECT * FROM image_metadata WHERE image_id = ?").bind(img.id).first();
        }
        const predictions = (await env.DB.prepare(`
          SELECT mp.*, am.model_key, am.version AS model_version, am.display_name AS model_display_name, am.validation_status, am.limitations_text
          FROM model_predictions mp JOIN medical_images mi ON mi.id = mp.image_id JOIN ai_models am ON am.id = mp.ai_model_id
          WHERE mi.examination_id = ? ORDER BY mp.created_at DESC
        `).bind(exam.id).all()).results;
        for (const pred of predictions) {
          pred.class_probabilities = JSON.parse(pred.class_probabilities_json);
          const exp = await env.DB.prepare("SELECT * FROM explainability_results WHERE prediction_id = ?").bind(pred.id).first();
          pred.explainability = exp ? { ...exp, attention_summary: JSON.parse(exp.attention_summary_json) } : null;
        }
        const reviews = (await env.DB.prepare("SELECT rr.*, u.full_name AS reviewer_name, u.license_number AS reviewer_license FROM radiologist_reviews rr JOIN users u ON u.id = rr.reviewer_id WHERE rr.examination_id = ? ORDER BY rr.updated_at DESC").bind(exam.id).all()).results;
        const reports = (await env.DB.prepare("SELECT * FROM medical_reports WHERE examination_id = ? ORDER BY created_at DESC").bind(exam.id).all()).results;
        const prior_examinations = (await env.DB.prepare("SELECT e.id AS examination_id, e.exam_ref_id, e.exam_date, e.status, mi.id AS image_id, mp.id AS prediction_id, mp.predicted_class, mp.confidence_score FROM examinations e LEFT JOIN medical_images mi ON mi.examination_id = e.id LEFT JOIN model_predictions mp ON mp.image_id = mi.id WHERE e.patient_id = ? AND e.id != ? ORDER BY e.exam_date DESC LIMIT 5").bind(exam.patient_id, exam.id).all()).results;
        return jsonResp({ examination: exam, patient, images, predictions, reviews, reports, prior_examinations });
      }

      if (path === "/api/images/upload" && method === "POST") {
        const auth = await authenticate(request, env, ["images:upload"]);
        if (auth.error) return auth.error;

        const ct = request.headers.get("Content-Type") || "";
        let filename = "upload.png", fileBytes, patientRef = "", examId = "", examDate = new Date().toISOString().slice(0, 10), imageType = "CHEST_XRAY", indication = "Chest X-ray evaluation", modelKey = "mediscan-cxr-gapcnn", normPngB64 = "", isDemo = false;

        if (ct.includes("multipart/form-data")) {
          const fd = await request.formData();
          const f = fd.get("file");
          if (!f || typeof f === "string") return jsonResp({ error: "Multipart field 'file' is required." }, 400);
          filename = f.name || "upload.png";
          fileBytes = new Uint8Array(await f.arrayBuffer());
          patientRef = (fd.get("patient_ref_id") || "").toString().trim().toUpperCase();
          examId = (fd.get("examination_id") || "").toString().trim();
          examDate = (fd.get("exam_date") || examDate).toString().trim();
          imageType = (fd.get("image_type") || imageType).toString().trim();
          indication = (fd.get("clinical_indication") || indication).toString().trim();
          modelKey = (fd.get("model_key") || modelKey).toString().trim();
          normPngB64 = (fd.get("normalized_png_b64") || "").toString().trim();
          isDemo = (fd.get("is_synthetic_demo") || "false").toString() === "true";
        } else {
          const body = await request.json();
          filename = body.filename || "upload.png";
          fileBytes = b64ToBytes(body.file_b64 || "");
          patientRef = (body.patient_ref_id || "").trim().toUpperCase();
          examId = (body.examination_id || "").trim();
          examDate = (body.exam_date || examDate).trim();
          imageType = (body.image_type || imageType).trim();
          indication = (body.clinical_indication || indication).trim();
          modelKey = body.model_key || modelKey;
          normPngB64 = body.normalized_png_b64 || "";
          isDemo = Boolean(body.is_synthetic_demo);
        }

        if (!fileBytes.length) return jsonResp({ error: "Uploaded file is empty." }, 400);

        let fmt = "PNG", width = 0, height = 0, gray, meta;
        if (isDicomBytes(fileBytes)) {
          fmt = "DICOM";
          const dcm = parseDicomBytes(fileBytes);
          width = dcm.width; height = dcm.height; gray = dcm.gray; meta = dcm.metadata;
        } else if (fileBytes[0] === 137 && fileBytes[1] === 80 && fileBytes[2] === 78 && fileBytes[3] === 71) {
          fmt = "PNG";
          const png = await decodePngToGray(fileBytes);
          width = png.width; height = png.height; gray = png.gray;
          meta = { dicom_modality: null, study_date: null, photometric_interpretation: "MONOCHROME2", bits_allocated: 8, pixel_spacing: null, pii_scrubbed: true, scrubbed_tags: ["EXIF_STRIPPED"], raw_safe_metadata: { source_format: "PNG", width, height } };
        } else if (fileBytes[0] === 0xff && fileBytes[1] === 0xd8 && fileBytes[2] === 0xff && normPngB64) {
          fmt = "JPEG";
          const png = await decodePngToGray(b64ToBytes(normPngB64));
          width = png.width; height = png.height; gray = png.gray;
          meta = { dicom_modality: null, study_date: null, photometric_interpretation: "MONOCHROME2", bits_allocated: 8, pixel_spacing: null, pii_scrubbed: true, scrubbed_tags: ["EXIF_STRIPPED"], raw_safe_metadata: { source_format: "JPEG", width, height } };
        } else {
          return jsonResp({ error: "Unsupported or corrupted image format. Upload PNG, uncompressed DICOM (.dcm), or JPEG." }, 400);
        }

        const now = new Date().toISOString();
        if (!examId) {
          if (!patientRef) return jsonResp({ error: "Either examination_id or patient_ref_id is required." }, 400);
          const p = await env.DB.prepare("SELECT id FROM patients WHERE patient_ref_id = ? OR id = ?").bind(patientRef, patientRef).first();
          if (!p) return jsonResp({ error: `Patient '${patientRef}' not found.` }, 404);
          examId = crypto.randomUUID();
          await env.DB.prepare("INSERT INTO examinations (id, exam_ref_id, patient_id, ordered_by, exam_date, modality, body_part, clinical_indication, status, created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'pending_analysis', ?, ?)")
            .bind(examId, `EXM-${examId.slice(0, 8).toUpperCase()}`, p.id, auth.user.sub, examDate, fmt === "DICOM" ? "DX" : "CR/DX", imageType, indication, now, now).run();
        }

        const settings = await loadSettings(env);
        const aiRes = await runGapCnnInference(gray, width, height, settings.confidence_uncertain_threshold, settings.ood_distance_threshold);
        const sanitizedPng = await encodePng(width, height, gray, 1);
        const checksum = await sha256Hex(sanitizedPng);

        const imageId = crypto.randomUUID();
        const origKey = `orig:${imageId}`;
        await env.DB.prepare("INSERT INTO stored_blobs (blob_key, content_type, data_b64, created_at) VALUES (?, 'image/png', ?, ?)").bind(origKey, bytesToB64(sanitizedPng), now).run();
        await env.DB.prepare(`
          INSERT INTO medical_images (id, examination_id, uploaded_by, original_filename_sanitized, file_format, storage_path, sha256_checksum, file_size_bytes, width, height, quality_status, quality_score, quality_flags_json, is_synthetic_demo, created_at)
          VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        `).bind(imageId, examId, auth.user.sub, filename.replace(/[^A-Za-z0-9._-]/g, "_").slice(0, 120), fmt, origKey, checksum, sanitizedPng.length, width, height, aiRes.quality.quality_status, aiRes.quality.quality_score, JSON.stringify(aiRes.quality.flags), isDemo ? 1 : 0, now).run();

        await env.DB.prepare(`
          INSERT INTO image_metadata (id, image_id, dicom_modality, study_date, photometric_interpretation, bits_allocated, pixel_spacing, pii_scrubbed, scrubbed_tags_json, raw_safe_metadata_json, created_at)
          VALUES (?, ?, ?, ?, ?, ?, ?, 1, ?, ?, ?)
        `).bind(crypto.randomUUID(), imageId, meta.dicom_modality, meta.study_date, meta.photometric_interpretation, meta.bits_allocated, meta.pixel_spacing, JSON.stringify(meta.scrubbed_tags), JSON.stringify(meta.raw_safe_metadata), now).run();

        const modRow = await env.DB.prepare("SELECT id FROM ai_models WHERE model_key = ? LIMIT 1").bind(modelKey).first() || await env.DB.prepare("SELECT id FROM ai_models LIMIT 1").first();
        const predId = crypto.randomUUID();
        await env.DB.prepare(`
          INSERT INTO model_predictions (id, image_id, ai_model_id, predicted_class, confidence_score, class_probabilities_json, uncertainty_flag, ood_score, status, inference_ms, created_at)
          VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        `).bind(predId, imageId, modRow.id, aiRes.predicted_class, aiRes.confidence_score, JSON.stringify(aiRes.class_probabilities), aiRes.uncertainty_flag ? 1 : 0, aiRes.ood_score, aiRes.status, aiRes.inference_ms, now).run();

        let explainId = null;
        if (aiRes.explainability) {
          explainId = crypto.randomUUID();
          const hKey = `heat:${predId}`;
          const oKey = `over:${predId}`;
          await env.DB.prepare("INSERT INTO stored_blobs (blob_key, content_type, data_b64, created_at) VALUES (?, 'image/png', ?, ?)").bind(hKey, bytesToB64(aiRes.explainability.heatmapPng), now).run();
          await env.DB.prepare("INSERT INTO stored_blobs (blob_key, content_type, data_b64, created_at) VALUES (?, 'image/png', ?, ?)").bind(oKey, bytesToB64(aiRes.explainability.overlayPng), now).run();
          await env.DB.prepare("INSERT INTO explainability_results (id, prediction_id, method, heatmap_storage_path, overlay_storage_path, attention_summary_json, disclaimer_text, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)")
            .bind(explainId, predId, aiRes.explainability.method, hKey, oKey, JSON.stringify(aiRes.explainability.attention_summary), aiRes.explainability.disclaimer, now).run();
        }

        const newStatus = aiRes.status === "quality_rejected" ? "quality_flagged" : "analyzed_pending_review";
        await env.DB.prepare("UPDATE examinations SET status = ?, updated_at = ? WHERE id = ?").bind(newStatus, now, examId).run();
        ctx.waitUntil(logAudit(env.DB, { user: auth.user, action: "image_uploaded_and_analyzed", resourceType: "examination", resourceId: examId, ip, details: { image_id: imageId, format: fmt } }));

        return jsonResp({
          examination_id: examId,
          image_id: imageId,
          prediction_id: predId,
          explainability_id: explainId,
          file_format: fmt,
          quality: aiRes.quality,
          prediction: {
            status: aiRes.status,
            predicted_class: aiRes.predicted_class,
            confidence_score: aiRes.confidence_score,
            class_probabilities: aiRes.class_probabilities,
            uncertainty_flag: aiRes.uncertainty_flag,
            ood_score: aiRes.ood_score,
            inference_ms: aiRes.inference_ms,
          },
        }, 201);
      }

      if (path.startsWith("/api/images/") && path.endsWith("/file") && method === "GET") {
        const auth = await authenticate(request, env, ["images:read"]);
        if (auth.error) return auth.error;
        const iid = path.split("/")[3];
        const blob = await env.DB.prepare("SELECT data_b64, content_type FROM stored_blobs WHERE blob_key = ?").bind(`orig:${iid}`).first();
        if (!blob) return jsonResp({ error: "Image not found." }, 404);
        return new Response(b64ToBytes(blob.data_b64), { status: 200, headers: { "Content-Type": blob.content_type, "Cache-Control": "private, no-store" } });
      }

      if (path.startsWith("/api/explainability/") && (path.endsWith("/heatmap") || path.endsWith("/overlay")) && method === "GET") {
        const auth = await authenticate(request, env, ["predictions:read"]);
        if (auth.error) return auth.error;
        const parts = path.split("/");
        const key = `${parts[4] === "heatmap" ? "heat" : "over"}:${parts[3]}`;
        const blob = await env.DB.prepare("SELECT data_b64, content_type FROM stored_blobs WHERE blob_key = ?").bind(key).first();
        if (!blob) return jsonResp({ error: "Explainability map not found." }, 404);
        return new Response(b64ToBytes(blob.data_b64), { status: 200, headers: { "Content-Type": blob.content_type, "Cache-Control": "private, no-store" } });
      }

      if (path === "/api/predictions/reanalyze" && method === "POST") {
        const auth = await authenticate(request, env, ["predictions:run"]);
        if (auth.error) return auth.error;
        const body = await request.json();
        const blob = await env.DB.prepare("SELECT data_b64 FROM stored_blobs WHERE blob_key = ?").bind(`orig:${body.image_id}`).first();
        if (!blob) return jsonResp({ error: "Image not found." }, 404);
        const png = await decodePngToGray(b64ToBytes(blob.data_b64));
        const settings = await loadSettings(env);
        const aiRes = await runGapCnnInference(png.gray, png.width, png.height, settings.confidence_uncertain_threshold, settings.ood_distance_threshold);
        const modelKey = body.model_key || "mediscan-cxr-gapcnn";
        const modRow = await env.DB.prepare("SELECT id FROM ai_models WHERE model_key = ? LIMIT 1").bind(modelKey).first() || await env.DB.prepare("SELECT id FROM ai_models LIMIT 1").first();
        const predId = crypto.randomUUID();
        const now = new Date().toISOString();
        await env.DB.prepare("INSERT INTO model_predictions (id, image_id, ai_model_id, predicted_class, confidence_score, class_probabilities_json, uncertainty_flag, ood_score, status, inference_ms, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)")
          .bind(predId, body.image_id, modRow.id, aiRes.predicted_class, aiRes.confidence_score, JSON.stringify(aiRes.class_probabilities), aiRes.uncertainty_flag ? 1 : 0, aiRes.ood_score, aiRes.status, aiRes.inference_ms, now).run();
        if (aiRes.explainability) {
          const hKey = `heat:${predId}`, oKey = `over:${predId}`;
          await env.DB.prepare("INSERT INTO stored_blobs (blob_key, content_type, data_b64, created_at) VALUES (?, 'image/png', ?, ?)").bind(hKey, bytesToB64(aiRes.explainability.heatmapPng), now).run();
          await env.DB.prepare("INSERT INTO stored_blobs (blob_key, content_type, data_b64, created_at) VALUES (?, 'image/png', ?, ?)").bind(oKey, bytesToB64(aiRes.explainability.overlayPng), now).run();
          await env.DB.prepare("INSERT INTO explainability_results (id, prediction_id, method, heatmap_storage_path, overlay_storage_path, attention_summary_json, disclaimer_text, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)")
            .bind(crypto.randomUUID(), predId, aiRes.explainability.method, hKey, oKey, JSON.stringify(aiRes.explainability.attention_summary), aiRes.explainability.disclaimer, now).run();
        }
        return jsonResp({ prediction_id: predId, ai_result: { status: aiRes.status, predicted_class: aiRes.predicted_class, confidence_score: aiRes.confidence_score, class_probabilities: aiRes.class_probabilities } }, 201);
      }

      if (path === "/api/reviews" && method === "POST") {
        const auth = await authenticate(request, env, ["reviews:write"]);
        if (auth.error) return auth.error;
        const body = await request.json();
        const { prediction_id, examination_id, review_decision, confirmed_finding, agrees_with_ai, clinical_observations, correction_notes, signed_off } = body;
        if (!["confirmed", "modified", "rejected", "needs_repeat"].includes(review_decision) || !confirmed_finding || !clinical_observations) {
          return jsonResp({ error: "review_decision, confirmed_finding, and clinical_observations are required." }, 400);
        }
        if (signed_off && !hasPermission(auth.user.role, ["reviews:signoff"])) {
          return jsonResp({ error: "Only qualified radiologists may sign off findings." }, 403);
        }
        const rid = crypto.randomUUID();
        const now = new Date().toISOString();
        await env.DB.prepare("INSERT INTO radiologist_reviews (id, prediction_id, examination_id, reviewer_id, review_decision, confirmed_finding, agrees_with_ai, clinical_observations, correction_notes, signed_off, signed_off_at, created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)")
          .bind(rid, prediction_id, examination_id, auth.user.sub, review_decision, confirmed_finding, agrees_with_ai ? 1 : 0, clinical_observations, correction_notes || "", signed_off ? 1 : 0, signed_off ? now : null, now, now).run();
        await env.DB.prepare("UPDATE examinations SET status = ?, updated_at = ? WHERE id = ?").bind(signed_off ? "finalized" : "reviewed", now, examination_id).run();
        ctx.waitUntil(logAudit(env.DB, { user: auth.user, action: "radiologist_review_submitted", resourceType: "review", resourceId: rid, ip }));
        return jsonResp({ review_id: rid, signed_off: Boolean(signed_off) }, 201);
      }

      if (path === "/api/reports" && method === "GET") {
        const auth = await authenticate(request, env, ["reports:read"]);
        if (auth.error) return auth.error;
        const reports = (await env.DB.prepare("SELECT mr.*, e.exam_ref_id, e.exam_date, p.patient_ref_id, u.full_name AS generated_by_name FROM medical_reports mr JOIN examinations e ON e.id = mr.examination_id JOIN patients p ON p.id = e.patient_id JOIN users u ON u.id = mr.generated_by ORDER BY mr.created_at DESC").all()).results;
        return jsonResp({ reports });
      }

      if (path === "/api/reports/generate" && method === "POST") {
        const auth = await authenticate(request, env, ["reports:generate", "reports:generate_preliminary"]);
        if (auth.error) return auth.error;
        const body = await request.json();
        const finalize = Boolean(body.finalize);
        if (finalize && !hasPermission(auth.user.role, ["reports:finalize"])) {
          return jsonResp({ error: "Only authorized radiologists can finalize clinical reports." }, 403);
        }
        const exam = await env.DB.prepare("SELECT * FROM examinations WHERE id = ?").bind(body.examination_id).first();
        if (!exam) return jsonResp({ error: "Examination not found." }, 404);
        const patient = await env.DB.prepare("SELECT * FROM patients WHERE id = ?").bind(exam.patient_id).first();
        const image = await env.DB.prepare("SELECT * FROM medical_images WHERE examination_id = ? ORDER BY created_at DESC LIMIT 1").bind(exam.id).first();
        if (!image) return jsonResp({ error: "Upload an image before generating a report." }, 400);
        const prediction = await env.DB.prepare("SELECT * FROM model_predictions WHERE image_id = ? ORDER BY created_at DESC LIMIT 1").bind(image.id).first();
        const aiModel = await env.DB.prepare("SELECT * FROM ai_models WHERE id = ?").bind(prediction.ai_model_id).first();
        const review = await env.DB.prepare("SELECT rr.*, u.full_name AS reviewer_name, u.license_number AS reviewer_license FROM radiologist_reviews rr JOIN users u ON u.id = rr.reviewer_id WHERE rr.examination_id = ? ORDER BY rr.updated_at DESC LIMIT 1").bind(exam.id).first();
        if (finalize && (!review || !review.signed_off)) {
          return jsonResp({ error: "A signed-off radiologist review is required before finalizing a report." }, 400);
        }

        const reportId = crypto.randomUUID();
        const reportRef = `RPT-${reportId.slice(0, 8).toUpperCase()}`;
        const reportStatus = finalize ? "finalized" : "preliminary";
        const now = new Date().toISOString();
        const pdfBytes = generatePdfReportBytes({ reportRef, reportStatus, createdAt: now, patient, exam, image, prediction, aiModel, review, generatedBy: auth.user.name });
        const pdfKey = `pdf:${reportId}`;
        await env.DB.prepare("INSERT INTO stored_blobs (blob_key, content_type, data_b64, created_at) VALUES (?, 'application/pdf', ?, ?)").bind(pdfKey, bytesToB64(pdfBytes), now).run();
        await env.DB.prepare("INSERT INTO medical_reports (id, report_ref_id, examination_id, review_id, generated_by, pdf_storage_path, report_status, ai_disclaimer_included, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, 1, ?)")
          .bind(reportId, reportRef, exam.id, review?.id || null, auth.user.sub, pdfKey, reportStatus, now).run();
        ctx.waitUntil(logAudit(env.DB, { user: auth.user, action: "report_generated", resourceType: "report", resourceId: reportId, ip }));
        return jsonResp({ report_id: reportId, report_ref_id: reportRef, report_status: reportStatus }, 201);
      }

      if (path.startsWith("/api/reports/") && path.endsWith("/download") && method === "GET") {
        const auth = await authenticate(request, env, ["reports:read"]);
        if (auth.error) return auth.error;
        const rid = path.split("/")[3];
        const rpt = await env.DB.prepare("SELECT * FROM medical_reports WHERE id = ? OR report_ref_id = ?").bind(rid, rid).first();
        if (!rpt) return jsonResp({ error: "Report not found." }, 404);
        const blob = await env.DB.prepare("SELECT data_b64 FROM stored_blobs WHERE blob_key = ?").bind(rpt.pdf_storage_path).first();
        if (!blob) return jsonResp({ error: "Report PDF missing." }, 404);
        ctx.waitUntil(logAudit(env.DB, { user: auth.user, action: "report_downloaded", resourceType: "report", resourceId: rpt.id, ip }));
        return new Response(b64ToBytes(blob.data_b64), {
          status: 200,
          headers: { "Content-Type": "application/pdf", "Content-Disposition": `inline; filename="${rpt.report_ref_id}.pdf"`, "Cache-Control": "private, no-store" },
        });
      }

      if (path === "/api/models" && method === "GET") {
        const auth = await authenticate(request, env, ["dashboard:read"]);
        if (auth.error) return auth.error;
        const rows = (await env.DB.prepare("SELECT * FROM ai_models ORDER BY created_at DESC").all()).results;
        return jsonResp({ models: rows.map((m) => ({ ...m, supported_classes: JSON.parse(m.supported_classes_json), eval_metrics: JSON.parse(m.eval_metrics_json) })) });
      }

      if (path.startsWith("/api/models/") && method === "PATCH") {
        const auth = await authenticate(request, env, ["models:manage"]);
        if (auth.error) return auth.error;
        const mid = path.split("/")[3];
        const body = await request.json();
        const active = body.is_active ? 1 : 0;
        await env.DB.prepare("UPDATE ai_models SET is_active = ? WHERE id = ?").bind(active, mid).run();
        return jsonResp({ updated: true, is_active: Boolean(active) });
      }

      if (path === "/api/assistant/ask" && method === "POST") {
        const auth = await authenticate(request, env, ["dashboard:read"]);
        if (auth.error) return auth.error;
        const body = await request.json();
        const mc = body.model_key ? await env.DB.prepare("SELECT * FROM ai_models WHERE model_key = ? LIMIT 1").bind(body.model_key).first() : null;
        const pred = body.prediction_id ? await env.DB.prepare("SELECT * FROM model_predictions WHERE id = ?").bind(body.prediction_id).first() : null;
        return jsonResp(answerAssistant(body.question, mc, pred));
      }

      if (path === "/api/admin/users" && method === "GET") {
        const auth = await authenticate(request, env, ["users:manage"]);
        if (auth.error) return auth.error;
        const users = (await env.DB.prepare("SELECT u.id, u.email, u.full_name, u.license_number, u.department, u.is_active, u.created_at, r.name AS role_name FROM users u JOIN roles r ON u.role_id = r.id ORDER BY u.created_at DESC").all()).results;
        return jsonResp({ users });
      }

      if (path === "/api/admin/users" && method === "POST") {
        const auth = await authenticate(request, env, ["users:manage"]);
        if (auth.error) return auth.error;
        const body = await request.json();
        const roleRow = await env.DB.prepare("SELECT id FROM roles WHERE name = ?").bind(body.role_name || "healthcare_staff").first();
        if (!roleRow) return jsonResp({ error: "Invalid role_name." }, 400);
        const hash = await hashPassword(body.password || "");
        const uid = crypto.randomUUID();
        const now = new Date().toISOString();
        await env.DB.prepare("INSERT INTO users (id, role_id, email, full_name, password_hash, license_number, department, is_active, created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?, 1, ?, ?)")
          .bind(uid, roleRow.id, (body.email || "").trim().toLowerCase(), body.full_name || "", hash, body.license_number || "", body.department || "", now, now).run();
        return jsonResp({ user_id: uid, role_name: body.role_name }, 201);
      }

      if (path.startsWith("/api/admin/users/") && method === "PATCH") {
        const auth = await authenticate(request, env, ["users:manage"]);
        if (auth.error) return auth.error;
        const uid = path.split("/")[4];
        const body = await request.json();
        const target = await env.DB.prepare("SELECT * FROM users WHERE id = ?").bind(uid).first();
        if (!target) return jsonResp({ error: "User not found." }, 404);
        let roleId = target.role_id;
        if (body.role_name) {
          const r = await env.DB.prepare("SELECT id FROM roles WHERE name = ?").bind(body.role_name).first();
          if (!r) return jsonResp({ error: "Invalid role_name." }, 400);
          roleId = r.id;
        }
        await env.DB.prepare("UPDATE users SET is_active = ?, role_id = ?, updated_at = ? WHERE id = ?").bind(body.is_active === false ? 0 : 1, roleId, new Date().toISOString(), uid).run();
        return jsonResp({ updated: true });
      }

      if (path === "/api/admin/audit-logs" && method === "GET") {
        const auth = await authenticate(request, env, ["audit:read"]);
        if (auth.error) return auth.error;
        const limit = Math.min(parseInt(url.searchParams.get("limit") || "100", 10), 500);
        const logs = (await env.DB.prepare("SELECT * FROM audit_logs ORDER BY id DESC LIMIT ?").bind(limit).all()).results;
        return jsonResp({ logs });
      }

      if (path === "/api/admin/settings" && method === "GET") {
        const auth = await authenticate(request, env, ["settings:manage"]);
        if (auth.error) return auth.error;
        return jsonResp({ settings: await loadSettings(env) });
      }

      if (path === "/api/admin/settings" && method === "PUT") {
        const auth = await authenticate(request, env, ["settings:manage"]);
        if (auth.error) return auth.error;
        const body = await request.json();
        const merged = { ...(await loadSettings(env)), ...body };
        await env.DB.prepare("INSERT INTO app_settings (setting_key, value_json, updated_at) VALUES ('global', ?, ?) ON CONFLICT(setting_key) DO UPDATE SET value_json = excluded.value_json, updated_at = excluded.updated_at")
          .bind(JSON.stringify(merged), new Date().toISOString()).run();
        return jsonResp({ settings: merged });
      }

      return jsonResp({ error: "Endpoint not found." }, 404);
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      console.error(JSON.stringify({ message: "worker_error", path, error: msg }));
      return jsonResp({ error: msg }, 500);
    }
  },
};
