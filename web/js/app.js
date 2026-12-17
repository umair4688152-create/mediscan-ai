import {
  apiRequest,
  clearSession,
  downloadProtectedPdf,
  fetchProtectedBlobUrl,
  getStoredUser,
  getToken,
  saveSession,
} from "./api.js";
import { mountAssistantWidget } from "./assistant.js";
import { renderBarChart, renderRocChart } from "./charts.js";
import { mountMedicalViewer } from "./viewer.js";

const appEl = document.getElementById("app");

const state = {
  user: getStoredUser(),
  page: "dashboard",
  selectedExamId: null,
  selectedPatientId: null,
  selectedModelKey: "mediscan-cxr-gapcnn",
  selectedPredictionId: null,
};

const NAV_ITEMS = [
  { id: "dashboard", label: "Dashboard", group: "Clinical Overview", roles: ["administrator", "radiologist", "healthcare_staff"] },
  { id: "patients", label: "Patient Management", group: "Clinical Overview", roles: ["administrator", "radiologist", "healthcare_staff"] },
  { id: "upload", label: "Image Upload", group: "Imaging Workflow", roles: ["radiologist", "healthcare_staff"] },
  { id: "viewer", label: "Image Viewer", group: "Imaging Workflow", roles: ["administrator", "radiologist", "healthcare_staff"] },
  { id: "results", label: "AI Analysis Results", group: "Imaging Workflow", roles: ["administrator", "radiologist", "healthcare_staff"] },
  { id: "heatmaps", label: "Heatmap Visualization", group: "Explainable AI", roles: ["administrator", "radiologist", "healthcare_staff"] },
  { id: "review", label: "Radiologist Review", group: "Clinical Sign-Off", roles: ["radiologist", "administrator"] },
  { id: "reports", label: "Report Generation", group: "Clinical Sign-Off", roles: ["administrator", "radiologist", "healthcare_staff"] },
  { id: "history", label: "Examination History", group: "Records", roles: ["administrator", "radiologist", "healthcare_staff"] },
  { id: "models", label: "Model Performance", group: "AI Governance", roles: ["administrator", "radiologist", "healthcare_staff"] },
  { id: "users", label: "User & Audit Mgmt", group: "Administration", roles: ["administrator"] },
  { id: "settings", label: "Settings", group: "Administration", roles: ["administrator"] },
];

function esc(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function statusBadge(status) {
  const s = String(status || "").toLowerCase();
  if (["finalized", "pass", "completed", "confirmed", "success"].includes(s)) return `<span class="badge badge-green">${esc(s)}</span>`;
  if (["analyzed_pending_review", "reviewed", "preliminary", "modified", "warn"].includes(s)) return `<span class="badge badge-blue">${esc(s.replace(/_/g, " "))}</span>`;
  if (["inconclusive", "pending_analysis", "needs_repeat"].includes(s)) return `<span class="badge badge-amber">${esc(s.replace(/_/g, " "))}</span>`;
  if (["quality_flagged", "quality_rejected", "reject", "rejected", "denied", "error"].includes(s)) return `<span class="badge badge-red">${esc(s.replace(/_/g, " "))}</span>`;
  return `<span class="badge badge-slate">${esc(s)}</span>`;
}

function navigate(pageId, opts = {}) {
  state.page = pageId;
  if (opts.examId) state.selectedExamId = opts.examId;
  if (opts.patientId) state.selectedPatientId = opts.patientId;
  renderApp();
}

function renderAuthScreen() {
  let mode = "login";
  const draw = () => {
    appEl.innerHTML = `
      <div class="auth-wrap">
        <div class="auth-card">
          <div style="font-size:1.35rem;font-weight:800;color:#0f4c81;">MediScan AI</div>
          <div style="font-size:0.84rem;color:#475569;margin-bottom:16px;">
            Intelligent Medical Image Analysis Platform (Decision-Support & Research)
          </div>
          <div style="display:flex;gap:8px;margin-bottom:16px;">
            <button id="tab-login" class="btn ${mode === "login" ? "" : "btn-secondary"}" style="flex:1;justify-content:center;">Sign In</button>
            <button id="tab-reg" class="btn ${mode === "register" ? "" : "btn-secondary"}" style="flex:1;justify-content:center;">Register Staff</button>
          </div>
          <div id="auth-msg"></div>
          ${
            mode === "login"
              ? `
            <form id="login-form">
              <div style="margin-bottom:12px;">
                <label>Email Address</label>
                <input id="l-email" type="email" required value="radiologist@mediscan.local" />
              </div>
              <div style="margin-bottom:14px;">
                <label>Password</label>
                <input id="l-pass" type="password" required value="Radio@1234!" />
              </div>
              <button class="btn" type="submit" style="width:100%;justify-content:center;">Sign In</button>
            </form>
            <div style="margin-top:16px;padding-top:14px;border-top:1px solid #e2e8f0;font-size:0.78rem;color:#475569;">
              <div style="font-weight:700;margin-bottom:6px;">Demo Research Accounts (Click to Fill):</div>
              <div style="display:flex;gap:6px;flex-wrap:wrap;">
                <button class="btn btn-sm btn-secondary demo-fill" data-e="radiologist@mediscan.local" data-p="Radio@1234!">Radiologist</button>
                <button class="btn btn-sm btn-secondary demo-fill" data-e="staff@mediscan.local" data-p="Staff@1234!">Healthcare Staff</button>
                <button class="btn btn-sm btn-secondary demo-fill" data-e="admin@mediscan.local" data-p="Admin@1234!">Administrator</button>
              </div>
            </div>`
              : `
            <form id="reg-form">
              <div style="margin-bottom:10px;"><label>Full Name</label><input id="r-name" required /></div>
              <div style="margin-bottom:10px;"><label>Email Address</label><input id="r-email" type="email" required /></div>
              <div style="margin-bottom:10px;"><label>Department</label><input id="r-dept" value="Diagnostic Imaging" /></div>
              <div style="margin-bottom:10px;"><label>License / Staff ID</label><input id="r-lic" placeholder="Optional" /></div>
              <div style="margin-bottom:14px;"><label>Password (min 8 chars)</label><input id="r-pass" type="password" minlength="8" required /></div>
              <button class="btn" type="submit" style="width:100%;justify-content:center;">Create Healthcare Staff Account</button>
            </form>`
          }
          <div style="margin-top:14px;font-size:0.74rem;color:#64748b;text-align:center;">
            Research & Clinical Decision-Support System Only — Not Autonomous Diagnosis
          </div>
        </div>
      </div>
    `;
    appEl.querySelector("#tab-login").onclick = () => { mode = "login"; draw(); };
    appEl.querySelector("#tab-reg").onclick = () => { mode = "register"; draw(); };

    if (mode === "login") {
      appEl.querySelectorAll(".demo-fill").forEach((b) => {
        b.onclick = () => {
          appEl.querySelector("#l-email").value = b.dataset.e;
          appEl.querySelector("#l-pass").value = b.dataset.p;
        };
      });
      appEl.querySelector("#login-form").onsubmit = async (e) => {
        e.preventDefault();
        const msg = appEl.querySelector("#auth-msg");
        try {
          const res = await apiRequest("/api/auth/login", {
            method: "POST",
            body: { email: appEl.querySelector("#l-email").value, password: appEl.querySelector("#l-pass").value },
          });
          saveSession(res.access_token, res.user, res.permissions);
          state.user = { ...res.user, permissions: res.permissions };
          state.page = "dashboard";
          renderApp();
        } catch (err) {
          msg.innerHTML = `<div class="alert alert-error">${esc(err.message)}</div>`;
        }
      };
    } else {
      appEl.querySelector("#reg-form").onsubmit = async (e) => {
        e.preventDefault();
        const msg = appEl.querySelector("#auth-msg");
        try {
          const res = await apiRequest("/api/auth/register", {
            method: "POST",
            body: {
              full_name: appEl.querySelector("#r-name").value,
              email: appEl.querySelector("#r-email").value,
              department: appEl.querySelector("#r-dept").value,
              license_number: appEl.querySelector("#r-lic").value,
              password: appEl.querySelector("#r-pass").value,
            },
          });
          msg.innerHTML = `<div class="alert alert-success">${esc(res.message)} You can now sign in.</div>`;
        } catch (err) {
          msg.innerHTML = `<div class="alert alert-error">${esc(err.message)}</div>`;
        }
      };
    }
  };
  draw();
}

async function renderApp() {
  if (!getToken() || !state.user) {
    renderAuthScreen();
    return;
  }
  const role = state.user.role;
  const visibleNav = NAV_ITEMS.filter((n) => n.roles.includes(role));
  if (!visibleNav.some((n) => n.id === state.page)) {
    state.page = visibleNav[0].id;
  }

  let navHtml = "";
  let lastGroup = "";
  for (const item of visibleNav) {
    if (item.group !== lastGroup) {
      navHtml += `<div class="nav-group">${esc(item.group)}</div>`;
      lastGroup = item.group;
    }
    navHtml += `<button class="nav-btn ${state.page === item.id ? "active" : ""}" data-page="${item.id}">${esc(item.label)}</button>`;
  }

  appEl.innerHTML = `
    <div class="layout">
      <aside class="sidebar">
        <div class="brand">
          <div class="brand-title">MediScan AI</div>
          <div class="brand-sub">Clinical Decision-Support Platform</div>
        </div>
        <div class="nav-list">${navHtml}</div>
        <div class="sidebar-footer">
          <div style="font-weight:700;color:#fff;">${esc(state.user.full_name)}</div>
          <div style="color:#93c5fd;text-transform:capitalize;">${esc(role.replace("_", " "))}</div>
          <button id="logout-btn" class="btn btn-sm btn-secondary" style="margin-top:10px;width:100%;justify-content:center;">Sign Out</button>
        </div>
      </aside>
      <div class="main">
        <header class="topbar">
          <div style="font-weight:700;font-size:1.05rem;">${esc(NAV_ITEMS.find((n) => n.id === state.page)?.label || "Dashboard")}</div>
          <div style="display:flex;align-items:center;gap:10px;font-size:0.82rem;color:#475569;">
            <span>Mode: <span class="badge badge-amber">Research / Synthetic Demo</span></span>
            <span>Dept: <strong>${esc(state.user.department || "Radiology")}</strong></span>
          </div>
        </header>
        <div class="disclaimer-bar">
          <span><strong>Decision-Support Notice:</strong> AI outputs and Grad-CAM heatmaps are preliminary research aids only—never autonomous clinical diagnoses.</span>
        </div>
        <main class="content" id="page-content">
          <div class="alert alert-info">Loading...</div>
        </main>
      </div>
    </div>
  `;

  appEl.querySelectorAll(".nav-btn").forEach((b) => {
    b.onclick = () => navigate(b.dataset.page);
  });
  appEl.querySelector("#logout-btn").onclick = () => {
    clearSession();
    state.user = null;
    renderAuthScreen();
  };

  mountAssistantWidget(appEl, () => ({
    modelKey: state.selectedModelKey,
    predictionId: state.selectedPredictionId,
  }));

  const pageEl = appEl.querySelector("#page-content");
  try {
    await renderPage(pageEl);
  } catch (err) {
    pageEl.innerHTML = `<div class="alert alert-error">Failed to load page: ${esc(err.message)}</div>`;
  }
}

async function renderPage(el) {
  switch (state.page) {
    case "dashboard": return renderDashboard(el);
    case "patients": return renderPatients(el);
    case "upload": return renderUpload(el);
    case "viewer": return renderViewerPage(el);
    case "results": return renderResultsPage(el);
    case "heatmaps": return renderHeatmapPage(el);
    case "review": return renderReviewPage(el);
    case "reports": return renderReportsPage(el);
    case "history": return renderHistoryPage(el);
    case "models": return renderModelsPage(el);
    case "users": return renderUsersAndAuditPage(el);
    case "settings": return renderSettingsPage(el);
  }
}

async function renderDashboard(el) {
  const data = await apiRequest("/api/dashboard/summary");
  const { kpis, charts, recent_analyses, models } = data;
  const primaryModel = models[0] || {};
  const mStats = primaryModel.eval_metrics || {};

  el.innerHTML = `
    <div class="grid-4">
      <div class="kpi-card"><div class="kpi-label">Total Uploaded Images</div><div class="kpi-value">${kpis.total_images}</div><div class="kpi-sub">De-identified PNG / JPEG / DICOM</div></div>
      <div class="kpi-card" style="border-left-color:#0284c7;"><div class="kpi-label">Completed AI Analyses</div><div class="kpi-value">${kpis.completed_analyses}</div><div class="kpi-sub">Decoupled inference service</div></div>
      <div class="kpi-card" style="border-left-color:#d97706;"><div class="kpi-label">Pending Radiologist Review</div><div class="kpi-value">${kpis.pending_reviews}</div><div class="kpi-sub">Awaiting clinical verification</div></div>
      <div class="kpi-card" style="border-left-color:#b91c1c;"><div class="kpi-label">Attention Required</div><div class="kpi-value">${kpis.attention_required}</div><div class="kpi-sub">Flagged quality, inconclusive, or abnormal</div></div>
    </div>

    <div class="grid-2">
      <div class="card">
        <h3 class="card-title">Analysis Activity (Analyses per Date)</h3>
        <div id="chart-activity"></div>
      </div>
      <div class="card">
        <h3 class="card-title">Review Workflow Status Breakdown</h3>
        <div id="chart-review"></div>
      </div>
    </div>

    <div class="grid-2">
      <div class="card">
        <h3 class="card-title">Uploaded Image Formats & Preliminary AI Patterns</h3>
        <div style="font-size:0.76rem;color:#92400e;background:#fffbeb;padding:6px 10px;border-radius:6px;margin-bottom:10px;">
          ${esc(charts.preliminary_ai_patterns_note)}
        </div>
        <div id="chart-patterns"></div>
      </div>
      <div class="card">
        <h3 class="card-title">Active Model Benchmark (Held-Out Patient Test Set)</h3>
        <div style="font-size:0.86rem;margin-bottom:10px;"><strong>${esc(primaryModel.display_name || "N/A")}</strong> v${esc(primaryModel.version || "")}</div>
        <div class="grid-3">
          <div><div class="kpi-label">Test Accuracy</div><strong>${((mStats.accuracy || 0) * 100).toFixed(1)}%</strong></div>
          <div><div class="kpi-label">Macro F1</div><strong>${((mStats.f1_macro || 0) * 100).toFixed(1)}%</strong></div>
          <div><div class="kpi-label">Macro AUROC</div><strong>${(mStats.auroc_macro || 0).toFixed(3)}</strong></div>
          <div><div class="kpi-label">Sensitivity</div><strong>${((mStats.sensitivity_macro || 0) * 100).toFixed(1)}%</strong></div>
          <div><div class="kpi-label">Specificity</div><strong>${((mStats.specificity_macro || 0) * 100).toFixed(1)}%</strong></div>
          <div><div class="kpi-label">Test N</div><strong>${mStats.sample_count || 0}</strong></div>
        </div>
        <button class="btn btn-sm btn-secondary" style="margin-top:12px;" id="go-models">Inspect ROC Curves & Limitations</button>
      </div>
    </div>

    <div class="card">
      <h3 class="card-title">Recent Analysis History</h3>
      <div class="table-wrap">
        <table>
          <thead><tr><th>Exam Ref</th><th>Patient Ref</th><th>Date</th><th>Format</th><th>Quality</th><th>AI Pattern (Preliminary)</th><th>Confidence</th><th>Exam Status</th><th>Action</th></tr></thead>
          <tbody>
            ${recent_analyses.map((r) => `
              <tr>
                <td><strong>${esc(r.exam_ref_id)}</strong> ${r.is_synthetic_demo ? '<span class="badge badge-slate">Demo</span>' : ""}</td>
                <td>${esc(r.patient_ref_id)}</td>
                <td>${esc(r.exam_date)}</td>
                <td>${esc(r.file_format || "-")}</td>
                <td>${statusBadge(r.quality_status || "pending")}</td>
                <td>${esc(r.predicted_class || "pending")} ${r.uncertainty_flag ? '<span class="badge badge-amber">Uncertain</span>' : ""}</td>
                <td>${r.confidence_score != null ? (r.confidence_score * 100).toFixed(1) + "%" : "-"}</td>
                <td>${statusBadge(r.exam_status)}</td>
                <td><button class="btn btn-sm open-exam" data-eid="${r.examination_id}">Open</button></td>
              </tr>
            `).join("")}
          </tbody>
        </table>
      </div>
    </div>
  `;

  renderBarChart(
    el.querySelector("#chart-activity"),
    charts.activity_series.map((d) => ({ label: d.date.slice(5), value: d.analyses }))
  );
  renderBarChart(
    el.querySelector("#chart-review"),
    Object.entries(charts.review_status_breakdown).map(([k, v]) => ({ label: k.replace(/_/g, " "), value: v, color: "#0284c7" }))
  );
  renderBarChart(
    el.querySelector("#chart-patterns"),
    Object.entries(charts.preliminary_ai_patterns).map(([k, v]) => ({ label: k.replace(/_/g, " "), value: v, color: "#059669" }))
  );
  el.querySelector("#go-models").onclick = () => navigate("models");
  el.querySelectorAll(".open-exam").forEach((b) => {
    b.onclick = () => navigate("results", { examId: b.dataset.eid });
  });
}

async function renderPatients(el) {
  const { patients } = await apiRequest("/api/patients");
  const canCreate = state.user.permissions.includes("patients:write");
  el.innerHTML = `
    ${canCreate ? `
    <div class="card">
      <h3 class="card-title">Register New Patient (De-Identified Reference)</h3>
      <div id="pat-msg"></div>
      <form id="pat-form" class="form-grid">
        <div><label>Patient Reference ID</label><input id="p-ref" placeholder="e.g. PAT-2026-0101" required /></div>
        <div><label>Age Group</label><select id="p-age"><option>18-34</option><option>35-49</option><option selected>50-64</option><option>65+</option></select></div>
        <div><label>Biological Sex</label><select id="p-sex"><option value="M">M</option><option value="F">F</option><option value="O">O</option><option value="U">U</option></select></div>
        <div><label>Encrypted Clinical Notes</label><input id="p-notes" placeholder="Relevant history (stored encrypted at rest)" /></div>
        <div style="display:flex;align-items:flex-end;"><button class="btn" type="submit">Register Patient</button></div>
      </form>
    </div>` : ""}

    <div class="card">
      <h3 class="card-title">Patient Directory (${patients.length})</h3>
      <div class="table-wrap">
        <table>
          <thead><tr><th>Patient Ref ID</th><th>Age Group</th><th>Sex</th><th>Exams</th><th>Encrypted Clinical Notes</th><th>Actions</th></tr></thead>
          <tbody>
            ${patients.map((p) => `
              <tr>
                <td><strong>${esc(p.patient_ref_id)}</strong></td>
                <td>${esc(p.age_group)}</td>
                <td>${esc(p.biological_sex)}</td>
                <td>${p.exam_count}</td>
                <td>${esc(p.clinical_notes || "-")}</td>
                <td style="display:flex;gap:6px;">
                  <button class="btn btn-sm btn-secondary hist-btn" data-pid="${p.id}">History</button>
                  ${state.user.permissions.includes("images:upload") ? `<button class="btn btn-sm up-btn" data-pref="${esc(p.patient_ref_id)}">Upload X-Ray</button>` : ""}
                </td>
              </tr>
            `).join("")}
          </tbody>
        </table>
      </div>
    </div>
  `;
  const form = el.querySelector("#pat-form");
  if (form) {
    form.onsubmit = async (e) => {
      e.preventDefault();
      try {
        await apiRequest("/api/patients", {
          method: "POST",
          body: {
            patient_ref_id: el.querySelector("#p-ref").value,
            age_group: el.querySelector("#p-age").value,
            biological_sex: el.querySelector("#p-sex").value,
            clinical_notes: el.querySelector("#p-notes").value,
          },
        });
        renderPatients(el);
      } catch (err) {
        el.querySelector("#pat-msg").innerHTML = `<div class="alert alert-error">${esc(err.message)}</div>`;
      }
    };
  }
  el.querySelectorAll(".hist-btn").forEach((b) => (b.onclick = () => navigate("history", { patientId: b.dataset.pid })));
  el.querySelectorAll(".up-btn").forEach((b) => {
    b.onclick = () => {
      state.prefillPatientRef = b.dataset.pref;
      navigate("upload");
    };
  });
}

async function renderUpload(el) {
  const [{ patients }, { models }] = await Promise.all([apiRequest("/api/patients"), apiRequest("/api/models")]);
  const activeModels = models.filter((m) => m.is_active);
  let selectedFile = null;

  el.innerHTML = `
    <div class="card">
      <h3 class="card-title">Upload Medical Image (PNG, JPEG, or Uncompressed DICOM .dcm)</h3>
      <div class="alert alert-info">
        Uploaded files undergo magic-byte validation, EXIF/DICOM PII scrubbing, automated image quality assessment, and decoupled AI analysis.
      </div>
      <div id="up-msg"></div>
      <form id="up-form">
        <div class="form-grid" style="margin-bottom:14px;">
          <div>
            <label>Patient Reference ID</label>
            <select id="u-pat" required>
              ${patients.map((p) => `<option value="${esc(p.patient_ref_id)}" ${state.prefillPatientRef === p.patient_ref_id ? "selected" : ""}>${esc(p.patient_ref_id)} (${esc(p.age_group)}, ${esc(p.biological_sex)})</option>`).join("")}
            </select>
          </div>
          <div><label>Examination Date</label><input id="u-date" type="date" value="${new Date().toISOString().slice(0, 10)}" required /></div>
          <div><label>Image Type</label><select id="u-type"><option value="CHEST_PA">Chest X-Ray (PA)</option><option value="CHEST_AP">Chest X-Ray (AP)</option><option value="CHEST_PORTABLE">Portable Chest X-Ray</option></select></div>
          <div>
            <label>AI Research Model</label>
            <select id="u-model">
              ${activeModels.map((m) => `<option value="${esc(m.model_key)}|${esc(m.version)}">${esc(m.display_name)}</option>`).join("")}
            </select>
          </div>
        </div>
        <div style="margin-bottom:14px;">
          <label>Clinical Indication</label>
          <input id="u-ind" value="Evaluate chest radiograph for focal consolidation or diffuse opacity patterns" required />
        </div>
        <div class="dropzone" id="u-drop">
          <div style="font-weight:700;color:#0f4c81;">Drag & Drop Medical Image Here or Click to Browse</div>
          <div style="font-size:0.8rem;color:#64748b;margin-top:4px;">Accepted: .png, .jpg, .jpeg, .dcm (Max 20 MB)</div>
          <input id="u-file" type="file" accept=".png,.jpg,.jpeg,.dcm,image/png,image/jpeg" style="display:none;" />
          <div id="u-preview" style="margin-top:12px;"></div>
        </div>
        <div id="u-prog" style="margin-top:12px;display:none;">
          <div style="height:8px;background:#e2e8f0;border-radius:999px;overflow:hidden;"><div id="u-bar" style="height:100%;width:45%;background:#0284c7;transition:width 0.3s;"></div></div>
          <div style="font-size:0.8rem;color:#475569;margin-top:4px;">Validating image, scrubbing metadata, and running decoupled AI inference...</div>
        </div>
        <button class="btn" type="submit" style="margin-top:14px;">Upload & Run AI Analysis</button>
      </form>
    </div>
    <div id="up-result"></div>
  `;

  const drop = el.querySelector("#u-drop");
  const fileIn = el.querySelector("#u-file");
  const preview = el.querySelector("#u-preview");

  const handleFile = (f) => {
    selectedFile = f;
    if (!f) return;
    if (f.name.toLowerCase().endsWith(".dcm")) {
      preview.innerHTML = `<div class="badge badge-blue">DICOM selected: ${esc(f.name)} (${(f.size / 1024).toFixed(1)} KB) — PII tags will be scrubbed on ingestion</div>`;
    } else {
      const url = URL.createObjectURL(f);
      preview.innerHTML = `<img src="${url}" style="max-height:180px;border-radius:8px;border:1px solid #cbd5e1;" /><div style="font-size:0.78rem;margin-top:4px;">${esc(f.name)} (${(f.size / 1024).toFixed(1)} KB)</div>`;
    }
  };

  drop.onclick = () => fileIn.click();
  fileIn.onchange = () => handleFile(fileIn.files[0]);
  drop.ondragover = (e) => { e.preventDefault(); drop.classList.add("dragover"); };
  drop.ondragleave = () => drop.classList.remove("dragover");
  drop.ondrop = (e) => {
    e.preventDefault();
    drop.classList.remove("dragover");
    handleFile(e.dataTransfer.files[0]);
  };

  el.querySelector("#up-form").onsubmit = async (e) => {
    e.preventDefault();
    const msg = el.querySelector("#up-msg");
    if (!selectedFile) {
      msg.innerHTML = `<div class="alert alert-error">Please select a PNG, JPEG, or DICOM file.</div>`;
      return;
    }
    const [mKey, mVer] = el.querySelector("#u-model").value.split("|");
    const fd = new FormData();
    fd.append("file", selectedFile);
    fd.append("patient_ref_id", el.querySelector("#u-pat").value);
    fd.append("exam_date", el.querySelector("#u-date").value);
    fd.append("image_type", el.querySelector("#u-type").value);
    fd.append("clinical_indication", el.querySelector("#u-ind").value);
    fd.append("model_key", mKey);
    fd.append("model_version", mVer);
    if (selectedFile.name.toLowerCase().endsWith(".jpg") || selectedFile.name.toLowerCase().endsWith(".jpeg")) {
      try {
        const bmp = await createImageBitmap(selectedFile);
        const cvs = document.createElement("canvas");
        cvs.width = bmp.width;
        cvs.height = bmp.height;
        cvs.getContext("2d").drawImage(bmp, 0, 0);
        const pngDataUrl = cvs.toDataURL("image/png");
        fd.append("normalized_png_b64", pngDataUrl.split(",")[1] || "");
      } catch {
        // Fallback: server decodes raw JPEG directly
      }
    }

    el.querySelector("#u-prog").style.display = "block";
    try {
      const res = await apiRequest("/api/images/upload", { method: "POST", body: fd, isFormData: true });
      el.querySelector("#u-bar").style.width = "100%";
      state.selectedExamId = res.examination_id;
      state.selectedPredictionId = res.prediction_id;
      el.querySelector("#up-result").innerHTML = `
        <div class="card">
          <h3 class="card-title">Analysis Complete (Preliminary Decision-Support)</h3>
          <p><strong>Quality Gate:</strong> ${statusBadge(res.quality.quality_status)} (Score ${res.quality.quality_score})</p>
          <p><strong>AI Output:</strong> ${esc(res.prediction.predicted_class)} — <strong>${(res.prediction.confidence_score * 100).toFixed(1)}%</strong> ${statusBadge(res.prediction.status)}</p>
          <button class="btn" id="view-res-btn">Open Full Results & Grad-CAM Heatmap</button>
        </div>
      `;
      el.querySelector("#view-res-btn").onclick = () => navigate("results", { examId: res.examination_id });
    } catch (err) {
      msg.innerHTML = `<div class="alert alert-error">${esc(err.message)}</div>`;
    } finally {
      el.querySelector("#u-prog").style.display = "none";
    }
  };
}

async function resolveSelectedExam(el) {
  const { examinations } = await apiRequest("/api/examinations");
  if (!examinations.length) {
    el.innerHTML = `<div class="alert alert-info">No examinations found yet. Upload an image first.</div>`;
    return null;
  }
  if (!state.selectedExamId || !examinations.some((e) => e.id === state.selectedExamId)) {
    state.selectedExamId = examinations[0].id;
  }
  const detail = await apiRequest(`/api/examinations/${state.selectedExamId}`);
  return { examinations, detail };
}

function examSelectorBar(examinations, currentId) {
  return `
    <div class="card" style="padding:12px 16px;display:flex;align-items:center;gap:12px;flex-wrap:wrap;">
      <label style="margin:0;">Active Examination:</label>
      <select id="global-exam-sel" style="width:auto;min-width:300px;">
        ${examinations.map((e) => `<option value="${e.id}" ${e.id === currentId ? "selected" : ""}>${esc(e.exam_ref_id)} • ${esc(e.patient_ref_id)} • ${esc(e.exam_date)} (${esc(e.status)})</option>`).join("")}
      </select>
    </div>
  `;
}

async function renderViewerPage(el) {
  const resolved = await resolveSelectedExam(el);
  if (!resolved) return;
  const { examinations, detail } = resolved;
  const img = detail.images[0];
  const pred = detail.predictions[0];
  state.selectedPredictionId = pred?.id || null;

  el.innerHTML = `
    ${examSelectorBar(examinations, detail.examination.id)}
    <div class="grid-2">
      <div class="card" style="grid-column: span 2;">
        <h3 class="card-title">Interactive Medical Image Viewer — ${esc(detail.examination.exam_ref_id)}</h3>
        <div id="viewer-mount"></div>
      </div>
    </div>
    <div class="grid-2">
      <div class="card">
        <h3 class="card-title">Image Metadata & PII Protection</h3>
        ${img ? `
          <p><strong>Format:</strong> ${esc(img.file_format)} (${img.width}x${img.height} px)</p>
          <p><strong>Quality Status:</strong> ${statusBadge(img.quality_status)} (Score ${img.quality_score})</p>
          <p><strong>Quality Flags:</strong> ${img.quality_flags?.length ? esc(img.quality_flags.join(", ")) : "None"}</p>
          <p><strong>PII Scrubbed:</strong> ${img.metadata?.pii_scrubbed ? '<span class="badge badge-green">Yes</span>' : "No"} (${esc(img.metadata?.scrubbed_tags_json || "[]")})</p>
        ` : "<p>No image uploaded.</p>"}
      </div>
      <div class="card">
        <h3 class="card-title">Prior Examination Comparison (Longitudinal Reference)</h3>
        ${detail.prior_examinations.length ? `
          <div id="prior-mount" style="font-size:0.85rem;"></div>
          <div class="alert alert-warn" style="margin-top:10px;margin-bottom:0;">
            Longitudinal AI progression is NOT inferred automatically; radiologist correlation is required.
          </div>
        ` : `<p style="color:#64748b;">No prior examinations recorded for patient ${esc(detail.patient.patient_ref_id)}.</p>`}
      </div>
    </div>
  `;
  el.querySelector("#global-exam-sel").onchange = (e) => navigate("viewer", { examId: e.target.value });
  if (img) {
    mountMedicalViewer(el.querySelector("#viewer-mount"), { imageId: img.id, predictionId: pred?.id, defaultMode: "original" });
  }
  if (detail.prior_examinations.length && detail.prior_examinations[0].image_id) {
    const p0 = detail.prior_examinations[0];
    const pm = el.querySelector("#prior-mount");
    pm.innerHTML = `<p><strong>Prior Exam:</strong> ${esc(p0.exam_ref_id)} (${esc(p0.exam_date)}) — AI Output: ${esc(p0.predicted_class || "N/A")}</p><div id="prior-img"></div>`;
    fetchProtectedBlobUrl(`/api/images/${p0.image_id}/file`).then((u) => {
      pm.querySelector("#prior-img").innerHTML = `<img src="${u}" style="max-height:180px;border-radius:8px;border:1px solid #cbd5e1;" />`;
    });
  }
}

async function renderResultsPage(el) {
  const resolved = await resolveSelectedExam(el);
  if (!resolved) return;
  const { examinations, detail } = resolved;
  const { models } = await apiRequest("/api/models");
  const img = detail.images[0];
  const pred = detail.predictions[0];
  const review = detail.reviews[0];
  state.selectedPredictionId = pred?.id || null;
  state.selectedModelKey = pred?.model_key || state.selectedModelKey;

  el.innerHTML = `
    ${examSelectorBar(examinations, detail.examination.id)}
    <div class="grid-2">
      <div class="card">
        <h3 class="card-title">AI Analysis Output (Preliminary Decision-Support)</h3>
        ${pred ? `
          ${pred.uncertainty_flag ? `<div class="alert alert-warn"><strong>Uncertain / Inconclusive Result:</strong> Low confidence or out-of-distribution input detected (OOD score ${pred.ood_score}). Mandatory radiologist review required.</div>` : ""}
          <p><strong>Exam Reference:</strong> ${esc(detail.examination.exam_ref_id)} &nbsp;|&nbsp; <strong>Patient:</strong> ${esc(detail.patient.patient_ref_id)}</p>
          <p><strong>AI Model:</strong> ${esc(pred.model_display_name)} (v${esc(pred.model_version)})</p>
          <p><strong>Validation Status:</strong> ${statusBadge(pred.validation_status)}</p>
          <p><strong>Predicted Class:</strong> <span style="font-size:1.1rem;font-weight:750;color:#0f4c81;">${esc(pred.predicted_class)}</span> &nbsp; ${statusBadge(pred.status)}</p>
          <p><strong>Confidence Score:</strong> ${(pred.confidence_score * 100).toFixed(1)}% &nbsp;|&nbsp; <strong>Inference:</strong> ${pred.inference_ms} ms</p>
          <div style="margin:12px 0;">
            <div style="font-weight:650;font-size:0.84rem;margin-bottom:6px;">Class Probability Breakdown:</div>
            ${Object.entries(pred.class_probabilities || {}).map(([cls, p]) => `
              <div style="margin-bottom:6px;">
                <div style="display:flex;justify-content:space-between;font-size:0.8rem;"><span>${esc(cls)}</span><span>${(p * 100).toFixed(1)}%</span></div>
                <div style="height:8px;background:#e2e8f0;border-radius:999px;overflow:hidden;"><div style="height:100%;width:${(p * 100).toFixed(1)}%;background:#0284c7;"></div></div>
              </div>
            `).join("")}
          </div>
          <div style="display:flex;gap:8px;flex-wrap:wrap;margin-top:12px;">
            <button class="btn btn-sm" id="go-heat">Inspect Heatmap Overlay</button>
            ${state.user.role === "radiologist" ? `<button class="btn btn-sm btn-secondary" id="go-rev">Submit Radiologist Review</button>` : ""}
          </div>
          ${img ? `
          <div style="margin-top:14px;padding-top:12px;border-top:1px solid #e2e8f0;display:flex;gap:8px;align-items:center;flex-wrap:wrap;">
            <select id="re-model" style="width:auto;">
              ${models.filter((m) => m.is_active).map((m) => `<option value="${esc(m.model_key)}|${esc(m.version)}">${esc(m.display_name)}</option>`).join("")}
            </select>
            <button class="btn btn-sm btn-secondary" id="re-btn">Run Additional Model</button>
          </div>` : ""}
        ` : `<p>No AI prediction recorded yet.</p>`}
      </div>

      <div class="card">
        <h3 class="card-title">Confirmed Radiologist Finding (Distinct from AI)</h3>
        ${review ? `
          <p><strong>Reviewer:</strong> ${esc(review.reviewer_name)} (${esc(review.reviewer_license || "N/A")})</p>
          <p><strong>Decision:</strong> ${statusBadge(review.review_decision)} &nbsp;|&nbsp; <strong>Agrees with AI:</strong> ${review.agrees_with_ai ? "Yes" : "No"}</p>
          <p><strong>Confirmed Finding:</strong> <strong style="color:#047857;">${esc(review.confirmed_finding)}</strong></p>
          <p><strong>Clinical Observations:</strong> ${esc(review.clinical_observations)}</p>
          <p><strong>Sign-Off:</strong> ${review.signed_off ? `<span class="badge badge-green">Signed Off (${esc(review.signed_off_at?.slice(0, 19))})</span>` : `<span class="badge badge-amber">Draft / Not Signed Off</span>`}</p>
        ` : `<div class="alert alert-info">Awaiting qualified radiologist review. AI output has NOT been confirmed as a clinical diagnosis.</div>`}
      </div>
    </div>
  `;

  el.querySelector("#global-exam-sel").onchange = (e) => navigate("results", { examId: e.target.value });
  el.querySelector("#go-heat")?.addEventListener("click", () => navigate("heatmaps", { examId: detail.examination.id }));
  el.querySelector("#go-rev")?.addEventListener("click", () => navigate("review", { examId: detail.examination.id }));
  el.querySelector("#re-btn")?.addEventListener("click", async () => {
    const [mKey, mVer] = el.querySelector("#re-model").value.split("|");
    await apiRequest("/api/predictions/reanalyze", { method: "POST", body: { image_id: img.id, model_key: mKey, model_version: mVer } });
    renderResultsPage(el);
  });
}

async function renderHeatmapPage(el) {
  const resolved = await resolveSelectedExam(el);
  if (!resolved) return;
  const { examinations, detail } = resolved;
  const img = detail.images[0];
  const pred = detail.predictions[0];
  const exp = pred?.explainability;

  el.innerHTML = `
    ${examSelectorBar(examinations, detail.examination.id)}
    <div class="alert alert-info">
      <strong>Explainable AI Interpretation:</strong> Highlighted regions indicate mathematical model attention only — NOT proof of disease.
    </div>
    <div class="card">
      <h3 class="card-title">Interactive Overlay & Attention Comparison (${esc(exp?.method || "Grad-CAM")})</h3>
      <div id="heat-viewer"></div>
    </div>
    <div class="grid-3">
      <div class="card"><h4 class="card-title">Original Radiograph</h4><div id="cmp-orig"></div></div>
      <div class="card"><h4 class="card-title">Standalone Attention Heatmap</h4><div id="cmp-heat"></div></div>
      <div class="card">
        <h4 class="card-title">Attention Zone Summary</h4>
        ${exp?.attention_summary ? `
          <p><strong>Peak Attention Zone:</strong> ${esc(exp.attention_summary.peak_attention_region?.replace(/_/g, " "))}</p>
          <p><strong>High-Attention Area:</strong> ${exp.attention_summary.high_attention_area_pct}%</p>
          ${Object.entries(exp.attention_summary.quadrant_mean_attention || {}).map(([q, v]) => `<div>${esc(q.replace(/_/g, " "))}: <strong>${v}</strong></div>`).join("")}
        ` : `<p>No attention summary available.</p>`}
      </div>
    </div>
  `;
  el.querySelector("#global-exam-sel").onchange = (e) => navigate("heatmaps", { examId: e.target.value });
  if (img) {
    mountMedicalViewer(el.querySelector("#heat-viewer"), { imageId: img.id, predictionId: pred?.id, defaultMode: "overlay" });
    fetchProtectedBlobUrl(`/api/images/${img.id}/file`).then((u) => {
      el.querySelector("#cmp-orig").innerHTML = `<img src="${u}" style="width:100%;max-height:240px;object-fit:contain;background:#090d16;border-radius:8px;" />`;
    });
  }
  if (pred && exp) {
    fetchProtectedBlobUrl(`/api/explainability/${pred.id}/heatmap`).then((u) => {
      el.querySelector("#cmp-heat").innerHTML = `<img src="${u}" style="width:100%;max-height:240px;object-fit:contain;background:#090d16;border-radius:8px;" />`;
    });
  }
}

async function renderReviewPage(el) {
  const resolved = await resolveSelectedExam(el);
  if (!resolved) return;
  const { examinations, detail } = resolved;
  const img = detail.images[0];
  const pred = detail.predictions[0];
  const canSignOff = state.user.permissions.includes("reviews:signoff");

  el.innerHTML = `
    ${examSelectorBar(examinations, detail.examination.id)}
    <div class="grid-2">
      <div class="card">
        <h3 class="card-title">Image & AI Heatmap Inspection</h3>
        <div id="rev-viewer"></div>
      </div>
      <div class="card">
        <h3 class="card-title">Radiologist Findings & Clinical Sign-Off</h3>
        <div class="alert alert-warn">AI predictions never automatically become confirmed diagnoses. Document your independent clinical assessment below.</div>
        <div id="rev-msg"></div>
        ${pred ? `
          <p><strong>AI Suggestion:</strong> ${esc(pred.predicted_class)} (${(pred.confidence_score * 100).toFixed(1)}%)</p>
          <form id="rev-form">
            <div style="margin-bottom:10px;">
              <label>Review Decision</label>
              <select id="rv-dec">
                <option value="confirmed">Confirm AI Pattern</option>
                <option value="modified">Modify Finding</option>
                <option value="rejected">Reject AI Finding</option>
                <option value="needs_repeat">Request Repeat / Quality Review</option>
              </select>
            </div>
            <div style="margin-bottom:10px;"><label>Confirmed Radiologist Finding</label><input id="rv-find" required placeholder="e.g. Clear bilateral lung fields / Left lower lobe consolidation" /></div>
            <div style="margin-bottom:10px;"><label>Clinical Observations</label><textarea id="rv-obs" rows="3" required placeholder="Describe lung fields, cardiomediastinal silhouette, costophrenic angles..."></textarea></div>
            <div style="margin-bottom:10px;"><label>Correction / Addendum Notes</label><textarea id="rv-corr" rows="2" placeholder="Optional notes if modifying or rejecting AI output"></textarea></div>
            <div style="margin-bottom:14px;display:flex;align-items:center;gap:8px;">
              <input id="rv-agree" type="checkbox" checked style="width:auto;" /> <label for="rv-agree" style="margin:0;">Agrees with AI preliminary assessment</label>
            </div>
            ${canSignOff ? `
              <div style="margin-bottom:14px;display:flex;align-items:center;gap:8px;">
                <input id="rv-sign" type="checkbox" checked style="width:auto;" /> <label for="rv-sign" style="margin:0;color:#047857;">Sign Off & Finalize Clinical Review</label>
              </div>
              <button class="btn" type="submit">Save & Sign Off Review</button>
            ` : `<div class="alert alert-error">Only qualified radiologists may submit and sign off clinical findings.</div>`}
          </form>
        ` : `<p>Upload and analyze an image first.</p>`}
      </div>
    </div>
  `;
  el.querySelector("#global-exam-sel").onchange = (e) => navigate("review", { examId: e.target.value });
  if (img) mountMedicalViewer(el.querySelector("#rev-viewer"), { imageId: img.id, predictionId: pred?.id, defaultMode: "overlay" });
  const form = el.querySelector("#rev-form");
  if (form) {
    form.onsubmit = async (e) => {
      e.preventDefault();
      try {
        await apiRequest("/api/reviews", {
          method: "POST",
          body: {
            prediction_id: pred.id,
            examination_id: detail.examination.id,
            review_decision: el.querySelector("#rv-dec").value,
            confirmed_finding: el.querySelector("#rv-find").value,
            clinical_observations: el.querySelector("#rv-obs").value,
            correction_notes: el.querySelector("#rv-corr").value,
            agrees_with_ai: el.querySelector("#rv-agree").checked,
            signed_off: el.querySelector("#rv-sign").checked,
          },
        });
        el.querySelector("#rev-msg").innerHTML = `<div class="alert alert-success">Radiologist review saved successfully.</div>`;
      } catch (err) {
        el.querySelector("#rev-msg").innerHTML = `<div class="alert alert-error">${esc(err.message)}</div>`;
      }
    };
  }
}

async function renderReportsPage(el) {
  const [{ examinations }, { reports }] = await Promise.all([apiRequest("/api/examinations"), apiRequest("/api/reports")]);
  const canFinalize = state.user.permissions.includes("reports:finalize");

  el.innerHTML = `
    <div class="card">
      <h3 class="card-title">Generate Clinical Decision-Support PDF Report</h3>
      <div id="rpt-msg"></div>
      <div class="form-grid">
        <div>
          <label>Select Examination</label>
          <select id="rp-exam">
            ${examinations.map((e) => `<option value="${e.id}" ${e.id === state.selectedExamId ? "selected" : ""}>${esc(e.exam_ref_id)} • ${esc(e.patient_ref_id)} (${esc(e.status)})</option>`).join("")}
          </select>
        </div>
        <div style="display:flex;align-items:flex-end;gap:10px;">
          <button class="btn btn-secondary" id="rp-prelim">Generate Preliminary PDF</button>
          ${canFinalize ? `<button class="btn" id="rp-final">Generate Finalized PDF</button>` : ""}
        </div>
      </div>
    </div>

    <div class="card">
      <h3 class="card-title">Generated Medical Reports (${reports.length})</h3>
      <div class="table-wrap">
        <table>
          <thead><tr><th>Report Ref</th><th>Exam Ref</th><th>Patient Ref</th><th>Status</th><th>Generated By</th><th>Created At</th><th>PDF</th></tr></thead>
          <tbody>
            ${reports.map((r) => `
              <tr>
                <td><strong>${esc(r.report_ref_id)}</strong></td>
                <td>${esc(r.exam_ref_id)}</td>
                <td>${esc(r.patient_ref_id)}</td>
                <td>${statusBadge(r.report_status)}</td>
                <td>${esc(r.generated_by_name)}</td>
                <td>${esc(r.created_at.slice(0, 19))}</td>
                <td><button class="btn btn-sm dl-pdf" data-rid="${r.id}" data-ref="${esc(r.report_ref_id)}">Download PDF</button></td>
              </tr>
            `).join("")}
          </tbody>
        </table>
      </div>
    </div>
  `;

  const gen = async (finalize) => {
    const msg = el.querySelector("#rpt-msg");
    try {
      const res = await apiRequest("/api/reports/generate", {
        method: "POST",
        body: { examination_id: el.querySelector("#rp-exam").value, finalize },
      });
      msg.innerHTML = `<div class="alert alert-success">Report ${esc(res.report_ref_id)} (${esc(res.report_status)}) generated.</div>`;
      renderReportsPage(el);
    } catch (err) {
      msg.innerHTML = `<div class="alert alert-error">${esc(err.message)}</div>`;
    }
  };
  el.querySelector("#rp-prelim").onclick = () => gen(false);
  el.querySelector("#rp-final")?.addEventListener("click", () => gen(true));
  el.querySelectorAll(".dl-pdf").forEach((b) => {
    b.onclick = () => downloadProtectedPdf(`/api/reports/${b.dataset.rid}/download`, `${b.dataset.ref}.pdf`);
  });
}

async function renderHistoryPage(el) {
  const { patients } = await apiRequest("/api/patients");
  if (!patients.length) {
    el.innerHTML = `<div class="alert alert-info">No patients registered yet.</div>`;
    return;
  }
  if (!state.selectedPatientId || !patients.some((p) => p.id === state.selectedPatientId)) {
    state.selectedPatientId = patients[0].id;
  }
  const data = await apiRequest(`/api/patients/${state.selectedPatientId}/history`);

  el.innerHTML = `
    <div class="card" style="display:flex;align-items:center;gap:12px;flex-wrap:wrap;">
      <label style="margin:0;">Select Patient Record:</label>
      <select id="hist-pat" style="width:auto;min-width:260px;">
        ${patients.map((p) => `<option value="${p.id}" ${p.id === state.selectedPatientId ? "selected" : ""}>${esc(p.patient_ref_id)} (${esc(p.age_group)}, ${esc(p.biological_sex)})</option>`).join("")}
      </select>
      <span style="font-size:0.84rem;color:#475569;">Encrypted Notes: <strong>${esc(data.patient.clinical_notes || "None")}</strong></span>
    </div>
    <div class="card">
      <h3 class="card-title">Examination & AI Review History (${data.history.length} records)</h3>
      <div class="table-wrap">
        <table>
          <thead><tr><th>Exam Date</th><th>Exam Ref</th><th>Indication</th><th>Quality</th><th>AI Pattern (Preliminary)</th><th>Confidence</th><th>Radiologist Finding</th><th>Report</th><th>Open</th></tr></thead>
          <tbody>
            ${data.history.map((h) => `
              <tr>
                <td>${esc(h.exam_date)}</td>
                <td><strong>${esc(h.exam_ref_id)}</strong></td>
                <td>${esc(h.clinical_indication)}</td>
                <td>${statusBadge(h.quality_status || "pending")}</td>
                <td>${esc(h.predicted_class || "-")}</td>
                <td>${h.confidence_score != null ? (h.confidence_score * 100).toFixed(1) + "%" : "-"}</td>
                <td>${esc(h.confirmed_finding || "Pending Review")} ${h.signed_off ? '<span class="badge badge-green">Signed</span>' : ""}</td>
                <td>${h.report_ref_id ? esc(h.report_ref_id) : "-"}</td>
                <td><button class="btn btn-sm open-h-exam" data-eid="${h.id}">View</button></td>
              </tr>
            `).join("")}
          </tbody>
        </table>
      </div>
    </div>
  `;
  el.querySelector("#hist-pat").onchange = (e) => { state.selectedPatientId = e.target.value; renderHistoryPage(el); };
  el.querySelectorAll(".open-h-exam").forEach((b) => (b.onclick = () => navigate("results", { examId: b.dataset.eid })));
}

async function renderModelsPage(el) {
  const { models } = await apiRequest("/api/models");
  const isAdmin = state.user.permissions.includes("models:manage");

  el.innerHTML = `
    <div class="alert alert-warn">
      All metrics below are computed exclusively on a held-out, zero-leakage patient-level evaluation test set. Single image predictions are never used as accuracy evidence.
    </div>
    ${models.map((m, idx) => {
      const em = m.eval_metrics || {};
      const cm = em.confusion_matrix || [];
      return `
        <div class="card">
          <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:10px;">
            <div>
              <h3 class="card-title" style="margin:0;">${esc(m.display_name)} <span class="badge badge-amber">${esc(m.validation_status)}</span></h3>
              <div style="font-size:0.82rem;color:#475569;margin-top:4px;">${esc(m.architecture)} • Version ${esc(m.version)}</div>
            </div>
            ${isAdmin ? `<button class="btn btn-sm btn-secondary toggle-m" data-mid="${m.id}" data-act="${m.is_active ? 0 : 1}">${m.is_active ? "Disable Model" : "Enable Model"}</button>` : ""}
          </div>
          <p style="font-size:0.84rem;margin:10px 0;"><strong>Task Scope:</strong> ${esc(m.task_scope)}</p>
          <p style="font-size:0.84rem;color:#991b1b;background:#fef2f2;padding:8px 10px;border-radius:6px;"><strong>Documented Limitations:</strong> ${esc(m.limitations_text)}</p>
          <div class="grid-4" style="margin-top:12px;">
            <div class="kpi-card"><div class="kpi-label">Accuracy</div><div class="kpi-value" style="font-size:1.35rem;">${((em.accuracy || 0) * 100).toFixed(1)}%</div></div>
            <div class="kpi-card"><div class="kpi-label">Precision / Recall / F1</div><div class="kpi-value" style="font-size:1.25rem;">${((em.precision_macro || 0) * 100).toFixed(1)}% / ${((em.recall_macro || 0) * 100).toFixed(1)}% / ${((em.f1_macro || 0) * 100).toFixed(1)}%</div></div>
            <div class="kpi-card"><div class="kpi-label">Sensitivity / Specificity</div><div class="kpi-value" style="font-size:1.25rem;">${((em.sensitivity_macro || 0) * 100).toFixed(1)}% / ${((em.specificity_macro || 0) * 100).toFixed(1)}%</div></div>
            <div class="kpi-card"><div class="kpi-label">Macro AUROC</div><div class="kpi-value" style="font-size:1.35rem;">${(em.auroc_macro || 0).toFixed(4)}</div></div>
          </div>
          <div class="grid-2" style="margin-top:12px;">
            <div>
              <h4 style="margin:0 0 8px;">One-vs-Rest ROC Curves (Test Split, N=${em.sample_count || 0})</h4>
              <div id="roc-${idx}"></div>
            </div>
            <div>
              <h4 style="margin:0 0 8px;">Confusion Matrix (Rows=True, Cols=Predicted)</h4>
              <div class="table-wrap">
                <table>
                  <thead><tr><th>True \\ Pred</th>${(m.supported_classes || []).map((c) => `<th>${esc(c.replace(/_/g, " "))}</th>`).join("")}</tr></thead>
                  <tbody>
                    ${cm.map((row, ri) => `<tr><th>${esc((m.supported_classes || [])[ri].replace(/_/g, " "))}</th>${row.map((v, ci) => `<td style="font-weight:${ri === ci ? 700 : 400};background:${ri === ci ? "#eff6ff" : "#fff"};">${v}</td>`).join("")}</tr>`).join("")}
                  </tbody>
                </table>
              </div>
            </div>
          </div>
        </div>
      `;
    }).join("")}
  `;
  models.forEach((m, idx) => renderRocChart(el.querySelector(`#roc-${idx}`), m.eval_metrics?.roc_curves));
  el.querySelectorAll(".toggle-m").forEach((b) => {
    b.onclick = async () => {
      await apiRequest(`/api/models/${b.dataset.mid}`, { method: "PATCH", body: { is_active: b.dataset.act === "1" } });
      renderModelsPage(el);
    };
  });
}

async function renderUsersAndAuditPage(el) {
  const [{ users }, { logs }] = await Promise.all([apiRequest("/api/admin/users"), apiRequest("/api/admin/audit-logs?limit=60")]);
  el.innerHTML = `
    <div class="card">
      <h3 class="card-title">Create User / Radiologist Account</h3>
      <div id="usr-msg"></div>
      <form id="usr-form" class="form-grid">
        <div><label>Full Name</label><input id="nu-name" required /></div>
        <div><label>Email</label><input id="nu-email" type="email" required /></div>
        <div><label>Role</label><select id="nu-role"><option value="radiologist">Radiologist</option><option value="healthcare_staff">Healthcare Staff</option><option value="administrator">Administrator</option></select></div>
        <div><label>License Number</label><input id="nu-lic" /></div>
        <div><label>Department</label><input id="nu-dept" value="Thoracic Radiology" /></div>
        <div><label>Temporary Password</label><input id="nu-pass" type="password" minlength="8" required /></div>
        <div style="display:flex;align-items:flex-end;"><button class="btn" type="submit">Create User</button></div>
      </form>
    </div>

    <div class="card">
      <h3 class="card-title">Registered Platform Users (${users.length})</h3>
      <div class="table-wrap">
        <table>
          <thead><tr><th>Name</th><th>Email</th><th>Role</th><th>License</th><th>Department</th><th>Status</th><th>Toggle</th></tr></thead>
          <tbody>
            ${users.map((u) => `
              <tr>
                <td><strong>${esc(u.full_name)}</strong></td>
                <td>${esc(u.email)}</td>
                <td>${esc(u.role_name)}</td>
                <td>${esc(u.license_number || "-")}</td>
                <td>${esc(u.department || "-")}</td>
                <td>${u.is_active ? '<span class="badge badge-green">Active</span>' : '<span class="badge badge-red">Disabled</span>'}</td>
                <td><button class="btn btn-sm btn-secondary tog-u" data-uid="${u.id}" data-act="${u.is_active ? 0 : 1}">${u.is_active ? "Disable" : "Enable"}</button></td>
              </tr>
            `).join("")}
          </tbody>
        </table>
      </div>
    </div>

    <div class="card">
      <h3 class="card-title">Security & Clinical Audit Logs (Latest 60)</h3>
      <div class="table-wrap">
        <table>
          <thead><tr><th>Timestamp</th><th>User</th><th>Role</th><th>Action</th><th>Resource</th><th>Status</th><th>IP</th></tr></thead>
          <tbody>
            ${logs.map((l) => `
              <tr>
                <td>${esc(l.created_at.slice(0, 19))}</td>
                <td>${esc(l.user_email || "anonymous")}</td>
                <td>${esc(l.role_name || "-")}</td>
                <td><code>${esc(l.action)}</code></td>
                <td>${esc(l.resource_type)} ${l.resource_id ? esc(l.resource_id.slice(0, 8)) : ""}</td>
                <td>${statusBadge(l.status)}</td>
                <td>${esc(l.ip_address)}</td>
              </tr>
            `).join("")}
          </tbody>
        </table>
      </div>
    </div>
  `;

  el.querySelector("#usr-form").onsubmit = async (e) => {
    e.preventDefault();
    try {
      await apiRequest("/api/admin/users", {
        method: "POST",
        body: {
          full_name: el.querySelector("#nu-name").value,
          email: el.querySelector("#nu-email").value,
          role_name: el.querySelector("#nu-role").value,
          license_number: el.querySelector("#nu-lic").value,
          department: el.querySelector("#nu-dept").value,
          password: el.querySelector("#nu-pass").value,
        },
      });
      renderUsersAndAuditPage(el);
    } catch (err) {
      el.querySelector("#usr-msg").innerHTML = `<div class="alert alert-error">${esc(err.message)}</div>`;
    }
  };
  el.querySelectorAll(".tog-u").forEach((b) => {
    b.onclick = async () => {
      await apiRequest(`/api/admin/users/${b.dataset.uid}`, { method: "PATCH", body: { is_active: b.dataset.act === "1" } });
      renderUsersAndAuditPage(el);
    };
  });
}

async function renderSettingsPage(el) {
  const { settings } = await apiRequest("/api/admin/settings");
  el.innerHTML = `
    <div class="card">
      <h3 class="card-title">Platform Governance & AI Threshold Settings</h3>
      <div id="set-msg"></div>
      <form id="set-form" class="form-grid">
        <div><label>Platform Name</label><input id="st-name" value="${esc(settings.platform_name)}" /></div>
        <div><label>Institution Label</label><input id="st-inst" value="${esc(settings.institution_label)}" /></div>
        <div><label>Default AI Model Key</label><input id="st-mkey" value="${esc(settings.default_model_key)}" /></div>
        <div><label>Uncertainty Confidence Threshold</label><input id="st-conf" type="number" step="0.05" min="0.1" max="0.95" value="${settings.confidence_uncertain_threshold}" /></div>
        <div><label>OOD Distance Threshold</label><input id="st-ood" type="number" step="0.1" min="1" max="10" value="${settings.ood_distance_threshold}" /></div>
        <div><label>Data Retention Policy (Days)</label><input id="st-ret" type="number" min="30" max="3650" value="${settings.data_retention_days}" /></div>
        <div style="grid-column: 1 / -1;"><button class="btn" type="submit">Save Settings</button></div>
      </form>
    </div>
  `;
  el.querySelector("#set-form").onsubmit = async (e) => {
    e.preventDefault();
    await apiRequest("/api/admin/settings", {
      method: "PUT",
      body: {
        platform_name: el.querySelector("#st-name").value,
        institution_label: el.querySelector("#st-inst").value,
        default_model_key: el.querySelector("#st-mkey").value,
        confidence_uncertain_threshold: Number(el.querySelector("#st-conf").value),
        ood_distance_threshold: Number(el.querySelector("#st-ood").value),
        data_retention_days: Number(el.querySelector("#st-ret").value),
      },
    });
    el.querySelector("#set-msg").innerHTML = `<div class="alert alert-success">Settings updated and logged in audit trail.</div>`;
  };
}

renderApp();
