import { apiRequest } from "./api.js";

export function mountAssistantWidget(rootEl, getContextFn) {
  const fab = document.createElement("button");
  fab.className = "assistant-fab";
  fab.textContent = "AI Info Assistant";

  const drawer = document.createElement("div");
  drawer.className = "assistant-drawer";
  drawer.style.display = "none";
  drawer.innerHTML = `
    <div style="background:#0f4c81;color:#fff;padding:12px 14px;display:flex;justify-content:space-between;align-items:center;">
      <div>
        <div style="font-weight:700;font-size:0.92rem;">Healthcare AI Info Assistant</div>
        <div style="font-size:0.72rem;color:#bfdbfe;">Model & Explainability Guide (No Diagnosis/Treatment)</div>
      </div>
      <button id="asst-close" style="background:transparent;border:0;color:#fff;font-size:1.1rem;cursor:pointer;">&times;</button>
    </div>
    <div class="assistant-body" id="asst-messages">
      <div class="msg-bubble msg-ai">Ask about what the AI model does, what confidence scores mean, how Grad-CAM works, or known model limitations.</div>
    </div>
    <form id="asst-form" style="padding:10px;border-top:1px solid #e2e8f0;display:flex;gap:8px;">
      <input id="asst-input" placeholder="e.g. What does Grad-CAM show?" required />
      <button class="btn btn-sm" type="submit">Ask</button>
    </form>
  `;

  rootEl.appendChild(fab);
  rootEl.appendChild(drawer);

  fab.onclick = () => { drawer.style.display = drawer.style.display === "none" ? "flex" : "none"; };
  drawer.querySelector("#asst-close").onclick = () => { drawer.style.display = "none"; };

  const msgs = drawer.querySelector("#asst-messages");
  const form = drawer.querySelector("#asst-form");
  const input = drawer.querySelector("#asst-input");

  form.onsubmit = async (e) => {
    e.preventDefault();
    const q = input.value.trim();
    if (!q) return;
    input.value = "";
    msgs.innerHTML += `<div class="msg-bubble msg-user">${q.replace(/</g, "&lt;")}</div>`;
    msgs.scrollTop = msgs.scrollHeight;
    try {
      const ctx = getContextFn ? getContextFn() : {};
      const res = await apiRequest("/api/assistant/ask", {
        method: "POST",
        body: { question: q, model_key: ctx.modelKey || "mediscan-cxr-gapcnn", prediction_id: ctx.predictionId || null },
      });
      msgs.innerHTML += `<div class="msg-bubble msg-ai">${res.answer.replace(/</g, "&lt;")}</div>`;
    } catch (err) {
      msgs.innerHTML += `<div class="msg-bubble msg-ai">Error: ${err.message}</div>`;
    }
    msgs.scrollTop = msgs.scrollHeight;
  };
}
