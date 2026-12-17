import { fetchProtectedBlobUrl } from "./api.js";

export async function mountMedicalViewer(container, { imageId, predictionId = null, defaultMode = "overlay" }) {
  if (!container) return;
  container.innerHTML = `<div class="alert alert-info">Loading de-identified medical image securely...</div>`;

  try {
    const origUrl = await fetchProtectedBlobUrl(`/api/images/${imageId}/file`);
    let heatUrl = null;
    let overlayUrl = null;
    if (predictionId) {
      try {
        heatUrl = await fetchProtectedBlobUrl(`/api/explainability/${predictionId}/heatmap`);
        overlayUrl = await fetchProtectedBlobUrl(`/api/explainability/${predictionId}/overlay`);
      } catch {
        // Quality rejected or no explainability map
      }
    }

    let zoom = 1.0;
    let panX = 0;
    let panY = 0;
    let brightness = 100;
    let contrast = 100;
    let opacity = overlayUrl ? 0.65 : 0.0;
    let viewMode = overlayUrl ? defaultMode : "original";
    let dragging = false;
    let startX = 0;
    let startY = 0;

    container.innerHTML = `
      <div class="viewer-toolbar">
        <button class="btn btn-sm btn-secondary" id="vw-zoom-in">+ Zoom</button>
        <button class="btn btn-sm btn-secondary" id="vw-zoom-out">- Zoom</button>
        <button class="btn btn-sm btn-secondary" id="vw-reset">Reset</button>
        <label style="margin:0;display:inline-flex;align-items:center;gap:6px;">Mode
          <select id="vw-mode" style="width:auto;padding:4px 8px;">
            <option value="original">Original X-Ray</option>
            ${overlayUrl ? `<option value="overlay">Overlay (Original + Heatmap)</option>` : ""}
            ${heatUrl ? `<option value="heatmap">Attention Heatmap Only</option>` : ""}
          </select>
        </label>
        ${heatUrl ? `<label style="margin:0;display:inline-flex;align-items:center;gap:6px;">Heatmap Opacity <input id="vw-op" type="range" min="0" max="1" step="0.05" value="${opacity}" style="width:90px;"></label>` : ""}
        <label style="margin:0;display:inline-flex;align-items:center;gap:6px;">Contrast <input id="vw-con" type="range" min="60" max="180" value="100" style="width:85px;"></label>
        <label style="margin:0;display:inline-flex;align-items:center;gap:6px;">Brightness <input id="vw-bri" type="range" min="60" max="160" value="100" style="width:85px;"></label>
      </div>
      <div class="viewer-stage" id="vw-stage">
        <img id="vw-base" class="viewer-layer" src="${origUrl}" alt="Radiograph" />
        ${heatUrl ? `<img id="vw-heat" class="viewer-layer" src="${heatUrl}" alt="Attention Heatmap" />` : ""}
      </div>
      <div style="font-size:0.78rem;color:#475569;margin-top:6px;">
        Drag image to pan • Scroll or use buttons to zoom • Explainability heatmaps reflect model attention only, not proof of disease.
      </div>
    `;

    const stage = container.querySelector("#vw-stage");
    const baseImg = container.querySelector("#vw-base");
    const heatImg = container.querySelector("#vw-heat");
    const modeSel = container.querySelector("#vw-mode");
    modeSel.value = viewMode;

    const applyTransform = () => {
      const tf = `translate(${panX}px, ${panY}px) scale(${zoom})`;
      baseImg.style.transform = tf;
      baseImg.style.filter = `brightness(${brightness}%) contrast(${contrast}%)`;
      baseImg.style.opacity = viewMode === "heatmap" ? "0" : "1";
      if (heatImg) {
        heatImg.style.transform = tf;
        if (viewMode === "original") heatImg.style.opacity = "0";
        else if (viewMode === "heatmap") heatImg.style.opacity = "1";
        else heatImg.style.opacity = String(opacity);
      }
    };
    applyTransform();

    container.querySelector("#vw-zoom-in").onclick = () => { zoom = Math.min(4, zoom + 0.25); applyTransform(); };
    container.querySelector("#vw-zoom-out").onclick = () => { zoom = Math.max(0.5, zoom - 0.25); applyTransform(); };
    container.querySelector("#vw-reset").onclick = () => { zoom = 1; panX = 0; panY = 0; brightness = 100; contrast = 100; applyTransform(); };
    modeSel.onchange = (e) => { viewMode = e.target.value; applyTransform(); };
    const opEl = container.querySelector("#vw-op");
    if (opEl) opEl.oninput = (e) => { opacity = Number(e.target.value); applyTransform(); };
    container.querySelector("#vw-con").oninput = (e) => { contrast = Number(e.target.value); applyTransform(); };
    container.querySelector("#vw-bri").oninput = (e) => { brightness = Number(e.target.value); applyTransform(); };

    stage.onmousedown = (e) => { dragging = true; startX = e.clientX - panX; startY = e.clientY - panY; };
    window.addEventListener("mouseup", () => { dragging = false; });
    stage.onmousemove = (e) => {
      if (!dragging) return;
      panX = e.clientX - startX;
      panY = e.clientY - startY;
      applyTransform();
    };
    stage.onwheel = (e) => {
      e.preventDefault();
      zoom = Math.min(4, Math.max(0.5, zoom + (e.deltaY < 0 ? 0.15 : -0.15)));
      applyTransform();
    };
  } catch (err) {
    container.innerHTML = `<div class="alert alert-error">${err.message}</div>`;
  }
}
