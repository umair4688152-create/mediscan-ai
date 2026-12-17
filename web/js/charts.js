export function renderBarChart(container, items, { color = "#0f4c81", emptyText = "No data yet" } = {}) {
  if (!container) return;
  if (!items || !items.length) {
    container.innerHTML = `<div style="color:#64748b;font-size:0.85rem;padding:18px 0;">${emptyText}</div>`;
    return;
  }
  const maxVal = Math.max(...items.map((i) => i.value), 1);
  const w = 440;
  const h = 190;
  const padL = 34;
  const padB = 34;
  const plotW = w - padL - 16;
  const plotH = h - padB - 18;
  const barW = Math.max(14, Math.min(44, plotW / items.length - 10));
  const step = plotW / items.length;

  let bars = "";
  items.forEach((it, idx) => {
    const bh = (it.value / maxVal) * plotH;
    const x = padL + idx * step + (step - barW) / 2;
    const y = 14 + (plotH - bh);
    const rawLabel = String(it.label);
    const label = rawLabel.length > 16 ? rawLabel.slice(0, 15) + "…" : rawLabel;
    bars += `
      <rect x="${x.toFixed(1)}" y="${y.toFixed(1)}" width="${barW.toFixed(1)}" height="${bh.toFixed(1)}" rx="4" fill="${it.color || color}">
        <title>${it.label}: ${it.value}</title>
      </rect>
      <text x="${(x + barW / 2).toFixed(1)}" y="${(y - 4).toFixed(1)}" text-anchor="middle" font-size="10" fill="#334155" font-weight="600">${it.value}</text>
      <text x="${(x + barW / 2).toFixed(1)}" y="${h - 12}" text-anchor="middle" font-size="8.5" fill="#64748b">${label}</text>
    `;
  });

  container.innerHTML = `
    <svg viewBox="0 0 ${w} ${h}" style="width:100%;height:auto;display:block;">
      <line x1="${padL}" y1="${14 + plotH}" x2="${w - 10}" y2="${14 + plotH}" stroke="#cbd5e1" stroke-width="1"/>
      <line x1="${padL}" y1="14" x2="${padL}" y2="${14 + plotH}" stroke="#cbd5e1" stroke-width="1"/>
      ${bars}
    </svg>
  `;
}

export function renderRocChart(container, rocCurves) {
  if (!container || !rocCurves) return;
  const colors = ["#0f4c81", "#0284c7", "#059669"];
  const w = 420;
  const h = 250;
  const pad = 38;
  const pw = w - pad - 20;
  const ph = h - pad - 18;

  let paths = "";
  let legend = "";
  Object.entries(rocCurves).forEach(([cls, data], idx) => {
    const col = colors[idx % colors.length];
    const pts = (data.points || [])
      .map((p) => `${(pad + p.fpr * pw).toFixed(1)},${(12 + (1 - p.tpr) * ph).toFixed(1)}`)
      .join(" ");
    paths += `<polyline fill="none" stroke="${col}" stroke-width="2.2" points="${pts}" />`;
    legend += `<span style="display:inline-flex;align-items:center;gap:5px;margin-right:12px;font-size:0.78rem;"><span style="width:10px;height:10px;background:${col};display:inline-block;border-radius:2px;"></span>${cls} (AUROC ${data.auroc})</span>`;
  });

  container.innerHTML = `
    <svg viewBox="0 0 ${w} ${h}" style="width:100%;max-width:440px;height:auto;display:block;">
      <rect x="${pad}" y="12" width="${pw}" height="${ph}" fill="#f8fafc" stroke="#cbd5e1"/>
      <line x1="${pad}" y1="${12 + ph}" x2="${pad + pw}" y2="12" stroke="#94a3b8" stroke-dasharray="4 4"/>
      ${paths}
      <text x="${pad + pw / 2}" y="${h - 6}" text-anchor="middle" font-size="10" fill="#475569">False Positive Rate</text>
      <text x="12" y="${12 + ph / 2}" text-anchor="middle" font-size="10" fill="#475569" transform="rotate(-90 12 ${12 + ph / 2})">True Positive Rate</text>
    </svg>
    <div style="margin-top:6px;">${legend}</div>
  `;
}
