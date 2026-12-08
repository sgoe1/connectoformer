// Section 5: Interactive Benchmarks, Whole-Brain Spatial Gain Map, and 20k Held-Out UMAP
// with live spinning 3D neuron morphology previews.

import {
  createViewport, buildLineSegments, fitCamera, hideLoading,
} from './three-helpers.js';

// ---------- Tab 1: Interactive Benchmark Explorer ----------
function renderBenchmarkChart(container, rows, regime) {
  const hasOverlap = regime !== 'group_transfer';
  const W = 860, H = 340;
  const pad = { l: 64, r: 24, t: 38, b: 62 };
  const pw = W - pad.l - pad.r;
  const ph = H - pad.t - pad.b;
  const minY = 0.45, maxY = 0.96;
  const sy = y => pad.t + ph - ((y - minY) / (maxY - minY)) * ph;

  const n = rows.length;
  const grpW = pw / n;
  const series = hasOverlap
    ? [
        { key: 'overlap', label: 'Arbor overlap', color: '#ea580c' },
        { key: 'mlp', label: 'Matched 79-D MLP', color: '#93c5fd' },
        { key: 'cf', label: 'Connectoformer', color: '#2563eb' },
      ]
    : [
        { key: 'mlp', label: 'Matched 79-D MLP', color: '#93c5fd' },
        { key: 'cf', label: 'Connectoformer', color: '#2563eb' },
      ];
  const barW = Math.min(36, (grpW * 0.72) / series.length);

  let svg = `<svg viewBox="0 0 ${W} ${H}">`;
  // Legend
  series.forEach((s, k) => {
    const lx = pad.l + k * 195;
    svg += `<rect x="${lx}" y="8" width="14" height="14" rx="3" fill="${s.color}"/>`;
    svg += `<text x="${lx + 20}" y="20" font-size="13" font-weight="600" fill="#1e293b">${s.label}</text>`;
  });

  // Grid & y-axis
  for (const yt of [0.5, 0.6, 0.7, 0.8, 0.9]) {
    const y = sy(yt);
    const isChance = yt === 0.5;
    svg += `<line x1="${pad.l}" y1="${y.toFixed(1)}" x2="${W - pad.r}" y2="${y.toFixed(1)}" stroke="${isChance ? '#64748b' : '#e2e8f0'}" stroke-width="${isChance ? 1.4 : 1}" ${isChance ? 'stroke-dasharray="5,4"' : ''}/>`;
    svg += `<text x="${pad.l - 10}" y="${(y + 4).toFixed(1)}" text-anchor="end" font-size="12" fill="#64748b">${yt.toFixed(1)}</text>`;
  }
  svg += `<text x="${pad.l + 4}" y="${(sy(0.5) - 5).toFixed(1)}" font-size="11" fill="#64748b">chance</text>`;
  svg += `<line x1="${pad.l}" y1="${pad.t + ph}" x2="${W - pad.r}" y2="${pad.t + ph}" stroke="#94a3b8" stroke-width="1.3"/>`;
  svg += `<line x1="${pad.l}" y1="${pad.t}" x2="${pad.l}" y2="${pad.t + ph}" stroke="#94a3b8" stroke-width="1.3"/>`;
  svg += `<text x="18" y="${pad.t + ph / 2}" text-anchor="middle" font-size="13" font-weight="600" fill="#334155" transform="rotate(-90 18 ${pad.t + ph / 2})">AUROC</text>`;

  rows.forEach((row, i) => {
    const cx = pad.l + grpW * (i + 0.5);
    const startX = cx - (series.length * barW) / 2;
    series.forEach((s, k) => {
      const [val, err] = row[s.key];
      const bx = startX + k * barW + 2;
      const bw = barW - 4;
      const by = sy(val);
      const bh = Math.max(0, sy(minY) - by);
      svg += `<rect x="${bx.toFixed(1)}" y="${by.toFixed(1)}" width="${bw.toFixed(1)}" height="${bh.toFixed(1)}" rx="3" fill="${s.color}"><title>${row.split} · ${s.label}: ${val.toFixed(3)}${err ? ' ± ' + err.toFixed(3) : ''}${row.note ? ' (' + row.note + ')' : ''}</title></rect>`;
      if (err > 0) {
        const yTop = sy(Math.min(maxY, val + err));
        const yBot = sy(Math.max(minY, val - err));
        const ex = bx + bw / 2;
        svg += `<line x1="${ex.toFixed(1)}" y1="${yTop.toFixed(1)}" x2="${ex.toFixed(1)}" y2="${yBot.toFixed(1)}" stroke="#0f172a" stroke-width="1.6"/>`;
        svg += `<line x1="${(ex - 4).toFixed(1)}" y1="${yTop.toFixed(1)}" x2="${(ex + 4).toFixed(1)}" y2="${yTop.toFixed(1)}" stroke="#0f172a" stroke-width="1.4"/>`;
        svg += `<line x1="${(ex - 4).toFixed(1)}" y1="${yBot.toFixed(1)}" x2="${(ex + 4).toFixed(1)}" y2="${yBot.toFixed(1)}" stroke="#0f172a" stroke-width="1.4"/>`;
      }
      const labelY = sy(Math.min(maxY - 0.015, val + err)) - 6;
      svg += `<text x="${(bx + bw / 2).toFixed(1)}" y="${labelY.toFixed(1)}" text-anchor="middle" font-size="11.5" font-weight="700" fill="#0f172a">${val.toFixed(2).replace(/^0/, '')}</text>`;
    });

    // Multi-line x label
    const words = row.split.split(' ');
    const mid = Math.ceil(words.length / 2);
    const l1 = words.slice(0, mid).join(' ');
    const l2 = words.slice(mid).join(' ');
    svg += `<text x="${cx.toFixed(1)}" y="${pad.t + ph + 20}" text-anchor="middle" font-size="12" font-weight="600" fill="#1e293b">${l1}</text>`;
    if (l2) {
      svg += `<text x="${cx.toFixed(1)}" y="${pad.t + ph + 35}" text-anchor="middle" font-size="11.5" fill="#475569">${l2}</text>`;
    }
    svg += `<text x="${cx.toFixed(1)}" y="${pad.t + ph + 50}" text-anchor="middle" font-size="10" fill="#94a3b8">${row.metric}</text>`;
  });
  svg += `</svg>`;
  container.innerHTML = svg;
}

// ---------- Tab 1b: Screening Recall@K Curve ----------
function renderRecallAtKChart(container, recallData, noteEl) {
  const sub = recallData['Overlap ≥ 0.05'] || Object.values(recallData)[0];
  const W = 860, H = 340;
  const pad = { l: 64, r: 28, t: 38, b: 54 };
  const pw = W - pad.l - pad.r;
  const ph = H - pad.t - pad.b;

  const minLog = Math.log10(0.2), maxLog = Math.log10(100);
  const sx = pct => pad.l + ((Math.log10(pct) - minLog) / (maxLog - minLog)) * pw;
  const sy = rec => pad.t + ph - rec * ph;

  const series = [
    { key: 'Connectoformer + learned overlap', label: 'Connectoformer (+ overlap)', color: '#2563eb', lw: 2.8, dash: '' },
    { key: 'Connectoformer', label: 'Connectoformer (morph)', color: '#60a5fa', lw: 2.2, dash: '6,3' },
    { key: 'Arbor overlap', label: 'Arbor overlap', color: '#ea580c', lw: 2.2, dash: '' },
    { key: 'Degree', label: 'Oracle degree*', color: '#7c3aed', lw: 1.9, dash: '4,3' },
    { key: 'Soma distance', label: 'Soma distance', color: '#94a3b8', lw: 1.8, dash: '2,3' },
  ].filter(s => sub.methods[s.key]);

  let svg = `<svg viewBox="0 0 ${W} ${H}" aria-label="Screening Recall at top K percent">`;
  // Legend row
  let lx = pad.l;
  series.forEach(s => {
    svg += `<line x1="${lx}" y1="15" x2="${lx + 20}" y2="15" stroke="${s.color}" stroke-width="${s.lw}" ${s.dash ? `stroke-dasharray="${s.dash}"` : ''}/>`;
    svg += `<text x="${lx + 26}" y="19" font-size="12" font-weight="600" fill="#1e293b">${s.label}</text>`;
    lx += s.label.length * 6.8 + 44;
  });

  // Grid & axes
  for (const yt of [0, 0.2, 0.4, 0.6, 0.8, 1.0]) {
    const y = sy(yt).toFixed(1);
    svg += `<line x1="${pad.l}" y1="${y}" x2="${W - pad.r}" y2="${y}" stroke="#e2e8f0" stroke-width="1"/>`;
    svg += `<text x="${pad.l - 10}" y="${+y + 4}" text-anchor="end" font-size="12" fill="#64748b">${Math.round(yt * 100)}%</text>`;
  }
  const xTicks = [0.2, 0.5, 1, 2, 5, 10, 25, 50, 100];
  xTicks.forEach(xt => {
    const x = sx(xt).toFixed(1);
    svg += `<line x1="${x}" y1="${pad.t}" x2="${x}" y2="${pad.t + ph}" stroke="#f1f5f9" stroke-width="1"/>`;
    svg += `<text x="${x}" y="${pad.t + ph + 18}" text-anchor="middle" font-size="12" fill="#64748b">${xt}%</text>`;
  });
  // Random diagonal baseline
  const diagPts = xTicks.map(p => `${sx(p).toFixed(1)},${sy(p / 100).toFixed(1)}`).join(' ');
  svg += `<polyline fill="none" stroke="#cbd5e1" stroke-width="1.3" stroke-dasharray="4,4" points="${diagPts}"/>`;

  svg += `<line x1="${pad.l}" y1="${pad.t + ph}" x2="${W - pad.r}" y2="${pad.t + ph}" stroke="#94a3b8" stroke-width="1.3"/>`;
  svg += `<line x1="${pad.l}" y1="${pad.t}" x2="${pad.l}" y2="${pad.t + ph}" stroke="#94a3b8" stroke-width="1.3"/>`;
  svg += `<text x="${pad.l + pw / 2}" y="${H - 8}" text-anchor="middle" font-size="12.5" font-weight="600" fill="#334155">Top-K% of overlapping candidate pairs screened (Overlap ≥ 0.05, log scale)</text>`;
  svg += `<text x="18" y="${pad.t + ph / 2}" text-anchor="middle" font-size="12.5" font-weight="600" fill="#334155" transform="rotate(-90 18 ${pad.t + ph / 2})">True edges recovered (Recall)</text>`;

  // Hover guide
  svg += `<line id="rk-guide" x1="0" y1="${pad.t}" x2="0" y2="${pad.t + ph}" stroke="#2563eb" stroke-width="1.2" stroke-dasharray="3,3" opacity="0"/>`;

  // Lines & dots
  series.slice().reverse().forEach(s => {
    const pts = sub.methods[s.key];
    const poly = pts.map(p => `${sx(p.pct).toFixed(1)},${sy(p.recall).toFixed(1)}`).join(' ');
    svg += `<polyline fill="none" stroke="${s.color}" stroke-width="${s.lw}" ${s.dash ? `stroke-dasharray="${s.dash}"` : ''} points="${poly}"/>`;
    pts.forEach(p => {
      svg += `<circle cx="${sx(p.pct).toFixed(1)}" cy="${sy(p.recall).toFixed(1)}" r="${s.key.startsWith('Connectoformer +') ? 3.5 : 2.5}" fill="${s.color}"/>`;
    });
  });

  // Direct callout at Top 10%
  const cfPts = sub.methods['Connectoformer + learned overlap'];
  const ovPts = sub.methods['Arbor overlap'];
  const cf10 = cfPts.find(p => Math.abs(p.pct - 10) < 0.01);
  const ov10 = ovPts.find(p => Math.abs(p.pct - 10) < 0.01);
  if (cf10 && ov10) {
    const x10 = sx(10);
    svg += `<line x1="${x10.toFixed(1)}" y1="${sy(cf10.recall).toFixed(1)}" x2="${x10.toFixed(1)}" y2="${sy(ov10.recall).toFixed(1)}" stroke="#2563eb" stroke-width="1.6" stroke-dasharray="3,2"/>`;
    svg += `<text x="${(x10 - 8).toFixed(1)}" y="${(sy(cf10.recall) - 10).toFixed(1)}" text-anchor="end" font-size="12" font-weight="700" fill="#1d4ed8">Top 10% → ${Math.round(cf10.recall * 100)}% of true edges (vs ${Math.round(ov10.recall * 100)}% overlap)</text>`;
  }

  // Interactive hover strips per cutoff
  const cutoffs = cfPts.map(p => p.pct);
  cutoffs.forEach((pct, i) => {
    const x0 = i === 0 ? pad.l : (sx(cutoffs[i - 1]) + sx(pct)) / 2;
    const x1 = i === cutoffs.length - 1 ? W - pad.r : (sx(pct) + sx(cutoffs[i + 1])) / 2;
    const rw = Math.max(1, x1 - x0);
    svg += `<rect class="rk-hit" data-idx="${i}" x="${x0.toFixed(1)}" y="${pad.t}" width="${rw.toFixed(1)}" height="${ph}" fill="transparent" style="cursor:crosshair;"/>`;
  });
  svg += `</svg>`;
  container.innerHTML = svg;

  const guide = container.querySelector('#rk-guide');
  const defaultTxt = `Among overlapping pairs (overlap ≥ 0.05; base rate ${(sub.base_rate * 100).toFixed(1)}%), screening the top 10% ranked by Connectoformer (+ overlap) recovers ${cf10 ? Math.round(cf10.recall * 100) : 64}% of all true synaptic connections vs. ${ov10 ? Math.round(ov10.recall * 100) : 33}% for arbor overlap. Hover any cutoff to inspect.`;
  if (noteEl) noteEl.textContent = defaultTxt;

  container.querySelectorAll('.rk-hit').forEach(r => {
    r.addEventListener('mouseenter', () => {
      const idx = Number(r.dataset.idx);
      const pct = cutoffs[idx];
      const gx = sx(pct).toFixed(1);
      guide.setAttribute('x1', gx);
      guide.setAttribute('x2', gx);
      guide.setAttribute('opacity', '0.85');
      const cfR = cfPts[idx], ovR = ovPts[idx];
      const cfM = sub.methods['Connectoformer']?.[idx];
      if (noteEl && cfR && ovR) {
        noteEl.innerHTML = `<strong>Top ${pct}% screened</strong> (${cfR.pairs.toLocaleString()} pairs): <strong style="color:#1d4ed8;">CF + overlap recovers ${(cfR.recall * 100).toFixed(1)}%</strong> (${cfR.lift.toFixed(1)}× lift, ${(cfR.precision * 100).toFixed(1)}% precision)${cfM ? ` · CF morph-only: <strong>${(cfM.recall * 100).toFixed(1)}%</strong>` : ''} · Arbor overlap: <strong>${(ovR.recall * 100).toFixed(1)}%</strong> (${ovR.lift.toFixed(1)}× lift).`;
      }
    });
  });
  container.addEventListener('mouseleave', () => {
    guide.setAttribute('opacity', '0');
    if (noteEl) noteEl.textContent = defaultTxt;
  });
}

// ---------- Tab 2: Interactive 2D Spatial Regime Hexbin Explorer ----------
function ylorrd(t) {
  // Smooth 6-stop ColorBrewer YlOrRd palette matching matplotlib's YlOrRd
  const stops = [
    [255, 255, 204],
    [255, 237, 160],
    [254, 178, 76],
    [253, 141, 60],
    [227, 26, 28],
    [128, 0, 38],
  ];
  const u = Math.max(0, Math.min(1, t)) * (stops.length - 1);
  const i = Math.min(stops.length - 2, Math.floor(u));
  const f = u - i;
  const r = Math.round(stops[i][0] + (stops[i + 1][0] - stops[i][0]) * f);
  const g = Math.round(stops[i][1] + (stops[i + 1][1] - stops[i][1]) * f);
  const b = Math.round(stops[i][2] + (stops[i + 1][2] - stops[i][2]) * f);
  return `rgb(${r},${g},${b})`;
}

function fmtPct(v) {
  if (v === null || v === undefined) return '—';
  const p = v * 100;
  return p < 2 ? `${p.toFixed(2)}%` : `${p.toFixed(1)}%`;
}

function initRegimeMap(hexMap) {
  const cObs = document.getElementById('regime-canvas-obs');
  const cMod = document.getElementById('regime-canvas-model');
  const infoEl = document.getElementById('regime-hover-info');
  const rightCard = document.getElementById('regime-right-card');
  const rightTitle = document.getElementById('regime-right-title');
  const scaleObsEl = document.getElementById('regime-scale-obs');
  const scaleModEl = document.getElementById('regime-scale-model');
  const modelBtns = document.querySelectorAll('[data-regime-model]');

  const modelMeta = {
    cf:       { label: 'Connectoformer (+ overlap)', accent: true,  desc: 'Recovers FlyWire’s 2-D upper-right diagonal frontier across both close/high-overlap and far/moderate-overlap regimes.' },
    cf_morph: { label: 'Connectoformer (morph only)', accent: true, desc: 'Pure morphology (no explicit overlap input) still captures the diagonal specificity gradient across distance and overlap.' },
    overlap:  { label: 'Arbor overlap', accent: false, desc: 'Captures only a horizontal 1-D slice — constant across soma distance at fixed overlap.' },
    dist:     { label: 'Soma distance', accent: false, desc: 'Captures only a narrow vertical stripe near 0 µm, missing nearly all distant partners.' },
    degree:   { label: 'Oracle degree*', accent: false, desc: 'Uses ground-truth connectome degree (oracle); tilts toward high-degree hubs at longer range but misses local geometry.' },
  };

  let activeModel = 'cf';
  let hoveredIdx = -1;

  // Logical square drawing box so every hexagon is mathematically regular!
  const W = 380, H = 372;
  const pad = { l: 48, r: 42, t: 10, b: 40 };
  const side = Math.min(W - pad.l - pad.r, H - pad.t - pad.b); // exact square plot area!
  const plotX = pad.l, plotY = pad.t;
  const hexes = hexMap.hexes;
  const rx = side / (hexMap.gridsize * 2);
  const ry = rx * (2 / Math.sqrt(3));

  const toPx = (d, o) => [
    plotX + (d / hexMap.xmax) * side,
    plotY + side - (o / hexMap.ymax) * side,
  ];

  // Precompute canvas pixel centers for fast hover hit-testing
  const centers = hexes.map(h => toPx(h.d, h.o));

  function drawSingle(canvas, field, isAccent) {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    if (canvas.width !== Math.round(W * dpr) || canvas.height !== Math.round(H * dpr)) {
      canvas.width = Math.round(W * dpr);
      canvas.height = Math.round(H * dpr);
    }
    const ctx = canvas.getContext('2d');
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, W, H);

    const [lo, hi] = hexMap.bounds[field];
    const span = Math.max(hi - lo, 1e-6);

    // Clip to square plot box
    ctx.save();
    ctx.beginPath();
    ctx.rect(plotX, plotY, side, side);
    ctx.clip();
    ctx.fillStyle = '#ffffff';
    ctx.fillRect(plotX, plotY, side, side);

    // Draw pointy-top hexagons
    for (let i = 0; i < hexes.length; i++) {
      const [cx, cy] = centers[i];
      const t = (hexes[i][field] - lo) / span;
      ctx.beginPath();
      for (let k = 0; k < 6; k++) {
        const ang = (Math.PI / 3) * k - Math.PI / 6;
        const vx = cx + (rx * 1.03) * Math.cos(ang);
        const vy = cy + (ry * 1.03) * Math.sin(ang);
        if (k === 0) ctx.moveTo(vx, vy); else ctx.lineTo(vx, vy);
      }
      ctx.closePath();
      ctx.fillStyle = ylorrd(t);
      ctx.fill();
      ctx.strokeStyle = 'rgba(255,255,255,0.65)';
      ctx.lineWidth = 0.6;
      ctx.stroke();
    }

    // Highlight synchronized hovered hex
    if (hoveredIdx >= 0) {
      const [cx, cy] = centers[hoveredIdx];
      ctx.beginPath();
      for (let k = 0; k < 6; k++) {
        const ang = (Math.PI / 3) * k - Math.PI / 6;
        const vx = cx + (rx * 1.12) * Math.cos(ang);
        const vy = cy + (ry * 1.12) * Math.sin(ang);
        if (k === 0) ctx.moveTo(vx, vy); else ctx.lineTo(vx, vy);
      }
      ctx.closePath();
      ctx.strokeStyle = '#0f172a';
      ctx.lineWidth = 2.4;
      ctx.stroke();
    }
    ctx.restore();

    // Axes spines
    ctx.strokeStyle = isAccent ? '#2563eb' : '#334155';
    ctx.lineWidth = isAccent ? 2.0 : 1.3;
    ctx.beginPath();
    ctx.moveTo(plotX, plotY);
    ctx.lineTo(plotX, plotY + side);
    ctx.lineTo(plotX + side, plotY + side);
    ctx.stroke();

    // Ticks & axis labels
    ctx.fillStyle = '#475569';
    ctx.font = '11px Inter, sans-serif';
    ctx.textAlign = 'center';
    [0, 50, 100].forEach(d => {
      const x = plotX + (d / hexMap.xmax) * side;
      ctx.fillText(String(d), x, plotY + side + 15);
    });
    ctx.font = '600 11.5px Inter, sans-serif';
    ctx.fillStyle = '#1e293b';
    ctx.fillText('Soma dist. (µm)', plotX + side / 2, plotY + side + 33);

    ctx.font = '11px Inter, sans-serif';
    ctx.fillStyle = '#475569';
    ctx.textAlign = 'right';
    [0, 0.25, 0.5].forEach(o => {
      const y = plotY + side - (o / hexMap.ymax) * side;
      ctx.fillText(o === 0 ? '0' : String(o), plotX - 7, y + 4);
    });
    ctx.save();
    ctx.translate(13, plotY + side / 2);
    ctx.rotate(-Math.PI / 2);
    ctx.textAlign = 'center';
    ctx.font = '600 11.5px Inter, sans-serif';
    ctx.fillStyle = '#1e293b';
    ctx.fillText('Arbor overlap', 0, 0);
    ctx.restore();

    // Compact vertical colorbar
    const cbX = plotX + side + 9, cbW = 10;
    const grad = ctx.createLinearGradient(0, plotY + side, 0, plotY);
    [0, 0.2, 0.4, 0.6, 0.8, 1.0].forEach(s => grad.addColorStop(s, ylorrd(s)));
    ctx.fillStyle = grad;
    ctx.fillRect(cbX, plotY, cbW, side);
    ctx.strokeStyle = '#94a3b8';
    ctx.lineWidth = 0.8;
    ctx.strokeRect(cbX, plotY, cbW, side);
    ctx.fillStyle = '#475569';
    ctx.font = '10px JetBrains Mono, monospace';
    ctx.textAlign = 'left';
    const fmtTick = v => (hi < 0.02 ? `${(v * 100).toFixed(1)}%` : `${Math.round(v * 100)}%`);
    ctx.fillText(fmtTick(hi), cbX + cbW + 4, plotY + 8);
    ctx.fillText(fmtTick(lo), cbX + cbW + 4, plotY + side);
  }

  function updateInfo() {
    const m = modelMeta[activeModel];
    if (hoveredIdx < 0) {
      infoEl.innerHTML = `
        <div style="font-weight:700;margin-bottom:0.35rem;">Hover any (distance, overlap) hexagon</div>
        <p style="margin:0 0 0.7rem;font-size:0.85rem;color:#475569;">${m.desc}</p>
        <div class="stat-grid">
          <div class="stat-box"><div class="k">Held-out pairs</div><div class="v">813,270</div></div>
          <div class="stat-box"><div class="k">Min pairs / hex</div><div class="v">≥ 20</div></div>
        </div>
        <p style="margin:0.65rem 0 0;font-size:0.78rem;color:#64748b;">*Oracle degree uses true held-out FlyWire out/in degree (unavailable at test time).</p>
      `;
      return;
    }
    const h = hexes[hoveredIdx];
    infoEl.innerHTML = `
      <div style="font-weight:700;margin-bottom:0.2rem;">Soma dist ~${h.d.toFixed(0)} µm · Overlap ~${h.o.toFixed(2)}</div>
      <div style="font-size:0.78rem;color:#64748b;margin-bottom:0.65rem;">${h.n.toLocaleString()} held-out pairs (${h.pos} connected)</div>
      <div class="stat-grid">
        <div class="stat-box"><div class="k">Observed rate</div><div class="v" style="color:#b91c1c;">${fmtPct(h.obs)}</div></div>
        <div class="stat-box"><div class="k">CF (+ overlap)</div><div class="v" style="color:#1d4ed8;">${fmtPct(h.cf)}</div></div>
        <div class="stat-box"><div class="k">Arbor overlap</div><div class="v">${fmtPct(h.overlap)}</div></div>
        <div class="stat-box"><div class="k">Soma distance</div><div class="v">${fmtPct(h.dist)}</div></div>
        <div class="stat-box"><div class="k">Oracle degree*</div><div class="v">${fmtPct(h.degree)}</div></div>
        <div class="stat-box"><div class="k">Local CF AUROC</div><div class="v" style="color:#0f766e;">${h.auroc !== null ? h.auroc.toFixed(2) : '—'}</div></div>
      </div>
    `;
  }

  function redrawAll() {
    const m = modelMeta[activeModel];
    rightTitle.textContent = m.label;
    rightTitle.style.color = m.accent ? '#1d4ed8' : '#0f172a';
    rightCard.classList.toggle('regime-canvas-accent', m.accent);
    const [oLo, oHi] = hexMap.bounds.obs;
    const [mLo, mHi] = hexMap.bounds[activeModel];
    scaleObsEl.textContent = `${fmtPct(oLo)} – ${fmtPct(oHi)}`;
    scaleModEl.textContent = `${fmtPct(mLo)} – ${fmtPct(mHi)}`;
    drawSingle(cObs, 'obs', false);
    drawSingle(cMod, activeModel, m.accent);
    updateInfo();
  }

  function bindHover(canvas) {
    canvas.addEventListener('mousemove', e => {
      const rect = canvas.getBoundingClientRect();
      const mx = ((e.clientX - rect.left) / rect.width) * W;
      const my = ((e.clientY - rect.top) / rect.height) * H;
      let best = -1, bestD = ry * 1.15;
      for (let i = 0; i < centers.length; i++) {
        const d = Math.hypot(mx - centers[i][0], my - centers[i][1]);
        if (d < bestD) { bestD = d; best = i; }
      }
      if (best !== hoveredIdx) {
        hoveredIdx = best;
        redrawAll();
      }
    });
    canvas.addEventListener('mouseleave', () => {
      if (hoveredIdx !== -1) {
        hoveredIdx = -1;
        redrawAll();
      }
    });
  }
  bindHover(cObs);
  bindHover(cMod);

  modelBtns.forEach(btn => {
    btn.addEventListener('click', () => {
      activeModel = btn.dataset.regimeModel;
      modelBtns.forEach(b => b.classList.toggle('active', b === btn));
      redrawAll();
    });
  });

  redrawAll();
}

// ---------- Tab 2: Whole-Brain Spatial Gain Map ----------
function deltaToColor(d) {
  if (d === null) return '#cbd5e1';
  const clamped = Math.max(-0.10, Math.min(0.10, d)) / 0.10; // [-1, 1]
  if (clamped >= 0) {
    // cream (#f8f5ef) -> rich teal (#0f766e)
    const r = Math.round(248 + (15 - 248) * clamped);
    const g = Math.round(245 + (118 - 245) * clamped);
    const b = Math.round(239 + (110 - 239) * clamped);
    return `rgb(${r},${g},${b})`;
  }
  const t = -clamped;
  // cream -> terracotta (#c2410c)
  const r = Math.round(248 + (194 - 248) * t);
  const g = Math.round(245 + (65 - 245) * t);
  const b = Math.round(239 + (12 - 239) * t);
  return `rgb(${r},${g},${b})`;
}

function initSpatialMap(spatial) {
  const canvas = document.getElementById('spatial-canvas');
  const ctx = canvas.getContext('2d');
  const roleBtns = document.querySelectorAll('[data-spatial-role]');
  const infoEl = document.getElementById('spatial-hover-info');

  let role = 'source';
  let hovered = null;

  const allCells = [...spatial.source, ...spatial.target];
  const minU = Math.min(...allCells.map(c => c.u));
  const maxU = Math.max(...allCells.map(c => c.u));
  const minV = Math.min(...allCells.map(c => c.v));
  const maxV = Math.max(...allCells.map(c => c.v));
  const cols = maxU - minU + 1;
  const rows = maxV - minV + 1;

  const cellSize = 18;
  const pad = 16;
  canvas.width = cols * cellSize + pad * 2;
  canvas.height = rows * cellSize + pad * 2;

  function draw() {
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    const cells = spatial[role];
    cells.forEach(c => {
      const x = pad + (c.u - minU) * cellSize;
      const y = pad + (c.v - minV) * cellSize;
      ctx.fillStyle = deltaToColor(c.delta);
      ctx.fillRect(x + 1, y + 1, cellSize - 2, cellSize - 2);
      if (hovered && hovered.u === c.u && hovered.v === c.v) {
        ctx.strokeStyle = '#0f172a';
        ctx.lineWidth = 2;
        ctx.strokeRect(x + 1, y + 1, cellSize - 2, cellSize - 2);
      }
    });
  }

  function updateInfo(c) {
    if (!c) {
      const sup = spatial[role].filter(x => x.sup && x.delta !== null);
      const posFrac = (100 * sup.filter(x => x.delta > 0).length / Math.max(sup.length, 1)).toFixed(0);
      const meanDelta = (sup.reduce((s, x) => s + x.delta, 0) / Math.max(sup.length, 1)).toFixed(3);
      infoEl.innerHTML = `
        <div style="font-weight:700;margin-bottom:0.35rem;">Hover any 25 × 25 µm brain bin</div>
        <p style="margin:0 0 0.7rem;font-size:0.86rem;color:#475569;">
          Comparing Connectoformer vs. matched 79-D MLP (morphology only) on identical held-out pairs grouped by ${role === 'source' ? 'outgoing (presynaptic)' : 'incoming (postsynaptic)'} soma location.
        </p>
        <div class="stat-grid">
          <div class="stat-box"><div class="k">Bins favoring CF</div><div class="v">${posFrac}%</div></div>
          <div class="stat-box"><div class="k">Mean ΔAUROC</div><div class="v">+${meanDelta}</div></div>
        </div>
      `;
      return;
    }
    infoEl.innerHTML = `
      <div style="font-weight:700;margin-bottom:0.35rem;">Brain Bin (${c.u}, ${c.v}) · ${c.n} somas</div>
      ${c.sup && c.delta !== null ? `
        <div class="stat-grid">
          <div class="stat-box"><div class="k">ΔAUROC (CF − MLP)</div><div class="v" style="color:${c.delta >= 0 ? '#0f766e' : '#c2410c'};">${c.delta >= 0 ? '+' : ''}${c.delta.toFixed(3)}</div></div>
          <div class="stat-box"><div class="k">Connectoformer</div><div class="v">${c.cf.toFixed(3)}</div></div>
          <div class="stat-box"><div class="k">Matched MLP</div><div class="v">${c.mlp.toFixed(3)}</div></div>
          <div class="stat-box"><div class="k">Support</div><div class="v">Complete</div></div>
        </div>
      ` : `<p style="margin:0;font-size:0.86rem;color:#64748b;">Gray bin: insufficient support (&lt; 30 unique pairs in at least one fold), not zero gain.</p>`}
    `;
  }

  canvas.addEventListener('mousemove', e => {
    const rect = canvas.getBoundingClientRect();
    const mx = ((e.clientX - rect.left) / rect.width) * canvas.width;
    const my = ((e.clientY - rect.top) / rect.height) * canvas.height;
    const u = Math.floor((mx - pad) / cellSize) + minU;
    const v = Math.floor((my - pad) / cellSize) + minV;
    const found = spatial[role].find(c => c.u === u && c.v === v) || null;
    if (found !== hovered) {
      hovered = found;
      draw();
      updateInfo(hovered);
    }
  });
  canvas.addEventListener('mouseleave', () => {
    hovered = null;
    draw();
    updateInfo(null);
  });

  roleBtns.forEach(btn => {
    btn.addEventListener('click', () => {
      role = btn.dataset.spatialRole;
      roleBtns.forEach(b => b.classList.toggle('active', b === btn));
      hovered = null;
      draw();
      updateInfo(null);
    });
  });

  draw();
  updateInfo(null);
}

// ---------- Tab 3: 20k Held-Out UMAP + Live Spinning 3D Neuron Preview ----------
async function initUmapExplorer() {
  const canvas = document.getElementById('umap-canvas');
  const ctx = canvas.getContext('2d');
  const tooltip = document.getElementById('umap-tooltip');
  const pillsEl = document.getElementById('umap-class-pills');
  const previewHost = document.getElementById('umap-3d-host');
  const previewLoading = document.getElementById('umap-3d-loading');
  const previewLabel = document.getElementById('umap-3d-label');

  const getBin = async (name, Type) => new Type(await (await fetch(`data/${name}`)).arrayBuffer());
  const [xy, sc, meta] = await Promise.all([
    getBin('umap_xy.f32', Float32Array),
    getBin('umap_sc.u8', Uint8Array),
    fetch('data/umap_meta.json').then(r => r.json()),
  ]);

  let umapMode = 'superclass'; // 'superclass' | 'celltypes'
  let activeClass = -1; // -1 = all (index into classes or fineTypes)
  let activeRepIdx = 0;

  // 8 tight, famous unsupervised cell-type islands matching the NeurIPS poster
  const fineTypes = [
    { name: 'R1-6',  color: '#38bdf8' },
    { name: 'KCg-m', color: '#fb923c' },
    { name: 'KCab',  color: '#c084fc' },
    { name: 'Mi1',   color: '#facc15' },
    { name: 'Tm3',   color: '#22d3ee' },
    { name: 'C2',    color: '#34d399' },
    { name: 'T2a',   color: '#4ade80' },
    { name: 'T4c',   color: '#f472b6' },
  ];
  const typeTableIdx = fineTypes.map(ft => meta.types_table ? meta.types_table.indexOf(ft.name) : -1);
  // Precompute per-point fine-type membership (-1 if other) & median cluster centers in normalized coords
  const fineAssign = new Int8Array(meta.n).fill(-1);
  const fineCenters = fineTypes.map(() => ({ xs: [], ys: [] }));
  if (meta.type_ids && meta.types_table) {
    const tidToFine = new Map();
    typeTableIdx.forEach((tid, fi) => { if (tid >= 0) tidToFine.set(tid, fi); });
    for (let i = 0; i < meta.n; i++) {
      const fi = tidToFine.get(meta.type_ids[i]);
      if (fi !== undefined) {
        fineAssign[i] = fi;
        fineCenters[fi].xs.push(xy[i * 2]);
        fineCenters[fi].ys.push(xy[i * 2 + 1]);
      }
    }
  }
  const med = arr => {
    if (!arr.length) return 0;
    const s = arr.slice().sort((a, b) => a - b);
    return s[Math.floor(s.length / 2)];
  };
  const fineMedXY = fineCenters.map(c => [med(c.xs), med(c.ys)]);

  const modeBtns = document.querySelectorAll('[data-umap-mode]');

  function buildFilterPills() {
    if (umapMode === 'superclass') {
      pillsEl.innerHTML = `<button class="pill-opt ${activeClass === -1 ? 'active' : ''}" data-umap-cls="-1">All (20k)</button>` +
        meta.classes.slice(0, 7).map((c, i) => `
          <button class="pill-opt ${activeClass === i ? 'active' : ''}" data-umap-cls="${i}">
            <span class="legend-dot" style="background:${meta.colors[i]};margin-right:4px;"></span>${c.replace('_', ' ')}
          </button>
        `).join('');
    } else {
      pillsEl.innerHTML = `<button class="pill-opt ${activeClass === -1 ? 'active' : ''}" data-umap-cls="-1">All 8 cell types</button>` +
        fineTypes.map((ft, i) => `
          <button class="pill-opt ${activeClass === i ? 'active' : ''}" data-umap-cls="${i}">
            <span class="legend-dot" style="background:${ft.color};margin-right:4px;"></span>${ft.name}
          </button>
        `).join('');
    }
  }
  buildFilterPills();

  // Live spinning 3D neuron preview beside UMAP
  const vp = createViewport(previewHost, { fov: 35, autoRotate: true, autoRotateSpeed: 1.0 });
  let repMesh = null;

  function showRep(idx) {
    activeRepIdx = idx;
    const rep = meta.representatives[idx];
    if (!rep) return;
    if (repMesh) vp.scene.remove(repMesh);
    const colHex = meta.colors[meta.classes.indexOf(rep.super_class)] || '#60a5fa';
    repMesh = buildLineSegments(rep.positions, rep.edges, { color: colHex, opacity: 0.96 });
    vp.scene.add(repMesh);
    fitCamera(vp.camera, vp.controls, rep.positions, { pad: 1.55, yawDeg: 25, pitchDeg: 14 });
    vp.controls.autoRotate = true;
    const hemiClean = rep.hemilineage && rep.hemilineage !== 'nan' && rep.hemilineage !== 'None'
      ? ` <span style="color:#94a3b8;">(${rep.hemilineage})</span>`
      : '';
    previewLabel.innerHTML = `
      <span class="legend-dot" style="background:${colHex};"></span>
      <strong>${rep.type}</strong> · ${rep.super_class.replace('_', ' ')}${hemiClean}
    `;
    drawUmap();
  }

  function mapPt(x, y, W, H) {
    const pad = 26;
    const s = Math.min(W, H) / 2 - pad;
    return [W / 2 + x * s, H / 2 - y * s];
  }

  function drawUmap() {
    const W = canvas.clientWidth || 540;
    const H = canvas.clientHeight || 440;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    if (canvas.width !== Math.round(W * dpr) || canvas.height !== Math.round(H * dpr)) {
      canvas.width = Math.round(W * dpr);
      canvas.height = Math.round(H * dpr);
    }
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.fillStyle = '#0b1120';
    ctx.fillRect(0, 0, W, H);

    if (umapMode === 'superclass') {
      // Draw all 20,000 points batched by super-class
      for (let c = 0; c < meta.classes.length; c++) {
        const dim = activeClass !== -1 && activeClass !== c;
        ctx.fillStyle = dim ? 'rgba(148,163,184,0.10)' : meta.colors[c];
        ctx.globalAlpha = dim ? 1.0 : 0.78;
        for (let i = 0; i < meta.n; i++) {
          if (sc[i] !== c) continue;
          const [px, py] = mapPt(xy[i * 2], xy[i * 2 + 1], W, H);
          ctx.fillRect(px, py, 2.0, 2.0);
        }
      }
      ctx.globalAlpha = 1.0;
    } else {
      // Background 20k points softly muted
      ctx.fillStyle = 'rgba(148,163,184,0.14)';
      for (let i = 0; i < meta.n; i++) {
        if (fineAssign[i] >= 0) continue;
        const [px, py] = mapPt(xy[i * 2], xy[i * 2 + 1], W, H);
        ctx.fillRect(px, py, 1.7, 1.7);
      }
      // Highlight the 8 unsupervised fine-grained cell-type islands
      for (let fi = 0; fi < fineTypes.length; fi++) {
        const dim = activeClass !== -1 && activeClass !== fi;
        ctx.fillStyle = dim ? 'rgba(148,163,184,0.16)' : fineTypes[fi].color;
        ctx.globalAlpha = dim ? 1.0 : 0.92;
        const sz = dim ? 2.0 : 3.2;
        for (let i = 0; i < meta.n; i++) {
          if (fineAssign[i] !== fi) continue;
          const [px, py] = mapPt(xy[i * 2], xy[i * 2 + 1], W, H);
          ctx.fillRect(px - sz / 2, py - sz / 2, sz, sz);
        }
      }
      ctx.globalAlpha = 1.0;
      // Direct bold cluster labels on the dark canvas
      ctx.font = '700 12px Inter, sans-serif';
      ctx.textAlign = 'center';
      fineTypes.forEach((ft, fi) => {
        if (activeClass !== -1 && activeClass !== fi) return;
        const [mx, my] = fineMedXY[fi];
        const [px, py] = mapPt(mx, my, W, H);
        const dx = ft.name === 'Tm3' ? 24 : 0;
        const dy = ft.name === 'KCg-m' ? -14 : (ft.name === 'KCab' ? 16 : (ft.name === 'Tm3' ? 16 : -12));
        const tw = ctx.measureText(ft.name).width;
        ctx.fillStyle = 'rgba(11,17,32,0.82)';
        ctx.fillRect(px + dx - tw / 2 - 4, py + dy - 9, tw + 8, 15);
        ctx.fillStyle = ft.color;
        ctx.fillText(ft.name, px + dx, py + dy + 2);
      });
    }

    // Draw clickable representative 3D neuron landmarks
    meta.representatives.forEach((rep, idx) => {
      const [px, py] = mapPt(rep.x, rep.y, W, H);
      const isSel = idx === activeRepIdx;
      ctx.beginPath();
      ctx.arc(px, py, isSel ? 8.5 : 6, 0, Math.PI * 2);
      ctx.fillStyle = isSel ? '#fef08a' : '#ffffff';
      ctx.fill();
      ctx.lineWidth = 2.2;
      ctx.strokeStyle = '#0f172a';
      ctx.stroke();
    });
  }

  canvas.addEventListener('click', e => {
    const rect = canvas.getBoundingClientRect();
    const mx = e.clientX - rect.left;
    const my = e.clientY - rect.top;
    let best = -1, bestD = 26;
    meta.representatives.forEach((rep, idx) => {
      const [px, py] = mapPt(rep.x, rep.y, rect.width, rect.height);
      const d = Math.hypot(mx - px, my - py);
      if (d < bestD) { bestD = d; best = idx; }
    });
    if (best >= 0) showRep(best);
  });

  canvas.addEventListener('mousemove', e => {
    const rect = canvas.getBoundingClientRect();
    const mx = e.clientX - rect.left;
    const my = e.clientY - rect.top;
    // Check landmarks first
    for (let idx = 0; idx < meta.representatives.length; idx++) {
      const rep = meta.representatives[idx];
      const [px, py] = mapPt(rep.x, rep.y, rect.width, rect.height);
      if (Math.hypot(mx - px, my - py) < 14) {
        canvas.style.cursor = 'pointer';
        tooltip.style.display = 'block';
        tooltip.style.left = `${Math.min(rect.width - 170, mx + 12)}px`;
        tooltip.style.top = `${Math.max(8, my - 32)}px`;
        tooltip.innerHTML = `<strong>${rep.type}</strong> (${rep.super_class.replace('_', ' ')}) · click for 3D`;
        return;
      }
    }
    canvas.style.cursor = 'default';
    tooltip.style.display = 'none';
  });
  canvas.addEventListener('mouseleave', () => { tooltip.style.display = 'none'; });

  modeBtns.forEach(btn => {
    btn.addEventListener('click', () => {
      umapMode = btn.dataset.umapMode;
      activeClass = -1;
      modeBtns.forEach(b => b.classList.toggle('active', b === btn));
      buildFilterPills();
      drawUmap();
    });
  });

  pillsEl.addEventListener('click', e => {
    const btn = e.target.closest('[data-umap-cls]');
    if (!btn) return;
    activeClass = Number(btn.dataset.umapCls);
    pillsEl.querySelectorAll('.pill-opt').forEach(b => b.classList.toggle('active', b === btn));
    if (umapMode === 'superclass' && activeClass >= 0) {
      const match = meta.representatives.findIndex(r => r.super_class === meta.classes[activeClass]);
      if (match >= 0) showRep(match);
    } else if (umapMode === 'celltypes' && activeClass >= 0) {
      const targetName = fineTypes[activeClass].name;
      const match = meta.representatives.findIndex(r => r.type === targetName);
      if (match >= 0) showRep(match);
    }
    drawUmap();
  });

  new ResizeObserver(drawUmap).observe(canvas.parentElement);
  showRep(0);
  hideLoading(previewLoading);
  vp.start();
}

export async function initResultsExplorer() {
  const [results, spatial, cmaps] = await Promise.all([
    fetch('data/results.json').then(r => r.json()),
    fetch('data/spatial_gain.json').then(r => r.json()),
    fetch('data/connectivity_maps.json').then(r => r.json()),
  ]);

  // Main Results Tabs (Benchmarks / Spatial Regime Map / Whole-Brain Gain Map / UMAP)
  const mainTabs = document.querySelectorAll('[data-res-tab]');
  const panels = {
    benchmarks: document.getElementById('res-panel-benchmarks'),
    regimes: document.getElementById('res-panel-regimes'),
    spatial: document.getElementById('res-panel-spatial'),
    umap: document.getElementById('res-panel-umap'),
  };
  let umapBooted = false;
  let regimesBooted = false;

  mainTabs.forEach(btn => {
    btn.addEventListener('click', () => {
      const target = btn.dataset.resTab;
      mainTabs.forEach(b => b.classList.toggle('active', b === btn));
      Object.entries(panels).forEach(([k, el]) => {
        el.style.display = k === target ? 'block' : 'none';
      });
      if (target === 'regimes' && !regimesBooted) {
        regimesBooted = true;
        initRegimeMap(cmaps.hex_map);
      }
      if (target === 'umap' && !umapBooted) {
        umapBooted = true;
        initUmapExplorer();
      }
    });
  });

  // Benchmark regime switcher (+ Screening Recall@K)
  const chartEl = document.getElementById('bench-chart');
  const regimeBtns = document.querySelectorAll('[data-bench-regime]');
  const benchNote = document.getElementById('bench-note');
  const notes = {
    morph_only: 'Morphology only (no overlap input). Connectoformer + 25-D summary beats the matched 79-D MLP in all 20 held-out folds, improves sharply on same-lineage neighbors (.83 vs .57 overlap), and transfers zero-shot to the male CNS. On the unseen optic lobe, tokens-only Connectoformer (.701) ties the matched MLP (.692).',
    fixed_prior: 'Adding a one-sided fixed arbor prior raises overall AUROC across every scorer; Connectoformer + summary leads all three splits on overall, Hard, and In-Type AUROC.',
    group_transfer: 'Five-fold group-disjoint transfer holding out entire developmental hemilineages or 25-D shape clusters (mean ± SD across 5 held-out groups).',
  };

  const setRegime = (reg) => {
    regimeBtns.forEach(b => b.classList.toggle('active', b.dataset.benchRegime === reg));
    if (reg === 'recall_at_k') {
      renderRecallAtKChart(chartEl, cmaps.recall_at_k, benchNote);
    } else {
      renderBenchmarkChart(chartEl, results.main_splits[reg], reg);
      benchNote.textContent = notes[reg];
    }
  };
  regimeBtns.forEach(btn => btn.addEventListener('click', () => setRegime(btn.dataset.benchRegime)));
  setRegime('morph_only');

  initSpatialMap(spatial);
}
