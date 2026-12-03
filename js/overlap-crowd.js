// Section 1: "Overlap is not enough" — 3D T4d arbor crowd explorer + interactive Peters' rule chart.

import * as THREE from 'three';
import {
  createViewport, buildLineSegments, buildSynapseSpheres, fitCamera, hideLoading,
} from './three-helpers.js';

function drawBeyondPetersChart(container, bpr, hoverEl) {
  const W = 468, H = 268;
  const pad = { l: 50, r: 54, t: 18, b: 42 };
  const pw = W - pad.l - pad.r;
  const ph = H - pad.t - pad.b;
  const maxX = 0.305, maxY = 27.0;
  const sx = x => pad.l + (x / maxX) * pw;
  const sy = y => pad.t + ph - (y / maxY) * ph;

  const bins = bpr.bins;
  const poly = (pts) => pts.map(([x, y]) => `${sx(x).toFixed(1)},${sy(y).toFixed(1)}`).join(' ');
  const ptsObs = poly(bins.map(b => [b.x, b.obs * 100]));
  const ptsTop = poly(bins.map(b => [b.x, b.top10 * 100]));
  const ptsBot = poly(bins.map(b => [b.x, b.bot50 * 100]));
  const bandPts = [
    ...bins.map(b => [b.x, b.top10 * 100]),
    ...bins.slice().reverse().map(b => [b.x, b.bot50 * 100]),
  ];
  const ptsPet = `${sx(0).toFixed(1)},${sy(0).toFixed(1)} ${sx(0.30).toFixed(1)},${sy(bpr.peters_slope * 30).toFixed(1)}`;

  const last = bins[bins.length - 1];
  const sepEnd = Math.round(last.top10 / Math.max(last.bot50, 1e-6));

  let svg = `<svg viewBox="0 0 ${W} ${H}" aria-label="Beyond Peters' rule: true connection rate at identical arbor overlap">`;
  for (const yt of [0, 5, 10, 15, 20, 25]) {
    const y = sy(yt).toFixed(1);
    svg += `<line x1="${pad.l}" y1="${y}" x2="${W - pad.r}" y2="${y}" stroke="#e2e8f0" stroke-width="1"/>`;
    if (yt % 10 === 0 || yt === 20) {
      svg += `<text x="${pad.l - 8}" y="${+y + 4}" text-anchor="end" font-size="11" fill="#64748b">${yt}%</text>`;
    }
  }
  for (const xt of [0, 0.1, 0.2, 0.3]) {
    const x = sx(xt).toFixed(1);
    svg += `<text x="${x}" y="${H - pad.b + 16}" text-anchor="middle" font-size="11" fill="#64748b">${xt.toFixed(1)}</text>`;
  }
  svg += `<line x1="${pad.l}" y1="${pad.t + ph}" x2="${W - pad.r}" y2="${pad.t + ph}" stroke="#94a3b8" stroke-width="1.2"/>`;
  svg += `<line x1="${pad.l}" y1="${pad.t}" x2="${pad.l}" y2="${pad.t + ph}" stroke="#94a3b8" stroke-width="1.2"/>`;
  svg += `<text x="${pad.l + pw / 2}" y="${H - 5}" text-anchor="middle" font-size="11.5" font-weight="600" fill="#334155">Arbor overlap</text>`;
  svg += `<text x="14" y="${pad.t + ph / 2}" text-anchor="middle" font-size="11.5" font-weight="600" fill="#334155" transform="rotate(-90 14 ${pad.t + ph / 2})">True connection rate (%)</text>`;

  // Shaded separation band
  svg += `<polygon points="${poly(bandPts)}" fill="#2563eb" opacity="0.09"/>`;
  // Hover vertical guide
  svg += `<line id="bpr-guide" x1="0" y1="${pad.t}" x2="0" y2="${pad.t + ph}" stroke="#2563eb" stroke-width="1.2" stroke-dasharray="3,3" opacity="0"/>`;

  // Curves
  svg += `<polyline fill="none" stroke="#94a3b8" stroke-width="1.8" stroke-dasharray="5,4" points="${ptsPet}"/>`;
  svg += `<polyline fill="none" stroke="#64748b" stroke-width="2.0" points="${ptsBot}"/>`;
  svg += `<polyline fill="none" stroke="#ea580c" stroke-width="2.3" points="${ptsObs}"/>`;
  svg += `<polyline fill="none" stroke="#2563eb" stroke-width="2.6" points="${ptsTop}"/>`;

  // Points + 95% Wilson CIs
  bins.forEach((b, i) => {
    const cx = sx(b.x).toFixed(1);
    const drawErr = (lo, hi, col) =>
      `<line x1="${cx}" y1="${sy(lo * 100).toFixed(1)}" x2="${cx}" y2="${sy(Math.min(maxY, hi * 100)).toFixed(1)}" stroke="${col}" stroke-width="1.2" opacity="0.65"/>`;
    svg += drawErr(b.bot50_lo, b.bot50_hi, '#64748b');
    svg += drawErr(b.obs_lo, b.obs_hi, '#ea580c');
    svg += drawErr(b.top10_lo, b.top10_hi, '#2563eb');
    svg += `<rect x="${(+cx - 2.6).toFixed(1)}" y="${(sy(b.bot50 * 100) - 2.6).toFixed(1)}" width="5.2" height="5.2" fill="#64748b"/>`;
    svg += `<circle cx="${cx}" cy="${sy(b.obs * 100).toFixed(1)}" r="3.2" fill="#ea580c"/>`;
    svg += `<circle cx="${cx}" cy="${sy(b.top10 * 100).toFixed(1)}" r="3.6" fill="#2563eb"/>`;
  });

  // 17x callout arrow on right
  const axX = sx(0.298).toFixed(1);
  const ayTop = sy(last.top10 * 100).toFixed(1);
  const ayBot = sy(last.bot50 * 100).toFixed(1);
  const ayMid = ((+ayTop + +ayBot) / 2).toFixed(1);
  svg += `<line x1="${axX}" y1="${ayTop}" x2="${axX}" y2="${ayBot}" stroke="#2563eb" stroke-width="1.8"/>`;
  svg += `<polygon points="${axX},${ayTop} ${+axX - 3.5},${+ayTop + 6} ${+axX + 3.5},${+ayTop + 6}" fill="#2563eb"/>`;
  svg += `<polygon points="${axX},${ayBot} ${+axX - 3.5},${+ayBot - 6} ${+axX + 3.5},${+ayBot - 6}" fill="#2563eb"/>`;
  svg += `<text x="${+axX + 6}" y="${+ayMid - 6}" font-size="12.5" font-weight="800" fill="#1d4ed8">${sepEnd}×</text>`;
  svg += `<text x="${+axX + 6}" y="${+ayMid + 8}" font-size="9.8" font-weight="600" fill="#1d4ed8">same ovl.</text>`;

  // Compact legend (upper left)
  const legItems = [
    { col: '#2563eb', dash: '', label: 'CF top 10% (ranked)' },
    { col: '#ea580c', dash: '', label: 'All pairs (overall)' },
    { col: '#64748b', dash: '', label: 'CF bottom 50%' },
    { col: '#94a3b8', dash: '4,3', label: "Peters' rule fit" },
  ];
  legItems.forEach((it, idx) => {
    const ly = pad.t + 10 + idx * 16;
    svg += `<line x1="${pad.l + 10}" y1="${ly}" x2="${pad.l + 26}" y2="${ly}" stroke="${it.col}" stroke-width="2.2" ${it.dash ? `stroke-dasharray="${it.dash}"` : ''}/>`;
    svg += `<text x="${pad.l + 32}" y="${ly + 3.5}" font-size="10.8" fill="${idx === 0 ? '#1e3a8a' : '#334155'}" font-weight="${idx < 2 ? '700' : '500'}">${it.label}</text>`;
  });

  // Invisible interactive hit columns for each bin
  bins.forEach((b, i) => {
    const x0 = i === 0 ? pad.l : (sx(bins[i - 1].x) + sx(b.x)) / 2;
    const x1 = i === bins.length - 1 ? W - pad.r : (sx(b.x) + sx(bins[i + 1].x)) / 2;
    svg += `<rect class="bpr-hit" data-bin="${i}" x="${x0.toFixed(1)}" y="${pad.t}" width="${(x1 - x0).toFixed(1)}" height="${ph}" fill="transparent" style="cursor:crosshair;"/>`;
  });
  svg += `</svg>`;
  container.innerHTML = svg;

  const guide = container.querySelector('#bpr-guide');
  const defaultMsg = `At identical overlap (~0.29), <strong>Connectoformer</strong> separates true rates by <strong style="color:#1d4ed8;">${sepEnd}×</strong>. Hover any bin to inspect.`;
  if (hoverEl) hoverEl.innerHTML = defaultMsg;

  container.querySelectorAll('.bpr-hit').forEach(rect => {
    rect.addEventListener('mouseenter', () => {
      const b = bins[Number(rect.dataset.bin)];
      const gx = sx(b.x).toFixed(1);
      guide.setAttribute('x1', gx);
      guide.setAttribute('x2', gx);
      guide.setAttribute('opacity', '0.85');
      const ratio = (b.top10 / Math.max(b.bot50, 1e-6)).toFixed(1);
      if (hoverEl) {
        hoverEl.innerHTML = `Overlap <strong>${b.x.toFixed(2)}</strong> (${b.n.toLocaleString()} pairs): <strong style="color:#1d4ed8;">CF top 10% ${(b.top10 * 100).toFixed(1)}%</strong> vs. bot 50% <strong>${(b.bot50 * 100).toFixed(2)}%</strong> (<strong style="color:#1d4ed8;">${ratio}×</strong>) · Overall ${(b.obs * 100).toFixed(1)}%`;
      }
    });
  });
  container.addEventListener('mouseleave', () => {
    guide.setAttribute('opacity', '0');
    if (hoverEl) hoverEl.innerHTML = defaultMsg;
  });
}

export async function initOverlapCrowd() {
  const host = document.getElementById('overlap-canvas-host');
  const loading = document.getElementById('overlap-loading');
  const slider = document.getElementById('overlap-slider');
  const countLabel = document.getElementById('overlap-count-label');
  const presetBtns = document.querySelectorAll('[data-overlap-preset]');
  const resetBtn = document.getElementById('overlap-reset');

  const getBin = async (name, Type) => new Type(await (await fetch(`data/${name}`)).arrayBuffer());
  const [data, crowdPos, crowdIdx, cmaps] = await Promise.all([
    fetch('data/overlap_crowd.json').then(r => r.json()),
    getBin('overlap_crowd_pos.f32', Float32Array),
    getBin('overlap_crowd_idx.u32', Uint32Array),
    fetch('data/connectivity_maps.json').then(r => r.json()),
  ]);

  drawBeyondPetersChart(
    document.getElementById('peters-chart'),
    cmaps.beyond_peters,
    document.getElementById('peters-hover-note'),
  );

  const vp = createViewport(host, { fov: 35, autoRotate: true, autoRotateSpeed: 0.45 });
  const { scene, camera, controls } = vp;

  // Source T4d (bright warm white)
  const srcMesh = buildLineSegments(data.source.positions, data.source.edges, { color: 0xfef08a, opacity: 1.0 });
  srcMesh.renderOrder = 3;
  scene.add(srcMesh);

  // 3 True partners (vibrant sky/cyan blue)
  const partnerGroup = new THREE.Group();
  data.partners.forEach(p => {
    const m = buildLineSegments(p.positions, p.edges, { color: 0x38bdf8, opacity: 0.92 });
    m.renderOrder = 2;
    partnerGroup.add(m);
  });
  scene.add(partnerGroup);

  // Synapses
  const synMesh = buildSynapseSpheres(data.synapses, { color: 0xf43f5e, radius: 0.95 });
  synMesh.renderOrder = 4;
  scene.add(synMesh);

  // Overlapping non-partners packed into one fast BufferGeometry; filter via setDrawRange!
  const crowdGeo = new THREE.BufferGeometry();
  crowdGeo.setAttribute('position', new THREE.BufferAttribute(crowdPos, 3));
  crowdGeo.setIndex(new THREE.BufferAttribute(crowdIdx, 1));
  const crowdMat = new THREE.LineBasicMaterial({
    color: 0x94a3b8, transparent: true, opacity: 0.26, depthWrite: false,
  });
  const crowdMesh = new THREE.LineSegments(crowdGeo, crowdMat);
  crowdMesh.renderOrder = 1;
  scene.add(crowdMesh);

  const initialFit = () => fitCamera(camera, controls, data.source.positions, { pad: 2.35, yawDeg: 22, pitchDeg: 14 });
  initialFit();

  const maxCrowd = data.crowd_ranges.length;
  slider.max = String(maxCrowd);

  function setCrowdCount(k) {
    k = Math.max(0, Math.min(maxCrowd, k));
    slider.value = String(k);
    if (k === 0) {
      crowdMesh.visible = false;
      countLabel.textContent = '0 non-partners (3 true partners only)';
    } else {
      crowdMesh.visible = true;
      const lastRange = data.crowd_ranges[k - 1];
      crowdGeo.setDrawRange(0, lastRange.start + lastRange.count);
      crowdMat.opacity = k > 80 ? 0.22 : (k > 25 ? 0.32 : 0.45);
      countLabel.textContent = k === maxCrowd
        ? `${k} closest overlapping non-partners (of ${data.total_overlapping - data.partners.length})`
        : `Top ${k} overlapping non-partners`;
    }
    presetBtns.forEach(b => b.classList.toggle('active', Number(b.dataset.overlapPreset) === k));
  }

  slider.addEventListener('input', () => setCrowdCount(Number(slider.value)));
  presetBtns.forEach(btn => {
    btn.addEventListener('click', () => setCrowdCount(Number(btn.dataset.overlapPreset)));
  });
  resetBtn.addEventListener('click', () => {
    controls.autoRotate = false;
    initialFit();
  });

  setCrowdCount(maxCrowd);
  hideLoading(loading);
  vp.start();
}
