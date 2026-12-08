// Section 4: 3D Candidate Ranking Gallery (Paper Fig. 4: T4d, Tm5f, Mi9, Tm4).
// Click any row in the top-10 candidate table to isolate and inspect it in 3D.

import * as THREE from 'three';
import {
  createViewport, buildLineSegments, buildSynapseSpheres, fitCamera, hideLoading,
} from './three-helpers.js';

export async function initRetrieval3D() {
  const host = document.getElementById('ret-canvas-host');
  const loading = document.getElementById('ret-loading');
  const tabsEl = document.getElementById('ret-tabs');
  const tbody = document.getElementById('ret-tbody');
  const headlineEl = document.getElementById('ret-headline');
  const showAllBtn = document.getElementById('ret-show-all');
  const resetBtn = document.getElementById('ret-reset');

  // Lazy per-tab loading: fetch tiny index + active tab 0 first (~4x smaller initial download)
  const [indexData, firstEx] = await Promise.all([
    fetch('data/retrieval_index.json').then(r => r.json()),
    fetch('data/retrieval_0.json').then(r => r.json()),
  ]);
  const tabMeta = indexData.examples;
  const cache = new Map([[0, firstEx]]);
  async function getExample(idx) {
    if (!cache.has(idx)) {
      cache.set(idx, await fetch(`data/retrieval_${idx}.json`).then(r => r.json()));
    }
    return cache.get(idx);
  }

  const vp = createViewport(host, { fov: 35, autoRotate: true, autoRotateSpeed: 0.35 });
  const { scene, camera, controls } = vp;

  let activeIdx = 0;
  let selectedRank = null; // null = show all true partners + top 4 non-partners
  let currentGroup = null;
  let fitFn = null;

  tabsEl.innerHTML = tabMeta.map((ex, i) => `
    <button class="tab-btn ${i === 0 ? 'active' : ''}" data-ret-idx="${i}">
      ${ex.type}
      <span class="badge ${ex.is_win ? 'badge-win' : 'badge-fail'}">${ex.is_win ? 'Rank #1' : 'Failure'}</span>
    </button>
  `).join('');

  async function renderScene(refit = true) {
    const reqIdx = activeIdx;
    const ex = await getExample(reqIdx);
    if (reqIdx !== activeIdx) return;
    if (currentGroup) scene.remove(currentGroup);
    const g = new THREE.Group();

    // Source neuron (bright gold/white)
    const srcMesh = buildLineSegments(ex.source.positions, ex.source.edges, { color: 0xfef08a, opacity: 1.0 });
    srcMesh.renderOrder = 3;
    g.add(srcMesh);

    const fitPoints = [...ex.source.positions];

    if (selectedRank !== null) {
      // Spotlight single clicked candidate from top-10
      const cand = ex.top10[selectedRank - 1];
      const col = cand.is_partner ? 0x38bdf8 : 0xf97316;
      const cm = buildLineSegments(cand.positions, cand.edges, { color: col, opacity: 0.96 });
      cm.renderOrder = 2;
      g.add(cm);
      fitPoints.push(...cand.positions);
    } else {
      // Full Paper Fig. 4 view: all held-out true partners (blue) + top 4 non-partners (orange)
      ex.partners.forEach(p => {
        const pm = buildLineSegments(p.positions, p.edges, { color: 0x38bdf8, opacity: 0.85 });
        pm.renderOrder = 2;
        g.add(pm);
      });
      const fps = ex.top10.filter(c => !c.is_partner).slice(0, 4);
      fps.forEach(f => {
        const fm = buildLineSegments(f.positions, f.edges, { color: 0xf97316, opacity: 0.65 });
        fm.renderOrder = 1;
        g.add(fm);
      });
      if (ex.partners.length) fitPoints.push(...ex.partners[0].positions);
    }

    // Output synapses onto held-out partners
    if (ex.synapses.length) {
      const synMesh = buildSynapseSpheres(ex.synapses, { color: 0xf43f5e, radius: 1.25 });
      synMesh.renderOrder = 4;
      g.add(synMesh);
    }

    scene.add(g);
    currentGroup = g;

    if (refit) {
      fitFn = () => fitCamera(camera, controls, fitPoints, { pad: 1.35, yawDeg: 18, pitchDeg: 10 });
      fitFn();
    }

    // Update summary headline & table
    const verdict = ex.is_win
      ? `Connectoformer (+ learned overlap) ranks a true partner <strong>#${ex.best_model_rank}</strong> among 33,233 held-out neurons, where raw arbor overlap ranks it <strong>#${ex.best_overlap_rank}</strong>.`
      : `Honest failure mode: raw arbor overlap ranks a true partner <strong>#${ex.best_overlap_rank}</strong>, while Connectoformer prefers large wide-field cells (best partner ranked <strong>#${ex.best_model_rank}</strong>).`;

    headlineEl.innerHTML = `
      <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;margin-bottom:0.35rem;">
        <span style="font-weight:700;font-size:1rem;">Source: ${ex.type} <span style="font-weight:500;color:#64748b;font-size:0.84rem;">(${ex.n_partners} held-out partners)</span></span>
        <span class="badge ${ex.is_win ? 'badge-win' : 'badge-fail'}">${ex.is_win ? 'Beats overlap' : 'Wide-field bias'}</span>
      </div>
      <p style="margin:0;font-size:0.86rem;color:#475569;">${verdict}</p>
    `;

    tbody.innerHTML = ex.top10.map(c => `
      <tr class="${selectedRank === c.rank ? 'selected' : ''}" data-cand-rank="${c.rank}">
        <td class="mono" style="font-weight:700;">#${c.rank}</td>
        <td class="${c.is_partner ? 'cand-hit' : 'cand-miss'}">${c.is_partner ? '✓' : '✗'} ${c.type}</td>
        <td class="mono" style="text-align:right;">#${c.overlap_rank}</td>
        <td class="mono" style="text-align:right;color:#64748b;">${c.dist_um} µm</td>
      </tr>
    `).join('');

    showAllBtn.style.display = selectedRank === null ? 'none' : 'inline-flex';
  }

  tabsEl.addEventListener('click', e => {
    const btn = e.target.closest('[data-ret-idx]');
    if (!btn) return;
    activeIdx = Number(btn.dataset.retIdx);
    selectedRank = null;
    tabsEl.querySelectorAll('.tab-btn').forEach(b => b.classList.toggle('active', b === btn));
    renderScene(true);
  });

  tbody.addEventListener('click', e => {
    const tr = e.target.closest('[data-cand-rank]');
    if (!tr) return;
    const rank = Number(tr.dataset.candRank);
    selectedRank = selectedRank === rank ? null : rank;
    renderScene(false);
  });

  showAllBtn.addEventListener('click', () => {
    selectedRank = null;
    renderScene(false);
  });

  resetBtn.addEventListener('click', () => {
    controls.autoRotate = false;
    if (fitFn) fitFn();
  });

  await renderScene(true);
  hideLoading(loading);
  vp.start();
}
