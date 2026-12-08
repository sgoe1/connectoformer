// Section 3: Interactive Connectoformer architecture explainer + 3D branch localization explorer
// using real held-out pair predictions from localization.npz (true partner vs. swapped non-partner).

import * as THREE from 'three';
import {
  createViewport, buildLineSegments, buildSynapseSpheres, fitCamera, hideLoading,
} from './three-helpers.js';

const ARCH_INFO = {
  encoder: {
    title: 'Shared Bidirectional Transformer (6 layers · 4 heads · d = 128)',
    body: 'Encodes each neuron\'s branch-segment sequence (≤2,048 tokens) independently using learned tree depth and sibling-rank embeddings, plus up to 16 deterministic subtree-summary tokens. Neuron embeddings can be computed once and cached.',
  },
  pooled: {
    title: 'Whole-Neuron Pooled Path (4 Attention Slots + 25-D Global Summary)',
    body: 'Four learned attention queries summarize each neuron into four static slots, augmented with the 25-D global shape summary (including 6 Sholl counts). Separate source/target projections score all 16 slot pairs bilinearly with log-mean-exp pooling.',
  },
  cross: {
    title: 'Partner-Specific Branch Cross-Attention (K ≤ 256 tokens per neuron)',
    body: 'Tokens from presynaptic neuron a query tokens from postsynaptic neuron b, then b queries updated source states. Normalized 16-D pre/post projections form a K_a × K_b compatibility matrix scaled by a learned temperature.',
  },
  hybrid: {
    title: 'Primary Task — Directed Connectivity Score p(a → b)',
    body: 'Combines global compatibility and branch-level interaction via a learned scalar weight α: s(a, b) = α · s_pool(a, b) + (1 − α) · s_cross(a, b). Trained with balanced uniform + hard soma-neighborhood negatives in dense subsets.',
  },
  aux: {
    title: 'Auxiliary Task — Branch-Level Synapse Localization',
    body: 'Supervises the branch similarity matrix with synapse annotations so partner-conditioned scores highlight presynaptic branches likely to carry contacts (postsynaptic localization remains much weaker).',
  },
};

export function initArchExplainer() {
  const infoBox = document.getElementById('arch-info-bar');
  const stages = document.querySelectorAll('.arch-stage');
  const select = (key) => {
    const item = ARCH_INFO[key];
    if (!item) return;
    infoBox.innerHTML = `<strong>${item.title}:</strong> ${item.body}`;
    stages.forEach(el => el.setAttribute('opacity', el.dataset.stage === key ? '1' : '0.78'));
  };
  stages.forEach(el => {
    el.addEventListener('click', () => select(el.dataset.stage));
    el.addEventListener('mouseenter', () => select(el.dataset.stage));
  });
  select('hybrid');
}

function heatColor(t) {
  // Smooth cool-to-bright-cyan/amber ramp on dark canvas
  t = Math.min(1, Math.max(0, t));
  if (t < 0.5) {
    const s = t * 2;
    return [0.18 + 0.05 * s, 0.28 + 0.44 * s, 0.46 + 0.50 * s];
  }
  const s = (t - 0.5) * 2;
  return [0.23 + 0.77 * s, 0.72 + 0.24 * s, 0.96 - 0.66 * s];
}

export async function initLocalization3D() {
  initArchExplainer();

  const host = document.getElementById('loc-canvas-host');
  const loading = document.getElementById('loc-loading');
  const pairTabs = document.getElementById('loc-pair-tabs');
  const condTrueBtn = document.getElementById('loc-cond-true');
  const condSwapBtn = document.getElementById('loc-cond-swap');
  const synToggle = document.getElementById('loc-syn-toggle');
  const postToggle = document.getElementById('loc-post-toggle');
  const resetBtn = document.getElementById('loc-reset');
  const summaryEl = document.getElementById('loc-summary');

  const data = await fetch('data/localization_pairs.json').then(r => r.json());
  const pairs = data.pairs;

  const vp = createViewport(host, { fov: 35, autoRotate: true, autoRotateSpeed: 0.38 });
  const { scene, camera, controls } = vp;

  let activePairIdx = 0;
  let condMode = 'true'; // 'true' | 'swap'
  let showSyn = true;
  let showPost = true;
  let currentGroup = null;
  let currentFit = null;

  // Build pair tabs
  pairTabs.innerHTML = pairs.map((p, i) => `
    <button class="tab-btn ${i === 0 ? 'active' : ''}" data-loc-pair="${i}">
      ${p.pre.type} → ${p.post.type}
      <span class="badge ${p.first_hit_rank <= 10 ? 'badge-win' : 'badge-fail'}">Hit #${p.first_hit_rank}</span>
    </button>
  `).join('');

  function renderPair(refit = true) {
    if (currentGroup) scene.remove(currentGroup);
    const p = pairs[activePairIdx];
    const g = new THREE.Group();

    // Presynaptic skeleton (crisp cool slate)
    const preMesh = buildLineSegments(p.pre.positions, p.pre.edges, { color: 0x94a3b8, opacity: 0.62 });
    g.add(preMesh);

    // Conditioned partner (true postsynaptic partner OR swapped non-partner)
    const partnerData = condMode === 'true' ? p.post : p.nonpartner;
    const partnerColor = condMode === 'true' ? 0x38bdf8 : 0xf97316;
    const postMesh = buildLineSegments(partnerData.positions, partnerData.edges, {
      color: partnerColor, opacity: 0.36,
    });
    postMesh.visible = showPost;
    g.add(postMesh);

    // Token localization score spheres on presynaptic arbor
    const scores = condMode === 'true' ? p.tokens.score_true : p.tokens.score_swap;
    const top10Set = new Set(condMode === 'true' ? p.tokens.top10_true : p.tokens.top10_swap);
    const tokPts = p.tokens.positions;

    // Regular tokens as a point cloud colored by score
    const posArr = new Float32Array(tokPts.length * 3);
    const colArr = new Float32Array(tokPts.length * 3);
    for (let i = 0; i < tokPts.length; i++) {
      posArr[i * 3] = tokPts[i][0];
      posArr[i * 3 + 1] = tokPts[i][1];
      posArr[i * 3 + 2] = tokPts[i][2];
      const [r, gr, b] = heatColor(scores[i]);
      colArr[i * 3] = r;
      colArr[i * 3 + 1] = gr;
      colArr[i * 3 + 2] = b;
    }
    const ptGeo = new THREE.BufferGeometry();
    ptGeo.setAttribute('position', new THREE.BufferAttribute(posArr, 3));
    ptGeo.setAttribute('color', new THREE.BufferAttribute(colArr, 3));
    const ptMat = new THREE.PointsMaterial({ size: 3.4, vertexColors: true, sizeAttenuation: true, transparent: true, opacity: 0.85 });
    g.add(new THREE.Points(ptGeo, ptMat));

    // Top-10 predicted presynaptic tokens highlighted as bright golden glowing spheres
    const topPts = Array.from(top10Set).map(idx => tokPts[idx]).filter(Boolean);
    const topMesh = buildSynapseSpheres(topPts, { color: 0xfacc15, radius: 1.85, opacity: 0.92 });
    topMesh.renderOrder = 3;
    g.add(topMesh);

    // Ground-truth synapses (magenta)
    if (p.synapses.length) {
      const synMesh = buildSynapseSpheres(p.synapses, { color: 0xf43f5e, radius: 1.55, opacity: 1.0 });
      synMesh.visible = showSyn;
      synMesh.renderOrder = 4;
      g.add(synMesh);
    }

    scene.add(g);
    currentGroup = g;

    if (refit) {
      currentFit = () => fitCamera(camera, controls, p.pre.positions, { pad: 1.55, yawDeg: 18, pitchDeg: 14 });
      currentFit();
    }

    const condName = condMode === 'true'
      ? `True partner <strong style="color:#0284c7;">${p.post.type}</strong>`
      : `Swapped non-partner <strong style="color:#ea580c;">${p.nonpartner.type}</strong>`;

    summaryEl.innerHTML = `
      <div style="font-weight:700;margin-bottom:0.35rem;">${p.label}</div>
      <div style="font-size:0.86rem;color:#475569;margin-bottom:0.65rem;">
        Presynaptic <strong>${p.pre.type}</strong> (${p.n_tokens} branch tokens) conditioned on ${condName}.
        True synaptic branch ranked <strong>#${p.first_hit_rank}</strong> (${p.n_synapses} real synapses).
      </div>
      <div class="stat-grid">
        <div class="stat-box"><div class="k">First True Hit Rank</div><div class="v">#${p.first_hit_rank}</div></div>
        <div class="stat-box"><div class="k">Branch Tokens</div><div class="v">${p.n_tokens}</div></div>
        <div class="stat-box"><div class="k">Pre Hit@10 (1k pairs)</div><div class="v">41.0%</div></div>
        <div class="stat-box"><div class="k">Uniform Chance</div><div class="v">13.6%</div></div>
      </div>
    `;
  }

  pairTabs.addEventListener('click', e => {
    const btn = e.target.closest('[data-loc-pair]');
    if (!btn) return;
    activePairIdx = Number(btn.dataset.locPair);
    pairTabs.querySelectorAll('.tab-btn').forEach(b => b.classList.toggle('active', b === btn));
    renderPair(true);
  });

  condTrueBtn.addEventListener('click', () => {
    condMode = 'true';
    condTrueBtn.classList.add('active');
    condSwapBtn.classList.remove('active');
    renderPair(false);
  });
  condSwapBtn.addEventListener('click', () => {
    condMode = 'swap';
    condSwapBtn.classList.add('active');
    condTrueBtn.classList.remove('active');
    renderPair(false);
  });
  synToggle.addEventListener('click', () => {
    showSyn = !showSyn;
    synToggle.classList.toggle('active', showSyn);
    renderPair(false);
  });
  postToggle.addEventListener('click', () => {
    showPost = !showPost;
    postToggle.classList.toggle('active', showPost);
    renderPair(false);
  });
  resetBtn.addEventListener('click', () => {
    controls.autoRotate = false;
    if (currentFit) currentFit();
  });

  renderPair(true);
  hideLoading(loading);
  vp.start();
}
