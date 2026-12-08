// Section 2: Interactive 3D BFS Branch Tokenization + 6 Sholl Spheres on T4d.

import * as THREE from 'three';
import { createViewport, buildPolyline, fitCamera, turboColor, hideLoading } from './three-helpers.js';

export async function initTokenization3D() {
  const host = document.getElementById('tok-canvas-host');
  const loading = document.getElementById('tok-loading');
  const bfsSlider = document.getElementById('tok-bfs-slider');
  const bfsLabel = document.getElementById('tok-bfs-label');
  const shollBtn = document.getElementById('tok-sholl-toggle');
  const prevBtn = document.getElementById('tok-prev');
  const nextBtn = document.getElementById('tok-next');
  const resetBtn = document.getElementById('tok-reset');
  const featureBox = document.getElementById('tok-feature-readout');
  const shollBox = document.getElementById('tok-sholl-bars');

  const data = await fetch('data/tokenization_3d.json').then(r => r.json());
  const segs = data.segments;
  const maxDepth = Math.max(data.max_depth, 1);

  const vp = createViewport(host, { fov: 35, autoRotate: true, autoRotateSpeed: 0.4 });
  const { scene, camera, controls } = vp;

  // Build one Line per BFS branch segment + invisible picking spheres at midpoints
  const lineMeshes = [];
  const baseColors = [];
  const pickMeshes = [];
  const pickGeo = new THREE.SphereGeometry(1.7, 8, 8);
  const pickMat = new THREE.MeshBasicMaterial({ visible: false });

  segs.forEach((s, idx) => {
    const [r, g, b] = turboColor(s.depth / maxDepth);
    const col = new THREE.Color(r, g, b);
    baseColors.push(col);
    const line = buildPolyline(s.points, { color: col.getHex(), opacity: 0.95 });
    line.userData.segIdx = idx;
    scene.add(line);
    lineMeshes.push(line);

    const pm = new THREE.Mesh(pickGeo, pickMat);
    pm.position.set(...s.midpoint);
    pm.userData.segIdx = idx;
    scene.add(pm);
    pickMeshes.push(pm);
  });

  // Soma marker
  const somaMesh = new THREE.Mesh(
    new THREE.SphereGeometry(1.5, 20, 14),
    new THREE.MeshBasicMaterial({ color: 0xfef08a })
  );
  somaMesh.position.set(...data.soma);
  scene.add(somaMesh);

  // Selected branch highlight marker + 3D direction arrow
  const hiMarker = new THREE.Mesh(
    new THREE.SphereGeometry(1.3, 18, 12),
    new THREE.MeshBasicMaterial({ color: 0xffffff })
  );
  scene.add(hiMarker);

  const dirArrow = new THREE.ArrowHelper(
    new THREE.Vector3(0, 1, 0),
    new THREE.Vector3(0, 0, 0),
    8,
    0x38bdf8,
    2.4,
    1.5
  );
  scene.add(dirArrow);

  // 6 Sholl spheres (wireframe shells centered at soma)
  const shollGroup = new THREE.Group();
  data.sholl.forEach((sh, i) => {
    const geo = new THREE.SphereGeometry(sh.radius_um, 24, 16);
    const wire = new THREE.WireframeGeometry(geo);
    const line = new THREE.LineSegments(
      wire,
      new THREE.LineBasicMaterial({ color: 0x38bdf8, transparent: true, opacity: 0.14 + 0.02 * i, depthWrite: false })
    );
    line.position.set(...data.soma);
    shollGroup.add(line);
  });
  shollGroup.visible = false;
  scene.add(shollGroup);

  // Render compact Sholl crossing bar chart in sidebar
  const maxCross = Math.max(...data.sholl.map(s => s.crossings), 1);
  shollBox.innerHTML = data.sholl.map(s => `
    <div style="display:flex;align-items:center;gap:8px;font-size:0.78rem;margin-bottom:4px;">
      <span class="mono" style="width:60px;white-space:nowrap;color:#64748b;">${s.radius_um} µm</span>
      <div style="flex:1;height:7px;background:#e2e8f0;border-radius:99px;overflow:hidden;">
        <div style="width:${(100 * s.crossings / maxCross).toFixed(0)}%;height:100%;background:#0284c7;border-radius:99px;"></div>
      </div>
      <span class="mono" style="width:26px;text-align:right;font-weight:600;color:#0f172a;">${s.crossings}</span>
    </div>
  `).join('');

  const allPts = segs.flatMap(s => s.points);
  const doFit = () => fitCamera(camera, controls, allPts, { pad: 1.55, yawDeg: 28, pitchDeg: 14 });
  doFit();

  let visibleCount = segs.length;
  let selectedIdx = Math.min(12, segs.length - 1);

  function renderReadout(idx) {
    const s = segs[idx];
    featureBox.innerHTML = `
      <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:0.6rem;">
        <span style="font-weight:700;font-size:0.98rem;">Token <span class="mono" style="color:#2563eb;">${s.label}</span> <span style="font-weight:500;color:#64748b;font-size:0.82rem;">(${s.is_leaf ? 'terminal branch' : 'internal branch'})</span></span>
        <span class="mono" style="font-size:0.78rem;color:#64748b;">parent: ${s.parent_id >= 0 ? 'S' + s.parent_id : 'Soma'}</span>
      </div>
      <div class="stat-grid">
        <div class="stat-box"><div class="k">Tree Depth</div><div class="v">${s.depth}</div></div>
        <div class="stat-box"><div class="k">Sibling Rank</div><div class="v">${s.sibling_rank}</div></div>
        <div class="stat-box"><div class="k">Branch Length</div><div class="v">${s.length_um} µm</div></div>
        <div class="stat-box"><div class="k">Mean Radius</div><div class="v">${s.radius_um} µm</div></div>
        <div class="stat-box"><div class="k">Direction (3-D)</div><div class="v" style="font-size:0.78rem;">[${s.direction.map(v => v.toFixed(2)).join(', ')}]</div></div>
        <div class="stat-box"><div class="k">Norm. Pos (3-D)</div><div class="v" style="font-size:0.78rem;">[${s.norm_pos.map(v => v.toFixed(2)).join(', ')}]</div></div>
      </div>
    `;
  }

  function updateVisuals() {
    bfsLabel.textContent = `${visibleCount} / ${segs.length} tokens (depth ≤ ${segs[visibleCount - 1].depth})`;
    lineMeshes.forEach((line, i) => {
      const shown = i < visibleCount;
      line.visible = shown;
      if (!shown) return;
      if (i === selectedIdx) {
        line.material.color.setHex(0xffffff);
        line.material.opacity = 1.0;
      } else {
        line.material.color.copy(baseColors[i]);
        line.material.opacity = 0.72;
      }
    });
    const sel = segs[selectedIdx];
    hiMarker.position.set(...sel.midpoint);
    const dv = new THREE.Vector3(...sel.direction);
    if (dv.lengthSq() > 1e-4) {
      dirArrow.visible = true;
      dirArrow.position.set(...sel.midpoint);
      dirArrow.setDirection(dv.normalize());
      dirArrow.setLength(Math.max(5.5, Math.min(13, sel.length_um * 0.9)), 2.2, 1.4);
    } else {
      dirArrow.visible = false;
    }
    renderReadout(selectedIdx);
  }

  bfsSlider.min = '1';
  bfsSlider.max = String(segs.length);
  bfsSlider.value = String(segs.length);
  bfsSlider.addEventListener('input', () => {
    visibleCount = Number(bfsSlider.value);
    selectedIdx = visibleCount - 1;
    updateVisuals();
  });

  prevBtn.addEventListener('click', () => {
    selectedIdx = (selectedIdx - 1 + visibleCount) % visibleCount;
    updateVisuals();
  });
  nextBtn.addEventListener('click', () => {
    selectedIdx = (selectedIdx + 1) % visibleCount;
    updateVisuals();
  });

  shollBtn.addEventListener('click', () => {
    shollGroup.visible = !shollGroup.visible;
    shollBtn.classList.toggle('active', shollGroup.visible);
    shollBtn.textContent = shollGroup.visible ? 'Hide 3D Sholl Spheres' : 'Show 3D Sholl Spheres';
  });

  resetBtn.addEventListener('click', () => {
    controls.autoRotate = false;
    doFit();
  });

  // Click picking on 3D branches
  const raycaster = new THREE.Raycaster();
  const pointer = new THREE.Vector2();
  let downPos = null;
  vp.renderer.domElement.addEventListener('pointerdown', e => { downPos = [e.clientX, e.clientY]; });
  vp.renderer.domElement.addEventListener('pointerup', e => {
    if (!downPos || Math.hypot(e.clientX - downPos[0], e.clientY - downPos[1]) > 6) return;
    const rect = vp.renderer.domElement.getBoundingClientRect();
    pointer.x = ((e.clientX - rect.left) / rect.width) * 2 - 1;
    pointer.y = -((e.clientY - rect.top) / rect.height) * 2 + 1;
    raycaster.setFromCamera(pointer, camera);
    const hits = raycaster.intersectObjects(pickMeshes.slice(0, visibleCount));
    if (hits.length) {
      selectedIdx = hits[0].object.userData.segIdx;
      updateVisuals();
    }
  });

  updateVisuals();
  hideLoading(loading);
  vp.start();
}
