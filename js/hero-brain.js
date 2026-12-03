// Hero module: Interactive 3D FlyWire brain -> T4d -> VS8 partner + synapses zoom.
// Reuses the exact timeline pacing from viz/brain_zoom/main.js on a deep-slate canvas,
// with auto-play, scrubber, and instant Free 3D Orbit handoff.

import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { LineSegments2 } from 'three/addons/lines/LineSegments2.js';
import { LineSegmentsGeometry } from 'three/addons/lines/LineSegmentsGeometry.js';
import { LineMaterial } from 'three/addons/lines/LineMaterial.js';
import { VIEWPORT_BG, turboColor, hideLoading } from './three-helpers.js';

const T = {
  total: 14.0,
  fade: [2.2, 4.0],
  pan: [2.8, 4.6],
  zoom: [3.4, 7.0],
  partner: [6.0, 7.2],
  synapses: [7.2, 8.0],
  orbit: [8.0, 13.6],
  orbitDegrees: 140,
  orbitPitch: 20,
  orbitCloser: 0.74,
  orbitToContact: 0.6,
  brainOpacity: 0.34,
  brainFloor: 0.03,
  spinDegrees: 24,
  spinSpan: 8.5,
};

const ease = x => (x <= 0 ? 0 : x >= 1 ? 1 : x * x * (3 - 2 * x));
const phase = (t, [a, b]) => ease((t - a) / (b - a));
const lerp = (a, b, s) => a + (b - a) * s;

function fatLines(positions, edges, colorOf, width, w, h) {
  const seg = new Float32Array(edges.length * 6);
  const cols = new Float32Array(edges.length * 6);
  for (let k = 0; k < edges.length; k++) {
    const [a, b] = edges[k];
    seg.set(positions[a], k * 6);
    seg.set(positions[b], k * 6 + 3);
    cols.set(colorOf(a), k * 6);
    cols.set(colorOf(b), k * 6 + 3);
  }
  const geo = new LineSegmentsGeometry();
  geo.setPositions(seg);
  geo.setColors(cols);
  const mat = new LineMaterial({ vertexColors: true, linewidth: width, transparent: true, depthWrite: false });
  mat.resolution.set(w, h);
  return { mesh: new LineSegments2(geo, mat), geo, mat, baseColors: cols };
}

export async function initHeroBrain() {
  const host = document.getElementById('hero-canvas-host');
  const loading = document.getElementById('hero-loading');
  const scrub = document.getElementById('hero-scrub');
  const timeEl = document.getElementById('hero-time');
  const playBtn = document.getElementById('hero-play');
  const orbitBtn = document.getElementById('hero-orbit');
  const beatEl = document.getElementById('hero-beat');

  const getBin = async (name, Type) => new Type(await (await fetch(`data/${name}`)).arrayBuffer());
  const [qpos, pdel, focus, meta] = await Promise.all([
    getBin('brain_pos.u16', Uint16Array),
    getBin('brain_parent.i16', Int16Array),
    fetch('data/brain_focus.json').then(r => r.json()),
    fetch('data/brain_meta.json?v=2').then(r => r.json()),
  ]);

  // Fast client-side unpack: Uint16 quantized positions + Int16 DFS parent deltas + 9-color RLE palette
  const nVerts = pdel.length;
  const pos = new Float32Array(nVerts * 3);
  const [bLo, bHi] = meta.bounds_um;
  const sx = (bHi[0] - bLo[0]) / 65535;
  const sy = (bHi[1] - bLo[1]) / 65535;
  const sz = (bHi[2] - bLo[2]) / 65535;
  for (let i = 0, j = 0; i < nVerts; i++, j += 3) {
    pos[j]     = bLo[0] + qpos[j] * sx;
    pos[j + 1] = bLo[1] + qpos[j + 1] * sy;
    pos[j + 2] = bLo[2] + qpos[j + 2] * sz;
  }

  const col = new Uint8Array(nVerts * 3);
  const pal = meta.palette_rgb;
  let cOff = 0;
  for (const [ci, cnt] of meta.color_runs) {
    const [r, g, b] = pal[ci];
    for (let k = 0; k < cnt; k++) {
      col[cOff++] = r;
      col[cOff++] = g;
      col[cOff++] = b;
    }
  }

  const idx = new Uint32Array(meta.segments * 2);
  let eOff = 0, ovPtr = 0;
  const ov = meta.overflow_edges || [];
  for (let i = 0; i < nVerts; i++) {
    const d = pdel[i];
    if (d === 0) continue;
    const p = d === -32768 ? ov[ovPtr++][1] : i + d;
    idx[eOff++] = i;
    idx[eOff++] = p;
  }

  const w = host.clientWidth || 1000;
  const h = host.clientHeight || 540;
  const renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: 'high-performance' });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  renderer.setSize(w, h, false);
  renderer.domElement.style.width = '100%';
  renderer.domElement.style.height = '100%';
  renderer.domElement.style.display = 'block';
  renderer.setClearColor(VIEWPORT_BG, 1);
  host.appendChild(renderer.domElement);

  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(28, w / h, 1, 20000);
  const controls = new OrbitControls(camera, renderer.domElement);
  controls.enableDamping = true;
  controls.dampingFactor = 0.08;
  controls.enabled = false;

  // Whole brain wireframe
  const brainGeo = new THREE.BufferGeometry();
  brainGeo.setAttribute('position', new THREE.BufferAttribute(pos, 3));
  brainGeo.setAttribute('color', new THREE.BufferAttribute(col, 3, true));
  brainGeo.setIndex(new THREE.BufferAttribute(idx, 1));
  const brainMat = new THREE.LineBasicMaterial({
    vertexColors: true, transparent: true, opacity: T.brainOpacity, depthWrite: false,
  });
  const brain = new THREE.LineSegments(brainGeo, brainMat);
  scene.add(brain);

  // Focus T4d neuron (turbo path-length gradient on zoom-in)
  const classRGB = new THREE.Color('#60a5fa');
  const focusLines = fatLines(focus.positions, focus.edges, i => turboColor(focus.depth[i]), 2.4, w, h);
  const turboCols = focusLines.baseColors.slice();
  focusLines.mesh.renderOrder = 2;
  scene.add(focusLines.mesh);

  const soma = new THREE.Mesh(
    new THREE.SphereGeometry(0.95, 20, 14),
    new THREE.MeshBasicMaterial({ color: 0xfef08a, transparent: true })
  );
  soma.position.set(...focus.soma);
  soma.renderOrder = 3;
  scene.add(soma);

  let partner = null, synapses = null;
  if (focus.partner) {
    partner = fatLines(focus.partner.positions, focus.partner.edges, () => [0.98, 0.56, 0.24], 2.0, w, h);
    partner.mesh.renderOrder = 1;
    scene.add(partner.mesh);

    const dot = new THREE.SphereGeometry(0.85, 16, 12);
    synapses = new THREE.InstancedMesh(
      dot,
      new THREE.MeshBasicMaterial({ color: 0xf43f5e, transparent: true, depthTest: false }),
      focus.synapses.length
    );
    const m = new THREE.Matrix4();
    focus.synapses.forEach((p, i) => synapses.setMatrixAt(i, m.makeTranslation(...p)));
    synapses.instanceMatrix.needsUpdate = true;
    synapses.renderOrder = 4;
    scene.add(synapses);
  }

  // Camera framing
  const [lo, hi] = meta.bounds_um;
  const brainCenter = new THREE.Vector3((lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, (lo[2] + hi[2]) / 2);
  const fit = width => (width / 2) / Math.tan(THREE.MathUtils.degToRad(camera.fov / 2)) / camera.aspect;
  const brainWidth = Math.max(hi[0] - lo[0], (hi[1] - lo[1]) * (w / h));
  const focusBox = new THREE.Box3();
  focus.positions.forEach(p => focusBox.expandByPoint(new THREE.Vector3(...p)));
  const focusCenter = focusBox.getCenter(new THREE.Vector3());
  const contactCenter = focus.synapses?.length
    ? focus.synapses.reduce((v, p) => v.add(new THREE.Vector3(...p)), new THREE.Vector3()).divideScalar(focus.synapses.length)
    : focusCenter.clone();
  const fs = focusBox.getSize(new THREE.Vector3());
  const focusWidth = Math.max(fs.x, fs.y * (w / h)) * 1.85;
  const dBrain = fit(brainWidth) * 1.08;
  const dFocus = fit(focusWidth);

  let t = 0;
  let playing = true;
  let freeOrbit = false;
  let last = performance.now();
  let visible = true;

  function updateBeatText(sec) {
    if (freeOrbit) {
      beatEl.textContent = 'Free 3D orbit — drag to rotate, scroll to zoom';
    } else if (sec < 2.6) {
      beatEl.textContent = `${meta.neurons.toLocaleString()} sampled FlyWire Drosophila neurons (colored by super-class)`;
    } else if (sec < 6.0) {
      beatEl.textContent = 'Zooming onto one held-out T4d neuron (colored by path length from soma)';
    } else if (sec < 7.8) {
      beatEl.textContent = 'Revealing Connectoformer\'s #1 ranked partner: VS8 (overlap rank: 105th)';
    } else {
      beatEl.textContent = `Orbiting the T4d → VS8 synaptic contact (${focus.synapses?.length || 0} ground-truth synapses)`;
    }
  }

  function renderAt(sec) {
    const fade = phase(sec, T.fade);
    const pan = phase(sec, T.pan);
    const zoom = phase(sec, T.zoom);
    const part = phase(sec, T.partner);
    const syn = phase(sec, T.synapses);

    brainMat.opacity = lerp(T.brainOpacity, T.brainFloor, fade);
    brain.visible = brainMat.opacity > 0.002;

    const c = focusLines.baseColors;
    for (let i = 0; i < c.length; i += 3) {
      c[i] = lerp(classRGB.r, turboCols[i], fade);
      c[i + 1] = lerp(classRGB.g, turboCols[i + 1], fade);
      c[i + 2] = lerp(classRGB.b, turboCols[i + 2], fade);
    }
    focusLines.geo.setColors(c);
    focusLines.mat.linewidth = lerp(1.3, 2.8, fade);
    focusLines.mat.opacity = lerp(0.7, 1.0, fade);
    soma.material.opacity = fade;

    if (partner) {
      partner.mat.opacity = 0.88 * part;
      partner.mesh.visible = part > 0.002;
      synapses.material.opacity = syn;
      synapses.visible = syn > 0.002;
    }

    if (!freeOrbit) {
      const orbit = phase(sec, T.orbit);
      const target = brainCenter.clone().lerp(focusCenter, pan).lerp(contactCenter, T.orbitToContact * orbit);
      const dist = Math.exp(lerp(Math.log(dBrain), Math.log(dFocus), zoom)) * lerp(1, T.orbitCloser, orbit);
      const yaw = THREE.MathUtils.degToRad(T.spinDegrees * (Math.min(sec, T.spinSpan) / T.spinSpan - 0.5) + T.orbitDegrees * orbit);
      const pitch = THREE.MathUtils.degToRad(T.orbitPitch * orbit);
      camera.position.set(
        target.x + dist * Math.cos(pitch) * Math.sin(yaw),
        target.y + dist * Math.sin(pitch),
        target.z + dist * Math.cos(pitch) * Math.cos(yaw)
      );
      camera.near = Math.max(0.5, dist / 60);
      camera.far = dist * 40;
      camera.updateProjectionMatrix();
      camera.lookAt(target);
      controls.target.copy(target);
    }

    const camDist = camera.position.distanceTo(controls.target);
    const shrink = Math.min(1, camDist / dFocus);
    soma.scale.setScalar(lerp(5, 1, zoom) * shrink);
    if (synapses) {
      const mm = new THREE.Matrix4();
      const q = new THREE.Quaternion();
      const sc = new THREE.Vector3(shrink, shrink, shrink);
      focus.synapses.forEach((p, i) => synapses.setMatrixAt(i, mm.compose(new THREE.Vector3(...p), q, sc)));
      synapses.instanceMatrix.needsUpdate = true;
    }

    scrub.value = Math.round((1000 * sec) / T.total);
    timeEl.textContent = `${sec.toFixed(1)}s`;
    updateBeatText(sec);
    renderer.render(scene, camera);
  }

  const setFreeOrbit = (on) => {
    freeOrbit = on;
    controls.enabled = on;
    orbitBtn.classList.toggle('active', on);
    orbitBtn.textContent = on ? 'Exit Orbit' : 'Free 3D Orbit';
    if (on) {
      playing = false;
      playBtn.textContent = 'Play';
    }
    updateBeatText(t);
  };

  playBtn.addEventListener('click', () => {
    if (freeOrbit) setFreeOrbit(false);
    playing = !playing;
    playBtn.textContent = playing ? 'Pause' : 'Play';
    if (playing && t >= T.total - 0.05) t = 0;
    last = performance.now();
  });

  orbitBtn.addEventListener('click', () => setFreeOrbit(!freeOrbit));

  scrub.addEventListener('input', () => {
    if (freeOrbit) setFreeOrbit(false);
    t = (T.total * Number(scrub.value)) / 1000;
    playing = false;
    playBtn.textContent = 'Play';
    renderAt(t);
  });

  // Clicking/dragging directly on canvas enters free orbit naturally
  renderer.domElement.addEventListener('pointerdown', () => {
    if (!freeOrbit) setFreeOrbit(true);
  });

  const ro = new ResizeObserver(() => {
    const nw = host.clientWidth;
    const nh = host.clientHeight;
    if (!nw || !nh) return;
    camera.aspect = nw / nh;
    camera.updateProjectionMatrix();
    renderer.setSize(nw, nh, false);
    focusLines.mat.resolution.set(nw, nh);
    if (partner) partner.mat.resolution.set(nw, nh);
    renderer.render(scene, camera);
  });
  ro.observe(host);

  let rafId = null;
  function startLoop() {
    if (rafId === null) {
      last = performance.now();
      rafId = requestAnimationFrame(loop);
    }
  }

  const io = new IntersectionObserver(entries => {
    visible = entries[0]?.isIntersecting ?? true;
    if (visible) startLoop();
  }, { threshold: 0.05 });
  io.observe(host);

  hideLoading(loading);
  renderAt(0);

  function loop(now) {
    rafId = null;
    if (!visible) return;
    if (freeOrbit) {
      controls.update();
      renderer.render(scene, camera);
    } else if (playing) {
      const dt = Math.min(0.08, (now - last) / 1000);
      last = now;
      t += dt;
      if (t >= T.total) {
        // Hold briefly on final contact view, then smoothly loop
        if (t >= T.total + 2.2) t = 0;
        else renderAt(T.total);
      } else {
        renderAt(t);
      }
    } else {
      last = now;
    }
    rafId = requestAnimationFrame(loop);
  }
  startLoop();
}
