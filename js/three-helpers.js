// Shared Three.js helpers with IntersectionObserver visibility management
// so off-screen 3D viewports pause automatically and run smoothly on desktop/mobile.

import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';

export const VIEWPORT_BG = 0x090e1a;

export function turboColor(x) {
  x = Math.min(1, Math.max(0, x));
  const r = 0.13572138 + x * (4.61539260 + x * (-42.66032258 + x * (132.13108234 + x * (-152.94239396 + x * 59.28637943))));
  const g = 0.09140261 + x * (2.19418839 + x * (4.84296658 + x * (-14.18503333 + x * (4.27729857 + x * 2.82956604))));
  const b = 0.10667330 + x * (12.64194608 + x * (-60.58204836 + x * (110.36276771 + x * (-89.90310912 + x * 27.34824973))));
  return [
    Math.min(1, Math.max(0, r)),
    Math.min(1, Math.max(0, g)),
    Math.min(1, Math.max(0, b)),
  ];
}

export function createViewport(containerEl, { fov = 34, bg = VIEWPORT_BG, autoRotate = false, autoRotateSpeed = 0.6 } = {}) {
  const renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: 'high-performance' });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  renderer.setClearColor(bg, 1);

  const w = containerEl.clientWidth || 640;
  const h = containerEl.clientHeight || 420;
  renderer.setSize(w, h, false);
  renderer.domElement.style.width = '100%';
  renderer.domElement.style.height = '100%';
  renderer.domElement.style.display = 'block';
  containerEl.appendChild(renderer.domElement);

  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(fov, w / h, 0.5, 25000);
  const controls = new OrbitControls(camera, renderer.domElement);
  controls.enableDamping = true;
  controls.dampingFactor = 0.07;
  controls.autoRotate = autoRotate;
  controls.autoRotateSpeed = autoRotateSpeed;

  // Pause auto-rotate as soon as the user interacts
  controls.addEventListener('start', () => {
    controls.autoRotate = false;
  });

  let isVisible = true;
  let onFrame = null;
  let rafId = null;

  const resize = () => {
    const nw = containerEl.clientWidth;
    const nh = containerEl.clientHeight;
    if (!nw || !nh) return;
    camera.aspect = nw / nh;
    camera.updateProjectionMatrix();
    renderer.setSize(nw, nh, false);
    renderer.render(scene, camera);
  };
  const ro = new ResizeObserver(resize);
  ro.observe(containerEl);

  const loop = (now) => {
    rafId = null;
    if (!isVisible) return;
    controls.update();
    if (onFrame) onFrame(now);
    renderer.render(scene, camera);
    rafId = requestAnimationFrame(loop);
  };

  const io = new IntersectionObserver((entries) => {
    isVisible = entries[0]?.isIntersecting ?? true;
    if (isVisible && rafId === null) {
      rafId = requestAnimationFrame(loop);
    }
  }, { threshold: 0.05 });
  io.observe(containerEl);

  const start = (frameCb) => {
    onFrame = frameCb || null;
    if (rafId === null) rafId = requestAnimationFrame(loop);
  };

  const renderOnce = () => {
    controls.update();
    renderer.render(scene, camera);
  };

  return { renderer, scene, camera, controls, start, renderOnce, resize };
}

export function buildLineSegments(positions, edges, { color = 0x60a5fa, opacity = 1.0, vertexColors = null } = {}) {
  const posArr = new Float32Array(positions.length * 3);
  for (let i = 0; i < positions.length; i++) {
    posArr[i * 3] = positions[i][0];
    posArr[i * 3 + 1] = positions[i][1];
    posArr[i * 3 + 2] = positions[i][2];
  }
  const idxArr = new Uint32Array(edges.length * 2);
  for (let i = 0; i < edges.length; i++) {
    idxArr[i * 2] = edges[i][0];
    idxArr[i * 2 + 1] = edges[i][1];
  }
  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.BufferAttribute(posArr, 3));
  geo.setIndex(new THREE.BufferAttribute(idxArr, 1));
  if (vertexColors) {
    geo.setAttribute('color', new THREE.BufferAttribute(vertexColors, 3));
  }
  const mat = new THREE.LineBasicMaterial({
    color: vertexColors ? 0xffffff : color,
    vertexColors: Boolean(vertexColors),
    transparent: opacity < 1.0,
    opacity,
    depthWrite: opacity >= 0.99,
  });
  return new THREE.LineSegments(geo, mat);
}

export function buildPolyline(points, { color = 0xffffff, opacity = 1.0 } = {}) {
  const arr = new Float32Array(points.length * 3);
  for (let i = 0; i < points.length; i++) {
    arr[i * 3] = points[i][0];
    arr[i * 3 + 1] = points[i][1];
    arr[i * 3 + 2] = points[i][2];
  }
  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.BufferAttribute(arr, 3));
  const mat = new THREE.LineBasicMaterial({
    color,
    transparent: opacity < 1.0,
    opacity,
    depthWrite: opacity >= 0.99,
  });
  return new THREE.Line(geo, mat);
}

export function buildSynapseSpheres(points, { color = 0xf43f5e, radius = 0.9, opacity = 0.95 } = {}) {
  const geo = new THREE.SphereGeometry(radius, 14, 10);
  const mat = new THREE.MeshBasicMaterial({ color, transparent: opacity < 1, opacity });
  const mesh = new THREE.InstancedMesh(geo, mat, points.length);
  const m = new THREE.Matrix4();
  for (let i = 0; i < points.length; i++) {
    m.makeTranslation(points[i][0], points[i][1], points[i][2]);
    mesh.setMatrixAt(i, m);
  }
  mesh.instanceMatrix.needsUpdate = true;
  return mesh;
}

export function fitCamera(camera, controls, points, { pad = 1.45, yawDeg = 18, pitchDeg = 12 } = {}) {
  const box = new THREE.Box3();
  for (const p of points) {
    box.expandByPoint(new THREE.Vector3(p[0], p[1], p[2]));
  }
  const center = box.getCenter(new THREE.Vector3());
  const size = box.getSize(new THREE.Vector3());
  const maxDim = Math.max(size.x, size.y, size.z, 10);
  const dist = (maxDim / 2) / Math.tan(THREE.MathUtils.degToRad(camera.fov / 2)) * pad;
  const yaw = THREE.MathUtils.degToRad(yawDeg);
  const pitch = THREE.MathUtils.degToRad(pitchDeg);
  camera.position.set(
    center.x + dist * Math.cos(pitch) * Math.sin(yaw),
    center.y + dist * Math.sin(pitch),
    center.z + dist * Math.cos(pitch) * Math.cos(yaw)
  );
  camera.near = Math.max(0.2, dist / 80);
  camera.far = dist * 40;
  camera.updateProjectionMatrix();
  controls.target.copy(center);
  controls.update();
  return { center, dist, maxDim };
}

export function hideLoading(loadingEl) {
  if (loadingEl) loadingEl.classList.add('hidden');
}
