import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';

// ─────────────────────────────────────────────────────────────────────────────
// quadsim live viewer. Connects to the C++ SSE stream (/stream), renders a grid
// of drones flown by the TD3 policy, draws each target as a ghost + an error
// vector, and plots drone-0 telemetry. The sim is z-up, so we make the scene z-up.
// ─────────────────────────────────────────────────────────────────────────────

const VIS = 9;          // visual scale of the (tiny, real-size) drone model
const ARM = 0.028 * VIS;

// ── scene / camera / controls ────────────────────────────────────────────────
const scene = new THREE.Scene();
scene.background = new THREE.Color(0x0a0e14);
scene.fog = new THREE.Fog(0x0a0e14, 12, 30);

const camera = new THREE.PerspectiveCamera(55, innerWidth / innerHeight, 0.1, 200);
camera.up.set(0, 0, 1);                       // Z is up (matches the simulator)
camera.position.set(5, -6, 4.5);

const renderer = new THREE.WebGLRenderer({ antialias: true });
renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
renderer.setSize(innerWidth, innerHeight);
document.getElementById('scene').appendChild(renderer.domElement);

const controls = new OrbitControls(camera, renderer.domElement);
controls.target.set(0, 0, 1);
controls.enableDamping = true;

scene.add(new THREE.AmbientLight(0x8899bb, 0.7));
const key = new THREE.DirectionalLight(0xffffff, 1.1);
key.position.set(5, -4, 8); scene.add(key);

// ground grid in the XY plane (GridHelper is XZ by default → rotate onto XY)
const grid = new THREE.GridHelper(24, 24, 0x2a3550, 0x182030);
grid.rotation.x = Math.PI / 2; scene.add(grid);
const axes = new THREE.AxesHelper(1.0); scene.add(axes);

// ── drone model ───────────────────────────────────────────────────────────────
const ARM_DIRS = [[1,-1],[-1,-1],[-1,1],[1,1]];        // crazyflie x-config (xy signs)
const ROTOR_COLORS = [0xff5a7a, 0x5ad1ff, 0xff5a7a, 0x5ad1ff]; // CW/CCW pairs

function makeDrone() {
  const g = new THREE.Group();
  const body = new THREE.Mesh(
    new THREE.SphereGeometry(ARM * 0.5, 16, 12),
    new THREE.MeshStandardMaterial({ color: 0xdde6f5, metalness: 0.3, roughness: 0.5 }));
  g.add(body);
  const rotors = [];
  for (let i = 0; i < 4; i++) {
    const [sx, sy] = ARM_DIRS[i];
    const arm = new THREE.Mesh(
      new THREE.BoxGeometry(ARM * 1.05, ARM * 0.12, ARM * 0.12),
      new THREE.MeshStandardMaterial({ color: 0x4a5878 }));
    arm.position.set(sx * ARM * 0.5, sy * ARM * 0.5, 0);
    arm.lookAt(0, 0, 0); g.add(arm);
    const rotorGeom = new THREE.CylinderGeometry(ARM * 0.55, ARM * 0.55, ARM * 0.05, 18);
    rotorGeom.rotateX(Math.PI / 2);                    // bake: disk normal along +z (thrust axis)
    const rotor = new THREE.Mesh(rotorGeom,
      new THREE.MeshStandardMaterial({ color: ROTOR_COLORS[i], transparent: true, opacity: 0.85,
        emissive: ROTOR_COLORS[i], emissiveIntensity: 0.25 }));
    rotor.position.set(sx * ARM, sy * ARM, ARM * 0.08);
    g.add(rotor); rotors.push(rotor);
  }
  scene.add(g);

  // ghost target (translucent ring) + error line
  const ghost = new THREE.Mesh(
    new THREE.TorusGeometry(ARM * 0.7, ARM * 0.12, 8, 24),
    new THREE.MeshBasicMaterial({ color: 0x7ee0a8, transparent: true, opacity: 0.5 }));
  ghost.rotation.x = Math.PI / 2; scene.add(ghost);

  const errGeom = new THREE.BufferGeometry();
  errGeom.setAttribute('position', new THREE.BufferAttribute(new Float32Array(6), 3));
  const errLine = new THREE.Line(errGeom,
    new THREE.LineBasicMaterial({ color: 0xff5a7a, transparent: true, opacity: 0.7 }));
  scene.add(errLine);

  return { g, rotors, ghost, errLine, spin: 0 };
}

let drones = [];

// ── telemetry graph (drone 0) ─────────────────────────────────────────────────
const gcanvas = document.getElementById('graph');
const gctx = gcanvas.getContext('2d');
const SERIES = [
  { key: 'err',  color: '#ff5a7a', label: 'pos error (m)', scale: 1.0,  hist: [] },
  { key: 'vz',   color: '#5ad1ff', label: 'vz (m/s)',      scale: 2.0,  hist: [] },
  { key: 'thr',  color: '#7ee0a8', label: 'mean rpm',      scale: 1.0,  hist: [] },
];
const HIST = 220;
document.getElementById('legend').innerHTML = SERIES.map(s =>
  `<span><i style="background:${s.color}"></i>${s.label} <b id="v_${s.key}">–</b></span>`).join('');

function pushTelemetry(d) {
  const err = Math.hypot(d.tgt[0]-d.p[0], d.tgt[1]-d.p[1], d.tgt[2]-d.p[2]);
  const vz = d.v[2];
  const thr = (d.rpm[0]+d.rpm[1]+d.rpm[2]+d.rpm[3]) / 4;
  const vals = { err, vz, thr };
  for (const s of SERIES) {
    s.hist.push(vals[s.key]); if (s.hist.length > HIST) s.hist.shift();
    document.getElementById('v_' + s.key).textContent = vals[s.key].toFixed(2);
  }
}
function drawGraph() {
  const W = gcanvas.width, H = gcanvas.height;
  gctx.clearRect(0, 0, W, H);
  gctx.strokeStyle = '#1b2433'; gctx.lineWidth = 1;
  for (let y = 0; y <= 4; y++) { const yy = y/4*H; gctx.beginPath(); gctx.moveTo(0,yy); gctx.lineTo(W,yy); gctx.stroke(); }
  const mid = H * 0.5;
  for (const s of SERIES) {
    gctx.strokeStyle = s.color; gctx.lineWidth = 1.6; gctx.beginPath();
    for (let i = 0; i < s.hist.length; i++) {
      const x = i / (HIST - 1) * W;
      let y = mid - (s.hist[i] / s.scale) * (H * 0.42);
      y = Math.max(2, Math.min(H - 2, y));
      i ? gctx.lineTo(x, y) : gctx.moveTo(x, y);
    }
    gctx.stroke();
  }
}

// ── stream ────────────────────────────────────────────────────────────────────
const statusEl = document.getElementById('status');
const rateEl = document.getElementById('rate');
let frames = 0, lastT = performance.now();

function ensureDrones(n) { while (drones.length < n) drones.push(makeDrone()); }

function applyFrame(f) {
  ensureDrones(f.drones.length);
  for (let i = 0; i < f.drones.length; i++) {
    const d = f.drones[i], v = drones[i];
    v.g.position.set(d.p[0], d.p[1], d.p[2]);
    v.g.quaternion.set(d.q[1], d.q[2], d.q[3], d.q[0]);  // sim [w,x,y,z] → three [x,y,z,w]
    v.ghost.position.set(d.tgt[0], d.tgt[1], d.tgt[2]);
    const pa = v.errLine.geometry.attributes.position.array;
    pa[0]=d.p[0]; pa[1]=d.p[1]; pa[2]=d.p[2]; pa[3]=d.tgt[0]; pa[4]=d.tgt[1]; pa[5]=d.tgt[2];
    v.errLine.geometry.attributes.position.needsUpdate = true;
    v.spin = 0.3 + 0.5 * (d.rpm[0] + 1);                 // visual rotor speed from rpm
  }
  pushTelemetry(f.drones[0]);
  frames++;
}

const es = new EventSource('/stream');
es.onopen  = () => { statusEl.textContent = 'streaming'; statusEl.className = 'badge ok'; };
es.onerror = () => { statusEl.textContent = 'disconnected'; statusEl.className = 'badge bad'; };
es.onmessage = (e) => { try { applyFrame(JSON.parse(e.data)); } catch (_) {} };

// ── render loop ────────────────────────────────────────────────────────────────
function tick() {
  requestAnimationFrame(tick);
  for (const v of drones) for (const r of v.rotors) r.rotation.z += v.spin;  // gentle spin
  controls.update();
  drawGraph();
  const now = performance.now();
  if (now - lastT > 500) { rateEl.textContent = (frames * 1000 / (now - lastT)).toFixed(0) + ' fps · ' + drones.length + ' drones';
    frames = 0; lastT = now; }
  renderer.render(scene, camera);
}
tick();

addEventListener('resize', () => {
  camera.aspect = innerWidth / innerHeight; camera.updateProjectionMatrix();
  renderer.setSize(innerWidth, innerHeight);
});
