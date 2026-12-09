import * as THREE from 'three';
import { OrbitControls } from 'three/addons/OrbitControls.js';

// ======================== STATE ========================
const state = {
  data: null,
  sceneIdx: 0,
  catFilter: 'all',
  depthSrc: 'nb3',       // 'nb3' | 'moge2' | 'depthpro' | 'da3'
  normalSrc: 'nb3',      // 'nb3' | 'moge2' | 'marigold' | 'dsine'
  shaderMode: 'relight', // 'relight'|'rgb'|'normal'|'clay'|'depth'|'seg'|'err_depth'|'err_normal'
  geomMode: 'mesh',      // 'mesh' | 'points'
  relief: 1.0,
  edgeCut: 0.08,
  density: 360,
  pointSize: 3.2,
  lightAzimuth: 40,
  lightIntensity: 0.75,
  showFrustum: true,
  segIsoActive: false,
  selectedSegColor: new THREE.Vector3(0, 0, 0),
  alignPanels: true,
  swayActive: false,
  swayTime: 0,
  keys: new Set(),
  // Per-scene cached loaded assets
  cache: new Map(),
  // Current decoded depth Float32Array (in meters) and dimensions
  curDepthMeters: null,
  curDepthW: 0,
  curDepthH: 0,
  curScaleToWorld: 1.0,
  curMedianZ: 2.0,
  curFovXRad: Math.PI / 3,
  curAspect: 1321 / 725,
  curSegPixels: null,
  curSegW: 0,
  curSegH: 0,
  curNormalPixels: null,
  curNormalW: 0,
  curNormalH: 0,
  // Camera animation target
  camAnim: null,
};

// ======================== THREE.JS SETUP ========================
const container = document.getElementById('canvas-container');
const renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: 'high-performance' });
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
renderer.setSize(container.clientWidth || window.innerWidth - 268, container.clientHeight || window.innerHeight - 54);
renderer.outputColorSpace = THREE.SRGBColorSpace;
container.appendChild(renderer.domElement);

const scene = new THREE.Scene();
scene.background = new THREE.Color(0x090c14);

const camera = new THREE.PerspectiveCamera(48, 16 / 9, 0.02, 200);
camera.position.set(0, 0, 0.05);

const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
controls.dampingFactor = 0.08;
controls.screenSpacePanning = true;
controls.rotateSpeed = 0.7;
controls.zoomSpeed = 1.0;
controls.panSpeed = 0.8;
controls.maxDistance = 40;
controls.minDistance = 0.05;

// Subtle reference floor grid & camera frustum group
const helperGroup = new THREE.Group();
scene.add(helperGroup);

let frustumLines = null;
let activeMesh = null;
let activePoints = null;
let activeMaterial = null;
let activePointsMaterial = null;

const textureLoader = new THREE.TextureLoader();

// ======================== SHADERS ========================
const MODE_MAP = {
  relight: 0,
  rgb: 1,
  normal: 2,
  clay: 3,
  depth: 4,
  seg: 5,
  err_depth: 6,
  err_normal: 7,
};

const VERT_MESH = /* glsl */ `
  varying vec2 vUv;
  varying float vDepthNorm;
  attribute float aDepthNorm;
  void main() {
    vUv = uv;
    vDepthNorm = aDepthNorm;
    gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
  }
`;

const VERT_POINTS = /* glsl */ `
  varying vec2 vUv;
  varying float vDepthNorm;
  attribute float aDepthNorm;
  uniform float uPointSize;
  void main() {
    vUv = uv;
    vDepthNorm = aDepthNorm;
    vec4 mvPos = modelViewMatrix * vec4(position, 1.0);
    gl_Position = projectionMatrix * mvPos;
    float dist = max(0.25, -mvPos.z);
    gl_PointSize = clamp(uPointSize * (2.6 / dist), 1.5, 22.0);
  }
`;

const FRAG_COMMON = /* glsl */ `
  precision highp float;
  varying vec2 vUv;
  varying float vDepthNorm;

  uniform sampler2D tRgb;
  uniform sampler2D tNormal;
  uniform sampler2D tSeg;
  uniform sampler2D tDepthVis;
  uniform sampler2D tErrDepth;
  uniform sampler2D tErrNormal;
  uniform int uMode;
  uniform vec3 uLightDir;
  uniform float uLightInt;
  uniform vec3 uSegColor;
  uniform int uSegIso;
  uniform vec2 uNormalShift;
  uniform vec2 uSegShift;
  uniform int uIsPoints;

  vec3 shadeWithNormal(vec3 baseCol, vec3 nTex, float specStrength) {
    vec3 N = normalize(nTex * 2.0 - 1.0);
    vec3 L = normalize(uLightDir);
    vec3 V = vec3(0.0, 0.0, 1.0);
    vec3 H = normalize(L + V);

    float diff = max(dot(N, L), 0.0);
    float hemi = 0.5 + 0.5 * N.y;
    float spec = pow(max(dot(N, H), 0.0), 28.0) * specStrength;
    float rim = pow(1.0 - max(dot(N, V), 0.0), 2.5) * 0.14;

    vec3 amb = mix(vec3(0.24, 0.27, 0.34), vec3(0.45, 0.48, 0.55), hemi);
    vec3 lit = baseCol * (amb * (1.0 - 0.35 * uLightInt) + vec3(1.05, 1.02, 0.96) * diff * (0.45 + 0.75 * uLightInt))
             + vec3(1.0, 0.98, 0.94) * spec * uLightInt
             + vec3(0.45, 0.72, 1.0) * rim * uLightInt;
    return lit;
  }

  void main() {
    if (uIsPoints == 1) {
      vec2 p = gl_PointCoord * 2.0 - 1.0;
      if (dot(p, p) > 1.0) discard;
    }

    vec2 uvN = clamp(vUv + uNormalShift, 0.001, 0.999);
    vec2 uvS = clamp(vUv + uSegShift, 0.001, 0.999);

    vec3 rgb = texture2D(tRgb, vUv).rgb;
    vec3 nrm = texture2D(tNormal, uvN).rgb;
    vec3 seg = texture2D(tSeg, uvS).rgb;

    vec3 col = rgb;
    if (uMode == 0) {
      col = shadeWithNormal(rgb, nrm, 0.22);
    } else if (uMode == 1) {
      col = rgb;
    } else if (uMode == 2) {
      col = nrm;
    } else if (uMode == 3) {
      col = shadeWithNormal(vec3(0.83, 0.85, 0.89), nrm, 0.34);
    } else if (uMode == 4) {
      col = texture2D(tDepthVis, vUv).rgb;
    } else if (uMode == 5) {
      col = mix(seg, shadeWithNormal(seg, nrm, 0.08), 0.35);
    } else if (uMode == 6) {
      col = texture2D(tErrDepth, vUv).rgb;
    } else if (uMode == 7) {
      col = texture2D(tErrNormal, vUv).rgb;
    }

    // Semantic class highlight / isolation
    if (uSegIso == 1) {
      float d = distance(seg, uSegColor);
      float mask = 1.0 - smoothstep(0.11, 0.22, d);
      vec3 dimmed = vec3(dot(col, vec3(0.299, 0.587, 0.114))) * 0.24;
      vec3 glow = mix(col, seg, 0.25) * 1.12;
      col = mix(dimmed, glow, mask);
    }

    gl_FragColor = vec4(col, 1.0);
  }
`;

// ======================== IMAGE / DEPTH DECODERS ========================
function loadImageEl(url) {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.crossOrigin = 'anonymous';
    img.onload = () => resolve(img);
    img.onerror = reject;
    img.src = url;
  });
}

function loadTex(url, isSRGB = true) {
  return new Promise((resolve, reject) => {
    textureLoader.load(
      url,
      (tex) => {
        tex.colorSpace = isSRGB ? THREE.SRGBColorSpace : THREE.NoColorSpace;
        tex.minFilter = THREE.LinearFilter;
        tex.magFilter = THREE.LinearFilter;
        tex.wrapS = THREE.ClampToEdgeWrapping;
        tex.wrapT = THREE.ClampToEdgeWrapping;
        resolve(tex);
      },
      undefined,
      reject
    );
  });
}

function getImagePixels(img) {
  const c = document.createElement('canvas');
  c.width = img.naturalWidth;
  c.height = img.naturalHeight;
  const ctx = c.getContext('2d', { willReadFrequently: true });
  ctx.drawImage(img, 0, 0);
  return { data: ctx.getImageData(0, 0, c.width, c.height).data, w: c.width, h: c.height };
}

function decodeDepthRG16(img, zMin, zMax) {
  const { data, w, h } = getImagePixels(img);
  const out = new Float32Array(w * h);
  const invMin = 1.0 / Math.max(zMin, 1e-4);
  const invMax = 1.0 / Math.max(zMax, zMin + 1e-4);
  const span = invMin - invMax;
  for (let i = 0; i < w * h; i++) {
    const r = data[i * 4];
    const g = data[i * 4 + 1];
    const u = (r * 256 + g) / 65535.0;
    const invZ = invMax + u * span;
    out[i] = 1.0 / Math.max(invZ, 1e-5);
  }
  return { depth: out, w, h };
}

// ======================== LOAD SCENE ASSETS ========================
async function getSceneBundle(s) {
  if (state.cache.has(s.id)) return state.cache.get(s.id);
  const base = `./assets/scenes/${s.id}`;
  const [
    tRgb, tNbNormal, tMogeNormal, tMarigoldNormal, tDsineNormal,
    tSeg, tErrDepth, tErrNormal,
    tNbDepthVis, tMogeDepthVis, tDpDepthVis, tDa3DepthVis,
    imgNbDepth, imgMogeDepth, imgDpDepth, imgDa3Depth,
    imgSeg, imgNbNorm
  ] = await Promise.all([
    loadTex(`${base}/rgb.jpg`, true),
    loadTex(`${base}/nb_normal.jpg`, false),
    loadTex(`${base}/moge2_normal.jpg`, false),
    loadTex(`${base}/marigold_normal.jpg`, false),
    loadTex(`${base}/dsine_normal.jpg`, false),
    loadTex(`${base}/nb_seg.png`, true),
    loadTex(`${base}/err_depth.jpg`, true),
    loadTex(`${base}/err_normal.jpg`, true),
    loadTex(`${base}/nb_depth_vis.jpg`, true),
    loadTex(`${base}/moge2_depth_vis.jpg`, true),
    loadTex(`${base}/depthpro_depth_vis.jpg`, true),
    loadTex(`${base}/da3_depth_vis.jpg`, true),
    loadImageEl(`${base}/nb_depth_16.png`),
    loadImageEl(`${base}/moge2_depth_16.png`),
    loadImageEl(`${base}/depthpro_depth_16.png`),
    loadImageEl(`${base}/da3_depth_16.png`),
    loadImageEl(`${base}/nb_seg.png`),
    loadImageEl(`${base}/nb_normal.jpg`),
  ]);

  const dmeta = s.depth_ranges;
  const depths = {
    nb3: decodeDepthRG16(imgNbDepth, dmeta.nb3[0], dmeta.nb3[1]),
    moge2: decodeDepthRG16(imgMogeDepth, dmeta.moge2[0], dmeta.moge2[1]),
    depthpro: decodeDepthRG16(imgDpDepth, dmeta.depthpro[0], dmeta.depthpro[1]),
    da3: decodeDepthRG16(imgDa3Depth, dmeta.da3[0], dmeta.da3[1]),
  };

  const bundle = {
    tRgb,
    normals: {
      nb3: tNbNormal,
      moge2: tMogeNormal,
      marigold: tMarigoldNormal,
      dsine: tDsineNormal,
    },
    depthVis: {
      nb3: tNbDepthVis,
      moge2: tMogeDepthVis,
      depthpro: tDpDepthVis,
      da3: tDa3DepthVis,
    },
    tSeg,
    tErrDepth,
    tErrNormal,
    depths,
    segPixels: getImagePixels(imgSeg),
    normPixels: getImagePixels(imgNbNorm),
  };
  state.cache.set(s.id, bundle);
  return bundle;
}

// ======================== BUILD 3D GEOMETRY ========================
function computeLightVec() {
  const az = (state.lightAzimuth * Math.PI) / 180;
  const el = (28 * Math.PI) / 180;
  return new THREE.Vector3(
    Math.sin(az) * Math.cos(el),
    Math.sin(el),
    Math.cos(az) * Math.cos(el)
  ).normalize();
}

function getShiftVec(s, kind) {
  if (!state.alignPanels) return new THREE.Vector2(0, 0);
  if (kind === 'normal' && state.normalSrc !== 'nb3') return new THREE.Vector2(0, 0);
  const sh = kind === 'normal' ? s.shifts.normal : (kind === 'seg' ? s.shifts.seg : s.shifts.depth);
  // Three.js UV origin is bottom-left (v increases upward), image y increases downward
  return new THREE.Vector2(sh[0] / s.panel_w, -sh[1] / s.panel_h);
}

function rebuildFrustum(fovXRad, aspect, nearZ, farZ) {
  if (frustumLines) {
    helperGroup.remove(frustumLines);
    frustumLines.geometry.dispose();
    frustumLines.material.dispose();
  }
  const tx = Math.tan(fovXRad * 0.5);
  const ty = tx / aspect;
  const d = Math.min(0.65, farZ * 0.35);
  const corners = [
    new THREE.Vector3(-tx * d, ty * d, -d),
    new THREE.Vector3(tx * d, ty * d, -d),
    new THREE.Vector3(tx * d, -ty * d, -d),
    new THREE.Vector3(-tx * d, -ty * d, -d),
  ];
  const o = new THREE.Vector3(0, 0, 0);
  const pts = [
    o, corners[0], o, corners[1], o, corners[2], o, corners[3],
    corners[0], corners[1], corners[1], corners[2], corners[2], corners[3], corners[3], corners[0],
  ];
  const geo = new THREE.BufferGeometry().setFromPoints(pts);
  const mat = new THREE.LineBasicMaterial({ color: 0x38bdf8, transparent: true, opacity: 0.48 });
  frustumLines = new THREE.LineSegments(geo, mat);
  frustumLines.visible = state.showFrustum;
  helperGroup.add(frustumLines);
}

async function rebuild3D(resetCam = false) {
  const s = state.data.scenes[state.sceneIdx];
  const bundle = await getSceneBundle(s);

  const depObj = bundle.depths[state.depthSrc];
  const dw = depObj.w, dh = depObj.h, depthArr = depObj.depth;
  state.curDepthMeters = depthArr;
  state.curDepthW = dw;
  state.curDepthH = dh;
  state.curSegPixels = bundle.segPixels.data;
  state.curSegW = bundle.segPixels.w;
  state.curSegH = bundle.segPixels.h;
  state.curNormalPixels = bundle.normPixels.data;
  state.curNormalW = bundle.normPixels.w;
  state.curNormalH = bundle.normPixels.h;

  const aspect = s.panel_w / s.panel_h;
  const fovXDeg = Math.min(92, Math.max(24, s.fov_x_deg || 62));
  const fovXRad = (fovXDeg * Math.PI) / 180;
  const tanHalfX = Math.tan(fovXRad * 0.5);
  const tanHalfY = tanHalfX / aspect;
  state.curFovXRad = fovXRad;
  state.curAspect = aspect;

  // Normalize world scale so median depth sits cleanly around ~2.6 world units
  const medZ = Math.max(0.15, s.median_depth_m || 2.0);
  const scaleToWorld = 2.6 / medZ;
  state.curScaleToWorld = scaleToWorld;
  state.curMedianZ = medZ;

  // Depth shift for NB3 if alignPanels enabled
  let dShiftX = 0, dShiftY = 0;
  if (state.depthSrc === 'nb3' && state.alignPanels) {
    dShiftX = (s.shifts.depth[0] / s.panel_w) * dw;
    dShiftY = (s.shifts.depth[1] / s.panel_h) * dh;
  }

  const gw = state.density;
  const gh = Math.round(gw / aspect);
  const numV = gw * gh;
  const positions = new Float32Array(numV * 3);
  const uvs = new Float32Array(numV * 2);
  const depthNorms = new Float32Array(numV);
  const zWorldGrid = new Float32Array(numV);

  const zRange = s.depth_ranges[state.depthSrc];
  const zLo = zRange[0], zHi = zRange[1];
  const relief = state.relief;

  for (let iy = 0; iy < gh; iy++) {
    const vImg = iy / (gh - 1);          // 0 top -> 1 bottom
    const vTex = 1.0 - vImg;             // Three.js UV 1 top -> 0 bottom
    const sy = Math.min(dh - 1, Math.max(0, Math.round(vImg * (dh - 1) + dShiftY)));
    for (let ix = 0; ix < gw; ix++) {
      const uImg = ix / (gw - 1);
      const sx = Math.min(dw - 1, Math.max(0, Math.round(uImg * (dw - 1) + dShiftX)));
      const idx = iy * gw + ix;
      const zRaw = depthArr[sy * dw + sx];

      // Apply relief exponent around median depth for natural perspective scaling
      const zRel = medZ * Math.pow(Math.max(zRaw / medZ, 0.05), relief);
      const zw = zRel * scaleToWorld;
      zWorldGrid[idx] = zw;

      const x = (uImg * 2.0 - 1.0) * tanHalfX * zw;
      const y = (1.0 - vImg * 2.0) * tanHalfY * zw;
      positions[idx * 3] = x;
      positions[idx * 3 + 1] = y;
      positions[idx * 3 + 2] = -zw;

      uvs[idx * 2] = uImg;
      uvs[idx * 2 + 1] = vTex;
      depthNorms[idx] = Math.min(1, Math.max(0, (zRaw - zLo) / Math.max(zHi - zLo, 1e-4)));
    }
  }

  // Build flying-pixel-culled triangle indices
  const maxTris = (gw - 1) * (gh - 1) * 2;
  const indices = new Uint32Array(maxTris * 3);
  let ptr = 0;
  const cut = state.edgeCut;

  for (let iy = 0; iy < gh - 1; iy++) {
    const row0 = iy * gw;
    const row1 = (iy + 1) * gw;
    for (let ix = 0; ix < gw - 1; ix++) {
      const a = row0 + ix;
      const b = row0 + ix + 1;
      const c = row1 + ix;
      const d = row1 + ix + 1;

      const za = zWorldGrid[a], zb = zWorldGrid[b], zc = zWorldGrid[c], zd = zWorldGrid[d];
      // Triangle 1: a, c, b
      const min1 = Math.min(za, zc, zb);
      const max1 = Math.max(za, zc, zb);
      if ((max1 - min1) / Math.max(min1, 1e-4) < cut) {
        indices[ptr++] = a; indices[ptr++] = c; indices[ptr++] = b;
      }
      // Triangle 2: b, c, d
      const min2 = Math.min(zb, zc, zd);
      const max2 = Math.max(zb, zc, zd);
      if ((max2 - min2) / Math.max(min2, 1e-4) < cut) {
        indices[ptr++] = b; indices[ptr++] = c; indices[ptr++] = d;
      }
    }
  }

  // Clean up old meshes
  if (activeMesh) {
    scene.remove(activeMesh);
    activeMesh.geometry.dispose();
    activeMesh = null;
  }
  if (activePoints) {
    scene.remove(activePoints);
    activePoints.geometry.dispose();
    activePoints = null;
  }

  const uniforms = {
    tRgb: { value: bundle.tRgb },
    tNormal: { value: bundle.normals[state.normalSrc] },
    tSeg: { value: bundle.tSeg },
    tDepthVis: { value: bundle.depthVis[state.depthSrc] },
    tErrDepth: { value: bundle.tErrDepth },
    tErrNormal: { value: bundle.tErrNormal },
    uMode: { value: MODE_MAP[state.shaderMode] },
    uLightDir: { value: computeLightVec() },
    uLightInt: { value: state.lightIntensity },
    uSegColor: { value: state.selectedSegColor.clone() },
    uSegIso: { value: state.segIsoActive ? 1 : 0 },
    uNormalShift: { value: getShiftVec(s, 'normal') },
    uSegShift: { value: getShiftVec(s, 'seg') },
    uPointSize: { value: state.pointSize },
    uIsPoints: { value: 0 },
  };

  if (activeMaterial) activeMaterial.dispose();
  if (activePointsMaterial) activePointsMaterial.dispose();

  activeMaterial = new THREE.ShaderMaterial({
    vertexShader: VERT_MESH,
    fragmentShader: FRAG_COMMON,
    uniforms,
    side: THREE.DoubleSide,
  });

  const ptUniforms = THREE.UniformsUtils.clone(uniforms);
  ptUniforms.tRgb.value = bundle.tRgb;
  ptUniforms.tNormal.value = bundle.normals[state.normalSrc];
  ptUniforms.tSeg.value = bundle.tSeg;
  ptUniforms.tDepthVis.value = bundle.depthVis[state.depthSrc];
  ptUniforms.tErrDepth.value = bundle.tErrDepth;
  ptUniforms.tErrNormal.value = bundle.tErrNormal;
  ptUniforms.uIsPoints.value = 1;

  activePointsMaterial = new THREE.ShaderMaterial({
    vertexShader: VERT_POINTS,
    fragmentShader: FRAG_COMMON,
    uniforms: ptUniforms,
  });

  const meshGeo = new THREE.BufferGeometry();
  meshGeo.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  meshGeo.setAttribute('uv', new THREE.BufferAttribute(uvs, 2));
  meshGeo.setAttribute('aDepthNorm', new THREE.BufferAttribute(depthNorms, 1));
  meshGeo.setIndex(new THREE.BufferAttribute(indices.subarray(0, ptr), 1));
  meshGeo.computeBoundingSphere();

  activeMesh = new THREE.Mesh(meshGeo, activeMaterial);
  activeMesh.visible = state.geomMode === 'mesh';
  scene.add(activeMesh);

  const ptGeo = new THREE.BufferGeometry();
  ptGeo.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  ptGeo.setAttribute('uv', new THREE.BufferAttribute(uvs, 2));
  ptGeo.setAttribute('aDepthNorm', new THREE.BufferAttribute(depthNorms, 1));
  ptGeo.computeBoundingSphere();

  activePoints = new THREE.Points(ptGeo, activePointsMaterial);
  activePoints.visible = state.geomMode === 'points';
  scene.add(activePoints);

  rebuildFrustum(fovXRad, aspect, 0.2, 2.6);

  if (resetCam) {
    setCameraPreset('orig', false);
  }
}

function syncShaderUniforms() {
  const s = state.data?.scenes[state.sceneIdx];
  const bundle = s ? state.cache.get(s.id) : null;
  for (const mat of [activeMaterial, activePointsMaterial]) {
    if (!mat) continue;
    mat.uniforms.uMode.value = MODE_MAP[state.shaderMode];
    mat.uniforms.uLightDir.value.copy(computeLightVec());
    mat.uniforms.uLightInt.value = state.lightIntensity;
    mat.uniforms.uSegColor.value.copy(state.selectedSegColor);
    mat.uniforms.uSegIso.value = state.segIsoActive ? 1 : 0;
    mat.uniforms.uPointSize.value = state.pointSize;
    if (s && bundle) {
      mat.uniforms.tNormal.value = bundle.normals[state.normalSrc];
      mat.uniforms.tDepthVis.value = bundle.depthVis[state.depthSrc];
      mat.uniforms.uNormalShift.value.copy(getShiftVec(s, 'normal'));
      mat.uniforms.uSegShift.value.copy(getShiftVec(s, 'seg'));
    }
  }
  if (activeMesh) activeMesh.visible = state.geomMode === 'mesh';
  if (activePoints) activePoints.visible = state.geomMode === 'points';
  if (frustumLines) frustumLines.visible = state.showFrustum;
}

// ======================== CAMERA PRESETS ========================
function setCameraPreset(preset, animate = true) {
  const target = new THREE.Vector3(0, 0, -2.55);
  let pos = new THREE.Vector3(0, 0, 0.08);
  if (preset === 'orig') {
    pos.set(0, 0.02, 0.08);
  } else if (preset === 'left') {
    pos.set(-1.65, 0.25, -0.35);
  } else if (preset === 'right') {
    pos.set(1.65, 0.25, -0.35);
  } else if (preset === 'top') {
    pos.set(0, 2.7, -1.0);
  } else if (preset === 'side') {
    pos.set(2.85, 0.15, -2.45);
  }

  if (!animate) {
    camera.position.copy(pos);
    controls.target.copy(target);
    controls.update();
    state.camAnim = null;
  } else {
    state.camAnim = {
      startPos: camera.position.clone(),
      endPos: pos,
      startTgt: controls.target.clone(),
      endTgt: target,
      t: 0,
    };
  }
}

// ======================== RAYCAST PROBE & SEMANTIC CLICK ========================
const raycaster = new THREE.Raycaster();
const pointer = new THREE.Vector2();

function sampleAtIntersection(hit) {
  if (!hit || !hit.uv) return null;
  const u = Math.min(0.999, Math.max(0, hit.uv.x));
  const vImg = Math.min(0.999, Math.max(0, 1.0 - hit.uv.y));

  // Depth in meters
  const dx = Math.floor(u * state.curDepthW);
  const dy = Math.floor(vImg * state.curDepthH);
  const zm = state.curDepthMeters ? state.curDepthMeters[dy * state.curDepthW + dx] : 0;

  // Normal
  const nx = Math.floor(u * state.curNormalW);
  const ny = Math.floor(vImg * state.curNormalH);
  let nv = [0, 0, 1];
  if (state.curNormalPixels) {
    const i = (ny * state.curNormalW + nx) * 4;
    nv = [
      (state.curNormalPixels[i] / 255) * 2 - 1,
      (state.curNormalPixels[i + 1] / 255) * 2 - 1,
      (state.curNormalPixels[i + 2] / 255) * 2 - 1,
    ];
    const len = Math.hypot(nv[0], nv[1], nv[2]) || 1;
    nv = nv.map((x) => x / len);
  }

  // Seg color
  const sx = Math.floor(u * state.curSegW);
  const sy = Math.floor(vImg * state.curSegH);
  let segRGB = [0, 0, 0];
  if (state.curSegPixels) {
    const i = (sy * state.curSegW + sx) * 4;
    segRGB = [
      state.curSegPixels[i] / 255,
      state.curSegPixels[i + 1] / 255,
      state.curSegPixels[i + 2] / 255,
    ];
  }
  return { zm, nv, segRGB };
}

let pointerDownPos = { x: 0, y: 0 };
renderer.domElement.addEventListener('pointerdown', (e) => {
  pointerDownPos = { x: e.clientX, y: e.clientY };
});

renderer.domElement.addEventListener('pointermove', (e) => {
  if (!activeMesh || !state.data) return;
  const rect = renderer.domElement.getBoundingClientRect();
  pointer.x = ((e.clientX - rect.left) / rect.width) * 2 - 1;
  pointer.y = -((e.clientY - rect.top) / rect.height) * 2 + 1;
  raycaster.setFromCamera(pointer, camera);
  const hits = raycaster.intersectObject(activeMesh, false);
  if (hits.length > 0) {
    const info = sampleAtIntersection(hits[0]);
    if (info) {
      document.getElementById('hud-depth').textContent = `${info.zm.toFixed(2)} m`;
      document.getElementById('hud-normal').textContent = `(${info.nv[0].toFixed(2)}, ${info.nv[1].toFixed(2)}, ${info.nv[2].toFixed(2)})`;
    }
  }
});

renderer.domElement.addEventListener('pointerup', (e) => {
  const dist = Math.hypot(e.clientX - pointerDownPos.x, e.clientY - pointerDownPos.y);
  if (dist > 4 || e.button !== 0 || !activeMesh) return;
  const rect = renderer.domElement.getBoundingClientRect();
  pointer.x = ((e.clientX - rect.left) / rect.width) * 2 - 1;
  pointer.y = -((e.clientY - rect.top) / rect.height) * 2 + 1;
  raycaster.setFromCamera(pointer, camera);
  const hits = raycaster.intersectObject(activeMesh, false);
  if (hits.length > 0) {
    const info = sampleAtIntersection(hits[0]);
    if (info && (state.shaderMode === 'seg' || state.segIsoActive)) {
      state.selectedSegColor.set(info.segRGB[0], info.segRGB[1], info.segRGB[2]);
      state.segIsoActive = true;
      document.getElementById('chk-seg-iso').checked = true;
      const hex = '#' + info.segRGB.map((c) => Math.round(c * 255).toString(16).padStart(2, '0')).join('');
      document.getElementById('hud-seg').innerHTML = `<span style="display:inline-block;width:10px;height:10px;border-radius:2px;background:${hex};margin-right:5px;vertical-align:middle;"></span>${hex} (双击取消)`;
      syncShaderUniforms();
    }
  }
});

renderer.domElement.addEventListener('dblclick', () => {
  state.segIsoActive = false;
  document.getElementById('chk-seg-iso').checked = false;
  document.getElementById('hud-seg').textContent = '点击3D物体高亮';
  syncShaderUniforms();
});

// ======================== KEYBOARD & FLY LOOP ========================
window.addEventListener('keydown', (e) => {
  if (['INPUT', 'SELECT', 'TEXTAREA'].includes(document.activeElement?.tagName)) return;
  const k = e.key.toLowerCase();
  state.keys.add(k);
  if (k === 'r') {
    state.swayActive = false;
    document.getElementById('btn-sway').classList.remove('active');
    setCameraPreset('orig', true);
  } else if (k === ' ') {
    e.preventDefault();
    state.swayActive = !state.swayActive;
    document.getElementById('btn-sway').classList.toggle('active', state.swayActive);
  } else if (['1', '2', '3', '4'].includes(k)) {
    const map = { '1': 'nb3', '2': 'moge2', '3': 'depthpro', '4': 'da3' };
    selectDepthSource(map[k]);
  }
});

window.addEventListener('keyup', (e) => {
  state.keys.delete(e.key.toLowerCase());
});

const clock = new THREE.Clock();
const tmpFwd = new THREE.Vector3();
const tmpRight = new THREE.Vector3();
const tmpUp = new THREE.Vector3(0, 1, 0);

function animate() {
  requestAnimationFrame(animate);
  const dt = Math.min(clock.getDelta(), 0.05);

  // Smooth preset transition
  if (state.camAnim) {
    state.camAnim.t = Math.min(1, state.camAnim.t + dt * 3.0);
    const e = 1 - Math.pow(1 - state.camAnim.t, 3);
    camera.position.lerpVectors(state.camAnim.startPos, state.camAnim.endPos, e);
    controls.target.lerpVectors(state.camAnim.startTgt, state.camAnim.endTgt, e);
    if (state.camAnim.t >= 1) state.camAnim = null;
  }

  // Gentle parallax sway
  if (state.swayActive && !state.camAnim) {
    state.swayTime += dt;
    const x = Math.sin(state.swayTime * 0.75) * 0.62;
    const y = Math.sin(state.swayTime * 0.42) * 0.16;
    const z = 0.08 + (1 - Math.cos(state.swayTime * 0.75)) * 0.12;
    camera.position.lerp(new THREE.Vector3(x, y, z), 0.08);
    controls.target.lerp(new THREE.Vector3(0, 0, -2.55), 0.08);
  }

  // WASD + Q/E Free-Fly movement
  if (state.keys.size > 0) {
    const speed = (state.keys.has('shift') ? 4.2 : 1.8) * dt;
    camera.getWorldDirection(tmpFwd);
    tmpRight.crossVectors(tmpFwd, tmpUp).normalize();
    const move = new THREE.Vector3();
    if (state.keys.has('w') || state.keys.has('arrowup')) move.addScaledVector(tmpFwd, speed);
    if (state.keys.has('s') || state.keys.has('arrowdown')) move.addScaledVector(tmpFwd, -speed);
    if (state.keys.has('d') || state.keys.has('arrowright')) move.addScaledVector(tmpRight, speed);
    if (state.keys.has('a') || state.keys.has('arrowleft')) move.addScaledVector(tmpRight, -speed);
    if (state.keys.has('e')) move.addScaledVector(tmpUp, speed);
    if (state.keys.has('q')) move.addScaledVector(tmpUp, -speed);
    if (move.lengthSq() > 0) {
      state.swayActive = false;
      state.camAnim = null;
      camera.position.add(move);
      controls.target.add(move);
    }
  }

  controls.update();
  renderer.render(scene, camera);
}

function handleResize() {
  const w = container.clientWidth;
  const h = container.clientHeight;
  if (w > 0 && h > 0) {
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
    renderer.setSize(w, h);
  }
}
window.addEventListener('resize', handleResize);

// ======================== UI WIRING ========================
function setLoading(show, text = '正在加载 3D 场景...') {
  const el = document.getElementById('loading-overlay');
  document.getElementById('loading-text').textContent = text;
  el.classList.toggle('show', show);
}

function renderSidebar() {
  const list = document.getElementById('scene-list');
  list.innerHTML = '';
  const catLabel = { hoi: '手物', indoor: '室内', outdoor: '室外' };
  state.data.scenes.forEach((s, idx) => {
    if (state.catFilter !== 'all' && s.category !== state.catFilter) return;
    const card = document.createElement('div');
    card.className = 'scene-card' + (idx === state.sceneIdx ? ' active' : '');
    card.innerHTML = `
      <img class="scene-thumb" src="./assets/scenes/${s.id}/thumb.jpg" alt="${s.title}" />
      <div class="scene-meta">
        <div class="scene-name">${s.title_zh}</div>
        <div class="scene-sub">
          <span class="badge-mini badge-cat-${s.category}">${catLabel[s.category]}</span>
          ${s.has_8k ? '<span class="badge-mini badge-8k">8K</span>' : '<span class="badge-mini">2K</span>'}
          <span class="badge-mini">ρ=${s.metrics.depth_spearman.toFixed(2)}</span>
          <span class="badge-mini">${s.metrics.normal_mean_deg.toFixed(1)}°</span>
        </div>
      </div>
    `;
    card.onclick = () => selectScene(idx);
    list.appendChild(card);
  });
}

function renderInspectorMetrics(s) {
  const m = s.metrics;
  const clsRho = m.depth_spearman >= 0.92 ? 'good' : (m.depth_spearman >= 0.80 ? 'warn' : 'bad');
  const clsNorm = m.normal_mean_deg <= 16 ? 'good' : (m.normal_mean_deg <= 26 ? 'warn' : 'bad');
  const clsSelf = m.nb_depth_normal_self_deg <= 20 ? 'good' : (m.nb_depth_normal_self_deg <= 32 ? 'warn' : 'bad');
  const clsAbs = m.depth_absrel <= 0.14 ? 'good' : (m.depth_absrel <= 0.25 ? 'warn' : 'bad');

  document.getElementById('inspector-metrics').innerHTML = `
    <div class="metric-chip"><div class="k">深度 Spearman ρ</div><div class="v ${clsRho}">${m.depth_spearman.toFixed(3)}</div></div>
    <div class="metric-chip"><div class="k">深度 AbsRel (对齐)</div><div class="v ${clsAbs}">${m.depth_absrel.toFixed(3)}</div></div>
    <div class="metric-chip"><div class="k">法线均值误差</div><div class="v ${clsNorm}">${m.normal_mean_deg.toFixed(1)}°</div></div>
    <div class="metric-chip"><div class="k">深度-法线自洽</div><div class="v ${clsSelf}">${m.nb_depth_normal_self_deg.toFixed(1)}°</div></div>
  `;

  const base = `./assets/scenes/${s.id}`;
  document.getElementById('quad-mini').innerHTML = `
    <img src="${base}/rgb.jpg" title="照片 RGB" data-m="relight" />
    <img src="${base}/nb_normal.jpg" title="NB3 法线" data-m="normal" />
    <img src="${base}/nb_depth_vis.jpg" title="NB3 深度" data-m="depth" />
    <img src="${base}/nb_seg.png" title="NB3 语义分割" data-m="seg" />
  `;
  document.querySelectorAll('#quad-mini img').forEach((im) => {
    im.onclick = () => selectShaderMode(im.dataset.m);
  });
  document.getElementById('hud-scene-name').textContent = `${s.title_zh} (${s.id})`;
}

async function selectScene(idx) {
  state.sceneIdx = idx;
  state.segIsoActive = false;
  document.getElementById('chk-seg-iso').checked = false;
  document.getElementById('hud-seg').textContent = '点击3D物体高亮';
  renderSidebar();
  const s = state.data.scenes[idx];
  setLoading(true, `正在构建 3D 场景: ${s.title_zh}...`);
  try {
    await rebuild3D(true);
    renderInspectorMetrics(s);
  } finally {
    setLoading(false);
  }
}

async function selectDepthSource(src) {
  state.depthSrc = src;
  document.querySelectorAll('#depth-source-bar .src-btn').forEach((b) => {
    b.classList.toggle('active', b.dataset.src === src);
  });
  setLoading(true, `切换几何源: ${src.toUpperCase()}...`);
  try {
    await rebuild3D(false);
  } finally {
    setLoading(false);
  }
}

function selectShaderMode(mode) {
  state.shaderMode = mode;
  document.querySelectorAll('#shader-modes .seg-btn').forEach((b) => {
    b.classList.toggle('active', b.dataset.mode === mode);
  });
  syncShaderUniforms();
}

// ======================== BENCHMARK TAB ========================
function renderBenchmarkTab() {
  const { summary, scenes } = state.data;
  document.getElementById('verdict-summary').innerHTML = summary.verdict_html;

  // KPI cards
  document.getElementById('kpi-grid').innerHTML = summary.kpis.map((k) => `
    <div class="kpi-card">
      <div class="label">${k.label}</div>
      <div class="big" style="color:${k.color || 'var(--accent)'}">${k.value}</div>
      <div class="sub">${k.sub}</div>
    </div>
  `).join('');

  // Scene selector
  const sel = document.getElementById('bench-scene-select');
  sel.innerHTML = scenes.map((s, i) => `<option value="${i}">${s.title_zh} (${s.id} · ${s.category})</option>`).join('');
  sel.onchange = updateBenchCompare;
  document.getElementById('bench-modality-select').onchange = updateBenchCompare;
  document.getElementById('bench-wipe-right').onchange = updateBenchCompare;

  // Charts
  const chartsEl = document.getElementById('charts-row');
  chartsEl.innerHTML = summary.charts.map((c) => `
    <div>
      <div style="font-size:12px;color:var(--text-muted);margin-bottom:6px;">${c.title}</div>
      <img class="chart-img" src="./assets/charts/${c.file}" alt="${c.title}" />
    </div>
  `).join('');

  // Table
  const tbody = document.getElementById('bench-tbody');
  tbody.innerHTML = scenes.map((s, i) => {
    const m = s.metrics;
    return `
      <tr style="cursor:pointer;" data-idx="${i}">
        <td><strong>${s.title_zh}</strong> <span style="color:var(--text-dim);font-size:11px;">(${s.id})</span></td>
        <td><span class="badge-mini badge-cat-${s.category}">${s.category}</span></td>
        <td class="mono">${m.depth_spearman.toFixed(3)}</td>
        <td class="mono">${m.depth_absrel.toFixed(3)}</td>
        <td class="mono">${(m.depth_delta1 * 100).toFixed(1)}%</td>
        <td class="mono">${m.normal_mean_deg.toFixed(1)}°</td>
        <td class="mono">${(m.normal_acc225 * 100).toFixed(1)}%</td>
        <td class="mono">${m.nb_depth_normal_self_deg.toFixed(1)}° <span style="color:var(--text-dim)">(MoGe2: ${m.moge2_depth_normal_self_deg.toFixed(1)}°)</span></td>
        <td class="mono">${m.unit_err_mean.toFixed(3)}</td>
        <td class="mono">D:(${s.shifts.depth[0]},${s.shifts.depth[1]})</td>
        <td class="mono">${m.raw_aspect_ratio_warp ? m.raw_aspect_ratio_warp.toFixed(2) : '—'}</td>
      </tr>
    `;
  }).join('');

  tbody.querySelectorAll('tr').forEach((tr) => {
    tr.onclick = () => {
      switchTab('3d');
      selectScene(Number(tr.dataset.idx));
    };
  });

  initWipeSlider();
  updateBenchCompare();
}

function updateBenchCompare() {
  const idx = Number(document.getElementById('bench-scene-select').value);
  const mod = document.getElementById('bench-modality-select').value;
  const rightSel = document.getElementById('bench-wipe-right');

  // Auto-switch right option if modality doesn't match
  if (mod === 'depth' && ['marigold', 'dsine'].includes(rightSel.value)) rightSel.value = 'moge2';
  if (mod === 'normal' && ['depthpro', 'da3'].includes(rightSel.value)) rightSel.value = 'marigold';

  const s = state.data.scenes[idx];
  const base = `./assets/scenes/${s.id}`;
  const rightKey = rightSel.value;

  const leftSrc = mod === 'depth' ? `${base}/nb_depth_vis.jpg` : `${base}/nb_normal.jpg`;
  const rightMap = {
    moge2: mod === 'depth' ? `${base}/moge2_depth_vis.jpg` : `${base}/moge2_normal.jpg`,
    depthpro: `${base}/depthpro_depth_vis.jpg`,
    da3: `${base}/da3_depth_vis.jpg`,
    marigold: `${base}/marigold_normal.jpg`,
    dsine: `${base}/dsine_normal.jpg`,
  };
  const labelMap = {
    moge2: 'MoGe-2 (SOTA)', depthpro: 'Apple Depth Pro', da3: 'Depth Anything 3',
    marigold: 'Marigold Normals v1.1', dsine: 'DSINE',
  };

  const box = document.getElementById('wipe-box');
  box.style.aspectRatio = `${s.panel_w} / ${s.panel_h}`;
  box.style.maxWidth = s.panel_w >= s.panel_h ? '780px' : '460px';
  document.getElementById('wipe-img-left').src = leftSrc;
  document.getElementById('wipe-img-right').src = rightMap[rightKey];
  setTimeout(() => {
    const w = box.getBoundingClientRect().width;
    if (w > 0) document.getElementById('wipe-img-left').style.width = `${w}px`;
  }, 30);
  document.getElementById('wipe-tag-left').textContent = `Nano Banana 3 (${mod === 'depth' ? 'Depth' : 'Normal'})`;
  document.getElementById('wipe-tag-right').textContent = labelMap[rightKey];

  const tiles = mod === 'depth' ? [
    { img: `${base}/rgb.jpg`, title: 'NB3 原图面板', sub: `${s.panel_w}×${s.panel_h}` },
    { img: `${base}/nb_depth_vis.jpg`, title: 'Nano Banana 3 深度', sub: `ρ=${s.metrics.depth_spearman.toFixed(3)} · AbsRel=${s.metrics.depth_absrel.toFixed(3)}` },
    { img: `${base}/moge2_depth_vis.jpg`, title: 'MoGe-2 (SOTA Metric)', sub: `FOV=${s.fov_x_deg.toFixed(1)}°` },
    { img: `${base}/depthpro_depth_vis.jpg`, title: 'Apple Depth Pro', sub: `边界锐利 SOTA` },
    { img: `${base}/da3_depth_vis.jpg`, title: 'Depth Anything 3', sub: `DA3-Large` },
    { img: `${base}/err_depth.jpg`, title: 'NB3 深度误差热图', sub: `越亮误差越大 (0~40%)` },
    { img: `${base}/nb_seg.png`, title: 'NB3 语义分割', sub: `偏移(${s.shifts.seg[0]},${s.shifts.seg[1]})px` },
    { img: `${base}/raw_preview.jpg`, title: '真实原始拍摄原图', sub: `拉伸比 sx/sy=${s.metrics.raw_aspect_ratio_warp ? s.metrics.raw_aspect_ratio_warp.toFixed(2) : 'N/A'}` },
  ] : [
    { img: `${base}/rgb.jpg`, title: 'NB3 原图面板', sub: `${s.panel_w}×${s.panel_h}` },
    { img: `${base}/nb_normal.jpg`, title: 'Nano Banana 3 法线', sub: `均角误差 ${s.metrics.normal_mean_deg.toFixed(1)}°` },
    { img: `${base}/moge2_normal.jpg`, title: 'MoGe-2 法线 (ViT)', sub: `3D几何自洽 ${s.metrics.moge2_depth_normal_self_deg.toFixed(1)}°` },
    { img: `${base}/marigold_normal.jpg`, title: 'Marigold Normals v1.1', sub: `扩散先验 SOTA` },
    { img: `${base}/dsine_normal.jpg`, title: 'DSINE 法线', sub: `确定性回归 SOTA` },
    { img: `${base}/err_normal.jpg`, title: 'NB3 法线角度误差热图', sub: `0°(黑) → 60°(亮黄)` },
    { img: `${base}/nb_depth_vis.jpg`, title: 'NB3 深度图 (自洽参考)', sub: `深度-法线自洽 ${s.metrics.nb_depth_normal_self_deg.toFixed(1)}°` },
    { img: `${base}/raw_preview.jpg`, title: '真实原始拍摄原图', sub: `原图比例 ${s.raw_aspect}` },
  ];

  document.getElementById('compare-grid').innerHTML = tiles.map((t) => `
    <div class="compare-tile">
      <img src="${t.img}" alt="${t.title}" />
      <div class="cap"><strong>${t.title}</strong><span>${t.sub}</span></div>
    </div>
  `).join('');
}

function initWipeSlider() {
  const box = document.getElementById('wipe-box');
  const overlay = document.getElementById('wipe-overlay');
  const leftImg = document.getElementById('wipe-img-left');
  let dragging = false;

  const updateWipe = (clientX) => {
    const rect = box.getBoundingClientRect();
    const pct = Math.min(0.98, Math.max(0.02, (clientX - rect.left) / rect.width));
    overlay.style.width = `${pct * 100}%`;
    leftImg.style.width = `${rect.width}px`;
  };
  const syncWidth = () => {
    const rect = box.getBoundingClientRect();
    if (rect.width > 0) leftImg.style.width = `${rect.width}px`;
  };
  window.addEventListener('resize', syncWidth);
  setTimeout(syncWidth, 120);

  box.addEventListener('pointerdown', (e) => { dragging = true; updateWipe(e.clientX); });
  window.addEventListener('pointermove', (e) => { if (dragging) updateWipe(e.clientX); });
  window.addEventListener('pointerup', () => { dragging = false; });
}

function switchTab(tab) {
  document.querySelectorAll('.nav-tab').forEach((b) => b.classList.toggle('active', b.dataset.tab === tab));
  document.getElementById('view-3d').classList.toggle('active', tab === '3d');
  document.getElementById('view-bench').classList.toggle('active', tab === 'bench');
  const gtView = document.getElementById('view-gtvideo');
  if (gtView) gtView.classList.toggle('active', tab === 'gtvideo');
  if (tab === '3d') setTimeout(handleResize, 30);
  if (tab === 'bench') {
    const box = document.getElementById('wipe-box');
    const leftImg = document.getElementById('wipe-img-left');
    setTimeout(() => { leftImg.style.width = `${box.getBoundingClientRect().width}px`; }, 40);
  }
}

// ======================== TAB 3: GT VIDEO BENCHMARK ========================
const GT_LABELS = {
  nb3_single: 'NB3 Single (1f)',
  nb3_multiref10: 'NB3 MultiRef (10f)',
  nb3_anchored10: 'NB3 MultiRef+Anchor',
  moge2: 'MoGe-2 (Metric)',
  depthpro: 'Depth Pro (Metric)',
  da3_mono: 'DA3 Mono-L (1f)',
  da3_l11_single: 'DA3-L v1.1 (1f)',
  da3_l11_mv10: 'DA3-L v1.1 (10f MV)',
};
const GT_ORDER = ['nb3_single', 'nb3_multiref10', 'nb3_anchored10', 'moge2', 'depthpro', 'da3_mono', 'da3_l11_single', 'da3_l11_mv10'];

function renderGtVideoTab(gtData) {
  if (!gtData) return;
  const kpis = [
    { label: '10帧RGB参考 · 手部误差降幅', value: '-19.3%', sub: 'DexYCB Hand: 0.176 → 0.142 (s03 降 33.8%)', color: '#fbbf24' },
    { label: '10帧+首帧锚点 · 时序闪烁降幅', value: '-68.9%', sub: 'OPW: 0.149 → 0.046 (逼平 DA3-MV10 0.045)', color: '#34d399' },
    { label: 'TUM 移动环拍 · 10帧参考收益', value: '96.1%', sub: 'Global δ1: 90.9% → 96.1% (OPW -37%)', color: '#38bdf8' },
    { label: 'TUM 干净真值 · SOTA 标杆', value: '1.91%', sub: 'DA3-L v1.1 10f MV (0.62s/10帧, Global 2.2%)', color: '#818cf8' },
    { label: 'NB3 独立出图 · 边缘与对齐', value: '0.701', sub: 'Edge F1 领先 SOTA (+0.14), 像素偏移 0.0px', color: '#f472b6' },
    { label: 'DexYCB 手+物前景 · 第一梯队', value: '0.076', sub: 'Depth Pro (0.076) / MoGe-2 (0.078) vs NB3-10f (0.109)', color: '#06b6d4' },
  ];
  document.getElementById('gt-kpi-grid').innerHTML = kpis.map((k) => `
    <div class="kpi-card">
      <div class="label">${k.label}</div>
      <div class="big" style="color:${k.color}">${k.value}</div>
      <div class="sub">${k.sub}</div>
    </div>
  `).join('');

  const fmt = (v, digits = 4, suf = '') => (v === null || v === undefined ? '—' : `${Number(v).toFixed(digits)}${suf}`);
  const renderTable = (mode) => {
    const src = mode === 'overall' ? gtData.summary : gtData.by_seq[mode].models;
    const tbody = document.getElementById('gt-bench-tbody');
    tbody.innerHTML = GT_ORDER.filter((m) => src[m]).map((m) => {
      const r = src[m];
      const isNb = m.startsWith('nb3_');
      const badge = isNb ? '<span class="badge-mini badge-cat-hoi">NB3</span>' : '<span class="badge-mini badge-cat-indoor">SOTA</span>';
      return `
        <tr>
          <td>${badge} <strong>${GT_LABELS[m]}</strong></td>
          <td class="mono">${fmt(r.pf_absrel, 4)}</td>
          <td class="mono">${fmt(r.pf_medrel, 4)}</td>
          <td class="mono">${fmt(r.pf_gamma_absrel, 4)}</td>
          <td class="mono">${fmt(r.pf_spearman, 3)}</td>
          <td class="mono">${fmt(r.glob_absrel, 4)}</td>
          <td class="mono">${r.glob_delta1 != null ? (r.glob_delta1 * 100).toFixed(1) + '%' : '—'}</td>
          <td class="mono">${fmt(r.opw_flicker, 4)}</td>
          <td class="mono">${fmt(r.scale_cv_pct, 1, '%')}</td>
          <td class="mono">${fmt(r.static_bg_std_mm, 1, ' mm')}</td>
          <td class="mono">${fmt(r.ho_absrel, 4)}</td>
          <td class="mono">${fmt(r.edge_f1, 3)}</td>
          <td class="mono">${fmt(r.shift_px_mean, 2)}</td>
        </tr>
      `;
    }).join('');
  };

  const sel = document.getElementById('gt-seq-select');
  sel.onchange = () => renderTable(sel.value);
  renderTable('overall');
}

// ======================== BOOTSTRAP ========================
async function init() {
  // Bind static UI controls
  document.querySelectorAll('.nav-tab').forEach((b) => {
    b.onclick = () => switchTab(b.dataset.tab);
  });

  document.querySelectorAll('#cat-pills .cat-pill').forEach((b) => {
    b.onclick = () => {
      state.catFilter = b.dataset.cat;
      document.querySelectorAll('#cat-pills .cat-pill').forEach((x) => x.classList.toggle('active', x === b));
      renderSidebar();
    };
  });

  document.querySelectorAll('#depth-source-bar .src-btn').forEach((b) => {
    b.onclick = () => selectDepthSource(b.dataset.src);
  });

  document.querySelectorAll('#shader-modes .seg-btn').forEach((b) => {
    b.onclick = () => selectShaderMode(b.dataset.mode);
  });

  document.querySelectorAll('#normal-sources .seg-btn').forEach((b) => {
    b.onclick = () => {
      state.normalSrc = b.dataset.nsrc;
      document.querySelectorAll('#normal-sources .seg-btn').forEach((x) => x.classList.toggle('active', x === b));
      syncShaderUniforms();
    };
  });

  document.querySelectorAll('#geom-modes .seg-btn').forEach((b) => {
    b.onclick = () => {
      state.geomMode = b.dataset.geom;
      document.querySelectorAll('#geom-modes .seg-btn').forEach((x) => x.classList.toggle('active', x === b));
      document.getElementById('row-ptsize').style.display = state.geomMode === 'points' ? 'flex' : 'none';
      syncShaderUniforms();
    };
  });

  document.querySelectorAll('.cam-presets .preset-btn').forEach((b) => {
    b.onclick = () => {
      const p = b.dataset.cam;
      if (p === 'sway') {
        state.swayActive = !state.swayActive;
        b.classList.toggle('active', state.swayActive);
      } else {
        state.swayActive = false;
        document.querySelectorAll('.cam-presets .preset-btn').forEach((x) => x.classList.toggle('active', x === b));
        setCameraPreset(p, true);
      }
    };
  });

  document.getElementById('sl-relief').oninput = (e) => {
    state.relief = parseFloat(e.target.value);
    document.getElementById('val-relief').textContent = `${state.relief.toFixed(2)}×`;
    rebuild3D(false);
  };
  document.getElementById('sl-edgecut').oninput = (e) => {
    state.edgeCut = parseFloat(e.target.value);
    document.getElementById('val-edgecut').textContent = state.edgeCut.toFixed(2);
    rebuild3D(false);
  };
  document.getElementById('sl-density').onchange = (e) => {
    state.density = parseInt(e.target.value, 10);
    document.getElementById('val-density').textContent = `${state.density}px`;
    rebuild3D(false);
  };
  document.getElementById('sl-density').oninput = (e) => {
    document.getElementById('val-density').textContent = `${e.target.value}px`;
  };
  document.getElementById('sl-ptsize').oninput = (e) => {
    state.pointSize = parseFloat(e.target.value);
    document.getElementById('val-ptsize').textContent = state.pointSize.toFixed(1);
    syncShaderUniforms();
  };
  document.getElementById('sl-light').oninput = (e) => {
    state.lightAzimuth = parseFloat(e.target.value);
    document.getElementById('val-light').textContent = `${state.lightAzimuth}°`;
    syncShaderUniforms();
  };
  document.getElementById('sl-lightint').oninput = (e) => {
    state.lightIntensity = parseFloat(e.target.value);
    document.getElementById('val-lightint').textContent = state.lightIntensity.toFixed(2);
    syncShaderUniforms();
  };
  document.getElementById('chk-frustum').onchange = (e) => {
    state.showFrustum = e.target.checked;
    syncShaderUniforms();
  };
  document.getElementById('chk-seg-iso').onchange = (e) => {
    state.segIsoActive = e.target.checked;
    syncShaderUniforms();
  };
  document.getElementById('chk-align').onchange = (e) => {
    state.alignPanels = e.target.checked;
    rebuild3D(false);
  };

  // Fetch benchmark data
  const resp = await fetch('./data/web_benchmark.json');
  state.data = await resp.json();
  renderSidebar();
  renderBenchmarkTab();
  try {
    const gtResp = await fetch('./data/gt_benchmark_results.json');
    if (gtResp.ok) {
      const gtData = await gtResp.json();
      renderGtVideoTab(gtData);
    }
  } catch (e) {
    console.warn('GT video benchmark data not loaded:', e);
  }
  handleResize();
  // Start on #230 Glass Staircase 8K architectural showcase scene
  const startIdx = Math.max(0, state.data.scenes.findIndex((s) => s.id === '230'));
  await selectScene(startIdx);
  animate();
}

init().catch((err) => {
  console.error(err);
  setLoading(true, `加载失败: ${err.message}`);
});
