import {
  BufferAttribute, BufferGeometry, DataTexture, FloatType, Group, InstancedBufferGeometry, Mesh,
  PerspectiveCamera, RGBAFormat, Scene, ShaderMaterial, ShapeUtils, Vector2, Vector3, Vector4, WebGLRenderer,
} from 'three';
import data from '../shapes.json';
import { squeeze } from './ecg';

export type ShapeName = keyof typeof data.shapes;

const { levels, strands, points } = data;
const LOOPS = levels * strands;
const MORPH = 0.95; // seconds

type Spec = {
  file: string; heat: number[]; radius: number; stretch: number[]; tilt: number; yaw: number; flat: boolean; dotted?: boolean;
};
const specs = data.shapes as Record<ShapeName, Spec>;

const shared = /* glsl */ `
  precision highp float;
  precision highp sampler2D;
  uniform sampler2D uFrom, uTo;
  uniform float uMix, uHeart, uWave, uWaveOn;
  uniform vec2 uBeat; // ventricles, atria
  uniform vec4 uSpot; // heat centre and radius, in the target shape
  uniform vec3 uStretch;
  out float vHeat;
  out float vY;
  out float vDepth;
  out float vX;
  vec3 at; // the point before projection, used for lighting

  // The heart's electrical wave: sinoatrial node, across the atria, a pause, then out from the septum.
  float activation(vec3 p) {
    float ventricle = smoothstep(-0.1, 0.12, p.x + 0.2 - p.y * 0.6);
    vec3 node = vec3(-0.05, 0.1, 0.0), apex = vec3(0.45, -0.95, 0.15);
    float along = clamp(dot(p - node, apex - node) / dot(apex - node, apex - node), 0.0, 1.0);
    float reach = distance(p, mix(node, apex, along));
    float start = mix(0.02 + 0.09 * distance(p, uSpot.xyz), 0.17 + 0.07 * (1.0 - along) + 0.08 * reach, ventricle);
    float since = uWave - start;
    return smoothstep(-0.025, 0.0, since) * exp(-max(since, 0.0) / 0.13) * smoothstep(0.62, 0.4, p.y);
  }

  vec4 place(int loop, int pt) {
    vec3 a = texelFetch(uFrom, ivec2(pt, loop), 0).xyz;
    vec3 b = texelFetch(uTo, ivec2(pt, loop), 0).xyz;
    // Upper lines leave first, so the change runs down the stack.
    float t = clamp(uMix * 1.35 - float(loop) / ${LOOPS}.0 * 0.35, 0.0, 1.0);
    vec3 p = mix(a, b, t * t * (3.0 - 2.0 * t));
    float ventricle = smoothstep(0.15, -0.45, p.y);
    float atrium = smoothstep(-0.1, 0.1, p.y) * smoothstep(0.4, 0.2, p.y);
    float squeeze = uHeart * (ventricle * uBeat.x * 0.075 + atrium * uBeat.y * 0.04);
    p.xz *= 1.0 - squeeze;
    p.y += uHeart * ventricle * uBeat.x * 0.035;
    float spot = 1.0 - smoothstep(0.0, uSpot.w, length((b - uSpot.xyz) * uStretch));
    vHeat = mix(spot, max(spot * 0.45, activation(b)), uWaveOn);
    vX = b.x;
    at = p;
    vY = p.y;
    vec4 view = modelViewMatrix * vec4(p, 1.0);
    vDepth = view.z;
    return projectionMatrix * view;
  }
`;

const lineVertex = /* glsl */ `
  ${shared}
  uniform vec2 uSize;
  uniform float uWidth, uRound;
  uniform int uStep;
  out float vLight;
  flat out int vPoint;
  void main() {
    int loop = gl_InstanceID / ${points};
    loop = (loop / ${strands}) * uStep * ${strands} + loop % ${strands};
    int pt = gl_InstanceID % ${points};
    vPoint = pt;
    vec4 far = place(loop, (pt + 1) % ${points});
    vec3 farAt = at;
    vec4 near = place(loop, pt);
    vec3 along = farAt - at;
    if (position.x > 0.5) place(loop, (pt + 1) % ${points});

    // Every loop runs the same way round, so its outward side is known. Light comes from the upper left.
    vec3 outward = normalize(mat3(modelViewMatrix) * vec3(along.z, 0.0, -along.x) + 1e-6);
    float lit = max(dot(outward, normalize(vec3(-0.62, 0.25, 0.75))), 0.0);
    vLight = mix(1.0, 0.42 + 0.58 * pow(lit, 0.7), uRound);

    vec2 dir = (far.xy / far.w - near.xy / near.w) * uSize;
    dir = length(dir) > 1e-4 ? normalize(dir) : vec2(1.0, 0.0);
    vec4 p = position.x < 0.5 ? near : far;
    p.xy += vec2(-dir.y, dir.x) * position.y * uWidth * (0.7 + 0.45 * vLight) / uSize * p.w;
    gl_Position = p;
  }
`;
const lineFragment = /* glsl */ `
  precision highp float;
  uniform float uHeatOn, uScan, uDistance, uDots;
  in float vLight;
  in float vX;
  flat in int vPoint;
  in float vHeat;
  in float vY;
  in float vDepth;
  const vec3 bone = vec3(0.925, 0.910, 0.882);
  const vec3 dark = vec3(0.043, 0.051, 0.071);
  vec3 ramp(float h) {
    vec3 c = mix(vec3(0.357, 0.165, 0.525), vec3(0.820, 0.286, 0.357), smoothstep(0.0, 0.35, h));
    c = mix(c, vec3(0.949, 0.561, 0.231), smoothstep(0.35, 0.65, h));
    return mix(c, vec3(0.984, 0.906, 0.631), smoothstep(0.65, 0.95, h));
  }
  void main() {
    if (vY < uScan) discard;
    if (uDots > 0.5 && vX > 0.0 && vPoint % 2 == 1) discard;
    float far = smoothstep(0.1, 1.3, -vDepth - uDistance);
    vec3 c = mix(dark, bone, vLight * (1.0 - far * 0.45) * (1.0 - uHeatOn * 0.28));
    c = mix(c, ramp(vHeat), uHeatOn * smoothstep(0.02, 0.14, vHeat));
    float pass = 1.0 - (vY - uScan) / 0.45;
    if (pass > 0.0) c = mix(c, ramp(pass), smoothstep(0.0, 0.2, pass));
    gl_FragColor = vec4(c, 1.0);
  }
`;
// Dark fills inside each loop hide the lines behind it, which is what makes the stack read as solid.
const fillVertex = /* glsl */ `
  ${shared}
  void main() { gl_Position = place(gl_VertexID / ${points}, gl_VertexID % ${points}); }
`;
const fillFragment = /* glsl */ `
  precision highp float;
  uniform float uScan;
  in float vY;
  void main() {
    if (vY < uScan) discard;
    gl_FragColor = vec4(0.043, 0.051, 0.071, 1.0);
  }
`;

type Loaded = { xyzw: Float32Array; texture: DataTexture; fill: BufferAttribute };

function toTexture(xyzw: Float32Array) {
  const texture = new DataTexture(xyzw, points, LOOPS, RGBAFormat, FloatType);
  texture.needsUpdate = true;
  return texture;
}

type Raw = { xyzw: Float32Array; index: Uint16Array };

async function read(file: string): Promise<Raw> {
  const response = await fetch(`/shapes/${file}.bin`);
  if (!response.ok) throw new Error(`${file}: ${response.status}`);
  const raw = new Int16Array(await response.arrayBuffer());
  const xyzw = new Float32Array(LOOPS * points * 4);
  for (let i = 0; i < LOOPS * points; i++)
    for (let k = 0; k < 3; k++) xyzw[i * 4 + k] = raw[i * 3 + k] / 16383;

  const index: number[] = [];
  for (let loop = 0; loop < LOOPS; loop++) {
    const first = loop * points;
    const loopPoints = Array.from({ length: points }, (_, j) => new Vector2(xyzw[(first + j) * 4], xyzw[(first + j) * 4 + 2]));
    for (const [a, b, c] of ShapeUtils.triangulateShape(loopPoints, [])) index.push(first + a, first + b, first + c);
  }
  return { xyzw, index: new Uint16Array(index) };
}

// Files are shared by both views on the page. A failed download can be tried again.
const files = new Map<string, Promise<Raw>>();
function file(name: string) {
  if (!files.has(name)) files.set(name, read(name).catch((e) => { files.delete(name); throw e; }));
  return files.get(name)!;
}

type Options = {
  /** Shape to begin with. Leave out for the turning heart with its opening scan. */
  first?: ShapeName;
  /** Called every drawn frame with the time inside the current heartbeat. */
  onBeat?: (t: number, cycle: number, dt: number) => void;
};

/** Draws the stacked contour lines. Throws if WebGL or the data is unavailable. */
export async function start(stage: HTMLElement, { first, onBeat }: Options = {}) {
  const renderer = new WebGLRenderer({ alpha: true, antialias: true, powerPreference: 'high-performance' });
  const loaded = new Map<string, Loaded>();
  const get = async (name: ShapeName) => {
    const key = specs[name].file;
    const raw = await file(key);
    if (!loaded.has(key)) loaded.set(key, { xyzw: raw.xyzw, texture: toTexture(raw.xyzw), fill: new BufferAttribute(raw.index, 1) });
    return loaded.get(key)!;
  };
  let shown: ShapeName = first ?? 'ecg';
  let current = first; // undefined is the heart at rest
  let wanted = first;
  let to = await get(shown), from = to;
  let frozen: DataTexture | undefined;

  const uniforms = {
    uFrom: { value: to.texture }, uTo: { value: to.texture }, uMix: { value: 1 }, uHeart: { value: shown === 'ecg' ? 1 : 0 },
    uBeat: { value: new Vector2() }, uWave: { value: 0 }, uWaveOn: { value: 0 },
    uSpot: { value: new Vector4(0, 0, 0, 1) }, uStretch: { value: new Vector3(1, 1, 1) },
    uHeatOn: { value: 0 }, uScan: { value: 1.6 }, uDots: { value: 0 }, uRound: { value: 1 },
    uSize: { value: new Vector2(1, 1) }, uWidth: { value: 1.4 }, uStep: { value: 1 }, uDistance: { value: 1 },
  };
  const quad = new InstancedBufferGeometry();
  quad.setAttribute('position', new BufferAttribute(new Float32Array([0, -1, 0, 1, -1, 0, 1, 1, 0, 0, 1, 0]), 3));
  quad.setIndex([0, 1, 2, 0, 2, 3]);
  const lines = new Mesh(quad, new ShaderMaterial({ uniforms, vertexShader: lineVertex, fragmentShader: lineFragment, side: 2 }));
  const solid = new BufferGeometry();
  solid.setAttribute('position', new BufferAttribute(new Float32Array(LOOPS * points * 3), 3));
  solid.setIndex(to.fill);
  const fills = new Mesh(solid, new ShaderMaterial({
    uniforms, vertexShader: fillVertex, fragmentShader: fillFragment, side: 2,
    polygonOffset: true, polygonOffsetFactor: 0, polygonOffsetUnits: 4,
  }));
  lines.frustumCulled = fills.frustumCulled = false;
  const body = new Group().add(fills, lines);
  const scene = new Scene().add(body);
  const camera = new PerspectiveCamera(22, 1, 0.1, 50);

  let tilt = specs[shown].tilt, yaw = first ? specs[first].yaw : -0.3, offset = 0, offsetGoal = 0;
  let sway = 0, beat = 0, cycle = 60 / 66, sinceMorph = 9, intro = first ? 9 : 0;
  let paused = false, visible = true, dragging = false;

  function light(name: ShapeName) {
    const { heat, radius, stretch } = specs[name];
    uniforms.uSpot.value.set(heat[0], heat[1], heat[2], radius);
    uniforms.uStretch.value.set(stretch[0], stretch[1], stretch[2]);
  }
  light(shown);

  function resize() {
    const { clientWidth: w, clientHeight: h } = stage;
    if (!w || !h) return;
    const small = innerWidth < 960;
    renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
    renderer.setSize(w, h, false);
    camera.aspect = w / h;
    camera.position.z = 6.4 * Math.max(1, 1.12 / camera.aspect);
    uniforms.uDistance.value = camera.position.z;
    camera.updateProjectionMatrix();
    uniforms.uSize.value.set(w, h);
    uniforms.uWidth.value = small ? 1.25 : 1.4;
    uniforms.uStep.value = small ? 2 : 1;
    quad.instanceCount = (LOOPS * points) / uniforms.uStep.value;
  }

  /** If a change is interrupted, the next one starts from exactly what is on screen. */
  function freeze(): Loaded {
    const m = uniforms.uMix.value;
    if (m >= 1) return to;
    const xyzw = new Float32Array(to.xyzw.length);
    for (let i = 0; i < xyzw.length; i++) {
      const loop = Math.floor(i / 4 / points);
      const t = Math.min(1, Math.max(0, m * 1.35 - (loop / LOOPS) * 0.35));
      xyzw[i] = from.xyzw[i] + (to.xyzw[i] - from.xyzw[i]) * t * t * (3 - 2 * t);
    }
    return { xyzw, texture: toTexture(xyzw), fill: to.fill };
  }

  async function show(name: ShapeName) {
    wanted = name;
    const next = await get(name);
    if (wanted !== name || current === name) return;
    current = name;
    intro = Math.max(intro, 1.7);
    sway = 0;
    yaw = Math.atan2(Math.sin(yaw + offset), Math.cos(yaw + offset));
    offset = offsetGoal = 0;
    if (next !== to) {
      const old = frozen;
      from = freeze();
      frozen = from === to ? undefined : from.texture;
      to = next;
      uniforms.uFrom.value = from.texture;
      uniforms.uTo.value = to.texture;
      uniforms.uMix.value = 0;
      sinceMorph = 0;
      solid.setIndex(to.fill);
      old?.dispose();
    } else sinceMorph = MORPH;
    shown = name;
    uniforms.uHeatOn.value = 0;
    light(name);
  }

  function frame(dt: number) {
    intro += dt;
    uniforms.uScan.value = intro < 1.7 ? 1.05 - 2.5 * (intro / 1.7) : -9;
    sinceMorph += dt;
    uniforms.uMix.value = Math.min(1, sinceMorph / MORPH);
    uniforms.uHeatOn.value = current ? Math.min(1, Math.max(0, (sinceMorph - MORPH) / 0.45)) : 0;

    const spec = specs[shown];
    const settle = 1 - Math.exp(-dt * 6);
    uniforms.uHeart.value += ((shown === 'ecg' ? 1 : 0) - uniforms.uHeart.value) * settle;
    uniforms.uRound.value += ((spec.flat ? 0 : 1) - uniforms.uRound.value) * settle;
    uniforms.uDots.value = spec.dotted && sinceMorph > MORPH / 2 ? 1 : 0;
    uniforms.uWaveOn.value = shown === 'ecg' ? 1 : 0;
    if (!paused && intro > 1.7) beat = (beat + dt / cycle) % 1;
    const t = beat * cycle;
    uniforms.uWave.value = t;
    uniforms.uBeat.value.set(...squeeze(t, cycle));
    onBeat?.(t, cycle, paused ? 0 : dt);

    // At rest the heart turns all the way round. A chosen shape faces forward and only sways, so it stays readable.
    if (!paused && !dragging) {
      if (current) {
        sway += dt;
        yaw += (spec.yaw + 0.3 * Math.sin(sway * 0.45) - yaw) * (1 - Math.exp(-dt * 4));
      } else if (intro > 1.7) yaw += dt * 0.2;
    }
    offset += (offsetGoal - offset) * (1 - Math.exp(-dt * 12));
    tilt += (spec.tilt - tilt) * (1 - Math.exp(-dt * 5));
    body.rotation.set((tilt * Math.PI) / 180, yaw + offset, 0);
    renderer.render(scene, camera);
  }

  let last = performance.now();
  renderer.setAnimationLoop((now) => {
    const dt = Math.min(0.05, Math.max(0, now - last) / 1000);
    last = now;
    if (visible) frame(dt);
  });
  new IntersectionObserver(([e]) => (visible = e.isIntersecting)).observe(stage);
  new ResizeObserver(resize).observe(stage);
  resize();

  const canvas = renderer.domElement;
  let x = 0;
  canvas.addEventListener('pointerdown', (e) => {
    if (e.button) return;
    dragging = true;
    x = e.clientX;
    canvas.setPointerCapture(e.pointerId);
  });
  canvas.addEventListener('pointermove', (e) => {
    if (!dragging) return;
    offsetGoal += (e.clientX - x) * 0.009;
    x = e.clientX;
  });
  for (const end of ['pointerup', 'pointercancel']) canvas.addEventListener(end, () => (dragging = false));
  stage.append(canvas);

  return {
    show,
    turn: (by: number) => (offsetGoal += by),
    pause: () => (paused = !paused),
    rate: (bpm: number) => (cycle = 60 / bpm),
  };
}
