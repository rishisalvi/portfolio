import {
  BufferAttribute, BufferGeometry, DataTexture, FloatType, Group, InstancedBufferGeometry, Mesh,
  PerspectiveCamera, RGBAFormat, Scene, ShaderMaterial, ShapeUtils, Vector2, Vector3, Vector4, WebGLRenderer,
} from 'three';
import data from '../shapes.json';
import { nextCycle, squeeze, trace, type Rhythm } from './ecg';

export type ShapeName = keyof typeof data.shapes;

const { levels, strands, points } = data;
const LOOPS = levels * strands;
const MORPH = 0.95; // seconds

type Spec = {
  file: string; heat: number[]; radius: number; stretch: number[]; tilt: number; yaw: number; flat: boolean; dotted?: boolean;
  /** The same lines in another state, and which state to settle in: 0 is the first, 1 the second. */
  second?: string; rest?: number;
  /** Moves between its two states like lungs. */
  breathes?: boolean;
  /** Each strand is a separate part that can be lit. The number is the one lit first. Halfway between two strands lights both. */
  parts?: number;
  /** A flat drawing with one state on each side. Turning it over changes the state. */
  faces?: boolean;
  /** Areas that can be lit one at a time. */
  spots?: number[][];
  /** How strongly the lines take a tissue color, 0 to 1. */
  tint?: number;
  /** Loops are strips that run along a ribbon and back, not level lines. */
  strips?: boolean;
};
const specs = data.shapes as Record<ShapeName, Spec>;
/** Glandular tissue, strand 1, is part of the breast, so choosing the breast lights both. */
const strandOf = (name: ShapeName, part: number) => (specs[name].faces && part === 0 ? 0.5 : part);

const shared = /* glsl */ `
  precision highp float;
  precision highp sampler2D;
  uniform sampler2D uFrom, uTo, uSecond;
  uniform float uPart; // -1 for shapes without parts
  uniform float uMix, uState, uSettles, uHeart, uWave, uWaveOn, uAspect, uFib, uClock;
  uniform vec3 uPulse; // screen position and age in seconds
  uniform vec2 uBeat; // ventricles, atria
  uniform vec4 uSpot; // heat centre and radius, in the target shape
  uniform vec3 uStretch;
  uniform float uRound, uTint, uStrips;
  out float vHeat;
  out float vY;
  out float vDepth;
  out float vX;
  out float vTouch;

  // The heart's electrical wave: sinoatrial node, across the atria, a pause, then out from the septum.
  float activation(vec3 p) {
    float ventricle = smoothstep(-0.1, 0.12, p.x + 0.2 - p.y * 0.6);
    vec3 node = vec3(-0.05, 0.1, 0.0), apex = vec3(0.45, -0.95, 0.15);
    float along = clamp(dot(p - node, apex - node) / dot(apex - node, apex - node), 0.0, 1.0);
    float reach = distance(p, mix(node, apex, along));
    float start = mix(0.02 + 0.09 * distance(p, uSpot.xyz), 0.17 + 0.07 * (1.0 - along) + 0.08 * reach, ventricle);
    // In fibrillation small waves wander over the atria and never line up.
    float wander = sin(p.x * 14.0 + uClock * 9.0) * sin(p.y * 17.0 - uClock * 7.0) * sin(p.z * 15.0 + uClock * 11.0);
    if (uFib > 0.5 && ventricle < 0.5) return smoothstep(0.05, 0.5, wander) * 0.8 * smoothstep(0.62, 0.4, p.y);
    float since = uWave - start;
    return smoothstep(-0.025, 0.0, since) * exp(-max(since, 0.0) / 0.13) * smoothstep(0.62, 0.4, p.y);
  }

  vec4 place(int loop, int pt) {
    vec3 a = texelFetch(uFrom, ivec2(pt, loop), 0).xyz;
    vec3 first = texelFetch(uTo, ivec2(pt, loop), 0).xyz;
    vec3 second = texelFetch(uSecond, ivec2(pt, loop), 0).xyz;
    vec3 b = mix(first, second, uState);
    vec3 heated = mix(b, second, uSettles);
    // Upper lines leave first, so the change runs down the stack.
    float t = clamp(uMix * 1.35 - float(loop) / ${LOOPS}.0 * 0.35, 0.0, 1.0);
    vec3 p = mix(a, b, t * t * (3.0 - 2.0 * t));
    float ventricle = smoothstep(0.15, -0.45, p.y);
    float atrium = smoothstep(-0.1, 0.1, p.y) * smoothstep(0.55, 0.35, p.y);
    float squeeze = uHeart * (ventricle * uBeat.x * 0.075 + atrium * uBeat.y * 0.04);
    p.xz *= 1.0 - squeeze;
    p += uHeart * uFib * atrium * 0.011 * sin(uClock * vec3(41.0, 53.0, 47.0) + p.yzx * 19.0);
    p.y += uHeart * ventricle * uBeat.x * 0.035;
    // The great vessels have no beating muscle. They swell and light up as the ventricles push blood into them.
    float vessel = smoothstep(0.35, 0.6, b.y) * uHeart * uBeat.x;
    vec3 side = texelFetch(uTo, ivec2((pt + 4) % ${points}, loop), 0).xyz - texelFetch(uTo, ivec2((pt + ${points - 4}) % ${points}, loop), 0).xyz;
    p.xz += vessel * 0.022 * normalize(vec2(side.z, -side.x) + 1e-7);
    float spot = 1.0 - smoothstep(0.0, uSpot.w, length((heated - uSpot.xyz) * uStretch));
    spot *= mix(1.0 - uState, 1.0, uSettles);
    vHeat = mix(spot, max(activation(b), 0.55 * vessel), uWaveOn);
    if (uPart > -0.5) {
      float strand = float(loop % ${strands});
      bool lit = abs(strand - uPart) < 0.6; // halfway between two strands lights both
      vHeat = lit ? 0.3 + 0.55 * float(loop / ${strands}) / ${levels}.0 : 0.0;
    }
    vX = b.x;
    vY = p.y;
    vec4 view = modelViewMatrix * vec4(p, 1.0);
    vDepth = view.z;
    vec4 clip = projectionMatrix * view;

    // A click sends a ring through the lines.
    vec2 scale = vec2(uAspect, 1.0);
    float ring = (distance(clip.xy / clip.w * scale, uPulse.xy * scale) - uPulse.z * 1.7) / 0.13;
    float pulse = exp(-ring * ring - uPulse.z * 1.6);
    clip.y += pulse * 0.05 * clip.w;
    vTouch = pulse * 1.1;
    return clip;
  }

  vec3 settled(int loop, int pt) {
    return mix(texelFetch(uTo, ivec2(pt, loop), 0).xyz, texelFetch(uSecond, ivec2(pt, loop), 0).xyz, uState);
  }

  // How brightly the surface is lit at a point, 0 to 1. Light comes from the upper left.
  float lightAt(int loop, int pt) {
    vec4 here = texelFetch(uTo, ivec2(pt, loop), 0);
    vec3 along = texelFetch(uTo, ivec2((pt + 1) % ${points}, loop), 0).xyz - here.xyz;
    vec3 sun = normalize(vec3(-0.55, 0.5, 0.67));
    if (uStrips > 0.5) { // a ribbon is lit on both sides
      vec3 from = settled(loop, pt), next = settled(loop, (pt + 1) % ${points}), across = settled(loop, ${points - 1} - pt) - from;
      vec3 face = mat3(modelViewMatrix) * cross(next - from, across);
      // Where the edge runs straight across, the two directions match and say nothing about the side facing out.
      if (length(face) <= 0.05 * length(next - from) * length(across)) return 0.8;
      return 0.22 + 0.78 * pow(abs(dot(normalize(face), sun)), 0.8);
    }
    // Packed by slice.py: how open the surface is, and how far it faces up.
    float open = floor(here.w / 256.0) / 127.0, up = mod(here.w, 256.0) / 127.5 - 1.0;
    // Every loop runs the same way round, so its outward side is known.
    vec3 outward = normalize(vec3(along.z, 0.0, -along.x) + 1e-7) * sqrt(max(0.0, 1.0 - up * up)) + vec3(0.0, up, 0.0);
    float lit = max(dot(normalize(mat3(modelViewMatrix) * outward), sun), 0.0);
    return mix(1.0, (0.42 + 0.58 * pow(lit, 0.7)) * mix(0.16, 1.0, open), uRound);
  }
`;

const lineVertex = /* glsl */ `
  ${shared}
  uniform vec2 uSize;
  uniform float uWidth;
  uniform int uStep;
  out float vLight;
  flat out int vPoint;
  void main() {
    int loop = gl_InstanceID / ${points};
    loop = (loop / ${strands}) * uStep * ${strands} + loop % ${strands};
    int pt = gl_InstanceID % ${points};
    vPoint = pt;
    vec4 far = place(loop, (pt + 1) % ${points});
    vec4 near = place(loop, pt);
    if (position.x > 0.5) place(loop, (pt + 1) % ${points});
    vLight = lightAt(loop, position.x > 0.5 ? (pt + 1) % ${points} : pt);

    vec2 dir = (far.xy / far.w - near.xy / near.w) * uSize;
    dir = length(dir) > 1e-4 ? normalize(dir) : vec2(1.0, 0.0);
    vec4 p = position.x < 0.5 ? near : far;
    p.xy += vec2(-dir.y, dir.x) * position.y * uWidth * (0.7 + 0.45 * vLight) / uSize * p.w;
    gl_Position = p;
  }
`;
const ramp = /* glsl */ `vec3 ramp(float h) {
    vec3 c = mix(vec3(0.50, 0.27, 0.80), vec3(0.900, 0.290, 0.400), smoothstep(0.0, 0.35, h));
    c = mix(c, vec3(0.949, 0.561, 0.231), smoothstep(0.35, 0.65, h));
    return mix(c, vec3(0.984, 0.906, 0.631), smoothstep(0.65, 0.95, h));
  }
  // Tissue runs from violet at the bottom to rose at the top.
  vec3 tissueAt(float y) { return mix(vec3(0.60, 0.47, 1.0), vec3(1.0, 0.56, 0.66), smoothstep(-0.75, 0.7, y)); }
`;
const lineFragment = /* glsl */ `
  precision highp float;
  uniform float uTint, uHeatOn, uScan, uDistance, uDots, uCut;
  in float vLight;
  in float vX;
  in float vTouch;
  flat in int vPoint;
  in float vHeat;
  in float vY;
  in float vDepth;
  const vec3 bone = vec3(0.925, 0.910, 0.882);
  const vec3 dark = vec3(0.043, 0.051, 0.071);
  const vec3 shade = vec3(0.66, 0.50, 1.0);
  ${ramp}
  void main() {
    if (vY < uScan) discard;
    if (uDots > 0.5 && vX > uCut && vPoint % 2 == 1) discard;
    float far = smoothstep(0.1, 1.3, -vDepth - uDistance);
    // Light side bone, shaded side violet.
    vec3 tissue = tissueAt(vY);
    vec3 lit = mix(mix(shade, bone, smoothstep(0.4, 0.85, vLight)), mix(tissue, bone, 0.3 * smoothstep(0.7, 1.0, vLight)), uTint);
    vec3 c = mix(dark, lit, vLight * (1.0 - far * 0.45) * (1.0 - uHeatOn * mix(0.28, 0.1, uTint)));
    float heat = uDots > 0.5 ? 0.75 * smoothstep(uCut - 0.05, uCut + 0.9, vX) : vHeat;
    c = mix(c, ramp(heat) * mix(1.0, clamp(vLight * 1.15, 0.3, 1.0), uTint), uHeatOn * smoothstep(0.02, 0.14, heat));
    c = mix(c, ramp(vTouch), smoothstep(0.12, 0.5, vTouch));
    float pass = 1.0 - (vY - uScan) / 0.45;
    if (pass > 0.0) c = mix(c, ramp(pass), smoothstep(0.0, 0.2, pass));
    // Softened a little, so the drawings sit with the text colors.
    c = mix(vec3(dot(c, vec3(0.3, 0.59, 0.11))), c, 0.68);
    gl_FragColor = vec4(c, 1.0);
  }
`;
// Dark fills inside each loop hide the lines behind it, which is what makes the stack read as solid.
const fillVertex = /* glsl */ `
  ${shared}
  out float vLight;
  void main() {
    int loop = gl_VertexID / ${points}, pt = gl_VertexID % ${points};
    gl_Position = place(loop, pt);
    vLight = lightAt(loop, pt);
  }
`;
// Air drawn over the lungs: dashes that travel in along the airways, and back out the same way.
const airVertex = /* glsl */ `
  precision highp float;
  in vec3 full, ahead, aheadFull;
  in vec3 info; // place along the path, side, random
  uniform float uState;
  uniform vec2 uSize;
  out float vAlong, vSide, vRandom;
  void main() {
    vAlong = info.x; vSide = info.y; vRandom = info.z;
    vec4 a = projectionMatrix * modelViewMatrix * vec4(mix(position, full, uState), 1.0);
    vec4 b = projectionMatrix * modelViewMatrix * vec4(mix(ahead, aheadFull, uState), 1.0);
    vec2 dir = normalize((b.xy / b.w - a.xy / a.w) * uSize + 1e-5);
    a.xy += vec2(-dir.y, dir.x) * info.y * 1.25 / uSize * a.w;
    gl_Position = a;
  }
`;
const airFragment = /* glsl */ `
  precision highp float;
  uniform float uState, uFlow, uShow; // uFlow: 1 breathing in fastest, -1 breathing out fastest
  in float vAlong, vSide, vRandom;
  void main() {
    float dash = fract(vAlong * 2.2 - uState * 2.6 + vRandom);
    // The bright end leads in the direction the air is moving.
    float body = uFlow > 0.0 ? smoothstep(0.62, 0.95, dash) * step(dash, 0.96) : smoothstep(0.38, 0.05, dash) * step(0.04, dash);
    float ends = smoothstep(0.1, 0.24, vAlong) * smoothstep(1.0, 0.86, vAlong);
    float alpha = body * ends * smoothstep(0.03, 0.45, abs(uFlow)) * uShow * (1.0 - vSide * vSide * 0.6);
    // Every path shares the windpipe, so show fewer of them there.
    if (vAlong < 0.42 && fract(vRandom * 7.0) > 0.4) discard;
    // The airways themselves stay faintly visible between breaths.
    float tree = 0.13 * ends * uShow * mix(0.15, 1.0, smoothstep(0.4, 0.52, vAlong));
    if (max(alpha, tree) < 0.02) discard;
    // Fresh air is pale yellow. Used air leaves red and violet.
    vec3 used = mix(vec3(0.820, 0.286, 0.357), vec3(0.62, 0.36, 0.82), vAlong);
    vec3 moving = uFlow > 0.0 ? vec3(0.984, 0.906, 0.631) : used;
    vec3 c = mix(vec3(0.976, 0.627, 0.322), moving, smoothstep(0.0, 0.3, alpha));
    gl_FragColor = vec4(mix(vec3(dot(c, vec3(0.3, 0.59, 0.11))), c, 0.68), max(alpha, tree));
  }
`;
const fillFragment = /* glsl */ `
  precision highp float;
  uniform float uScan, uTint, uHeatOn, uDistance;
  in float vY, vLight, vHeat, vDepth;
  ${ramp}
  void main() {
    if (vY < uScan) discard;
    // Tissue is faintly colored between its lines, so it reads as solid.
    vec3 c = mix(tissueAt(vY), ramp(vHeat), uHeatOn * smoothstep(0.02, 0.2, vHeat));
    c = mix(vec3(dot(c, vec3(0.3, 0.59, 0.11))), c, 0.68);
    float far = smoothstep(0.1, 1.3, -vDepth - uDistance);
    gl_FragColor = vec4(mix(vec3(0.043, 0.051, 0.071), c, 0.3 * uTint * vLight * vLight * (1.0 - 0.5 * far)), 1.0);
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
  const response = await fetch(`shapes/${file}.bin?v=${data.version}`);
  if (!response.ok) throw new Error(`${file}: ${response.status}`);
  const raw = new Int16Array(await response.arrayBuffer());
  // Position, then packed light values, which stay whole numbers.
  const xyzw = Float32Array.from(raw, (v, i) => (i % 4 < 3 ? v / 16383 : v));
  const strips = Object.values(specs).some((s) => s.strips && (s.file === file || s.second === file));

  const index: number[] = [];
  for (let loop = 0; loop < LOOPS; loop++) {
    const first = loop * points;
    if (strips) {
      for (let j = 0, k = points - 1; j < k - 1; j++, k--) index.push(first + j, first + j + 1, first + k, first + j + 1, first + k - 1, first + k);
      continue;
    }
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

/** Downloads a shape before it is needed. */
export function preload(name: ShapeName) {
  for (const f of [specs[name].file, specs[name].second]) if (f) file(f).catch(() => {}); // show() reports a failure
}

const AIR_STEPS = 48;
let airFile: Promise<BufferGeometry> | undefined;
/** Ribbons along every path of air, in both breath states. */
function airGeometry() {
  return (airFile ??= fetch(`shapes/air.bin?v=${data.version}`).then(async (response) => {
    if (!response.ok) throw new Error(`air: ${response.status}`);
    const raw = new Int16Array(await response.arrayBuffer());
    const half = raw.length / 2, paths = half / 3 / AIR_STEPS;
    const names = ['position', 'full', 'ahead', 'aheadFull', 'info'] as const;
    const out = Object.fromEntries(names.map((n) => [n, new Float32Array(paths * AIR_STEPS * 6)]));
    const index: number[] = [];
    for (let path = 0; path < paths; path++)
      for (let step = 0; step < AIR_STEPS; step++) {
        // The last point looks back, mirrored, so its ribbon keeps the same direction.
        const here = (path * AIR_STEPS + step) * 3, last = step === AIR_STEPS - 1;
        for (const side of [0, 1]) {
          const v = (path * AIR_STEPS + step) * 2 + side;
          for (let k = 0; k < 3; k++) {
            const ahead = (start: number) => (last ? 2 * raw[start + here + k] - raw[start + here - 3 + k] : raw[start + here + 3 + k]) / 16383;
            out.position[v * 3 + k] = raw[here + k] / 16383;
            out.full[v * 3 + k] = raw[half + here + k] / 16383;
            out.ahead[v * 3 + k] = ahead(0);
            out.aheadFull[v * 3 + k] = ahead(half);
          }
          out.info.set([step / (AIR_STEPS - 1), side * 2 - 1, (path * 0.618) % 1], v * 3);
          if (side && !last) index.push(v - 1, v, v + 1, v, v + 2, v + 1);
        }
      }
    const geometry = new BufferGeometry();
    for (const n of names) geometry.setAttribute(n, new BufferAttribute(out[n], 3));
    geometry.setIndex(index);
    return geometry;
  }).catch((e) => { airFile = undefined; throw e; }));
}

export type Options = {
  /** Shape to begin with. Leave out for the turning heart with its opening scan. */
  first?: ShapeName;
  /** Called every drawn frame. `height(ago)` is the ECG that many seconds ago. */
  onBeat?: (height: (ago: number) => number, dt: number) => void;
  /** Called when a breath turns. */
  onBreath?: (inward: boolean) => void;
  /** Called when a shape changes state by itself, so its control can follow. */
  onState?: (name: ShapeName, state: number) => void;
};

/** Draws the stacked contour lines. Throws if WebGL or the data is unavailable. */
export async function start(stage: HTMLElement, { first, onBeat, onBreath, onState }: Options = {}) {
  const renderer = new WebGLRenderer({ alpha: true, antialias: true, powerPreference: 'high-performance' });
  const loaded = new Map<string, Loaded>();
  const get = async (key: string) => {
    const raw = await file(key);
    if (!loaded.has(key)) loaded.set(key, { xyzw: raw.xyzw, texture: toTexture(raw.xyzw), fill: new BufferAttribute(raw.index, 1) });
    return loaded.get(key)!;
  };
  let shown: ShapeName = first ?? 'ecg';
  let current = first; // undefined is the heart at rest
  let wanted = first;
  let [to, second] = await Promise.all([get(specs[shown].file), get(specs[shown].second ?? specs[shown].file)]);
  let from = to;
  let frozen: DataTexture | undefined;

  const uniforms = {
    uFrom: { value: to.texture }, uTo: { value: to.texture }, uSecond: { value: second.texture },
    uMix: { value: 1 }, uState: { value: 0 }, uSettles: { value: 1 }, uAspect: { value: 1 }, uCut: { value: 0 }, uFib: { value: 0 }, uClock: { value: 0 }, uFlow: { value: 0 }, uTint: { value: specs[shown].tint ?? 0 }, uShow: { value: 0 }, uPart: { value: -1 },
    uStrips: { value: 0 }, uPulse: { value: new Vector3(0, 0, 9) }, uHeart: { value: shown === 'ecg' ? 1 : 0 },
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
  const air = new Mesh(new BufferGeometry(), new ShaderMaterial({
    uniforms, vertexShader: airVertex, fragmentShader: airFragment, transparent: true, depthTest: false, depthWrite: false, side: 2,
  }));
  air.frustumCulled = air.visible = false;
  air.renderOrder = 1;
  body.add(air);
  const scene = new Scene().add(body);
  const camera = new PerspectiveCamera(22, 1, 0.1, 50);

  let tilt = specs[shown].tilt, yaw = first ? specs[first].yaw : -0.3;
  const turned = new Vector2(), spin = new Vector2(); // by hand: around and over, and how fast it is still turning
  const lean = new Vector2(), leanGoal = new Vector2();
  const spotGoal = new Vector3();
  const chosen = new Map<ShapeName, number>(); // the part or area lit in each shape
  let held = false, goal = 0, breath = 0, breaths = 12, inward: boolean | undefined; // held: someone chose a state, and goal is that state
  let sway = 0, beat = 0, count = 0, clock = 0, rhythm: Rhythm = 'normal', cycle = nextCycle(rhythm, 0), lastCycle = cycle, sinceMorph = MORPH, intro = first ? 9 : 0;
  let paused = false, visible = true, dragging = false;

  function light(name: ShapeName) {
    const { heat, radius, stretch, parts, spots, strips } = specs[name];
    uniforms.uStrips.value = strips ? 1 : 0;
    const part = chosen.get(name) ?? parts ?? 0;
    const [x, y, z] = spots?.[part] ?? heat;
    uniforms.uSpot.value.set(x, y, z, radius);
    spotGoal.set(x, y, z);
    uniforms.uStretch.value.set(stretch[0], stretch[1], stretch[2]);
    uniforms.uSettles.value = specs[name].rest === 0 ? 0 : 1;
    uniforms.uPart.value = parts === undefined ? -1 : strandOf(name, part);
  }
  light(shown);
  if (specs[shown].breathes) air.geometry = await airGeometry();

  function resize() {
    const { clientWidth: w, clientHeight: h } = stage;
    if (!w || !h) return;
    const small = innerWidth < 960;
    renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
    renderer.setSize(w, h, false);
    camera.aspect = uniforms.uAspect.value = w / h;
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
    const state = uniforms.uState.value;
    if (m >= 1 && !state) return to;
    const xyzw = new Float32Array(to.xyzw.length);
    for (let i = 0; i < xyzw.length; i++) {
      const loop = Math.floor(i / 4 / points);
      const t = Math.min(1, Math.max(0, m * 1.35 - (loop / LOOPS) * 0.35));
      const goal = to.xyzw[i] + (second.xyzw[i] - to.xyzw[i]) * state;
      xyzw[i] = from.xyzw[i] + (goal - from.xyzw[i]) * t * t * (3 - 2 * t);
    }
    return { xyzw, texture: toTexture(xyzw), fill: to.fill };
  }

  async function show(name: ShapeName) {
    wanted = name;
    if (specs[name].breathes) air.geometry = await airGeometry();
    const [next, after] = await Promise.all([get(specs[name].file), get(specs[name].second ?? specs[name].file)]);
    if (wanted !== name || current === name) return;
    current = name;
    intro = Math.max(intro, 1.7);
    sway = 0;
    yaw = Math.atan2(Math.sin(yaw + turned.x), Math.cos(yaw + turned.x));
    tilt += (turned.y * 180) / Math.PI;
    turned.set(0, 0);
    spin.set(0, 0);
    held = false;
    if (next !== to || uniforms.uState.value) {
      const old = frozen;
      from = freeze();
      frozen = from === to ? undefined : from.texture;
      to = next;
      second = after;
      uniforms.uSecond.value = after.texture;
      uniforms.uFrom.value = from.texture;
      uniforms.uTo.value = to.texture;
      uniforms.uMix.value = 0;
      sinceMorph = 0;
      solid.setIndex(to.fill);
      old?.dispose();
    } else {
      second = after;
      uniforms.uSecond.value = after.texture;
      sinceMorph = MORPH;
    }
    uniforms.uState.value = 0;
    breath = 0;
    shown = name;
    stage.dataset.shown = name;
    uniforms.uHeatOn.value = 0;
    light(name);
  }

  function frame(dt: number) {
    intro += dt;
    uniforms.uScan.value = intro < 1.7 ? 1.05 - 2.5 * (intro / 1.7) : -9;
    sinceMorph += dt;
    uniforms.uMix.value = Math.min(1, sinceMorph / MORPH);
    uniforms.uHeatOn.value = Math.min(1, Math.max(0, current ? (sinceMorph - MORPH) / 0.45 : (intro - 1.9) / 0.8));

    const spec = specs[shown];
    const settle = 1 - Math.exp(-dt * 6);
    const spot = uniforms.uSpot.value;
    spot.set(spot.x + (spotGoal.x - spot.x) * settle, spot.y + (spotGoal.y - spot.y) * settle, spot.z + (spotGoal.z - spot.z) * settle, spot.w);
    uniforms.uHeart.value += ((shown === 'ecg' ? 1 : 0) - uniforms.uHeart.value) * settle;
    uniforms.uRound.value += ((spec.flat ? 0 : 1) - uniforms.uRound.value) * settle;
    uniforms.uTint.value += ((spec.tint ?? 0) - uniforms.uTint.value) * settle;
    uniforms.uDots.value = spec.dotted && sinceMorph > MORPH / 2 ? 1 : 0;
    if (spec.breathes) {
      if (!paused && sinceMorph > MORPH) breath = (breath + (dt * breaths) / 60) % 1;
      // In for the first 40% of each breath, out for the rest.
      const turn = Math.PI * (breath < 0.4 ? breath / 0.4 : 1 + (breath - 0.4) / 0.6);
      uniforms.uState.value = 0.5 - 0.5 * Math.cos(turn);
      uniforms.uFlow.value = paused ? uniforms.uFlow.value : Math.sin(turn);
      if (inward !== breath < 0.4) onBreath?.((inward = breath < 0.4));
    } else if (spec.faces) {
      const side = Math.cos(body.rotation.y) < 0 ? 1 : 0;
      if (side !== uniforms.uState.value && sinceMorph > MORPH / 2) onState?.(shown, (uniforms.uState.value = side));
    } else if (held) {
      uniforms.uState.value += (goal - uniforms.uState.value) * (1 - Math.exp(-dt * 8));
    } else if (current && sinceMorph > MORPH + 0.35) {
      const t = Math.min(1, (sinceMorph - MORPH - 0.35) / 1.6);
      uniforms.uState.value = (spec.rest ?? 0) * t * t * (3 - 2 * t);
      if (t < 1 || sinceMorph - dt < MORPH + 1.95) onState?.(current, uniforms.uState.value);
    }
    uniforms.uShow.value = spec.breathes ? Math.min(1, Math.max(0, (sinceMorph - MORPH) / 0.3)) : 0;
    air.visible = uniforms.uShow.value > 0;
    uniforms.uCut.value = 1.2 - 2.4 * uniforms.uState.value;
    uniforms.uPulse.value.z += dt;
    uniforms.uWaveOn.value = shown === 'ecg' ? 1 : 0;
    if (!paused && intro > 1.7) {
      beat += dt;
      clock += dt;
      if (beat >= cycle) {
        beat -= cycle;
        lastCycle = cycle;
        cycle = nextCycle(rhythm, ++count);
      }
    }
    uniforms.uWave.value = beat;
    uniforms.uClock.value = clock;
    uniforms.uFib.value = rhythm === 'fibrillation' ? 1 : 0;
    const [ventricles, atria] = squeeze(beat, cycle, rhythm);
    // A short gap leaves less time to fill, so the next squeeze is weaker.
    uniforms.uBeat.value.set(ventricles * Math.min(1.25, Math.max(0.6, lastCycle / 0.7)), atria);
    onBeat?.((ago) => (ago <= beat ? trace(beat - ago, cycle, rhythm, clock - ago) : trace(lastCycle + beat - ago, lastCycle, rhythm, clock - ago)), paused ? 0 : dt);

    // At rest the heart turns all the way round. A chosen shape faces forward and only sways, so it stays readable.
    if (!paused && !dragging) {
      if (current) {
        sway += dt;
        yaw += (spec.yaw + 0.2 * Math.sin(sway * 0.45) - yaw) * (1 - Math.exp(-dt * 4));
      } else if (intro > 1.7) yaw += dt * 0.2;
    }
    if (!dragging) {
      turned.addScaledVector(spin, dt);
      spin.multiplyScalar(Math.exp(-dt * 2.6));
      if (current) turned.y *= Math.exp(-dt * 0.8); // eases back upright
      if (spec.faces && spin.length() < 0.6) turned.x += (Math.round(turned.x / Math.PI) * Math.PI - turned.x) * settle; // rests on a side
    }
    turned.y = Math.min(1.1, Math.max(-1.1, turned.y));
    lean.lerp(leanGoal, 1 - Math.exp(-dt * 5));
    tilt += (spec.tilt - tilt) * (1 - Math.exp(-dt * 5));
    body.rotation.set((tilt * Math.PI) / 180 + turned.y + lean.y * 0.14, yaw + turned.x + lean.x * 0.16, 0);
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
  const grip = new Vector2(); // where the pointer was, and when
  let lastAt = 0, travelled = 0;
  const place = (e: PointerEvent) => {
    const box = canvas.getBoundingClientRect();
    return [((e.clientX - box.left) / box.width) * 2 - 1, 1 - ((e.clientY - box.top) / box.height) * 2] as const;
  };
  function pulse(px = 0, py = 0) {
    uniforms.uPulse.value.set(px, py, 0);
    if (shown === 'ecg') beat = 0;
  }

  canvas.addEventListener('pointerdown', (e) => {
    if (e.button) return;
    dragging = true;
    travelled = 0;
    spin.set(0, 0);
    grip.set(e.clientX, e.clientY);
    lastAt = e.timeStamp;
    canvas.setPointerCapture(e.pointerId);
  });
  canvas.addEventListener('pointermove', (e) => {
    if (!dragging) return;
    const by = new Vector2(e.clientX - grip.x, e.clientY - grip.y);
    travelled += by.length();
    by.multiplyScalar(0.009);
    turned.add(by);
    spin.lerp(by.divideScalar(Math.max(0.008, (e.timeStamp - lastAt) / 1000)), 0.5);
    grip.set(e.clientX, e.clientY);
    lastAt = e.timeStamp;
  });
  canvas.addEventListener('pointerup', (e) => {
    dragging = false;
    if (e.timeStamp - lastAt > 80) spin.set(0, 0);
    if (travelled < 6) pulse(...place(e));
  });
  canvas.addEventListener('pointercancel', () => (dragging = false));
  addEventListener('pointermove', (e) => {
    if (e.pointerType !== 'mouse' || !visible) return;
    const [px, py] = place(e);
    leanGoal.set(Math.min(1, Math.max(-1, px)), Math.min(1, Math.max(-1, -py)));
  }, { passive: true });

  canvas.tabIndex = 0;
  canvas.setAttribute('role', 'img');
  canvas.setAttribute('aria-label', 'Three-dimensional drawing made of contour lines. Arrow keys turn it, Enter sends a pulse through it.');
  canvas.addEventListener('keydown', (e) => {
    const push = { ArrowLeft: [-2, 0], ArrowRight: [2, 0], ArrowUp: [0, -1.5], ArrowDown: [0, 1.5] }[e.key];
    if (push) spin.add(new Vector2(...push));
    else if (e.key === 'Enter') pulse();
    else return;
    e.preventDefault();
  });
  stage.append(canvas);

  return {
    show,
    pause: () => (paused = !paused),
    setRhythm(next: Rhythm) {
      rhythm = next;
      count = beat = 0;
      cycle = lastCycle = nextCycle(rhythm, 0);
    },
    breathe: (perMinute: number) => (breaths = perMinute),
    /** Lights one part or area of a shape that has them. */
    light(name: ShapeName, index: number) {
      chosen.set(name, index);
      if (name !== shown) return;
      if (specs[name].parts !== undefined) uniforms.uPart.value = strandOf(name, index);
      const area = specs[name].spots?.[index];
      if (area) spotGoal.fromArray(area);
    },
    /** Moves to one of a shape's two states, 0 to 1. A drawing with two sides turns over. */
    state(value: number) {
      if (specs[shown].faces) {
        if (value !== uniforms.uState.value) turned.x = Math.round(turned.x / Math.PI) * Math.PI, spin.x = 8.17;
        return;
      }
      held = true;
      goal = value;
    },
  };
}
