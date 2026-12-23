// The live 3-D view: an imperative three.js scene driven by a simulation clock.
//
// * Earth: NASA day and night imagery, a sun-lit terminator, ocean glint and an
//   atmospheric glow, rotated by GMST under a TEME (inertial) scene frame.
// * Point layers: every catalogued object, plus optional simulation layers (breakup
//   fragments, hypothetical constellation shells). A worker propagates them with SGP4;
//   the GPU extrapolates between worker updates.
// * Trackers: individually propagated objects (ISS, selection, conjunction pair) with a
//   marker, HTML label, orbit, ground track and visibility footprint.

import type { SatRec } from 'satellite.js';
import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { Line2 } from 'three/examples/jsm/lines/Line2.js';
import { LineGeometry } from 'three/examples/jsm/lines/LineGeometry.js';
import { LineMaterial } from 'three/examples/jsm/lines/LineMaterial.js';
import { EffectComposer } from 'three/examples/jsm/postprocessing/EffectComposer.js';
import { OutputPass } from 'three/examples/jsm/postprocessing/OutputPass.js';
import { RenderPass } from 'three/examples/jsm/postprocessing/RenderPass.js';
import { UnrealBloomPass } from 'three/examples/jsm/postprocessing/UnrealBloomPass.js';
import type { ElementColumns } from '../api';
import { createIssModel, type IssModel } from './issModel';
import type { LayerState, WorkerIn, WorkerOut } from './propagator.worker';
import PropagatorWorker from './propagator.worker?worker';
import { EARTH_R_KM, gmstAt, MU_ER3_S2, stateAt, sunDirection } from './sgp';
import * as sh from './shaders';

export type LayerId = 'catalog' | 'fragments' | 'shell';

/** Point classes; indices into the shader's colour, size and mask tables. */
export const POINT_CLASS = { payload: 0, rocketBody: 1, debris: 2, unknown: 3, shell: 4, fragment: 5 } as const;
export const POINT_COLORS = ['#56d4ff', '#b893ff', '#ff8a5b', '#9aa8bc', '#38ff7e', '#ffb347', '#ffffff', '#ffffff'];
const POINT_SIZES = [2.7, 3.1, 2.1, 2.1, 2.3, 2.5, 2, 2];

/** Exaggeration of the ISS model; at true size it would vanish from any useful distance. */
export const ISS_MODEL_SCALE = 60;

export type Hit = { kind: 'tracker'; key: string } | { kind: 'point'; layer: LayerId; index: number };

export interface TickInfo {
  simMs: number;
  speed: number;
  playing: boolean;
  fps: number;
  following: string | null;
}

export interface TrackerSpec {
  key: string;
  label: string;
  sublabel?: string;
  sat: SatRec;
  color: string;
  orbit?: boolean;
  groundTrack?: boolean;
  footprint?: boolean;
  model?: 'iss';
  size?: number;
  /** Stop showing the object after this time (e.g. destroyed in a collision). */
  untilMs?: number;
  /** Keep tracking but draw nothing before this time (e.g. a debris cloud before impact). */
  fromMs?: number;
}

export interface SceneEvents {
  onTick?: (t: TickInfo) => void;
  onHover?: (hit: Hit | null, x: number, y: number) => void;
  onPick?: (hit: Hit | null) => void;
  onLayerLoaded?: (layer: LayerId, count: number, failed: number) => void;
}

interface PointLayer {
  id: LayerId;
  n: number;
  points: THREE.Points;
  material: THREE.ShaderMaterial;
  pos: Float32Array;
  vel: Float32Array;
  t0Ms: number;
  bornMs: number | null;
}

interface Tracker {
  spec: TrackerSpec;
  pos: THREE.Vector3;
  vel: THREE.Vector3;
  valid: boolean;
  shown: boolean;
  periodMs: number;
  marker: THREE.Points;
  markerMat: THREE.ShaderMaterial;
  label: HTMLDivElement;
  orbit?: Line2;
  ground?: Line2;
  footprint?: THREE.LineLoop;
  computedAtMs: number;
  model?: IssModel;
}

const ORBIT_SAMPLES = 240;
const FOOTPRINT_SAMPLES = 128;
const TMP = new THREE.Vector3();
const TMP2 = new THREE.Vector3();

function occludedByEarth(cam: THREE.Vector3, p: THREE.Vector3): boolean {
  const dx = p.x - cam.x;
  const dy = p.y - cam.y;
  const dz = p.z - cam.z;
  const len2 = dx * dx + dy * dy + dz * dz;
  const t = -(cam.x * dx + cam.y * dy + cam.z * dz) / len2;
  if (t <= 0 || t >= 1) return false;
  const cx = cam.x + t * dx;
  const cy = cam.y + t * dy;
  const cz = cam.z + t * dz;
  return cx * cx + cy * cy + cz * cz < 0.997;
}

function placeholderTexture(r: number, g: number, b: number): THREE.DataTexture {
  const t = new THREE.DataTexture(new Uint8Array([r, g, b, 255]), 1, 1);
  t.needsUpdate = true;
  return t;
}

function glowTexture(): THREE.CanvasTexture {
  const c = document.createElement('canvas');
  c.width = c.height = 128;
  const ctx = c.getContext('2d')!;
  const g = ctx.createRadialGradient(64, 64, 0, 64, 64, 64);
  g.addColorStop(0, 'rgba(255,255,255,1)');
  g.addColorStop(0.18, 'rgba(255,230,180,0.9)');
  g.addColorStop(0.45, 'rgba(255,140,60,0.35)');
  g.addColorStop(1, 'rgba(255,80,20,0)');
  ctx.fillStyle = g;
  ctx.fillRect(0, 0, 128, 128);
  return new THREE.CanvasTexture(c);
}

/** Rotate a scene-frame inertial vector into the Earth-fixed frame at GMST ``g``. */
function toEarthFixed(v: THREE.Vector3, g: number, out: THREE.Vector3): THREE.Vector3 {
  const c = Math.cos(g);
  const s = Math.sin(g);
  return out.set(v.x * c - v.z * s, v.y, v.x * s + v.z * c);
}

export class LiveScene {
  readonly renderer: THREE.WebGLRenderer;
  readonly camera: THREE.PerspectiveCamera;
  readonly controls: OrbitControls;
  private scene = new THREE.Scene();
  private composer: EffectComposer;
  private bloom: UnrealBloomPass;
  private earthGroup = new THREE.Group();
  private earthMat: THREE.ShaderMaterial;
  private atmosphere: THREE.Mesh;
  private atmosphereMat: THREE.ShaderMaterial;
  private sunLight = new THREE.DirectionalLight(0xffffff, 3.2);
  private sun = new THREE.Vector3(1, 0, 0);
  private layers = new Map<LayerId, PointLayer>();
  private trackers = new Map<string, Tracker>();
  private mask = [1, 1, 1, 1, 1, 1, 1, 1];
  private worker: Worker;
  private workerBusy = false;
  private tickId = 0;
  private labelRoot: HTMLDivElement;
  private lineMats: LineMaterial[] = [];
  private link: { a: string; b: string; line: Line2; label: HTMLDivElement } | null = null;
  private flash: { sprite: THREE.Sprite; atMs: number } | null = null;
  private flashTex = glowTexture();
  private raf = 0;
  private lastFrame = performance.now();
  private lastTickEmit = 0;
  private fps = 60;
  private following: string | null = null;
  private flight: {
    t0: number;
    dur: number;
    fromCam: THREE.Vector3;
    fromTgt: THREE.Vector3;
    toCam: THREE.Vector3;
    toTgt: THREE.Vector3;
    followAfter: string | null;
  } | null = null;
  private resizeObs: ResizeObserver;
  private pointer = { downX: 0, downY: 0, lastHover: 0 };
  private disposed = false;
  private reduceMotion: boolean;

  simMs = Date.now();
  speed = 1;
  playing = true;
  /** Locked to the wall clock (so a stalled or hidden tab never drifts behind real time). */
  private liveLock = true;

  constructor(
    private container: HTMLElement,
    private events: SceneEvents = {},
  ) {
    this.reduceMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    const w = container.clientWidth || 800;
    const h = container.clientHeight || 600;

    this.renderer = new THREE.WebGLRenderer({
      antialias: false,
      logarithmicDepthBuffer: true,
      powerPreference: 'high-performance',
    });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    this.renderer.setSize(w, h);
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 1.05;
    this.renderer.domElement.className = 'live-canvas';
    container.appendChild(this.renderer.domElement);

    this.labelRoot = document.createElement('div');
    this.labelRoot.className = 'live-labels';
    container.appendChild(this.labelRoot);

    this.camera = new THREE.PerspectiveCamera(42, w / h, 0.00005, 600);
    this.camera.position.set(0, 1.1, 3.6);

    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.07;
    this.controls.enablePan = false;
    this.controls.minDistance = 1.08;
    this.controls.maxDistance = 40;
    this.controls.rotateSpeed = 0.5;
    this.controls.zoomSpeed = 0.9;
    this.controls.autoRotate = !this.reduceMotion;
    this.controls.autoRotateSpeed = 0.12;
    this.controls.addEventListener('start', () => {
      this.controls.autoRotate = false;
      this.flight = null;
    });

    // Post-processing: multisampled HDR target, bloom, then tone mapping + sRGB.
    const pr = this.renderer.getPixelRatio();
    const target = new THREE.WebGLRenderTarget(w * pr, h * pr, { type: THREE.HalfFloatType, samples: 4 });
    this.composer = new EffectComposer(this.renderer, target);
    this.composer.addPass(new RenderPass(this.scene, this.camera));
    this.bloom = new UnrealBloomPass(new THREE.Vector2(w, h), 0.55, 0.45, 0.82);
    this.composer.addPass(this.bloom);
    this.composer.addPass(new OutputPass());

    // Stars.
    const loader = new THREE.TextureLoader();
    const starTex = loader.load('/textures/night-sky.png');
    starTex.colorSpace = THREE.SRGBColorSpace;
    const stars = new THREE.Mesh(
      new THREE.SphereGeometry(300, 64, 32),
      new THREE.MeshBasicMaterial({ map: starTex, side: THREE.BackSide, color: 0x6a6f80, depthWrite: false }),
    );
    stars.renderOrder = -10;
    this.scene.add(stars);

    // Earth.
    const maxAniso = this.renderer.capabilities.getMaxAnisotropy();
    const tex = (url: string, color: boolean, fallback: THREE.Texture, key: string) => {
      loader.load(url, (t) => {
        t.colorSpace = color ? THREE.SRGBColorSpace : THREE.NoColorSpace;
        t.anisotropy = maxAniso;
        this.earthMat.uniforms[key].value = t;
      });
      return fallback;
    };
    this.earthMat = new THREE.ShaderMaterial({
      vertexShader: sh.earthVertex,
      fragmentShader: sh.earthFragment,
      uniforms: {
        uDay: { value: null },
        uNight: { value: null },
        uWater: { value: null },
        uSun: { value: this.sun },
        uLights: { value: 1 },
        uGrid: { value: 0 },
      },
    });
    this.earthMat.uniforms.uDay.value = tex('/textures/earth-day.jpg', true, placeholderTexture(14, 34, 58), 'uDay');
    this.earthMat.uniforms.uNight.value = tex('/textures/earth-night.jpg', true, placeholderTexture(0, 0, 0), 'uNight');
    this.earthMat.uniforms.uWater.value = tex('/textures/earth-water.png', false, placeholderTexture(0, 0, 0), 'uWater');
    const earth = new THREE.Mesh(new THREE.SphereGeometry(1, 192, 128), this.earthMat);
    this.earthGroup.add(earth);
    this.scene.add(this.earthGroup);

    this.atmosphereMat = new THREE.ShaderMaterial({
      vertexShader: sh.atmosphereVertex,
      fragmentShader: sh.atmosphereFragment,
      uniforms: { uSun: { value: this.sun } },
      blending: THREE.AdditiveBlending,
      transparent: true,
      depthWrite: false,
    });
    this.atmosphere = new THREE.Mesh(new THREE.SphereGeometry(1.14, 128, 64), this.atmosphereMat);
    this.scene.add(this.atmosphere);

    // Lights only matter for the ISS model; everything else is self-shaded.
    this.scene.add(this.sunLight, new THREE.AmbientLight(0x8fa8ff, 0.35));

    this.worker = new PropagatorWorker();
    this.worker.onmessage = (e: MessageEvent<WorkerOut>) => this.onWorker(e.data);

    this.resizeObs = new ResizeObserver(() => this.resize());
    this.resizeObs.observe(container);

    const el = this.renderer.domElement;
    el.addEventListener('pointerdown', this.onPointerDown);
    el.addEventListener('pointerup', this.onPointerUp);
    el.addEventListener('pointermove', this.onPointerMove);
    el.addEventListener('pointerleave', this.onPointerLeave);
    el.addEventListener('dblclick', this.onDoubleClick);

    this.updateSun();
    // Arrive from deep space, unless the user prefers reduced motion.
    this.frameView();
    if (!this.reduceMotion) {
      const end = this.camera.position.clone();
      this.camera.position.copy(end).multiplyScalar(4.5).add(new THREE.Vector3(0, 3, 0));
      this.flyTo(end, new THREE.Vector3(), 3.2);
    }
    this.raf = requestAnimationFrame(this.animate);
  }

  // ------------------------------------------------------------------ clock

  setTime(ms: number) {
    this.liveLock = false;
    this.simMs = ms;
    for (const t of this.trackers.values()) t.computedAtMs = Number.NaN;
  }

  setSpeed(speed: number) {
    if (speed !== 1) this.liveLock = false;
    this.speed = speed;
  }

  setPlaying(playing: boolean) {
    if (!playing) this.liveLock = false;
    this.playing = playing;
  }

  goLive() {
    this.setTime(Date.now());
    this.speed = 1;
    this.playing = true;
    this.liveLock = true;
  }

  // ------------------------------------------------------------------ appearance

  setClassVisible(cls: number, visible: boolean) {
    this.mask[cls] = visible ? 1 : 0;
    for (const l of this.layers.values()) l.material.uniforms.uMask.value = this.mask;
  }

  setCityLights(on: boolean) {
    this.earthMat.uniforms.uLights.value = on ? 1 : 0;
  }

  setGrid(on: boolean) {
    this.earthMat.uniforms.uGrid.value = on ? 1 : 0;
  }

  setBloom(on: boolean) {
    this.bloom.enabled = on;
  }

  // ------------------------------------------------------------------ point layers

  /** Load a layer of objects; ``classes`` gives each object's point class (or one for all). */
  loadLayer(id: LayerId, elements: ElementColumns, classes: ArrayLike<number> | number, opts: { bornMs?: number } = {}) {
    this.removeLayer(id);
    const n = elements.EPOCH.length;
    const geo = new THREE.BufferGeometry();
    const pos = new Float32Array(4 * n);
    const vel = new Float32Array(3 * n);
    const type = new Float32Array(n);
    for (let i = 0; i < n; i++) type[i] = typeof classes === 'number' ? classes : classes[i];
    geo.setAttribute('aPos', new THREE.BufferAttribute(pos, 4).setUsage(THREE.DynamicDrawUsage));
    geo.setAttribute('aVel', new THREE.BufferAttribute(vel, 3).setUsage(THREE.DynamicDrawUsage));
    geo.setAttribute('aType', new THREE.BufferAttribute(type, 1));
    // three needs a 'position' attribute to know the draw count.
    geo.setAttribute('position', new THREE.BufferAttribute(new Float32Array(3 * n), 3));
    const material = new THREE.ShaderMaterial({
      vertexShader: sh.pointsVertex,
      fragmentShader: sh.pointsFragment,
      uniforms: {
        uDt: { value: 0 },
        uMu: { value: MU_ER3_S2 },
        uSun: { value: this.sun },
        uPixelRatio: { value: this.renderer.getPixelRatio() },
        uScale: { value: 1 },
        uMask: { value: this.mask },
        uColors: { value: POINT_COLORS.map((c) => new THREE.Color(c)) },
        uSizes: { value: POINT_SIZES },
        uAgeS: { value: 0 },
      },
      blending: THREE.AdditiveBlending,
      transparent: true,
      depthWrite: false,
    });
    const points = new THREE.Points(geo, material);
    points.frustumCulled = false;
    points.renderOrder = 2;
    this.scene.add(points);
    this.layers.set(id, { id, n, points, material, pos, vel, t0Ms: this.simMs, bornMs: opts.bornMs ?? null });
    this.post({ type: 'load', layer: id, elements, bornAtEpoch: opts.bornMs !== undefined });
  }

  removeLayer(id: LayerId) {
    const l = this.layers.get(id);
    if (!l) return;
    this.scene.remove(l.points);
    l.points.geometry.dispose();
    l.material.dispose();
    this.layers.delete(id);
    this.post({ type: 'unload', layer: id });
  }

  hasLayer(id: LayerId) {
    return this.layers.has(id);
  }

  /** Hide some objects of a layer from ``afterMs`` on (e.g. the parents of a breakup). */
  hideAfter(id: LayerId, indices: number[], afterMs: number | null) {
    this.post({ type: 'hide', layer: id, indices, afterMs });
  }

  private post(m: WorkerIn) {
    this.worker.postMessage(m);
  }

  private onWorker(m: WorkerOut) {
    if (m.type === 'loaded') {
      this.events.onLayerLoaded?.(m.layer as LayerId, m.count, m.failed);
      return;
    }
    this.workerBusy = false;
    for (const [id, state] of Object.entries(m.layers) as [LayerId, LayerState][]) {
      const l = this.layers.get(id);
      if (!l || state.pos.length !== l.pos.length) continue;
      l.pos.set(state.pos);
      l.vel.set(state.vel);
      l.t0Ms = m.timeMs;
      const g = l.points.geometry;
      (g.getAttribute('aPos') as THREE.BufferAttribute).needsUpdate = true;
      (g.getAttribute('aVel') as THREE.BufferAttribute).needsUpdate = true;
    }
  }

  /** Extrapolated position of one point, as the shader computes it. */
  pointPosition(id: LayerId, i: number, out: THREE.Vector3): THREE.Vector3 | null {
    const l = this.layers.get(id);
    if (!l || l.pos[4 * i + 3] < 0.5) return null;
    const dt = (this.simMs - l.t0Ms) / 1000;
    out.set(l.pos[4 * i], l.pos[4 * i + 1], l.pos[4 * i + 2]);
    const r = out.length();
    const k = (-0.5 * MU_ER3_S2 * dt * dt) / (r * r * r);
    return out.set(
      out.x + l.vel[3 * i] * dt + k * out.x,
      out.y + l.vel[3 * i + 1] * dt + k * out.y,
      out.z + l.vel[3 * i + 2] * dt + k * out.z,
    );
  }

  // ------------------------------------------------------------------ trackers

  setTracker(spec: TrackerSpec) {
    this.removeTracker(spec.key);
    const color = new THREE.Color(spec.color);
    const markerMat = new THREE.ShaderMaterial({
      vertexShader: sh.markerVertex,
      fragmentShader: sh.markerFragment,
      uniforms: {
        uSize: { value: spec.size ?? 22 },
        uPixelRatio: { value: this.renderer.getPixelRatio() },
        uColor: { value: color },
        uPulse: { value: 0 },
      },
      blending: THREE.AdditiveBlending,
      transparent: true,
      depthWrite: false,
    });
    const mgeo = new THREE.BufferGeometry();
    mgeo.setAttribute('position', new THREE.BufferAttribute(new Float32Array(3), 3));
    const marker = new THREE.Points(mgeo, markerMat);
    marker.frustumCulled = false;
    marker.renderOrder = 5;
    this.scene.add(marker);

    const label = document.createElement('div');
    label.className = 'live-label';
    label.style.setProperty('--c', spec.color);
    label.innerHTML = `<span class="live-label-name"></span>${spec.sublabel ? '<span class="live-label-sub"></span>' : ''}`;
    (label.firstChild as HTMLElement).textContent = spec.label;
    if (spec.sublabel) (label.lastChild as HTMLElement).textContent = spec.sublabel;
    this.labelRoot.appendChild(label);

    const tracker: Tracker = {
      spec,
      pos: new THREE.Vector3(),
      vel: new THREE.Vector3(),
      valid: false,
      shown: false,
      periodMs: (2 * Math.PI) / spec.sat.no * 60_000,
      marker,
      markerMat,
      label,
      computedAtMs: Number.NaN,
    };
    if (spec.orbit) {
      tracker.orbit = this.makeLine(color, 1.6);
      this.scene.add(tracker.orbit);
    }
    if (spec.groundTrack) {
      tracker.ground = this.makeLine(color, 1.3);
      this.earthGroup.add(tracker.ground);
    }
    if (spec.footprint) {
      const fgeo = new THREE.BufferGeometry();
      fgeo.setAttribute('position', new THREE.BufferAttribute(new Float32Array(3 * FOOTPRINT_SAMPLES), 3));
      tracker.footprint = new THREE.LineLoop(
        fgeo,
        new THREE.LineBasicMaterial({ color, transparent: true, opacity: 0.55, blending: THREE.AdditiveBlending, depthWrite: false }),
      );
      tracker.footprint.frustumCulled = false;
      this.earthGroup.add(tracker.footprint);
    }
    if (spec.model === 'iss') {
      tracker.model = createIssModel();
      tracker.model.group.scale.setScalar(ISS_MODEL_SCALE / (EARTH_R_KM * 1000));
      this.scene.add(tracker.model.group);
    }
    this.trackers.set(spec.key, tracker);
    this.updateTracker(tracker);
  }

  removeTracker(key: string) {
    const t = this.trackers.get(key);
    if (!t) return;
    this.scene.remove(t.marker);
    t.marker.geometry.dispose();
    t.markerMat.dispose();
    t.label.remove();
    for (const line of [t.orbit, t.ground]) {
      if (!line) continue;
      line.removeFromParent();
      line.geometry.dispose();
      this.lineMats = this.lineMats.filter((m) => m !== line.material);
      line.material.dispose();
    }
    if (t.footprint) {
      t.footprint.removeFromParent();
      t.footprint.geometry.dispose();
      (t.footprint.material as THREE.Material).dispose();
    }
    if (t.model) {
      this.scene.remove(t.model.group);
      t.model.dispose();
    }
    this.trackers.delete(key);
    if (this.following === key) this.following = null;
    if (this.link && (this.link.a === key || this.link.b === key)) this.setLink(null);
  }

  hasTracker(key: string) {
    return this.trackers.has(key);
  }

  trackerState(key: string): { pos: THREE.Vector3; vel: THREE.Vector3 } | null {
    const t = this.trackers.get(key);
    return t && t.valid ? { pos: t.pos, vel: t.vel } : null;
  }

  /** Draw a line between two trackers with their live separation as a label. */
  setLink(pair: { a: string; b: string } | null) {
    if (this.link) {
      this.link.line.removeFromParent();
      this.link.line.geometry.dispose();
      this.lineMats = this.lineMats.filter((m) => m !== this.link!.line.material);
      this.link.line.material.dispose();
      this.link.label.remove();
      this.link = null;
    }
    if (!pair) return;
    const line = this.makeLine(new THREE.Color('#ff4d5e'), 2.0, false);
    line.geometry.setPositions([0, 0, 0, 0, 0, 0]);
    this.scene.add(line);
    const label = document.createElement('div');
    label.className = 'live-label live-label-link';
    this.labelRoot.appendChild(label);
    this.link = { ...pair, line, label };
  }

  /** A burst of light at a collision point, at a given simulation time. */
  setFlash(at: { pos: THREE.Vector3; ms: number } | null) {
    if (this.flash) {
      this.scene.remove(this.flash.sprite);
      this.flash.sprite.material.dispose();
      this.flash = null;
    }
    if (!at) return;
    const sprite = new THREE.Sprite(
      new THREE.SpriteMaterial({ map: this.flashTex, blending: THREE.AdditiveBlending, depthWrite: false, transparent: true }),
    );
    sprite.position.copy(at.pos);
    sprite.visible = false;
    sprite.renderOrder = 6;
    this.scene.add(sprite);
    this.flash = { sprite, atMs: at.ms };
  }

  private makeLine(color: THREE.Color, width: number, fade = true): Line2 {
    const geo = new LineGeometry();
    const n = fade ? ORBIT_SAMPLES : 2;
    geo.setPositions(new Float32Array(3 * n));
    geo.setColors(new Float32Array(3 * n).fill(1));
    const mat = new LineMaterial({
      color: fade ? 0xffffff : color.getHex(),
      linewidth: width,
      vertexColors: fade,
      transparent: true,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
      worldUnits: false,
    });
    mat.resolution.set(this.container.clientWidth, this.container.clientHeight);
    if (fade) mat.userData.base = color.clone();
    this.lineMats.push(mat);
    const line = new Line2(geo, mat);
    line.frustumCulled = false;
    line.renderOrder = 3;
    return line;
  }

  private updateTracker(t: Tracker) {
    const p = [0, 0, 0];
    const v = [0, 0, 0];
    t.valid = stateAt(t.spec.sat, this.simMs, p, v) && !(this.simMs > (t.spec.untilMs ?? Infinity));
    t.shown = t.valid && !(this.simMs < (t.spec.fromMs ?? -Infinity));
    for (const o of [t.marker, t.orbit, t.ground, t.footprint, t.model?.group]) if (o) o.visible = t.shown;
    if (!t.valid) return;
    t.pos.set(p[0], p[1], p[2]);
    t.vel.set(v[0], v[1], v[2]);
    const attr = t.marker.geometry.getAttribute('position') as THREE.BufferAttribute;
    attr.setXYZ(0, p[0], p[1], p[2]);
    attr.needsUpdate = true;

    // Orbit and ground track: one revolution (capped at 6 h), 30% behind and 70% ahead,
    // resampled as the object moves along.
    const span = Math.min(t.periodMs, 6 * 3600_000);
    const stale = !(Math.abs(this.simMs - t.computedAtMs) < span / 120);
    if ((t.orbit || t.ground) && stale) {
      t.computedAtMs = this.simMs;
      const base = (t.orbit?.material.userData.base ?? t.ground?.material.userData.base) as THREE.Color;
      const orbit = new Float32Array(3 * ORBIT_SAMPLES);
      const ground = new Float32Array(3 * ORBIT_SAMPLES);
      const cols = new Float32Array(3 * ORBIT_SAMPLES);
      const q = [0, 0, 0];
      let last = -1;
      for (let k = 0; k < ORBIT_SAMPLES; k++) {
        const u = k / (ORBIT_SAMPLES - 1);
        const ms = this.simMs + (u - 0.3) * span;
        if (!stateAt(t.spec.sat, ms, q)) {
          if (last < 0) continue;
          q[0] = orbit[3 * last];
          q[1] = orbit[3 * last + 1];
          q[2] = orbit[3 * last + 2];
        }
        last = k;
        orbit.set(q, 3 * k);
        TMP.set(q[0], q[1], q[2]);
        toEarthFixed(TMP, gmstAt(ms), TMP2).normalize().multiplyScalar(1.0025);
        ground[3 * k] = TMP2.x;
        ground[3 * k + 1] = TMP2.y;
        ground[3 * k + 2] = TMP2.z;
        // Brightest at the object, fading ahead and behind.
        const a = u < 0.3 ? 0.08 + 0.92 * (u / 0.3) ** 2 : 1 - 0.8 * ((u - 0.3) / 0.7) ** 0.7;
        cols[3 * k] = base.r * a;
        cols[3 * k + 1] = base.g * a;
        cols[3 * k + 2] = base.b * a;
      }
      if (t.orbit) {
        t.orbit.geometry.setPositions(orbit);
        t.orbit.geometry.setColors(cols);
      }
      if (t.ground) {
        t.ground.geometry.setPositions(ground);
        t.ground.geometry.setColors(cols.map((c) => c * 0.75));
      }
    }

    if (t.footprint) {
      // Area that sees the object above the horizon: a small circle of angular radius
      // acos(R / r) around the sub-satellite point.
      const g = gmstAt(this.simMs);
      const s = toEarthFixed(t.pos, g, TMP).normalize();
      const lam = Math.acos(Math.min(1 / t.pos.length(), 1));
      const e1 = TMP2.set(0, 1, 0).cross(s);
      if (e1.lengthSq() < 1e-8) e1.set(1, 0, 0);
      e1.normalize();
      const e2 = new THREE.Vector3().crossVectors(s, e1);
      const arr = (t.footprint.geometry.getAttribute('position') as THREE.BufferAttribute).array as Float32Array;
      for (let k = 0; k < FOOTPRINT_SAMPLES; k++) {
        const phi = (k / FOOTPRINT_SAMPLES) * Math.PI * 2;
        const c = Math.cos(lam);
        const sn = Math.sin(lam);
        const x = c * s.x + sn * (Math.cos(phi) * e1.x + Math.sin(phi) * e2.x);
        const y = c * s.y + sn * (Math.cos(phi) * e1.y + Math.sin(phi) * e2.y);
        const z = c * s.z + sn * (Math.cos(phi) * e1.z + Math.sin(phi) * e2.z);
        arr[3 * k] = x * 1.003;
        arr[3 * k + 1] = y * 1.003;
        arr[3 * k + 2] = z * 1.003;
      }
      t.footprint.geometry.getAttribute('position').needsUpdate = true;
    }

    if (t.model) {
      t.model.group.position.copy(t.pos);
      t.model.orient(t.pos, t.vel, this.sun);
      const d = this.camera.position.distanceTo(t.pos);
      t.model.group.visible = t.shown && d < 0.08;
      t.markerMat.uniforms.uSize.value = d < 0.08 ? 0 : t.spec.size ?? 22;
    }
  }

  // ------------------------------------------------------------------ camera

  /** Default framing: the day side, with the terminator on one limb. */
  frameView(animate = false) {
    const side = TMP.set(0, 1, 0).cross(this.sun).normalize();
    const dir = TMP2.copy(this.sun).multiplyScalar(0.55).addScaledVector(side, 0.85).add(new THREE.Vector3(0, 0.3, 0)).normalize();
    const cam = dir.multiplyScalar(3.4);
    this.following = null;
    this.controls.minDistance = 1.08;
    this.flyTo(cam.clone(), new THREE.Vector3(), animate ? 1.6 : 0);
  }

  /** Fly the camera to look at ``target`` from ``camPos``. */
  flyTo(camPos: THREE.Vector3, target: THREE.Vector3, seconds = 1.6, followAfter: string | null = null) {
    if (seconds <= 0 || this.reduceMotion) {
      this.camera.position.copy(camPos);
      this.controls.target.copy(target);
      this.following = followAfter;
      this.flight = null;
      return;
    }
    this.flight = {
      t0: performance.now(),
      dur: seconds * 1000,
      fromCam: this.camera.position.clone(),
      fromTgt: this.controls.target.clone(),
      toCam: camPos,
      toTgt: target,
      followAfter,
    };
  }

  /** Follow a tracker, flying in behind and above it, looking along its track. */
  follow(key: string | null, distance = 0.006) {
    if (!key) {
      this.following = null;
      this.controls.minDistance = 1.08;
      this.frameView(true);
      return;
    }
    const t = this.trackers.get(key);
    if (!t || !t.valid) return;
    this.controls.autoRotate = false;
    this.controls.minDistance = 0.0012;
    const up = t.pos.clone().normalize();
    const fwd = t.vel.clone().addScaledVector(up, -t.vel.dot(up)).normalize();
    const side = new THREE.Vector3().crossVectors(fwd, up);
    const dir = up.multiplyScalar(0.45).addScaledVector(fwd, -0.75).addScaledVector(side, 0.5).normalize();
    this.flyTo(t.pos.clone().addScaledVector(dir, distance), t.pos.clone(), 2.2, key);
  }

  /** Look at a point in space from outside, e.g. a conjunction at its TCA. */
  lookAtPoint(p: THREE.Vector3, distance = 0.35) {
    this.following = null;
    this.controls.autoRotate = false;
    this.controls.minDistance = 0.01;
    const out = p.clone().normalize();
    const side = new THREE.Vector3(0, 1, 0).cross(out).normalize();
    const dir = out.multiplyScalar(0.85).addScaledVector(side, 0.5).normalize();
    this.flyTo(p.clone().addScaledVector(dir, distance), p.clone(), 1.8);
  }

  get followingKey() {
    return this.following;
  }

  // ------------------------------------------------------------------ picking

  /** The object under a screen position, if any (trackers first, then points). */
  pick(clientX: number, clientY: number, radiusPx = 9): Hit | null {
    const rect = this.renderer.domElement.getBoundingClientRect();
    const px = clientX - rect.left;
    const py = clientY - rect.top;
    const w = rect.width;
    const h = rect.height;
    const cam = this.camera.position;
    const v = new THREE.Vector3();
    const screen = (p: THREE.Vector3): [number, number] | null => {
      v.copy(p).project(this.camera);
      if (v.z > 1 || v.z < -1) return null;
      return [(v.x * 0.5 + 0.5) * w, (-v.y * 0.5 + 0.5) * h];
    };
    for (const [key, t] of this.trackers) {
      if (!t.shown || occludedByEarth(cam, t.pos)) continue;
      const s = screen(t.pos);
      if (s && (s[0] - px) ** 2 + (s[1] - py) ** 2 < 16 ** 2) return { kind: 'tracker', key };
    }
    let best: Hit | null = null;
    let bestD = radiusPx * radiusPx;
    const p = new THREE.Vector3();
    for (const l of this.layers.values()) {
      const types = l.points.geometry.getAttribute('aType').array as Float32Array;
      for (let i = 0; i < l.n; i++) {
        if (!this.mask[types[i]] || !this.pointPosition(l.id, i, p)) continue;
        const s = screen(p);
        if (!s) continue;
        const d = (s[0] - px) ** 2 + (s[1] - py) ** 2;
        if (d < bestD && !occludedByEarth(cam, p)) {
          bestD = d;
          best = { kind: 'point', layer: l.id, index: i };
        }
      }
    }
    return best;
  }

  private onPointerDown = (e: PointerEvent) => {
    this.pointer.downX = e.clientX;
    this.pointer.downY = e.clientY;
  };

  private onPointerUp = (e: PointerEvent) => {
    if (Math.hypot(e.clientX - this.pointer.downX, e.clientY - this.pointer.downY) > 5) return;
    this.events.onPick?.(this.pick(e.clientX, e.clientY));
  };

  private onPointerMove = (e: PointerEvent) => {
    if (e.buttons) return;
    const now = performance.now();
    if (now - this.pointer.lastHover < 70) return;
    this.pointer.lastHover = now;
    const hit = this.pick(e.clientX, e.clientY);
    this.renderer.domElement.style.cursor = hit ? 'pointer' : '';
    const rect = this.renderer.domElement.getBoundingClientRect();
    this.events.onHover?.(hit, e.clientX - rect.left, e.clientY - rect.top);
  };

  private onPointerLeave = () => this.events.onHover?.(null, 0, 0);

  private onDoubleClick = (e: MouseEvent) => {
    if (!this.pick(e.clientX, e.clientY) && this.following) this.follow(null);
  };

  // ------------------------------------------------------------------ frame loop

  private updateSun() {
    const [x, y, z] = sunDirection(this.simMs);
    this.sun.set(x, y, z);
    this.sunLight.position.copy(this.sun).multiplyScalar(10);
  }

  private animate = (now: number) => {
    if (this.disposed) return;
    this.raf = requestAnimationFrame(this.animate);
    const dtReal = Math.min((now - this.lastFrame) / 1000, 0.25);
    this.lastFrame = now;
    this.fps = this.fps * 0.95 + (dtReal > 0 ? 1 / dtReal : 60) * 0.05;
    if (this.liveLock) this.simMs = Date.now();
    else if (this.playing) this.simMs += dtReal * 1000 * this.speed;

    this.updateSun();
    this.earthGroup.rotation.y = gmstAt(this.simMs);
    const camDist = this.camera.position.length();
    this.atmosphereMat.side = camDist > 1.14 ? THREE.FrontSide : THREE.BackSide;

    for (const l of this.layers.values()) {
      l.material.uniforms.uDt.value = (this.simMs - l.t0Ms) / 1000;
      if (l.bornMs !== null) l.material.uniforms.uAgeS.value = (this.simMs - l.bornMs) / 1000;
      l.material.uniforms.uScale.value = Math.min(Math.max(this.container.clientHeight / 900, 0.85), 1.35);
    }

    const pulse = this.reduceMotion ? 1 : 0.5 + 0.5 * Math.sin(now / 280);
    for (const t of this.trackers.values()) {
      this.updateTracker(t);
      t.markerMat.uniforms.uPulse.value = pulse;
    }

    if (this.flash) {
      const age = (this.simMs - this.flash.atMs) / 1000;
      const on = age >= 0 && age < 150;
      this.flash.sprite.visible = on;
      if (on) {
        const k = age / 150;
        this.flash.sprite.scale.setScalar(0.02 + 0.22 * Math.sqrt(k));
        this.flash.sprite.material.opacity = (1 - k) ** 1.5;
      }
    }

    // Camera: scripted flight, then follow.
    if (this.flight) {
      const f = this.flight;
      const u = Math.min((now - f.t0) / f.dur, 1);
      const e = u < 0.5 ? 4 * u * u * u : 1 - (-2 * u + 2) ** 3 / 2;
      let toTgt = f.toTgt;
      let toCam = f.toCam;
      if (f.followAfter) {
        // The target keeps moving during the flight: chase its current position.
        const t = this.trackers.get(f.followAfter);
        if (t?.valid) {
          const shift = TMP.copy(t.pos).sub(f.toTgt);
          toTgt = t.pos;
          toCam = TMP2.copy(f.toCam).add(shift);
        }
      }
      this.controls.target.lerpVectors(f.fromTgt, toTgt, e);
      this.camera.position.lerpVectors(f.fromCam, toCam, e);
      if (u >= 1) {
        this.following = f.followAfter;
        this.flight = null;
      }
    } else if (this.following) {
      const t = this.trackers.get(this.following);
      if (t?.valid) {
        const delta = TMP.copy(t.pos).sub(this.controls.target);
        this.controls.target.add(delta);
        this.camera.position.add(delta);
      }
    }
    this.controls.update();

    this.composer.render();
    this.updateLabels();

    if (!this.workerBusy && this.layers.size) {
      this.workerBusy = true;
      this.post({ type: 'tick', id: ++this.tickId, timeMs: this.simMs });
    }
    if (now - this.lastTickEmit > 100) {
      this.lastTickEmit = now;
      this.events.onTick?.({
        simMs: this.simMs,
        speed: this.speed,
        playing: this.playing,
        fps: this.fps,
        following: this.following,
      });
    }
  };

  private updateLabels() {
    const w = this.container.clientWidth;
    const h = this.container.clientHeight;
    const cam = this.camera.position;
    const v = new THREE.Vector3();
    const place = (el: HTMLElement, p: THREE.Vector3, visible: boolean) => {
      if (visible) {
        v.copy(p).project(this.camera);
        visible = v.z < 1 && v.z > -1 && !occludedByEarth(cam, p);
      }
      el.style.display = visible ? '' : 'none';
      if (visible) el.style.transform = `translate(${((v.x * 0.5 + 0.5) * w).toFixed(1)}px, ${((-v.y * 0.5 + 0.5) * h).toFixed(1)}px)`;
    };
    for (const t of this.trackers.values()) place(t.label, t.pos, t.shown);

    if (this.link) {
      const a = this.trackers.get(this.link.a);
      const b = this.trackers.get(this.link.b);
      const ok = !!(a?.shown && b?.shown);
      this.link.line.visible = ok;
      if (ok) {
        this.link.line.geometry.setPositions([a!.pos.x, a!.pos.y, a!.pos.z, b!.pos.x, b!.pos.y, b!.pos.z]);
        const km = a!.pos.distanceTo(b!.pos) * EARTH_R_KM;
        this.link.label.textContent = km < 10 ? `${km.toFixed(3)} km` : `${km.toLocaleString('en-US', { maximumFractionDigits: 0 })} km`;
        place(this.link.label, TMP.copy(a!.pos).add(b!.pos).multiplyScalar(0.5), true);
      } else {
        this.link.label.style.display = 'none';
      }
    }
  }

  private resize() {
    const w = this.container.clientWidth;
    const h = this.container.clientHeight;
    if (!w || !h) return;
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
    this.renderer.setSize(w, h);
    this.composer.setSize(w, h);
    this.bloom.resolution.set(w, h);
    for (const m of this.lineMats) m.resolution.set(w, h);
  }

  dispose() {
    this.disposed = true;
    cancelAnimationFrame(this.raf);
    this.resizeObs.disconnect();
    this.worker.terminate();
    for (const key of [...this.trackers.keys()]) this.removeTracker(key);
    for (const id of [...this.layers.keys()]) this.removeLayer(id);
    this.setLink(null);
    this.setFlash(null);
    this.flashTex.dispose();
    this.controls.dispose();
    this.scene.traverse((o) => {
      const mesh = o as THREE.Mesh;
      mesh.geometry?.dispose();
      const mat = mesh.material as THREE.Material | undefined;
      mat?.dispose();
    });
    this.composer.dispose();
    this.renderer.dispose();
    this.renderer.domElement.remove();
    this.labelRoot.remove();
  }
}
