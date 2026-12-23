import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { Link } from 'react-router';
import * as THREE from 'three';
import {
  api,
  type Analysis,
  type Conjunction,
  type LiveAnalysis,
  type LiveCatalog,
  type Run,
} from '../api';
import { fmtMeters, fmtPc, TIER_COLORS } from '../lib';
import { type Hit, ISS_MODEL_SCALE, LiveScene, POINT_CLASS, POINT_COLORS, type TickInfo, type TrackerSpec } from '../live/LiveScene';
import { apsides, EARTH_R_KM, geodetic, inShadow, periodMin, satrecAt, sunDirection } from '../live/sgp';

const ISS = 25544;
const TIANGONG = 48274;
const SPEEDS = [1, 10, 60, 300, 1800];
const CLASS_LABELS = ['Payloads', 'Rocket bodies', 'Debris', 'Unknown'];

type Selection =
  | { kind: 'object'; layer: 'catalog' | 'fragments' | 'shell'; index: number }
  | { kind: 'conjunction'; conj: Conjunction }
  | null;

function toScene(teme: number[]): THREE.Vector3 {
  return new THREE.Vector3(teme[0] / EARTH_R_KM, teme[2] / EARTH_R_KM, -teme[1] / EARTH_R_KM);
}

function fmtClock(ms: number): { date: string; time: string } {
  const iso = new Date(ms).toISOString();
  return { date: iso.slice(0, 10), time: iso.slice(11, 19) };
}

function fmtOffset(ms: number): string {
  const s = Math.abs(ms) / 1000;
  const sign = ms >= 0 ? '+' : '−';
  if (s < 60) return `${sign}${s.toFixed(0)} s`;
  if (s < 3600) return `${sign}${Math.floor(s / 60)} min`;
  if (s < 172800) return `${sign}${Math.floor(s / 3600)} h ${Math.floor((s % 3600) / 60)} min`;
  return `${sign}${(s / 86400).toFixed(1)} d`;
}

function fmtUntil(ms: number): string {
  if (ms < 0) return `${fmtOffset(-ms).slice(1)} ago`;
  return `in ${fmtOffset(ms).slice(1)}`;
}

function fmtLat(d: number) {
  return `${Math.abs(d).toFixed(2)}° ${d >= 0 ? 'N' : 'S'}`;
}

function fmtLon(d: number) {
  return `${Math.abs(d).toFixed(2)}° ${d >= 0 ? 'E' : 'W'}`;
}

const TYPE_NAMES = ['Payload', 'Rocket body', 'Debris', 'Unknown'];

export default function Live() {
  const hostRef = useRef<HTMLDivElement>(null);
  const sceneRef = useRef<LiveScene | null>(null);
  const searchRef = useRef<HTMLInputElement>(null);

  const [catalog, setCatalog] = useState<LiveCatalog>();
  const [error, setError] = useState<string>();
  const [run, setRun] = useState<Run>();
  const [conjs, setConjs] = useState<Conjunction[]>([]);
  const [sims, setSims] = useState<Analysis[]>([]);
  const [sim, setSim] = useState<LiveAnalysis | null>(null);
  const [simLoading, setSimLoading] = useState<number | null>(null);
  const [tick, setTick] = useState<TickInfo>();
  const [selection, setSelection] = useState<Selection>(null);
  const [hover, setHover] = useState<{ hit: Hit; x: number; y: number } | null>(null);
  const [visible, setVisible] = useState([true, true, true, true]);
  const [opts, setOpts] = useState({ lights: true, grid: false, bloom: true });
  const [reverse, setReverse] = useState(false);
  const [query, setQuery] = useState('');
  const [listMode, setListMode] = useState<'next' | 'risk'>('next');
  const [objConjs, setObjConjs] = useState<Conjunction[]>([]);
  const [panelsOpen, setPanelsOpen] = useState(true);

  const indexOf = useMemo(() => {
    const m = new Map<number, number>();
    catalog?.norad_id.forEach((id, i) => m.set(id, i));
    return m;
  }, [catalog]);

  const counts = useMemo(() => {
    const c = [0, 0, 0, 0];
    catalog?.type_code.forEach((t) => c[t]++);
    return c;
  }, [catalog]);

  // ---------------------------------------------------------------- scene lifecycle

  const pickRef = useRef<(hit: Hit | null) => void>(() => {});

  useEffect(() => {
    const scene = new LiveScene(hostRef.current!, {
      onTick: setTick,
      onHover: (hit, x, y) => setHover(hit ? { hit, x, y } : null),
      onPick: (hit) => pickRef.current(hit),
    });
    sceneRef.current = scene;
    return () => {
      scene.dispose();
      sceneRef.current = null;
    };
  }, []);

  useEffect(() => {
    let cancelled = false;
    Promise.all([api.liveCatalog(), api.runs(1), api.conjunctions({ limit: 300, sort: '-pc' }), api.analyses()])
      .then(([cat, runs, cj, analyses]) => {
        if (cancelled) return;
        setCatalog(cat);
        setRun(runs.find((r) => r.status === 'succeeded') ?? runs[0]);
        setConjs(cj.items);
        setSims(analyses.filter((a) => a.status === 'succeeded' && (a.kind === 'breakup' || a.kind === 'constellation')));
      })
      .catch((e: Error) => !cancelled && setError(e.message));
    return () => {
      cancelled = true;
    };
  }, []);

  // Pinned stations: always labelled; the ISS also shows its orbit, ground track and the
  // footprint of the region that can see it.
  const pinnedSpec = useCallback(
    (norad: number, selected: boolean): TrackerSpec | null => {
      const i = indexOf.get(norad);
      if (!catalog || i === undefined) return null;
      const sat = satrecAt(catalog.elements, i, norad);
      if (!sat) return null;
      if (norad === ISS) {
        return {
          key: 'iss',
          label: 'ISS',
          sublabel: 'International Space Station',
          sat,
          color: '#ffd166',
          orbit: true,
          groundTrack: true,
          footprint: true,
          model: 'iss',
          size: 26,
        };
      }
      return {
        key: 'css',
        label: 'Tiangong',
        sublabel: 'Chinese Space Station',
        sat,
        color: '#ff7ab6',
        orbit: selected,
        groundTrack: selected,
        size: 22,
      };
    },
    [catalog, indexOf],
  );

  useEffect(() => {
    const scene = sceneRef.current;
    if (!scene || !catalog) return;
    scene.loadLayer('catalog', catalog.elements, catalog.type_code);
    for (const n of [ISS, TIANGONG]) {
      const spec = pinnedSpec(n, false);
      if (spec) scene.setTracker(spec);
    }
    const iss = indexOf.get(ISS);
    if (iss !== undefined) setSelection({ kind: 'object', layer: 'catalog', index: iss });
  }, [catalog, indexOf, pinnedSpec]);

  // ---------------------------------------------------------------- selection

  const clearSelectionTrackers = useCallback(() => {
    const scene = sceneRef.current;
    if (!scene) return;
    for (const k of ['sel', 'cA', 'cB']) scene.removeTracker(k);
    const css = pinnedSpec(TIANGONG, false);
    if (css && scene.hasTracker('css')) scene.setTracker(css);
  }, [pinnedSpec]);

  const objectSat = useCallback(
    (layer: 'catalog' | 'fragments' | 'shell', index: number) => {
      const cols = layer === 'catalog' ? catalog?.elements : sim?.elements;
      return cols ? satrecAt(cols, index) : null;
    },
    [catalog, sim],
  );

  const objectName = useCallback(
    (layer: 'catalog' | 'fragments' | 'shell', index: number): string => {
      if (layer === 'catalog') return catalog?.name[index] ?? `#${index}`;
      if (layer === 'fragments' && sim?.kind === 'breakup')
        return `Fragment ${index + 1} · ${(sim.lc_m[index] * 100).toFixed(0)} cm`;
      return `Shell satellite ${index + 1}`;
    },
    [catalog, sim],
  );

  const selectObject = useCallback(
    (layer: 'catalog' | 'fragments' | 'shell', index: number, fly = false) => {
      const scene = sceneRef.current;
      if (!scene) return;
      clearSelectionTrackers();
      setSelection({ kind: 'object', layer, index });
      const norad = layer === 'catalog' ? catalog?.norad_id[index] : undefined;
      let key = 'sel';
      if (norad === ISS) key = 'iss';
      else if (norad === TIANGONG) {
        const spec = pinnedSpec(TIANGONG, true);
        if (spec) scene.setTracker(spec);
        key = 'css';
      } else {
        const sat = objectSat(layer, index);
        if (!sat) return;
        const cls = layer === 'catalog' ? catalog!.type_code[index] : layer === 'fragments' ? POINT_CLASS.fragment : POINT_CLASS.shell;
        scene.setTracker({
          key: 'sel',
          label: objectName(layer, index),
          sublabel: norad ? `NORAD ${norad}` : undefined,
          sat,
          color: cls === POINT_CLASS.payload ? '#ffffff' : POINT_COLORS[cls],
          orbit: true,
          groundTrack: true,
        });
      }
      if (fly) {
        const st = scene.trackerState(key);
        if (st) scene.lookAtPoint(st.pos.clone(), 0.9);
      }
    },
    [catalog, clearSelectionTrackers, objectName, objectSat, pinnedSpec],
  );

  const focusConjunction = useCallback(
    (c: Conjunction) => {
      const scene = sceneRef.current;
      if (!scene || !catalog) return;
      clearSelectionTrackers();
      setSelection({ kind: 'conjunction', conj: c });
      const ia = indexOf.get(c.primary_norad);
      const ib = indexOf.get(c.secondary_norad);
      if (ia === undefined || ib === undefined) return;
      const sa = satrecAt(catalog.elements, ia, c.primary_norad);
      const sb = satrecAt(catalog.elements, ib, c.secondary_norad);
      if (!sa || !sb) return;
      scene.setTracker({ key: 'cA', label: c.primary_name, sublabel: 'primary', sat: sa, color: '#56d4ff', orbit: true });
      scene.setTracker({ key: 'cB', label: c.secondary_name, sublabel: 'secondary', sat: sb, color: '#ff8a5b', orbit: true });
      scene.setLink({ a: 'cA', b: 'cB' });
      const tca = Date.parse(c.tca);
      // Start 90 s out and play at 5x: about 18 s to closest approach.
      scene.setTime(tca - 90_000);
      scene.setSpeed(5);
      setReverse(false);
      scene.setPlaying(true);
      scene.lookAtPoint(toScene(c.primary_state), 0.3);
    },
    [catalog, clearSelectionTrackers, indexOf],
  );

  pickRef.current = (hit) => {
    if (!hit) return;
    if (hit.kind === 'tracker') {
      const map: Record<string, number | undefined> = { iss: indexOf.get(ISS), css: indexOf.get(TIANGONG) };
      if (hit.key in map && map[hit.key] !== undefined) selectObject('catalog', map[hit.key]!);
      else if ((hit.key === 'cA' || hit.key === 'cB') && selection?.kind === 'conjunction') {
        const n = hit.key === 'cA' ? selection.conj.primary_norad : selection.conj.secondary_norad;
        const i = indexOf.get(n);
        if (i !== undefined) selectObject('catalog', i);
      }
      return;
    }
    selectObject(hit.layer, hit.index);
  };

  // Close approaches involving the selected catalog object.
  const selectedNorad = selection?.kind === 'object' && selection.layer === 'catalog' ? catalog?.norad_id[selection.index] : undefined;
  useEffect(() => {
    if (selectedNorad === undefined) {
      setObjConjs([]);
      return;
    }
    let cancelled = false;
    api
      .conjunctions({ norad_id: selectedNorad, limit: 5, sort: '-pc' })
      .then((r) => !cancelled && setObjConjs(r.items))
      .catch(() => !cancelled && setObjConjs([]));
    return () => {
      cancelled = true;
    };
  }, [selectedNorad]);

  // ---------------------------------------------------------------- simulations

  const clearSim = useCallback(() => {
    const scene = sceneRef.current;
    if (!scene) return;
    scene.removeLayer('fragments');
    scene.removeLayer('shell');
    scene.hideAfter('catalog', [], null);
    scene.removeTracker('pA');
    scene.removeTracker('pB');
    if (scene.followingKey === 'cloud') scene.follow(null);
    scene.removeTracker('cloud');
    scene.setFlash(null);
    setSim(null);
    if (selection?.kind === 'object' && selection.layer !== 'catalog') {
      clearSelectionTrackers();
      setSelection(null);
    }
  }, [clearSelectionTrackers, selection]);

  const loadSim = useCallback(
    async (a: Analysis) => {
      const scene = sceneRef.current;
      if (!scene || !catalog) return;
      setSimLoading(a.id);
      try {
        const data = await api.liveAnalysis(a.id);
        clearSim();
        if (data.kind === 'breakup') {
          const when = Date.parse(data.when);
          scene.loadLayer('fragments', data.elements, POINT_CLASS.fragment, { bornMs: when });
          const parents = data.parents.map((p) => indexOf.get(p.norad_id)).filter((i): i is number => i !== undefined);
          scene.hideAfter('catalog', parents, when);
          data.parents.forEach((p, k) => {
            const i = indexOf.get(p.norad_id);
            const sat = i !== undefined ? satrecAt(catalog.elements, i, p.norad_id) : null;
            if (sat)
              scene.setTracker({
                key: k ? 'pB' : 'pA',
                label: p.name,
                sublabel: 'collides',
                sat,
                color: '#ff4d5e',
                orbit: true,
                untilMs: when,
              });
          });
          scene.setLink({ a: 'pA', b: 'pB' });
          // The cloud's centre of mass keeps to the heavier parent's orbit: a camera that
          // follows it sees the approach, the impact and then the fragments streaming apart.
          const heavy = indexOf.get(data.parents[0].norad_id);
          const heavySat = heavy !== undefined ? satrecAt(catalog.elements, heavy, data.parents[0].norad_id) : null;
          if (heavySat)
            scene.setTracker({
              key: 'cloud',
              label: 'Debris cloud',
              sublabel: `${data.count.toLocaleString('en-US')} fragments ≥ 10 cm`,
              sat: heavySat,
              color: '#ffb347',
              size: 0,
              fromMs: when,
            });
          const point = toScene(data.collision_teme_km);
          scene.setFlash({ pos: point, ms: when });
          scene.setTime(when - 100_000);
          scene.setSpeed(10);
          setReverse(false);
          scene.setPlaying(true);
          scene.follow('cloud', 0.42);
        } else {
          scene.loadLayer('shell', data.elements, POINT_CLASS.shell);
          scene.setTime(Date.now());
          scene.setSpeed(60);
          setReverse(false);
          scene.setPlaying(true);
          scene.frameView(true);
        }
        setSim(data);
      } catch (e) {
        setError((e as Error).message);
      } finally {
        setSimLoading(null);
      }
    },
    [catalog, clearSim, indexOf],
  );

  // Deep links, e.g. /?follow=iss, /?object=25544, /?conjunction=963, /?sim=6,
  // /?t=2026-12-21T13:56:00Z&speed=60 — shareable views of a replay or an object.
  const deepLinked = useRef(false);
  const actions = useRef({ selectObject, focusConjunction, loadSim });
  actions.current = { selectObject, focusConjunction, loadSim };
  useEffect(() => {
    const scene = sceneRef.current;
    if (!catalog || !scene || deepLinked.current) return;
    deepLinked.current = true;
    const q = new URLSearchParams(window.location.search);
    const a = actions.current;
    const follow = q.get('follow');
    if (follow === 'iss' || follow === 'tiangong') {
      const i = indexOf.get(follow === 'iss' ? ISS : TIANGONG);
      if (i !== undefined) {
        a.selectObject('catalog', i);
        scene.follow(follow === 'iss' ? 'iss' : 'css');
      }
    }
    const obj = Number(q.get('object'));
    if (obj && indexOf.has(obj)) {
      a.selectObject('catalog', indexOf.get(obj)!, !follow);
      if (follow === '1') scene.follow(focusKey({ kind: 'object', layer: 'catalog', index: indexOf.get(obj)! }, catalog));
    }
    const conj = Number(q.get('conjunction'));
    if (conj) api.conjunction(conj).then((c) => a.focusConjunction(c)).catch((e: Error) => setError(e.message));
    const simId = Number(q.get('sim'));
    const target = sims.find((x) => x.id === simId);
    const t = q.get('t');
    const speedParam = Number(q.get('speed'));
    const timing = () => {
      if (t && !Number.isNaN(Date.parse(t))) scene.setTime(Date.parse(t));
      if (speedParam) scene.setSpeed(speedParam);
    };
    if (target) a.loadSim(target).then(timing);
    else timing();
  }, [catalog, indexOf, sims]);

  // ---------------------------------------------------------------- controls

  const scene = sceneRef.current;
  const simMs = tick?.simMs ?? Date.now();
  const speed = tick?.speed ?? 1;
  const playing = tick?.playing ?? true;
  const live = playing && speed === 1 && Math.abs(simMs - Date.now()) < 5000;

  const setSpeed = (s: number, rev = reverse) => scene?.setSpeed(rev ? -s : s);
  const togglePlay = () => scene?.setPlaying(!playing);
  const goLive = () => {
    setReverse(false);
    scene?.goLive();
  };

  useEffect(() => {
    scene?.setCityLights(opts.lights);
    scene?.setGrid(opts.grid);
    scene?.setBloom(opts.bloom);
  }, [opts, scene]);

  useEffect(() => {
    visible.forEach((v, k) => scene?.setClassVisible(k, v));
  }, [visible, scene]);

  // Keyboard: space play/pause, L live, F follow, Esc release, / search, , . speed.
  const keyState = useRef({ togglePlay, goLive, speed, reverse, selection });
  keyState.current = { togglePlay, goLive, speed, reverse, selection };
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const el = e.target as HTMLElement;
      if (el.tagName === 'INPUT' || el.tagName === 'TEXTAREA' || e.metaKey || e.ctrlKey) return;
      const s = sceneRef.current;
      const k = keyState.current;
      if (!s) return;
      if (e.key === ' ') {
        e.preventDefault();
        k.togglePlay();
      } else if (e.key === 'l' || e.key === 'L') k.goLive();
      else if (e.key === 'f' || e.key === 'F') {
        const key = focusKey(k.selection, catalog);
        if (key) s.follow(s.followingKey === key ? null : key);
      } else if (e.key === 'Escape') {
        if (s.followingKey) s.follow(null);
      } else if (e.key === '/') {
        e.preventDefault();
        searchRef.current?.focus();
      } else if (e.key === '.' || e.key === ',') {
        const i = SPEEDS.indexOf(Math.abs(k.speed));
        const next = SPEEDS[Math.max(0, Math.min(SPEEDS.length - 1, (i < 0 ? 0 : i) + (e.key === '.' ? 1 : -1)))];
        s.setSpeed(k.reverse ? -next : next);
      }
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [catalog]);

  // ---------------------------------------------------------------- derived

  const results = useMemo(() => {
    const q = query.trim().toUpperCase();
    if (!catalog || q.length < 2) return [];
    const out: number[] = [];
    const id = Number(q);
    if (Number.isInteger(id) && indexOf.has(id)) out.push(indexOf.get(id)!);
    for (let i = 0; i < catalog.count && out.length < 8; i++) {
      if (catalog.name[i].toUpperCase().includes(q) && !out.includes(i)) out.push(i);
    }
    return out;
  }, [query, catalog, indexOf]);

  const windowStart = run ? Date.parse(run.window_start) : simMs - 36 * 3600_000;
  const windowEnd = run ? windowStart + run.horizon_hours * 3600_000 : simMs + 36 * 3600_000;
  const notable = useMemo(() => conjs.filter((c) => c.risk_tier !== 'green'), [conjs]);
  const upcoming = useMemo(() => {
    if (listMode === 'risk') return conjs.slice(0, 8);
    return conjs
      .filter((c) => Date.parse(c.tca) > simMs && c.pc >= 1e-6)
      .sort((a, b) => Date.parse(a.tca) - Date.parse(b.tca))
      .slice(0, 8);
    // Re-sort at most every ~10 s of simulated time.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [conjs, listMode, Math.floor(simMs / 10_000)]);

  const fKey = focusKey(selection, catalog);
  const telemetry = useMemo(() => {
    if (!scene || !fKey) return null;
    const st = scene.trackerState(fKey);
    if (!st) return null;
    const p = [st.pos.x, st.pos.y, st.pos.z];
    const g = geodetic(p, simMs);
    return {
      ...g,
      speedKms: st.vel.length() * EARTH_R_KM,
      sunlit: !inShadow(p, sunDirection(simMs)),
    };
    // Recomputed on every clock tick.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [scene, fKey, simMs]);

  const hoverText = (() => {
    if (!hover) return null;
    const h = hover.hit;
    if (h.kind === 'tracker') {
      const names: Record<string, string> = { iss: 'ISS (ZARYA)', css: 'CSS (TIANHE)' };
      if (names[h.key]) return names[h.key];
      if (selection?.kind === 'conjunction') return h.key === 'cA' ? selection.conj.primary_name : selection.conj.secondary_name;
      return null;
    }
    const type = h.layer === 'catalog' ? TYPE_NAMES[catalog?.type_code[h.index] ?? 3] : h.layer === 'fragments' ? 'Simulated fragment' : 'Hypothetical';
    return `${objectName(h.layer, h.index)} · ${type}`;
  })();

  const clock = fmtClock(simMs);
  const following = tick?.following ?? null;

  return (
    <div className="live">
      <div className="live-stage" ref={hostRef} />

      {hover && hoverText && (
        <div className="live-tip" style={{ transform: `translate(${hover.x + 14}px, ${hover.y + 12}px)` }}>
          {hoverText}
        </div>
      )}

      {/* ------------------------------------------------ top-left: clock */}
      <div className="live-hud live-clock">
        <div className="live-status">
          {live ? (
            <span className="pill-live">
              <i /> LIVE
            </span>
          ) : (
            <span className="pill-sim" title="Simulation time differs from the wall clock">
              {simMs < Date.now() ? 'REPLAY' : 'FORECAST'} {fmtOffset(simMs - Date.now())}
            </span>
          )}
          <span className="faint mono">{catalog ? `${catalog.count.toLocaleString('en-US')} objects` : 'loading catalog…'}</span>
        </div>
        <div className="live-time mono">
          {clock.time}
          <span>UTC</span>
        </div>
        <div className="live-date mono">{clock.date}</div>
      </div>

      {/* ------------------------------------------------ top-right: search */}
      <div className="live-hud live-search">
        <input
          ref={searchRef}
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === 'Enter' && results[0] !== undefined) {
              selectObject('catalog', results[0], true);
              setQuery('');
              searchRef.current?.blur();
            } else if (e.key === 'Escape') {
              setQuery('');
              searchRef.current?.blur();
            }
          }}
          placeholder="Search name or NORAD id   /"
          aria-label="Search objects"
        />
        {results.length > 0 && (
          <ul className="live-results" role="listbox">
            {results.map((i) => (
              <li key={i}>
                <button
                  onClick={() => {
                    selectObject('catalog', i, true);
                    setQuery('');
                  }}
                >
                  <span>{catalog!.name[i]}</span>
                  <span className="mono faint">
                    {catalog!.norad_id[i]} · {TYPE_NAMES[catalog!.type_code[i]]}
                  </span>
                </button>
              </li>
            ))}
          </ul>
        )}
      </div>

      <button className="live-hud live-collapse" onClick={() => setPanelsOpen((o) => !o)} aria-expanded={panelsOpen}>
        {panelsOpen ? 'Hide panels' : 'Show panels'}
      </button>

      {panelsOpen && (
        <>
          {/* ------------------------------------------------ left: layers + simulations */}
          <aside className="live-hud live-left">
            <section>
              <h3>Layers</h3>
              {CLASS_LABELS.map((label, k) => (
                <label key={label} className="live-toggle">
                  <input
                    type="checkbox"
                    checked={visible[k]}
                    onChange={(e) => setVisible((v) => v.map((x, j) => (j === k ? e.target.checked : x)))}
                  />
                  <i style={{ background: POINT_COLORS[k] }} />
                  <span>{label}</span>
                  <span className="mono faint">{counts[k].toLocaleString('en-US')}</span>
                </label>
              ))}
              <div className="live-chips">
                {(
                  [
                    ['lights', 'City lights'],
                    ['grid', 'Grid'],
                    ['bloom', 'Glow'],
                  ] as const
                ).map(([k, label]) => (
                  <button key={k} className={opts[k] ? 'on' : ''} aria-pressed={opts[k]} onClick={() => setOpts((o) => ({ ...o, [k]: !o[k] }))}>
                    {label}
                  </button>
                ))}
              </div>
              <p className="live-note">Objects in Earth&apos;s shadow are drawn dim; sunlit ones glint.</p>
            </section>

            <section>
              <h3>Stations</h3>
              <div className="live-stations">
                <button
                  onClick={() => {
                    const i = indexOf.get(ISS);
                    if (i === undefined) return;
                    selectObject('catalog', i);
                    scene?.follow('iss');
                  }}
                  className={following === 'iss' ? 'on' : ''}
                >
                  <i style={{ background: '#ffd166' }} /> Ride along with the ISS
                </button>
                <button
                  onClick={() => {
                    const i = indexOf.get(TIANGONG);
                    if (i === undefined) return;
                    selectObject('catalog', i);
                    scene?.follow('css');
                  }}
                  className={following === 'css' ? 'on' : ''}
                >
                  <i style={{ background: '#ff7ab6' }} /> Ride along with Tiangong
                </button>
              </div>
            </section>

            <section>
              <h3>Simulations</h3>
              {sims.length === 0 && <p className="live-note">Run a breakup or scenario analysis to replay it here.</p>}
              <div className="live-sims">
                {sims.map((a) => (
                  <button
                    key={a.id}
                    className={sim?.analysis_id === a.id ? 'on' : ''}
                    disabled={simLoading !== null}
                    onClick={() => (sim?.analysis_id === a.id ? clearSim() : loadSim(a))}
                  >
                    <span className="live-sim-kind">{a.kind === 'breakup' ? 'Breakup' : 'Mega-constellation'}</span>
                    <span>{a.kind === 'breakup' ? breakupTitle(a, conjs) : a.title}</span>
                    {simLoading === a.id && <span className="faint">loading…</span>}
                  </button>
                ))}
              </div>
              {sim && <SimCard sim={sim} simMs={simMs} onSpeed={(s) => setSpeed(s, false)} onClear={clearSim} />}
            </section>
          </aside>

          {/* ------------------------------------------------ right: selection + approaches */}
          <aside className="live-hud live-right">
            {selection?.kind === 'object' && (
              <ObjectCard
                selection={selection}
                catalog={catalog}
                sim={sim}
                name={objectName(selection.layer, selection.index)}
                telemetry={telemetry}
                following={!!fKey && following === fKey}
                onFollow={() => fKey && scene?.follow(following === fKey ? null : fKey)}
                onClose={() => {
                  clearSelectionTrackers();
                  setSelection(null);
                }}
                conjs={objConjs}
                onConj={focusConjunction}
                simMs={simMs}
              />
            )}
            {selection?.kind === 'conjunction' && (
              <ConjunctionCard
                c={selection.conj}
                simMs={simMs}
                hasBreakup={sims.find((a) => a.kind === 'breakup' && a.params.conjunction_id === selection.conj.id)}
                onReplay={() => focusConjunction(selection.conj)}
                onBreakup={loadSim}
                onClose={() => {
                  clearSelectionTrackers();
                  setSelection(null);
                }}
              />
            )}

            <section className="live-approaches">
              <div className="live-tabs" role="tablist">
                <h3>Close approaches</h3>
                <button role="tab" aria-selected={listMode === 'next'} className={listMode === 'next' ? 'on' : ''} onClick={() => setListMode('next')}>
                  Next
                </button>
                <button role="tab" aria-selected={listMode === 'risk'} className={listMode === 'risk' ? 'on' : ''} onClick={() => setListMode('risk')}>
                  Highest Pc
                </button>
              </div>
              {upcoming.length === 0 && <p className="live-note">No screened approaches ahead in this window.</p>}
              <ul>
                {upcoming.map((c) => (
                  <li key={c.id}>
                    <button
                      onClick={() => focusConjunction(c)}
                      className={selection?.kind === 'conjunction' && selection.conj.id === c.id ? 'on' : ''}
                    >
                      <i style={{ background: TIER_COLORS[c.risk_tier] }} />
                      <span className="live-ap-names">
                        {c.primary_name} <span className="faint">×</span> {c.secondary_name}
                      </span>
                      <span className="live-ap-meta mono">
                        <span>{fmtUntil(Date.parse(c.tca) - simMs)}</span>
                        <span>{fmtMeters(c.miss_km)}</span>
                        <span style={{ color: TIER_COLORS[c.risk_tier] }}>Pc {fmtPc(c.pc)}</span>
                      </span>
                    </button>
                  </li>
                ))}
              </ul>
            </section>
          </aside>
        </>
      )}

      {/* ------------------------------------------------ bottom: timeline */}
      <div className="live-hud live-timeline">
        <div className="live-transport">
          <button className="live-play" onClick={togglePlay} aria-label={playing ? 'Pause' : 'Play'}>
            {playing ? (
              <svg viewBox="0 0 16 16" aria-hidden>
                <rect x="3" y="2" width="3.5" height="12" rx="1" />
                <rect x="9.5" y="2" width="3.5" height="12" rx="1" />
              </svg>
            ) : (
              <svg viewBox="0 0 16 16" aria-hidden>
                <path d="M4 2.5v11l10-5.5z" />
              </svg>
            )}
          </button>
          <button
            className={`live-rev ${reverse ? 'on' : ''}`}
            onClick={() => {
              setReverse(!reverse);
              setSpeed(Math.abs(speed), !reverse);
            }}
            aria-pressed={reverse}
            title="Run time backwards"
          >
            ◀◀
          </button>
          <div className="live-speeds" role="group" aria-label="Playback speed">
            {SPEEDS.map((s) => (
              <button key={s} className={Math.abs(speed) === s ? 'on' : ''} onClick={() => setSpeed(s)}>
                {s}×
              </button>
            ))}
          </div>
          <button className={`live-golive ${live ? 'on' : ''}`} onClick={goLive}>
            <i /> Live
          </button>
        </div>
        <div className="live-track">
          <div className="live-ticks" aria-hidden>
            {notable.map((c) => {
              const x = (Date.parse(c.tca) - windowStart) / (windowEnd - windowStart);
              if (x < 0 || x > 1) return null;
              return <span key={c.id} style={{ left: `${x * 100}%`, background: TIER_COLORS[c.risk_tier] }} title={`${c.primary_name} × ${c.secondary_name}`} />;
            })}
            {sim?.kind === 'breakup' &&
              (() => {
                const x = (Date.parse(sim.when) - windowStart) / (windowEnd - windowStart);
                return x >= 0 && x <= 1 ? <b className="live-tick-flash" style={{ left: `${x * 100}%` }} /> : null;
              })()}
            {(() => {
              const x = (Date.now() - windowStart) / (windowEnd - windowStart);
              return x >= 0 && x <= 1 ? <em className="live-tick-now" style={{ left: `${x * 100}%` }} /> : null;
            })()}
          </div>
          <input
            type="range"
            min={windowStart}
            max={windowEnd}
            step={1000}
            value={Math.min(Math.max(simMs, windowStart), windowEnd)}
            onChange={(e) => scene?.setTime(Number(e.target.value))}
            aria-label="Simulation time"
          />
          <div className="live-track-labels mono faint">
            <span>{fmtClock(windowStart).date} {fmtClock(windowStart).time.slice(0, 5)}</span>
            <span>screening window · {run ? `${run.horizon_hours} h` : ''} · red/amber ticks are high-Pc approaches</span>
            <span>{fmtClock(windowEnd).date} {fmtClock(windowEnd).time.slice(0, 5)}</span>
          </div>
        </div>
      </div>

      {following === 'iss' && (
        <div className="live-hud live-banner">
          Riding along with the ISS · model shown {ISS_MODEL_SCALE}× actual size · arrays track the Sun · <kbd>Esc</kbd> to release
        </div>
      )}
      {error && (
        <div className="live-hud live-error" role="alert">
          {error}. Start the API with <code>uv run orbitml serve</code> and run <code>orbitml run</code> once.
        </div>
      )}
      {!catalog && !error && <div className="live-loading">Loading the catalog and propagating 19,000+ orbits…</div>}
    </div>
  );
}

function focusKey(selection: Selection, catalog?: LiveCatalog): string | null {
  if (selection?.kind !== 'object') return null;
  if (selection.layer === 'catalog') {
    const n = catalog?.norad_id[selection.index];
    if (n === ISS) return 'iss';
    if (n === TIANGONG) return 'css';
  }
  return 'sel';
}

function breakupTitle(a: Analysis, conjs: Conjunction[]): string {
  const c = conjs.find((x) => x.id === a.params.conjunction_id);
  return c ? `${c.primary_name} × ${c.secondary_name}` : a.title;
}

// ---------------------------------------------------------------- cards

function ObjectCard(props: {
  selection: { kind: 'object'; layer: 'catalog' | 'fragments' | 'shell'; index: number };
  catalog?: LiveCatalog;
  sim: LiveAnalysis | null;
  name: string;
  telemetry: { latDeg: number; lonDeg: number; altKm: number; speedKms: number; sunlit: boolean } | null;
  following: boolean;
  onFollow: () => void;
  onClose: () => void;
  conjs: Conjunction[];
  onConj: (c: Conjunction) => void;
  simMs: number;
}) {
  const { selection, catalog, sim, telemetry: t } = props;
  const cols = selection.layer === 'catalog' ? catalog?.elements : sim?.elements;
  if (!cols) return null;
  const i = selection.index;
  const mm = cols.MEAN_MOTION[i];
  const [perigee, apogee] = apsides(mm, cols.ECCENTRICITY[i]);
  const norad = selection.layer === 'catalog' ? catalog!.norad_id[i] : null;
  const type = selection.layer === 'catalog' ? TYPE_NAMES[catalog!.type_code[i]] : selection.layer === 'fragments' ? 'Simulated fragment' : 'Hypothetical satellite';
  const ageDays = (props.simMs - Date.parse(cols.EPOCH[i] + 'Z')) / 86_400_000;
  return (
    <section className="live-card">
      <div className="live-card-head">
        <div>
          <div className="live-card-kicker">
            {norad === ISS ? 'Crewed station' : type}
            {norad ? ` · NORAD ${norad}` : ''}
            {selection.layer === 'catalog' && catalog!.intl_designator[i] ? ` · ${catalog!.intl_designator[i]}` : ''}
          </div>
          <h2>{props.name}</h2>
        </div>
        <button className="live-x" onClick={props.onClose} aria-label="Close">
          ×
        </button>
      </div>
      {t ? (
        <div className="live-tele">
          <div>
            <span>Altitude</span>
            <b className="mono">{t.altKm.toFixed(1)} km</b>
          </div>
          <div>
            <span>Speed</span>
            <b className="mono">{t.speedKms.toFixed(3)} km/s</b>
          </div>
          <div>
            <span>Latitude</span>
            <b className="mono">{fmtLat(t.latDeg)}</b>
          </div>
          <div>
            <span>Longitude</span>
            <b className="mono">{fmtLon(t.lonDeg)}</b>
          </div>
          <div>
            <span>Period</span>
            <b className="mono">{periodMin(mm).toFixed(1)} min</b>
          </div>
          <div>
            <span>Inclination</span>
            <b className="mono">{cols.INCLINATION[i].toFixed(2)}°</b>
          </div>
          <div>
            <span>Perigee / apogee</span>
            <b className="mono">
              {perigee.toFixed(0)} / {apogee.toFixed(0)} km
            </b>
          </div>
          <div>
            <span>Lighting</span>
            <b className={t.sunlit ? 'sun' : 'shade'}>{t.sunlit ? 'In sunlight' : "In Earth's shadow"}</b>
          </div>
        </div>
      ) : (
        <p className="live-note">Not visible at this time (decayed, not yet created, or outside SGP4&apos;s range).</p>
      )}
      <div className="live-card-actions">
        <button className={props.following ? 'on' : ''} onClick={props.onFollow} disabled={!t}>
          {props.following ? 'Stop following' : 'Follow'} <kbd>F</kbd>
        </button>
        <span className="faint mono">elements {ageDays >= 0 ? `${ageDays.toFixed(1)} d old` : `${(-ageDays).toFixed(1)} d ahead`}</span>
      </div>
      {norad === ISS && (
        <p className="live-note">
          Yellow ring: the area that can see the station above the horizon. NASA moves the ISS when a conjunction&apos;s
          Pc exceeds about 1 in 10,000.
        </p>
      )}
      {props.conjs.length > 0 && (
        <div className="live-card-conjs">
          <h4>Its closest approaches</h4>
          {props.conjs.map((c) => {
            const other = c.primary_norad === norad ? c.secondary_name : c.primary_name;
            return (
              <button key={c.id} onClick={() => props.onConj(c)}>
                <i style={{ background: TIER_COLORS[c.risk_tier] }} />
                <span>{other}</span>
                <span className="mono faint">
                  {fmtMeters(c.miss_km)} · Pc {fmtPc(c.pc)}
                </span>
              </button>
            );
          })}
        </div>
      )}
      {selection.layer === 'catalog' && norad && props.conjs.length === 0 && (
        <p className="live-note">No close approaches under 5 km in the current screening window.</p>
      )}
    </section>
  );
}

function ConjunctionCard(props: {
  c: Conjunction;
  simMs: number;
  hasBreakup?: Analysis;
  onReplay: () => void;
  onBreakup: (a: Analysis) => void;
  onClose: () => void;
}) {
  const { c } = props;
  const dt = Date.parse(c.tca) - props.simMs;
  return (
    <section className="live-card">
      <div className="live-card-head">
        <div>
          <div className="live-card-kicker" style={{ color: TIER_COLORS[c.risk_tier] }}>
            Conjunction · {c.risk_tier} tier
          </div>
          <h2>
            {c.primary_name} <span className="faint">×</span> {c.secondary_name}
          </h2>
        </div>
        <button className="live-x" onClick={props.onClose} aria-label="Close">
          ×
        </button>
      </div>
      <div className="live-tele">
        <div>
          <span>Closest approach</span>
          <b className="mono">{Math.abs(dt) < 1000 ? 'now' : fmtUntil(dt)}</b>
        </div>
        <div>
          <span>Miss distance</span>
          <b className="mono">{fmtMeters(c.miss_km)}</b>
        </div>
        <div>
          <span>Relative speed</span>
          <b className="mono">{c.rel_speed_kms.toFixed(2)} km/s</b>
        </div>
        <div>
          <span>Collision probability</span>
          <b className="mono" style={{ color: TIER_COLORS[c.risk_tier] }}>
            {fmtPc(c.pc)}
          </b>
        </div>
      </div>
      <p className="live-note">The red line joins the two objects and shows their separation as they close at {c.rel_speed_kms.toFixed(1)} km/s.</p>
      <div className="live-card-actions">
        <button onClick={props.onReplay}>Replay approach</button>
        {props.hasBreakup && <button onClick={() => props.onBreakup(props.hasBreakup!)}>What if they collide?</button>}
        <Link to={`/conjunctions/${c.id}`}>Full analysis →</Link>
      </div>
    </section>
  );
}

function SimCard({ sim, simMs, onSpeed, onClear }: { sim: LiveAnalysis; simMs: number; onSpeed: (s: number) => void; onClear: () => void }) {
  const s = sim.summary ?? {};
  if (sim.kind === 'breakup') {
    const when = Date.parse(sim.when);
    const dt = simMs - when;
    const increase = typeof s.increase === 'number' ? s.increase : null;
    return (
      <div className="live-simcard">
        <div className="live-sim-phase">
          {dt < 0 ? (
            <>
              Impact <b className="mono">{fmtUntil(-dt)}</b>
            </>
          ) : (
            <>
              <b>{sim.count.toLocaleString('en-US')}</b> fragments, {fmtOffset(dt).slice(1)} after impact
            </>
          )}
        </div>
        <dl>
          <dt>Impact speed</dt>
          <dd className="mono">{sim.impact_speed_kms.toFixed(1)} km/s</dd>
          <dt>Outcome</dt>
          <dd>{s.catastrophic ? 'Catastrophic' : 'Not catastrophic'}</dd>
          <dt>Payloads at risk, 24 h</dt>
          <dd className="mono">{s.payloads_endangered ?? '—'}</dd>
          {increase !== null && (
            <>
              <dt>Catalog collision risk</dt>
              <dd className="mono">+{(increase * 100).toFixed(0)}%</dd>
            </>
          )}
        </dl>
        <p className="live-note">NASA Standard Breakup Model fragments ≥ 10 cm, each fitted to an SGP4 orbit. Watch them spread around the orbit at high speed.</p>
        <div className="live-card-actions">
          <button onClick={() => onSpeed(300)}>Spread · 300×</button>
          <button onClick={() => onSpeed(1800)}>1800×</button>
          <button onClick={onClear}>Clear</button>
        </div>
      </div>
    );
  }
  const shell = sim.shells[0];
  const perDay = typeof s.expected_collisions_per_day === 'number' ? s.expected_collisions_per_day : null;
  const base = typeof s.baseline_expected_collisions_per_day === 'number' ? s.baseline_expected_collisions_per_day : null;
  return (
    <div className="live-simcard">
      <div className="live-sim-phase">
        <b>{sim.count.toLocaleString('en-US')}</b> hypothetical satellites
      </div>
      <dl>
        <dt>Shell</dt>
        <dd className="mono">
          {shell.altitude_km} km · {shell.inclination_deg}°
        </dd>
        <dt>Planes</dt>
        <dd className="mono">{shell.planes}</dd>
        <dt>Events Pc ≥ 1e-5</dt>
        <dd className="mono">{s['maneuvers_per_day_1e-5'] ?? '—'} / day</dd>
        {perDay !== null && (
          <>
            <dt>Expected collisions</dt>
            <dd className="mono">{(perDay * 365).toFixed(1)} / yr</dd>
          </>
        )}
        {base !== null && (
          <>
            <dt>Today&apos;s catalog</dt>
            <dd className="mono">{(base * 365).toFixed(1)} / yr</dd>
          </>
        )}
      </dl>
      <p className="live-note">Green: the hypothetical shell, against everything already in orbit. Risk figures are without avoidance manoeuvres.</p>
      <div className="live-card-actions">
        <button onClick={onClear}>Clear</button>
      </div>
    </div>
  );
}
