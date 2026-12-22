import { useEffect, useState } from 'react';
import { api, type Analysis, type AnalysisKind, type Hist } from '../api';
import { fmtNum, useInterval } from '../lib';

const AXIS = '#56647a';
const GRID = '#1a2434';
const FONT = { fontSize: 11, fontFamily: 'var(--mono)' } as const;
export const SERIES = ['#38d6ff', '#ffb020', '#a78bfa', '#3ddc97', '#ff8a5b', '#ff4d5e'];

// ---------------------------------------------------------------- job handling

export interface Job<R> {
  current: Analysis<R> | null;
  pending: Analysis | null;
  error: string | null;
  loading: boolean;
  start: (body?: unknown) => Promise<void>;
  open: (id: number) => void;
}

/** Latest finished analysis of a kind, plus start/poll for a new one. */
export function useAnalysisJob<R>(kind: AnalysisKind, conjunctionId?: number): Job<R> {
  const [current, setCurrent] = useState<Analysis<R> | null>(null);
  const [pending, setPending] = useState<Analysis | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    let alive = true;
    setLoading(true);
    setCurrent(null);
    api
      .latestAnalysis<R>(kind, conjunctionId)
      .then((a) => alive && setCurrent(a))
      .catch(() => alive && setCurrent(null))
      .finally(() => alive && setLoading(false));
    api.analyses(kind).then((rows) => {
      const busy = rows.find((r) => (r.status === 'queued' || r.status === 'running') &&
        (conjunctionId === undefined || r.params.conjunction_id === conjunctionId));
      if (alive && busy) setPending(busy);
    }).catch(() => undefined);
    return () => {
      alive = false;
    };
  }, [kind, conjunctionId]);

  useInterval(async () => {
    if (!pending) return;
    try {
      const a = await api.analysis<R>(pending.id);
      if (a.status === 'succeeded') {
        setCurrent(a);
        setPending(null);
      } else if (a.status === 'failed') {
        setError(a.error?.split('\n')[0] ?? 'Analysis failed');
        setPending(null);
      } else {
        setPending(a);
      }
    } catch (e) {
      setError((e as Error).message);
      setPending(null);
    }
  }, pending ? 1500 : null);

  return {
    current,
    pending,
    error,
    loading,
    start: async (body?: unknown) => {
      setError(null);
      try {
        setPending(await api.startAnalysis(kind, body ?? {}));
      } catch (e) {
        setError((e as Error).message);
      }
    },
    open: (id: number) => {
      api.analysis<R>(id).then(setCurrent).catch((e: Error) => setError(e.message));
    },
  };
}

export function JobStatus({ job, label }: { job: Job<unknown>; label: string }) {
  if (job.error) return <div className="error" role="alert">{job.error}</div>;
  if (!job.pending) return null;
  return (
    <div className="row dim" style={{ fontSize: 13 }} role="status">
      <span>{label}: {job.pending.status}</span>
      <div className="progress"><div style={{ width: `${Math.round(job.pending.progress * 100)}%` }} /></div>
      <span className="mono">{Math.round(job.pending.progress * 100)}%</span>
    </div>
  );
}

export function Kpi({ label, value, sub, tone }: { label: string; value: string; sub?: string; tone?: string }) {
  return (
    <div className="kpi">
      <div className="kpi-label">{label}</div>
      <div className="kpi-value" style={tone ? { color: tone } : undefined}>{value}</div>
      {sub && <div className="kpi-sub">{sub}</div>}
    </div>
  );
}

export function ratio(a: number | null | undefined, b: number | null | undefined): string {
  if (!a || !b) return '—';
  const r = a / b;
  return r >= 10 ? `${r.toFixed(0)}×` : `${r.toFixed(1)}×`;
}

// ---------------------------------------------------------------- scales

function logTicks(lo: number, hi: number): number[] {
  const out = [];
  for (let e = Math.floor(Math.log10(lo)); e <= Math.ceil(Math.log10(hi)); e++) out.push(10 ** e);
  return out;
}

function niceTicks(lo: number, hi: number, n = 5): number[] {
  const span = hi - lo || 1;
  const step0 = span / n;
  const mag = 10 ** Math.floor(Math.log10(step0));
  const step = [1, 2, 5, 10].map((k) => k * mag).find((s) => s >= step0) ?? step0;
  const out = [];
  for (let v = Math.ceil(lo / step) * step; v <= hi + 1e-9; v += step) out.push(+v.toFixed(10));
  return out;
}

function fmtTick(v: number): string {
  if (v === 0) return '0';
  const a = Math.abs(v);
  if (a >= 1e4 || a < 1e-2) return `1e${Math.round(Math.log10(a))}`;
  return a >= 1000 ? `${v / 1000}k` : String(+v.toPrecision(3));
}

// ---------------------------------------------------------------- charts

interface Series { name: string; color: string; points: { x: number; y: number | null }[]; dashed?: boolean }

/** Line chart with optional log axes; null y values break the line. */
export function LineChart({ series, logX, logY, xLabel, yLabel, height = 260, markers, hline }: {
  series: Series[]; logX?: boolean; logY?: boolean; xLabel: string; yLabel: string; height?: number;
  markers?: { x: number; y: number; color: string; label?: string }[];
  hline?: { y: number; color: string; label: string };
}) {
  const w = 640;
  const h = height;
  const m = { l: 60, r: 16, t: 14, b: 40 };
  const pts = series.flatMap((s) => s.points.filter((p) => p.y !== null && (!logY || p.y > 0) && (!logX || p.x > 0)));
  if (!pts.length) return <div className="empty">No data</div>;
  const xs = pts.map((p) => p.x);
  const ys = pts.map((p) => p.y as number).concat(hline ? [hline.y] : []);
  let [x0, x1] = [Math.min(...xs), Math.max(...xs)];
  let [y0, y1] = [Math.min(...ys), Math.max(...ys)];
  if (logY) { y0 = 10 ** Math.floor(Math.log10(y0)); y1 = 10 ** Math.ceil(Math.log10(y1)); }
  else { y0 = Math.min(0, y0); y1 = y1 * 1.08 || 1; }
  if (logX) { x0 = 10 ** Math.floor(Math.log10(x0)); x1 = 10 ** Math.ceil(Math.log10(x1)); }
  const fx = (v: number) => logX ? Math.log10(v) : v;
  const fy = (v: number) => logY ? Math.log10(v) : v;
  const x = (v: number) => m.l + ((fx(v) - fx(x0)) / (fx(x1) - fx(x0) || 1)) * (w - m.l - m.r);
  const y = (v: number) => m.t + ((fy(y1) - fy(v)) / (fy(y1) - fy(y0) || 1)) * (h - m.t - m.b);
  const xt = logX ? logTicks(x0, x1) : niceTicks(x0, x1);
  const yt = logY ? logTicks(y0, y1) : niceTicks(y0, y1);
  const path = (s: Series) => {
    let d = '';
    let pen = false;
    for (const p of s.points) {
      if (p.y === null || (logY && p.y <= 0)) { pen = false; continue; }
      d += `${pen ? 'L' : 'M'}${x(p.x).toFixed(1)},${y(p.y).toFixed(1)}`;
      pen = true;
    }
    return d;
  };
  return (
    <svg viewBox={`0 0 ${w} ${h}`} width="100%" role="img" aria-label={`${yLabel} against ${xLabel}`}>
      {yt.map((v) => (
        <g key={`y${v}`}>
          <line x1={m.l} x2={w - m.r} y1={y(v)} y2={y(v)} stroke={GRID} />
          <text x={m.l - 8} y={y(v) + 4} textAnchor="end" fill={AXIS} {...FONT}>{fmtTick(v)}</text>
        </g>
      ))}
      {xt.map((v) => (
        <text key={`x${v}`} x={x(v)} y={h - m.b + 16} textAnchor="middle" fill={AXIS} {...FONT}>{fmtTick(v)}</text>
      ))}
      {hline && (
        <g>
          <line x1={m.l} x2={w - m.r} y1={y(hline.y)} y2={y(hline.y)} stroke={hline.color} strokeDasharray="4 4" />
          <text x={w - m.r} y={y(hline.y) - 5} textAnchor="end" fill={hline.color} {...FONT}>{hline.label}</text>
        </g>
      )}
      {series.map((s) => (
        <path key={s.name} d={path(s)} fill="none" stroke={s.color} strokeWidth={1.6} strokeDasharray={s.dashed ? '5 4' : undefined} />
      ))}
      {series.map((s) => s.points.length <= 12 && s.points.map((p, i) =>
        p.y !== null && (!logY || p.y > 0) ? <circle key={`${s.name}${i}`} cx={x(p.x)} cy={y(p.y)} r={3.5} fill={s.color} /> : null))}
      {markers?.map((mk, i) => (
        <g key={`m${i}`}>
          <circle cx={x(mk.x)} cy={y(mk.y)} r={6} fill="none" stroke={mk.color} strokeWidth={2} />
          {mk.label && <text x={x(mk.x) + 9} y={y(mk.y) - 8} fill={mk.color} {...FONT}>{mk.label}</text>}
        </g>
      ))}
      <text x={(m.l + w - m.r) / 2} y={h - 6} textAnchor="middle" fill={AXIS} {...FONT}>{xLabel}</text>
      <text x={14} y={(m.t + h - m.b) / 2} textAnchor="middle" fill={AXIS} {...FONT} transform={`rotate(-90 14 ${(m.t + h - m.b) / 2})`}>{yLabel}</text>
    </svg>
  );
}

export function Legend({ items }: { items: { name: string; color: string }[] }) {
  return (
    <div className="row dim" style={{ fontSize: 12 }}>
      {items.map((i) => (
        <span key={i.name}><span className="legend-dot" style={{ background: i.color }} />{i.name}</span>
      ))}
    </div>
  );
}

/** Histogram bars; several series are overlaid. ``xFormat`` labels the bin edges. */
export function HistChart({ series, xLabel, xFormat = fmtTick, height = 200, stacked }: {
  series: { name: string; color: string; hist: Hist }[]; xLabel: string; xFormat?: (v: number) => string;
  height?: number; stacked?: boolean;
}) {
  const w = 640;
  const h = height;
  const m = { l: 52, r: 12, t: 10, b: 38 };
  const edges = series[0]?.hist.edges ?? [];
  const nb = edges.length - 1;
  if (nb <= 0) return <div className="empty">No data</div>;
  const totals = Array.from({ length: nb }, (_, i) => stacked
    ? series.reduce((s, ser) => s + ser.hist.counts[i], 0)
    : Math.max(...series.map((ser) => ser.hist.counts[i])));
  const top = Math.max(...totals, 1);
  const bw = (w - m.l - m.r) / nb;
  const y = (v: number) => m.t + (1 - v / top) * (h - m.t - m.b);
  const ticks = niceTicks(0, top, 4);
  const labelEvery = Math.ceil(nb / 8);
  return (
    <svg viewBox={`0 0 ${w} ${h}`} width="100%" role="img" aria-label={`Histogram of ${xLabel}`}>
      {ticks.map((t) => (
        <g key={t}>
          <line x1={m.l} x2={w - m.r} y1={y(t)} y2={y(t)} stroke={GRID} />
          <text x={m.l - 8} y={y(t) + 4} textAnchor="end" fill={AXIS} {...FONT}>{fmtTick(t)}</text>
        </g>
      ))}
      {Array.from({ length: nb }, (_, i) => {
        let base = 0;
        return series.map((ser) => {
          const c = ser.hist.counts[i];
          const y0 = stacked ? base : 0;
          base += c;
          return c > 0 ? (
            <rect key={`${ser.name}${i}`} x={m.l + i * bw + 0.5} width={Math.max(bw - 1, 1)} y={y(y0 + c)} height={y(y0) - y(y0 + c)}
              fill={ser.color} fillOpacity={stacked ? 0.85 : 0.6}>
              <title>{`${ser.name}: ${fmtNum(c, 0)} (${xFormat(edges[i])}–${xFormat(edges[i + 1])})`}</title>
            </rect>
          ) : null;
        });
      })}
      {edges.map((e, i) => i % labelEvery === 0 && (
        <text key={i} x={m.l + i * bw} y={h - m.b + 16} textAnchor="middle" fill={AXIS} {...FONT}>{xFormat(e)}</text>
      ))}
      <text x={(m.l + w - m.r) / 2} y={h - 6} textAnchor="middle" fill={AXIS} {...FONT}>{xLabel}</text>
    </svg>
  );
}

/** Gabbard diagram: apogee and perigee altitude of each fragment against orbital period. */
export function Gabbard({ period, apogee, perigee, parents }: {
  period: number[]; apogee: number[]; perigee: number[];
  parents: { period_min: number; apogee_km: number; perigee_km: number; name: string }[];
}) {
  const w = 640;
  const h = 320;
  const m = { l: 56, r: 16, t: 12, b: 40 };
  const pAll = period.concat(parents.map((p) => p.period_min));
  const aAll = apogee.concat(perigee, parents.map((p) => p.apogee_km));
  const [x0, x1] = [Math.min(...pAll) - 0.5, Math.max(...pAll) + 0.5];
  const [y0, y1] = [Math.max(150, Math.min(...aAll) - 20), Math.min(Math.max(...aAll) + 20, 4000)];
  const x = (v: number) => m.l + ((v - x0) / (x1 - x0)) * (w - m.l - m.r);
  const y = (v: number) => m.t + ((y1 - v) / (y1 - y0)) * (h - m.t - m.b);
  const clip = (v: number) => Math.min(Math.max(v, y0), y1);
  return (
    <svg viewBox={`0 0 ${w} ${h}`} width="100%" role="img" aria-label="Gabbard diagram of fragments">
      {niceTicks(y0, y1).map((v) => (
        <g key={v}>
          <line x1={m.l} x2={w - m.r} y1={y(v)} y2={y(v)} stroke={GRID} />
          <text x={m.l - 8} y={y(v) + 4} textAnchor="end" fill={AXIS} {...FONT}>{v}</text>
        </g>
      ))}
      {niceTicks(x0, x1).map((v) => (
        <text key={v} x={x(v)} y={h - m.b + 16} textAnchor="middle" fill={AXIS} {...FONT}>{v}</text>
      ))}
      {period.map((p, i) => (
        <g key={i}>
          <circle cx={x(p)} cy={y(clip(apogee[i]))} r={1.6} fill={SERIES[0]} fillOpacity={0.7} />
          <circle cx={x(p)} cy={y(clip(perigee[i]))} r={1.6} fill={SERIES[1]} fillOpacity={0.7} />
        </g>
      ))}
      {parents.map((p) => (
        <g key={p.name}>
          <circle cx={x(p.period_min)} cy={y(p.apogee_km)} r={5} fill="none" stroke="#fff" strokeWidth={1.5} />
          <text x={x(p.period_min) + 8} y={y(p.apogee_km) - 6} fill="#d7e1ee" {...FONT}>{p.name}</text>
        </g>
      ))}
      <text x={(m.l + w - m.r) / 2} y={h - 6} textAnchor="middle" fill={AXIS} {...FONT}>orbital period (min)</text>
      <text x={14} y={(m.t + h - m.b) / 2} textAnchor="middle" fill={AXIS} {...FONT} transform={`rotate(-90 14 ${(m.t + h - m.b) / 2})`}>altitude (km)</text>
    </svg>
  );
}

/** Paired bars: today's catalog against what a scenario adds, one row per metric. */
export function CompareRows({ rows }: { rows: { label: string; base: number; added: number; fmt: (v: number) => string }[] }) {
  return (
    <div className="compare">
      {rows.map((r) => {
        const top = Math.max(r.base, r.added, 1e-30);
        return (
          <div key={r.label} className="compare-row">
            <div className="compare-label">{r.label}</div>
            <div className="compare-bars">
              <div className="bar-line"><div className="bar base" style={{ width: `${(r.base / top) * 100}%` }} /><span className="mono">{r.fmt(r.base)}</span></div>
              <div className="bar-line"><div className="bar added" style={{ width: `${(r.added / top) * 100}%` }} /><span className="mono">{r.fmt(r.added)}</span></div>
            </div>
            <div className="compare-ratio mono">{ratio(r.added, r.base)}</div>
          </div>
        );
      })}
    </div>
  );
}
