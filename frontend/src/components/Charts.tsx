import type { Conjunction, ModelResult } from '../api';
import { fmtPc } from '../lib';

const AXIS = '#56647a';
const GRID = '#1a2434';
const FONT = { fontSize: 11, fontFamily: 'var(--mono)' } as const;

/** Pc of one event across successive screening runs (the live analogue of a CDM series). */
export function PcHistory({ history, current }: { history: Conjunction[]; current: number }) {
  const w = 520;
  const h = 180;
  const m = { l: 52, r: 16, t: 14, b: 30 };
  const pts = history.map((c) => ({ t: c.time_to_tca_days * 24, y: Math.log10(Math.max(c.pc, 1e-30)), id: c.id }));
  const tMax = Math.max(...pts.map((p) => p.t), 1);
  const yMin = Math.min(-10, ...pts.map((p) => p.y)) - 0.5;
  const yMax = Math.max(-3, ...pts.map((p) => p.y)) + 0.5;
  const x = (t: number) => m.l + ((tMax - t) / tMax) * (w - m.l - m.r);
  const y = (v: number) => m.t + ((yMax - v) / (yMax - yMin)) * (h - m.t - m.b);
  const yTicks = range(Math.ceil(yMin), Math.floor(yMax), Math.max(1, Math.round((yMax - yMin) / 5)));
  return (
    <svg viewBox={`0 0 ${w} ${h}`} width="100%" role="img" aria-label="Collision probability across screening runs">
      {yTicks.map((v) => (
        <g key={v}>
          <line x1={m.l} x2={w - m.r} y1={y(v)} y2={y(v)} stroke={GRID} />
          <text x={m.l - 8} y={y(v) + 4} textAnchor="end" fill={AXIS} {...FONT}>1e{v}</text>
        </g>
      ))}
      <line x1={m.l} x2={w - m.r} y1={y(-4)} y2={y(-4)} stroke="#ff4d5e" strokeDasharray="4 4" strokeOpacity={0.6} />
      <line x1={m.l} x2={w - m.r} y1={y(-6)} y2={y(-6)} stroke="#ffb020" strokeDasharray="4 4" strokeOpacity={0.6} />
      <polyline fill="none" stroke="#38d6ff" strokeWidth="1.5" points={pts.map((p) => `${x(p.t)},${y(p.y)}`).join(' ')} />
      {pts.map((p) => (
        <circle key={p.id} cx={x(p.t)} cy={y(p.y)} r={p.id === current ? 5 : 3.5} fill={p.id === current ? '#ffb020' : '#38d6ff'} />
      ))}
      <text x={w - m.r} y={h - 8} textAnchor="end" fill={AXIS} {...FONT}>hours before TCA →  TCA</text>
    </svg>
  );
}

/** Challenge score with bootstrap 95% intervals, one row per model. */
export function ForestPlot({ results }: { results: ModelResult[] }) {
  const rows = results.filter((r) => r.score !== null);
  const naive = results.find((r) => r.model === 'naive')?.score ?? 0.694;
  const w = 640;
  const rowH = 30;
  const m = { l: 130, r: 70, t: 10, b: 28 };
  const h = m.t + m.b + rows.length * rowH;
  const hi = Math.max(...rows.map((r) => r.score_ci95[1] ?? r.score ?? 1)) * 1.05;
  const x = (v: number) => m.l + (v / hi) * (w - m.l - m.r);
  const ticks = range(0, hi, hi > 2 ? 0.5 : 0.25);
  return (
    <svg viewBox={`0 0 ${w} ${h}`} width="100%" role="img" aria-label="Model scores with 95% confidence intervals">
      {ticks.map((t) => (
        <g key={t}>
          <line x1={x(t)} x2={x(t)} y1={m.t} y2={h - m.b} stroke={GRID} />
          <text x={x(t)} y={h - 10} textAnchor="middle" fill={AXIS} {...FONT}>{t.toFixed(2)}</text>
        </g>
      ))}
      <line x1={x(naive)} x2={x(naive)} y1={m.t} y2={h - m.b} stroke="#ffb020" strokeDasharray="4 4" />
      {rows.map((r, i) => {
        const cy = m.t + i * rowH + rowH / 2;
        const [lo, up] = r.score_ci95;
        const isNaive = r.model === 'naive';
        return (
          <g key={r.model}>
            <text x={m.l - 10} y={cy + 4} textAnchor="end" fill={isNaive ? '#ffb020' : '#d7e1ee'} {...FONT}>{r.model}</text>
            {lo !== null && up !== null && <line x1={x(lo)} x2={x(up)} y1={cy} y2={cy} stroke="#8695aa" strokeWidth="2" />}
            <circle cx={x(r.score!)} cy={cy} r="5" fill={isNaive ? '#ffb020' : '#38d6ff'} />
            <text x={w - m.r + 8} y={cy + 4} fill="#8695aa" {...FONT}>{r.score!.toFixed(3)}</text>
          </g>
        );
      })}
    </svg>
  );
}

/** Final risk vs forecast for events near the high-risk boundary. */
export function RiskScatter({ truth, naive, model }: { truth: number[]; naive: number[]; model: number[] }) {
  const s = 360;
  const m = 40;
  const lo = -14;
  const hi = -2;
  const p = (v: number) => m + ((Math.min(Math.max(v, lo), hi) - lo) / (hi - lo)) * (s - 2 * m);
  const q = (v: number) => s - p(v);
  return (
    <svg viewBox={`0 0 ${s} ${s}`} width="100%" role="img" aria-label="Predicted versus true final risk">
      {range(lo, hi, 2).map((v) => (
        <g key={v}>
          <line x1={p(v)} x2={p(v)} y1={m} y2={s - m} stroke={GRID} />
          <line y1={q(v)} y2={q(v)} x1={m} x2={s - m} stroke={GRID} />
          <text x={p(v)} y={s - m + 16} textAnchor="middle" fill={AXIS} {...FONT}>{v}</text>
          <text x={m - 8} y={q(v) + 4} textAnchor="end" fill={AXIS} {...FONT}>{v}</text>
        </g>
      ))}
      <rect x={p(-6)} y={m} width={s - m - p(-6)} height={q(-6) - m} fill="#ff4d5e" fillOpacity="0.06" />
      <line x1={p(lo)} y1={q(lo)} x2={p(hi)} y2={q(hi)} stroke="#56647a" strokeDasharray="3 4" />
      <line x1={p(-6)} x2={p(-6)} y1={m} y2={s - m} stroke="#ff4d5e" strokeOpacity="0.5" />
      <line y1={q(-6)} y2={q(-6)} x1={m} x2={s - m} stroke="#ff4d5e" strokeOpacity="0.5" />
      {truth.map((t, i) => (
        <g key={i}>
          <circle cx={p(t)} cy={q(naive[i])} r="2.5" fill="#ffb020" fillOpacity="0.55" />
          <circle cx={p(t)} cy={q(model[i])} r="2.5" fill="#38d6ff" fillOpacity="0.55" />
        </g>
      ))}
      <text x={s / 2} y={s - 6} textAnchor="middle" fill={AXIS} {...FONT}>true final log10 risk</text>
      <text x={12} y={s / 2} textAnchor="middle" fill={AXIS} {...FONT} transform={`rotate(-90 12 ${s / 2})`}>forecast</text>
    </svg>
  );
}

export function PcBar({ pc }: { pc: number }) {
  // log scale from 1e-12 to 1e-2
  const frac = pc <= 0 ? 0 : Math.min(Math.max((Math.log10(pc) + 12) / 10, 0), 1);
  const color = pc >= 1e-4 ? '#ff4d5e' : pc >= 1e-6 ? '#ffb020' : '#3ddc97';
  return (
    <span style={{ display: 'inline-flex', alignItems: 'center', gap: 8 }}>
      <span className="num">{fmtPc(pc)}</span>
      <span style={{ width: 56, height: 4, background: '#1a2434', borderRadius: 2, overflow: 'hidden' }}>
        <span style={{ display: 'block', width: `${frac * 100}%`, height: '100%', background: color }} />
      </span>
    </span>
  );
}

function range(start: number, stop: number, step: number): number[] {
  const out: number[] = [];
  for (let v = start; v <= stop + 1e-9; v += step) out.push(+v.toFixed(6));
  return out;
}
