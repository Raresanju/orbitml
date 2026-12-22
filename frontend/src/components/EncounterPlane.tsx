import type { Conjunction } from '../api';
import { fmtMeters } from '../lib';

/**
 * The encounter plane (perpendicular to the relative velocity at TCA). The combined
 * position uncertainty is a 2-D Gaussian centred on the miss vector; collision probability
 * is the share of it falling inside the hard-body disk at the origin.
 */
export default function EncounterPlane({ c, size = 360 }: { c: Conjunction; size?: number }) {
  const { miss_km: miss, sigma_major_km: a, sigma_minor_km: b, ellipse_angle_rad: theta } = c;
  const extent = Math.max(3.2 * a, miss * 1.25, 0.05);
  const pad = 28;
  const scale = (size - 2 * pad) / (2 * extent);
  const cx = size / 2;
  const cy = size / 2;
  const toX = (km: number) => cx + km * scale;
  const hbrKm = c.hbr_m / 1000;
  const hbrPx = hbrKm * scale;
  const hbrDrawn = Math.max(hbrPx, 3);
  const angleDeg = (-theta * 180) / Math.PI; // SVG y axis points down
  const tick = niceStep(extent);

  return (
    <svg viewBox={`0 0 ${size} ${size}`} width="100%" role="img"
      aria-label={`Encounter plane: miss ${fmtMeters(miss)}, 1-sigma ${a.toFixed(2)} by ${b.toFixed(2)} km`}>
      <defs>
        <radialGradient id="ep-glow">
          <stop offset="0%" stopColor="#38d6ff" stopOpacity="0.28" />
          <stop offset="100%" stopColor="#38d6ff" stopOpacity="0.02" />
        </radialGradient>
      </defs>
      <rect x="0" y="0" width={size} height={size} fill="#060a12" rx="6" />
      {gridLines(extent, tick).map((v) => (
        <g key={v}>
          <line x1={toX(v)} x2={toX(v)} y1={pad} y2={size - pad} stroke="#1a2434" />
          <line y1={cy - v * scale} y2={cy - v * scale} x1={pad} x2={size - pad} stroke="#1a2434" />
        </g>
      ))}
      <line x1={pad} x2={size - pad} y1={cy} y2={cy} stroke="#263247" />
      <line y1={pad} y2={size - pad} x1={cx} x2={cx} stroke="#263247" />

      <g transform={`translate(${toX(miss)} ${cy}) rotate(${angleDeg})`}>
        {[3, 2, 1].map((k) => (
          <ellipse key={k} rx={k * a * scale} ry={k * b * scale}
            fill={k === 3 ? 'url(#ep-glow)' : 'none'}
            stroke="#38d6ff" strokeOpacity={k === 1 ? 0.9 : 0.4}
            strokeDasharray={k === 1 ? undefined : '3 4'} />
        ))}
      </g>
      <line x1={cx} y1={cy} x2={toX(miss)} y2={cy} stroke="#ffb020" strokeWidth="1.5" markerEnd="none" />
      <circle cx={toX(miss)} cy={cy} r="3" fill="#ffb020" />
      <circle cx={cx} cy={cy} r={hbrDrawn} fill="#ff4d5e" fillOpacity="0.85" />

      <text x={pad} y={pad - 10} fill="#8695aa" fontSize="11" fontFamily="var(--mono)">
        grid {fmtMeters(tick)} · ellipses 1σ/2σ/3σ
      </text>
      <text x={toX(miss) + 6} y={cy - 8} fill="#ffb020" fontSize="11" fontFamily="var(--mono)">
        miss {fmtMeters(miss)}
      </text>
      <text x={cx + hbrDrawn + 4} y={cy + 14} fill="#ff4d5e" fontSize="11" fontFamily="var(--mono)">
        HBR {c.hbr_m.toFixed(1)} m{hbrPx < 3 ? ' (enlarged)' : ''}
      </text>
    </svg>
  );
}

function niceStep(extent: number): number {
  const raw = extent / 3;
  const p = 10 ** Math.floor(Math.log10(raw));
  return [1, 2, 5, 10].map((m) => m * p).find((s) => s >= raw) ?? raw;
}

function gridLines(extent: number, step: number): number[] {
  const out: number[] = [];
  for (let v = -Math.floor(extent / step) * step; v <= extent; v += step) {
    if (Math.abs(v) > 1e-12) out.push(+v.toFixed(10));
  }
  return out;
}
