import { useCallback, useEffect, useRef, useState } from 'react';

// ---------------------------------------------------------------- formatting

export function fmtPc(pc: number): string {
  if (pc <= 0 || !Number.isFinite(pc)) return '0';
  if (pc < 1e-30) return '< 1e-30';
  const exp = Math.floor(Math.log10(pc));
  const mant = pc / 10 ** exp;
  return `${mant.toFixed(1)}e${exp}`;
}

export function fmtNum(x: number | null | undefined, digits = 2): string {
  if (x === null || x === undefined || !Number.isFinite(x)) return '—';
  return x.toLocaleString('en-US', { maximumFractionDigits: digits, minimumFractionDigits: digits });
}

export function fmtInt(x: number | null | undefined): string {
  if (x === null || x === undefined) return '—';
  return x.toLocaleString('en-US');
}

export function fmtUtc(iso: string): string {
  const d = new Date(iso);
  return `${d.toISOString().slice(0, 10)} ${d.toISOString().slice(11, 19)}Z`;
}

export function fmtRelative(iso: string, now = Date.now()): string {
  const s = (new Date(iso).getTime() - now) / 1000;
  const abs = Math.abs(s);
  const unit =
    abs < 3600 ? `${Math.round(abs / 60)} min` : abs < 172800 ? `${(abs / 3600).toFixed(1)} h` : `${(abs / 86400).toFixed(1)} d`;
  return s >= 0 ? `in ${unit}` : `${unit} ago`;
}

export function fmtMeters(km: number): string {
  return Math.abs(km) < 1 ? `${Math.round(km * 1000)} m` : `${km.toFixed(2)} km`;
}

// Object type colours, indexed by the API's type code: payload, rocket body, debris, unknown.
export const TYPE_COLORS = ['#38d6ff', '#a78bfa', '#ff8a5b', '#8695aa'];
export const TIER_COLORS = { red: '#ff4d5e', amber: '#ffb020', green: '#3ddc97' } as const;

export const TYPE_LABEL: Record<string, string> = {
  PAY: 'Payload',
  'R/B': 'Rocket body',
  DEB: 'Debris',
  UNK: 'Unknown',
};

// ---------------------------------------------------------------- data hooks

export interface Async<T> {
  data?: T;
  error?: Error;
  loading: boolean;
  reload: () => void;
}

/** Fetch on mount and whenever ``deps`` change; stale responses are discarded. */
export function useAsync<T>(fn: () => Promise<T>, deps: unknown[]): Async<T> {
  const [state, setState] = useState<{ data?: T; error?: Error; loading: boolean }>({ loading: true });
  const [tick, setTick] = useState(0);
  const seq = useRef(0);
  const run = useCallback(fn, deps);

  useEffect(() => {
    const id = ++seq.current;
    setState((s) => ({ ...s, loading: true }));
    run()
      .then((data) => id === seq.current && setState({ data, loading: false }))
      .catch((error: Error) => id === seq.current && setState({ error, loading: false }));
  }, [run, tick]);

  return { ...state, reload: () => setTick((t) => t + 1) };
}

export function useInterval(fn: () => void, ms: number | null) {
  const saved = useRef(fn);
  saved.current = fn;
  useEffect(() => {
    if (ms === null) return;
    const id = setInterval(() => saved.current(), ms);
    return () => clearInterval(id);
  }, [ms]);
}

export function useNow(ms = 1000): number {
  const [now, setNow] = useState(Date.now());
  useInterval(() => setNow(Date.now()), ms);
  return now;
}

// ---------------------------------------------------------------- astronomy

/** Greenwich mean sidereal time (rad), same IAU-82 formula the backend uses. */
export function gmst(date: Date): number {
  const jd = date.getTime() / 86400000 + 2440587.5;
  const t = (jd - 2451545.0) / 36525.0;
  const sec = 67310.54841 + (876600 * 3600 + 8640184.812866) * t + 0.093104 * t * t - 6.2e-6 * t ** 3;
  const rad = ((sec / 240) * Math.PI) / 180;
  return ((rad % (2 * Math.PI)) + 2 * Math.PI) % (2 * Math.PI);
}
