// Typed client for the orbitml HTTP API (see orbitml/api/schemas.py).

const BASE = import.meta.env.VITE_API_URL ?? '';

export type Tier = 'red' | 'amber' | 'green';

export interface Run {
  id: number;
  created_at: string;
  finished_at: string | null;
  status: 'queued' | 'running' | 'succeeded' | 'failed';
  progress: number;
  window_start: string;
  horizon_hours: number;
  step_s: number;
  threshold_km: number;
  n_objects: number | null;
  n_encounters: number | null;
  n_persisted: number | null;
  covariance_source: string | null;
  stats: {
    coarse_pairs?: number;
    refined_seeds?: number;
    co_orbital_skipped?: number;
    search_radius_km?: number;
    n_steps?: number;
    tiers?: Partial<Record<Tier, number>>;
    max_pc?: number;
    timings_s?: Record<string, number>;
  } | null;
  error: string | null;
}

export interface SpaceObject {
  norad_id: number;
  name: string;
  intl_designator: string | null;
  object_type: string;
  owner: string | null;
  rcs_m2: number | null;
  hbr_m: number;
  regime: string;
  perigee_km: number;
  apogee_km: number;
  inclination_deg: number;
  period_min: number;
  latest_epoch: string;
}

export interface Stats {
  objects: number;
  objects_by_type: Record<string, number>;
  objects_by_regime: Record<string, number>;
  catalog_fetched_at: string | null;
  latest_run: Run | null;
}

export interface Conjunction {
  id: number;
  run_id: number;
  event_id: number;
  primary_norad: number;
  secondary_norad: number;
  primary_name: string;
  secondary_name: string;
  primary_type: string;
  secondary_type: string;
  tca: string;
  time_to_tca_days: number;
  miss_km: number;
  rel_speed_kms: number;
  miss_r_km: number;
  miss_t_km: number;
  miss_n_km: number;
  approach_angle_deg: number;
  primary_age_days: number;
  secondary_age_days: number;
  hbr_m: number;
  pc: number;
  pc_max: number;
  mahalanobis: number;
  dilution: boolean;
  sigma_major_km: number;
  sigma_minor_km: number;
  ellipse_angle_rad: number;
  risk_tier: Tier;
  primary_state: number[];
}

export interface Forecast {
  predicted_final_log10_pc: number;
  latest_log10_pc: number;
  high_risk_probability: number | null;
  model: string;
  caveat: string;
}

export interface ConjunctionDetail extends Conjunction {
  secondary_state: number[];
  event_n_assessments: number;
  history: Conjunction[];
  primary: SpaceObject | null;
  secondary: SpaceObject | null;
  trajectories: { offsets_s: number[]; primary: number[][]; secondary: number[][] } | null;
  forecast: Forecast | null;
}

export interface Positions {
  time: string;
  norad_ids: number[];
  type_codes: number[];
  xyz_km: number[];
}

export interface ModelResult {
  model: string;
  score: number | null;
  score_ci95: [number | null, number | null];
  mse_hr: number | null;
  f2: number | null;
  precision: number | null;
  recall: number | null;
  p_better_than_naive: number | null;
  n_events: number;
  n_high_risk: number;
  notes: string;
}

export interface ModelCard {
  title: string;
  trained_at: string;
  dataset: Record<string, string | number>;
  task: string;
  metric: string;
  results: ModelResult[];
  model_selection: Record<string, unknown>;
  findings: string[];
  scatter: { true: number[]; naive: number[]; model: number[] };
  caveats: string[];
}

export class ApiError extends Error {
  constructor(public status: number, message: string) {
    super(message);
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${BASE}${path}`, {
    ...init,
    headers: { 'Content-Type': 'application/json', ...init?.headers },
  });
  if (!res.ok) {
    let detail = res.statusText;
    try {
      const body = await res.json();
      detail = typeof body.detail === 'string' ? body.detail : JSON.stringify(body.detail);
    } catch {
      /* non-JSON error body */
    }
    throw new ApiError(res.status, detail);
  }
  return res.json() as Promise<T>;
}

function qs(params: Record<string, string | number | boolean | undefined | null>): string {
  const p = new URLSearchParams();
  for (const [k, v] of Object.entries(params)) {
    if (v !== undefined && v !== null && v !== '') p.set(k, String(v));
  }
  const s = p.toString();
  return s ? `?${s}` : '';
}

export interface ConjunctionQuery {
  run_id?: number;
  tier?: Tier;
  min_pc?: number;
  norad_id?: number;
  q?: string;
  sort?: 'pc' | '-pc' | 'tca' | 'miss_km' | 'rel_speed_kms';
  limit?: number;
  offset?: number;
  upcoming_only?: boolean;
}

export const api = {
  stats: () => request<Stats>('/api/stats'),
  runs: (limit = 20) => request<Run[]>(`/api/runs${qs({ limit })}`),
  run: (id: number) => request<Run>(`/api/runs/${id}`),
  startRun: (body: { horizon_hours: number; step_s?: number; threshold_km?: number }) =>
    request<Run>('/api/runs', { method: 'POST', body: JSON.stringify(body) }),
  conjunctions: (query: ConjunctionQuery = {}) =>
    request<{ run_id: number; total: number; items: Conjunction[] }>(
      `/api/conjunctions${qs({ ...query })}`,
    ),
  conjunction: (id: number) => request<ConjunctionDetail>(`/api/conjunctions/${id}`),
  objects: (q: string) => request<SpaceObject[]>(`/api/objects${qs({ q, limit: 10 })}`),
  object: (id: number) => request<SpaceObject>(`/api/objects/${id}`),
  positions: () => request<Positions>('/api/positions'),
  modelCard: () => request<ModelCard>('/api/ml/model-card'),
};
