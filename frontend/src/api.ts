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

// ----------------------------------------------------------------------------- analyses

export type AnalysisKind = 'constellation' | 'sweep' | 'breakup' | 'maneuver' | 'density';

export interface Analysis<R = unknown> {
  id: number;
  kind: AnalysisKind;
  title: string;
  created_at: string;
  finished_at: string | null;
  status: 'queued' | 'running' | 'succeeded' | 'failed';
  progress: number;
  run_id: number | null;
  params: Record<string, unknown>;
  summary: Record<string, unknown> | null;
  error: string | null;
  result?: R | null;
}

export interface RiskSummary {
  encounters_5km: number;
  encounters_1km: number;
  expected_collisions: number;
  max_pc: number;
  days: number;
  'pc_ge_1e-06': number;
  'pc_ge_1e-05': number;
  'pc_ge_1e-04': number;
  per_day: {
    encounters_5km: number;
    encounters_1km: number;
    expected_collisions: number;
    'pc_ge_1e-06': number;
    'pc_ge_1e-05': number;
    'pc_ge_1e-04': number;
  };
  n_objects?: number;
  by_pair_type?: Record<string, { encounters: number; expected_collisions_per_day: number }>;
  same_constellation_per_day?: number;
}

export interface Hist { edges: number[]; counts: number[] }

export interface Exposed {
  norad_id: number;
  name: string;
  object_type: string;
  encounters: number;
  expected_collisions: number;
  max_pc: number;
  closest_km?: number;
}

export interface Shell {
  n_sats: number;
  altitude_km: number;
  inclination_deg: number;
  planes?: number | null;
  phasing?: number;
  altitude_spread_km?: number;
  hbr_m?: number;
  name?: string;
}

export interface ConstellationResult {
  shells: (Shell & { sats_per_plane: number; n_actual: number })[];
  n_new: number;
  n_catalog: number;
  tracking_age_days: number;
  window_start: string;
  config: { horizon_hours: number; step_s: number };
  new_vs_catalog: RiskSummary;
  within_constellation: RiskSummary;
  total_added: RiskSummary;
  by_catalog_type: Record<string, RiskSummary>;
  objects_exposed: number;
  top_exposed: Exposed[];
  altitude_hist: { new_vs_catalog: Hist; within_constellation: Hist };
  baseline: RiskSummary | null;
  screening: { coarse_pairs: number; seconds: number };
}

export interface SweepPoint {
  n: number;
  new_vs_catalog: RiskSummary['per_day'];
  within_constellation: RiskSummary['per_day'];
  seconds: number;
}

export interface SweepResult {
  altitude_km: number;
  inclination_deg: number;
  points: SweepPoint[];
  fits: Record<string, { exponent: number; coefficient: number } | null>;
  baseline: RiskSummary | null;
}

export interface BreakupResult {
  parents: { norad_id: number; name: string; object_type: string; mass_kg: number; altitude_km: number; perigee_km: number; apogee_km: number; period_min: number }[];
  impact_speed_kms: number;
  catastrophic: boolean;
  specific_energy_j_g: number;
  reference_mass_kg: number;
  fragments_predicted: number;
  fragments_generated: number;
  fragments_in_orbit: number;
  fragments_dropped: Record<string, number>;
  distributions: { log10_lc_m: Hist; log10_am: Hist; log10_dv_ms: Hist };
  altitude_span: Hist;
  gabbard: { period_min: number[]; perigee_km: number[]; apogee_km: number[] };
  screening_window_hours: number;
  cloud_risk: RiskSummary;
  objects_endangered: number;
  payloads_endangered: number;
  'payloads_pc_ge_1e-5': number;
  top_endangered: Exposed[];
  baseline_per_day?: RiskSummary['per_day'];
  increase_in_expected_collisions?: number | null;
  conjunction_id?: number | null;
  spec: { when: string; lc_min_m: number };
}

export interface ManeuverOption { direction: string; lead_hours: number; dv_mm_s: number; propellant_g: number }

export interface CloseApproach { norad_id: number; name: string; object_type: string; tca: string; miss_km: number; pc: number }

export interface ManeuverResult {
  conjunction_id: number;
  primary_name: string;
  secondary_name: string;
  tca: string;
  data_time: string;
  request: { target_pc: number; satellite_mass_kg: number; isp_s: number };
  before: { pc: number; miss_km: number; sigma_major_km: number };
  period_hours: number;
  lead_hours: number[];
  curves_mm_s: Record<string, (number | null)[]>;
  recommended: (ManeuverOption & { late: ManeuverOption | null }) | null;
  verification?: {
    burn_time: string;
    window_hours: number;
    objects_checked: number;
    target_before: CloseApproach | null;
    target_after: CloseApproach | null;
    encounters_before: number;
    encounters_after: number;
    new_or_worse: CloseApproach[];
    max_new_pc: number;
  };
}

export interface DensityResult {
  edges_km: number[];
  per_km3: Record<string, number[]>;
  objects: Record<string, number[]>;
  peak_band_km: [number, number];
  peak_objects: number;
}


// ---------------------------------------------------------------- live view

/** OMM mean elements, one array per field (CCSDS units: rev/day, degrees). */
export interface ElementColumns {
  EPOCH: string[];
  MEAN_MOTION: number[];
  ECCENTRICITY: number[];
  INCLINATION: number[];
  RA_OF_ASC_NODE: number[];
  ARG_OF_PERICENTER: number[];
  MEAN_ANOMALY: number[];
  BSTAR: number[];
}

export interface LiveCatalog {
  snapshot_id: number;
  count: number;
  norad_id: number[];
  name: string[];
  intl_designator: string[];
  type_code: number[];
  elements: ElementColumns;
}

interface LiveAnalysisBase {
  analysis_id: number;
  title: string;
  summary: Record<string, number | string | null> | null;
  count: number;
  elements: ElementColumns;
}

export interface LiveBreakup extends LiveAnalysisBase {
  kind: 'breakup';
  when: string;
  collision_teme_km: [number, number, number];
  impact_speed_kms: number;
  parents: { norad_id: number; name: string; object_type: string }[];
  lc_m: number[];
}

export interface LiveShell extends LiveAnalysisBase {
  kind: 'constellation';
  epoch: string;
  shells: { name: string; n_sats: number; altitude_km: number; inclination_deg: number; planes: number }[];
}

export type LiveAnalysis = LiveBreakup | LiveShell;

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
  riskSummary: () => request<RiskSummary & { run_id: number }>('/api/risk-summary'),
  analyses: (kind?: AnalysisKind) => request<Analysis[]>(`/api/analyses${qs({ kind })}`),
  analysis: <R,>(id: number) => request<Analysis<R>>(`/api/analyses/${id}`),
  latestAnalysis: <R,>(kind: AnalysisKind, conjunction_id?: number) =>
    request<Analysis<R>>(`/api/analyses/latest/${kind}${qs({ conjunction_id })}`),
  startAnalysis: (kind: AnalysisKind, body: unknown = {}) =>
    request<Analysis>(`/api/analyses/${kind}`, { method: 'POST', body: JSON.stringify(body) }),
  liveCatalog: () => request<LiveCatalog>('/api/live/catalog'),
  liveAnalysis: (id: number) => request<LiveAnalysis>(`/api/live/analyses/${id}`),
};
