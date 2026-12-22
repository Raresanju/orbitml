import { lazy, Suspense, useMemo, useState } from 'react';
import { Link, useNavigate } from 'react-router';
import { api } from '../api';
import ConjunctionTable from '../components/ConjunctionTable';
import RunControl from '../components/RunControl';
import { fmtInt, fmtPc, fmtRelative, fmtUtc, TYPE_COLORS, useAsync, useInterval } from '../lib';

const Globe = lazy(() => import('../components/Globe'));
const TYPES = ['Payload', 'Rocket body', 'Debris', 'Unknown'];

export default function Overview() {
  const navigate = useNavigate();
  const stats = useAsync(() => api.stats(), []);
  const runId = stats.data?.latest_run?.id;
  const top = useAsync(() => (runId ? api.conjunctions({ limit: 12, sort: '-pc' }) : Promise.resolve(null)), [runId]);
  const positions = useAsync(() => api.positions(), []);
  const [visible, setVisible] = useState([true, true, true, true]);
  useInterval(positions.reload, 60_000);

  const run = stats.data?.latest_run;
  const tiers = run?.stats?.tiers ?? {};
  const hotspots = useMemo(() => (top.data?.items ?? []).filter((c) => c.risk_tier !== 'green'), [top.data]);

  if (stats.error) return <div className="page"><div className="error">API unreachable: {stats.error.message}. Start it with <code>uv run orbitml serve</code>.</div></div>;

  return (
    <div className="page">
      <div className="spread">
        <div>
          <h1>Conjunction screening</h1>
          <p className="lede">
            Every tracked object against every other, refined to the time of closest approach and scored by collision probability.{' '}
            <Link to="/findings">What it finds: seven questions about collision risk →</Link>
          </p>
        </div>
        <RunControl
          onDone={() => {
            stats.reload();
            positions.reload();
          }}
        />
      </div>

      <div className="kpis" style={{ marginTop: 20 }}>
        <Kpi label="Objects screened" value={fmtInt(run?.n_objects ?? stats.data?.objects)}
          sub={stats.data?.catalog_fetched_at ? `catalog ${fmtRelative(stats.data.catalog_fetched_at)}` : undefined} />
        <Kpi label="Encounters < 5 km" value={fmtInt(run?.n_encounters)} sub={run ? `next ${run.horizon_hours} h` : undefined} />
        <Kpi label="Red · Pc ≥ 1e-4" value={fmtInt(tiers.red ?? 0)} color="var(--red)" />
        <Kpi label="Amber · Pc ≥ 1e-6" value={fmtInt(tiers.amber ?? 0)} color="var(--amber)" />
        <Kpi label="Highest Pc" value={run?.stats?.max_pc !== undefined ? fmtPc(run.stats.max_pc) : '—'} />
        <Kpi label="Run time" value={run?.stats?.timings_s?.total ? `${run.stats.timings_s.total.toFixed(0)} s` : '—'}
          sub={run?.finished_at ? fmtUtc(run.finished_at) : undefined} />
      </div>

      <div className="overview">
        <div className="panel globe">
          <Suspense fallback={<div className="skeleton" style={{ height: '100%' }} />}>
            <Globe
              positions={positions.data}
              conjunctions={hotspots}
              visibleTypes={visible}
              onSelect={(c) => navigate(`/conjunctions/${c.id}`)}
            />
          </Suspense>
          <div className="globe-legend">
            {TYPES.map((t, i) => (
              <label key={t} style={{ pointerEvents: 'auto', cursor: 'pointer', opacity: visible[i] ? 1 : 0.4 }}>
                <input type="checkbox" checked={visible[i]} style={{ display: 'none' }}
                  onChange={() => setVisible((v) => v.map((x, j) => (j === i ? !x : x)))} />
                <span className="legend-dot" style={{ background: TYPE_COLORS[i] }} />
                {t}
              </label>
            ))}
          </div>
          <div className="globe-hint">
            {positions.data ? `${fmtInt(positions.data.norad_ids.length)} objects · ${fmtUtc(positions.data.time)}` : 'loading positions…'}
          </div>
        </div>

        <div className="panel">
          <div className="panel-head">
            <span className="panel-title">Highest collision probability</span>
            <Link to="/conjunctions" className="dim" style={{ fontSize: 12 }}>All conjunctions →</Link>
          </div>
          {!run ? (
            <div className="empty">No screening run yet. Start one above; a 24 h run of the full catalog takes about 2 minutes.</div>
          ) : top.data ? (
            <ConjunctionTable items={top.data.items} compact />
          ) : (
            <div className="panel-body"><div className="skeleton" style={{ height: 320 }} /></div>
          )}
        </div>
      </div>

      {run?.stats && (
        <div className="panel" style={{ marginTop: 16 }}>
          <div className="panel-head"><span className="panel-title">How this run found them</span></div>
          <div className="panel-body grid-3">
            <Funnel label="Coarse candidate pairs" value={run.stats.coarse_pairs}
              note={`KD-tree, ${run.stats.search_radius_km?.toFixed(0)} km radius × ${fmtInt(run.stats.n_steps)} steps`} />
            <Funnel label="Refined with SGP4" value={run.stats.refined_seeds} note="after the straight-line prefilter" />
            <Funnel label="Within 5 km" value={run.n_encounters}
              note={`${fmtInt(run.stats.co_orbital_skipped)} co-orbital pair-steps excluded`} />
          </div>
        </div>
      )}
    </div>
  );
}

function Kpi({ label, value, sub, color }: { label: string; value: string; sub?: string; color?: string }) {
  return (
    <div className="kpi">
      <div className="kpi-label">{label}</div>
      <div className="kpi-value" style={color ? { color } : undefined}>{value}</div>
      {sub && <div className="kpi-sub">{sub}</div>}
    </div>
  );
}

function Funnel({ label, value, note }: { label: string; value?: number | null; note: string }) {
  return (
    <div>
      <div className="kpi-label">{label}</div>
      <div className="kpi-value">{fmtInt(value ?? null)}</div>
      <div className="kpi-sub">{note}</div>
    </div>
  );
}
