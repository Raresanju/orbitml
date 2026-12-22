import { useState } from 'react';
import type { ConstellationResult, Shell, SweepResult } from '../api';
import {
  CompareRows, HistChart, JobStatus, Kpi, Legend, LineChart, SERIES, useAnalysisJob,
} from '../components/Analysis';
import { fmtInt, fmtNum, fmtPc, fmtUtc, TYPE_LABEL } from '../lib';

const PRESETS: { label: string; shell: Shell }[] = [
  { label: '20k shell · 550 km · 53°', shell: { n_sats: 20000, altitude_km: 550, inclination_deg: 53, name: 'mega' } },
  { label: '10k sun-sync · 600 km · 97.6°', shell: { n_sats: 10000, altitude_km: 600, inclination_deg: 97.6, name: 'sso' } },
  { label: '5k polar · 1,100 km · 87°', shell: { n_sats: 5000, altitude_km: 1100, inclination_deg: 87, name: 'polar' } },
];

const perDay = (v: number) => fmtNum(v, v < 10 ? 2 : 0);

export default function Scenarios() {
  const job = useAnalysisJob<ConstellationResult>('constellation');
  const sweep = useAnalysisJob<SweepResult>('sweep');
  const [shell, setShell] = useState<Shell>(PRESETS[0].shell);
  const [hours, setHours] = useState(24);
  const r = job.current?.result;

  const set = (k: keyof Shell, v: number) => setShell((s) => ({ ...s, [k]: v }));
  const field = (k: keyof Shell, label: string, min: number, max: number, step = 1) => (
    <label className="field">
      <span>{label}</span>
      <input className="input mono" type="number" min={min} max={max} step={step}
        value={(shell[k] as number | undefined) ?? ''} onChange={(e) => set(k, Number(e.target.value))} />
    </label>
  );

  return (
    <div className="page">
      <h1>Congestion scenarios</h1>
      <p className="lede">
        Add a hypothetical constellation to today's catalog and screen every new satellite against every tracked
        object and against each other, with the same pipeline used for real conjunctions. Risk is compared with the
        latest catalog-only run.
      </p>

      <div className="panel" style={{ marginTop: 16 }}>
        <div className="panel-head"><span className="panel-title">Design a constellation (Walker delta)</span></div>
        <div className="panel-body stack">
          <div className="row">
            {PRESETS.map((p) => (
              <button key={p.label} className="btn" onClick={() => setShell(p.shell)}>{p.label}</button>
            ))}
          </div>
          <div className="form-grid">
            {field('n_sats', 'Satellites', 10, 60000, 100)}
            {field('altitude_km', 'Altitude (km)', 250, 2000)}
            {field('inclination_deg', 'Inclination (°)', 0, 180, 0.1)}
            {field('altitude_spread_km', 'Altitude spread across planes (km)', 0, 200)}
            {field('hbr_m', 'Hard-body radius (m)', 0.5, 50, 0.5)}
            <label className="field">
              <span>Screening window (h)</span>
              <input className="input mono" type="number" min={1} max={48} value={hours} onChange={(e) => setHours(Number(e.target.value))} />
            </label>
          </div>
          <div className="row">
            <button className="btn btn-primary" disabled={!!job.pending}
              onClick={() => job.start({ shells: [shell], horizon_hours: hours })}>Run scenario</button>
            <span className="dim" style={{ fontSize: 12 }}>A 20,000-satellite, 24 h scenario takes a few minutes.</span>
          </div>
          <JobStatus job={job as never} label="Scenario" />
        </div>
      </div>

      {job.loading && <div className="skeleton" style={{ height: 300, marginTop: 16 }} />}
      {!job.loading && !r && !job.pending && (
        <div className="empty">No scenario yet. Run one above, or <code>uv run orbitml analyze constellation</code>.</div>
      )}
      {r && <ScenarioResult title={job.current!.title} r={r} />}

      <SweepPanel job={sweep} />
    </div>
  );
}

function ScenarioResult({ title, r }: { title: string; r: ConstellationResult }) {
  const b = r.baseline;
  const t = r.new_vs_catalog.per_day;
  const w = r.within_constellation.per_day;
  return (
    <>
      <h2 style={{ marginTop: 28 }}>{title}</h2>
      <p className="dim" style={{ fontSize: 13 }}>
        {fmtInt(r.n_new)} new satellites against {fmtInt(r.n_catalog)} catalogued objects · window from {fmtUtc(r.window_start)} ·{' '}
        {r.config.horizon_hours} h · new satellites tracked as well as a typical catalog object ({fmtNum(r.tracking_age_days, 1)} days old element sets)
      </p>
      <div className="kpis" style={{ marginTop: 12 }}>
        <Kpi label="Approaches with existing objects / day" value={fmtInt(Math.round(t.encounters_5km))} sub={b ? `${fmtNum(t.encounters_5km / b.per_day.encounters_5km * 100, 0)}% of today's whole catalog` : undefined} />
        <Kpi label="Expected collisions / year" value={fmtNum(t.expected_collisions * 365, 1)} sub={b ? `with existing objects · today: ${fmtNum(b.per_day.expected_collisions * 365, 1)} / year` : undefined} tone="#ffb020" />
        <Kpi label="Manoeuvres / day at 1e-5" value={perDay(t['pc_ge_1e-05'])} sub="SpaceX's Starlink threshold" />
        <Kpi label="Manoeuvres / day at 1e-4" value={perDay(t['pc_ge_1e-04'])} sub="common industry threshold" />
        <Kpi label="Existing objects exposed" value={fmtInt(r.objects_exposed)} sub="come within 5 km of a new satellite" />
      </div>

      <div className="warn" style={{ marginTop: 16 }}>
        <strong>Inside the constellation.</strong>
        <span>
          Its own satellites pass each other {fmtInt(Math.round(w.encounters_5km))} times a day within 5 km and{' '}
          {fmtInt(Math.round(w.encounters_1km))} times within 1 km: Walker phasing sets these crossing distances by design. Their
          public-data Pc ({fmtNum(w.expected_collisions * 365, 0)} "expected collisions" a year) reflects catalog-level uncertainty that an
          operator does not have for its own fleet, so it is reported separately and not counted as risk. Real constellations add
          altitude offsets between shells to widen these passes.
        </span>
      </div>

      {b && (
        <div className="panel" style={{ marginTop: 16 }}>
          <div className="panel-head">
            <span className="panel-title">Per day: today's catalog vs what the constellation adds with existing objects</span>
            <Legend items={[{ name: 'today (catalog vs catalog)', color: '#56647a' }, { name: 'new satellites vs existing objects', color: '#ffb020' }]} />
          </div>
          <div className="panel-body">
            <CompareRows rows={[
              { label: 'Close approaches < 5 km', base: b.per_day.encounters_5km, added: t.encounters_5km, fmt: (v) => fmtInt(Math.round(v)) },
              { label: 'Close approaches < 1 km', base: b.per_day.encounters_1km, added: t.encounters_1km, fmt: (v) => fmtInt(Math.round(v)) },
              { label: 'Pc ≥ 1e-5', base: b.per_day['pc_ge_1e-05'], added: t['pc_ge_1e-05'], fmt: perDay },
              { label: 'Pc ≥ 1e-4', base: b.per_day['pc_ge_1e-04'], added: t['pc_ge_1e-04'], fmt: perDay },
              { label: 'Expected collisions', base: b.per_day.expected_collisions, added: t.expected_collisions, fmt: (v) => fmtPc(v) },
            ]} />
          </div>
        </div>
      )}

      <div className="grid-2" style={{ marginTop: 16 }}>
        <div className="panel">
          <div className="panel-head"><span className="panel-title">Where the new close approaches happen</span></div>
          <div className="panel-body">
            <HistChart xLabel="altitude at closest approach (km)" stacked series={[
              { name: 'new vs catalog', color: SERIES[0], hist: r.altitude_hist.new_vs_catalog },
              { name: 'inside the constellation', color: SERIES[1], hist: r.altitude_hist.within_constellation },
            ]} />
            <Legend items={[{ name: 'new vs catalog', color: SERIES[0] }, { name: 'inside the constellation', color: SERIES[1] }]} />
          </div>
        </div>
        <div className="panel">
          <div className="panel-head"><span className="panel-title">Who bears the new risk</span></div>
          <div className="table-wrap">
            <table>
              <thead><tr><th>Encounter type</th><th className="r">/ day &lt; 5 km</th><th className="r">Pc ≥ 1e-5 / day</th><th className="r">Expected collisions / yr</th></tr></thead>
              <tbody>
                {Object.entries(r.by_catalog_type).map(([k, s]) => (
                  <tr key={k} style={{ cursor: 'default' }}>
                    <td>new satellite vs {TYPE_LABEL[k] ?? k}</td>
                    <td className="r num">{fmtInt(Math.round(s.per_day.encounters_5km))}</td>
                    <td className="r num">{perDay(s.per_day['pc_ge_1e-05'])}</td>
                    <td className="r num">{fmtNum(s.per_day.expected_collisions * 365, 3)}</td>
                  </tr>
                ))}
                <tr style={{ cursor: 'default' }}>
                  <td>new satellite vs new satellite</td>
                  <td className="r num">{fmtInt(Math.round(r.within_constellation.per_day.encounters_5km))}</td>
                  <td className="r num">{perDay(r.within_constellation.per_day['pc_ge_1e-05'])}</td>
                  <td className="r num">{fmtNum(r.within_constellation.per_day.expected_collisions * 365, 3)}</td>
                </tr>
              </tbody>
            </table>
          </div>
        </div>
      </div>

      <div className="panel" style={{ marginTop: 16 }}>
        <div className="panel-head"><span className="panel-title">Existing objects most exposed to the new constellation</span></div>
        <div className="table-wrap">
          <table>
            <thead><tr><th>Object</th><th>Type</th><th className="r">Encounters</th><th className="r">Max Pc</th><th className="r">Expected collisions</th></tr></thead>
            <tbody>
              {r.top_exposed.slice(0, 12).map((e) => (
                <tr key={e.norad_id} style={{ cursor: 'default' }}>
                  <td>{e.name} <span className="faint mono">#{e.norad_id}</span></td>
                  <td>{TYPE_LABEL[e.object_type] ?? e.object_type}</td>
                  <td className="r num">{e.encounters}</td>
                  <td className="r num">{fmtPc(e.max_pc)}</td>
                  <td className="r num">{fmtPc(e.expected_collisions)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </>
  );
}

function SweepPanel({ job }: { job: ReturnType<typeof useAnalysisJob<SweepResult>> }) {
  const r = job.current?.result;
  const fit = (k: string) => r?.fits[k]?.exponent;
  return (
    <div className="panel" style={{ marginTop: 28 }}>
      <div className="panel-head">
        <span className="panel-title">How does risk scale with constellation size?</span>
        <button className="btn" disabled={!!job.pending}
          onClick={() => job.start({ n_values: [1250, 2500, 5000, 10000, 20000, 40000], altitude_km: 550, inclination_deg: 53, horizon_hours: 12 })}>
          Run size sweep
        </button>
      </div>
      <div className="panel-body stack">
        <JobStatus job={job as never} label="Sweep" />
        {!r && !job.pending && <div className="empty">No sweep yet: <code>uv run orbitml analyze sweep --hours 12</code></div>}
        {r && (
          <>
            <p className="dim" style={{ fontSize: 13 }}>
              Shells at {r.altitude_km} km, {r.inclination_deg}°. Fitted power laws (rate ∝ N<sup>k</sup>): close approaches with the
              existing catalog k = {fmtNum(fit('new_vs_catalog.encounters_5km'), 2)}, inside the constellation k ={' '}
              {fmtNum(fit('within_constellation.encounters_5km'), 2)}. Linear growth means each satellite adds a fixed amount of risk;
              k ≈ 2 means satellites crowd each other and risk grows with the number of pairs.
            </p>
            <div className="grid-2">
              <LineChart logX logY xLabel="new satellites (N)" yLabel="close approaches < 5 km per day" series={[
                { name: 'vs catalog', color: SERIES[0], points: r.points.map((p) => ({ x: p.n, y: p.new_vs_catalog.encounters_5km })) },
                { name: 'inside constellation', color: SERIES[1], points: r.points.map((p) => ({ x: p.n, y: p.within_constellation.encounters_5km || null })) },
              ]} hline={r.baseline ? { y: r.baseline.per_day.encounters_5km, color: '#8695aa', label: "today's whole catalog" } : undefined} />
              <LineChart logX logY xLabel="new satellites (N)" yLabel="expected collisions per year" series={[
                { name: 'vs catalog', color: SERIES[0], points: r.points.map((p) => ({ x: p.n, y: p.new_vs_catalog.expected_collisions * 365 || null })) },
                { name: 'inside constellation', color: SERIES[1], points: r.points.map((p) => ({ x: p.n, y: p.within_constellation.expected_collisions * 365 || null })) },
              ]} hline={r.baseline ? { y: r.baseline.per_day.expected_collisions * 365, color: '#8695aa', label: "today's whole catalog" } : undefined} />
            </div>
            <Legend items={[{ name: 'new satellites vs existing catalog', color: SERIES[0] }, { name: 'new satellites vs each other', color: SERIES[1] }]} />
          </>
        )}
      </div>
    </div>
  );
}
