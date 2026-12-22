import { Link, useSearchParams } from 'react-router';
import { api, type BreakupResult } from '../api';
import { Gabbard, HistChart, JobStatus, Kpi, Legend, SERIES, useAnalysisJob } from '../components/Analysis';
import { fmtInt, fmtNum, fmtPc, fmtUtc, TYPE_LABEL, useAsync } from '../lib';

const pow10 = (v: number) => {
  const x = 10 ** v;
  return x >= 100 ? x.toFixed(0) : x >= 1 ? x.toFixed(1) : x.toPrecision(1);
};

export default function Breakup() {
  const [params] = useSearchParams();
  const requested = params.get('conjunction') ? Number(params.get('conjunction')) : undefined;
  const top = useAsync(() => api.conjunctions({ limit: 1, sort: '-pc' }), []);
  const conjunctionId = requested ?? top.data?.items[0]?.id;
  const conj = useAsync(() => (conjunctionId ? api.conjunction(conjunctionId) : Promise.resolve(null)), [conjunctionId]);
  const job = useAnalysisJob<BreakupResult>('breakup', conjunctionId);
  const r = job.current?.result;
  const c = conj.data;

  return (
    <div className="page">
      <h1>What if it collides?</h1>
      <p className="lede">
        Simulate the collision of a conjunction's two objects with the NASA Standard Breakup Model, the model behind NASA's
        and ESA's long-term debris environment projections. Then screen the fragment cloud against every tracked object to see who
        is endangered and how much one collision adds to everyone's collision risk.
      </p>

      <div className="panel" style={{ marginTop: 16 }}>
        <div className="panel-head"><span className="panel-title">Collision</span></div>
        <div className="panel-body stack">
          {c ? (
            <div className="spread">
              <div>
                <div style={{ fontSize: 16 }}>
                  <Link to={`/conjunctions/${c.id}`}>{c.primary_name} × {c.secondary_name}</Link>
                </div>
                <div className="dim mono" style={{ fontSize: 12 }}>
                  TCA {fmtUtc(c.tca)} · {fmtNum(c.rel_speed_kms, 1)} km/s · miss {fmtNum(c.miss_km * 1000, 0)} m · Pc {fmtPc(c.pc)}
                  {requested === undefined && ' · highest-Pc event in the latest run'}
                </div>
              </div>
              <button className="btn btn-primary" disabled={!!job.pending}
                onClick={() => job.start({ conjunction_id: c.id, horizon_hours: 24 })}>Simulate breakup</button>
            </div>
          ) : (
            <div className="skeleton" style={{ height: 40 }} />
          )}
          <JobStatus job={job as never} label="Breakup" />
        </div>
      </div>

      {job.loading && <div className="skeleton" style={{ height: 300, marginTop: 16 }} />}
      {!job.loading && !r && !job.pending && <div className="empty">This collision has not been simulated yet.</div>}
      {r && <BreakupView r={r} />}
    </div>
  );
}

function BreakupView({ r }: { r: BreakupResult }) {
  const day = r.cloud_risk.per_day;
  return (
    <>
      <div className="kpis" style={{ marginTop: 16 }}>
        <Kpi label="Outcome" value={r.catastrophic ? 'Catastrophic' : 'Cratering'}
          sub={`${fmtInt(Math.round(r.specific_energy_j_g))} J/g (threshold 40)`} tone={r.catastrophic ? '#ff4d5e' : undefined} />
        <Kpi label="Fragments ≥ 10 cm" value={fmtInt(r.fragments_generated)}
          sub={`${fmtInt(r.fragments_in_orbit)} stay in orbit · ${fmtInt(r.fragments_dropped.reentry_or_unbound ?? 0)} re-enter at once`} />
        <Kpi label="Payloads endangered" value={fmtInt(r.payloads_endangered)} sub={`within 5 km in ${r.screening_window_hours} h · ${r['payloads_pc_ge_1e-5']} with Pc ≥ 1e-5`} tone="#ffb020" />
        <Kpi label="Close approaches / day" value={fmtInt(Math.round(day.encounters_5km))} sub={`${fmtInt(Math.round(day.encounters_1km))} under 1 km`} />
        <Kpi label="Added collision risk" value={r.increase_in_expected_collisions ? `+${fmtNum(r.increase_in_expected_collisions * 100, 0)}%` : '—'}
          sub="of today's whole-catalog expected collisions per day" tone="#ff4d5e" />
      </div>

      <div className="grid-2" style={{ marginTop: 16 }}>
        <div className="panel">
          <div className="panel-head"><span className="panel-title">Gabbard diagram</span>
            <Legend items={[{ name: 'apogee', color: SERIES[0] }, { name: 'perigee', color: SERIES[1] }]} /></div>
          <div className="panel-body">
            <Gabbard period={r.gabbard.period_min} apogee={r.gabbard.apogee_km} perigee={r.gabbard.perigee_km}
              parents={r.parents.map((p) => ({ ...p, name: p.name }))} />
            <p className="dim" style={{ fontSize: 12 }}>
              Each fragment appears twice, at its apogee and perigee. Fragments thrown forward climb to longer periods and higher
              apogees; those thrown backward drop and re-enter. The X shape is the classic signature of a breakup.
            </p>
          </div>
        </div>
        <div className="panel">
          <div className="panel-head"><span className="panel-title">Altitudes the cloud now crosses</span></div>
          <div className="panel-body">
            <HistChart xLabel="altitude band (km)" series={[{ name: 'fragments crossing', color: SERIES[2], hist: r.altitude_span }]} />
            <p className="dim" style={{ fontSize: 12 }}>
              Number of fragments whose orbit passes through each 25 km band. A collision at {fmtNum(r.parents[0].altitude_km, 0)} km
              puts debris into bands used by other operators far above and below.
            </p>
          </div>
        </div>
      </div>

      <div className="grid-3" style={{ marginTop: 16 }}>
        <div className="panel">
          <div className="panel-head"><span className="panel-title">Fragment size</span></div>
          <div className="panel-body"><HistChart height={160} xLabel="characteristic length (m)" xFormat={pow10} series={[{ name: 'fragments', color: SERIES[0], hist: r.distributions.log10_lc_m }]} /></div>
        </div>
        <div className="panel">
          <div className="panel-head"><span className="panel-title">Area-to-mass ratio</span></div>
          <div className="panel-body"><HistChart height={160} xLabel="A/m (m²/kg)" xFormat={pow10} series={[{ name: 'fragments', color: SERIES[3], hist: r.distributions.log10_am }]} /></div>
        </div>
        <div className="panel">
          <div className="panel-head"><span className="panel-title">Ejection speed</span></div>
          <div className="panel-body"><HistChart height={160} xLabel="Δv (m/s)" xFormat={pow10} series={[{ name: 'fragments', color: SERIES[4], hist: r.distributions.log10_dv_ms }]} /></div>
        </div>
      </div>

      <div className="panel" style={{ marginTop: 16 }}>
        <div className="panel-head"><span className="panel-title">Objects most endangered by the cloud (first {r.screening_window_hours} h)</span></div>
        <div className="table-wrap">
          <table>
            <thead><tr><th>Object</th><th>Type</th><th className="r">Encounters</th><th className="r">Closest</th><th className="r">Max Pc</th><th className="r">Expected collisions</th></tr></thead>
            <tbody>
              {r.top_endangered.slice(0, 15).map((e) => (
                <tr key={e.norad_id} style={{ cursor: 'default' }}>
                  <td>{e.name} <span className="faint mono">#{e.norad_id}</span></td>
                  <td>{TYPE_LABEL[e.object_type] ?? e.object_type}</td>
                  <td className="r num">{e.encounters}</td>
                  <td className="r num">{fmtNum((e.closest_km ?? 0) * 1000, 0)} m</td>
                  <td className="r num">{fmtPc(e.max_pc)}</td>
                  <td className="r num">{fmtPc(e.expected_collisions)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
      <p className="dim" style={{ fontSize: 12, marginTop: 12 }}>
        Assumptions: masses default to 500 kg per payload, 1,500 kg per rocket body; fragments are assumed tracked from the moment of
        breakup (in reality new debris takes days to weeks to be catalogued, so operators would be flying blind meanwhile). The cloud
        keeps spreading into a shell around the Earth over the following weeks, so a 24 h window understates the long-term exposure.
      </p>
    </>
  );
}
