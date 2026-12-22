import { useState } from 'react';
import type { ManeuverResult } from '../api';
import { fmtNum, fmtPc, fmtUtc, TYPE_LABEL } from '../lib';
import { JobStatus, Legend, LineChart, SERIES, useAnalysisJob } from './Analysis';

const COLORS: Record<string, string> = {
  'along-track +': SERIES[0], 'along-track -': SERIES[2], 'radial +': SERIES[1],
  'radial -': SERIES[4], 'cross-track +': SERIES[3], 'cross-track -': '#8695aa',
};

/** Plan the smallest avoidance burn for one conjunction and check it against the catalog. */
export default function ManeuverPanel({ conjunctionId, pc }: { conjunctionId: number; pc: number }) {
  const job = useAnalysisJob<ManeuverResult>('maneuver', conjunctionId);
  const [target, setTarget] = useState(1e-6);
  const r = job.current?.result;
  const rec = r?.recommended;
  const v = r?.verification;

  return (
    <div className="panel" style={{ marginTop: 16 }}>
      <div className="panel-head">
        <span className="panel-title">Collision-avoidance manoeuvre</span>
        <div className="row">
          <label className="dim" style={{ fontSize: 12 }}>
            target Pc{' '}
            <select className="select" value={target} onChange={(e) => setTarget(Number(e.target.value))}>
              {[1e-5, 1e-6, 1e-7, 1e-8].map((t) => <option key={t} value={t}>{fmtPc(t)}</option>)}
            </select>
          </label>
          <button className="btn btn-primary" disabled={!!job.pending}
            onClick={() => job.start({ conjunction_id: conjunctionId, target_pc: target })}>Plan manoeuvre</button>
        </div>
      </div>
      <div className="panel-body stack">
        <JobStatus job={job as never} label="Planning" />
        {!r && !job.pending && !job.loading && (
          <div className="dim" style={{ fontSize: 13 }}>
            Finds the smallest impulsive burn, at every possible time before TCA, that brings this event's Pc (now {fmtPc(pc)}) below
            the target, then re-screens the manoeuvred orbit against the catalog to check it does not create new conjunctions.
          </div>
        )}
        {r && (
          <>
            {rec ? (
              <div className="kpis">
                <div className="kpi"><div className="kpi-label">Recommended burn</div><div className="kpi-value">{fmtNum(rec.dv_mm_s / 10, 1)} cm/s</div><div className="kpi-sub">{rec.direction}</div></div>
                <div className="kpi"><div className="kpi-label">Burn time</div><div className="kpi-value">{fmtNum(rec.lead_hours, 1)} h</div><div className="kpi-sub">before TCA ({fmtNum(rec.lead_hours / r.period_hours, 1)} orbits)</div></div>
                <div className="kpi"><div className="kpi-label">Propellant</div><div className="kpi-value">{fmtNum(rec.propellant_g, 1)} g</div><div className="kpi-sub">{r.request.satellite_mass_kg} kg satellite, Isp {r.request.isp_s} s</div></div>
                <div className="kpi"><div className="kpi-label">Pc after</div><div className="kpi-value" style={{ color: '#3ddc97' }}>{v?.target_after ? fmtPc(v.target_after.pc) : '< 1e-30'}</div><div className="kpi-sub">from {fmtPc(r.before.pc)}</div></div>
                <div className="kpi"><div className="kpi-label">Latest option</div><div className="kpi-value">{rec.late ? `${fmtNum(rec.late.dv_mm_s / 10, 1)} cm/s` : '—'}</div><div className="kpi-sub">{rec.late ? `${fmtNum(rec.late.lead_hours, 2)} h before, ${rec.late.direction}` : 'no burn within one orbit works'}</div></div>
              </div>
            ) : (
              <div className="warn">No burn up to {r.request && '1 m/s'} reaches the target in the available time.</div>
            )}
            <div className="grid-2">
              <div>
                <LineChart logY xLabel="burn time before TCA (h)" yLabel="Δv needed (mm/s)" height={280}
                  series={Object.entries(r.curves_mm_s).map(([name, ys]) => ({
                    name, color: COLORS[name] ?? '#8695aa', points: r.lead_hours.map((x, i) => ({ x, y: ys[i] })),
                  }))}
                  markers={rec ? [{ x: rec.lead_hours, y: rec.dv_mm_s, color: '#fff', label: 'recommended' }] : undefined} />
                <Legend items={Object.keys(r.curves_mm_s).map((n) => ({ name: n, color: COLORS[n] ?? '#8695aa' }))} />
              </div>
              <div className="prose" style={{ fontSize: 13 }}>
                <p>
                  How to read it: each line is the smallest burn in one direction that achieves Pc ≤ {fmtPc(r.request.target_pc)}, as a function
                  of how long before TCA it is made. Gaps mean no burn up to 1 m/s works at that moment.
                </p>
                <p>
                  Along-track burns change the orbital period, so the satellite drifts further the earlier it burns, and cost falls with lead
                  time. The ripples repeat every orbit ({fmtNum(r.period_hours * 60, 0)} min): a burn half an orbit before TCA also raises or lowers
                  the satellite radially at the encounter, which matters most in head-on geometries where along-track drift only shifts the timing.
                </p>
                {v && (
                  <p>
                    Re-screening: the manoeuvred orbit was checked against {v.objects_checked.toLocaleString()} objects that share its altitude band from
                    the burn ({fmtUtc(v.burn_time)}) to {fmtNum(v.window_hours - rec!.lead_hours, 0)} h after TCA.{' '}
                    {v.new_or_worse.length === 0
                      ? 'It creates no new close approaches.'
                      : `It creates ${v.new_or_worse.length} new close approach${v.new_or_worse.length > 1 ? 'es' : ''} under 5 km; the highest Pc among them is ${fmtPc(v.max_new_pc)}.`}
                  </p>
                )}
              </div>
            </div>
            {v && v.new_or_worse.length > 0 && (
              <div className="table-wrap">
                <table>
                  <thead><tr><th>New close approach after the burn</th><th>Type</th><th>TCA</th><th className="r">Miss</th><th className="r">Pc</th></tr></thead>
                  <tbody>
                    {v.new_or_worse.slice(0, 8).map((a) => (
                      <tr key={`${a.norad_id}${a.tca}`} style={{ cursor: 'default' }}>
                        <td>{a.name} <span className="faint mono">#{a.norad_id}</span></td>
                        <td>{TYPE_LABEL[a.object_type] ?? a.object_type}</td>
                        <td className="mono">{fmtUtc(a.tca)}</td>
                        <td className="r num">{fmtNum(a.miss_km, 2)} km</td>
                        <td className="r num">{fmtPc(a.pc)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
            <p className="faint" style={{ fontSize: 12 }}>
              Linearised relative motion (Clohessy–Wiltshire) about the primary's orbit, impulsive burn, covariance unchanged by the burn.
              Data time {fmtUtc(r.data_time)}: burns cannot be planned before the orbit data they are based on.
            </p>
          </>
        )}
      </div>
    </div>
  );
}
