import { lazy, Suspense } from 'react';
import { Link, useParams } from 'react-router';
import { api, type SpaceObject } from '../api';
import { PcHistory } from '../components/Charts';
import EncounterPlane from '../components/EncounterPlane';
import ManeuverPanel from '../components/ManeuverPanel';
import { fmtMeters, fmtNum, fmtPc, fmtRelative, fmtUtc, TYPE_LABEL, useAsync } from '../lib';

const OrbitGeometry = lazy(() => import('../components/OrbitGeometry'));

export default function ConjunctionDetail() {
  const { id } = useParams();
  const res = useAsync(() => api.conjunction(Number(id)), [id]);
  if (res.error) return <div className="page"><div className="error">{res.error.message}</div></div>;
  const c = res.data;
  if (!c) return <div className="page"><div className="skeleton" style={{ height: 600 }} /></div>;

  return (
    <div className="page">
      <Link to="/conjunctions" className="dim" style={{ fontSize: 13 }}>← Conjunctions</Link>
      <div className="spread" style={{ marginTop: 8, alignItems: 'flex-start' }}>
        <div>
          <h1>
            {c.primary_name} <span className="faint">×</span> {c.secondary_name}
          </h1>
          <p className="lede mono" style={{ fontSize: 13 }}>
            TCA {fmtUtc(c.tca)} ({fmtRelative(c.tca)}) · event #{c.event_id} · assessed {c.event_n_assessments}×
          </p>
        </div>
        <div className="row">
          <Link to={`/breakup?conjunction=${c.id}`} className="btn">What if it collides?</Link>
          <span className={`tier tier-${c.risk_tier}`} style={{ fontSize: 13 }}>{c.risk_tier}</span>
        </div>
      </div>

      <div className="kpis" style={{ marginTop: 20 }}>
        <Kpi label="Collision probability" value={fmtPc(c.pc)} />
        <Kpi label="Worst-case Pc" value={fmtPc(c.pc_max)} sub="over covariance scaling" />
        <Kpi label="Miss distance" value={fmtMeters(c.miss_km)} />
        <Kpi label="Relative speed" value={`${fmtNum(c.rel_speed_kms, 2)} km/s`} sub={`${c.approach_angle_deg.toFixed(0)}° between velocities`} />
        <Kpi label="Miss in σ" value={fmtNum(c.mahalanobis, 2)} sub="Mahalanobis distance" />
        <Kpi label="Hard-body radius" value={`${c.hbr_m.toFixed(1)} m`} sub="combined" />
      </div>

      {c.dilution && (
        <div className="warn" style={{ marginTop: 16 }}>
          <strong>Dilution region.</strong>
          <span>
            The position uncertainty is large compared with the miss distance, so a smaller uncertainty could
            <em> raise</em> Pc, up to {fmtPc(c.pc_max)}. A low Pc here is not reassuring; better orbit data is.
          </span>
        </div>
      )}

      <div className="grid-2" style={{ marginTop: 16 }}>
        <div className="panel">
          <div className="panel-head"><span className="panel-title">Encounter plane</span></div>
          <div className="panel-body">
            <EncounterPlane c={c} />
            <p className="dim" style={{ fontSize: 12, marginTop: 8 }}>
              Plane perpendicular to the relative velocity at TCA. Pc is the share of the uncertainty ellipse (combined, 1σ
              {' '}{fmtNum(c.sigma_major_km, 2)} × {fmtNum(c.sigma_minor_km, 2)} km) inside the red hard-body disk.
            </p>
          </div>
        </div>
        <div className="panel">
          <div className="panel-head"><span className="panel-title">Geometry · ±10 min around TCA</span></div>
          <div style={{ height: 380 }}>
            <Suspense fallback={<div className="skeleton" style={{ height: '100%' }} />}>
              <OrbitGeometry detail={c} />
            </Suspense>
          </div>
          <div className="panel-body row dim" style={{ fontSize: 12 }}>
            <span><span className="legend-dot" style={{ background: '#38d6ff' }} />{c.primary_name}</span>
            <span><span className="legend-dot" style={{ background: '#ff8a5b' }} />{c.secondary_name}</span>
          </div>
        </div>
      </div>

      <div className="grid-3" style={{ marginTop: 16 }}>
        <div className="panel">
          <div className="panel-head"><span className="panel-title">Miss vector · primary frame</span></div>
          <div className="panel-body">
            <dl className="dl">
              <dt>Radial</dt><dd>{fmtMeters(c.miss_r_km)}</dd>
              <dt>Along-track</dt><dd>{fmtMeters(c.miss_t_km)}</dd>
              <dt>Cross-track</dt><dd>{fmtMeters(c.miss_n_km)}</dd>
              <dt>Primary data age at TCA</dt><dd>{fmtNum(c.primary_age_days, 2)} d</dd>
              <dt>Secondary data age at TCA</dt><dd>{fmtNum(c.secondary_age_days, 2)} d</dd>
            </dl>
          </div>
        </div>
        <ObjectPanel title="Primary" o={c.primary} />
        <ObjectPanel title="Secondary" o={c.secondary} />
      </div>

      <div className="grid-2" style={{ marginTop: 16 }}>
        <div className="panel">
          <div className="panel-head"><span className="panel-title">Pc across screening runs</span></div>
          <div className="panel-body">
            {c.history.length > 1 ? (
              <PcHistory history={c.history} current={c.id} />
            ) : (
              <div className="empty" style={{ padding: 24 }}>
                Seen in one run so far. Each new run re-assesses the event with fresher orbit data, building a series like
                an operator&apos;s CDM history.
              </div>
            )}
          </div>
        </div>
        <div className="panel">
          <div className="panel-head">
            <span className="panel-title">ML forecast of final risk</span>
            <Link to="/model" className="dim" style={{ fontSize: 12 }}>Model card →</Link>
          </div>
          <div className="panel-body">
            {c.forecast ? (
              <>
                <dl className="dl">
                  <dt>Latest log10 Pc</dt><dd>{c.forecast.latest_log10_pc.toFixed(2)}</dd>
                  <dt>Forecast final log10 Pc</dt><dd>{c.forecast.predicted_final_log10_pc.toFixed(2)}</dd>
                  {c.forecast.high_risk_probability !== null && (
                    <><dt>P(ends ≥ 1e-6)</dt><dd>{(c.forecast.high_risk_probability * 100).toFixed(1)}%</dd></>
                  )}
                </dl>
                <p className="faint" style={{ fontSize: 12, marginTop: 10 }}>{c.forecast.caveat}</p>
              </>
            ) : (
              <div className="empty" style={{ padding: 24 }}>
                The forecaster needs assessments made at least a day before TCA, as in its training data. Run a 48–72 h
                screening to get them.
              </div>
            )}
          </div>
        </div>
      </div>

      <ManeuverPanel conjunctionId={c.id} pc={c.pc} />
    </div>
  );
}

function Kpi({ label, value, sub }: { label: string; value: string; sub?: string }) {
  return (
    <div className="kpi">
      <div className="kpi-label">{label}</div>
      <div className="kpi-value">{value}</div>
      {sub && <div className="kpi-sub">{sub}</div>}
    </div>
  );
}

function ObjectPanel({ title, o }: { title: string; o: SpaceObject | null }) {
  return (
    <div className="panel">
      <div className="panel-head">
        <span className="panel-title">{title}</span>
        {o && <span className="chip">{TYPE_LABEL[o.object_type] ?? o.object_type}</span>}
      </div>
      <div className="panel-body">
        {o ? (
          <dl className="dl">
            <dt>NORAD / COSPAR</dt><dd>{o.norad_id} · {o.intl_designator}</dd>
            <dt>Orbit</dt><dd>{o.perigee_km.toFixed(0)} × {o.apogee_km.toFixed(0)} km, {o.inclination_deg.toFixed(1)}°</dd>
            <dt>Period</dt><dd>{o.period_min.toFixed(1)} min</dd>
            <dt>Owner</dt><dd>{o.owner ?? '—'}</dd>
            <dt>Radar cross-section</dt><dd>{o.rcs_m2 !== null ? `${o.rcs_m2.toFixed(2)} m²` : 'unknown'}</dd>
            <dt>Element set epoch</dt><dd>{fmtUtc(o.latest_epoch)}</dd>
          </dl>
        ) : (
          <div className="dim">Not in the current catalog.</div>
        )}
      </div>
    </div>
  );
}
