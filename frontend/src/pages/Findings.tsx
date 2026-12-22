import type { ReactNode } from 'react';
import { Link } from 'react-router';
import {
  api, type Analysis, type AnalysisKind, type BreakupResult, type ConstellationResult, type DensityResult,
  type ManeuverResult, type SweepResult,
} from '../api';
import { HistChart, Legend, LineChart, ratio, SERIES } from '../components/Analysis';
import { fmtInt, fmtNum, fmtPc, TYPE_COLORS, TYPE_LABEL, useAsync } from '../lib';

function latest<R>(kind: AnalysisKind) {
  return api.latestAnalysis<R>(kind).catch(() => null as Analysis<R> | null);
}

function Question({ n, q, answer, children, link, cmd }: {
  n: number; q: string; answer: ReactNode; children?: ReactNode; link?: { to: string; label: string }; cmd?: string;
}) {
  return (
    <section className="panel question">
      <div className="panel-body">
        <div className="q-num mono">Q{n}</div>
        <h2 className="q-title">{q}</h2>
        <div className="q-answer">{answer ?? <span className="dim">Not computed yet{cmd ? <> — run <code>{cmd}</code></> : null}.</span>}</div>
        {children && <div style={{ marginTop: 12 }}>{children}</div>}
        {link && <Link to={link.to} className="q-link">{link.label} →</Link>}
      </div>
    </section>
  );
}

export default function Findings() {
  const base = useAsync(() => api.riskSummary().catch(() => null), []);
  const density = useAsync(() => latest<DensityResult>('density'), []);
  const scen = useAsync(() => latest<ConstellationResult>('constellation'), []);
  const sweep = useAsync(() => latest<SweepResult>('sweep'), []);
  const brk = useAsync(() => latest<BreakupResult>('breakup'), []);
  const man = useAsync(() => latest<ManeuverResult>('maneuver'), []);
  const card = useAsync(() => api.modelCard().catch(() => null), []);

  const b = base.data;
  const d = density.data?.result;
  const s = scen.data?.result;
  const sw = sweep.data?.result;
  const br = brk.data?.result;
  const m = man.data?.result;
  const naive = card.data?.results.find((r) => r.model === 'naive');
  const best = card.data?.results.filter((r) => r.model !== 'naive' && r.score !== null).sort((x, y) => x.score! - y.score!)[0];

  return (
    <div className="page">
      <h1>What this project finds</h1>
      <p className="lede">
        Seven questions about collision risk in Earth orbit, answered with this system's own screening, collision-probability,
        breakup and manoeuvre models on the live public catalog. Every number below comes from a stored analysis and can be
        re-run from the linked page or the <code>orbitml</code> command line.
      </p>

      <div className="questions">
        <Question n={1} q="Is collision risk in orbit real, or is space too big to matter?"
          answer={b && (
            <>
              Over the latest {fmtNum(b.days * 24, 0)} h screening of {fmtInt(b.n_objects ?? 0)} objects there are{' '}
              <b>{fmtInt(Math.round(b.per_day.encounters_5km))} close approaches under 5 km per day</b>,{' '}
              {fmtInt(Math.round(b.per_day.encounters_1km))} under 1 km, and {fmtNum(b.per_day['pc_ge_1e-05'], 0)} per day above the
              1-in-100,000 probability at which Starlink manoeuvres. Summing the probabilities gives{' '}
              <b>{fmtNum(b.per_day.expected_collisions * 365, 1)} expected collisions per year if nobody manoeuvred</b>.{' '}
              {b.same_constellation_per_day !== undefined && (
                <>{fmtNum(b.same_constellation_per_day * 365, 1)} of those are between satellites of the same constellation, which
                  their operator coordinates with precise orbits; payload–debris pairs, where only one side can move, add{' '}
                  {fmtNum((b.by_pair_type?.['DEB-PAY']?.expected_collisions_per_day ?? 0) * 365, 2)} per year. Collisions are rare because
                  operators dodge thousands of times a year, not because the risk is small.{' '}</>
              )}
              Space is big, but satellites crowd into the same few altitude bands.
            </>
          )}
          link={{ to: '/conjunctions', label: 'Browse conjunctions' }} cmd="orbitml screen --hours 72" />

        <Question n={2} q="Where is low Earth orbit crowded?"
          answer={d && (
            <>The busiest band is <b>{d.peak_band_km[0]}–{d.peak_band_km[1]} km</b> with about {fmtInt(Math.round(d.peak_objects))} objects
              inside that 10 km shell at any moment. Payloads dominate below 600 km (mega-constellations); debris from past collisions and
              weapons tests dominates 750–1,000 km. (This catalog holds active satellites plus the four largest debris clouds, so the
              debris share is a lower bound.)</>
          )} cmd="orbitml analyze density">
          {d && (
            <>
              <HistChart height={180} stacked xLabel="altitude (km)" series={Object.entries(d.objects).map(([k, counts]) => ({
                name: TYPE_LABEL[k] ?? k, color: TYPE_COLORS[['PAY', 'R/B', 'DEB', 'UNK'].indexOf(k)] ?? '#8695aa',
                hist: { edges: d.edges_km, counts },
              }))} />
              <Legend items={Object.keys(d.objects).map((k) => ({ name: TYPE_LABEL[k] ?? k, color: TYPE_COLORS[['PAY', 'R/B', 'DEB', 'UNK'].indexOf(k)] ?? '#8695aa' }))} />
            </>
          )}
        </Question>

        <Question n={3} q="What would a new 20,000-satellite constellation add?"
          answer={s && b && (
            <>{fmtInt(s.n_new)} satellites at {s.shells[0].altitude_km} km would make{' '}
              <b>{fmtInt(Math.round(s.new_vs_catalog.per_day.encounters_5km))} close approaches per day with existing objects</b>{' '}
              ({fmtNum(s.new_vs_catalog.per_day.encounters_5km / b.per_day.encounters_5km * 100, 0)}% of today's whole catalog) and add{' '}
              <b>{fmtNum(s.new_vs_catalog.per_day.expected_collisions * 365, 1)} expected collisions per year</b>, against{' '}
              {fmtNum(b.per_day.expected_collisions * 365, 1)} today: the unmitigated rate{' '}
              {ratio(b.per_day.expected_collisions + s.new_vs_catalog.per_day.expected_collisions, b.per_day.expected_collisions)}.
              Its operator would face about <b>{fmtNum(s.new_vs_catalog.per_day['pc_ge_1e-05'], 0)} manoeuvre decisions per day</b> at
              the 1e-5 threshold. Inside the shell, its own satellites cross{' '}
              {fmtInt(Math.round(s.within_constellation.per_day.encounters_5km / 1000))}k times a day within 5 km (none within 1 km, by
              design), which only works with the operator's own precise orbits.</>
          )}
          link={{ to: '/scenarios', label: 'Design your own scenario' }} cmd="orbitml analyze constellation --sats 20000" />

        <Question n={4} q="Does risk grow faster than the number of satellites?"
          answer={sw && (
            <>Against the existing catalog, no: close approaches grow as N<sup>{fmtNum(sw.fits['new_vs_catalog.encounters_5km']?.exponent, 2)}</sup>{' '}
              and expected collisions as N<sup>{fmtNum(sw.fits['new_vs_catalog.expected_collisions']?.exponent, 2)}</sup>, so{' '}
              <b>each satellite adds a fixed share of risk</b>, about{' '}
              {fmtNum(sw.points[sw.points.length - 1].new_vs_catalog.expected_collisions * 365 / (sw.points[sw.points.length - 1].n / 1000), 1)} unmitigated expected collisions per year
              per 1,000 satellites. Inside a constellation, size is not what matters:{' '}
              {sw.points.filter((p) => p.within_constellation.encounters_5km === 0).length} of {sw.points.length} designs have no internal
              passes under 5 km at all, while the others have up to{' '}
              {fmtInt(Math.round(Math.max(...sw.points.map((p) => p.within_constellation.encounters_5km)) / 1000))}k a day. The choice of planes
              and phasing decides it. Risk compounds through debris (Q5), not through satellite count alone.</>
          )}
          link={{ to: '/scenarios', label: 'See the size sweep' }} cmd="orbitml analyze sweep --hours 12">
          {sw && (
            <LineChart height={200} logX logY xLabel="new satellites (N)" yLabel="close approaches / day" series={[
              { name: 'vs catalog', color: SERIES[0], points: sw.points.map((p) => ({ x: p.n, y: p.new_vs_catalog.encounters_5km })) },
              { name: 'inside', color: SERIES[1], points: sw.points.map((p) => ({ x: p.n, y: p.within_constellation.encounters_5km || null })) },
            ]} />
          )}
        </Question>

        <Question n={5} q="What happens if the riskiest conjunction actually collides?"
          answer={br && (
            <>{br.parents[0].name} × {br.parents[1].name} at {fmtNum(br.impact_speed_kms, 1)} km/s is{' '}
              {br.catastrophic ? 'catastrophic' : 'non-catastrophic'}: <b>{fmtInt(br.fragments_generated)} fragments ≥ 10 cm</b>, of which{' '}
              {fmtInt(br.fragments_in_orbit)} stay in orbit. Within {br.screening_window_hours} h they pass within 5 km of{' '}
              <b>{fmtInt(br.payloads_endangered)} working satellites</b>, and the cloud alone adds{' '}
              <b>{br.increase_in_expected_collisions ? `${fmtNum(br.increase_in_expected_collisions * 100, 0)}%` : '—'}</b> to the unmitigated
              collision rate of the entire catalog
              {b?.by_pair_type?.['DEB-PAY'] && (
                <>, and <b>{ratio(br.cloud_risk.per_day.expected_collisions, b.by_pair_type['DEB-PAY'].expected_collisions_per_day)}</b> the
                  risk that all existing catalogued debris poses to payloads</>
              )}
              . That is the Kessler mechanism: one collision raises the odds of the next, and fragments cannot manoeuvre.</>
          )}
          link={{ to: br?.conjunction_id ? `/breakup?conjunction=${br.conjunction_id}` : '/breakup', label: 'Explore the fragment cloud' }}
          cmd="orbitml analyze breakup --conjunction ID" />

        <Question n={6} q="Can it be avoided, and what does avoiding it cost?"
          answer={m && m.recommended && (
            <>For {m.primary_name} vs {m.secondary_name} (Pc {fmtPc(m.before.pc)}), a{' '}
              <b>{fmtNum(m.recommended.dv_mm_s / 10, 1)} cm/s {m.recommended.direction} burn {fmtNum(m.recommended.lead_hours, 1)} h before
              TCA</b> brings Pc to {m.verification?.target_after ? fmtPc(m.verification.target_after.pc) : 'below the target'}, using about{' '}
              {fmtNum(m.recommended.propellant_g, 1)} g of propellant. Re-screening the new orbit against{' '}
              {fmtInt(m.verification?.objects_checked ?? 0)} objects finds{' '}
              {m.verification?.new_or_worse.length ? `${m.verification.new_or_worse.length} new close approaches (max Pc ${fmtPc(m.verification.max_new_pc)})` : 'no new close approaches'}.
              Avoidance is cheap per event; the cost is the number of events (Q3) and that debris cannot manoeuvre at all.</>
          )}
          link={m ? { to: `/conjunctions/${m.conjunction_id}`, label: 'Open the manoeuvre plan' } : undefined}
          cmd="orbitml analyze maneuver --conjunction ID" />

        <Question n={7} q="Can machine learning predict how a conjunction's risk will evolve?"
          answer={naive && best && (
            <>On the ESA Collision Avoidance Challenge, the latest risk estimate is a very strong forecast (score {fmtNum(naive.score, 3)}).
              The best learned model, a high-risk gate with label-shift correction, reaches {fmtNum(best.score, 3)}: statistically
              indistinguishable, not better. The honest answer is that the physics-based estimate already carries most of the signal.</>
          )}
          link={{ to: '/model', label: 'Read the model card' }} cmd="orbitml cac train" />
      </div>
    </div>
  );
}
