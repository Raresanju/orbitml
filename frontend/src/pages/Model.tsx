import { api } from '../api';
import { ForestPlot, RiskScatter } from '../components/Charts';
import { fmtNum, useAsync } from '../lib';

export default function Model() {
  const res = useAsync(() => api.modelCard(), []);
  if (res.error)
    return (
      <div className="page">
        <h1>Risk forecasting model</h1>
        <div className="error" style={{ marginTop: 16 }}>
          {res.error.message}. Train it with <code>uv run orbitml cac prepare && uv run orbitml cac train --deep</code>.
        </div>
      </div>
    );
  const card = res.data;
  if (!card) return <div className="page"><div className="skeleton" style={{ height: 600 }} /></div>;
  const d = card.dataset;

  return (
    <div className="page">
      <h1>{card.title}</h1>
      <p className="lede">{card.task}</p>

      <div className="kpis" style={{ marginTop: 20 }}>
        <Kpi label="Training events" value={String(d.train_events)} sub={`${d.train_high_risk} high-risk`} />
        <Kpi label="Test events" value={String(d.test_events)} sub={`${d.test_high_risk} high-risk`} />
        <Kpi label="Baseline score" value="0.694" sub="latest CDM risk" />
        <Kpi label="Best learned" value={fmtNum(Math.min(...card.results.filter((r) => r.model !== 'naive' && r.score !== null).map((r) => r.score!)), 3)} sub="lower is better" />
      </div>

      <div className="panel" style={{ marginTop: 16 }}>
        <div className="panel-head"><span className="panel-title">Findings</span></div>
        <div className="panel-body prose" style={{ maxWidth: 'none' }}>
          <ol>{card.findings.map((f) => <li key={f}>{f}</li>)}</ol>
        </div>
      </div>

      <div className="grid-2" style={{ marginTop: 16 }}>
        <div className="panel">
          <div className="panel-head"><span className="panel-title">Score on the official test set · 95% bootstrap CI</span></div>
          <div className="panel-body">
            <ForestPlot results={card.results} />
            <p className="dim" style={{ fontSize: 12, marginTop: 8 }}>{card.metric} Dashed line: naive baseline.</p>
          </div>
        </div>
        <div className="panel">
          <div className="panel-head"><span className="panel-title">Forecast vs truth near the boundary</span></div>
          <div className="panel-body">
            <RiskScatter truth={card.scatter.true} naive={card.scatter.naive} model={card.scatter.model} />
            <div className="row dim" style={{ fontSize: 12 }}>
              <span><span className="legend-dot" style={{ background: '#ffb020' }} />naive</span>
              <span><span className="legend-dot" style={{ background: '#38d6ff' }} />gate+shift</span>
              <span>shaded: high-risk quadrant</span>
            </div>
          </div>
        </div>
      </div>

      <div className="panel" style={{ marginTop: 16 }}>
        <div className="panel-head"><span className="panel-title">All models</span></div>
        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Model</th><th className="r">Score</th><th className="r">95% CI</th><th className="r">MSE (high-risk)</th>
                <th className="r">F2</th><th className="r">Precision</th><th className="r">Recall</th><th className="r">P(better than naive)</th><th>Notes</th>
              </tr>
            </thead>
            <tbody>
              {card.results.map((r) => (
                <tr key={r.model} style={{ cursor: 'default' }}>
                  <td className="mono">{r.model}</td>
                  <td className="r num">{r.score === null ? '∞' : r.score.toFixed(3)}</td>
                  <td className="r num dim">{r.score_ci95[0] === null ? '—' : `${r.score_ci95[0].toFixed(2)}–${r.score_ci95[1]!.toFixed(2)}`}</td>
                  <td className="r num">{fmtNum(r.mse_hr, 3)}</td>
                  <td className="r num">{fmtNum(r.f2, 3)}</td>
                  <td className="r num">{fmtNum(r.precision, 2)}</td>
                  <td className="r num">{fmtNum(r.recall, 2)}</td>
                  <td className="r num">{r.p_better_than_naive === null ? '—' : r.p_better_than_naive.toFixed(2)}</td>
                  <td className="dim" style={{ whiteSpace: 'normal', minWidth: 260 }}>{r.notes}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      <div className="panel" style={{ marginTop: 16 }}>
        <div className="panel-head"><span className="panel-title">Caveats</span></div>
        <div className="panel-body prose" style={{ maxWidth: 'none' }}>
          <ul>{card.caveats.map((c) => <li key={c}>{c}</li>)}</ul>
          <p className="faint" style={{ fontSize: 12 }}>
            Data: {String(d.name)} · <a href={String(d.source)} target="_blank" rel="noreferrer" style={{ textDecoration: 'underline' }}>{String(d.source)}</a> · trained {card.trained_at}
          </p>
        </div>
      </div>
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
