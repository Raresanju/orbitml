import { useState } from 'react';
import { api, ApiError, type Run } from '../api';
import { useInterval } from '../lib';

/** Start a screening run and follow its progress. Calls ``onDone`` when it finishes. */
export default function RunControl({ active, onDone }: { active?: Run | null; onDone: () => void }) {
  const [run, setRun] = useState<Run | null>(active && ['queued', 'running'].includes(active.status) ? active : null);
  const [hours, setHours] = useState(24);
  const [error, setError] = useState<string | null>(null);
  const busy = run !== null && ['queued', 'running'].includes(run.status);

  useInterval(
    async () => {
      if (!run) return;
      try {
        const next = await api.run(run.id);
        setRun(next);
        if (next.status === 'failed') setError(next.error?.split('\n')[0] ?? 'Run failed');
        if (next.status === 'succeeded' || next.status === 'failed') {
          setRun(null);
          onDone();
        }
      } catch (e) {
        setError((e as Error).message);
      }
    },
    busy ? 1500 : null,
  );

  const start = async () => {
    setError(null);
    try {
      setRun(await api.startRun({ horizon_hours: hours }));
    } catch (e) {
      setError(e instanceof ApiError && e.status === 409 ? 'A run is already in progress.' : (e as Error).message);
    }
  };

  return (
    <div className="row">
      {busy ? (
        <>
          <span className="dim mono" style={{ fontSize: 12 }}>
            screening {Math.round((run!.progress ?? 0) * 100)}%
          </span>
          <div className="progress" aria-hidden><div style={{ width: `${(run!.progress ?? 0) * 100}%` }} /></div>
        </>
      ) : (
        <>
          <label className="dim" style={{ fontSize: 12 }} htmlFor="horizon">Horizon</label>
          <select id="horizon" className="select" value={hours} onChange={(e) => setHours(+e.target.value)}>
            {[6, 12, 24, 48, 72].map((h) => (
              <option key={h} value={h}>{h} h</option>
            ))}
          </select>
          <button className="btn btn-primary" onClick={start}>Run screening</button>
        </>
      )}
      {error && <span style={{ color: 'var(--red)', fontSize: 12 }}>{error}</span>}
    </div>
  );
}
