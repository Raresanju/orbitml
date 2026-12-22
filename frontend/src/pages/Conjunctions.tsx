import { useEffect, useState } from 'react';
import { useSearchParams } from 'react-router';
import { api, type ConjunctionQuery, type Tier } from '../api';
import ConjunctionTable from '../components/ConjunctionTable';
import { fmtInt, useAsync } from '../lib';

const PAGE = 50;
type Sort = NonNullable<ConjunctionQuery['sort']>;

export default function Conjunctions() {
  const [params, setParams] = useSearchParams();
  const tier = (params.get('tier') as Tier | null) ?? undefined;
  const sort = (params.get('sort') as Sort | null) ?? '-pc';
  const q = params.get('q') ?? '';
  const page = Number(params.get('page') ?? 0);
  const upcoming = params.get('upcoming') === '1';
  const [draft, setDraft] = useState(q);

  const set = (patch: Record<string, string | null>) => {
    const next = new URLSearchParams(params);
    for (const [k, v] of Object.entries(patch)) (v === null || v === '' ? next.delete(k) : next.set(k, v));
    if (!('page' in patch)) next.delete('page');
    setParams(next, { replace: true });
  };

  // Debounce the search box into the URL.
  useEffect(() => {
    const id = setTimeout(() => draft !== q && set({ q: draft || null }), 300);
    return () => clearTimeout(id);
  }, [draft]);

  const res = useAsync(
    () => api.conjunctions({ tier, sort, q: q || undefined, upcoming_only: upcoming, limit: PAGE, offset: page * PAGE }),
    [tier, sort, q, page, upcoming],
  );
  const total = res.data?.total ?? 0;

  return (
    <div className="page">
      <h1>Conjunctions</h1>
      <p className="lede">
        Encounters from the latest run worth a look: Pc ≥ 1e-10 or a miss under 1 km. Click a row for the encounter geometry.
      </p>

      <div className="panel" style={{ marginTop: 20 }}>
        <div className="panel-head">
          <div className="row">
            <input className="input" placeholder="Search object name…" value={draft} aria-label="Search object name"
              onChange={(e) => setDraft(e.target.value)} style={{ width: 240 }} />
            <select className="select" value={tier ?? ''} aria-label="Risk tier" onChange={(e) => set({ tier: e.target.value || null })}>
              <option value="">All tiers</option>
              <option value="red">Red · Pc ≥ 1e-4</option>
              <option value="amber">Amber · Pc ≥ 1e-6</option>
              <option value="green">Green</option>
            </select>
            <label className="row dim" style={{ gap: 6, fontSize: 13 }}>
              <input type="checkbox" checked={upcoming} onChange={(e) => set({ upcoming: e.target.checked ? '1' : null })} />
              Upcoming only
            </label>
          </div>
          <span className="dim mono" style={{ fontSize: 12 }}>{fmtInt(total)} results</span>
        </div>
        {res.error ? (
          <div className="panel-body"><div className="error">{res.error.message}</div></div>
        ) : res.data ? (
          <ConjunctionTable items={res.data.items} sort={sort} onSort={(s) => set({ sort: s })} />
        ) : (
          <div className="panel-body"><div className="skeleton" style={{ height: 400 }} /></div>
        )}
        {total > PAGE && (
          <div className="panel-head" style={{ borderTop: '1px solid var(--line)', borderBottom: 0 }}>
            <button className="btn" disabled={page === 0} onClick={() => set({ page: String(page - 1) })}>← Previous</button>
            <span className="dim mono" style={{ fontSize: 12 }}>
              page {page + 1} of {Math.ceil(total / PAGE)}
            </span>
            <button className="btn" disabled={(page + 1) * PAGE >= total} onClick={() => set({ page: String(page + 1) })}>Next →</button>
          </div>
        )}
      </div>
    </div>
  );
}
