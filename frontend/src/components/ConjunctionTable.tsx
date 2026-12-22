import { useNavigate } from 'react-router';
import type { Conjunction, ConjunctionQuery } from '../api';
import { fmtMeters, fmtNum, fmtRelative, fmtUtc, TYPE_LABEL } from '../lib';
import { PcBar } from './Charts';

type Sort = NonNullable<ConjunctionQuery['sort']>;

export default function ConjunctionTable({
  items,
  compact = false,
  sort,
  onSort,
}: {
  items: Conjunction[];
  compact?: boolean;
  sort?: Sort;
  onSort?: (s: Sort) => void;
}) {
  const navigate = useNavigate();
  const head = (label: string, key: Sort | null, right = false) => (
    <th className={right ? 'r' : undefined} aria-sort={key && sort === key ? 'descending' : undefined}>
      {key && onSort ? (
        <button className={sort === key ? 'sorted' : undefined} onClick={() => onSort(key)}>
          {label}
        </button>
      ) : (
        label
      )}
    </th>
  );
  if (!items.length) return <div className="empty">No conjunctions match.</div>;
  return (
    <div className="table-wrap">
      <table>
        <thead>
          <tr>
            {head('Tier', null)}
            {head('Objects', null)}
            {head('TCA', 'tca')}
            {head('Miss', 'miss_km', true)}
            {!compact && head('Rel. speed', 'rel_speed_kms', true)}
            {head('Pc', '-pc')}
            {!compact && head('Pc max', null)}
          </tr>
        </thead>
        <tbody>
          {items.map((c) => (
            <tr
              key={c.id}
              tabIndex={0}
              onClick={() => navigate(`/conjunctions/${c.id}`)}
              onKeyDown={(e) => e.key === 'Enter' && navigate(`/conjunctions/${c.id}`)}
            >
              <td><span className={`tier tier-${c.risk_tier}`}>{c.risk_tier}</span></td>
              <td>
                <div className="pair">
                  <span>{c.primary_name} <span className="faint">×</span> {c.secondary_name}</span>
                  {!compact && (
                    <small>
                      {c.primary_norad} {TYPE_LABEL[c.primary_type] ?? c.primary_type} · {c.secondary_norad}{' '}
                      {TYPE_LABEL[c.secondary_type] ?? c.secondary_type}
                    </small>
                  )}
                </div>
              </td>
              <td>
                <div className="pair">
                  <span className="num">{fmtRelative(c.tca)}</span>
                  {!compact && <small>{fmtUtc(c.tca)}</small>}
                </div>
              </td>
              <td className="r num">{fmtMeters(c.miss_km)}</td>
              {!compact && <td className="r num">{fmtNum(c.rel_speed_kms, 2)} km/s</td>}
              <td><PcBar pc={c.pc} /></td>
              {!compact && <td className="num dim">{c.pc_max.toExponential(1)}</td>}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
