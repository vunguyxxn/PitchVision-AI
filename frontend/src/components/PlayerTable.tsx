import { useMemo, useState } from 'react';
import type { PlayerEntry } from '../types/matchReport';
import { fmt } from './OverviewCards';

type SortKey =
  | 'track_id'
  | 'total_distance_m'
  | 'max_speed_mps'
  | 'sprint_count'
  | 'valid_samples'
  | 'missing_samples'
  | 'outlier_samples';

export function PlayerTable({
  players,
  selected,
  onSelect,
}: {
  players: Record<string, PlayerEntry>;
  selected: string | null;
  onSelect: (id: string) => void;
}) {
  const [key, setKey] = useState<SortKey>('total_distance_m');
  const [descending, setDescending] = useState(true);
  const [filter, setFilter] = useState('');

  const value = (p: PlayerEntry, k: SortKey) => (k === 'track_id' ? p.track_id : p.analytics[k]);
  const rows = useMemo(
    () =>
      Object.entries(players)
        .filter(([, p]) => String(p.track_id).includes(filter))
        .sort((a, b) => {
          const av = value(a[1], key);
          const bv = value(b[1], key);
          if (av == null) return bv == null ? 0 : 1;
          if (bv == null) return -1;
          return (descending ? -1 : 1) * (av - bv);
        }),
    [players, filter, key, descending],
  );

  const headers: [SortKey, string][] = [
    ['track_id', 'Mã theo dõi'],
    ['total_distance_m', 'Quãng đường · m'],
    ['max_speed_mps', 'Tối đa · m/s'],
    ['sprint_count', 'Bứt tốc'],
    ['valid_samples', 'Hợp lệ'],
    ['missing_samples', 'Thiếu'],
    ['outlier_samples', 'Ngoại lai'],
  ];

  return (
    <section className="panel">
      <div className="panel-head">
        <div>
          <div className="eyebrow">Khối lượng vận động quan sát</div>
          <h3>
            Danh sách mã theo dõi <span className="muted small">({Object.keys(players).length} đối tượng)</span>
          </h3>
        </div>
        <input
          className="input"
          style={{ width: 170, padding: '6px 10px' }}
          aria-label="Lọc theo mã cầu thủ"
          placeholder="Tìm mã cầu thủ…"
          value={filter}
          onChange={e => setFilter(e.target.value)}
        />
      </div>
      <div className="panel-body">
        <p className="small muted">Mã theo dõi (track_id) ≠ danh tính cầu thủ thật. Chọn một dòng để xem bản đồ nhiệt tương ứng.</p>
        <div className="table-scroll">
          <table className="players">
            <thead>
              <tr>
                {headers.map(([k, label]) => (
                  <th key={k} aria-sort={key === k ? (descending ? 'descending' : 'ascending') : 'none'}>
                    <button
                      type="button"
                      onClick={() => {
                        setKey(k);
                        setDescending(key === k ? !descending : true);
                      }}
                    >
                      {label} {key === k ? (descending ? '↓' : '↑') : ''}
                    </button>
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {rows.map(([id, p]) => (
                <tr key={id} className={id === selected ? 'selected' : ''} onClick={() => onSelect(id)}>
                  <td>
                    <button
                      type="button"
                      className="track-button"
                      aria-pressed={selected === id}
                      onClick={e => {
                        e.stopPropagation();
                        onSelect(id);
                      }}
                    >
                      #{p.track_id}
                    </button>
                    <small>{p.role === 'goalkeeper' ? 'Thủ môn' : 'Cầu thủ'}</small>
                  </td>
                  <td className="mono">{fmt(p.analytics.total_distance_m)}</td>
                  <td className="mono">{fmt(p.analytics.max_speed_mps, 2)}</td>
                  <td className="mono">{p.analytics.sprint_count}</td>
                  <td className="mono">{p.analytics.valid_samples}</td>
                  <td className="mono">{p.analytics.missing_samples}</td>
                  <td className="mono">{p.analytics.outlier_samples}</td>
                </tr>
              ))}
            </tbody>
          </table>
          {!rows.length && <p className="muted empty">Không tìm thấy mã phù hợp.</p>}
        </div>
      </div>
    </section>
  );
}
