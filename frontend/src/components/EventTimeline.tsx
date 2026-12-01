import { useState } from 'react';
import type { BallEvent } from '../types/matchReport';
import { fmt } from './OverviewCards';

export function EventTimeline({
  events,
  selected,
  onSelect,
  onSeekTime,
}: {
  events: BallEvent[];
  selected: number | null;
  onSelect: (index: number | null) => void;
  onSeekTime?: (time: number) => void;
}) {
  const [filter, setFilter] = useState('ALL');
  const rows = events
    .map((event, index) => ({ event, index }))
    .filter(({ event }) => filter === 'ALL' || event.event_type === filter)
    .sort((a, b) => a.event.start_time_s - b.event.start_time_s);

  return (
    <section className="panel">
      <div className="panel-head">
        <div>
          <div className="eyebrow">Hành động ứng viên</div>
          <h3>Dòng thời gian sự kiện</h3>
        </div>
        <select aria-label="Lọc sự kiện" value={filter} onChange={e => setFilter(e.target.value)} style={{ fontSize: 11, padding: '5px 8px' }}>
          <option value="ALL">Tất cả sự kiện</option>
          <option value="PASS">Chuyền bóng (PASS)</option>
          <option value="TURNOVER">Mất bóng (TURNOVER)</option>
        </select>
      </div>
      <div className="panel-body">
        <p className="small muted" style={{ marginBottom: 8 }}>
          Chuyển trạng thái gần bóng, không phải chạm bóng đã xác minh. Bấm vào sự kiện để tua video.
        </p>
        <div className="timeline">
          {rows.map(({ event: e, index }) => (
            <button
              key={index}
              type="button"
              className={`timeline-item ${selected === index ? 'active' : ''}`}
              onClick={() => {
                onSelect(selected === index ? null : index);
                onSeekTime?.(e.start_time_s);
              }}
              aria-pressed={selected === index}
            >
              <div className="split">
                <span className={e.event_type === 'PASS' ? 'gold' : 'red'}>
                  {e.event_type === 'PASS' ? 'CHUYỀN BÓNG' : 'MẤT BÓNG'}
                </span>
                <span className="small muted">độ tin cậy {fmt(e.confidence * 100, 0)}%</span>
              </div>
              <div className="event-time">
                [{fmt(e.start_time_s, 2)} → {fmt(e.end_time_s, 2)} s]
              </div>
              <div className="split small">
                <span>
                  #{e.from_track_id} → #{e.to_track_id}
                </span>
                <span className="mono">{fmt(e.distance_m, 2)} m</span>
              </div>
              {selected === index && (
                <p className="small muted" style={{ marginTop: 6 }}>
                  {e.scope_note}
                  {!e.release_position_m || !e.reception_position_m ? ' Không có tọa độ đầu/cuối; không vẽ mũi tên giả.' : ''}
                </p>
              )}
            </button>
          ))}
          {!rows.length && <p className="muted empty">Không có sự kiện ứng viên nào trong chế độ lọc này.</p>}
        </div>
      </div>
    </section>
  );
}
