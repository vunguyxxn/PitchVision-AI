import type { MatchReport } from '../types/matchReport';
import { fmt } from './OverviewCards';

export function TeamComparisonPanel({ report: r }: { report: MatchReport }) {
  const rows = [
    ['Độ rộng trung vị', 'median_width_m', 'm'],
    ['Chiều dài trung vị', 'median_length_m', 'm'],
    ['Độ nén đội hình', 'median_compactness_m', 'm'],
    ['Diện tích bao lồi', 'median_convex_hull_area_m2', 'm²'],
    ['Tỷ lệ khung hợp lệ', 'valid_frame_rate_pct', '%'],
  ] as const;
  return (
    <section className="panel">
      <div className="panel-head">
        <div>
          <div className="eyebrow">Hình học đội hình quan sát</div>
          <h3>So sánh hai đội trong cùng đoạn.</h3>
        </div>
      </div>
      <div className="panel-body">
        <table className="comparison">
          <thead>
            <tr>
              <th>Chỉ số</th>
              <th className="gold">Đội 0</th>
              <th className="blue">Đội 1</th>
            </tr>
          </thead>
          <tbody>
            {rows.map(([label, key, unit]) => (
              <tr key={key}>
                <td>{label}</td>
                {['0', '1'].map(t => (
                  <td key={t} className="mono">
                    {fmt(r.teams[t]?.[key])}
                    <span className="muted"> {unit}</span>
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
        <div className="data-note">Chỉ tính các cầu thủ xuất hiện trong khung hình. Không suy diễn sơ đồ chiến thuật toàn đội.</div>
      </div>
    </section>
  );
}
