import type { MatchReport, Nullable } from '../types/matchReport';

export const fmt = (n: Nullable | undefined, digits = 1) =>
  n == null ? '—' : n.toLocaleString('en-US', { maximumFractionDigits: digits });

function ShareBar({ a, b }: { a: Nullable; b: Nullable }) {
  if (a == null || b == null) return <p className="muted small">Không đủ bằng chứng</p>;
  return (
    <>
      <div className="share-label">
        <span className="gold">Đội 0 · {fmt(a)}%</span>
        <span className="blue">{fmt(b)}% · Đội 1</span>
      </div>
      <div className="share-bar">
        <i style={{ width: `${Math.max(0, Math.min(100, a))}%` }} />
        <i style={{ width: `${Math.max(0, Math.min(100, b))}%` }} />
      </div>
    </>
  );
}

export function OverviewCards({ report: r }: { report: MatchReport }) {
  const p = r.possession;
  const v = r.tactical_spatial.voronoi;
  return (
    <section className="metrics" aria-label="Tổng quan chỉ số">
      <article className="metric">
        <label>01 / Cửa sổ quan sát</label>
        <b>
          {fmt(r.summary_meta.start_time_s, 2)} → {fmt(r.summary_meta.end_time_s, 2)} s
        </b>
        <small>{r.summary_meta.frame_count} khung hình · chỉ trong đoạn quan sát</small>
      </article>
      <article className="metric">
        <label>02 / Dữ liệu bóng</label>
        <b>{fmt(p.known_ball_rate_pct)}% rõ vị trí</b>
        <small>
          {p.unknown_frames} chưa rõ · {p.contested_frames} tranh chấp
        </small>
      </article>
      <article className="metric">
        <label>03 / Kiểm soát bóng</label>
        <ShareBar a={p.team0_share_of_controlled_pct} b={p.team1_share_of_controlled_pct} />
        <small>{p.controlled_frames} khung hình kiểm soát · theo khoảng cách gần bóng</small>
      </article>
      <article className="metric">
        <label>04 / Không gian Voronoi</label>
        <ShareBar
          a={v.team0_mean_share == null ? null : v.team0_mean_share * 100}
          b={v.team1_mean_share == null ? null : v.team1_mean_share * 100}
        />
        <small>{v.valid_frames} khung hình hợp lệ · hình học thuần túy</small>
      </article>
    </section>
  );
}
