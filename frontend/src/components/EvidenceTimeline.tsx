import type { CSSProperties } from 'react';
import type { JobTimeline } from '../types/matchReport';

function formatClock(sec: number): string {
  const m = Math.floor(sec / 60);
  const s = Math.floor(sec % 60);
  return `${String(m).padStart(2, '0')}:${String(s).padStart(2, '0')}`;
}

export function EvidenceTimeline({
  timeline,
  currentTime,
  duration,
  onSeek,
}: {
  timeline: JobTimeline | null;
  currentTime: number;
  duration: number;
  onSeek: (time: number) => void;
}) {
  const effectiveDuration = timeline?.duration_s && timeline.duration_s > 0 ? timeline.duration_s : duration || 30;
  const posPct = Math.max(0, Math.min(100, (currentTime / effectiveDuration) * 100));
  const styleVar = { '--pos': `${posPct.toFixed(2)}%` } as CSSProperties;

  return (
    <div className="panel timeline-panel">
      <div className="panel-head">
        <h3>Dòng thời gian bằng chứng</h3>
        <span className="muted small">
          {timeline ? `${timeline.total_frames} khung hình · ${timeline.buckets.length} phân đoạn` : 'API frames.jsonl'}
        </span>
      </div>

      <div className="panel-body">
        {!timeline || timeline.buckets.length === 0 ? (
          <div className="notice">
            Dòng thời gian yêu cầu dữ liệu <code>frames.jsonl</code> từ API. Hãy kết nối một trận trên FastAPI để xem độ phủ cầu thủ, bóng và hiệu chỉnh sân theo từng giây.
          </div>
        ) : (
          <>
            <div className="range-label">
              <span>00:00</span>
              <span>{formatClock(effectiveDuration / 2)}</span>
              <span>{formatClock(effectiveDuration)}</span>
            </div>

            {(
              [
                ['Theo dõi cầu thủ', 'player_ratio', ''],
                ['Nhận diện bóng', 'ball_ratio', 'blue'],
                ['Hiệu chỉnh sân', 'cal_ok_ratio', 'green'],
              ] as const
            ).map(([label, key, cls]) => (
              <div className="track" key={key}>
                <span>{label}</span>
                <div className={`trackbar ${cls}`} style={styleVar}>
                  {timeline.buckets.map(b => {
                    const ratio = b[key];
                    return (
                      <button
                        key={b.index}
                        type="button"
                        className="bucket"
                        style={{ opacity: Math.max(0.12, ratio) }}
                        title={`${label}: ${(ratio * 100).toFixed(0)}% (${b.t_start_s.toFixed(1)}s–${b.t_end_s.toFixed(1)}s)`}
                        aria-label={`Tua tới ${b.t_start_s.toFixed(1)}s (${label} ${(ratio * 100).toFixed(0)}%)`}
                        onClick={() => onSeek(b.t_start_s)}
                      />
                    );
                  })}
                </div>
              </div>
            ))}
            <div className="data-note">
              Bấm vào từng phân đoạn để tua video. Độ đậm phản ánh tỷ lệ khung hình hợp lệ thực tế từ <code>frames.jsonl</code>.
            </div>
          </>
        )}
      </div>
    </div>
  );
}
