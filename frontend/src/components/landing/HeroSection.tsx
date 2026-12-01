import { InteractivePitch3D } from './InteractivePitch3D';
import type { WorkspaceView } from '../LandingPage';

export function HeroSection({
  onEnterWorkspace,
  apiOnline,
  jobCount,
}: {
  onEnterWorkspace: (view: WorkspaceView) => void;
  apiOnline: boolean;
  jobCount: number;
}) {
  return (
    <section id="home" className="lp-hero">
      <div className="lp-hero-grain" aria-hidden="true" />
      <div className="lp-hero-sweep" aria-hidden="true" />

      <div className="lp-wrap lp-hero-grid">
        <div>
          <div className="lp-eyebrow">01 / Football Spatial Intelligence</div>
          <h1 className="lp-hero-title">
            <span className="lp-line-mask">
              <span className="lp-line-reveal">See Beyond the Game.</span>
            </span>
            <span className="lp-line-mask">
              <span className="lp-line-reveal lp-hero-vi" style={{ animationDelay: '160ms' }}>
                Nhìn thấu mọi chuyển động trên sân.
              </span>
            </span>
          </h1>
          <p className="lp-hero-sub">
            Chuyển đổi video trận đấu truyền hình thành tọa độ sân 105×68 m chuẩn xác, nhận diện đội bóng,
            theo dõi cầu thủ &amp; bóng và phân tích chiến thuật bằng tiếng Việt dễ hiểu.
          </p>

          <div className="lp-hero-actions">
            <button
              type="button"
              className="lp-btn-gold"
              onClick={() => onEnterWorkspace('studio')}
            >
              Mở không gian phân tích ↗
            </button>
            <button
              type="button"
              className="lp-btn-ghost"
              onClick={() => onEnterWorkspace('library')}
            >
              Tải video phân tích
            </button>
            <a href="#technology" className="lp-btn-ghost">
              Khám phá công nghệ ↓
            </a>
          </div>

          <div className="lp-hero-meta">
            {apiOnline
              ? `API trực tuyến · ${jobCount} trận đấu đã phân tích sẵn sàng`
              : 'PnLCalib 3D Camera · YOLOv8x + ByteTrack + CMC · SigLIP Team Clustering'}
          </div>
        </div>

        <InteractivePitch3D />
      </div>
    </section>
  );
}
