import { useEffect, useRef, useState } from 'react';
import { BrandLogo } from '../BrandLogo';
import type { WorkspaceView } from '../LandingPage';

const STEPS = [
  {
    num: '01',
    title: 'Tải video trận đấu',
    desc: 'Chọn tệp video .mp4 từ máy tính hoặc mở lại trận đấu đã phân tích trong thư viện.',
  },
  {
    num: '02',
    title: 'Xử lý AI & Theo dõi',
    desc: 'GPU FP16 chạy nhận diện cầu thủ, thủ môn, bóng và phân loại đội bóng tự động.',
  },
  {
    num: '03',
    title: 'Ánh xạ sân & Phân tích',
    desc: 'Quy đổi tọa độ camera về sân FIFA 105×68 m và trích xuất chỉ số chiến thuật thực tế.',
  },
  {
    num: '04',
    title: 'Khám phá Studio & Trợ lý AI',
    desc: 'Xem video đồng bộ Radar 2D, vẽ sa bàn chiến thuật và hỏi đáp cùng Trợ lý AI tiếng Việt.',
  },
] as const;

export function HowItWorksSection({
  onEnterWorkspace,
}: {
  onEnterWorkspace: (view: WorkspaceView) => void;
}) {
  const wrapRef = useRef<HTMLDivElement | null>(null);
  const [fill, setFill] = useState(0.25);

  useEffect(() => {
    const onScroll = () => {
      const el = wrapRef.current;
      if (!el) return;
      const rect = el.getBoundingClientRect();
      const vh = window.innerHeight || 800;
      const ratio = (vh * 0.8 - rect.top) / Math.max(1, rect.height + vh * 0.35);
      setFill(Math.min(1, Math.max(0.15, ratio)));
    };
    onScroll();
    window.addEventListener('scroll', onScroll, { passive: true });
    return () => window.removeEventListener('scroll', onScroll);
  }, []);

  return (
    <>
      <section id="workflow" className="lp-section">
        <div className="lp-wrap">
          <div className="lp-section-head">
            <div className="lp-eyebrow">06 / Workflow</div>
            <h2>From Footage to Football Intelligence.</h2>
            <p>Quy trình 4 bước liền mạch từ video thô đến báo cáo chiến thuật hoàn chỉnh.</p>
          </div>

          <div className="lp-steps-wrap" ref={wrapRef}>
            <div className="lp-steps-line-bg" aria-hidden="true">
              <div className="lp-steps-line-fill" style={{ transform: `scaleX(${fill})` }} />
            </div>

            {STEPS.map(s => (
              <div key={s.num} className="lp-step-card">
                <div className="lp-mono" style={{ fontSize: 12, color: '#d7bc8b', marginBottom: 8 }}>
                  {s.num}
                </div>
                <h3 style={{ fontSize: 17, marginBottom: 8 }}>{s.title}</h3>
                <p style={{ margin: 0, color: '#a9abb3', fontSize: 13.5, lineHeight: 1.6 }}>{s.desc}</p>
              </div>
            ))}
          </div>
        </div>
      </section>

      <section className="lp-final-cta">
        <div className="lp-wrap">
          <div className="lp-eyebrow">07 / Ready for Kickoff</div>
          <h2 style={{ fontSize: 'clamp(2rem, 3.8vw, 3.2rem)', marginBottom: 14 }}>
            The game has more to tell.
          </h2>
          <p style={{ maxWidth: 520, margin: '0 auto 28px', color: '#a9abb3', fontSize: 15.5, lineHeight: 1.65 }}>
            Mở không gian phân tích PitchVision AI để bắt đầu tải video trận đấu hoặc xem lại dữ liệu chiến thuật.
          </p>
          <button
            type="button"
            className="lp-btn-gold"
            onClick={() => onEnterWorkspace('studio')}
          >
            Khởi chạy PitchVision AI ↗
          </button>
        </div>
      </section>

      <footer className="lp-footer">
        <div
          className="lp-wrap"
          style={{ display: 'flex', flexWrap: 'wrap', justifyContent: 'space-between', alignItems: 'center', gap: 16 }}
        >
          <BrandLogo />
          <span>PitchVision AI · Phân tích bóng đá dựa trên bằng chứng quan sát thực tế.</span>
        </div>
      </footer>
    </>
  );
}
