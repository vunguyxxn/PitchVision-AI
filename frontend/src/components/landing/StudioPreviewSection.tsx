import { useEffect, useRef, useState } from 'react';
import type { WorkspaceView } from '../LandingPage';

export function StudioPreviewSection({
  onEnterWorkspace,
}: {
  onEnterWorkspace: (view: WorkspaceView) => void;
}) {
  const frameRef = useRef<HTMLDivElement | null>(null);
  const [tiltDeg, setTiltDeg] = useState(10);
  const [showFeet, setShowFeet] = useState(true);
  const [showRadar, setShowRadar] = useState(true);
  const [showHeat, setShowHeat] = useState(false);

  useEffect(() => {
    const reduced = window.matchMedia?.('(prefers-reduced-motion: reduce)').matches;
    if (reduced) {
      setTiltDeg(0);
      return;
    }
    const onScroll = () => {
      const el = frameRef.current;
      if (!el) return;
      const rect = el.getBoundingClientRect();
      const center = rect.top + rect.height * 0.5;
      const vh = window.innerHeight || 800;
      const dist = Math.abs(center - vh * 0.5) / (vh * 0.65);
      setTiltDeg(Math.min(10, Math.max(0, dist * 10)));
    };
    onScroll();
    window.addEventListener('scroll', onScroll, { passive: true });
    return () => window.removeEventListener('scroll', onScroll);
  }, []);

  return (
    <section id="experience" className="lp-section">
      <div className="lp-wrap">
        <div className="lp-section-head">
          <div className="lp-eyebrow">04 / Match Studio Experience</div>
          <h2>Your Match. Reimagined.</h2>
          <p>
            Xem video truyền hình H.264 đồng bộ thời gian thực cùng lớp tọa độ chân cầu thủ và sa bàn Radar 2D bên cạnh.
          </p>
        </div>

        <div className="lp-studio-perspective" ref={frameRef}>
          <div
            className="lp-studio-frame"
            style={{ transform: `rotateX(${tiltDeg.toFixed(2)}deg)` }}
          >
            <div
              style={{
                display: 'flex',
                flexWrap: 'wrap',
                justifyContent: 'space-between',
                alignItems: 'center',
                gap: 10,
                paddingBottom: 14,
                borderBottom: '1px solid #22242a',
                marginBottom: 16,
              }}
            >
              <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
                <span className="lp-badge-preview">Minh họa giao diện · Studio Preview</span>
              </div>
              <div style={{ display: 'flex', flexWrap: 'wrap', gap: 8 }}>
                <button
                  type="button"
                  className={`lp-tab-btn${showFeet ? ' active' : ''}`}
                  onClick={() => setShowFeet(v => !v)}
                >
                  Tọa độ chân
                </button>
                <button
                  type="button"
                  className={`lp-tab-btn${showRadar ? ' active' : ''}`}
                  onClick={() => setShowRadar(v => !v)}
                >
                  Radar 2D
                </button>
                <button
                  type="button"
                  className={`lp-tab-btn${showHeat ? ' active' : ''}`}
                  onClick={() => setShowHeat(v => !v)}
                >
                  Bản đồ nhiệt
                </button>
              </div>
            </div>

            <div
              style={{
                display: 'grid',
                gridTemplateColumns: showRadar ? 'minmax(0, 1.4fr) minmax(0, 1fr)' : '1fr',
                gap: 16,
              }}
            >
              {/* Mock Broadcast Video Canvas */}
              <svg viewBox="0 0 560 315" role="img" aria-label="Minh họa video Studio với lớp phủ tọa độ">
                <rect width="560" height="315" rx="10" fill="#131e18" stroke="#2a2b30" />
                <polygon points="40,295 145,88 430,88 530,295" fill="#1c3326" stroke="#859d8a" strokeOpacity="0.45" />
                <line x1="280" y1="88" x2="280" y2="295" stroke="#9eb3a3" strokeOpacity="0.4" />
                {[
                  { x: 195, y: 175, id: 7, c: '#d7bc8b', px: '42.1, 31.4m' },
                  { x: 265, y: 206, id: 10, c: '#d7bc8b', px: '51.0, 38.2m' },
                  { x: 356, y: 164, id: 14, c: '#7eb2dd', px: '63.4, 29.0m' },
                ].map(p => (
                  <g key={p.id}>
                    {showFeet && (
                      <>
                        <ellipse cx={p.x} cy={p.y + 18} rx="14" ry="5" fill="none" stroke={p.c} strokeWidth="1.4" />
                        <text
                          x={p.x}
                          y={p.y + 32}
                          textAnchor="middle"
                          fill={p.c}
                          fontSize="8.5"
                          fontFamily="IBM Plex Mono, Consolas, monospace"
                        >
                          #{p.id} · {p.px}
                        </text>
                      </>
                    )}
                    <rect x={p.x - 6} y={p.y - 14} width="12" height="30" rx="4" fill={p.c} fillOpacity="0.88" />
                  </g>
                ))}
                <circle cx="298" cy="196" r="4" fill="#f4efe6" />
              </svg>

              {/* Mock 2D Radar */}
              {showRadar && (
                <svg viewBox="0 0 320 210" role="img" aria-label="Minh họa Radar 2D đồng bộ">
                  <rect width="320" height="210" rx="10" fill="#0d1813" stroke="#2a2b30" />
                  <g fill="none" stroke="#9eb3a3" strokeOpacity="0.48" strokeWidth="1">
                    <rect x="12" y="12" width="296" height="186" />
                    <line x1="160" y1="12" x2="160" y2="198" />
                    <circle cx="160" cy="105" r="28" />
                  </g>
                  {showHeat && (
                    <g opacity="0.32">
                      <circle cx="130" cy="96" r="34" fill="#d7bc8b" />
                      <circle cx="194" cy="112" r="30" fill="#7eb2dd" />
                    </g>
                  )}
                  <circle cx="128" cy="94" r="5" fill="#d7bc8b" />
                  <circle cx="156" cy="118" r="5" fill="#d7bc8b" />
                  <circle cx="198" cy="88" r="5" fill="#7eb2dd" />
                  <circle cx="174" cy="112" r="3.2" fill="#f4efe6" />
                </svg>
              )}
            </div>

            <div style={{ marginTop: 18, display: 'flex', justifyContent: 'flex-end' }}>
              <button
                type="button"
                className="lp-btn-gold"
                onClick={() => onEnterWorkspace('studio')}
              >
                Khám phá Match Studio ↗
              </button>
            </div>
          </div>
        </div>
      </div>
    </section>
  );
}
