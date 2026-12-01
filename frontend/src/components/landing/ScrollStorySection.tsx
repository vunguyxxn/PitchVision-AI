import { useEffect, useRef, useState } from 'react';

const STAGES = [
  {
    code: '01 — Observe',
    title: 'Every movement matters.',
    desc: 'Thu nhận từng khung hình truyền hình 1080p với nhịp lấy mẫu ổn định, sẵn sàng cho chuỗi thị giác máy tính.',
  },
  {
    code: '02 — Detect',
    title: 'See what the human eye misses.',
    desc: 'Nhận diện đồng thời cầu thủ, thủ môn, trọng tài và quả bóng bằng YOLOv8x FP16 với khung viền định vị mảnh.',
  },
  {
    code: '03 — Track',
    title: 'Follow every movement.',
    desc: 'ByteTrack kết hợp bù chuyển động camera (CMC) giữ vững mã số #ID cầu thủ xuyên suốt các pha xoay máy.',
  },
  {
    code: '04 — Map',
    title: 'Turn movement into spatial intelligence.',
    desc: 'PnLCalib ánh xạ chân cầu thủ từ pixel màn hình về tọa độ mét thật trên sân FIFA 105×68 m.',
  },
  {
    code: '05 — Understand',
    title: 'Understand the game beyond the score.',
    desc: 'Tổng hợp kiểm soát bóng, bản đồ nhiệt, cự ly các tuyến, đường chuyền ứng viên và trợ lý AI tiếng Việt.',
  },
] as const;

export function ScrollStorySection() {
  const [activeIdx, setActiveIdx] = useState(0);
  const stepRefs = useRef<(HTMLDivElement | null)[]>([]);

  useEffect(() => {
    if (typeof IntersectionObserver === 'undefined') return;
    const io = new IntersectionObserver(
      entries => {
        const hit = entries.filter(e => e.isIntersecting).sort((a, b) => b.intersectionRatio - a.intersectionRatio);
        if (hit[0]) {
          const idx = Number(hit[0].target.getAttribute('data-stage-idx'));
          if (!Number.isNaN(idx)) setActiveIdx(idx);
        }
      },
      { rootMargin: '-32% 0px -42% 0px', threshold: [0.2, 0.55] },
    );
    stepRefs.current.forEach(el => el && io.observe(el));
    return () => io.disconnect();
  }, []);

  const stage = STAGES[activeIdx];

  return (
    <section id="story" className="lp-section">
      <div className="lp-wrap">
        <div className="lp-section-head">
          <div className="lp-eyebrow">02 / AI Pipeline Storytelling</div>
          <h2>Từ khung hình thô đến trí tuệ chiến thuật.</h2>
          <p>Cuộn trang để theo dõi 5 bước xử lý tuần tự của PitchVision AI — có thể cuộn ngược lại bất kỳ lúc nào.</p>
        </div>

        <div className="lp-story-grid">
          <div className="lp-story-steps">
            {STAGES.map((item, idx) => (
              <div
                key={item.code}
                ref={el => {
                  stepRefs.current[idx] = el;
                }}
                data-stage-idx={idx}
                className={`lp-story-step${activeIdx === idx ? ' active' : ''}`}
                onClick={() => setActiveIdx(idx)}
              >
                <div className="lp-eyebrow" style={{ marginBottom: 6 }}>
                  {item.code}
                </div>
                <h3 style={{ fontSize: 19, marginBottom: 6 }}>{item.title}</h3>
                <p style={{ margin: 0, color: '#a9abb3', fontSize: 14, lineHeight: 1.6 }}>{item.desc}</p>
              </div>
            ))}
          </div>

          <div className="lp-story-sticky">
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 12 }}>
              <span className="lp-mono" style={{ fontSize: 12, color: '#d7bc8b' }}>
                {stage.code}
              </span>
              <span className="lp-badge-preview">Minh họa công nghệ · Technology Preview</span>
            </div>

            <svg viewBox="0 0 480 280" role="img" aria-label={`Minh họa bước ${stage.code}`}>
              <rect width="480" height="280" rx="10" fill="#0d1713" stroke="#24332a" />
              <g fill="none" stroke="#9eb3a3" strokeOpacity="0.4" strokeWidth="1.2">
                <rect x="16" y="16" width="448" height="248" />
                <line x1="240" y1="16" x2="240" y2="264" />
                <circle cx="240" cy="140" r="38" />
              </g>

              {/* Stage 2+ Detection boxes */}
              {activeIdx >= 1 && (
                <g fill="none" stroke="#d7bc8b" strokeWidth="1.2" strokeOpacity="0.8">
                  <rect x="128" y="88" width="22" height="34" rx="2" />
                  <rect x="208" y="138" width="22" height="34" rx="2" />
                  <rect x="308" y="102" width="22" height="34" rx="2" />
                </g>
              )}

              {/* Stage 3+ Motion trails */}
              {activeIdx >= 2 && (
                <g fill="none" stroke="#7eb2dd" strokeWidth="1.6" strokeDasharray="3 3">
                  <path d="M 92 126 Q 116 112 139 105" />
                  <path d="M 164 176 Q 190 162 219 155" />
                  <path d="M 274 134 Q 296 122 319 119" />
                </g>
              )}

              {/* Stage 4+ 2D Pitch coordinate grid */}
              {activeIdx >= 3 && (
                <g stroke="#d7bc8b" strokeOpacity="0.22" strokeWidth="0.8">
                  {[80, 160, 240, 320, 400].map(x => (
                    <line key={x} x1={x} y1="16" x2={x} y2="264" />
                  ))}
                  {[78, 140, 202].map(y => (
                    <line key={y} x1="16" y1={y} x2="464" y2={y} />
                  ))}
                </g>
              )}

              {/* Stage 5 Spatial / Heatmap glow */}
              {activeIdx === 4 && (
                <g opacity="0.35">
                  <circle cx="145" cy="112" r="44" fill="#d7bc8b" />
                  <circle cx="318" cy="122" r="46" fill="#7eb2dd" />
                </g>
              )}

              {/* Player dots */}
              {[
                { x: 139, y: 105, t: 0, id: 7 },
                { x: 219, y: 155, t: 0, id: 10 },
                { x: 319, y: 119, t: 1, id: 14 },
                { x: 266, y: 196, t: 1, id: 18 },
              ].map(p => (
                <g key={p.id}>
                  <circle cx={p.x} cy={p.y} r="5.5" fill={p.t === 0 ? '#d7bc8b' : '#85b8e0'} />
                  {activeIdx >= 1 && (
                    <text
                      x={p.x}
                      y={p.y - 10}
                      textAnchor="middle"
                      fill="#f4efe6"
                      fontSize="9"
                      fontFamily="IBM Plex Mono, Consolas, monospace"
                    >
                      #{p.id}
                    </text>
                  )}
                </g>
              ))}
            </svg>
            <p style={{ marginTop: 12, marginBottom: 0, color: '#b5b8c2', fontSize: 13.5 }}>{stage.desc}</p>
          </div>
        </div>
      </div>
    </section>
  );
}
