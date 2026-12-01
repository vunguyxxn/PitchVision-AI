import { useState } from 'react';

type TacticalTabId =
  | 'tracking'
  | 'mapping'
  | 'heatmap'
  | 'shape'
  | 'ball'
  | 'spatial';

const TABS: { id: TacticalTabId; label: string; desc: string }[] = [
  { id: 'tracking', label: 'Player Tracking', desc: 'Theo dõi quỹ đạo từng cầu thủ với mã số #ID ổn định.' },
  { id: 'mapping', label: 'Pitch Mapping', desc: 'Ánh xạ tọa độ từ camera truyền hình về sân 105×68 m.' },
  { id: 'heatmap', label: 'Heatmap', desc: 'Mật độ hiện diện của đội bóng và cầu thủ theo khu vực sân.' },
  { id: 'shape', label: 'Team Shape', desc: 'Đo độ rộng, chiều dài khối đội hình và cự ly các tuyến.' },
  { id: 'ball', label: 'Ball Movement', desc: 'Quỹ đạo di chuyển của bóng và các tình huống chuyền ứng viên.' },
  { id: 'spatial', label: 'Spatial Analysis', desc: 'Phân tích tỷ lệ chiếm lĩnh không gian giữa hai đội.' },
];

export function TacticalTabsSection() {
  const [activeTab, setActiveTab] = useState<TacticalTabId>('tracking');
  const current = TABS.find(t => t.id === activeTab) ?? TABS[0];

  return (
    <section id="tactical-demo" className="lp-section">
      <div className="lp-wrap">
        <div className="lp-section-head">
          <div className="lp-eyebrow">05 / Multi-Layer Tactical Engine</div>
          <h2>Sáu lớp phân tích trên cùng một mặt sân.</h2>
          <p>Chuyển đổi mượt mà giữa các lớp dữ liệu chiến thuật mà không làm thay đổi hệ quy chiếu sân FIFA 105×68 m.</p>
        </div>

        <div className="lp-tabs-bar" role="tablist" aria-label="Các lớp phân tích chiến thuật">
          {TABS.map(tab => (
            <button
              key={tab.id}
              type="button"
              role="tab"
              aria-selected={activeTab === tab.id}
              className={`lp-tab-btn${activeTab === tab.id ? ' active' : ''}`}
              onClick={() => setActiveTab(tab.id)}
            >
              {tab.label}
            </button>
          ))}
        </div>

        <div
          style={{
            borderRadius: 18,
            border: '1px solid #2a2b30',
            background: '#101216',
            padding: 20,
          }}
        >
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 12, gap: 10 }}>
            <span style={{ color: '#f4efe6', fontSize: 14, fontWeight: 500 }}>{current.desc}</span>
            <span className="lp-badge-preview">Minh họa công nghệ · Technology Preview</span>
          </div>

          <svg viewBox="0 0 640 340" role="img" aria-label={`Minh họa lớp ${current.label}`}>
            <rect width="640" height="340" rx="12" fill="#0d1813" stroke="#223128" />
            <g fill="none" stroke="#9eb3a3" strokeOpacity="0.45" strokeWidth="1.2">
              <rect x="20" y="20" width="600" height="300" />
              <line x1="320" y1="20" x2="320" y2="320" />
              <circle cx="320" cy="170" r="48" />
              <rect x="20" y="92" width="84" height="156" />
              <rect x="536" y="92" width="84" height="156" />
            </g>

            {activeTab === 'mapping' && (
              <g stroke="#d7bc8b" strokeOpacity="0.24" strokeWidth="0.9">
                {[120, 220, 320, 420, 520].map(x => (
                  <line key={x} x1={x} y1="20" x2={x} y2="320" />
                ))}
                {[95, 170, 245].map(y => (
                  <line key={y} x1="20" y1={y} x2="620" y2={y} />
                ))}
              </g>
            )}

            {activeTab === 'heatmap' && (
              <g opacity="0.38">
                <circle cx="220" cy="140" r="64" fill="#d7bc8b" />
                <circle cx="290" cy="195" r="52" fill="#d7bc8b" />
                <circle cx="430" cy="160" r="60" fill="#7eb2dd" />
              </g>
            )}

            {activeTab === 'shape' && (
              <g>
                <polygon
                  points="145,95 275,78 295,245 155,232"
                  fill="#d7bc8b"
                  fillOpacity="0.14"
                  stroke="#d7bc8b"
                  strokeWidth="1.5"
                />
                <polygon
                  points="340,88 475,105 465,248 330,235"
                  fill="#7eb2dd"
                  fillOpacity="0.14"
                  stroke="#7eb2dd"
                  strokeWidth="1.5"
                />
              </g>
            )}

            {activeTab === 'spatial' && (
              <g opacity="0.22">
                <rect x="20" y="20" width="320" height="300" fill="#d7bc8b" />
                <rect x="340" y="20" width="280" height="300" fill="#7eb2dd" />
              </g>
            )}

            {activeTab === 'ball' && (
              <g>
                <path
                  d="M 190 120 Q 250 90 295 160 T 410 135"
                  fill="none"
                  stroke="#f4efe6"
                  strokeWidth="2"
                  strokeDasharray="5 4"
                />
                <circle cx="410" cy="135" r="5.5" fill="#f4efe6" />
              </g>
            )}

            {/* Players */}
            {[
              { x: 155, y: 112, t: 0, id: 4 },
              { x: 228, y: 168, t: 0, id: 8 },
              { x: 295, y: 160, t: 0, id: 10 },
              { x: 368, y: 122, t: 1, id: 14 },
              { x: 432, y: 192, t: 1, id: 18 },
            ].map(p => {
              const color = p.t === 0 ? '#d7bc8b' : '#7eb2dd';
              return (
                <g key={p.id}>
                  {activeTab === 'tracking' && (
                    <path
                      d={`M ${p.x - 32} ${p.y + 14} Q ${p.x - 14} ${p.y + 4} ${p.x} ${p.y}`}
                      fill="none"
                      stroke={color}
                      strokeWidth="1.5"
                      strokeDasharray="3 3"
                    />
                  )}
                  <circle cx={p.x} cy={p.y} r="6" fill={color} />
                  <text
                    x={p.x}
                    y={p.y - 10}
                    textAnchor="middle"
                    fill={color}
                    fontSize="9"
                    fontFamily="IBM Plex Mono, Consolas, monospace"
                  >
                    #{p.id}
                  </text>
                </g>
              );
            })}
          </svg>
        </div>
      </div>
    </section>
  );
}
