import { BrandLogo } from './BrandLogo';
import type { WorkspaceView } from './LandingPage';

const NAV_ITEMS: { view: WorkspaceView; icon: string; label: string }[] = [
  { view: 'overview', icon: '▦', label: 'Tổng quan' },
  { view: 'library', icon: '▱', label: 'Thư viện Trận đấu' },
  { view: 'studio', icon: '▷', label: 'Studio Trận đấu' },
  { view: 'tactical', icon: '⌗', label: 'Phân tích Chiến thuật' },
  { view: 'players', icon: '◎', label: 'Thông số Cầu thủ' },
  { view: 'reports', icon: '▤', label: 'Báo cáo & Trợ lý AI' },
];

export function Sidebar({
  activeView,
  onSelectView,
  onBackHome,
  apiOnline,
}: {
  activeView: WorkspaceView;
  onSelectView: (v: WorkspaceView) => void;
  onBackHome: () => void;
  apiOnline: boolean;
}) {
  return (
    <aside className="side">
      <BrandLogo />

      <div>
        <div className="side-label">Không gian phân tích</div>
        {NAV_ITEMS.map(item => (
          <button
            key={item.view}
            type="button"
            className={activeView === item.view ? 'active' : ''}
            title={item.label}
            onClick={() => onSelectView(item.view)}
          >
            <span className="ico">{item.icon}</span>
            <span className="navtext">{item.label}</span>
          </button>
        ))}
      </div>

      <div>
        <div className="side-label">Hệ thống</div>
        <button
          type="button"
          className={activeView === 'diagnostics' ? 'active' : ''}
          title="Chẩn đoán Hệ thống"
          onClick={() => onSelectView('diagnostics')}
        >
          <span className="ico">◫</span>
          <span className="navtext">Chẩn đoán Hệ thống</span>
        </button>
      </div>

      <div className="bottom">
        <button type="button" title="Về trang chủ" onClick={onBackHome}>
          <span className="ico">↖</span>
          <span className="navtext">Về trang chủ</span>
        </button>
        <div className="side-label" style={{ marginTop: 18 }}>
          <span className={`status-dot ${apiOnline ? '' : 'offline'}`} />
          {apiOnline ? 'Đã kết nối API' : 'Chế độ Cục bộ'}
        </div>
      </div>
    </aside>
  );
}
