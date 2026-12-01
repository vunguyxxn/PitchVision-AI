import { useEffect, useState } from 'react';
import { BrandLogo } from '../BrandLogo';
import type { WorkspaceView } from '../LandingPage';

const NAV_ITEMS = [
  { id: 'technology', label: 'Công nghệ' },
  { id: 'story', label: 'Quy trình AI' },
  { id: 'experience', label: 'Xem trước Studio' },
  { id: 'tactical-demo', label: 'Chiến thuật 6 lớp' },
  { id: 'workflow', label: 'Cách hoạt động' },
] as const;

export function LandingNav({ onEnterWorkspace }: { onEnterWorkspace: (view: WorkspaceView) => void }) {
  const [scrolled, setScrolled] = useState(false);
  const [progress, setProgress] = useState(0);
  const [activeId, setActiveId] = useState<string>('technology');
  const [mobileOpen, setMobileOpen] = useState(false);

  useEffect(() => {
    const onScroll = () => {
      const y = window.scrollY;
      setScrolled(y > 24);
      const maxScroll = Math.max(1, document.documentElement.scrollHeight - window.innerHeight);
      setProgress(Math.min(1, Math.max(0, y / maxScroll)));
    };
    onScroll();
    window.addEventListener('scroll', onScroll, { passive: true });
    return () => window.removeEventListener('scroll', onScroll);
  }, []);

  useEffect(() => {
    const sections = NAV_ITEMS.map(item => document.getElementById(item.id)).filter(
      (el): el is HTMLElement => el !== null,
    );
    if (sections.length === 0 || typeof IntersectionObserver === 'undefined') return;
    const io = new IntersectionObserver(
      entries => {
        const visible = entries.filter(e => e.isIntersecting).sort((a, b) => b.intersectionRatio - a.intersectionRatio);
        if (visible[0]?.target.id) {
          setActiveId(visible[0].target.id);
        }
      },
      { rootMargin: '-25% 0px -55% 0px', threshold: [0.1, 0.4] },
    );
    sections.forEach(s => io.observe(s));
    return () => io.disconnect();
  }, []);

  return (
    <>
      <div className="lp-progress-track" aria-hidden="true">
        <div className="lp-progress-bar" style={{ transform: `scaleX(${progress})` }} />
      </div>
      <header className={`lp-nav-header${scrolled ? ' scrolled' : ''}`}>
        <div className="lp-nav-inner">
          <a href="#home" className="brand-link" aria-label="PitchVision AI Trang chủ">
            <BrandLogo />
          </a>

          <nav className="lp-nav-links" aria-label="Điều hướng trang chủ">
            {NAV_ITEMS.map(item => (
              <a
                key={item.id}
                href={`#${item.id}`}
                className={`lp-nav-link${activeId === item.id ? ' active' : ''}`}
              >
                {item.label}
              </a>
            ))}
          </nav>

          <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
            <button
              type="button"
              className="lp-btn-gold"
              onClick={() => onEnterWorkspace('studio')}
            >
              Vào Workspace ↗
            </button>
            <button
              type="button"
              className="lp-mobile-toggle"
              aria-label="Mở menu điều hướng"
              onClick={() => setMobileOpen(v => !v)}
            >
              ☰
            </button>
          </div>
        </div>

        {mobileOpen && (
          <div
            style={{
              background: 'rgba(9, 10, 12, 0.96)',
              borderTop: '1px solid #2a2b30',
              padding: '12px 28px 18px',
              display: 'flex',
              flexDirection: 'column',
              gap: 10,
            }}
          >
            {NAV_ITEMS.map(item => (
              <a
                key={item.id}
                href={`#${item.id}`}
                className="lp-nav-link"
                onClick={() => setMobileOpen(false)}
              >
                {item.label}
              </a>
            ))}
          </div>
        )}
      </header>
    </>
  );
}
