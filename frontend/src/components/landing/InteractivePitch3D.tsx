import { useEffect, useRef, useState } from 'react';

interface SimAgent {
  id: number;
  team: 0 | 1;
  bx: number;
  by: number;
  ax: number;
  ay: number;
  freq: number;
  phase: number;
}

const SIM_AGENTS: SimAgent[] = [
  { id: 1, team: 0, bx: 44, by: 155, ax: 6, ay: 12, freq: 0.9, phase: 0.2 },
  { id: 4, team: 0, bx: 122, by: 76, ax: 16, ay: 12, freq: 1.1, phase: 0.7 },
  { id: 5, team: 0, bx: 132, by: 232, ax: 14, ay: 14, freq: 1.0, phase: 1.4 },
  { id: 6, team: 0, bx: 190, by: 132, ax: 24, ay: 16, freq: 1.3, phase: 2.1 },
  { id: 8, team: 0, bx: 214, by: 204, ax: 22, ay: 18, freq: 1.2, phase: 2.7 },
  { id: 10, team: 0, bx: 268, by: 156, ax: 28, ay: 20, freq: 1.4, phase: 0.5 },
  { id: 7, team: 0, bx: 318, by: 74, ax: 24, ay: 14, freq: 1.1, phase: 1.9 },
  { id: 9, team: 0, bx: 344, by: 194, ax: 22, ay: 18, freq: 1.3, phase: 3.1 },
  { id: 11, team: 1, bx: 432, by: 155, ax: 6, ay: 12, freq: 0.85, phase: 1.1 },
  { id: 14, team: 1, bx: 370, by: 96, ax: 16, ay: 14, freq: 1.15, phase: 2.4 },
  { id: 15, team: 1, bx: 374, by: 224, ax: 18, ay: 14, freq: 1.05, phase: 0.9 },
  { id: 16, team: 1, bx: 298, by: 118, ax: 22, ay: 18, freq: 1.25, phase: 1.7 },
  { id: 18, team: 1, bx: 294, by: 242, ax: 20, ay: 16, freq: 1.2, phase: 2.9 },
  { id: 20, team: 1, bx: 242, by: 92, ax: 24, ay: 18, freq: 1.35, phase: 0.4 },
  { id: 17, team: 1, bx: 230, by: 256, ax: 20, ay: 14, freq: 1.1, phase: 2.2 },
  { id: 19, team: 1, bx: 174, by: 54, ax: 18, ay: 12, freq: 1.0, phase: 1.3 },
];

export function InteractivePitch3D() {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const [tilt, setTilt] = useState({ rx: 22, ry: -8, rz: -6 });
  const [scrollFlatten, setScrollFlatten] = useState(0);
  const [t, setT] = useState(0);

  useEffect(() => {
    const reduced = window.matchMedia?.('(prefers-reduced-motion: reduce)').matches;
    if (reduced) return;

    let visible = true;
    let rafId = 0;
    const start = performance.now();

    const io =
      typeof IntersectionObserver !== 'undefined' && containerRef.current
        ? new IntersectionObserver(
            entries => {
              visible = entries[0]?.isIntersecting ?? true;
            },
            { threshold: 0.05 },
          )
        : null;
    if (io && containerRef.current) io.observe(containerRef.current);

    const tick = (now: number) => {
      if (visible && !document.hidden) {
        setT((now - start) / 1000);
      }
      rafId = requestAnimationFrame(tick);
    };
    rafId = requestAnimationFrame(tick);

    const onScroll = () => {
      const f = Math.min(1, Math.max(0, window.scrollY / 420));
      setScrollFlatten(f);
    };
    onScroll();
    window.addEventListener('scroll', onScroll, { passive: true });

    return () => {
      cancelAnimationFrame(rafId);
      io?.disconnect();
      window.removeEventListener('scroll', onScroll);
    };
  }, []);

  const positions = SIM_AGENTS.map(a => ({
    ...a,
    x: a.bx + Math.sin(t * a.freq + a.phase) * a.ax,
    y: a.by + Math.cos(t * a.freq * 0.85 + a.phase) * a.ay,
  }));

  const passCycle = (t * 0.65) % 4;
  const passIdx = Math.floor(passCycle);
  const passProg = passCycle - passIdx;
  const chain = [positions[3], positions[5], positions[6], positions[7], positions[5]];
  const from = chain[passIdx] ?? positions[5];
  const to = chain[passIdx + 1] ?? positions[6];
  const ballX = from.x + (to.x - from.x) * passProg;
  const ballY = from.y + (to.y - from.y) * passProg;

  const rx = tilt.rx * (1 - scrollFlatten * 0.88);
  const ry = tilt.ry * (1 - scrollFlatten * 0.9);
  const rz = tilt.rz * (1 - scrollFlatten);

  return (
    <div
      ref={containerRef}
      className="lp-pitch-perspective"
      onMouseMove={e => {
        const rect = e.currentTarget.getBoundingClientRect();
        const nx = (e.clientX - rect.left) / Math.max(1, rect.width) - 0.5;
        const ny = (e.clientY - rect.top) / Math.max(1, rect.height) - 0.5;
        setTilt({ rx: 22 - ny * 10, ry: -8 + nx * 12, rz: -6 + nx * 4 });
      }}
      onMouseLeave={() => setTilt({ rx: 22, ry: -8, rz: -6 })}
    >
      <div
        className="lp-pitch-stage"
        style={{
          transform: `rotateX(${rx.toFixed(2)}deg) rotateY(${ry.toFixed(2)}deg) rotateZ(${rz.toFixed(2)}deg)`,
        }}
      >
        <svg viewBox="0 0 480 310" role="img" aria-label="Sân bóng 105x68m mô phỏng 3D sang 2D">
          <defs>
            <linearGradient id="lpFieldGrad" x1="0" y1="0" x2="0.8" y2="1">
              <stop offset="0%" stopColor="#1e3429" />
              <stop offset="100%" stopColor="#0d1813" />
            </linearGradient>
            <radialGradient id="lpZoneGlow">
              <stop offset="0%" stopColor="#d7bc8b" stopOpacity="0.22" />
              <stop offset="100%" stopColor="#d7bc8b" stopOpacity="0" />
            </radialGradient>
          </defs>

          <rect width="480" height="310" rx="8" fill="url(#lpFieldGrad)" />
          <g fill="#a5c8aa" opacity="0.04">
            {[0, 96, 192, 288, 384].map(x => (
              <rect key={x} x={x} y="0" width="48" height="310" />
            ))}
          </g>

          {/* FIFA 105x68m Pitch Lines */}
          <g fill="none" stroke="#c8d4c7" strokeOpacity="0.58" strokeWidth="1.25">
            <rect x="10" y="10" width="460" height="290" />
            <path d="M240 10V300M10 81H80V229H10M470 81H400V229H470M10 122H34V188H10M470 122H446V188H470" />
            <circle cx="240" cy="155" r="44" />
            <circle cx="240" cy="155" r="2" fill="#c8d4c7" />
            <path d="M80 121Q112 155 80 189M400 121Q368 155 400 189" />
          </g>

          {/* Subtle spatial zone around active carrier */}
          <circle cx={ballX} cy={ballY} r="62" fill="url(#lpZoneGlow)" />

          {/* Fading Champagne Gold pass arc */}
          <path
            d={`M ${from.x} ${from.y} Q ${(from.x + to.x) / 2} ${(from.y + to.y) / 2 - 18} ${to.x} ${to.y}`}
            fill="none"
            stroke="#d7bc8b"
            strokeWidth="1.8"
            strokeDasharray="4 4"
            strokeOpacity={0.82 - passProg * 0.35}
          />

          {/* Players */}
          {positions.map(p => {
            const color = p.team === 0 ? '#d7bc8b' : '#85b8e0';
            return (
              <g key={p.id}>
                <circle cx={p.x} cy={p.y} r="8.5" fill="none" stroke={color} strokeOpacity="0.35" strokeWidth="1" />
                <circle cx={p.x} cy={p.y} r="4.5" fill={color} />
                <text
                  x={p.x}
                  y={p.y - 10}
                  textAnchor="middle"
                  fill={color}
                  fontSize="7.5"
                  fontFamily="IBM Plex Mono, Consolas, monospace"
                >
                  #{p.id}
                </text>
              </g>
            );
          })}

          {/* Ball */}
          <circle cx={ballX} cy={ballY} r="6" fill="none" stroke="#f4efe6" strokeOpacity="0.45" />
          <circle cx={ballX} cy={ballY} r="3.4" fill="#f4efe6" stroke="#090a0c" strokeWidth="1" />
        </svg>
      </div>
      <span className="lp-badge-preview">Minh họa công nghệ · Technology Preview</span>
    </div>
  );
}
