import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import type { MatchReport, OverlayFramesResponse, PlayerEntry } from '../types/matchReport';
import { findNearestOverlayFrameIndex } from '../utils/overlayLookup';
import { fmt } from './OverviewCards';

type ToolId =
  | 'select'
  | 'pass'
  | 'run'
  | 'dribble'
  | 'shot'
  | 'line'
  | 'draw'
  | 'zone'
  | 'add_player';

type PitchView = 'full' | 'left' | 'right';

interface BoardToken {
  id: string;
  trackId: number;
  teamCode: number; // 0=Team0, 1=Team1, 2=GK, 3=Ref, -1=Unknown
  x: number;
  y: number;
  manual: boolean;
  tag?: string;
}

interface BoardBall {
  x: number;
  y: number;
}

interface DrawingItem {
  id: string;
  kind: 'pass' | 'run' | 'dribble' | 'shot' | 'line' | 'draw' | 'zone';
  team: 0 | 1;
  points: [number, number][];
}

function formatClock(sec: number): string {
  if (!Number.isFinite(sec) || sec < 0) return '00:00';
  const m = Math.floor(sec / 60);
  const s = Math.floor(sec % 60);
  return `${String(m).padStart(2, '0')}:${String(s).padStart(2, '0')}`;
}

function aggregateTeamHeatmap(players: Record<string, PlayerEntry>, teamId: number): number[][] | null {
  const rows = 8;
  const cols = 12;
  const sum = Array.from({ length: rows }, () => Array<number>(cols).fill(0));
  let totalWeight = 0;
  for (const p of Object.values(players)) {
    const grid = p.analytics.heatmap_grid;
    const w = p.analytics.valid_samples;
    if (!grid || w <= 0) continue;
    if (!p.team_ids_seen.includes(teamId)) continue;
    totalWeight += w;
    for (let y = 0; y < rows; y += 1) {
      for (let x = 0; x < cols; x += 1) {
        sum[y][x] += (grid[y]?.[x] ?? 0) * w;
      }
    }
  }
  if (totalWeight <= 0) return null;
  return sum.map(row => row.map(v => v / totalWeight));
}

function buildDribblePath(x1: number, y1: number, x2: number, y2: number): string {
  const dx = x2 - x1;
  const dy = y2 - y1;
  const len = Math.hypot(dx, dy);
  if (len < 1.5) return `M${x1},${y1} L${x2},${y2}`;
  const steps = Math.max(4, Math.min(18, Math.round(len / 2.2)));
  const ux = dx / len;
  const uy = dy / len;
  const nx = -uy;
  const ny = ux;
  const parts: string[] = [`M${x1.toFixed(2)},${y1.toFixed(2)}`];
  for (let i = 1; i < steps; i += 1) {
    const t = i / steps;
    const amp = i % 2 === 0 ? 1.15 : -1.15;
    const px = x1 + dx * t + nx * amp;
    const py = y1 + dy * t + ny * amp;
    parts.push(`L${px.toFixed(2)},${py.toFixed(2)}`);
  }
  parts.push(`L${x2.toFixed(2)},${y2.toFixed(2)}`);
  return parts.join(' ');
}

function tokenColors(teamCode: number): { fill: string; stroke: string; text: string } {
  if (teamCode === 0) return { fill: '#d7bc8b', stroke: '#14110d', text: '#14110d' };
  if (teamCode === 1) return { fill: '#9dbed6', stroke: '#0c131a', text: '#0c131a' };
  if (teamCode === 2) return { fill: '#f4f1ea', stroke: '#d7bc8b', text: '#14110d' };
  if (teamCode === 3) return { fill: '#45484f', stroke: '#9a9b9d', text: '#f4f1ea' };
  return { fill: '#66686c', stroke: '#f4f1ea', text: '#f4f1ea' };
}

const TOOLS: { id: ToolId; label: string; icon: string }[] = [
  { id: 'select', label: 'Di chuyển', icon: '✥' },
  { id: 'pass', label: 'Chuyền', icon: '→' },
  { id: 'run', label: 'Chạy chỗ', icon: '⇢' },
  { id: 'dribble', label: 'Rê bóng', icon: '〰' },
  { id: 'shot', label: 'Sút', icon: '⇒' },
  { id: 'line', label: 'Đường nối', icon: '—' },
  { id: 'draw', label: 'Vẽ tay', icon: '✎' },
  { id: 'zone', label: 'Vùng', icon: '▭' },
  { id: 'add_player', label: '+ Cầu thủ', icon: '⊕' },
];

export function TacticsBoard({
  report,
  sourceName,
  overlayFrames,
  currentTime,
  selectedPlayerId,
  onSelectPlayer,
  onSeekTime,
  onNotify,
}: {
  report: MatchReport;
  sourceName: string;
  overlayFrames: OverlayFramesResponse | null;
  currentTime: number;
  selectedPlayerId: string | null;
  onSelectPlayer: (id: string | null) => void;
  onSeekTime?: (t: number) => void;
  onNotify: (msg: string) => void;
}) {
  const { length: L, width: W } = report.pitch_dimensions_m;
  const maxDuration = useMemo(() => {
    if (overlayFrames?.frames.length) {
      return overlayFrames.frames[overlayFrames.frames.length - 1].t || 30;
    }
    return report.summary_meta.end_time_s ?? 30;
  }, [overlayFrames, report.summary_meta.end_time_s]);

  const [tool, setTool] = useState<ToolId>('select');
  const [pitchView, setPitchView] = useState<PitchView>('full');
  const [activeTeam, setActiveTeam] = useState<0 | 1>(0);
  const [boardTime, setBoardTime] = useState<number>(currentTime || 0);
  const [playing, setPlaying] = useState(false);

  const [showHeat0, setShowHeat0] = useState(false);
  const [showHeat1, setShowHeat1] = useState(false);
  const [showLines, setShowLines] = useState(false);
  const [showEvents, setShowEvents] = useState(false);

  const [isManualEdited, setIsManualEdited] = useState(false);
  const [manualTokens, setManualTokens] = useState<BoardToken[] | null>(null);
  const [manualBall, setManualBall] = useState<BoardBall | null>(null);
  const [drawings, setDrawings] = useState<DrawingItem[]>([]);
  const [draftDrawing, setDraftDrawing] = useState<DrawingItem | null>(null);
  const [selectedDrawingId, setSelectedDrawingId] = useState<string | null>(null);
  const [customTags, setCustomTags] = useState<Record<string, string>>({});

  const svgRef = useRef<SVGSVGElement | null>(null);
  const prevCurrentTimeRef = useRef(currentTime);
  const manualTokensRef = useRef<BoardToken[] | null>(null);
  const dragRef = useRef<
    | { type: 'token'; id: string }
    | { type: 'ball' }
    | { type: 'draw'; item: DrawingItem }
    | null
  >(null);

  useEffect(() => {
    if (currentTime === prevCurrentTimeRef.current) return;
    prevCurrentTimeRef.current = currentTime;
    if (!playing && !isManualEdited) {
      setBoardTime(currentTime);
    }
  }, [currentTime, playing, isManualEdited]);

  useEffect(() => {
    if (!playing) return;
    const stepMs = 40;
    const timer = window.setInterval(() => {
      setBoardTime(prev => {
        const next = prev + stepMs / 1000;
        if (next >= maxDuration) {
          setPlaying(false);
          return maxDuration;
        }
        return next;
      });
    }, stepMs);
    return () => window.clearInterval(timer);
  }, [playing, maxDuration]);

  const observedState = useMemo((): {
    tokens: BoardToken[];
    ball: BoardBall | null;
    fromVideo: boolean;
    fallbackTime: number | null;
  } => {
    const extractTokens = (frame: OverlayFramesResponse['frames'][number] | null): BoardToken[] => {
      if (!frame) return [];
      const out: BoardToken[] = [];
      for (const [tid, teamCode, , , px, py] of frame.p) {
        if (px === null || py === null || px < 0 || px > L || py < 0 || py > W) continue;
        out.push({
          id: String(tid),
          trackId: tid,
          teamCode,
          x: px,
          y: py,
          manual: false,
        });
      }
      return out;
    };

    if (overlayFrames?.frames.length) {
      const frames = overlayFrames.frames;
      const idx = findNearestOverlayFrameIndex(frames, boardTime);
      let usedFrame = idx >= 0 ? frames[idx] : null;
      let tokens = extractTokens(usedFrame);
      let fallbackTime: number | null = null;

      if (tokens.length === 0 && idx >= 0) {
        const maxWindow = 38;
        let foundIdx = -1;
        for (let d = 1; d <= maxWindow; d += 1) {
          if (idx - d >= 0 && extractTokens(frames[idx - d]).length > 0) {
            foundIdx = idx - d;
            break;
          }
          if (idx + d < frames.length && extractTokens(frames[idx + d]).length > 0) {
            foundIdx = idx + d;
            break;
          }
        }
        if (foundIdx >= 0) {
          usedFrame = frames[foundIdx];
          tokens = extractTokens(usedFrame);
          fallbackTime = usedFrame.t;
        }
      }

      const b = usedFrame?.b;
      const ball =
        b && b[2] !== null && b[3] !== null && b[2] >= 0 && b[2] <= L && b[3] >= 0 && b[3] <= W
          ? { x: b[2], y: b[3] }
          : null;
      return { tokens, ball, fromVideo: true, fallbackTime };
    }

    const tokens: BoardToken[] = [];
    for (const [id, p] of Object.entries(report.players)) {
      const pos = p.analytics.avg_position_m;
      if (!pos) continue;
      const [px, py] = pos;
      if (px < 0 || px > L || py < 0 || py > W) continue;
      const teamCode =
        p.role === 'goalkeeper' ? 2 : p.team_ids_seen.includes(0) ? 0 : p.team_ids_seen.includes(1) ? 1 : -1;
      tokens.push({
        id,
        trackId: p.track_id,
        teamCode,
        x: px,
        y: py,
        manual: false,
      });
    }
    return { tokens, ball: null, fromVideo: false, fallbackTime: null };
  }, [overlayFrames, boardTime, L, W, report.players]);

  const activeTokens = isManualEdited && manualTokens !== null ? manualTokens : observedState.tokens;
  const activeBall = isManualEdited ? manualBall : observedState.ball;

  const team0Grid = useMemo(() => (showHeat0 ? aggregateTeamHeatmap(report.players, 0) : null), [showHeat0, report.players]);
  const team1Grid = useMemo(() => (showHeat1 ? aggregateTeamHeatmap(report.players, 1) : null), [showHeat1, report.players]);

  const toPitchCoords = useCallback(
    (clientX: number, clientY: number): [number, number] | null => {
      const svg = svgRef.current;
      if (!svg) return null;
      const ctm = svg.getScreenCTM();
      if (!ctm) return null;
      const pt = svg.createSVGPoint();
      pt.x = clientX;
      pt.y = clientY;
      const res = pt.matrixTransform(ctm.inverse());
      return [
        Math.max(0, Math.min(L, Number(res.x.toFixed(2)))),
        Math.max(0, Math.min(W, Number(res.y.toFixed(2)))),
      ];
    },
    [L, W],
  );

  function capturePointerSafe(pointerId: number) {
    try {
      svgRef.current?.setPointerCapture(pointerId);
    } catch {
      // Ignore synthetic/non-active pointer events in headless tests.
    }
  }

  function ensureManualSnapshot() {
    if (!isManualEdited) {
      const snapshot = observedState.tokens.map(t => ({ ...t }));
      manualTokensRef.current = snapshot;
      setManualTokens(snapshot);
      setManualBall(observedState.ball ? { ...observedState.ball } : null);
      setIsManualEdited(true);
    }
  }

  function handleRestoreRealCoords() {
    manualTokensRef.current = null;
    setIsManualEdited(false);
    setManualTokens(null);
    setManualBall(null);
    onNotify('Đã khôi phục tọa độ thật từ Video / Báo cáo.');
  }

  function handleSvgPointerDown(e: React.PointerEvent<SVGSVGElement>) {
    const pt = toPitchCoords(e.clientX, e.clientY);
    if (!pt) return;

    if (tool === 'add_player') {
      setPlaying(false);
      ensureManualSnapshot();
      const base = manualTokensRef.current ?? manualTokens ?? observedState.tokens;
      const nextNum = 900 + base.length + 1;
      const newToken: BoardToken = {
        id: `manual-${Date.now()}`,
        trackId: nextNum,
        teamCode: activeTeam,
        x: pt[0],
        y: pt[1],
        manual: true,
      };
      const next = [...base, newToken];
      manualTokensRef.current = next;
      setManualTokens(next);
      onSelectPlayer(newToken.id);
      setSelectedDrawingId(null);
      return;
    }

    if (tool === 'select') {
      setSelectedDrawingId(null);
      return;
    }

    setPlaying(false);
    const newItem: DrawingItem = {
      id: `draw-${Date.now()}`,
      kind: tool,
      team: activeTeam,
      points: [pt, pt],
    };
    dragRef.current = { type: 'draw', item: newItem };
    setDraftDrawing(newItem);
    setSelectedDrawingId(null);
    capturePointerSafe(e.pointerId);
  }

  function handleSvgPointerMove(e: React.PointerEvent<SVGSVGElement>) {
    const drag = dragRef.current;
    if (!drag) return;
    const pt = toPitchCoords(e.clientX, e.clientY);
    if (!pt) return;

    if (drag.type === 'token') {
      const base = manualTokensRef.current ?? manualTokens ?? observedState.tokens;
      const next = base.map(t => (t.id === drag.id ? { ...t, x: pt[0], y: pt[1] } : t));
      manualTokensRef.current = next;
      setManualTokens(next);
      return;
    }

    if (drag.type === 'ball') {
      setManualBall({ x: pt[0], y: pt[1] });
      return;
    }

    if (drag.type === 'draw') {
      if (drag.item.kind === 'draw') {
        const updated: DrawingItem = { ...drag.item, points: [...drag.item.points, pt] };
        drag.item = updated;
        setDraftDrawing(updated);
      } else {
        const updated: DrawingItem = { ...drag.item, points: [drag.item.points[0], pt] };
        drag.item = updated;
        setDraftDrawing(updated);
      }
    }
  }

  function handleSvgPointerUp() {
    const drag = dragRef.current;
    if (!drag) return;
    if (drag.type === 'draw' && draftDrawing) {
      const p0 = draftDrawing.points[0];
      const pLast = draftDrawing.points[draftDrawing.points.length - 1];
      if (Math.hypot(pLast[0] - p0[0], pLast[1] - p0[1]) > 1.0 || draftDrawing.points.length > 3) {
        setDrawings(prev => [...prev, draftDrawing]);
        setSelectedDrawingId(draftDrawing.id);
      }
      setDraftDrawing(null);
    }
    dragRef.current = null;
  }

  function handleUndo() {
    if (drawings.length > 0) {
      setDrawings(prev => prev.slice(0, -1));
      setSelectedDrawingId(null);
      return;
    }
    if (isManualEdited && manualTokens && manualTokens.some(t => t.manual)) {
      const idx = [...manualTokens].reverse().findIndex(t => t.manual);
      if (idx >= 0) {
        const removeAt = manualTokens.length - 1 - idx;
        setManualTokens(manualTokens.filter((_, i) => i !== removeAt));
      }
    }
  }

  function handleExportPng() {
    const svg = svgRef.current;
    if (!svg) return;
    const serializer = new XMLSerializer();
    const svgStr = serializer.serializeToString(svg);
    const svgBlob = new Blob([svgStr], { type: 'image/svg+xml;charset=utf-8' });
    const url = URL.createObjectURL(svgBlob);
    const img = new Image();
    img.onload = () => {
      const canvas = document.createElement('canvas');
      canvas.width = 1600;
      canvas.height = 1040;
      const ctx = canvas.getContext('2d');
      if (ctx) {
        ctx.fillStyle = '#090a0c';
        ctx.fillRect(0, 0, canvas.width, canvas.height);
        ctx.drawImage(img, 0, 0, canvas.width, canvas.height);
        canvas.toBlob(pngBlob => {
          if (!pngBlob) return;
          const pngUrl = URL.createObjectURL(pngBlob);
          const a = document.createElement('a');
          const safe = (sourceName || 'pitchvision').replace(/[^a-zA-Z0-9_-]+/g, '_');
          a.href = pngUrl;
          a.download = `${safe}_tactics_board.png`;
          a.click();
          window.setTimeout(() => URL.revokeObjectURL(pngUrl), 1000);
          onNotify(`Đã xuất ảnh ${a.download}`);
        }, 'image/png');
      }
      URL.revokeObjectURL(url);
    };
    img.src = url;
  }

  const viewBox =
    pitchView === 'left'
      ? `-4 -4 58 ${W + 8}`
      : pitchView === 'right'
      ? `${L - 54} -4 58 ${W + 8}`
      : `-4 -4 ${L + 8} ${W + 8}`;

  const selectedToken = activeTokens.find(t => t.id === selectedPlayerId) ?? null;
  const selectedReportPlayer: PlayerEntry | undefined = selectedToken
    ? report.players[String(selectedToken.trackId)]
    : undefined;
  const selectedDrawing = drawings.find(d => d.id === selectedDrawingId) ?? null;

  function renderDrawing(item: DrawingItem, isDraft = false) {
    const color = item.team === 0 ? '#d7bc8b' : '#9dbed6';
    const isSel = !isDraft && selectedDrawingId === item.id;
    const p0 = item.points[0];
    const p1 = item.points[item.points.length - 1];

    if (item.kind === 'zone') {
      const x = Math.min(p0[0], p1[0]);
      const y = Math.min(p0[1], p1[1]);
      const w = Math.abs(p1[0] - p0[0]);
      const h = Math.abs(p1[1] - p0[1]);
      return (
        <rect
          key={item.id}
          x={x}
          y={y}
          width={w}
          height={h}
          fill={color}
          fillOpacity={isSel ? 0.28 : 0.18}
          stroke={color}
          strokeWidth={isSel ? 0.9 : 0.55}
          strokeDasharray="1.5 1"
          style={{ cursor: 'pointer' }}
          onClick={e => {
            e.stopPropagation();
            setSelectedDrawingId(item.id);
          }}
        />
      );
    }

    if (item.kind === 'draw') {
      return (
        <polyline
          key={item.id}
          fill="none"
          stroke={color}
          strokeWidth={isSel ? 1.0 : 0.65}
          strokeLinecap="round"
          strokeLinejoin="round"
          points={item.points.map(p => `${p[0]},${p[1]}`).join(' ')}
          style={{ cursor: 'pointer' }}
          onClick={e => {
            e.stopPropagation();
            setSelectedDrawingId(item.id);
          }}
        />
      );
    }

    if (item.kind === 'dribble') {
      return (
        <path
          key={item.id}
          d={buildDribblePath(p0[0], p0[1], p1[0], p1[1])}
          fill="none"
          stroke={color}
          strokeWidth={isSel ? 1.0 : 0.65}
          markerEnd={`url(#tb-arrow-${item.team})`}
          style={{ cursor: 'pointer' }}
          onClick={e => {
            e.stopPropagation();
            setSelectedDrawingId(item.id);
          }}
        />
      );
    }

    const dash = item.kind === 'run' ? '2 1.4' : undefined;
    const width = item.kind === 'shot' ? 1.2 : isSel ? 1.0 : 0.7;
    const marker = item.kind === 'line' ? undefined : `url(#tb-arrow-${item.team})`;

    return (
      <line
        key={item.id}
        x1={p0[0]}
        y1={p0[1]}
        x2={p1[0]}
        y2={p1[1]}
        stroke={color}
        strokeWidth={width}
        strokeDasharray={dash}
        markerEnd={marker}
        style={{ cursor: 'pointer' }}
        onClick={e => {
          e.stopPropagation();
          setSelectedDrawingId(item.id);
        }}
      />
    );
  }

  return (
    <section className="panel" aria-label="Bảng Chiến Thuật Tương Tác">
      <div className="panel-head">
        <div>
          <div className="eyebrow">Bảng Chiến Thuật HLV · Tọa độ thật</div>
          <h3>Sa bàn 105 × 68 m đồng bộ Video</h3>
        </div>
        <div className="toolbar" style={{ flexWrap: 'nowrap', minHeight: 34 }}>
          <span className="pill" style={{ whiteSpace: 'nowrap' }}>
            {isManualEdited
              ? 'Mô phỏng HLV (đã chỉnh tay)'
              : observedState.fromVideo
              ? 'Tọa độ thật từ Video (PnLCalib)'
              : 'Vị trí trung bình từ match_report.json'}
          </span>
          {isManualEdited && (
            <button type="button" style={{ whiteSpace: 'nowrap' }} onClick={handleRestoreRealCoords}>
              ↺ Khôi phục tọa độ Video
            </button>
          )}
        </div>
      </div>

      <div className="panel-body">
        <div className="tactics-layout">
          {/* Left Coach Tool Rail */}
          <div className="tactics-rail" role="toolbar" aria-label="Công cụ vẽ chiến thuật">
            {TOOLS.map(t => (
              <button
                key={t.id}
                type="button"
                className={tool === t.id ? 'primary' : ''}
                onClick={() => setTool(t.id)}
              >
                <span>{t.icon}</span> {t.label}
              </button>
            ))}
            <hr style={{ borderColor: 'var(--line)', margin: '4px 0' }} />
            <button type="button" onClick={handleUndo} disabled={!drawings.length && !isManualEdited}>
              ↶ Hoàn tác
            </button>
            <button
              type="button"
              onClick={() => {
                setDrawings([]);
                setSelectedDrawingId(null);
              }}
              disabled={!drawings.length}
            >
              ✕ Xóa nét vẽ
            </button>
            <button type="button" onClick={handleExportPng}>
              Xuất ảnh PNG ↓
            </button>
          </div>

          {/* Center Interactive Pitch + Scrubber */}
          <div className="min-w-0">
            <div className="split" style={{ marginBottom: 10, flexWrap: 'wrap' }}>
              <div className="toolbar" role="group" aria-label="Góc nhìn sân">
                {(
                  [
                    ['full', 'Cả sân'],
                    ['left', 'Nửa trái'],
                    ['right', 'Nửa phải'],
                  ] as const
                ).map(([v, label]) => (
                  <button
                    key={v}
                    type="button"
                    className={pitchView === v ? 'primary' : ''}
                    onClick={() => setPitchView(v)}
                  >
                    {label}
                  </button>
                ))}
              </div>
              <div className="toolbar" aria-label="Lớp dữ liệu nền">
                {(
                  [
                    ['Nhiệt Đội 0', showHeat0, setShowHeat0],
                    ['Nhiệt Đội 1', showHeat1, setShowHeat1],
                    ['Đường tuyến đội', showLines, setShowLines],
                    ['Mũi tên sự kiện', showEvents, setShowEvents],
                  ] as const
                ).map(([label, checked, setter]) => (
                  <label key={label} className="small muted flex items-center gap-1.5 cursor-pointer">
                    <input
                      type="checkbox"
                      checked={checked}
                      onChange={e => setter(e.target.checked)}
                      style={{ accentColor: 'var(--gold)' }}
                    />
                    {label}
                  </label>
                ))}
              </div>
            </div>

            <svg
              ref={svgRef}
              className="pitch-svg"
              viewBox={viewBox}
              role="img"
              aria-label="Bảng chiến thuật sân FIFA 105x68m"
              style={{ touchAction: 'none', userSelect: 'none', cursor: tool === 'select' ? 'default' : 'crosshair' }}
              onPointerDown={handleSvgPointerDown}
              onPointerMove={handleSvgPointerMove}
              onPointerUp={handleSvgPointerUp}
              onPointerCancel={handleSvgPointerUp}
            >
              <defs>
                <pattern id="tb-stripes" width={L / 10} height={W} patternUnits="userSpaceOnUse">
                  <rect width={L / 20} height={W} fill="#c0d1b5" opacity=".03" />
                </pattern>
                <marker id="tb-arrow-0" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="4.5" markerHeight="4.5" orient="auto-start-reverse">
                  <path d="M0 0 L10 5 L0 10 Z" fill="#d7bc8b" />
                </marker>
                <marker id="tb-arrow-1" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="4.5" markerHeight="4.5" orient="auto-start-reverse">
                  <path d="M0 0 L10 5 L0 10 Z" fill="#9dbed6" />
                </marker>
              </defs>

              <rect x="-4" y="-4" width={L + 8} height={W + 8} fill="#141e18" rx="2" />
              <rect width={L} height={W} fill="url(#tb-stripes)" />

              {team0Grid &&
                team0Grid.map((row, y) =>
                  row.map(
                    (n, x) =>
                      n > 0 && (
                        <rect
                          key={`h0-${x}-${y}`}
                          x={(x * L) / 12}
                          y={(y * W) / 8}
                          width={L / 12}
                          height={W / 8}
                          fill="#d7bc8b"
                          opacity={Math.min(0.65, 0.1 + n * 4)}
                        />
                      ),
                  ),
                )}

              {team1Grid &&
                team1Grid.map((row, y) =>
                  row.map(
                    (n, x) =>
                      n > 0 && (
                        <rect
                          key={`h1-${x}-${y}`}
                          x={(x * L) / 12}
                          y={(y * W) / 8}
                          width={L / 12}
                          height={W / 8}
                          fill="#9dbed6"
                          opacity={Math.min(0.65, 0.1 + n * 4)}
                        />
                      ),
                  ),
                )}

              <g fill="none" stroke="#a6b5a4" strokeWidth=".3" opacity=".78">
                <rect width={L} height={W} />
                <line x1={L / 2} x2={L / 2} y2={W} />
                <circle cx={L / 2} cy={W / 2} r="9.15" />
                {[0, 1].map(side => (
                  <g key={side}>
                    <rect x={side ? L - 16.5 : 0} y={(W - 40.32) / 2} width="16.5" height="40.32" />
                    <rect x={side ? L - 5.5 : 0} y={(W - 18.32) / 2} width="5.5" height="18.32" />
                    <circle fill="#a6b5a4" cx={side ? L - 11 : 11} cy={W / 2} r=".35" />
                  </g>
                ))}
                <circle cx={L / 2} cy={W / 2} r=".4" fill="#a6b5a4" />
              </g>

              {showLines &&
                Object.entries(report.tactical_spatial.team_lines).map(
                  ([team, l]) =>
                    l.valid_frames > 0 &&
                    (['median_defensive_line_x_m', 'median_midfield_x_m', 'median_attacking_line_x_m'] as const).map(
                      (key, i) =>
                        l[key] != null && (
                          <line
                            key={`ln-${team}-${key}`}
                            x1={l[key]!}
                            x2={l[key]!}
                            y1={0}
                            y2={W}
                            stroke={team === '0' ? '#d7bc8b' : '#9dbed6'}
                            strokeWidth=".5"
                            strokeDasharray={i === 1 ? '1 1' : '2 1'}
                          />
                        ),
                    ),
                )}

              {showEvents &&
                report.events.map((e, i) => {
                  const a = e.release_position_m;
                  const b = e.reception_position_m;
                  if (!a || !b) return null;
                  return (
                    <line
                      key={`ev-${i}`}
                      x1={a[0]}
                      y1={a[1]}
                      x2={b[0]}
                      y2={b[1]}
                      stroke={e.event_type === 'PASS' ? '#d7bc8b' : '#d99a9a'}
                      strokeWidth="0.45"
                      opacity="0.55"
                      markerEnd="url(#tb-arrow-0)"
                    />
                  );
                })}

              {drawings.map(d => renderDrawing(d, false))}
              {draftDrawing && renderDrawing(draftDrawing, true)}

              {activeTokens.map(t => {
                const colors = tokenColors(t.teamCode);
                const isSel = selectedPlayerId === t.id;
                const tag = customTags[t.id] || t.tag || (t.teamCode === 2 ? 'TM' : t.teamCode === 3 ? 'TT' : '');
                return (
                  <g
                    key={t.id}
                    style={{ cursor: tool === 'select' ? 'grab' : 'pointer' }}
                    onPointerDown={e => {
                      if (tool !== 'select') return;
                      e.stopPropagation();
                      setPlaying(false);
                      ensureManualSnapshot();
                      onSelectPlayer(t.id);
                      setSelectedDrawingId(null);
                      dragRef.current = { type: 'token', id: t.id };
                      capturePointerSafe(e.pointerId);
                    }}
                  >
                    <circle
                      cx={t.x}
                      cy={t.y}
                      r={isSel ? 2.6 : 2.1}
                      fill={colors.fill}
                      stroke={isSel ? '#f4f1ea' : colors.stroke}
                      strokeWidth={isSel ? 0.75 : 0.45}
                    />
                    <text
                      x={t.x}
                      y={t.y + 0.65}
                      textAnchor="middle"
                      fill={colors.text}
                      fontSize="1.9"
                      fontWeight="700"
                      fontFamily="Consolas, monospace"
                    >
                      {t.trackId}
                    </text>
                    {tag && (
                      <text
                        x={t.x}
                        y={t.y - 2.6}
                        textAnchor="middle"
                        fill="#f4f1ea"
                        fontSize="1.8"
                        fontFamily="Consolas, monospace"
                      >
                        {tag}
                      </text>
                    )}
                  </g>
                );
              })}

              {activeBall && (
                <g
                  style={{ cursor: tool === 'select' ? 'grab' : 'pointer' }}
                  onPointerDown={e => {
                    if (tool !== 'select') return;
                    e.stopPropagation();
                    setPlaying(false);
                    ensureManualSnapshot();
                    dragRef.current = { type: 'ball' };
                    capturePointerSafe(e.pointerId);
                  }}
                >
                  <circle cx={activeBall.x} cy={activeBall.y} r="1.8" fill="none" stroke="#d7bc8b" strokeWidth="0.5" />
                  <circle cx={activeBall.x} cy={activeBall.y} r="1.0" fill="#f4f1ea" />
                </g>
              )}
            </svg>

            <div className="video-controls" style={{ marginTop: 10, border: '1px solid var(--line)', borderRadius: 4 }}>
              <button
                type="button"
                aria-label={playing ? 'Tạm dừng sa bàn' : 'Phát sa bàn'}
                disabled={!overlayFrames?.frames.length}
                onClick={() => {
                  if (playing) {
                    setPlaying(false);
                    onSeekTime?.(boardTime);
                  } else {
                    setPlaying(true);
                  }
                }}
              >
                {playing ? 'Ⅱ' : '▷'}
              </button>
              <span className="mono">{formatClock(boardTime)}</span>
              <input
                type="range"
                min={0}
                max={maxDuration > 0 ? maxDuration : 30}
                step={0.04}
                value={Math.min(boardTime, maxDuration > 0 ? maxDuration : 30)}
                aria-label="Thanh thời gian sa bàn"
                disabled={!overlayFrames?.frames.length}
                onChange={e => {
                  const t = Number(e.target.value);
                  setBoardTime(t);
                  onSeekTime?.(t);
                }}
              />
              <span className="mono">{formatClock(maxDuration)}</span>
            </div>
            <p
              className="small muted"
              style={{
                marginTop: 6,
                minHeight: 20,
                lineHeight: '20px',
                whiteSpace: 'nowrap',
                overflow: 'hidden',
                textOverflow: 'ellipsis',
              }}
            >
              {isManualEdited
                ? 'Chế độ mô phỏng HLV · Kéo thả tự do hoặc bấm Khôi phục tọa độ Video'
                : observedState.fallbackTime !== null
                ? `Hiển thị khung hình hợp lệ gần nhất · ${observedState.fallbackTime.toFixed(1)}s`
                : observedState.fromVideo
                ? `Đồng bộ tọa độ PnLCalib trực tiếp · ${boardTime.toFixed(1)}s`
                : 'Vị trí trung bình từ match_report.json'}
            </p>
          </div>

          {/* Right Inspector Panel */}
          <div className="flex flex-col gap-3 min-w-0">
            <div className="panel">
              <div className="panel-head">
                <h3>Đội đang chọn</h3>
              </div>
              <div className="panel-body">
                <div className="toolbar">
                  <button
                    type="button"
                    className={activeTeam === 0 ? 'primary' : ''}
                    onClick={() => setActiveTeam(0)}
                  >
                    Đội 0 (Vàng)
                  </button>
                  <button
                    type="button"
                    className={activeTeam === 1 ? 'primary' : ''}
                    onClick={() => setActiveTeam(1)}
                  >
                    Đội 1 (Xanh)
                  </button>
                </div>
              </div>
            </div>

            <div className="panel">
              <div className="panel-head">
                <h3>Đối tượng đang chọn</h3>
              </div>
              <div className="panel-body">
                {selectedToken ? (
                  <>
                    <div className="diag-row">
                      Mã cầu thủ <b className="gold">#{selectedToken.trackId}</b>
                    </div>
                    <div className="diag-row">
                      Vị trí sa bàn <b>({selectedToken.x.toFixed(1)}, {selectedToken.y.toFixed(1)}) m</b>
                    </div>
                    {selectedReportPlayer && (
                      <>
                        <div className="diag-row">
                          Quãng đường <b>{fmt(selectedReportPlayer.analytics.total_distance_m)} m</b>
                        </div>
                        <div className="diag-row">
                          Tốc độ tối đa <b>{fmt(selectedReportPlayer.analytics.max_speed_mps, 2)} m/s</b>
                        </div>
                        <div className="diag-row">
                          Bứt tốc <b>{selectedReportPlayer.analytics.sprint_count}</b>
                        </div>
                      </>
                    )}
                    <label className="small muted block" style={{ marginTop: 8 }}>
                      Nhãn vai trò ngắn (VD: CB, CM, ST)
                      <input
                        className="input"
                        style={{ width: '100%', marginTop: 4, padding: '6px 8px' }}
                        maxLength={8}
                        value={customTags[selectedToken.id] ?? ''}
                        placeholder="CB / CM / ST"
                        onChange={e =>
                          setCustomTags(prev => ({ ...prev, [selectedToken.id]: e.target.value }))
                        }
                      />
                    </label>
                    {selectedToken.manual && (
                      <button
                        type="button"
                        style={{ marginTop: 8, width: '100%' }}
                        onClick={() => {
                          setManualTokens(prev => (prev ?? []).filter(t => t.id !== selectedToken.id));
                          onSelectPlayer(null);
                        }}
                      >
                        Xóa cầu thủ thủ công
                      </button>
                    )}
                  </>
                ) : selectedDrawing ? (
                  <>
                    <div className="diag-row">
                      Nét vẽ <b>{selectedDrawing.kind.toUpperCase()}</b>
                    </div>
                    <button
                      type="button"
                      style={{ marginTop: 8, width: '100%' }}
                      onClick={() => {
                        setDrawings(prev => prev.filter(d => d.id !== selectedDrawing.id));
                        setSelectedDrawingId(null);
                      }}
                    >
                      Xóa nét vẽ này
                    </button>
                  </>
                ) : (
                  <p className="small muted">
                    Bấm vào một cầu thủ hoặc nét vẽ trên sa bàn để xem thông số thật và gắn nhãn chiến thuật.
                  </p>
                )}
              </div>
            </div>

            <div className="panel">
              <div className="panel-head">
                <h3>Sự kiện trong trận ({report.events.length})</h3>
              </div>
              <div className="panel-body">
                {report.events.length === 0 ? (
                  <p className="small muted">Không có sự kiện ứng viên trong đoạn video này.</p>
                ) : (
                  <div className="timeline" style={{ maxHeight: 230 }}>
                    {report.events.map((ev, i) => (
                      <button
                        key={i}
                        type="button"
                        className="timeline-item"
                        style={{ padding: '8px 10px', margin: '5px 0' }}
                        onClick={() => {
                          setBoardTime(ev.start_time_s);
                          onSeekTime?.(ev.start_time_s);
                        }}
                      >
                        <div className="split small">
                          <span className={ev.event_type === 'PASS' ? 'gold' : 'red'}>
                            {ev.event_type === 'PASS' ? 'CHUYỀN' : 'MẤT BÓNG'}
                          </span>
                          <span className="mono">{formatClock(ev.start_time_s)}</span>
                        </div>
                        <div className="small muted">
                          #{ev.from_track_id} → #{ev.to_track_id} · {fmt(ev.distance_m, 1)} m
                        </div>
                      </button>
                    ))}
                  </div>
                )}
              </div>
            </div>
          </div>
        </div>
      </div>
    </section>
  );
}
