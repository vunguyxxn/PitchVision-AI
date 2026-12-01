import { useMemo, useState } from 'react';
import type { MatchReport, OverlayFramesResponse, PlayerEntry } from '../types/matchReport';
import { findNearestOverlayFrameIndex, sampleInterpolatedOverlayFrame } from '../utils/overlayLookup';
import { fmt } from './OverviewCards';

export type PitchMode = 'radar2d' | 'player' | 'team0' | 'team1';

function aggregateTeamHeatmap(players: Record<string, PlayerEntry>, teamId: number): number[][] | null {
  const rows = 8;
  const cols = 12;
  const sum = Array.from({ length: rows }, () => Array<number>(cols).fill(0));
  let totalWeight = 0;

  for (const p of Object.values(players)) {
    const grid = p.analytics.heatmap_grid;
    const w = p.analytics.valid_samples;
    if (!grid || w <= 0) continue;
    const primaryTeam = p.team_ids_seen.length > 0 ? p.team_ids_seen[0] : null;
    if (primaryTeam !== teamId && !p.team_ids_seen.includes(teamId)) continue;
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

function radarDotColor(teamCode: number): string {
  if (teamCode === 0) return '#d7bc8b';
  if (teamCode === 1) return '#9dbed6';
  if (teamCode === 2 || teamCode === 3) return '#f4f1ea';
  return '#9a9b9d';
}

export function FifaPitchSvg({
  report: r,
  player,
  selectedEvent,
  onEvent,
  overlayFrames = null,
  currentTime = 0,
  defaultMode = 'player',
  onSelectPlayer,
}: {
  report: MatchReport;
  player?: PlayerEntry;
  selectedEvent: number | null;
  onEvent: (n: number) => void;
  overlayFrames?: OverlayFramesResponse | null;
  currentTime?: number;
  defaultMode?: PitchMode;
  onSelectPlayer?: (trackId: string) => void;
}) {
  const [heat, setHeat] = useState(true);
  const [mode, setMode] = useState<PitchMode>(defaultMode);
  const [lines, setLines] = useState(false);
  const [arrows, setArrows] = useState(true);

  const { length: L, width: W } = r.pitch_dimensions_m;
  const team0Grid = useMemo(() => aggregateTeamHeatmap(r.players, 0), [r.players]);
  const team1Grid = useMemo(() => aggregateTeamHeatmap(r.players, 1), [r.players]);

  const activeGrid =
    mode === 'team0' ? team0Grid : mode === 'team1' ? team1Grid : mode === 'player' ? player?.analytics.heatmap_grid ?? null : null;
  const heatColor = mode === 'team1' ? '#9dbed6' : '#d7bc8b';
  const max = activeGrid ? Math.max(...activeGrid.flat()) : 0;
  const teamLineColors = ['#d7bc8b', '#9dbed6'];

  const radarIdx = useMemo(() => {
    if (mode !== 'radar2d' || !overlayFrames?.frames.length) return -1;
    return findNearestOverlayFrameIndex(overlayFrames.frames, currentTime);
  }, [mode, overlayFrames, currentTime]);

  const radarFrame = useMemo(() => {
    if (mode !== 'radar2d' || !overlayFrames?.frames.length) return null;
    return sampleInterpolatedOverlayFrame(overlayFrames.frames, currentTime);
  }, [mode, overlayFrames, currentTime]);
  const ballTrail = useMemo(() => {
    if (mode !== 'radar2d' || radarIdx < 0 || !overlayFrames) return [];
    const start = Math.max(0, radarIdx - 10);
    const pts: [number, number][] = [];
    for (let i = start; i <= radarIdx; i += 1) {
      const b = overlayFrames.frames[i]?.b;
      if (b && b[2] !== null && b[3] !== null && b[2] >= 0 && b[2] <= L && b[3] >= 0 && b[3] <= W) {
        pts.push([b[2], b[3]]);
      }
    }
    return pts;
  }, [mode, radarIdx, overlayFrames, L, W]);

  const footerLabel =
    mode === 'radar2d'
      ? radarFrame
        ? `Radar 2D trực tiếp · t = ${radarFrame.t.toFixed(2)}s · ${radarFrame.p.filter(p => p[4] !== null && p[5] !== null).length} vị trí`
        : 'Radar 2D trực tiếp cần dữ liệu khung hình từ API'
      : mode === 'team0'
      ? team0Grid
        ? 'Đội 0 · phân bố mật độ theo trọng số mẫu'
        : 'Không có mẫu bản đồ nhiệt cho Đội 0'
      : mode === 'team1'
      ? team1Grid
        ? 'Đội 1 · phân bố mật độ theo trọng số mẫu'
        : 'Không có mẫu bản đồ nhiệt cho Đội 1'
      : player
      ? `Mã #${player.track_id} · phân bố mật độ mẫu`
      : 'Chọn một cầu thủ hoặc chuyển sang Bản đồ nhiệt Đội 0 / Đội 1';

  return (
    <section className="panel pitch-card">
      <div className="panel-head">
        <div>
          <div className="eyebrow">Không gian sân đấu</div>
          <h3>Bản đồ chiến thuật quan sát</h3>
        </div>
        <span className="pill">
          {L} × {W} m
        </span>
      </div>

      <div className="tabs" role="group" aria-label="Chế độ bản đồ sân">
        {(
          [
            ['radar2d', 'Radar 2D'],
            ['team0', 'Nhiệt Đội 0'],
            ['team1', 'Nhiệt Đội 1'],
            ['player', 'Nhiệt Cầu thủ'],
          ] as const
        ).map(([tabMode, label]) => (
          <button
            key={tabMode}
            type="button"
            className={mode === tabMode ? 'active' : ''}
            onClick={() => {
              setMode(tabMode);
              if (tabMode !== 'radar2d') setHeat(true);
            }}
          >
            {label}
          </button>
        ))}
      </div>

      <div className="panel-body">
        <div className="toolbar" style={{ marginBottom: 12 }} aria-label="Lớp hiển thị sân">
          {(
            [
              ['Bản đồ nhiệt', heat, setHeat],
              ['Đường tuyến đội', lines, setLines],
              ['Mũi tên sự kiện', arrows, setArrows],
            ] as const
          ).map(([label, active, set]) => (
            <label key={label} className="small muted flex items-center gap-2 cursor-pointer">
              <input type="checkbox" checked={active} onChange={e => set(e.target.checked)} style={{ accentColor: 'var(--gold)' }} />
              {label}
            </label>
          ))}
        </div>

        <svg
          className="pitch-svg"
          viewBox={`-5 -5 ${L + 10} ${W + 10}`}
          role="img"
          aria-label="Sân FIFA 2D với các lớp phân tích chiến thuật"
        >
          <defs>
            <pattern id="stripes" width={L / 10} height={W} patternUnits="userSpaceOnUse">
              <rect width={L / 20} height={W} fill="#c0d1b5" opacity=".03" />
            </pattern>
            {['pass', 'turnover'].map((id, i) => (
              <marker
                key={id}
                id={id}
                viewBox="0 0 10 10"
                refX="8"
                refY="5"
                markerWidth="4"
                markerHeight="4"
                orient="auto-start-reverse"
              >
                <path d="M0 0 L10 5 L0 10 Z" fill={i ? '#d99a9a' : '#d7bc8b'} />
              </marker>
            ))}
          </defs>
          <rect x="-5" y="-5" width={L + 10} height={W + 10} fill="#141e18" rx="2" />
          <rect width={L} height={W} fill="url(#stripes)" />

          {mode !== 'radar2d' &&
            heat &&
            activeGrid &&
            activeGrid.map((row, y) =>
              row.map(
                (n, x) =>
                  n > 0 && (
                    <rect
                      key={`${x}-${y}`}
                      x={(x * L) / 12}
                      y={(y * W) / 8}
                      width={L / 12}
                      height={W / 8}
                      fill={heatColor}
                      opacity={max ? 0.14 + (0.62 * n) / max : 0}
                    >
                      <title>
                        {mode === 'player' ? `Mã #${player?.track_id}` : mode === 'team0' ? 'Đội 0' : 'Đội 1'} · mật độ {fmt(n * 100, 2)}%
                      </title>
                    </rect>
                  ),
              ),
            )}

          <g fill="none" stroke="#a6b5a4" strokeWidth=".28" opacity=".75">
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

          {lines &&
            Object.entries(r.tactical_spatial.team_lines).map(
              ([team, l]) =>
                l.valid_frames > 0 &&
                (['median_defensive_line_x_m', 'median_midfield_x_m', 'median_attacking_line_x_m'] as const).map(
                  (key, i) =>
                    l[key] != null && (
                      <line
                        key={team + key}
                        x1={l[key]!}
                        x2={l[key]!}
                        y1="0"
                        y2={W}
                        stroke={teamLineColors[Number(team)] || '#aaa'}
                        strokeWidth=".55"
                        strokeDasharray={i === 1 ? '1 1' : '2 1'}
                      >
                        <title>
                          Đội {team} · {key}: {fmt(l[key])}m · trục tham chiếu
                        </title>
                      </line>
                    ),
                ),
            )}

          {arrows &&
            r.events.map((e, i) => {
              const a = e.release_position_m;
              const b = e.reception_position_m;
              if (!a || !b) return null;
              const selected = selectedEvent === i;
              return (
                <g
                  key={i}
                  role="button"
                  tabIndex={0}
                  aria-label={`Chọn sự kiện ${e.event_type} tại ${e.start_time_s}s`}
                  onClick={() => onEvent(i)}
                  onKeyDown={ev => {
                    if (ev.key === 'Enter' || ev.key === ' ') {
                      ev.preventDefault();
                      onEvent(i);
                    }
                  }}
                  className="event-arrow"
                  opacity={selectedEvent == null || selected ? 1 : 0.16}
                >
                  <title>
                    {e.event_type === 'PASS' ? 'Chuyền bóng' : 'Mất bóng'} · {e.start_time_s} → {e.end_time_s}s · {fmt(e.distance_m, 2)}m
                  </title>
                  <line x1={a[0]} y1={a[1]} x2={b[0]} y2={b[1]} stroke="transparent" strokeWidth="4" />
                  <line
                    x1={a[0]}
                    y1={a[1]}
                    x2={b[0]}
                    y2={b[1]}
                    stroke={e.event_type === 'PASS' ? '#d7bc8b' : '#d99a9a'}
                    strokeWidth={selected ? 1 : 0.45}
                    markerEnd={`url(#${e.event_type === 'PASS' ? 'pass' : 'turnover'})`}
                  />
                  <circle
                    cx={a[0]}
                    cy={a[1]}
                    r={selected ? 1 : 0.6}
                    fill={e.event_type === 'PASS' ? '#d7bc8b' : '#d99a9a'}
                  />
                </g>
              );
            })}

          {mode === 'radar2d' && ballTrail.length > 1 && (
            <polyline
              fill="none"
              stroke="#d7bc8b"
              strokeWidth="0.45"
              strokeDasharray="1 0.8"
              opacity="0.7"
              points={ballTrail.map(([x, y]) => `${x},${y}`).join(' ')}
            />
          )}

          {mode === 'radar2d' &&
            radarFrame &&
            radarFrame.p.map(([tid, teamCode, , , px, py]) => {
              if (px === null || py === null || px < 0 || px > L || py < 0 || py > W) return null;
              const isSelected = player?.track_id === tid;
              const color = radarDotColor(teamCode);
              return (
                <g
                  key={tid}
                  role="button"
                  tabIndex={0}
                  aria-label={`Chọn cầu thủ #${tid}`}
                  onClick={() => onSelectPlayer?.(String(tid))}
                  onKeyDown={ev => {
                    if (ev.key === 'Enter' || ev.key === ' ') {
                      ev.preventDefault();
                      onSelectPlayer?.(String(tid));
                    }
                  }}
                  style={{ cursor: 'pointer' }}
                >
                  <title>
                    #{tid} · ({px.toFixed(1)}, {py.toFixed(1)} m)
                  </title>
                  <circle
                    cx={px}
                    cy={py}
                    r={isSelected ? 2.5 : 1.75}
                    fill={color}
                    stroke={isSelected ? '#f4f1ea' : '#090a0c'}
                    strokeWidth={isSelected ? 0.7 : 0.4}
                  />
                  <text
                    x={px}
                    y={py - 2.3}
                    textAnchor="middle"
                    fill={isSelected ? '#d7bc8b' : '#f4f1ea'}
                    fontSize="2.2"
                    fontFamily="Consolas, monospace"
                  >
                    #{tid}
                  </text>
                </g>
              );
            })}

          {mode === 'radar2d' &&
            radarFrame?.b &&
            radarFrame.b[2] !== null &&
            radarFrame.b[3] !== null &&
            radarFrame.b[2] >= 0 &&
            radarFrame.b[2] <= L &&
            radarFrame.b[3] >= 0 &&
            radarFrame.b[3] <= W && (
              <g>
                <circle cx={radarFrame.b[2]} cy={radarFrame.b[3]} r="1.9" fill="none" stroke="#d7bc8b" strokeWidth="0.5" />
                <circle cx={radarFrame.b[2]} cy={radarFrame.b[3]} r="1.05" fill="#f4f1ea" />
              </g>
            )}

          <text x={L} y={W + 3} textAnchor="end" fill="#9a9b9d" fontSize="1.7">
            TRỤC +X THAM CHIẾU →
          </text>
        </svg>

        <div className="pitch-footer">
          <span>{footerLabel}</span>
          {mode === 'radar2d' ? (
            <span className="legend">
              <span><i className="dot" style={{ background: 'var(--gold)' }} />Đội 0</span>
              <span><i className="dot" style={{ background: 'var(--blue)' }} />Đội 1</span>
              <span><i className="dot" style={{ background: '#f4f1ea' }} />Bóng/TM</span>
            </span>
          ) : (
            <span className="legend">
              Thấp <i /> Cao
            </span>
          )}
        </div>
        <div className="data-note">
          {mode === 'radar2d'
            ? 'Radar 2D đồng bộ trực tiếp theo từng khung hình từ frames.jsonl; chỉ hiển thị vị trí khi tọa độ hợp lệ.'
            : 'Các đường tuyến là trung vị theo trục +X trong cửa sổ quan sát, không phải sơ đồ chiến thuật cố định.'}{' '}
          {L !== 105 || W !== 68 ? 'Kích thước báo cáo đã ghi đè chuẩn FIFA 105 × 68 m.' : ''}
        </div>
      </div>
    </section>
  );
}
