import { useCallback, useEffect, useRef, useState } from 'react';
import {
  API_BASE,
  deleteJob,
  getHealth,
  getJobOverlayFrames,
  getJobReport,
  getJobTimeline,
  listJobs,
  parseMatchReport,
} from './api/client';
import type { AnalysisJobSummary, JobTimeline, MatchReport, OverlayFramesResponse } from './types/matchReport';
import { LandingPage, type WorkspaceView } from './components/LandingPage';
import { Sidebar } from './components/Sidebar';
import { Toast } from './components/Toast';
import { OverviewCards, fmt } from './components/OverviewCards';
import { StudioVideoPlayer } from './components/StudioVideoPlayer';
import { EvidenceTimeline } from './components/EvidenceTimeline';
import { FifaPitchSvg } from './components/FifaPitchSvg';
import { TeamComparisonPanel } from './components/TeamComparisonPanel';
import { PlayerTable } from './components/PlayerTable';
import { EventTimeline } from './components/EventTimeline';
import { AnalystPanel } from './components/AnalystPanel';
import { UploadPanel } from './components/UploadPanel';
import { TacticsBoard } from './components/TacticsBoard';

const VALID_VIEWS: WorkspaceView[] = [
  'overview',
  'library',
  'studio',
  'tactical',
  'players',
  'reports',
  'diagnostics',
];

const VIEW_LABELS: Record<WorkspaceView, string> = {
  overview: 'TỔNG QUAN',
  library: 'THƯ VIỆN TRẬN ĐẤU',
  studio: 'STUDIO TRẬN ĐẤU',
  tactical: 'PHÂN TÍCH CHIẾN THUẬT',
  players: 'THÔNG SỐ CẦU THỦ',
  reports: 'BÁO CÁO & TRỢ LÝ AI',
  diagnostics: 'CHẨN ĐOÁN HỆ THỐNG',
};

function viewFromHash(): WorkspaceView | null {
  const hash = window.location.hash.replace('#', '').toLowerCase();
  return (VALID_VIEWS as string[]).includes(hash) ? (hash as WorkspaceView) : null;
}

function getJobLabel(job: AnalysisJobSummary): string {
  const norm = (job.video_path || '').replace(/\\/g, '/');
  const match = norm.match(/\/([^/]+)\/video\.mp4$/i);
  if (match) return match[1];
  const file = norm.split('/').pop() || '';
  const stripped = file.replace(/^[0-9a-f-]{36}_/i, '').replace(/\.mp4$/i, '');
  return stripped || job.job_id.slice(0, 8);
}

export default function App() {
  const initialView = viewFromHash();
  const [mode, setMode] = useState<'landing' | 'workspace'>(initialView ? 'workspace' : 'landing');
  const [activeView, setActiveView] = useState<WorkspaceView>(initialView ?? 'studio');
  const [report, setReport] = useState<MatchReport | null>(null);
  const [source, setSource] = useState('');
  const [jobId, setJobId] = useState<string | null>(null);
  const [jobs, setJobs] = useState<AnalysisJobSummary[]>([]);
  const [timeline, setTimeline] = useState<JobTimeline | null>(null);
  const [overlayFrames, setOverlayFrames] = useState<OverlayFramesResponse | null>(null);
  const [localVideoUrl, setLocalVideoUrl] = useState<string | null>(null);
  const [localVideoName, setLocalVideoName] = useState<string | null>(null);
  const [apiOnline, setApiOnline] = useState(false);
  const [healthStatus, setHealthStatus] = useState<string>('Đang kiểm tra…');
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const [toast, setToast] = useState<string | null>(null);
  const [player, setPlayer] = useState<string | null>(null);
  const [event, setEvent] = useState<number | null>(null);
  const [videoTime, setVideoTime] = useState(0);
  const [videoDuration, setVideoDuration] = useState(30);
  const [seekRequest, setSeekRequest] = useState<{ time: number; seq: number } | null>(null);
  const requestId = useRef(0);
  const toastTimer = useRef<number | null>(null);

  const notify = useCallback((msg: string) => {
    setToast(msg);
    if (toastTimer.current) window.clearTimeout(toastTimer.current);
    toastTimer.current = window.setTimeout(() => setToast(null), 3600);
  }, []);

  const installReport = useCallback((next: MatchReport, label: string, id: string | null) => {
    setReport(next);
    setSource(label);
    setJobId(id);
    setPlayer(null);
    setEvent(null);
    setError('');
  }, []);

  const loadJob = useCallback(
    async (id: string, labelOverride?: string, targetView?: WorkspaceView) => {
      if (!id) return;
      const token = ++requestId.current;
      setBusy(true);
      setError('');
      try {
        const next = await getJobReport(id);
        if (token !== requestId.current) return;
        installReport(next, labelOverride || `Trận ${id}`, id);
        setTimeline(null);
        setOverlayFrames(null);
        void getJobTimeline(id)
          .then(tl => {
            if (token === requestId.current) setTimeline(tl);
          })
          .catch(() => {
            if (token === requestId.current) setTimeline(null);
          });
        void getJobOverlayFrames(id)
          .then(ov => {
            if (token === requestId.current) setOverlayFrames(ov);
          })
          .catch(() => {
            if (token === requestId.current) setOverlayFrames(null);
          });
        if (targetView) setActiveView(targetView);
        notify(`Đã mở trận: ${labelOverride || id.slice(0, 8)}`);
      } catch (e) {
        if (token === requestId.current) setError((e as Error).message);
      } finally {
        if (token === requestId.current) setBusy(false);
      }
    },
    [installReport, notify],
  );

  const refreshJobs = useCallback(
    async (silent = false, autoLoadFirst = false) => {
      if (!silent) {
        setBusy(true);
        setError('');
      }
      try {
        const list = await listJobs();
        setJobs(list);
        setApiOnline(true);
        setHealthStatus('Hoạt động (ok)');
        if (autoLoadFirst && !report) {
          const preferred =
            list.find(j => j.status === 'COMPLETED' && getJobLabel(j) === 'SNGS-060') ||
            list.find(j => j.status === 'COMPLETED');
          if (preferred) {
            void loadJob(preferred.job_id, getJobLabel(preferred));
          }
        }
      } catch (e) {
        setApiOnline(false);
        setHealthStatus('Ngoại tuyến');
        if (!silent) setError((e as Error).message);
      } finally {
        if (!silent) setBusy(false);
      }
    },
    [loadJob, report],
  );

  useEffect(() => {
    void refreshJobs(true, true);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  async function loadLocalReport(file?: File) {
    if (!file) return;
    const token = ++requestId.current;
    setBusy(true);
    setError('');
    try {
      if (file.size > 50 * 1024 * 1024) throw new Error('Tệp báo cáo vượt quá giới hạn 50 MB.');
      const next = parseMatchReport(JSON.parse(await file.text()));
      if (token === requestId.current) {
        setTimeline(null);
        setOverlayFrames(null);
        installReport(next, file.name, null);
        notify(`Đã nạp báo cáo cục bộ: ${file.name}`);
      }
    } catch (e) {
      if (token === requestId.current) setError((e as Error).message);
    } finally {
      if (token === requestId.current) setBusy(false);
    }
  }

  function loadLocalVideo(file?: File) {
    if (!file) return;
    if (localVideoUrl) URL.revokeObjectURL(localVideoUrl);
    const url = URL.createObjectURL(file);
    setLocalVideoUrl(url);
    setLocalVideoName(file.name);
    setJobId(null);
    setTimeline(null);
    setOverlayFrames(null);
    setActiveView('studio');
    notify(`Đã nạp video cục bộ: ${file.name}`);
  }

  function handleExportJson() {
    if (!report) return;
    const blob = new Blob([JSON.stringify(report, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    const safeName = (source || 'match_report').replace(/[^a-zA-Z0-9_-]+/g, '_');
    a.download = `${safeName}_match_report.json`;
    a.click();
    window.setTimeout(() => URL.revokeObjectURL(url), 1000);
    notify(`Đã xuất tệp ${a.download}`);
  }

  async function recheckHealth() {
    try {
      const res = await getHealth();
      setApiOnline(res.status === 'ok');
      setHealthStatus(res.status === 'ok' ? 'Hoạt động (ok)' : res.status);
      notify(`Trạng thái Backend: ${res.status}`);
    } catch (e) {
      setApiOnline(false);
      setHealthStatus('Ngoại tuyến');
      setError((e as Error).message);
    }
  }

  async function handleDeleteJob(id: string, label: string) {
    setBusy(true);
    setError('');
    try {
      await deleteJob(id);
      setJobs(prev => prev.filter(j => j.job_id !== id));
      if (jobId === id) {
        setJobId(null);
        setReport(null);
        setSource('');
        setTimeline(null);
        setOverlayFrames(null);
      }
      notify(`Đã xóa trận: ${label}`);
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(false);
    }
  }

  const handleSeek = useCallback((time: number) => {
    setSeekRequest(prev => ({ time, seq: (prev?.seq ?? 0) + 1 }));
  }, []);

  const handleTimeUpdate = useCallback((t: number, d: number) => {
    setVideoTime(t);
    if (d > 0) setVideoDuration(d);
  }, []);

  if (mode === 'landing') {
    return (
      <>
        <LandingPage
          apiOnline={apiOnline}
          jobCount={jobs.length}
          onEnterWorkspace={view => {
            setActiveView(view);
            setMode('workspace');
            window.scrollTo(0, 0);
          }}
        />
        <Toast message={toast} />
      </>
    );
  }

  const completedJobs = jobs.filter(j => j.status === 'COMPLETED');
  const selectedPlayerEntry = player ? report?.players[player] : undefined;
  const calibrationEntries = report ? Object.entries(report.summary_meta.calibration_status_counts) : [];
  const totalFrames = report?.summary_meta.frame_count ?? 0;
  const calValidFrames = calibrationEntries
    .filter(([k]) => k.toUpperCase().startsWith('OK') || k.toUpperCase().startsWith('EST'))
    .reduce((acc, [, v]) => acc + v, 0);
  const calValidPct = totalFrames > 0 ? ((calValidFrames / totalFrames) * 100).toFixed(2) : '—';

  return (
    <div className="app">
      <Sidebar
        activeView={activeView}
        onSelectView={v => {
          setActiveView(v);
          window.scrollTo(0, 0);
        }}
        onBackHome={() => {
          setMode('landing');
          window.scrollTo(0, 0);
        }}
        apiOnline={apiOnline}
      />

      <main className="workspace">
        <div className="appbar">
          <div className="crumb">
            KHÔNG GIAN &nbsp;/&nbsp; <span>{VIEW_LABELS[activeView]}</span>
            {source ? ` · ${source}` : ''}
          </div>
          <div className="toolbar">
            <span className="pill">
              <span className={`status-dot ${apiOnline ? '' : 'offline'}`} />
              {jobId ? 'DỮ LIỆU API' : apiOnline ? 'ĐÃ KẾT NỐI API' : 'CHẾ ĐỘ CỤC BỘ'}
            </span>
            <select
              aria-label="Chọn trận từ API"
              disabled={busy || !completedJobs.length}
              value={jobId ?? ''}
              onChange={e => {
                const chosen = completedJobs.find(j => j.job_id === e.target.value);
                void loadJob(e.target.value, chosen ? getJobLabel(chosen) : undefined);
              }}
            >
              <option value="" disabled>
                Chọn trận đấu
              </option>
              {completedJobs.map(j => (
                <option key={j.job_id} value={j.job_id}>
                  {getJobLabel(j)}
                </option>
              ))}
            </select>
            <button type="button" onClick={() => setActiveView('library')}>
              ＋ Nhập dữ liệu
            </button>
          </div>
        </div>

        <div aria-live="polite">{error && <p role="alert" className="error">{error}</p>}</div>

        {activeView === 'overview' && (
          <section className="view" id="view-overview">
            <div className="page-head">
              <div>
                <div className="eyebrow">Không gian / Tổng quan</div>
                <h1>Tổng quan phân tích</h1>
                <p>Chỉ số trận đấu quan sát được, chuyển nhanh trận đấu và xuất JSON.</p>
              </div>
              <div className="toolbar">
                <button type="button" onClick={() => setActiveView('library')}>
                  Tải lên .mp4 mới
                </button>
                <button type="button" className="primary" onClick={() => setActiveView('studio')}>
                  Mở Studio Trận đấu ↗
                </button>
                <button type="button" disabled={!report} onClick={handleExportJson}>
                  Xuất JSON ↓
                </button>
              </div>
            </div>

            {report ? (
              <>
                <OverviewCards report={report} />
                <div className="view-grid">
                  <div className="panel">
                    <div className="panel-head">
                      <h3>Phiên phân tích hiện tại</h3>
                      <span className="pill">{source || 'Đã nạp'}</span>
                    </div>
                    <div className="panel-body">
                      <div className="diag-row">
                        Kích thước sân <b>{report.pitch_dimensions_m.length} × {report.pitch_dimensions_m.width} m</b>
                      </div>
                      <div className="diag-row">
                        Số khung hình quan sát <b>{report.summary_meta.frame_count}</b>
                      </div>
                      <div className="diag-row">
                        Tỷ lệ hiệu chỉnh hợp lệ <b>{calValidPct}%</b>
                      </div>
                      <div className="diag-row">
                        Số đối tượng theo dõi <b>{Object.keys(report.players).length}</b>
                      </div>
                      <div className="diag-row">
                        Số sự kiện ứng viên <b>{report.events.length}</b>
                      </div>
                    </div>
                  </div>
                  <div className="panel">
                    <div className="panel-head">
                      <h3>Các trận PnLCalib đã phân tích ({completedJobs.length})</h3>
                    </div>
                    <div className="panel-body">
                      {completedJobs.length === 0 ? (
                        <p className="muted small">API đang ngoại tuyến hoặc chưa có trận nào hoàn tất. Vào Thư viện Trận đấu để nạp tệp match_report.json cục bộ.</p>
                      ) : (
                        <div className="toolbar">
                          {completedJobs.map(j => {
                            const label = getJobLabel(j);
                            return (
                              <button
                                key={j.job_id}
                                type="button"
                                className={jobId === j.job_id ? 'primary' : ''}
                                disabled={busy}
                                onClick={() => void loadJob(j.job_id, label, 'studio')}
                              >
                                {label}
                              </button>
                            );
                          })}
                        </div>
                      )}
                    </div>
                  </div>
                </div>
              </>
            ) : (
              <div className="empty">
                <b>Chưa có dữ liệu trận đấu</b>
                Chọn một trận đã phân tích trong Thư viện Trận đấu hoặc nạp tệp <code>match_report.json</code> cục bộ.
              </div>
            )}
          </section>
        )}

        {activeView === 'library' && (
          <section className="view" id="view-library">
            <div className="page-head">
              <div>
                <div className="eyebrow">Không gian / Nhập dữ liệu</div>
                <h1>Thư viện Trận đấu</h1>
                <p>Tải lên video .mp4 (~30s) cho pipeline FastAPI hoặc mở dữ liệu cục bộ ngay trên trình duyệt.</p>
              </div>
              <button type="button" onClick={() => setActiveView('studio')}>
                Mở Studio ↗
              </button>
            </div>

            <div className="panel" style={{ marginBottom: 14 }}>
              <div className="panel-head">
                <h3>Tải lên Pipeline AI Tự động (FastAPI GPU)</h3>
                <span className="pill">PnLCalib · Stride 2 · FP16</span>
              </div>
              <div className="panel-body">
                <UploadPanel
                  disabled={busy}
                  onNotify={notify}
                  onJobCompleted={j => {
                    void loadJob(j.job_id, getJobLabel(j), 'studio');
                  }}
                  onJobsRefresh={() => {
                    void refreshJobs(true);
                  }}
                />
              </div>
            </div>

            <div className="view-grid" style={{ marginBottom: 14 }}>
              <div className="panel">
                <div className="panel-head">
                  <h3>Báo cáo JSON cục bộ</h3>
                </div>
                <div className="panel-body">
                  <label className="upload">
                    <b style={{ color: 'var(--gold)' }}>＋ Nạp tệp match_report.json</b>
                    <span className="small muted">Xử lý hoàn toàn trên trình duyệt · tối đa 50 MB</span>
                    <input
                      type="file"
                      accept=".json,application/json"
                      aria-label="Nạp báo cáo JSON cục bộ"
                      disabled={busy}
                      onChange={e => {
                        void loadLocalReport(e.target.files?.[0]);
                        e.target.value = '';
                      }}
                    />
                  </label>
                </div>
              </div>
              <div className="panel">
                <div className="panel-head">
                  <h3>Phát video .mp4 cục bộ</h3>
                </div>
                <div className="panel-body">
                  <label className="upload">
                    <b style={{ color: 'var(--gold)' }}>＋ Chọn video .mp4 từ máy</b>
                    <span className="small muted">{localVideoName || 'Chỉ phát trên trình duyệt · không tải lên'}</span>
                    <input
                      type="file"
                      accept="video/*"
                      aria-label="Nạp video cục bộ"
                      onChange={e => {
                        loadLocalVideo(e.target.files?.[0]);
                        e.target.value = '';
                      }}
                    />
                  </label>
                </div>
              </div>
            </div>

            <div className="panel">
              <div className="panel-head">
                <h3>Danh sách trận đấu đã phân tích ({completedJobs.length})</h3>
                <button type="button" onClick={() => void refreshJobs(false)} disabled={busy}>
                  Làm mới API
                </button>
              </div>
              <div className="panel-body">
                {completedJobs.length === 0 ? (
                  <p className="muted small">Chưa có trận đấu nào hoàn tất. Hãy tải lên video .mp4 ở trên hoặc nạp báo cáo cục bộ.</p>
                ) : (
                  <table className="table">
                    <thead>
                      <tr>
                        <th>Trận đấu</th>
                        <th>Trạng thái</th>
                        <th>Số khung hình</th>
                        <th>Thao tác</th>
                      </tr>
                    </thead>
                    <tbody>
                      {completedJobs.map(j => {
                        const label = getJobLabel(j);
                        return (
                          <tr key={j.job_id}>
                            <td className="mono gold">{label}</td>
                            <td>Hoàn tất</td>
                            <td className="mono">{j.frames_processed}</td>
                            <td>
                              <div className="toolbar" style={{ justifyContent: 'flex-end' }}>
                                <button
                                  type="button"
                                  className={jobId === j.job_id ? 'primary' : ''}
                                  disabled={busy}
                                  onClick={() => void loadJob(j.job_id, label, 'studio')}
                                >
                                  Mở trong Studio
                                </button>
                                <button
                                  type="button"
                                  disabled={busy}
                                  onClick={() => void handleDeleteJob(j.job_id, label)}
                                >
                                  Xóa
                                </button>
                              </div>
                            </td>
                          </tr>
                        );
                      })}
                    </tbody>
                  </table>
                )}
              </div>
            </div>
          </section>
        )}

        {activeView === 'studio' && (
          <section className="view" id="view-studio">
            <div className="page-head">
              <div>
                <div className="eyebrow">01 / Không gian phân tích</div>
                <h1>Studio Trận đấu</h1>
                <p>
                  {report
                    ? `${source || 'Cửa sổ quan sát'} • Mô hình sân FIFA ${report.pitch_dimensions_m.length} × ${report.pitch_dimensions_m.width} m`
                    : 'Kết nối FastAPI hoặc nạp tệp match_report.json cục bộ để xem dữ liệu thực tế.'}
                </p>
              </div>
              <div className="toolbar">
                <button type="button" disabled={!report} onClick={handleExportJson}>
                  Xuất JSON ↓
                </button>
                <button type="button" className="primary" onClick={() => setActiveView('library')}>
                  Nhập trận đấu
                </button>
              </div>
            </div>

            {report ? (
              <>
                <OverviewCards report={report} />
                <div className="main-grid">
                  <div>
                    <StudioVideoPlayer
                      jobId={jobId}
                      localVideoUrl={localVideoUrl}
                      fallbackDuration={report.summary_meta.end_time_s ?? 30}
                      overlayFrames={overlayFrames}
                      selectedTrackId={selectedPlayerEntry?.track_id ?? null}
                      seekRequest={seekRequest}
                      onTimeUpdate={handleTimeUpdate}
                      onNotify={notify}
                    />
                    <EvidenceTimeline
                      timeline={timeline}
                      currentTime={videoTime}
                      duration={videoDuration}
                      onSeek={handleSeek}
                    />
                  </div>
                  <div className="flex flex-col gap-3">
                    <FifaPitchSvg
                      report={report}
                      player={selectedPlayerEntry}
                      selectedEvent={event}
                      overlayFrames={overlayFrames}
                      currentTime={videoTime}
                      defaultMode="radar2d"
                      onSelectPlayer={setPlayer}
                      onEvent={idx => {
                        setEvent(idx);
                        const ev = report.events[idx];
                        if (ev) handleSeek(ev.start_time_s);
                      }}
                    />
                    <div className="panel">
                      <div className="panel-head">
                        <h3>Chẩn đoán theo dõi</h3>
                        <button type="button" onClick={() => setActiveView('diagnostics')} style={{ fontSize: 11, padding: '4px 8px' }}>
                          Chi tiết ↗
                        </button>
                      </div>
                      <div className="panel-body">
                        <div className="diag-row">
                          Hiệu chỉnh hợp lệ <b>{calValidPct}%</b>
                        </div>
                        <div className="diag-row">
                          Tỷ lệ nhận diện bóng <b>{fmt(report.possession.known_ball_rate_pct)}%</b>
                        </div>
                        <div className="diag-row">
                          Số mã theo dõi <b>{Object.keys(report.players).length}</b>
                        </div>
                        <div className="diag-row">
                          Sự kiện ứng viên <b>{report.events.length}</b>
                        </div>
                      </div>
                    </div>
                    <EventTimeline
                      events={report.events}
                      selected={event}
                      onSelect={setEvent}
                      onSeekTime={handleSeek}
                    />
                  </div>
                </div>
              </>
            ) : (
              <div className="empty">
                <b>Chưa có dữ liệu trận đấu</b>
                Mở Thư viện Trận đấu để chọn trận PnLCalib, tải lên .mp4, hoặc nạp tệp <code>match_report.json</code> cục bộ.
              </div>
            )}
          </section>
        )}

        {activeView === 'tactical' && (
          <section className="view" id="view-tactical">
            <div className="page-head">
              <div>
                <div className="eyebrow">Trí tuệ không gian</div>
                <h1>Phân tích Chiến thuật</h1>
                <p>Bảng chiến thuật tương tác đồng bộ tọa độ thật từ Video, bản đồ nhiệt &amp; so sánh hai đội.</p>
              </div>
              <button type="button" onClick={() => setActiveView('studio')}>
                Quay lại Studio
              </button>
            </div>
            {report ? (
              <div className="flex flex-col gap-4">
                <TacticsBoard
                  report={report}
                  sourceName={source}
                  overlayFrames={overlayFrames}
                  currentTime={videoTime}
                  selectedPlayerId={player}
                  onSelectPlayer={setPlayer}
                  onSeekTime={handleSeek}
                  onNotify={notify}
                />
                <TeamComparisonPanel report={report} />
              </div>
            ) : (
              <div className="empty">Vui lòng nạp báo cáo trận đấu để mở Bảng chiến thuật tương tác.</div>
            )}
          </section>
        )}

        {activeView === 'players' && (
          <section className="view" id="view-players">
            <div className="page-head">
              <div>
                <div className="eyebrow">Dữ liệu vận động</div>
                <h1>Thông số Cầu thủ</h1>
                <p>Bảng thống kê theo mã theo dõi (có thể sắp xếp) và bản đồ nhiệt từng cầu thủ.</p>
              </div>
              <button type="button" onClick={() => setActiveView('studio')}>
                Quay lại Studio
              </button>
            </div>
            {report ? (
              <div className="flex flex-col gap-4">
                {selectedPlayerEntry && (
                  <div className="metrics">
                    <article className="metric">
                      <label>Mã đang chọn</label>
                      <b className="gold">#{selectedPlayerEntry.track_id}</b>
                      <small>{selectedPlayerEntry.role === 'goalkeeper' ? 'Thủ môn' : 'Cầu thủ'}</small>
                    </article>
                    <article className="metric">
                      <label>Tổng quãng đường</label>
                      <b>{fmt(selectedPlayerEntry.analytics.total_distance_m)} m</b>
                      <small>{selectedPlayerEntry.analytics.valid_samples} mẫu hợp lệ</small>
                    </article>
                    <article className="metric">
                      <label>Tốc độ tối đa</label>
                      <b>{fmt(selectedPlayerEntry.analytics.max_speed_mps, 2)} m/s</b>
                      <small>Trung bình {fmt(selectedPlayerEntry.analytics.mean_speed_mps, 2)} m/s</small>
                    </article>
                    <article className="metric">
                      <label>Số pha bứt tốc</label>
                      <b>{selectedPlayerEntry.analytics.sprint_count}</b>
                      <small>{fmt(selectedPlayerEntry.analytics.sprint_distance_m)} m bứt tốc</small>
                    </article>
                  </div>
                )}
                <div className="main-grid">
                  <PlayerTable players={report.players} selected={player} onSelect={setPlayer} />
                  <FifaPitchSvg
                    report={report}
                    player={selectedPlayerEntry}
                    selectedEvent={event}
                    onEvent={setEvent}
                  />
                </div>
              </div>
            ) : (
              <div className="empty">Vui lòng nạp báo cáo trận đấu để xem thông số cầu thủ.</div>
            )}
          </section>
        )}

        {activeView === 'reports' && (
          <section className="view" id="view-reports">
            <div className="page-head">
              <div>
                <div className="eyebrow">Phân tích &amp; Báo cáo</div>
                <h1>Báo cáo &amp; Trợ lý AI</h1>
                <p>Tóm tắt diễn biến trận đấu bằng tiếng Việt dễ hiểu, hỏi đáp trực tiếp cùng Trợ lý AI và xuất dữ liệu.</p>
              </div>
              <button type="button" className="primary" disabled={!report} onClick={handleExportJson}>
                Xuất JSON ↓
              </button>
            </div>
            {report ? (
              <div className="flex flex-col gap-4">
                <AnalystPanel key={source} report={report} jobId={jobId} />
                <div className="panel">
                  <div className="panel-head">
                    <h3>Dữ liệu trận đấu chi tiết</h3>
                    <span className="pill">SCHEMA {report.schema_version}</span>
                  </div>
                  <div className="panel-body">
                    <details>
                      <summary>Xem nội dung gốc match_report.json</summary>
                      <pre>{JSON.stringify(report, null, 2)}</pre>
                    </details>
                  </div>
                </div>
              </div>
            ) : (
              <div className="empty">Vui lòng nạp báo cáo trận đấu để hỏi đáp Trợ lý AI hoặc xuất JSON.</div>
            )}
          </section>
        )}

        {activeView === 'diagnostics' && (
          <section className="view" id="view-diagnostics">
            <div className="page-head">
              <div>
                <div className="eyebrow">Hệ thống / Chất lượng dữ liệu</div>
                <h1>Chẩn đoán Hệ thống</h1>
                <p>Trạng thái kết nối Backend, thống kê hiệu chỉnh sân và giới hạn phạm vi Master §18.</p>
              </div>
              <button type="button" onClick={() => void recheckHealth()}>
                Kiểm tra lại API
              </button>
            </div>
            <div className="view-grid">
              <div className="panel">
                <div className="panel-head">
                  <h3>Kết nối Backend</h3>
                  <span className="pill">{apiOnline ? 'TRỰC TUYẾN' : 'NGOẠI TUYẾN'}</span>
                </div>
                <div className="panel-body">
                  <div className="diag-row">
                    Địa chỉ API <b>{API_BASE}</b>
                  </div>
                  <div className="diag-row">
                    Trạng thái Health <b>{healthStatus}</b>
                  </div>
                  <div className="diag-row">
                    Số trận trên API <b>{jobs.length}</b>
                  </div>
                  <div className="diag-row">
                    Dòng thời gian bằng chứng <b>{timeline ? `${timeline.buckets.length} phân đoạn` : 'Chưa kết nối'}</b>
                  </div>
                </div>
              </div>
              <div className="panel">
                <div className="panel-head">
                  <h3>Chất lượng hiệu chỉnh &amp; dữ liệu</h3>
                </div>
                <div className="panel-body">
                  {report ? (
                    <>
                      <div className="diag-row">
                        Hiệu chỉnh hợp lệ <b>{calValidPct}%</b>
                      </div>
                      {calibrationEntries.map(([k, count]) => (
                        <div className="diag-row" key={k}>
                          Trạng thái: {k} <b>{count}</b>
                        </div>
                      ))}
                      <div className="diag-row">
                        Tỷ lệ nhận diện bóng <b>{fmt(report.possession.known_ball_rate_pct)}%</b>
                      </div>
                    </>
                  ) : (
                    <p className="muted small">Nạp một báo cáo trận đấu để xem chi tiết trạng thái hiệu chỉnh.</p>
                  )}
                </div>
              </div>
            </div>
            {report && (
              <div className="panel" style={{ marginTop: 14 }}>
                <div className="panel-head">
                  <h3>Ghi chú Trung thực &amp; Giới hạn Phạm vi</h3>
                </div>
                <div className="panel-body">
                  <ul>
                    {report.honesty_notes.map((n, i) => (
                      <li key={i} className="small muted" style={{ marginBottom: 6 }}>
                        {n}
                      </li>
                    ))}
                  </ul>
                </div>
              </div>
            )}
          </section>
        )}
      </main>

      <Toast message={toast} />
    </div>
  );
}
