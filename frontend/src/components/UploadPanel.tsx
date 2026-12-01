import { useEffect, useRef, useState } from 'react';
import { getJob, uploadVideoJob } from '../api/client';
import type { AnalysisJobSummary } from '../types/matchReport';

interface UploadPanelProps {
  disabled?: boolean;
  onJobCompleted: (job: AnalysisJobSummary) => void;
  onJobsRefresh?: () => void;
  onNotify?: (msg: string) => void;
}

const PIPELINE_STEPS = [
  { key: 'UPLOAD', label: '1. Tải lên' },
  { key: 'CV', label: '2. Thị giác AI & PnLCalib' },
  { key: 'REPORT', label: '3. Thống kê & Nhiệt' },
  { key: 'RADAR_VIDEO', label: '4. Video Radar 2D' },
] as const;

function activeStepIndex(job: AnalysisJobSummary | null, uploading: boolean): number {
  if (uploading) return 0;
  if (!job) return -1;
  if (job.status === 'COMPLETED') return 4;
  const stage = job.current_stage.toUpperCase();
  if (stage.includes('RADAR')) return 3;
  if (stage.includes('REPORT')) return 2;
  if (stage.includes('CV')) return 1;
  return 0;
}

export function UploadPanel({ disabled = false, onJobCompleted, onJobsRefresh, onNotify }: UploadPanelProps) {
  const [file, setFile] = useState<File | null>(null);
  const [dragActive, setDragActive] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [activeJob, setActiveJob] = useState<AnalysisJobSummary | null>(null);
  const [error, setError] = useState('');
  const completedRef = useRef<string | null>(null);
  const inputRef = useRef<HTMLInputElement | null>(null);

  useEffect(() => {
    if (!activeJob) return;
    if (activeJob.status !== 'QUEUED' && activeJob.status !== 'RUNNING') return;

    let cancelled = false;
    const timer = window.setInterval(async () => {
      try {
        const latest = await getJob(activeJob.job_id);
        if (cancelled) return;
        setActiveJob(latest);
        if (latest.status === 'COMPLETED') {
          window.clearInterval(timer);
          if (completedRef.current !== latest.job_id) {
            completedRef.current = latest.job_id;
            onJobsRefresh?.();
            onNotify?.('Phân tích video hoàn tất!');
            onJobCompleted(latest);
          }
        } else if (latest.status === 'FAILED') {
          window.clearInterval(timer);
          const msg = latest.error_message || 'Tác vụ phân tích video thất bại.';
          setError(msg);
          onNotify?.(msg);
        }
      } catch (err) {
        if (!cancelled) {
          setError((err as Error).message);
        }
      }
    }, 2000);

    return () => {
      cancelled = true;
      window.clearInterval(timer);
    };
  }, [activeJob?.job_id, activeJob?.status, onJobCompleted, onJobsRefresh, onNotify]);

  function pickFile(candidate: File | null) {
    if (!candidate) return;
    if (!candidate.name.toLowerCase().endsWith('.mp4')) {
      setError('Chỉ hỗ trợ định dạng video .mp4.');
      return;
    }
    setFile(candidate);
    setError('');
  }

  async function handleUpload() {
    if (!file) return;
    setUploading(true);
    setError('');
    completedRef.current = null;
    try {
      const created = await uploadVideoJob(file);
      setActiveJob(created);
      onJobsRefresh?.();
      onNotify?.(`Đã tải lên ${file.name}. Đang bắt đầu phân tích…`);
      if (created.status === 'COMPLETED' && completedRef.current !== created.job_id) {
        completedRef.current = created.job_id;
        onJobCompleted(created);
      }
    } catch (err) {
      const msg = (err as Error).message;
      setError(msg);
      onNotify?.(msg);
    } finally {
      setUploading(false);
    }
  }

  const isBusy = disabled || uploading;
  const pct = activeJob ? Math.max(0, Math.min(100, Math.round(activeJob.progress_pct))) : uploading ? 5 : 0;
  const stepIdx = activeStepIndex(activeJob, uploading);

  return (
    <div>
      <div
        className="upload"
        style={{
          borderColor: dragActive ? 'var(--gold)' : '#68583d',
          background: dragActive ? '#211b13' : '#141310',
        }}
        onDragOver={e => {
          e.preventDefault();
          if (!isBusy) setDragActive(true);
        }}
        onDragLeave={() => setDragActive(false)}
        onDrop={e => {
          e.preventDefault();
          setDragActive(false);
          if (!isBusy) pickFile(e.dataTransfer.files?.[0] ?? null);
        }}
      >
        <input
          ref={inputRef}
          type="file"
          accept=".mp4,video/mp4"
          aria-label="Tải lên video MP4 trận đấu"
          disabled={isBusy}
          onChange={e => {
            pickFile(e.target.files?.[0] ?? null);
            e.target.value = '';
          }}
        />
        <div className="eyebrow">Tải lên .mp4 vào Pipeline AI</div>
        <b style={{ display: 'block', marginTop: 8, color: 'var(--gold)', fontSize: 16 }}>
          {file ? file.name : 'Kéo thả hoặc chọn video bóng đá (~30s .mp4)'}
        </b>
        <span className="small muted">
          {file
            ? `${(file.size / (1024 * 1024)).toFixed(2)} MB · Sẵn sàng chạy PnLCalib + Radar 2D`
            : 'Camera truyền hình chính .mp4 · Tự động chạy CV, Thống kê & Radar 2D'}
        </span>
      </div>

      <div className="toolbar" style={{ marginTop: 12 }}>
        <button type="button" disabled={isBusy} onClick={() => inputRef.current?.click()}>
          Chọn file .mp4
        </button>
        <button
          type="button"
          className="primary"
          disabled={isBusy || !file}
          onClick={() => void handleUpload()}
        >
          {uploading ? 'Đang tải lên…' : 'Phân tích Video'}
        </button>
      </div>

      {(activeJob || uploading) && (
        <div className="panel" style={{ marginTop: 12, padding: 14 }} aria-live="polite">
          <div style={{ display: 'grid', gridTemplateColumns: 'repeat(4, minmax(0, 1fr))', gap: 8 }}>
            {PIPELINE_STEPS.map((step, idx) => {
              const done = stepIdx > idx || activeJob?.status === 'COMPLETED';
              const active = stepIdx === idx && activeJob?.status !== 'COMPLETED' && activeJob?.status !== 'FAILED';
              return (
                <div
                  key={step.key}
                  style={{
                    border: `1px solid ${done ? '#5e4f35' : active ? 'var(--gold)' : 'var(--line)'}`,
                    background: done ? '#1d1a14' : active ? '#272219' : '#0d0e10',
                    color: done || active ? 'var(--gold)' : 'var(--muted)',
                    padding: '6px 8px',
                    borderRadius: 4,
                    fontSize: 11,
                  }}
                >
                  {done ? '✓ ' : active ? '● ' : ''}
                  {step.label}
                </div>
              );
            })}
          </div>
          <div className="split small" style={{ marginTop: 10 }}>
            <span className={activeJob?.status === 'FAILED' ? 'red' : 'gold'}>
              {activeJob ? `${activeJob.status} · ${activeJob.current_stage}` : 'ĐANG TẢI LÊN'}
            </span>
            <span className="mono muted">{pct}%</span>
          </div>
          <div className="share-bar" role="progressbar" aria-valuenow={pct} aria-valuemin={0} aria-valuemax={100}>
            <i style={{ width: `${pct}%` }} />
            <i style={{ width: `${Math.max(0, 100 - pct)}%`, background: 'transparent' }} />
          </div>
          {activeJob && (
            <p className="small muted">
              Tác vụ {activeJob.job_id.slice(0, 8)} · {activeJob.frames_processed}
              {activeJob.frames_total !== null ? ` / ${activeJob.frames_total}` : ''} khung hình
            </p>
          )}
        </div>
      )}

      {error && (
        <p role="alert" className="error small">
          {error}
        </p>
      )}
    </div>
  );
}
