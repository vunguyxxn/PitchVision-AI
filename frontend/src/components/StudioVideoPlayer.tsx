import { useCallback, useEffect, useRef, useState } from 'react';
import { getSourceVideoUrl } from '../api/client';
import type { OverlayFramesResponse } from '../types/matchReport';
import { sampleInterpolatedOverlayFrame } from '../utils/overlayLookup';

function formatClock(sec: number): string {
  if (!Number.isFinite(sec) || sec < 0) return '00:00';
  const m = Math.floor(sec / 60);
  const s = Math.floor(sec % 60);
  return `${String(m).padStart(2, '0')}:${String(s).padStart(2, '0')}`;
}

function teamColor(teamCode: number): string {
  if (teamCode === 0) return '#d7bc8b';
  if (teamCode === 1) return '#9dbed6';
  if (teamCode === 2 || teamCode === 3) return '#f4f1ea';
  return '#9a9b9d';
}

export function StudioVideoPlayer({
  jobId,
  localVideoUrl,
  fallbackDuration,
  overlayFrames,
  selectedTrackId,
  seekRequest,
  onTimeUpdate,
  onNotify,
}: {
  jobId: string | null;
  localVideoUrl: string | null;
  fallbackDuration: number;
  overlayFrames: OverlayFramesResponse | null;
  selectedTrackId: number | null;
  seekRequest: { time: number; seq: number } | null;
  onTimeUpdate: (time: number, duration: number) => void;
  onNotify: (msg: string) => void;
}) {
  const areaRef = useRef<HTMLDivElement | null>(null);
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const [overlayOn, setOverlayOn] = useState(true);
  const [playing, setPlaying] = useState(false);
  const [currentTime, setCurrentTime] = useState(0);
  const [duration, setDuration] = useState(fallbackDuration || 30);
  const [speed, setSpeed] = useState(1);

  const videoSrc = jobId ? getSourceVideoUrl(jobId) : localVideoUrl;

  const drawOverlay = useCallback(
    (timeSec: number) => {
      const canvas = canvasRef.current;
      const video = videoRef.current;
      if (!canvas) return;
      const ctx = canvas.getContext('2d');
      if (!ctx) return;

      const cssW = canvas.clientWidth;
      const cssH = canvas.clientHeight;
      if (cssW <= 0 || cssH <= 0) return;

      const dpr = window.devicePixelRatio || 1;
      const targetW = Math.round(cssW * dpr);
      const targetH = Math.round(cssH * dpr);
      if (canvas.width !== targetW || canvas.height !== targetH) {
        canvas.width = targetW;
        canvas.height = targetH;
      }

      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, cssW, cssH);

      if (!overlayOn || !overlayFrames || !overlayFrames.frames.length) return;

      const srcW = (video && video.videoWidth > 0 ? video.videoWidth : overlayFrames.width) || 1920;
      const srcH = (video && video.videoHeight > 0 ? video.videoHeight : overlayFrames.height) || 1080;
      const scale = Math.min(cssW / srcW, cssH / srcH);
      const drawW = srcW * scale;
      const drawH = srcH * scale;
      const ox = (cssW - drawW) / 2;
      const oy = (cssH - drawH) / 2;

      const frame = sampleInterpolatedOverlayFrame(overlayFrames.frames, timeSec);
      if (!frame) return;

      ctx.font = '600 10px Consolas, "Courier New", monospace';
      ctx.textBaseline = 'middle';
      ctx.textAlign = 'center';

      for (const [tid, teamCode, fx, fy, px, py] of frame.p) {
        const cx = ox + fx * scale;
        const cy = oy + fy * scale;
        const color = teamColor(teamCode);
        const isSelected = selectedTrackId !== null && tid === selectedTrackId;

        ctx.save();
        ctx.strokeStyle = color;
        ctx.lineWidth = isSelected ? 2.4 : 1.5;
        ctx.beginPath();
        ctx.ellipse(cx, cy, isSelected ? 15 : 12, isSelected ? 6 : 4.5, 0, 0, Math.PI * 2);
        ctx.stroke();

        if (isSelected) {
          ctx.strokeStyle = '#f4f1ea';
          ctx.lineWidth = 1;
          ctx.beginPath();
          ctx.ellipse(cx, cy, 19, 8, 0, 0, Math.PI * 2);
          ctx.stroke();
        }

        const label =
          px !== null && py !== null ? `#${tid} · ${px.toFixed(1)}, ${py.toFixed(1)}m` : `#${tid}`;
        const tw = ctx.measureText(label).width;
        const padX = 5;
        const boxW = tw + padX * 2;
        const boxH = 15;
        const boxX = cx - boxW / 2;
        const boxY = cy + 7;

        ctx.fillStyle = 'rgba(9, 10, 12, 0.82)';
        ctx.fillRect(boxX, boxY, boxW, boxH);
        ctx.strokeStyle = isSelected ? '#d7bc8b' : 'rgba(215, 188, 139, 0.35)';
        ctx.lineWidth = 0.8;
        ctx.strokeRect(boxX, boxY, boxW, boxH);

        ctx.fillStyle = isSelected ? '#d7bc8b' : '#f4f1ea';
        ctx.fillText(label, cx, boxY + boxH / 2 + 0.5);
        ctx.restore();
      }

      if (frame.b) {
        const [bx, by, bmx, bmy] = frame.b;
        const cx = ox + bx * scale;
        const cy = oy + by * scale;
        ctx.save();
        ctx.strokeStyle = '#d7bc8b';
        ctx.lineWidth = 1.6;
        ctx.beginPath();
        ctx.arc(cx, cy, 9, 0, Math.PI * 2);
        ctx.stroke();
        ctx.fillStyle = '#f4f1ea';
        ctx.beginPath();
        ctx.arc(cx, cy, 3.2, 0, Math.PI * 2);
        ctx.fill();

        if (bmx !== null && bmy !== null) {
          const bLabel = `Bóng · ${bmx.toFixed(1)}, ${bmy.toFixed(1)}m`;
          const tw = ctx.measureText(bLabel).width;
          const bw = tw + 10;
          ctx.fillStyle = 'rgba(9, 10, 12, 0.82)';
          ctx.fillRect(cx - bw / 2, cy - 24, bw, 14);
          ctx.fillStyle = '#d7bc8b';
          ctx.fillText(bLabel, cx, cy - 17);
        }
        ctx.restore();
      }
    },
    [overlayOn, overlayFrames, selectedTrackId],
  );

  useEffect(() => {
    setPlaying(false);
    setCurrentTime(0);
    setDuration(fallbackDuration || 30);
  }, [jobId, localVideoUrl, fallbackDuration]);

  useEffect(() => {
    if (!seekRequest) return;
    const v = videoRef.current;
    const clamped = Math.max(0, Math.min(duration || 9999, seekRequest.time));
    setCurrentTime(clamped);
    if (v && videoSrc) {
      v.currentTime = clamped;
    }
    onTimeUpdate(clamped, duration);
    drawOverlay(clamped);
  }, [seekRequest, duration, videoSrc, onTimeUpdate, drawOverlay]);

  useEffect(() => {
    drawOverlay(videoRef.current?.currentTime ?? currentTime);
  }, [drawOverlay, currentTime]);

  useEffect(() => {
    if (!playing) return;
    let raf = 0;
    const tick = () => {
      const v = videoRef.current;
      if (v) {
        drawOverlay(v.currentTime);
        onTimeUpdate(v.currentTime, duration);
      }
      raf = window.requestAnimationFrame(tick);
    };
    raf = window.requestAnimationFrame(tick);
    return () => window.cancelAnimationFrame(raf);
  }, [playing, drawOverlay, onTimeUpdate, duration]);

  useEffect(() => {
    const onResize = () => drawOverlay(videoRef.current?.currentTime ?? currentTime);
    window.addEventListener('resize', onResize);
    document.addEventListener('fullscreenchange', onResize);
    return () => {
      window.removeEventListener('resize', onResize);
      document.removeEventListener('fullscreenchange', onResize);
    };
  }, [drawOverlay, currentTime]);

  function togglePlay() {
    const v = videoRef.current;
    if (!v || !videoSrc) {
      onNotify('Vui lòng chọn trận đấu trên API hoặc nạp video .mp4 cục bộ để phát.');
      return;
    }
    if (v.paused) {
      v.play().catch(() => onNotify('Không thể phát video trên trình duyệt này.'));
    } else {
      v.pause();
    }
  }

  function handleSeek(nextTime: number) {
    setCurrentTime(nextTime);
    if (videoRef.current && videoSrc) {
      videoRef.current.currentTime = nextTime;
    }
    onTimeUpdate(nextTime, duration);
    drawOverlay(nextTime);
  }

  function handleSpeed(nextSpeed: number) {
    setSpeed(nextSpeed);
    if (videoRef.current) {
      videoRef.current.playbackRate = nextSpeed;
    }
  }

  function handleToggleOverlay() {
    const next = !overlayOn;
    setOverlayOn(next);
    onNotify(next ? 'Đã bật lớp tọa độ dưới chân cầu thủ' : 'Đã tắt lớp tọa độ');
  }

  function handleExpand() {
    if (document.fullscreenElement) {
      void document.exitFullscreen();
    } else if (areaRef.current?.requestFullscreen) {
      areaRef.current.requestFullscreen().catch(() => onNotify('Trình duyệt không hỗ trợ toàn màn hình.'));
    }
  }

  return (
    <div className="panel" id="videoPanel">
      <div className="panel-head">
        <h3>Video truyền hình gốc &amp; Tọa độ sân</h3>
        <span className="pill">
          {jobId ? (overlayOn ? 'VIDEO GỐC + TỌA ĐỘ' : 'CHỈ VIDEO GỐC') : localVideoUrl ? 'VIDEO CỤC BỘ' : 'CHƯA CÓ VIDEO'}
        </span>
      </div>

      <div className="video-area" ref={areaRef}>
        {videoSrc ? (
          <>
            <video
              ref={videoRef}
              src={videoSrc}
              playsInline
              preload="metadata"
              onLoadedMetadata={() => {
                const v = videoRef.current;
                if (!v) return;
                const d = Number.isFinite(v.duration) && v.duration > 0 ? v.duration : fallbackDuration || 30;
                setDuration(d);
                v.playbackRate = speed;
                drawOverlay(v.currentTime);
              }}
              onTimeUpdate={() => {
                const v = videoRef.current;
                if (!v) return;
                setCurrentTime(v.currentTime);
                onTimeUpdate(v.currentTime, duration);
                drawOverlay(v.currentTime);
              }}
              onSeeked={() => {
                const v = videoRef.current;
                if (v) drawOverlay(v.currentTime);
              }}
              onPlay={() => setPlaying(true)}
              onPause={() => setPlaying(false)}
              onError={() => onNotify('Luồng video không khả dụng hoặc không được hỗ trợ.')}
            />
            <canvas
              ref={canvasRef}
              aria-label="Lớp tọa độ sân dưới chân cầu thủ"
              style={{
                position: 'absolute',
                inset: 0,
                width: '100%',
                height: '100%',
                pointerEvents: 'none',
              }}
            />
            <div className="demo-label">
              {jobId ? (overlayOn ? 'TRUYỀN HÌNH GỐC · TỌA ĐỘ (X, Y)' : 'TRUYỀN HÌNH GỐC') : 'PHÁT CỤC BỘ'}
            </div>
          </>
        ) : (
          <div className="empty" style={{ margin: 24 }}>
            <b>Chưa có luồng video</b>
            Chọn trận đấu từ API trong Thư viện Trận đấu hoặc nạp tệp .mp4 từ máy.
          </div>
        )}
      </div>

      <div className="video-controls">
        <button type="button" aria-label={playing ? 'Tạm dừng' : 'Phát'} onClick={togglePlay}>
          {playing ? 'Ⅱ' : '▷'}
        </button>
        <span className="mono">{formatClock(currentTime)}</span>
        <input
          type="range"
          min={0}
          max={duration > 0 ? duration : 30}
          step={0.04}
          value={Math.min(currentTime, duration > 0 ? duration : 30)}
          aria-label="Thanh tua video"
          onChange={e => handleSeek(Number(e.target.value))}
        />
        <span className="mono">{formatClock(duration)}</span>
        <select
          aria-label="Tốc độ phát"
          value={String(speed)}
          onChange={e => handleSpeed(Number(e.target.value))}
        >
          <option value="0.5">0.5×</option>
          <option value="1">1×</option>
          <option value="2">2×</option>
        </select>
        <button type="button" onClick={handleToggleOverlay}>
          {overlayOn ? '◉ Tắt tọa độ' : '○ Bật tọa độ'}
        </button>
        <button type="button" onClick={handleExpand}>
          ⛶ Toàn màn hình
        </button>
      </div>
    </div>
  );
}
