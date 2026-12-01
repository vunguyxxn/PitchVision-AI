import { test, expect } from '@playwright/test';
import { readFile } from 'node:fs/promises';
import path from 'node:path';

const reportPath = path.resolve('../outputs/demo_reports/SNGS-060/match_report.json');

test('Trang chủ -> 7 màn hình Workspace tiếng Việt và quay lại trang chủ', async ({ page }) => {
  const errors: string[] = [];
  page.on('pageerror', e => errors.push(e.message));
  await page.route('http://127.0.0.1:8000/api/**', route => route.abort());

  await page.setViewportSize({ width: 1440, height: 1000 });
  await page.goto('/');
  await expect(page.getByRole('heading', { name: /Nhìn thấu/i })).toBeVisible();
  await expect(page.getByRole('heading', { name: 'Intelligence in Every Frame.' })).toBeVisible();
  await expect(page.getByRole('heading', { name: 'Your Match. Reimagined.' })).toBeVisible();
  await expect(page.getByRole('heading', { name: 'The game has more to tell.' })).toBeVisible();
  await page.getByRole('tab', { name: 'Heatmap' }).click();
  await expect(page.getByRole('tab', { name: 'Heatmap' })).toHaveAttribute('aria-selected', 'true');

  await page.getByRole('button', { name: 'Mở không gian phân tích ↗' }).first().click();
  await expect(page.getByRole('heading', { name: 'Studio Trận đấu' })).toBeVisible();

  for (const [label, crumb] of [
    ['Tổng quan', 'TỔNG QUAN'],
    ['Thư viện Trận đấu', 'THƯ VIỆN TRẬN ĐẤU'],
    ['Phân tích Chiến thuật', 'PHÂN TÍCH CHIẾN THUẬT'],
    ['Thông số Cầu thủ', 'THÔNG SỐ CẦU THỦ'],
    ['Báo cáo & Trợ lý AI', 'BÁO CÁO & TRỢ LÝ AI'],
    ['Chẩn đoán Hệ thống', 'CHẨN ĐOÁN HỆ THỐNG'],
    ['Studio Trận đấu', 'STUDIO TRẬN ĐẤU'],
  ] as const) {
    await page.locator('.side').getByRole('button', { name: label }).click();
    await expect(page.locator('.appbar .crumb')).toContainText(crumb);
  }

  await page.locator('.side').getByRole('button', { name: 'Về trang chủ' }).click();
  await expect(page.getByRole('heading', { name: /Nhìn thấu/i })).toBeVisible();
  expect(errors).toEqual([]);
});

test('Báo cáo cục bộ thật: Bản đồ nhiệt, Thông số cầu thủ, Xuất JSON, Mobile & từ chối JSON lỗi', async ({ page }) => {
  const errors: string[] = [];
  page.on('pageerror', e => errors.push(e.message));
  await page.route('http://127.0.0.1:8000/api/**', route => route.abort());

  await page.setViewportSize({ width: 1440, height: 1000 });
  await page.goto('/#library');

  await page.getByLabel('Nạp báo cáo JSON cục bộ').setInputFiles({
    name: 'invalid.json',
    mimeType: 'application/json',
    buffer: Buffer.from('{"schema_version":1}'),
  });
  await expect(page.getByRole('alert')).toContainText('Invalid match report');

  await page.getByLabel('Nạp báo cáo JSON cục bộ').setInputFiles(reportPath);
  await page.locator('.side').getByRole('button', { name: 'Studio Trận đấu' }).click();
  await expect(page.getByText('750 khung hình · chỉ trong đoạn quan sát')).toBeVisible();
  await expect(page.getByText(/Dòng thời gian yêu cầu dữ liệu/i)).toBeVisible();

  await page.getByRole('button', { name: 'Nhiệt Đội 0' }).click();
  await expect(page.getByText('Đội 0 · phân bố mật độ theo trọng số mẫu')).toBeVisible();
  await page.getByRole('button', { name: 'Nhiệt Đội 1' }).click();
  await expect(page.getByText('Đội 1 · phân bố mật độ theo trọng số mẫu')).toBeVisible();
  await page.getByRole('button', { name: 'Nhiệt Cầu thủ' }).click();

  await page.locator('.side').getByRole('button', { name: 'Thông số Cầu thủ' }).click();
  await page.getByLabel('Lọc theo mã cầu thủ').fill('28');
  await page.getByRole('button', { name: '#28', exact: true }).click();
  await expect(page.getByText('Mã #28 · phân bố mật độ mẫu')).toBeVisible();

  await page.locator('.side').getByRole('button', { name: 'Báo cáo & Trợ lý AI' }).click();
  await expect(page.getByRole('button', { name: 'Hỏi AI →' })).toBeDisabled();
  const report = JSON.parse(await readFile(reportPath, 'utf8'));
  for (const note of report.honesty_notes) {
    await expect(page.locator('#view-reports').getByText(note, { exact: true })).toBeVisible();
  }

  const downloadPromise = page.waitForEvent('download');
  await page.getByRole('button', { name: 'Xuất JSON ↓' }).click();
  const download = await downloadPromise;
  expect(download.suggestedFilename()).toContain('match_report.json');
  await expect(page.getByRole('status')).toContainText('Đã xuất tệp');

  await page.setViewportSize({ width: 390, height: 844 });
  await expect(page.locator('body')).toHaveJSProperty('scrollWidth', 390);
  expect(errors).toEqual([]);
});

test('Studio Trận đấu API: Điều khiển Video, Bật/Tắt Radar, Dòng thời gian, Tải lên & Từ chối xG', async ({ page }) => {
  const r = JSON.parse(await readFile(reportPath, 'utf8'));
  await page.route('http://127.0.0.1:8000/api/**', async route => {
    const url = route.request().url();
    if (url.endsWith('/api/health')) return route.fulfill({ json: { status: 'ok' } });
    if (url.endsWith('/api/jobs') && route.request().method() === 'GET') {
      return route.fulfill({
        json: [
          {
            job_id: 'seed-060',
            status: 'COMPLETED',
            video_path: 'datasets/demo/SNGS-060/video.mp4',
            output_dir: 'o',
            progress_pct: 100,
            current_stage: 'COMPLETED',
            frames_processed: 750,
            frames_total: 750,
            created_at: '',
            updated_at: '',
            error_message: null,
            frames_jsonl_path: null,
            run_summary_path: null,
            report_json_path: null,
            radar_video_path: null,
            config: {},
          },
          {
            job_id: 'stale-q',
            status: 'QUEUED',
            video_path: 'uploads/stale.mp4',
            output_dir: 'o',
            progress_pct: 0,
            current_stage: 'QUEUED',
            frames_processed: 0,
            frames_total: null,
            created_at: '',
            updated_at: '',
            error_message: null,
            frames_jsonl_path: null,
            run_summary_path: null,
            report_json_path: null,
            radar_video_path: null,
            config: {},
          },
        ],
      });
    }
    if (url.endsWith('/api/jobs/seed-060') && route.request().method() === 'DELETE') {
      return route.fulfill({ json: { deleted: true, job_id: 'seed-060' } });
    }
    if (url.endsWith('/report')) return route.fulfill({ json: r });
    if (url.endsWith('/timeline')) {
      return route.fulfill({
        json: {
          job_id: 'seed-060',
          total_frames: 750,
          duration_s: 30.0,
          buckets: [
            { index: 0, t_start_s: 0.0, t_end_s: 15.0, player_ratio: 1.0, ball_ratio: 0.8, cal_ok_ratio: 1.0 },
            { index: 1, t_start_s: 15.0, t_end_s: 30.0, player_ratio: 0.9, ball_ratio: 0.5, cal_ok_ratio: 0.95 },
          ],
        },
      });
    }
    if (url.endsWith('/overlay-frames')) {
      return route.fulfill({
        json: {
          job_id: 'seed-060',
          width: 1920,
          height: 1080,
          fps: 25.0,
          frames: [
            { t: 0.0, p: [[13, 0, 960, 540, 55.3, 24.6]], b: [1000, 550, 60.0, 30.0] },
            { t: 2.0, p: [[13, 0, 960, 540, 62.0, 28.0]], b: [1000, 550, 64.0, 32.0] },
          ],
        },
      });
    }
    if (url.includes('/markdown?')) return route.fulfill({ contentType: 'text/plain', body: '# Báo cáo chiến thuật API' });
    if (url.endsWith('/ask')) {
      return route.fulfill({
        json: {
          supported: false,
          answer: 'Master §18: không có bằng chứng xG.',
          claims: [],
          refusal_reason: 'No xG evidence.',
        },
      });
    }
    if (url.endsWith('/api/jobs/upload')) {
      return route.fulfill({
        status: 201,
        json: {
          job_id: 'up-1',
          status: 'COMPLETED',
          video_path: 'uploads/clip.mp4',
          output_dir: 'o',
          progress_pct: 100,
          current_stage: 'COMPLETED',
          frames_processed: 30,
          frames_total: 30,
          created_at: '',
          updated_at: '',
          error_message: null,
          frames_jsonl_path: null,
          run_summary_path: null,
          report_json_path: null,
          radar_video_path: null,
          config: {},
        },
      });
    }
    return route.fulfill({ status: 200, body: '' });
  });

  await page.goto('/#studio');
  await expect(page.getByText('750 khung hình · 2 phân đoạn')).toBeVisible();
  await expect(page.locator('#videoPanel video')).toHaveAttribute('src', /\/source-video$/);
  await expect(page.locator('#videoPanel canvas')).toBeVisible();
  await expect(page.getByRole('button', { name: 'Radar 2D' })).toHaveClass(/active/);
  await expect(page.getByText(/Radar 2D trực tiếp · t = 0\.00s · 1 vị trí/)).toBeVisible();

  await page.getByLabel('Tốc độ phát').selectOption('2');
  await page.getByRole('button', { name: '◉ Tắt tọa độ' }).click();
  await expect(page.getByRole('button', { name: '○ Bật tọa độ' })).toBeVisible();
  await expect(page.locator('#videoPanel video')).toHaveAttribute('src', /\/source-video$/);

  await page.locator('.side').getByRole('button', { name: 'Báo cáo & Trợ lý AI' }).click();
  await expect(page.getByRole('heading', { name: 'Báo cáo chiến thuật API' })).toBeVisible();
  await page.getByRole('button', { name: 'xG của trận này là bao nhiêu?' }).click();
  await expect(page.getByText('Master §18: không có bằng chứng xG.')).toBeVisible();

  await page.locator('.side').getByRole('button', { name: 'Phân tích Chiến thuật' }).click();
  const tacticsBoard = page.getByLabel('Bảng Chiến Thuật Tương Tác');
  await expect(tacticsBoard).toBeVisible();
  await expect(tacticsBoard.getByText('Tọa độ thật từ Video (PnLCalib)')).toBeVisible();
  await expect(tacticsBoard.getByRole('button', { name: /Di chuyển/ })).toBeVisible();
  await expect(tacticsBoard.getByRole('button', { name: /Chuyền/ })).toBeVisible();
  await expect(tacticsBoard.getByRole('button', { name: /Chạy chỗ/ })).toBeVisible();
  await expect(tacticsBoard.getByRole('button', { name: /Xuất ảnh PNG/ })).toBeVisible();

  await tacticsBoard.getByRole('button', { name: 'Nửa trái' }).click();
  await expect(tacticsBoard.locator('svg.pitch-svg')).toHaveAttribute('viewBox', '-4 -4 58 76');
  await tacticsBoard.getByRole('button', { name: 'Cả sân' }).click();

  await tacticsBoard.getByRole('button', { name: 'Phát sa bàn' }).click();
  await page.waitForTimeout(250);
  await tacticsBoard.getByRole('button', { name: 'Tạm dừng sa bàn' }).click();
  const pausedVal = Number(await tacticsBoard.getByLabel('Thanh thời gian sa bàn').inputValue());
  expect(pausedVal).toBeGreaterThan(0);
  await expect(tacticsBoard.locator('svg.pitch-svg').getByText('13', { exact: true })).toBeVisible();

  await tacticsBoard.getByRole('button', { name: /Vùng/ }).click();
  const pitchSvg = tacticsBoard.getByLabel('Bảng chiến thuật sân FIFA 105x68m');
  const box = await pitchSvg.boundingBox();
  if (box) {
    await page.mouse.move(box.x + box.width * 0.2, box.y + box.height * 0.2);
    await page.mouse.down();
    await page.mouse.move(box.x + box.width * 0.45, box.y + box.height * 0.45);
    await page.mouse.up();
  }
  await expect(tacticsBoard.getByRole('button', { name: /Hoàn tác/ })).toBeEnabled();
  await tacticsBoard.getByRole('button', { name: /Hoàn tác/ }).click();

  await tacticsBoard.getByRole('button', { name: /\+ Cầu thủ/ }).click();
  if (box) {
    await page.mouse.click(box.x + box.width * 0.5, box.y + box.height * 0.5);
  }
  await expect(tacticsBoard.getByText('Mô phỏng HLV (đã chỉnh tay)')).toBeVisible();
  await tacticsBoard.getByRole('button', { name: '↺ Khôi phục tọa độ Video' }).click();
  await expect(tacticsBoard.getByText('Tọa độ thật từ Video (PnLCalib)')).toBeVisible();

  await page.locator('.side').getByRole('button', { name: 'Thư viện Trận đấu' }).click();
  await expect(page.locator('#view-library table')).toContainText('SNGS-060');
  await expect(page.locator('#view-library table')).not.toContainText('stale');
  await page.locator('#view-library table').getByRole('button', { name: 'Xóa' }).click();
  await expect(page.getByRole('status')).toContainText('Đã xóa trận: SNGS-060');

  await page.getByLabel('Tải lên video MP4 trận đấu').setInputFiles({
    name: 'clip.mp4',
    mimeType: 'video/mp4',
    buffer: Buffer.from('fake-mp4'),
  });
  await page.getByRole('button', { name: 'Phân tích Video' }).click();
  await expect(page.getByRole('heading', { name: 'Studio Trận đấu' })).toBeVisible();
});
