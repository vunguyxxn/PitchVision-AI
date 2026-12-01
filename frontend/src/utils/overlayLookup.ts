import type { OverlayBallTuple, OverlayFrame, OverlayPlayerTuple } from '../types/matchReport';

export function findNearestOverlayFrameIndex(frames: OverlayFrame[], timeSec: number): number {
  if (!frames.length) return -1;
  let lo = 0;
  let hi = frames.length - 1;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (frames[mid].t < timeSec) {
      lo = mid + 1;
    } else {
      hi = mid;
    }
  }
  if (lo > 0 && Math.abs(frames[lo - 1].t - timeSec) <= Math.abs(frames[lo].t - timeSec)) {
    return lo - 1;
  }
  return lo;
}

export function sampleInterpolatedOverlayFrame(frames: OverlayFrame[], timeSec: number): OverlayFrame | null {
  if (!frames.length) return null;
  if (timeSec <= frames[0].t) return frames[0];
  if (timeSec >= frames[frames.length - 1].t) return frames[frames.length - 1];

  let lo = 0;
  let hi = frames.length - 1;
  while (lo + 1 < hi) {
    const mid = (lo + hi) >> 1;
    if (frames[mid].t <= timeSec) {
      lo = mid;
    } else {
      hi = mid;
    }
  }

  const fa = frames[lo];
  const fb = frames[hi];
  const dt = fb.t - fa.t;
  if (dt <= 0 || dt > 0.15) {
    return Math.abs(timeSec - fa.t) <= Math.abs(fb.t - timeSec) ? fa : fb;
  }

  const alpha = (timeSec - fa.t) / dt;
  const bMap = new Map<number, OverlayPlayerTuple>();
  for (const tup of fb.p) {
    bMap.set(tup[0], tup);
  }

  const interpPlayers: OverlayPlayerTuple[] = fa.p.map(([tid, teamCode, fxA, fyA, pxA, pyA]) => {
    const match = bMap.get(tid);
    if (!match) return [tid, teamCode, fxA, fyA, pxA, pyA];
    const fx = fxA + (match[2] - fxA) * alpha;
    const fy = fyA + (match[3] - fyA) * alpha;
    const px = pxA !== null && match[4] !== null ? pxA + (match[4] - pxA) * alpha : pxA;
    const py = pyA !== null && match[5] !== null ? pyA + (match[5] - pyA) * alpha : pyA;
    return [tid, teamCode, fx, fy, px, py];
  });

  let interpBall: OverlayBallTuple | null = fa.b;
  if (fa.b && fb.b) {
    const [bxA, byA, bmxA, bmyA] = fa.b;
    const [bxB, byB, bmxB, bmyB] = fb.b;
    interpBall = [
      bxA + (bxB - bxA) * alpha,
      byA + (byB - byA) * alpha,
      bmxA !== null && bmxB !== null ? bmxA + (bmxB - bmxA) * alpha : bmxA,
      bmyA !== null && bmyB !== null ? bmyA + (bmyB - bmyA) * alpha : bmyA,
    ];
  }

  return { t: timeSec, p: interpPlayers, b: interpBall };
}
