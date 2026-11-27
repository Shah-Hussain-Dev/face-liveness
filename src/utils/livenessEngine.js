/**
 * Liveness, Blink & Anti-Spoofing Engine
 *
 * Flow:
 * 1. Center face inside the oval (single-face + size + frontal pose)
 * 2. Brief open-eye baseline calibration (3 frames)
 * 3. Blink verification (fused fr_eye.onnx CNN + adaptive 68-pt EAR + 60-900ms duration)
 *    with continuous anti-freeze (static photo/paused video) & neural anti-spoof checks
 * 4. Verified Real Person -> enables Capture Photo button
 */

export const LIVENESS_CONFIG = {
  CALIBRATION_FRAMES: 3,
  LIVE_WINDOW_SIZE: 10,
  MIN_AVG_LIVE_SCORE: 0.25,
  SPOOF_SPIKE_THRESHOLD: 0.08,
  SPOOF_SPIKE_CONSECUTIVE: 10,
  MIN_BLINK_DURATION_MS: 50,
  MAX_BLINK_DURATION_MS: 1100,
  MIN_OPEN_FRAMES_BEFORE_BLINK: 1,
  MIN_OPEN_FRAMES_AFTER_BLINK: 1,
  BLINK_TIMEOUT_MS: 12000,
  FROZEN_MAD_THRESHOLD: 0.12,
  FROZEN_CONSECUTIVE_FRAMES: 8,
  VIRTUAL_CAM_KEYWORDS: [
    'obs',
    'virtual',
    'manycam',
    'snap camera',
    'splitcam',
    'camtwist',
    'xsplit',
    'youcam',
    'streamlabs',
  ],
};

function dist(x1, y1, x2, y2) {
  return Math.hypot(x2 - x1, y2 - y1);
}

/**
 * Computes Eye Aspect Ratio (EAR) from 68-point landmark array.
 */
export function computeEyeEAR(pts, startLandmarkIdx) {
  const i = startLandmarkIdx * 2;
  const p1x = pts[i],     p1y = pts[i + 1];
  const p2x = pts[i + 2], p2y = pts[i + 3];
  const p3x = pts[i + 4], p3y = pts[i + 5];
  const p4x = pts[i + 6], p4y = pts[i + 7];
  const p5x = pts[i + 8], p5y = pts[i + 9];
  const p6x = pts[i + 10], p6y = pts[i + 11];

  const horiz = dist(p1x, p1y, p4x, p4y);
  if (horiz < 1e-3) return 0;
  const v1 = dist(p2x, p2y, p6x, p6y);
  const v2 = dist(p3x, p3y, p5x, p5y);
  return (v1 + v2) / (2.0 * horiz);
}

export function computeBothEyesEAR(pts) {
  const rightEye = computeEyeEAR(pts, 36);
  const leftEye = computeEyeEAR(pts, 42);
  return {
    rightEye,
    leftEye,
    avg: (rightEye + leftEye) / 2,
  };
}

export function computeNoseYawRatio(pts) {
  const leftJawX = pts[0 * 2];
  const rightJawX = pts[16 * 2];
  const noseX = pts[30 * 2];
  const span = rightJawX - leftJawX;
  if (Math.abs(span) < 1e-3) return 0.5;
  return (noseX - leftJawX) / span;
}

/**
 * Downsamples face ROI from RGBA ImageData into a 16x16 grayscale grid
 * for fast frame-to-frame Mean Absolute Difference (MAD) anti-freeze checks.
 */
export function sampleFaceGrid(imgData, imgW, imgH, bbox, gridSize = 16) {
  const x1 = Math.max(0, Math.min(imgW - 1, Math.floor(bbox.x1)));
  const y1 = Math.max(0, Math.min(imgH - 1, Math.floor(bbox.y1)));
  const x2 = Math.max(x1 + 1, Math.min(imgW, Math.floor(bbox.x2)));
  const y2 = Math.max(y1 + 1, Math.min(imgH, Math.floor(bbox.y2)));
  const bw = x2 - x1;
  const bh = y2 - y1;

  const grid = new Float32Array(gridSize * gridSize);
  const data = imgData.data;

  for (let gy = 0; gy < gridSize; gy++) {
    const py = Math.min(imgH - 1, y1 + Math.floor(((gy + 0.5) / gridSize) * bh));
    for (let gx = 0; gx < gridSize; gx++) {
      const px = Math.min(imgW - 1, x1 + Math.floor(((gx + 0.5) / gridSize) * bw));
      const idx = (py * imgW + px) * 4;
      grid[gy * gridSize + gx] =
        0.299 * data[idx] + 0.587 * data[idx + 1] + 0.114 * data[idx + 2];
    }
  }
  return grid;
}

export function computeGridMAD(gridA, gridB) {
  if (!gridA || !gridB || gridA.length !== gridB.length) return 10;
  let sum = 0;
  for (let i = 0; i < gridA.length; i++) {
    sum += Math.abs(gridA[i] - gridB[i]);
  }
  return sum / gridA.length;
}

export function isVirtualCameraLabel(label) {
  if (!label) return false;
  const lower = label.toLowerCase();
  return LIVENESS_CONFIG.VIRTUAL_CAM_KEYWORDS.some(kw => lower.includes(kw));
}

export class LivenessSession {
  constructor(rng = Math.random) {
    this.rng = rng;
    this.reset(Date.now());
  }

  reset(now = Date.now(), reason = '') {
    this.stage = reason ? 'spoof_blocked' : 'calibrating'; // 'calibrating' | 'blink' | 'turn' | 'verified' | 'spoof_blocked'
    this.blockReason = reason;
    this.blockUntil = reason ? now + 2200 : 0;

    this.calibSamples = [];
    this.baselineEar = 0.28;
    this.baselineYaw = 0;
    this.baselineNoseRatio = 0.5;
    this.turnDirection = this.rng() < 0.5 ? 'LEFT' : 'RIGHT';
    this.turnStartedAt = 0;
    this.readyForTurn = false;

    this.liveScores = [];
    this.consecutiveSpoofFrames = 0;

    this.prevGrid = null;
    this.frozenFrames = 0;
    this.motionObserved = false;

    this.blinkStartedAt = 0;
    this.blinkPhase = 'need_open'; // 'need_open' | 'open_ready' | 'closing' | 'reopened'
    this.openStreak = 0;
    this.closedAt = 0;
    this.minEarDuringBlink = 1;
    this.lastBlinkDurationMs = 0;
    this.lastBlinkDropPct = 0;

    this.verifiedAt = 0;
    this.verifiedSummary = null;
  }

  getAvgLiveScore() {
    if (this.liveScores.length === 0) return 0;
    return this.liveScores.reduce((a, b) => a + b, 0) / this.liveScores.length;
  }

  evaluateEyesClosed(earAvg, cnnLeftClosed, cnnRightClosed) {
    const bothCnnClosed = cnnLeftClosed && cnnRightClosed;
    const eitherCnnClosed = cnnLeftClosed || cnnRightClosed;
    const hardEarThresh = Math.min(0.21, this.baselineEar * 0.76);

    if (bothCnnClosed && (earAvg === 0 || earAvg <= this.baselineEar * 0.96)) return true;
    if (eitherCnnClosed && earAvg > 0 && earAvg < this.baselineEar * 0.86) return true;
    if (earAvg > 0 && earAvg < hardEarThresh) return true;
    return false;
  }

  update(input) {
    const {
      now = Date.now(),
      nFaces,
      isCentered,
      pts,
      cnnLeftClosed = false,
      cnnRightClosed = false,
      yaw = 0,
      liveScore = 0,
      faceGrid = null,
      virtualCamDetected = false,
    } = input;

    if (this.stage === 'spoof_blocked') {
      if (now < this.blockUntil) {
        return this._snapshot(now, {
          banner: `🚫 ${this.blockReason}`,
          bannerType: 'error',
          canCapture: false,
        });
      }
      this.reset(now);
    }

    if (virtualCamDetected) {
      this.reset(now, 'Virtual camera detected — use a physical camera');
      return this._snapshot(now, {
        banner: `🚫 ${this.blockReason}`,
        bannerType: 'error',
        canCapture: false,
      });
    }

    if (nFaces === 0) {
      if (this.stage !== 'verified') {
        this.calibSamples = [];
        this.prevGrid = null;
        this.frozenFrames = 0;
      }
      return this._snapshot(now, {
        banner: 'Move your face to the center of the oval',
        bannerType: 'warn',
        canCapture: this.stage === 'verified',
      });
    }

    if (nFaces > 1) {
      this.reset(now, 'Multiple faces detected — only one person allowed');
      return this._snapshot(now, {
        banner: `🚫 ${this.blockReason}`,
        bannerType: 'error',
        canCapture: false,
      });
    }

    if (!isCentered) {
      if (this.stage !== 'verified') {
        this.calibSamples = [];
        this.stage = 'calibrating';
      }
      return this._snapshot(now, {
        banner: 'Center your face inside the oval',
        bannerType: 'warn',
        canCapture: this.stage === 'verified',
      });
    }

    if (this.stage === 'verified') {
      return this._snapshot(now, {
        banner: '✅ Real Person Verified — Ready to Capture Photo',
        bannerType: 'success',
        canCapture: true,
      });
    }

    // 1. Anti-freeze / static photo check
    if (faceGrid && this.prevGrid) {
      const mad = computeGridMAD(this.prevGrid, faceGrid);
      if (mad < LIVENESS_CONFIG.FROZEN_MAD_THRESHOLD) {
        this.frozenFrames += 1;
      } else {
        this.frozenFrames = 0;
        if (mad >= 0.35) this.motionObserved = true;
      }
      if (this.frozenFrames >= LIVENESS_CONFIG.FROZEN_CONSECUTIVE_FRAMES) {
        this.reset(now, 'Static photo or frozen video detected');
        return this._snapshot(now, {
          banner: `🚫 ${this.blockReason}`,
          bannerType: 'error',
          canCapture: false,
        });
      }
    }
    this.prevGrid = faceGrid;

    // 2. Neural anti-spoofing rolling window
    this.liveScores.push(liveScore);
    if (this.liveScores.length > LIVENESS_CONFIG.LIVE_WINDOW_SIZE) {
      this.liveScores.shift();
    }
    if (liveScore < LIVENESS_CONFIG.SPOOF_SPIKE_THRESHOLD) {
      this.consecutiveSpoofFrames += 1;
      if (this.consecutiveSpoofFrames >= LIVENESS_CONFIG.SPOOF_SPIKE_CONSECUTIVE) {
        this.reset(now, 'Spoof / screen / photo replay detected');
        return this._snapshot(now, {
          banner: `🚫 ${this.blockReason}`,
          bannerType: 'error',
          canCapture: false,
        });
      }
    } else {
      this.consecutiveSpoofFrames = 0;
    }

    const ear = pts ? computeBothEyesEAR(pts) : { avg: 0, leftEye: 0, rightEye: 0 };
    const noseRatio = pts ? computeNoseYawRatio(pts) : 0.5;

    // 3. Calibration stage
    if (this.stage === 'calibrating') {
      const eyesOpen = !cnnLeftClosed && !cnnRightClosed && ear.avg > 0.15;
      if (!eyesOpen) {
        return this._snapshot(now, {
          banner: 'Keep both eyes open inside the oval…',
          bannerType: 'info',
          ear: ear.avg,
          canCapture: false,
        });
      }

      this.calibSamples.push({ ear: ear.avg, yaw, noseRatio });
      if (this.calibSamples.length >= LIVENESS_CONFIG.CALIBRATION_FRAMES) {
        const n = this.calibSamples.length;
        this.baselineEar = this.calibSamples.reduce((s, x) => s + x.ear, 0) / n;
        this.baselineYaw = this.calibSamples.reduce((s, x) => s + x.yaw, 0) / n;
        this.baselineNoseRatio = this.calibSamples.reduce((s, x) => s + x.noseRatio, 0) / n;
        this.stage = 'blink';
        this.blinkStartedAt = now;
        this.blinkPhase = 'need_open';
        this.openStreak = 0;
        this.closedAt = 0;
        this.minEarDuringBlink = 1;
      }

      return this._snapshot(now, {
        banner: `Calibrating… (${this.calibSamples.length}/${LIVENESS_CONFIG.CALIBRATION_FRAMES})`,
        bannerType: 'info',
        ear: ear.avg,
        canCapture: false,
      });
    }

    // 4. Blink verification stage
    if (this.stage === 'blink') {
      if (now - this.blinkStartedAt > LIVENESS_CONFIG.BLINK_TIMEOUT_MS) {
        this.reset(now, 'Blink timed out — please blink naturally');
        return this._snapshot(now, {
          banner: `🚫 ${this.blockReason}`,
          bannerType: 'error',
          ear: ear.avg,
          canCapture: false,
        });
      }

      const eyesClosed = this.evaluateEyesClosed(ear.avg, cnnLeftClosed, cnnRightClosed);
      let hint = 'Blink your eyes naturally to verify';

      if (this.blinkPhase === 'need_open') {
        if (!eyesClosed) {
          this.openStreak += 1;
          if (this.openStreak >= LIVENESS_CONFIG.MIN_OPEN_FRAMES_BEFORE_BLINK) {
            this.blinkPhase = 'open_ready';
          }
        } else {
          this.openStreak = 0;
        }
      } else if (this.blinkPhase === 'open_ready') {
        if (eyesClosed) {
          this.blinkPhase = 'closing';
          this.closedAt = now;
          this.minEarDuringBlink = ear.avg;
        }
      } else if (this.blinkPhase === 'closing') {
        this.minEarDuringBlink = Math.min(this.minEarDuringBlink, ear.avg);
        if (eyesClosed) {
          if (now - this.closedAt > LIVENESS_CONFIG.MAX_BLINK_DURATION_MS) {
            this.blinkPhase = 'need_open';
            this.openStreak = 0;
            hint = 'Eyes held closed too long — blink briefly';
          }
        } else {
          const dur = now - this.closedAt;
          if (dur >= LIVENESS_CONFIG.MIN_BLINK_DURATION_MS) {
            this.lastBlinkDurationMs = dur;
            this.lastBlinkDropPct = Math.round(
              Math.max(0, (1 - this.minEarDuringBlink / this.baselineEar) * 100)
            );
            this.stage = 'turn';
            this.turnStartedAt = now;
            this.readyForTurn = false;
            return this._snapshot(now, {
              banner: `Now turn head slightly ${this.turnDirection}`,
              bannerType: 'challenge',
              ear: ear.avg,
              canCapture: false,
            });
          } else {
            this.blinkPhase = 'open_ready';
          }
        }
      }

      const remainingSec = Math.max(
        0,
        Math.ceil((LIVENESS_CONFIG.BLINK_TIMEOUT_MS - (now - this.blinkStartedAt)) / 1000)
      );

      return this._snapshot(now, {
        banner: `${hint} (${remainingSec}s)`,
        bannerType: 'challenge',
        ear: ear.avg,
        remainingSec,
        canCapture: false,
      });
    }

    // 5. Randomized Head Turn stage (defeats pre-recorded blink videos)
    const turnTimeoutMs = 8000;
    if (now - this.turnStartedAt > turnTimeoutMs) {
      this.reset(now, 'Head turn timed out — respond in real time');
      return this._snapshot(now, {
        banner: `🚫 ${this.blockReason}`,
        bannerType: 'error',
        ear: ear.avg,
        canCapture: false,
      });
    }

    const noseDelta = noseRatio - this.baselineNoseRatio;
    if (!this.readyForTurn) {
      if (Math.abs(noseDelta) < 0.07) {
        this.readyForTurn = true;
      }
    } else {
      const turnedOk = this.turnDirection === 'LEFT'
        ? noseDelta >= 0.09
        : noseDelta <= -0.09;

      if (turnedOk) {
        const avgLive = this.getAvgLiveScore();
        if (this.liveScores.length >= 3 && avgLive < LIVENESS_CONFIG.MIN_AVG_LIVE_SCORE) {
          this.reset(now, 'Anti-spoof check failed — use a real live face');
          return this._snapshot(now, {
            banner: `🚫 ${this.blockReason}`,
            bannerType: 'error',
            ear: ear.avg,
            canCapture: false,
          });
        }

        this.stage = 'verified';
        this.verifiedAt = now;
        this.verifiedSummary = {
          avgLiveScore: Math.round(avgLive * 100),
          blinkDurationMs: this.lastBlinkDurationMs,
          blinkDropPct: this.lastBlinkDropPct,
          turnDirection: this.turnDirection,
        };
        return this._snapshot(now, {
          banner: '✅ Real Person Verified — Ready to Capture Photo',
          bannerType: 'success',
          ear: ear.avg,
          canCapture: true,
        });
      }
    }

    const remainingTurnSec = Math.max(
      0,
      Math.ceil((turnTimeoutMs - (now - this.turnStartedAt)) / 1000)
    );

    return this._snapshot(now, {
      banner: `Turn head slightly ${this.turnDirection} (${remainingTurnSec}s)`,
      bannerType: 'challenge',
      ear: ear.avg,
      remainingSec: remainingTurnSec,
      canCapture: false,
    });
  }

  _snapshot(now, extra = {}) {
    return {
      stage: this.stage,
      avgLiveScore: this.getAvgLiveScore(),
      motionObserved: this.motionObserved,
      verifiedSummary: this.verifiedSummary,
      baselineEar: this.baselineEar,
      blinkPhase: this.blinkPhase,
      canCapture: this.stage === 'verified',
      ...extra,
    };
  }
}
