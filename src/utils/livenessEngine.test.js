import {
  LivenessSession,
  LIVENESS_CONFIG,
  computeBothEyesEAR,
  isVirtualCameraLabel,
} from './livenessEngine';

function makeLandmarks({ eyeOpenHeight = 8, noseShift = 0 } = {}) {
  const pts = new Array(136).fill(0);
  pts[0 * 2] = 100;
  pts[0 * 2 + 1] = 150;
  pts[16 * 2] = 200;
  pts[16 * 2 + 1] = 150;
  pts[30 * 2] = 150 + noseShift;
  pts[30 * 2 + 1] = 140;

  const setEye = (startIdx, cx, cy) => {
    const coords = [
      [cx - 10, cy],
      [cx - 5, cy - eyeOpenHeight / 2],
      [cx + 5, cy - eyeOpenHeight / 2],
      [cx + 10, cy],
      [cx + 5, cy + eyeOpenHeight / 2],
      [cx - 5, cy + eyeOpenHeight / 2],
    ];
    coords.forEach(([x, y], offset) => {
      pts[(startIdx + offset) * 2] = x;
      pts[(startIdx + offset) * 2 + 1] = y;
    });
  };
  setEye(36, 130, 110);
  setEye(42, 170, 110);
  return pts;
}

function makeGrid(val) {
  const g = new Float32Array(16 * 16);
  for (let i = 0; i < g.length; i++) g[i] = val;
  return g;
}

describe('livenessEngine geometry & virtual cam', () => {
  test('computeBothEyesEAR distinguishes open vs closed eyes', () => {
    const open = computeBothEyesEAR(makeLandmarks({ eyeOpenHeight: 8 }));
    const closed = computeBothEyesEAR(makeLandmarks({ eyeOpenHeight: 1.5 }));
    expect(open.avg).toBeCloseTo(0.4, 2);
    expect(closed.avg).toBeCloseTo(0.075, 2);
  });

  test('isVirtualCameraLabel detects virtual cameras', () => {
    expect(isVirtualCameraLabel('OBS Virtual Camera')).toBe(true);
    expect(isVirtualCameraLabel('FaceTime HD Camera')).toBe(false);
  });
});

describe('LivenessSession oval + blink + capture flow', () => {
  function calibrateSession(session, startTime = 1000) {
    let t = startTime;
    const openPts = makeLandmarks({ eyeOpenHeight: 8 });
    for (let i = 0; i < LIVENESS_CONFIG.CALIBRATION_FRAMES; i++) {
      t += 100;
      session.update({
        now: t,
        nFaces: 1,
        isCentered: true,
        pts: openPts,
        cnnLeftClosed: false,
        cnnRightClosed: false,
        yaw: 0,
        roll: 0,
        liveScore: 0.85,
        faceGrid: makeGrid(120 + i * 2),
      });
    }
    return t;
  }

  test('rejects spoofed frames when anti-spoof score stays near zero', () => {
    const session = new LivenessSession();
    let t = calibrateSession(session);
    expect(session.stage).toBe('blink');

    for (let i = 0; i < LIVENESS_CONFIG.SPOOF_SPIKE_CONSECUTIVE; i++) {
      t += 100;
      session.update({
        now: t,
        nFaces: 1,
        isCentered: true,
        pts: makeLandmarks(),
        liveScore: 0.05,
        faceGrid: makeGrid(130 + i * 3),
      });
    }
    expect(session.stage).toBe('spoof_blocked');
  });

  test('rejects static photo / frozen video feed', () => {
    const session = new LivenessSession();
    let t = calibrateSession(session);
    const frozenGrid = makeGrid(100);

    for (let i = 0; i < LIVENESS_CONFIG.FROZEN_CONSECUTIVE_FRAMES + 1; i++) {
      t += 100;
      session.update({
        now: t,
        nFaces: 1,
        isCentered: true,
        pts: makeLandmarks(),
        liveScore: 0.9,
        faceGrid: frozenGrid,
      });
    }
    expect(session.stage).toBe('spoof_blocked');
  });

  test('enables capture only after centering + blink + random head turn', () => {
    const session = new LivenessSession(() => 0.1); // selects LEFT
    let t = calibrateSession(session);
    expect(session.stage).toBe('blink');

    const stepFrame = (overrides = {}) => {
      t += 100;
      return session.update({
        now: t,
        nFaces: 1,
        isCentered: true,
        pts: makeLandmarks({ eyeOpenHeight: 8 }),
        cnnLeftClosed: false,
        cnnRightClosed: false,
        yaw: 0,
        liveScore: 0.88,
        faceGrid: makeGrid(110 + (t % 5) * 4),
        ...overrides,
      });
    };

    let snap = stepFrame();
    expect(snap.canCapture).toBe(false);
    stepFrame({ pts: makeLandmarks({ eyeOpenHeight: 1.5 }), cnnLeftClosed: true, cnnRightClosed: true });
    snap = stepFrame();
    expect(session.stage).toBe('turn');
    expect(snap.canCapture).toBe(false);

    // Pre-turn center frame, then turn LEFT
    stepFrame();
    snap = stepFrame({ pts: makeLandmarks({ eyeOpenHeight: 8, noseShift: 15 }) });

    expect(session.stage).toBe('verified');
    expect(snap.canCapture).toBe(true);
    expect(snap.verifiedSummary.blinkDurationMs).toBeGreaterThanOrEqual(100);
  });
});
