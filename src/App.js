import './App.css';
import { useState, useRef, useEffect, useCallback } from 'react';
import * as FaceSDK from 'faceplugin-face-recognition-js';
import {
  LivenessSession,
  LIVENESS_CONFIG,
  computeBothEyesEAR,
  sampleFaceGrid,
  isVirtualCameraLabel,
} from './utils/livenessEngine';

const W = 640, H = 480;

// Module-level singleton so StrictMode double-mount never calls load_opencv() twice
let sdkInitPromise = null;
function initFaceSDK(onStatus) {
  if (sdkInitPromise) return sdkInitPromise;
  sdkInitPromise = (async () => {
    if (!FaceSDK.cv || !FaceSDK.cv.imread) {
      onStatus('Loading OpenCV…');
      await FaceSDK.load_opencv();

      onStatus('Waiting for OpenCV WASM…');
      await new Promise((resolve, reject) => {
        const start = Date.now();
        const check = () => {
          if (FaceSDK.cv && FaceSDK.cv.imread && window.cv && window.cv.imread) {
            resolve();
          } else if (Date.now() - start > 30000) {
            reject(new Error('OpenCV WASM timed out after 30s'));
          } else {
            setTimeout(check, 200);
          }
        };
        check();
      });
    }

    onStatus('Loading models…');
    const [det, exp, eye, lmk, live, pose, gen, age, feat] = await Promise.all([
      FaceSDK.loadDetectionModel(),
      FaceSDK.loadExpressionModel(),
      FaceSDK.loadEyeModel(),
      FaceSDK.loadLandmarkModel(),
      FaceSDK.loadLivenessModel(),
      FaceSDK.loadPoseModel(),
      FaceSDK.loadGenderModel(),
      FaceSDK.loadAgeModel(),
      FaceSDK.loadFeatureModel(),
    ]);
    return { det, exp, eye, lmk, live, pose, gen, age, feat };
  })().catch(err => {
    sdkInitPromise = null; // allow retry on error
    throw err;
  });
  return sdkInitPromise;
}

const EMOTIONS = {
  0: 'Angry', 1: 'Disgust', 2: 'Fear',
  3: 'Smile', 4: 'Sad', 5: 'Surprise', 6: 'Neutral',
};

const FEATURES = [
  { id: 2, label: '🛡️ Test Liveness', color: '#22c55e' },
];

function CameraFlipIcon({ className = 'w-4 h-4' }) {
  return (
    <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.9" strokeLinecap="round" strokeLinejoin="round" className={className} aria-hidden="true">
      <path d="M23 19a2 2 0 0 1-2 2H3a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2h4l2-3h6l2 3h4a2 2 0 0 1 2 2z" />
      <path d="M9.5 14a3 3 0 0 1 4.6-2.5" />
      <path d="M14.5 11.5V9.5h-2" />
      <path d="M14.5 14a3 3 0 0 1-4.6 2.5" />
      <path d="M9.5 16.5v2h2" />
    </svg>
  );
}

export default function App() {
  const [status, setStatus] = useState('Starting…');
  const [modelsReady, setModelsReady] = useState(false);
  const [processing, setProcessing] = useState(false);
  const [activeBtn, setActiveBtn] = useState(null);
  const [camOn, setCamOn] = useState(false);
  const [log, setLog] = useState('');  // visible debug line
  const [livenessInfo, setLivenessInfo] = useState(null);
  const [capturedPhoto, setCapturedPhoto] = useState(null);
  const [facingMode, setFacingMode] = useState('user'); // 'user' | 'environment'

  const videoRef = useRef(); // visible <video>
  const overlayRef = useRef(); // transparent canvas on top of video
  const snapRef = useRef(); // hidden canvas — SDK reads this (id="live-canvas")
  const bgrSnapRef = useRef(); // hidden BGR-swapped canvas for liveness model
  const sessRef = useRef({});
  const streamRef = useRef(null);
  const loopTokenRef = useRef(0);

  // ── Load models (singleton-guarded for React 18 StrictMode) ───────────────
  useEffect(() => {
    let cancelled = false;
    (async () => {
      try {
        const loaded = await initFaceSDK(s => { if (!cancelled) setStatus(s); });
        if (cancelled) return;
        sessRef.current = loaded;
        setModelsReady(true);
        setStatus('Models ready ✓');
      } catch (e) {
        if (!cancelled) setStatus('Model load failed: ' + e.message);
      }
    })();
    return () => { cancelled = true; };
  }, []);

  // ── Start webcam ──────────────────────────────────────────────────────────
  const startCam = useCallback(async (overrideFacing) => {
    const targetFacing = typeof overrideFacing === 'string' ? overrideFacing : facingMode;
    if (streamRef.current) {
      streamRef.current.getTracks().forEach(t => t.stop());
      streamRef.current = null;
    }
    setCamOn(false);
    setLog('');
    setStatus('Requesting camera…');
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: W }, height: { ideal: H }, facingMode: { ideal: targetFacing } },
        audio: false,
      });
      streamRef.current = stream;
      const vid = videoRef.current;
      vid.srcObject = stream;

      // Wait for video to be truly playing
      await new Promise((res, rej) => {
        vid.onplaying = res;
        vid.onerror = rej;
        vid.play().catch(rej);
      });

      // Size both canvases to actual video resolution
      const vw = vid.videoWidth || W;
      const vh = vid.videoHeight || H;
      overlayRef.current.width = vw;
      overlayRef.current.height = vh;
      snapRef.current.width = vw;
      snapRef.current.height = vh;
      if (bgrSnapRef.current) {
        bgrSnapRef.current.width = vw;
        bgrSnapRef.current.height = vh;
      }

      setCamOn(true);
      setStatus(`Camera live (${targetFacing === 'user' ? 'Front' : 'Back'}) ✓`);
    } catch (e) {
      setStatus('Camera error: ' + e.message);
    }
  }, [facingMode]);

  const switchCam = useCallback(async () => {
    const nextMode = facingMode === 'user' ? 'environment' : 'user';
    setFacingMode(nextMode);
    if (camOn) {
      loopTokenRef.current += 1;
      setProcessing(false);
      setActiveBtn(null);
      setLivenessInfo(null);
      clearOverlay();
      await startCam(nextMode);
    }
  }, [facingMode, camOn, startCam]);

  // ── Stop webcam ───────────────────────────────────────────────────────────
  const stopCam = useCallback(() => {
    loopTokenRef.current += 1;
    if (streamRef.current) {
      streamRef.current.getTracks().forEach(t => t.stop());
      streamRef.current = null;
    }
    if (videoRef.current) videoRef.current.srcObject = null;
    clearOverlay();
    setCamOn(false);
    setProcessing(false);
    setActiveBtn(null);
    setLivenessInfo(null);
    setStatus('Camera stopped');
  }, []); // eslint-disable-line react-hooks/exhaustive-deps

  useEffect(() => { startCam(); return () => stopCam(); }, []); // eslint-disable-line

  // ── Overlay helpers ───────────────────────────────────────────────────────
  function clearOverlay() {
    const c = overlayRef.current;
    if (c) c.getContext('2d').clearRect(0, 0, c.width, c.height);
  }

  function stopAnalysis() {
    loopTokenRef.current += 1;
    setProcessing(false);
    setActiveBtn(null);
    setLivenessInfo(null);
    setCapturedPhoto(null);
    clearOverlay();
    setLog('');
  }

  function capturePhoto() {
    if (!livenessInfo?.canCapture) return;
    const vid = videoRef.current;
    const c = snapRef.current;
    if (!vid || !c || vid.readyState < 2) return;
    c.getContext('2d').drawImage(vid, 0, 0, c.width, c.height);
    setCapturedPhoto(c.toDataURL('image/png'));
  }

  function getCtx() {
    const c = overlayRef.current;
    if (!c) return null;
    const ctx = c.getContext('2d');
    ctx.clearRect(0, 0, c.width, c.height);
    ctx.lineWidth = 3;
    ctx.font = 'bold 14px Arial,sans-serif';
    return ctx;
  }

  function drawBox(ctx, x1, y1, x2, y2, color) {
    ctx.strokeStyle = color;
    ctx.strokeRect(x1, y1, Math.abs(x2 - x1), Math.abs(y2 - y1));
  }

  function drawLabel(ctx, x1, y1, x2, text, bgColor, fgColor = '#fff') {
    const tw = Math.abs(x2 - x1);
    const ty = y1 >= 28 ? y1 - 28 : y1 + 1;
    ctx.fillStyle = bgColor;
    ctx.fillRect(x1, ty, tw, 26);
    ctx.fillStyle = fgColor;
    ctx.fillText(text, x1 + 5, ty + 18);
  }

  // ── Snap current video frame → hidden canvas (the one SDK reads) ──────────
  function snapToCanvas(prepareBgr = false) {
    const vid = videoRef.current;
    const c = snapRef.current;
    if (!vid || !c) { setLog('ERR: ref missing'); return null; }
    if (vid.readyState < 2) { setLog('ERR: video not ready (state=' + vid.readyState + ')'); return null; }
    if (vid.paused) { setLog('ERR: video paused'); return null; }
    const ctx = c.getContext('2d');
    ctx.drawImage(vid, 0, 0, c.width, c.height);
    if (!prepareBgr) return true;

    const imgData = ctx.getImageData(0, 0, c.width, c.height);
    const bgrCanvas = bgrSnapRef.current;
    if (bgrCanvas) {
      const bgrData = new ImageData(new Uint8ClampedArray(imgData.data), imgData.width, imgData.height);
      const d = bgrData.data;
      for (let i = 0; i < d.length; i += 4) {
        const tmp = d[i];
        d[i] = d[i + 2];
        d[i + 2] = tmp;
      }
      bgrCanvas.getContext('2d').putImageData(bgrData, 0, 0);
    }
    return imgData;
  }

  // ── Continuous analysis loop for any selected feature ─────────────────────
  const analyse = useCallback(async (featureId) => {
    if (!camOn || !modelsReady) return;

    // Clicking the already-active button toggles continuous analysis OFF
    if (activeBtn === featureId) {
      stopAnalysis();
      return;
    }

    const token = ++loopTokenRef.current;
    setActiveBtn(featureId);
    setProcessing(true);
    setLog('');

    const { det, exp, eye, lmk, live, pose, gen, age, feat } = sessRef.current;
    const CANVAS_ID = 'live-canvas';
    const BGR_CANVAS_ID = 'liveness-bgr-canvas';

    const livenessSession = new LivenessSession();
    const videoTrack = streamRef.current?.getVideoTracks?.()[0];
    const virtualCamDetected = isVirtualCameraLabel(videoTrack?.label);
    let livenessCanvasId = null;

    const getOvalParams = (w, h) => {
      const isMobile = typeof window !== 'undefined' && window.innerWidth < 768;
      const minDim = Math.min(w, h);
      const rx = isMobile ? minDim * 0.23 : minDim * 0.26;
      const ry = rx * 1.28;
      return {
        cx: w / 2,
        cy: isMobile ? h * 0.46 : h / 2,
        rx,
        ry,
      };
    };

    // Helper: draw oval guide on overlay canvas (banner text rendered in responsive HTML HUD)
    const drawOvalGuide = (ctx, isCentered, bannerType = 'info') => {
      const w = overlayRef.current.width;
      const h = overlayRef.current.height;
      const { cx, cy, rx, ry } = getOvalParams(w, h);

      // Subtle dark mask outside the oval
      ctx.save();
      ctx.beginPath();
      ctx.rect(0, 0, w, h);
      ctx.ellipse(cx, cy, rx, ry, 0, 0, 2 * Math.PI, true);
      ctx.fillStyle = 'rgba(0, 0, 0, 0.42)';
      ctx.fill('evenodd');

      // Oval border (red on spoof/error, green if centered/verified, amber if warn)
      ctx.beginPath();
      ctx.ellipse(cx, cy, rx, ry, 0, 0, 2 * Math.PI);
      ctx.lineWidth = 5;
      ctx.strokeStyle = bannerType === 'error'
        ? '#ef4444'
        : isCentered
          ? '#22c55e'
          : '#f59e0b';
      ctx.stroke();
      ctx.restore();

      return { cx, cy, rx, ry };
    };

    try {
      while (loopTokenRef.current === token) {
        const snapRes = snapToCanvas(featureId === 2);
        if (!snapRes) {
          await new Promise(r => setTimeout(r, 100));
          continue;
        }
        const imgData = featureId === 2 ? snapRes : null;

        const detResult = await FaceSDK.detectFace(det, CANVAS_ID);
        if (loopTokenRef.current !== token) break;

        const bbox = detResult.bbox;
        const nFaces = bbox.shape[0];
        const bSz = bbox.shape[1];

        const ctx = getCtx();
        if (!ctx) break;

        if (nFaces === 0) {
          if (featureId === 2) {
            const snap = livenessSession.update({
              now: Date.now(),
              nFaces: 0,
              isCentered: false,
              virtualCamDetected,
            });
            setLivenessInfo(snap);
            drawOvalGuide(ctx, false, snap.bannerType);
            setLog('No face detected — position your face in the oval');
          } else {
            ctx.fillStyle = 'rgba(239,68,68,0.85)';
            ctx.fillRect(0, 0, overlayRef.current.width, 40);
            ctx.fillStyle = '#fff';
            ctx.font = 'bold 17px Arial,sans-serif';
            ctx.fillText('⚠ No face detected', 12, 27);
            setLog('No face detected');
          }
          await new Promise(r => setTimeout(r, 120));
          continue;
        }

        const B = i => ({
          x1: parseInt(bbox.data[i * bSz]),
          y1: parseInt(bbox.data[i * bSz + 1]),
          x2: parseInt(bbox.data[i * bSz + 2]),
          y2: parseInt(bbox.data[i * bSz + 3]),
        });

        if (featureId === 0) {
          // Face detection
          for (let i = 0; i < nFaces; i++) {
            const { x1, y1, x2, y2 } = B(i);
            drawBox(ctx, x1, y1, x2, y2, '#22c55e');
            drawLabel(ctx, x1, y1, x2, `Face ${i + 1}`, '#22c55e');
          }
          setLog(`Faces detected: ${nFaces}`);

        } else if (featureId === 1) {
          // Landmark
          const pts = await FaceSDK.predictLandmark(lmk, CANVAS_ID, bbox);
          if (loopTokenRef.current !== token) break;
          ctx.fillStyle = '#ef4444';
          for (const pt of pts)
            for (let j = 0; j < 68; j++) {
              ctx.beginPath();
              ctx.arc(pt[j * 2], pt[j * 2 + 1], 2, 0, 2 * Math.PI);
              ctx.fill();
            }
          setLog(`Landmarks: ${nFaces} face(s)`);

        } else if (featureId === 2) {
          // Multi-layer Anti-Spoofing + Randomized Challenge-Response Liveness
          const { x1, y1, x2, y2 } = B(0);
          const w = overlayRef.current.width;
          const h = overlayRef.current.height;
          const { cx, cy, rx, ry } = getOvalParams(w, h);

          const fx = (x1 + x2) / 2;
          const fy = (y1 + y2) / 2;
          const faceW = Math.abs(x2 - x1);
          const normDist = ((fx - cx) / (rx * 0.7)) ** 2 + ((fy - cy) / (ry * 0.7)) ** 2;
          const sizeOk = faceW >= rx * 0.65 && faceW <= rx * 2.3;
          const isCentered = nFaces === 1 && normDist <= 1.0 && sizeOk;

          let pts = null;
          let cnnLeftClosed = false;
          let cnnRightClosed = false;
          let yaw = 0, roll = 0;
          let liveScore = 0;

          if (nFaces === 1) {
            try {
              const activeId = livenessCanvasId;
              if (!activeId) {
                const rgbRes = await FaceSDK.predictLiveness(live, CANVAS_ID, bbox);
                const bgrRes = await FaceSDK.predictLiveness(live, BGR_CANVAS_ID, bbox);
                const rgbScore = rgbRes?.[0]?.[4] ?? 0;
                const bgrScore = bgrRes?.[0]?.[4] ?? 0;
                livenessCanvasId = bgrScore > rgbScore ? BGR_CANVAS_ID : CANVAS_ID;
                liveScore = Math.max(rgbScore, bgrScore);
              } else {
                const liveRes = await FaceSDK.predictLiveness(live, activeId, bbox);
                if (loopTokenRef.current !== token) break;
                liveScore = liveRes?.[0]?.[4] ?? 0;
              }
            } catch (_) { }

            if (isCentered) {
              try {
                pts = (await FaceSDK.predictLandmark(lmk, CANVAS_ID, bbox))?.[0] || null;
                if (loopTokenRef.current !== token) break;
              } catch (_) { }

              if (pts) {
                try {
                  const eyeRes = await FaceSDK.predictEye(eye, CANVAS_ID, [pts]);
                  if (loopTokenRef.current !== token) break;
                  cnnRightClosed = Boolean(eyeRes?.[0]?.[0]);
                  cnnLeftClosed = Boolean(eyeRes?.[0]?.[1]);
                } catch (_) { }
              }
            }
          }

          const faceGrid = (nFaces === 1 && imgData)
            ? sampleFaceGrid(imgData, w, h, { x1, y1, x2, y2 })
            : null;

          const snap = livenessSession.update({
            now: Date.now(),
            nFaces,
            isCentered,
            pts,
            cnnLeftClosed,
            cnnRightClosed,
            yaw,
            roll,
            liveScore,
            faceGrid,
            virtualCamDetected,
          });

          let bannerText = snap.banner;
          if (!isCentered && nFaces === 1 && !sizeOk && faceW < rx * 0.68 && snap.stage !== 'spoof_blocked') {
            bannerText = 'Move closer & center your face in the oval';
          }

          setLivenessInfo({ ...snap, banner: bannerText });
          drawOvalGuide(ctx, isCentered, snap.bannerType);

          const earStr = snap.ear ? snap.ear.toFixed(2) : '—';
          const livePct = Math.round((snap.avgLiveScore || liveScore) * 100);
          setLog(`Anti-Spoof: ${livePct}% | EAR: ${earStr} | Stage: ${snap.stage}`);

        } else if (featureId === 3) {
          // Expression
          const res = await FaceSDK.predictExpression(exp, CANVAS_ID, bbox);
          if (loopTokenRef.current !== token) break;
          for (const [x1, y1, x2, y2, emo] of res) {
            drawBox(ctx, x1, y1, x2, y2, '#f97316');
            drawLabel(ctx, x1, y1, x2, EMOTIONS[emo] ?? String(emo), '#f97316');
          }
          setLog(`Expression: ${res.map(r => EMOTIONS[r[4]] ?? r[4]).join(', ')}`);

        } else if (featureId === 4) {
          // Pose
          const res = await FaceSDK.predictPose(pose, CANVAS_ID, bbox);
          if (loopTokenRef.current !== token) break;
          for (const [x1, y1, x2, y2, yaw, pitch, roll] of res) {
            drawBox(ctx, x1, y1, x2, y2, '#3b82f6');
            drawLabel(ctx, x1, y1, x2,
              `Y:${yaw?.toFixed(0)}° P:${pitch?.toFixed(0)}° R:${roll?.toFixed(0)}°`,
              '#3b82f6');
          }
          setLog(`Pose updated (${nFaces} face)`);

        } else if (featureId === 5) {
          // Eye closeness (fused CNN + EAR)
          const pts = await FaceSDK.predictLandmark(lmk, CANVAS_ID, bbox);
          const res = await FaceSDK.predictEye(eye, CANVAS_ID, pts);
          if (loopTokenRef.current !== token) break;
          let summary = '';
          for (let i = 0; i < nFaces; i++) {
            const { x1, y1, x2, y2 } = B(i);
            const ear = pts[i] ? computeBothEyesEAR(pts[i]) : { leftEye: 0.3, rightEye: 0.3 };
            const rClosed = (Boolean(res[i]?.[0]) && ear.rightEye < 0.25) || ear.rightEye < 0.18;
            const lClosed = (Boolean(res[i]?.[1]) && ear.leftEye < 0.25) || ear.leftEye < 0.18;
            drawBox(ctx, x1, y1, x2, y2, '#a855f7');
            drawLabel(ctx, x1, y1, x2,
              `L:${lClosed ? 'Closed' : 'Open'}  R:${rClosed ? 'Closed' : 'Open'}`,
              '#a855f7');
            if (i === 0) summary = `L=${lClosed ? 'Closed' : 'Open'} (${ear.leftEye.toFixed(2)}), R=${rClosed ? 'Closed' : 'Open'} (${ear.rightEye.toFixed(2)})`;
          }
          setLog(`Eyes: ${summary}`);

        } else if (featureId === 6) {
          // Gender
          const res = await FaceSDK.predictGender(gen, CANVAS_ID, bbox);
          if (loopTokenRef.current !== token) break;
          for (const [x1, y1, x2, y2, s] of res) {
            const isMale = s > 0.6;
            const col = isMale ? '#3b82f6' : '#ec4899';
            drawBox(ctx, x1, y1, x2, y2, col);
            drawLabel(ctx, x1, y1, x2, isMale ? '♂ Male' : '♀ Female', col);
          }
          setLog(`Gender: ${res.map(r => (r[4] > 0.6 ? 'Male' : 'Female')).join(', ')}`);

        } else if (featureId === 7) {
          // Age
          const res = await FaceSDK.predictAge(age, CANVAS_ID, bbox);
          if (loopTokenRef.current !== token) break;
          for (const [x1, y1, x2, y2, a] of res) {
            drawBox(ctx, x1, y1, x2, y2, '#eab308');
            drawLabel(ctx, x1, y1, x2, `Age ~${parseInt(a)}`, '#eab308', '#000');
          }
          setLog(`Age: ~${res.map(r => parseInt(r[4])).join(', ')}`);

        } else if (featureId === 8) {
          // Feature extraction
          const pts = await FaceSDK.predictLandmark(lmk, CANVAS_ID, bbox);
          await FaceSDK.extractFeature(feat, CANVAS_ID, pts);
          if (loopTokenRef.current !== token) break;
          for (let i = 0; i < nFaces; i++) {
            const { x1, y1, x2, y2 } = B(i);
            drawBox(ctx, x1, y1, x2, y2, '#f97316');
            drawLabel(ctx, x1, y1, x2, `Person ${i + 1}`, '#f97316');
          }
          setLog(`Features extracted (${nFaces} face)`);
        }

        // Yield briefly so browser keeps video & UI smooth
        await new Promise(r => setTimeout(r, featureId === 2 ? 15 : 60));
      }
    } catch (e) {
      if (loopTokenRef.current === token) {
        setLog('ERROR: ' + e.message);
        console.error(e);
        setActiveBtn(null);
      }
    }

    if (loopTokenRef.current === token) {
      setProcessing(false);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [activeBtn, camOn, modelsReady]);

  // ── Render ────────────────────────────────────────────────────────────────
  const bannerBg = {
    error: 'bg-red-600/95',
    warn: 'bg-amber-600/95',
    info: 'bg-blue-600/95',
    challenge: 'bg-purple-600/95',
    success: 'bg-green-600/95',
  };

  return (
    <div className="flex flex-col min-h-[100dvh] bg-black md:bg-slate-50">

      {/* Desktop Header */}
      <header className="hidden md:flex bg-white border-b border-gray-200 shadow-sm px-5 py-3 flex-wrap items-center gap-3">
        <span className="font-bold text-gray-800 text-lg">🛡️ Liveness Verification</span>
        <span className={`text-xs px-3 py-1 rounded-full border font-medium
          ${modelsReady ? 'bg-green-50 text-green-700 border-green-300' : 'bg-yellow-50 text-yellow-700 border-yellow-300 animate-pulse'}`}>
          {modelsReady ? '✓ Models Ready' : '⏳ Loading…'}
        </span>
        <span className={`text-xs px-3 py-1 rounded-full border font-medium
          ${camOn ? 'bg-blue-50 text-blue-700 border-blue-300' : 'bg-gray-100 text-gray-500 border-gray-300'}`}>
          {camOn ? '📷 Camera Live' : '📷 Camera Off'}
        </span>
        {processing && (
          <span className="text-xs px-3 py-1 rounded-full border bg-purple-50 text-purple-700 border-purple-300 animate-pulse font-medium">
            ⚙️ Verifying…
          </span>
        )}
        <span className="text-xs text-gray-500 ml-auto">{status}</span>
      </header>

      <main className="flex flex-col items-center justify-center flex-1 md:gap-4 md:py-5 md:px-4">

        {/* Video Stage: Full-screen 100dvh on mobile, clean 4:3 card on desktop */}
        <div className="relative w-full h-[100dvh] md:h-auto md:max-w-2xl md:aspect-[4/3] md:rounded-2xl overflow-hidden md:shadow-2xl md:border md:border-gray-200 bg-black">

          {/* Live video */}
          <video
            ref={videoRef}
            width={W} height={H}
            muted playsInline
            className="w-full h-full object-cover block"
          />

          {/* Transparent overlay — oval guide */}
          <canvas
            ref={overlayRef}
            width={W} height={H}
            className="absolute inset-0 w-full h-full object-cover pointer-events-none"
          />

          {/* Hidden canvas with id="live-canvas" — SDK reads pixel data from here */}
          <canvas
            ref={snapRef}
            id="live-canvas"
            width={W} height={H}
            style={{ display: 'none' }}
          />
          {/* Hidden BGR-swapped canvas for liveness anti-spoof model */}
          <canvas
            ref={bgrSnapRef}
            id="liveness-bgr-canvas"
            width={W} height={H}
            style={{ display: 'none' }}
          />

          {!camOn && (
            <div className="absolute inset-0 flex flex-col items-center justify-center gap-3 bg-gray-950 px-6 text-center">
              <span className="text-gray-300 text-lg font-semibold">📷 Camera not started</span>
              <span className="text-gray-500 text-xs">{status}</span>
            </div>
          )}

          {/* Mobile Top Status & Camera Bar */}
          <div className="md:hidden absolute top-0 inset-x-0 z-20 flex flex-col gap-2 px-4 pt-3 pb-3 bg-gradient-to-b from-black/80 via-black/45 to-transparent text-white">
            <div className="flex items-center justify-between">
              <span className="text-sm font-bold tracking-tight">🛡️ Liveness</span>
              <div className="flex items-center gap-1.5">
                <span className={`text-[11px] px-2 py-0.5 rounded-full font-medium backdrop-blur-sm ${modelsReady ? 'bg-green-500/30 text-green-200 border border-green-400/40' : 'bg-yellow-500/30 text-yellow-200 border border-yellow-400/40 animate-pulse'
                  }`}>
                  {modelsReady ? '✓ Ready' : '⏳ Loading'}
                </span>
                <span className={`text-[11px] px-2 py-0.5 rounded-full font-medium backdrop-blur-sm ${camOn ? 'bg-blue-500/30 text-blue-200 border border-blue-400/40' : 'bg-white/15 text-gray-300'
                  }`}>
                  {camOn ? 'Live' : 'Off'}
                </span>
              </div>
            </div>

            <div className="flex items-center justify-center gap-2 text-xs">
              <button onClick={() => startCam()} className="inline-flex items-center h-7 px-3 rounded-full bg-white/15 hover:bg-white/25 border border-white/20 text-white font-medium backdrop-blur-md active:scale-95">
                ▶ Start Cam
              </button>
              <button onClick={stopCam} className="inline-flex items-center h-7 px-3 rounded-full bg-white/15 hover:bg-white/25 border border-white/20 text-gray-200 font-medium backdrop-blur-md active:scale-95">
                ■ Stop Cam
              </button>
              <button
                type="button"
                onClick={switchCam}
                title={`Switch camera (Current: ${facingMode === 'user' ? 'Front' : 'Back'})`}
                aria-label="Switch Front or Back Camera"
                className="inline-flex items-center gap-1.5 h-7 px-3 rounded-full bg-white/15 hover:bg-white/25 border border-white/25 text-white font-medium backdrop-blur-md shadow-md transition-all active:scale-95"
              >
                <CameraFlipIcon className="w-3.5 h-3.5" />
                <span>{facingMode === 'user' ? 'Front' : 'Back'}</span>
              </button>
            </div>
          </div>

          {/* Desktop Floating Glass Camera-Switch Button */}
          <button
            type="button"
            onClick={switchCam}
            title={`Switch camera (Current: ${facingMode === 'user' ? 'Front' : 'Back'})`}
            aria-label="Switch Front or Back Camera"
            className="hidden md:inline-flex items-center gap-1.5 absolute top-3 right-3 z-20 h-8 px-3 rounded-full bg-black/40 hover:bg-black/55 backdrop-blur-md border border-white/25 text-white text-xs font-medium shadow-lg transition-all active:scale-95"
          >
            <CameraFlipIcon className="w-4 h-4" />
            <span>{facingMode === 'user' ? 'Front' : 'Back'}</span>
          </button>

          {/* Floating Liveness Instruction Banner (Mobile + Desktop) */}
          {activeBtn === 2 && livenessInfo?.banner && (
            <div className={`absolute top-[86px] md:top-3 left-1/2 -translate-x-1/2 z-20 w-[92%] md:w-auto md:max-w-lg px-4 py-2 rounded-xl shadow-lg text-white text-center text-xs sm:text-sm font-semibold backdrop-blur-md transition-colors ${bannerBg[livenessInfo.bannerType] || bannerBg.info
              }`}>
              {livenessInfo.banner}
            </div>
          )}

          {/* Mobile Floating Bottom Controls + Step Pills */}
          <div className="md:hidden absolute bottom-0 inset-x-0 z-20 flex flex-col items-center gap-2.5 px-4 pt-8 pb-12 bg-gradient-to-t from-black/90 via-black/60 to-transparent">
            {activeBtn === 2 && livenessInfo && (
              <div className="w-full flex flex-wrap items-center justify-center gap-1.5 text-[11px]">
                <span className={`px-2 py-0.5 rounded-full font-semibold ${['blink', 'turn', 'verified'].includes(livenessInfo.stage)
                  ? 'bg-green-500/30 text-green-200 border border-green-400/50'
                  : 'bg-blue-500/30 text-blue-200 border border-blue-400/50'
                  }`}>
                  1. Oval
                </span>
                <span className={`px-2 py-0.5 rounded-full font-semibold ${['turn', 'verified'].includes(livenessInfo.stage)
                  ? 'bg-green-500/30 text-green-200 border border-green-400/50'
                  : livenessInfo.stage === 'blink'
                    ? 'bg-purple-500/40 text-purple-100 border border-purple-400/60 animate-pulse'
                    : 'bg-white/10 text-gray-300 border border-white/20'
                  }`}>
                  2. Blink
                </span>
                <span className={`px-2 py-0.5 rounded-full font-semibold ${livenessInfo.stage === 'verified'
                  ? 'bg-green-500/30 text-green-200 border border-green-400/50'
                  : livenessInfo.stage === 'turn'
                    ? 'bg-purple-500/40 text-purple-100 border border-purple-400/60 animate-pulse'
                    : 'bg-white/10 text-gray-300 border border-white/20'
                  }`}>
                  3. Turn
                </span>
                <span className="px-2 py-0.5 rounded-full bg-white/10 text-gray-200 font-medium">
                  Anti-Spoof: {Math.round((livenessInfo.avgLiveScore || 0) * 100)}%
                </span>
              </div>
            )}

            <div className="w-full flex items-center justify-center gap-2.5 flex-wrap">
              {FEATURES.map(({ id, label }) => (
                <button
                  key={id}
                  disabled={!modelsReady || !camOn}
                  onClick={() => analyse(id)}
                  className={`inline-flex items-center justify-center whitespace-nowrap h-8 px-3.5 text-xs leading-none font-semibold rounded-full shadow-md transition-all
                    ${activeBtn === id
                      ? 'bg-red-500/90 text-white border border-red-400/50'
                      : 'bg-white text-gray-900 border border-white'}
                    ${(!modelsReady || !camOn) ? 'opacity-40 cursor-not-allowed' : 'active:scale-95'}`}
                >{activeBtn === id ? '⏹ Stop Liveness' : label}</button>
              ))}

              {activeBtn === 2 && (
                <button
                  type="button"
                  disabled={!livenessInfo?.canCapture}
                  onClick={capturePhoto}
                  className={`inline-flex items-center justify-center whitespace-nowrap h-8 px-3.5 text-xs leading-none font-semibold rounded-full shadow-md transition-all ${livenessInfo?.canCapture
                    ? 'bg-green-500 text-white border border-green-400 active:scale-95'
                    : 'bg-white/15 text-gray-400 border border-white/20 cursor-not-allowed'
                    }`}
                >
                  📸 Capture Photo
                </button>
              )}
            </div>
          </div>
        </div>

        {/* Desktop Controls & Live Liveness Telemetry Card */}
        <div className="hidden md:flex flex-col items-center gap-4 w-full max-w-2xl">
          {activeBtn === 2 && livenessInfo && (
            <div className="w-full bg-white border border-gray-200 rounded-xl shadow-sm p-3.5 text-xs space-y-3">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex items-center gap-1.5">
                  <span className={`px-2.5 py-0.5 rounded-full font-semibold border ${livenessInfo.stage === 'blink' || livenessInfo.stage === 'verified'
                    ? 'bg-green-100 text-green-800 border-green-300'
                    : 'bg-blue-100 text-blue-800 border-blue-300'
                    }`}>
                    1. Center in Oval
                  </span>
                  <span className={`px-2.5 py-0.5 rounded-full font-semibold border ${livenessInfo.stage === 'verified'
                    ? 'bg-green-100 text-green-800 border-green-300'
                    : livenessInfo.stage === 'blink'
                      ? 'bg-purple-100 text-purple-800 border-purple-300 animate-pulse'
                      : 'bg-gray-100 text-gray-500 border-gray-200'
                    }`}>
                    2. Blink to Verify
                  </span>
                  <span className={`px-2.5 py-0.5 rounded-full font-semibold border ${livenessInfo.canCapture
                    ? 'bg-green-100 text-green-800 border-green-300'
                    : 'bg-gray-100 text-gray-500 border-gray-200'
                    }`}>
                    3. Capture Ready
                  </span>
                </div>
                <span className={`font-semibold ${livenessInfo.avgLiveScore >= LIVENESS_CONFIG.MIN_AVG_LIVE_SCORE
                  ? 'text-green-700'
                  : 'text-amber-600'
                  }`}>
                  Anti-Spoof: {Math.round((livenessInfo.avgLiveScore || 0) * 100)}%
                </span>
              </div>

              <div className="grid grid-cols-3 gap-2 text-center bg-gray-50 rounded-lg p-2 border border-gray-100">
                <div>
                  <div className="text-gray-400">Motion Check</div>
                  <div className="font-semibold text-gray-700">
                    {livenessInfo.motionObserved ? 'Live ✓' : 'Checking…'}
                  </div>
                </div>
                <div>
                  <div className="text-gray-400">Baseline EAR</div>
                  <div className="font-semibold text-gray-700">
                    {livenessInfo.baselineEar?.toFixed(2)}
                  </div>
                </div>
                <div>
                  <div className="text-gray-400">Status</div>
                  <div className="font-semibold text-gray-700 capitalize">
                    {livenessInfo.stage.replace('_', ' ')}
                  </div>
                </div>
              </div>

              <div className="flex items-center justify-center gap-3">
                <button
                  type="button"
                  disabled={!livenessInfo.canCapture}
                  onClick={capturePhoto}
                  className={`px-5 py-2 text-sm font-semibold rounded-full shadow transition-all ${livenessInfo.canCapture
                    ? 'bg-green-600 text-white hover:bg-green-700 cursor-pointer'
                    : 'bg-gray-200 text-gray-400 cursor-not-allowed'
                    }`}
                >
                  📸 Capture Photo
                </button>
                {capturedPhoto && (
                  <a
                    href={capturedPhoto}
                    download={`verified-face-${Date.now()}.png`}
                    className="px-4 py-2 text-sm font-semibold rounded-full bg-blue-600 text-white hover:bg-blue-700 shadow"
                  >
                    ⬇ Download Photo
                  </a>
                )}
              </div>

              {livenessInfo.verifiedSummary && (
                <div className="bg-green-50 border border-green-200 rounded-lg p-2 text-green-800 font-medium text-center">
                  Verified Real Person • Anti-Spoof {livenessInfo.verifiedSummary.avgLiveScore}%
                  {livenessInfo.verifiedSummary.blinkDurationMs > 0
                    ? ` • Blink ${livenessInfo.verifiedSummary.blinkDurationMs}ms (-${livenessInfo.verifiedSummary.blinkDropPct}% EAR)`
                    : ''}
                </div>
              )}
            </div>
          )}

          {log && (
            <div className="text-xs font-mono bg-gray-100 border border-gray-300 rounded px-3 py-1 w-full text-center text-gray-700">
              {log}
            </div>
          )}

          {/* Camera & Liveness controls */}
          <div className="flex flex-wrap justify-center gap-3">
            <button onClick={() => startCam()}
              className="px-5 py-2 bg-blue-500 text-white text-sm font-semibold rounded-full shadow hover:bg-blue-600 transition-colors">
              ▶ Start Camera
            </button>
            <button onClick={stopCam}
              className="px-5 py-2 bg-gray-200 text-gray-700 text-sm font-semibold rounded-full shadow hover:bg-gray-300 transition-colors">
              ■ Stop Camera
            </button>
            <button
              type="button"
              onClick={switchCam}
              aria-label="Switch Front or Back Camera"
              className="inline-flex items-center gap-2 px-5 py-2 bg-slate-900/75 hover:bg-slate-900/90 backdrop-blur-md border border-white/20 text-white text-sm font-semibold rounded-full shadow-lg transition-all active:scale-95"
            >
              <CameraFlipIcon className="w-4 h-4" />
              <span>{facingMode === 'user' ? 'Front' : 'Back'}</span>
            </button>
            {FEATURES.map(({ id, label }) => (
              <button
                key={id}
                disabled={!modelsReady || !camOn}
                onClick={() => analyse(id)}
                className={`px-5 py-2 text-sm font-semibold rounded-full shadow transition-all
                  ${activeBtn === id
                    ? 'bg-red-500 text-white hover:bg-red-600'
                    : 'bg-green-600 text-white hover:bg-green-700'}
                  ${(!modelsReady || !camOn) ? 'opacity-40 cursor-not-allowed' : 'cursor-pointer'}`}
              >{activeBtn === id ? '⏹ Stop Liveness' : label}</button>
            ))}
          </div>
        </div>

        {/* Captured Photo Modal (works seamlessly on Mobile & Desktop) */}
        {capturedPhoto && (
          <div className="fixed inset-0 z-50 bg-black/80 backdrop-blur-sm flex items-center justify-center p-4">
            <div className="bg-white rounded-2xl shadow-2xl max-w-sm w-full p-4 flex flex-col items-center gap-3">
              <div className="text-sm font-bold text-green-700">✅ Verified Real Person Photo</div>
              <img
                src={capturedPhoto}
                alt="Verified capture"
                className="rounded-xl border border-gray-200 shadow-sm w-full object-cover"
              />
              <div className="flex items-center justify-center gap-2 w-full">
                <a
                  href={capturedPhoto}
                  download={`verified-face-${Date.now()}.png`}
                  className="flex-1 text-center py-2 px-4 text-sm font-semibold rounded-full bg-blue-600 text-white hover:bg-blue-700 shadow"
                >
                  ⬇ Download
                </a>
                <button
                  type="button"
                  onClick={() => setCapturedPhoto(null)}
                  className="flex-1 py-2 px-4 text-sm font-semibold rounded-full bg-gray-200 text-gray-800 hover:bg-gray-300"
                >
                  Close
                </button>
              </div>
            </div>
          </div>
        )}
      </main>
    </div>
  );
}
