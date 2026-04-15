"use client";

import React, { useEffect, useRef, useState } from "react";
import * as ort from "onnxruntime-web";

const PHASE = {
  BOOT: "boot",
  READY: "ready",
  STARTING: "starting",
  LIVE: "live",
  ERROR: "error",
};

export default function ProMaskDetector() {
  const videoRef = useRef(null);
  const canvasRef = useRef(null);
  const containerRef = useRef(null);
  const audioRef = useRef(null);
  const sessionRef = useRef(null);
  const streamRef = useRef(null);
  const runningRef = useRef(false);
  const inferringRef = useRef(false);
  const lastDetectionsRef = useRef([]);
  const animRef = useRef(null);

  const [phase, setPhase] = useState(PHASE.BOOT);
  const [loadMsg, setLoadMsg] = useState("Initialising AI engine…");
  const [loadPct, setLoadPct] = useState(0);
  const [stats, setStats] = useState({ masked: 0, unmasked: 0, incorrect: 0, total: 0 });
  const [errorMsg, setErrorMsg] = useState("");
  const [camDebug, setCamDebug] = useState("");

  const MODEL_SIZE = 640;
  const SCORE_THRESHOLD = 0.1;
  const IOU_THRESHOLD = 0.2;

  const getLabel = (classId) => {
  return classId === 1 ? "With Mask" : "No Mask";
};

  useEffect(() => {
    async function loadModel() {
      try {
        setLoadMsg("Loading WASM backend…");
        setLoadPct(20);
        ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web/dist/";

        setLoadMsg("Loading mask detection model…");
        setLoadPct(55);
        sessionRef.current = await ort.InferenceSession.create("/mask.onnx", {
          executionProviders: ["wasm"],
          graphOptimizationLevel: "all",
        });

        setLoadMsg("Ready!");
        setLoadPct(100);
        setTimeout(() => setPhase(PHASE.READY), 500);
      } catch (e) {
        console.error("Model load error:", e);
        setErrorMsg(`Model failed to load: ${e.message}`);
        setPhase(PHASE.ERROR);
      }
    }
    loadModel();
  }, []);

  const letterbox = (video, size = 640) => {
    const offscreen = document.createElement("canvas");
    const ctx = offscreen.getContext("2d");
    const vw = video.videoWidth, vh = video.videoHeight;
    const scale = Math.min(size / vw, size / vh);
    const nw = Math.round(vw * scale), nh = Math.round(vh * scale);
    const dx = Math.round((size - nw) / 2), dy = Math.round((size - nh) / 2);
    offscreen.width = size; offscreen.height = size;
    ctx.fillStyle = "#000"; ctx.fillRect(0, 0, size, size);
    ctx.drawImage(video, dx, dy, nw, nh);
    const imgData = ctx.getImageData(0, 0, size, size).data;
    const input = new Float32Array(3 * size * size);
    for (let i = 0; i < size * size; i++) {
      input[i] = imgData[i * 4] / 255.0;
      input[i + size * size] = imgData[i * 4 + 1] / 255.0;
      input[i + 2 * size * size] = imgData[i * 4 + 2] / 255.0;
    }
    return { input, scale, dx, dy, vw, vh };
  };

  const iou = (a, b) => {
    const ix1 = Math.max(a.x1, b.x1), iy1 = Math.max(a.y1, b.y1);
    const ix2 = Math.min(a.x2, b.x2), iy2 = Math.min(a.y2, b.y2);
    const inter = Math.max(0, ix2 - ix1) * Math.max(0, iy2 - iy1);
    const union = (a.x2 - a.x1) * (a.y2 - a.y1) + (b.x2 - b.x1) * (b.y2 - b.y1) - inter;
    return union <= 0 ? 0 : inter / union;
  };

  const nms = (boxes) => {
    const sorted = [...boxes].sort((a, b) => b.score - a.score);
    const out = [];
    while (sorted.length) {
      const first = sorted.shift();
      out.push(first);
      for (let i = sorted.length - 1; i >= 0; i--) {
        if (first.classId === sorted[i].classId && iou(first, sorted[i]) > IOU_THRESHOLD)
          sorted.splice(i, 1);
      }
    }
    return out;
  };

  const postprocess = (output, meta) => {
    const { dims, data } = output;
    const numPreds = dims[2], numClasses = dims[1] - 4;
    const { scale, dx, dy, vw, vh } = meta;
    const boxes = [];
    for (let i = 0; i < numPreds; i++) {
      let bestScore = -1, classId = -1;
      for (let c = 0; c < numClasses; c++) {
        const s = data[(4 + c) * numPreds + i];
        if (s > bestScore) { bestScore = s; classId = c; }
      }
      if (bestScore < SCORE_THRESHOLD || classId < 0 || classId > 2) continue;
      const cx = data[0 * numPreds + i], cy = data[1 * numPreds + i];
      const bw = data[2 * numPreds + i], bh = data[3 * numPreds + i];
      const rx1 = Math.max(0, Math.min(vw, (cx - bw / 2 - dx) / scale));
      const ry1 = Math.max(0, Math.min(vh, (cy - bh / 2 - dy) / scale));
      const rx2 = Math.max(0, Math.min(vw, (cx + bw / 2 - dx) / scale));
      const ry2 = Math.max(0, Math.min(vh, (cy + bh / 2 - dy) / scale));
      if (rx2 - rx1 <= 1 || ry2 - ry1 <= 1) continue;
      boxes.push({ x1: rx1, y1: ry1, x2: rx2, y2: ry2, w: rx2 - rx1, h: ry2 - ry1, score: bestScore, classId });
    }
    return nms(boxes);
  };

  const getColor = (classId) => {
    return classId === 1 ? "#22c55e" : "#ef4444";
  };


  const drawLoop = () => {
    if (!runningRef.current) return;
    const canvas = canvasRef.current;
    const video = videoRef.current;
    if (canvas && video && video.videoWidth > 0) {
      if (canvas.width !== video.videoWidth) canvas.width = video.videoWidth;
      if (canvas.height !== video.videoHeight) canvas.height = video.videoHeight;
      const ctx = canvas.getContext("2d");
      ctx.clearRect(0, 0, canvas.width, canvas.height);
      ctx.lineWidth = 3;
      ctx.font = `bold ${Math.max(14, canvas.width / 40)}px DM Sans, sans-serif`;
      ctx.textBaseline = "top";
      const dets = lastDetectionsRef.current;
      dets.forEach((det) => {
        const label = getLabel(det.classId);
        const color = getColor(det.classId);
        ctx.strokeStyle = color;
        ctx.fillStyle = color;
        ctx.shadowColor = color;
        ctx.shadowBlur = 8;
        ctx.strokeRect(det.x1, det.y1, det.w, det.h);
        ctx.shadowBlur = 0;
        const text = `${label}  ${(det.score * 100).toFixed(1)}%`;
        const tw = ctx.measureText(text).width;
        const ty = det.y1 > 32 ? det.y1 - 28 : det.y1 + 4;
        ctx.fillStyle = color;
        ctx.beginPath();
        ctx.roundRect(det.x1, ty, tw + 16, 24, 6);
        ctx.fill();
        ctx.fillStyle = "#fff";
        ctx.fillText(text, det.x1 + 8, ty + 4);
      }); const masked = dets.filter(d => d.classId === 1).length;

      const noMask = dets.filter(
        d => d.classId === 0 || d.classId === 2
      ).length;

      setStats({
        masked,
        unmasked: noMask,
        total: dets.length
      });
      if (noMask > 0) {
        if (audioRef.current?.paused) audioRef.current.play().catch(() => { });
      } else {
        if (audioRef.current && !audioRef.current.paused) {
          audioRef.current.pause();
          audioRef.current.currentTime = 0;
        }
      }
    }
    animRef.current = requestAnimationFrame(drawLoop);
  };

  const inferLoop = async () => {
    if (!runningRef.current) return;
    if (!inferringRef.current && sessionRef.current && videoRef.current?.videoWidth > 0) {
      inferringRef.current = true;
      try {
        const video = videoRef.current;
        const meta = letterbox(video, MODEL_SIZE);
        const tensor = new ort.Tensor("float32", meta.input, [1, 3, MODEL_SIZE, MODEL_SIZE]);
        const results = await sessionRef.current.run({ [sessionRef.current.inputNames[0]]: tensor });
        lastDetectionsRef.current = postprocess(results[sessionRef.current.outputNames[0]], meta);
      } catch (e) {
        console.error("Infer error:", e);
      } finally {
        inferringRef.current = false;
      }
    }
    setTimeout(inferLoop, 0);
  };

  const startCamera = async () => {
    setPhase(PHASE.STARTING);
    setCamDebug("");
    try {
      if (!navigator.mediaDevices?.getUserMedia)
        throw Object.assign(new Error("Camera API not supported."), { name: "NotSupportedError" });
      const video = videoRef.current;
      let stream;
      try {
        stream = await navigator.mediaDevices.getUserMedia({
          video: { facingMode: "user", width: { ideal: 640 }, height: { ideal: 480 }, frameRate: { ideal: 30 } },
          audio: false,
        });
      } catch {
        stream = await navigator.mediaDevices.getUserMedia({ video: true, audio: false });
      }
      streamRef.current = stream;
      video.srcObject = stream;
      await new Promise((resolve, reject) => {
        video.onloadedmetadata = () => video.play().then(resolve).catch(reject);
        video.onerror = reject;
      });
      runningRef.current = true;
      requestAnimationFrame(drawLoop);
      setTimeout(inferLoop, 500);
      setPhase(PHASE.LIVE);
    } catch (e) {
      console.error("Camera error:", e.name, e.message);
      const errorMap = {
        NotAllowedError: "Permission denied. Click the 🔒 lock → Camera → Allow → Retry.",
        PermissionDeniedError: "Permission denied. Click the 🔒 lock → Camera → Allow → Retry.",
        NotFoundError: "No camera found on this device.",
        NotReadableError: "Camera is in use by another app. Close it and retry.",
        NotSupportedError: "Camera API not supported. Try Chrome or Firefox.",
      };
      setErrorMsg(errorMap[e.name] || "Camera error — please refresh and try again.");
      setCamDebug(`${e.name}: ${e.message}`);
      setPhase(PHASE.ERROR);
    }
  };

  // ─── RETRY ───────────────────────────────────────────────────────────────────
  const retry = () => {
    runningRef.current = false;
    cancelAnimationFrame(animRef.current);
    streamRef.current?.getTracks().forEach(t => t.stop());
    streamRef.current = null;
    if (videoRef.current) videoRef.current.srcObject = null;
    lastDetectionsRef.current = [];
    setStats({ masked: 0, unmasked: 0, incorrect: 0, total: 0 });
    setErrorMsg(""); setCamDebug("");
    setPhase(sessionRef.current ? PHASE.READY : PHASE.BOOT);
  };

  // ─── SCREENSHOT ──────────────────────────────────────────────────────────────
  const capture = () => {
    const video = videoRef.current;
    const c = document.createElement("canvas");
    c.width = video.videoWidth; c.height = video.videoHeight;
    const ctx = c.getContext("2d");
    ctx.drawImage(video, 0, 0);
    lastDetectionsRef.current.forEach((det) => {
      const label = det.classId === 1 ? "With Mask" : "No Mask";
      const color = getColor(det.classId);
      ctx.strokeStyle = color; ctx.lineWidth = 3;
      ctx.strokeRect(det.x1, det.y1, det.w, det.h);
      ctx.font = "bold 18px sans-serif";
      const tw = ctx.measureText(label).width;
      ctx.fillStyle = color;
      ctx.fillRect(det.x1, det.y1 - 28, tw + 16, 26);
      ctx.fillStyle = "#fff";
      ctx.fillText(label, det.x1 + 8, det.y1 - 8);
    });
    const a = document.createElement("a");
    a.download = "mask-detection.png";
    a.href = c.toDataURL();
    a.click();
  };

  // ─── CLEANUP ─────────────────────────────────────────────────────────────────
  useEffect(() => {
    return () => {
      runningRef.current = false;
      cancelAnimationFrame(animRef.current);
      streamRef.current?.getTracks().forEach(t => t.stop());
    };
  }, []);

  // ─── STYLES ──────────────────────────────────────────────────────────────────
  const S = {
    root: { minHeight: "100vh", background: "#0a0a0f", display: "flex", flexDirection: "column", alignItems: "center", justifyContent: "center", fontFamily: "'DM Sans', sans-serif", color: "#e8e8f0", padding: "24px 16px" },
    badge: { display: "inline-block", fontSize: "11px", fontWeight: 600, letterSpacing: "0.12em", textTransform: "uppercase", color: "#7c6af7", background: "rgba(124,106,247,0.12)", border: "1px solid rgba(124,106,247,0.25)", borderRadius: "100px", padding: "4px 12px", marginBottom: "12px" },
    h1: { margin: 0, fontSize: "clamp(24px,5vw,38px)", fontWeight: 700, color: "#f0f0fa", letterSpacing: "-0.02em" },
    sub: { marginTop: "8px", fontSize: "14px", color: "#6b6b80" },
    card: { width: "100%", maxWidth: "640px", background: "#13131a", border: "1px solid #1e1e2e", borderRadius: "20px", overflow: "hidden" },
    centerPad: { padding: "64px 40px", textAlign: "center" },
    spinRing: (c) => ({ width: "72px", height: "72px", borderRadius: "50%", border: "3px solid #1e1e2e", borderTopColor: c || "#7c6af7", animation: "spin 0.9s linear infinite", margin: "0 auto 28px" }),
    loaderMsg: { fontSize: "15px", color: "#8888a0", marginBottom: "20px" },
    progressTrack: { height: "4px", background: "#1e1e2e", borderRadius: "4px", overflow: "hidden", maxWidth: "280px", margin: "0 auto" },
    progressBar: (p) => ({ height: "100%", width: `${p}%`, background: "#7c6af7", borderRadius: "4px", transition: "width 0.4s ease" }),
    iconCircle: { width: "80px", height: "80px", borderRadius: "50%", background: "rgba(124,106,247,0.12)", border: "1px solid rgba(124,106,247,0.3)", display: "flex", alignItems: "center", justifyContent: "center", margin: "0 auto 24px", fontSize: "32px" },
    btn: (bg) => ({ display: "inline-flex", alignItems: "center", gap: "10px", background: bg || "#7c6af7", color: "#fff", border: "none", borderRadius: "12px", padding: "14px 32px", fontSize: "16px", fontWeight: 600, cursor: "pointer", marginTop: "8px" }),
    hud: (side) => ({ position: "absolute", top: "12px", [side]: "12px", display: "flex", alignItems: "center", gap: "6px", background: "rgba(0,0,0,0.6)", backdropFilter: "blur(8px)", borderRadius: "100px", padding: "5px 10px", fontSize: "12px", color: "#f0f0fa", fontWeight: 600 }),
    dot: (pulse, color) => ({ width: "7px", height: "7px", borderRadius: "50%", background: color || "#fff", opacity: 0.9, animation: pulse ? "pulse 1s ease-in-out infinite" : "none", display: "inline-block", flexShrink: 0 }),
    statBar: { display: "flex", alignItems: "center", justifyContent: "space-between", padding: "14px 20px", borderTop: "1px solid #1e1e2e", gap: "12px", flexWrap: "wrap" },
    statItem: { display: "flex", flexDirection: "column", alignItems: "center", gap: "2px", minWidth: "60px" },
    statNum: (c) => ({ fontSize: "20px", fontWeight: 700, color: c || "#f0f0fa", lineHeight: 1 }),
    statLabel: { fontSize: "11px", color: "#4e4e60", letterSpacing: "0.06em", textTransform: "uppercase" },
    divider: { width: "1px", height: "32px", background: "#1e1e2e" },
    capBtn: { display: "inline-flex", alignItems: "center", gap: "6px", background: "transparent", color: "#8888a0", border: "1px solid #2a2a3a", borderRadius: "8px", padding: "8px 14px", fontSize: "13px", cursor: "pointer" },
    errorBox: { background: "rgba(239,68,68,0.08)", border: "1px solid rgba(239,68,68,0.2)", borderRadius: "12px", padding: "16px 20px", marginBottom: "20px", textAlign: "left" },
    errorMain: { fontSize: "14px", color: "#fca5a5", margin: "0 0 6px", lineHeight: 1.6 },
    errorDebug: { fontSize: "11px", color: "#7a3535", fontFamily: "monospace", margin: 0 },
    fixBox: { textAlign: "left", background: "#0f0f18", border: "1px solid #1e1e2e", borderRadius: "10px", padding: "14px 18px", marginBottom: "20px", fontSize: "13px", color: "#6b6b80", lineHeight: 1.9 },
  };

  const isLive = phase === PHASE.LIVE;

  return (
    <>
      <style>{`
        @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&display=swap');
        @keyframes spin   { to { transform: rotate(360deg); } }
        @keyframes pulse  { 0%,100%{opacity:1}50%{opacity:0.3} }
        @keyframes fadeIn { from{opacity:0;transform:scale(0.97)}to{opacity:1;transform:scale(1)} }
        .hov-btn:hover  { filter: brightness(1.15); transform: translateY(-1px); }
        .hov-btn:active { transform: scale(0.97); }
        .cap-btn:hover  { color: #c0c0d8 !important; border-color: #3a3a50 !important; }
      `}</style>

      <div style={S.root}>
        {/* HEADER */}
        <div style={{ textAlign: "center", marginBottom: "32px" }}>
          <div style={S.badge}>AI Vision · Real-time</div>
          <h1 style={S.h1}>Face Mask Detection Using CNN and Real-Time</h1>
          <p style={S.sub}>On-device detection — no data leaves your browser</p>
        </div>

        <div style={S.card}>
          {/* VIDEO — always mounted, hidden until LIVE */}
          <div
            ref={containerRef}
            style={{ position: "relative", background: "#000", display: isLive ? "block" : "none" }}
          >
            <video
              ref={videoRef}
              style={{ width: "100%", display: "block" }}
              playsInline muted autoPlay
            />
            <canvas
              ref={canvasRef}
              style={{ position: "absolute", inset: 0, pointerEvents: "none", width: "100%", height: "100%" }}
            />

            {/* HUD left — LIVE badge */}
            <div style={S.hud("left")}>
              <span style={S.dot(true, "#ef4444")} />
              LIVE
            </div>

            {/* HUD right — face count */}
            {stats.total > 0 && (
              <div style={S.hud("right")}>
                {stats.total} face{stats.total !== 1 ? "s" : ""}
              </div>
            )}
          </div>

          {/* STAT BAR */}
          {isLive && (
            <div style={S.statBar}>
              <div style={S.statItem}>
                <span style={S.statNum()}>{stats.total}</span>
                <span style={S.statLabel}>Detected</span>
              </div>
              <div style={S.divider} />
              <div style={S.statItem}>
                <span style={S.statNum("#22c55e")}>{stats.masked}</span>
                <span style={S.statLabel}>Masked</span>
              </div>
              {/* <div style={S.divider} />
              <div style={S.statItem}>
                <span style={S.statNum("#f97316")}>{stats.incorrect}</span>
                <span style={S.statLabel}>Incorrect</span>
              </div> */}
              <div style={S.divider} />
              <div style={S.statItem}>
                <span style={S.statNum("#ef4444")}>{stats.unmasked}</span>
                <span style={S.statLabel}>No Mask</span>
              </div>
              <div style={{ flex: 1 }} />
              <button className="cap-btn" style={S.capBtn} onClick={capture}>
                <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                  <path d="M23 19a2 2 0 0 1-2 2H3a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2h4l2-3h6l2 3h4a2 2 0 0 1 2 2z" />
                  <circle cx="12" cy="13" r="4" />
                </svg>
                Capture
              </button>
            </div>
          )}

          {/* BOOT */}
          {phase === PHASE.BOOT && (
            <div style={S.centerPad}>
              <div style={S.spinRing()} />
              <p style={S.loaderMsg}>{loadMsg}</p>
              <div style={S.progressTrack}>
                <div style={S.progressBar(loadPct)} />
              </div>
              <p style={{ fontSize: "12px", color: "#3a3a50", marginTop: "10px" }}>{loadPct}%</p>
            </div>
          )}

          {/* READY */}
          {phase === PHASE.READY && (
            <div style={S.centerPad}>
              <div style={S.iconCircle}>😷</div>
              <h2 style={{ margin: "0 0 8px", fontSize: "20px", fontWeight: 700, color: "#f0f0fa" }}>
                Models Ready
              </h2>
              <p style={{ fontSize: "14px", color: "#6b6b80", margin: "0 0 28px" }}>
                Your camera stays local — nothing is uploaded or stored.
              </p>
              <button className="hov-btn" style={S.btn()} onClick={startCamera}>
                <svg width="18" height="18" viewBox="0 0 24 24" fill="none">
                  <circle cx="12" cy="12" r="10" stroke="rgba(255,255,255,0.4)" strokeWidth="1.5" />
                  <circle cx="12" cy="12" r="4" fill="white" />
                </svg>
                Start Camera
              </button>
            </div>
          )}

          {/* STARTING */}
          {phase === PHASE.STARTING && (
            <div style={S.centerPad}>
              <div style={S.spinRing("#22c55e")} />
              <p style={S.loaderMsg}>Connecting to camera…</p>
            </div>
          )}

          {/* ERROR */}
          {phase === PHASE.ERROR && (
            <div style={S.centerPad}>
              <div style={{ fontSize: "40px", marginBottom: "20px" }}>🚫</div>
              <div style={S.errorBox}>
                <p style={S.errorMain}>{errorMsg}</p>
                {camDebug && <p style={S.errorDebug}>{camDebug}</p>}
              </div>
              <div style={S.fixBox}>
                <strong style={{ color: "#a0a0b8", display: "block", marginBottom: "4px" }}>How to fix:</strong>
                1. Click the 🔒 lock icon in your address bar<br />
                2. Set <strong style={{ color: "#c0c0d8" }}>Camera</strong> → <strong style={{ color: "#22c55e" }}>Allow</strong><br />
                3. Click <strong style={{ color: "#c0c0d8" }}>Retry</strong> — do <em>not</em> refresh the page
              </div>
              <button className="hov-btn" style={S.btn("#7c6af7")} onClick={retry}>
                ↺ &nbsp;Retry
              </button>
            </div>
          )}
        </div>

        <p style={{ marginTop: "20px", fontSize: "12px", color: "#2e2e40" }}>
          Designed and Developed by Hans Raj, Deepak, and Naveen
        </p>
      </div>

      <audio ref={audioRef} src="/alert.mp3" />
    </>
  );
}