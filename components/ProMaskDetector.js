"use client";

import { useEffect, useRef, useState } from "react";
import * as tf from "@tensorflow/tfjs";
import "@tensorflow/tfjs-backend-wasm";
import * as blazeface from "@tensorflow-models/blazeface";

const PHASE = {
  BOOT: "boot",
  READY: "ready",
  STARTING: "starting",
  LIVE: "live",
  ERROR: "error",
};

export default function ProMaskDetector() {
  const videoRef     = useRef(null);
  const containerRef = useRef(null);
  const audioRef     = useRef(null);
  const animRef      = useRef(null);
  const predBuffer   = useRef([]);
  const maskModelRef = useRef(null);
  const faceModelRef = useRef(null);
  const streamRef    = useRef(null);

  const [phase, setPhase]       = useState(PHASE.BOOT);
  const [loadMsg, setLoadMsg]   = useState("Initialising AI engine…");
  const [loadPct, setLoadPct]   = useState(0);
  const [faces, setFaces]       = useState([]);
  const [stats, setStats]       = useState({ masked: 0, unmasked: 0 });
  const [errorMsg, setErrorMsg] = useState("");
  const [camDebug, setCamDebug] = useState("");

  // ─── BOOT ─────────────────────────────────────────────────────────────────────
  useEffect(() => {
    async function loadModels() {
      try {
        setLoadMsg("Loading WASM backend…");
        setLoadPct(10);
        await tf.setBackend("wasm");
        await tf.ready();

        setLoadMsg("Loading face detector…");
        setLoadPct(40);
        faceModelRef.current = await blazeface.load();

        setLoadMsg("Loading mask classifier…");
        setLoadPct(75);
        maskModelRef.current = await tf.loadLayersModel("/model/model.json");

        setLoadMsg("Ready!");
        setLoadPct(100);
        setTimeout(() => setPhase(PHASE.READY), 500);
      } catch (e) {
        console.error("Model load error:", e);
        setErrorMsg(`Model failed to load: ${e.message}`);
        setPhase(PHASE.ERROR);
      }
    }
    loadModels();
  }, []);

  // ─── START CAMERA ─────────────────────────────────────────────────────────────
  // NOTE: videoRef is ALWAYS mounted in the DOM (just hidden), so it's never null here.
  const startCamera = async () => {
    setPhase(PHASE.STARTING);
    setCamDebug("");

    try {
      if (!navigator.mediaDevices?.getUserMedia) {
        throw Object.assign(new Error("Camera API not supported in this browser."), { name: "NotSupportedError" });
      }

      // videoRef.current is guaranteed to exist because <video> is always in the DOM
      const video = videoRef.current;

      let stream;
      try {
        stream = await navigator.mediaDevices.getUserMedia({
          video: { facingMode: "user" },
          audio: false,
        });
      } catch {
        // fallback: any camera, no constraints
        stream = await navigator.mediaDevices.getUserMedia({ video: true, audio: false });
      }

      streamRef.current  = stream;
      video.srcObject    = stream;

      // Wait for metadata → play
      await new Promise((resolve, reject) => {
        video.onloadedmetadata = () => video.play().then(resolve).catch(reject);
        video.onerror          = reject;
      });

      setPhase(PHASE.LIVE);

    } catch (e) {
      console.error("Camera error:", e.name, e.message);

      const errorMap = {
        NotAllowedError:       "Permission denied. Click the 🔒 lock in your address bar → Camera → Allow → Retry.",
        PermissionDeniedError: "Permission denied. Click the 🔒 lock in your address bar → Camera → Allow → Retry.",
        NotFoundError:         "No camera found on this device.",
        DevicesNotFoundError:  "No camera found on this device.",
        NotReadableError:      "Camera is in use by another app (Zoom, Teams…). Close it and retry.",
        TrackStartError:       "Camera is in use by another app. Close it and retry.",
        SecurityError:         "Camera blocked by security policy. Ensure the page is on HTTPS.",
        AbortError:            "Camera access was interrupted. Please try again.",
        NotSupportedError:     "Camera API not supported. Try Chrome or Firefox.",
      };

      setErrorMsg(errorMap[e.name] || `Camera error — please refresh and try again.`);
      setCamDebug(`${e.name}: ${e.message}`);
      setPhase(PHASE.ERROR);
    }
  };

  // ─── RETRY ────────────────────────────────────────────────────────────────────
  const retry = () => {
    if (streamRef.current) {
      streamRef.current.getTracks().forEach(t => t.stop());
      streamRef.current = null;
    }
    if (videoRef.current) {
      videoRef.current.srcObject = null;
    }
    cancelAnimationFrame(animRef.current);
    predBuffer.current = [];
    setFaces([]);
    setErrorMsg("");
    setCamDebug("");
    setPhase(maskModelRef.current && faceModelRef.current ? PHASE.READY : PHASE.BOOT);
  };

  // ─── DETECTION LOOP ───────────────────────────────────────────────────────────
  useEffect(() => {
    if (phase !== PHASE.LIVE) return;
    const BUFFER_SIZE = 5;

    const detect = async () => {
      const video = videoRef.current;
      if (!video || video.readyState < 2) {
        animRef.current = requestAnimationFrame(detect);
        return;
      }

      const streamW  = video.videoWidth;
      const streamH  = video.videoHeight;
      const displayW = video.clientWidth;
      const displayH = video.clientHeight;
      if (!streamW || !streamH) {
        animRef.current = requestAnimationFrame(detect);
        return;
      }

      const scaleX = displayW / streamW;
      const scaleY = displayH / streamH;

      let predictions = [];
      try {
        predictions = await faceModelRef.current.estimateFaces(video, false);
      } catch (_) {
        animRef.current = requestAnimationFrame(detect);
        return;
      }

      const updatedFaces = [];
      let anyNoMask = false;

      for (let i = 0; i < predictions.length; i++) {
        try {
          const face     = predictions[i];
          const [x1, y1] = face.topLeft;
          const [x2, y2] = face.bottomRight;
          const x = Math.max(0, Math.floor(x1));
          const y = Math.max(0, Math.floor(y1));
          const w = Math.min(Math.floor(x2 - x1), streamW - x);
          const h = Math.min(Math.floor(y2 - y1), streamH - y);
          if (w <= 0 || h <= 0) continue;

          const input = tf.tidy(() => {
            const img        = tf.browser.fromPixels(video);
            const faceTensor = img.slice([y, x, 0], [h, w, 3]);
            const resized    = tf.image.resizeBilinear(faceTensor, [224, 224]);
            return resized.div(255.0).expandDims(0);
          });

          const prediction = maskModelRef.current.predict(input);
          const data       = await prediction.data();
          tf.dispose([input, prediction]);

          const maskScore   = data[0];
          const noMaskScore = data[1];

          if (!predBuffer.current[i]) predBuffer.current[i] = [];
          predBuffer.current[i].push({ mask: maskScore, noMask: noMaskScore });
          if (predBuffer.current[i].length > BUFFER_SIZE) predBuffer.current[i].shift();

          let avg = { mask: 0, noMask: 0 };
          predBuffer.current[i].forEach(p => { avg.mask += p.mask; avg.noMask += p.noMask; });
          avg.mask   /= predBuffer.current[i].length;
          avg.noMask /= predBuffer.current[i].length;

          const noMaskDetected = noMaskScore > maskScore;
          if (noMaskDetected) anyNoMask = true;

          updatedFaces.push({
            id:         i,
            status:     noMaskDetected ? "danger" : "safe",
            label:      noMaskDetected ? "No Mask" : "Mask On",
            confidence: Math.round(Math.max(avg.mask, avg.noMask) * 100),
            left:   x * scaleX,
            top:    y * scaleY,
            width:  w * scaleX,
            height: h * scaleY,
          });
        } catch (_) {}
      }

      if (anyNoMask) {
        if (audioRef.current?.paused) audioRef.current.play().catch(() => {});
      } else {
        if (audioRef.current && !audioRef.current.paused) {
          audioRef.current.pause();
          audioRef.current.currentTime = 0;
        }
      }

      predBuffer.current = predBuffer.current.slice(0, predictions.length);
      setFaces(updatedFaces);
      setStats({
        masked:   updatedFaces.filter(f => f.status === "safe").length,
        unmasked: updatedFaces.filter(f => f.status === "danger").length,
      });

      animRef.current = requestAnimationFrame(detect);
    };

    animRef.current = requestAnimationFrame(detect);
    return () => cancelAnimationFrame(animRef.current);
  }, [phase]);

  // ─── SCREENSHOT ───────────────────────────────────────────────────────────────
  const capture = () => {
    const video = videoRef.current;
    const c     = document.createElement("canvas");
    c.width  = video.videoWidth;
    c.height = video.videoHeight;
    const ctx = c.getContext("2d");
    ctx.drawImage(video, 0, 0);
    faces.forEach(({ left, top, width, height, label, status }) => {
      const sx = left   * (video.videoWidth  / video.clientWidth);
      const sy = top    * (video.videoHeight / video.clientHeight);
      const sw = width  * (video.videoWidth  / video.clientWidth);
      const sh = height * (video.videoHeight / video.clientHeight);
      const color = status === "danger" ? "#ef4444" : "#22c55e";
      ctx.strokeStyle = color; ctx.lineWidth = 3;
      ctx.strokeRect(sx, sy, sw, sh);
      ctx.font = "bold 18px sans-serif";
      const tw = ctx.measureText(label).width;
      ctx.fillStyle = color;
      ctx.fillRect(sx, sy - 28, tw + 16, 26);
      ctx.fillStyle = "#fff";
      ctx.fillText(label, sx + 8, sy - 8);
    });
    const a = document.createElement("a");
    a.download = "mask-detection.png";
    a.href = c.toDataURL();
    a.click();
  };

  // ─── STYLES ───────────────────────────────────────────────────────────────────
  const S = {
    root:          { minHeight: "100vh", background: "#0a0a0f", display: "flex", flexDirection: "column", alignItems: "center", justifyContent: "center", fontFamily: "'DM Sans', sans-serif", color: "#e8e8f0", padding: "24px 16px" },
    badge:         { display: "inline-block", fontSize: "11px", fontWeight: 600, letterSpacing: "0.12em", textTransform: "uppercase", color: "#7c6af7", background: "rgba(124,106,247,0.12)", border: "1px solid rgba(124,106,247,0.25)", borderRadius: "100px", padding: "4px 12px", marginBottom: "12px" },
    h1:            { margin: 0, fontSize: "clamp(24px,5vw,38px)", fontWeight: 700, color: "#f0f0fa", letterSpacing: "-0.02em" },
    sub:           { marginTop: "8px", fontSize: "14px", color: "#6b6b80" },
    card:          { width: "100%", maxWidth: "640px", background: "#13131a", border: "1px solid #1e1e2e", borderRadius: "20px", overflow: "hidden" },
    centerPad:     { padding: "64px 40px", textAlign: "center" },
    spinRing:      (c) => ({ width: "72px", height: "72px", borderRadius: "50%", border: "3px solid #1e1e2e", borderTopColor: c || "#7c6af7", animation: "spin 0.9s linear infinite", margin: "0 auto 28px" }),
    loaderMsg:     { fontSize: "15px", color: "#8888a0", marginBottom: "20px" },
    progressTrack: { height: "4px", background: "#1e1e2e", borderRadius: "4px", overflow: "hidden", maxWidth: "280px", margin: "0 auto" },
    progressBar:   (p) => ({ height: "100%", width: `${p}%`, background: "#7c6af7", borderRadius: "4px", transition: "width 0.4s ease" }),
    iconCircle:    { width: "80px", height: "80px", borderRadius: "50%", background: "rgba(124,106,247,0.12)", border: "1px solid rgba(124,106,247,0.3)", display: "flex", alignItems: "center", justifyContent: "center", margin: "0 auto 24px", fontSize: "32px" },
    btn:           (bg) => ({ display: "inline-flex", alignItems: "center", gap: "10px", background: bg || "#7c6af7", color: "#fff", border: "none", borderRadius: "12px", padding: "14px 32px", fontSize: "16px", fontWeight: 600, cursor: "pointer", marginTop: "8px" }),
    faceBox:       (f) => ({ position: "absolute", left: f.left, top: f.top, width: f.width, height: f.height, border: `2px solid ${f.status === "danger" ? "#ef4444" : "#22c55e"}`, borderRadius: "4px", boxSizing: "border-box", pointerEvents: "none", animation: "fadeIn 0.15s ease" }),
    faceLabel:     (f) => ({ position: "absolute", top: "-32px", left: "-2px", display: "inline-flex", alignItems: "center", gap: "6px", background: f.status === "danger" ? "#ef4444" : "#22c55e", color: "#fff", fontSize: "12px", fontWeight: 700, padding: "4px 10px", borderRadius: "6px", whiteSpace: "nowrap", boxShadow: "0 2px 8px rgba(0,0,0,0.5)" }),
    dot:           (pulse) => ({ width: "7px", height: "7px", borderRadius: "50%", background: "#fff", opacity: 0.85, animation: pulse ? "pulse 1s ease-in-out infinite" : "none", display: "inline-block" }),
    hud:           (side) => ({ position: "absolute", top: "12px", [side]: "12px", display: "flex", alignItems: "center", gap: "6px", background: "rgba(0,0,0,0.6)", borderRadius: "100px", padding: "5px 10px", fontSize: "12px", color: "#f0f0fa", fontWeight: 600 }),
    statBar:       { display: "flex", alignItems: "center", justifyContent: "space-between", padding: "14px 20px", borderTop: "1px solid #1e1e2e", gap: "12px", flexWrap: "wrap" },
    statItem:      { display: "flex", flexDirection: "column", alignItems: "center", gap: "2px", minWidth: "60px" },
    statNum:       (c) => ({ fontSize: "20px", fontWeight: 700, color: c || "#f0f0fa", lineHeight: 1 }),
    statLabel:     { fontSize: "11px", color: "#4e4e60", letterSpacing: "0.06em", textTransform: "uppercase" },
    divider:       { width: "1px", height: "32px", background: "#1e1e2e" },
    capBtn:        { display: "inline-flex", alignItems: "center", gap: "6px", background: "transparent", color: "#8888a0", border: "1px solid #2a2a3a", borderRadius: "8px", padding: "8px 14px", fontSize: "13px", cursor: "pointer" },
    errorBox:      { background: "rgba(239,68,68,0.08)", border: "1px solid rgba(239,68,68,0.2)", borderRadius: "12px", padding: "16px 20px", marginBottom: "20px", textAlign: "left" },
    errorMain:     { fontSize: "14px", color: "#fca5a5", margin: "0 0 6px", lineHeight: 1.6 },
    errorDebug:    { fontSize: "11px", color: "#7a3535", fontFamily: "monospace", margin: 0 },
    fixBox:        { textAlign: "left", background: "#0f0f18", border: "1px solid #1e1e2e", borderRadius: "10px", padding: "14px 18px", marginBottom: "20px", fontSize: "13px", color: "#6b6b80", lineHeight: 1.9 },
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
          <h1 style={S.h1}>Mask Detector</h1>
          <p style={S.sub}>On-device detection — no data leaves your browser</p>
        </div>

        <div style={S.card}>

          {/* ✅ VIDEO always in DOM — just hidden until LIVE */}
          {/* This is the root fix: videoRef.current is never null when startCamera runs */}
          <div
            ref={containerRef}
            style={{
              position: "relative",
              background: "#000",
              display: isLive ? "block" : "none", // ← hide/show, never unmount
            }}
          >
            <video
              ref={videoRef}
              style={{ width: "100%", display: "block" }}
              playsInline
              muted
              autoPlay
            />

            {/* Face overlays */}
            {faces.map((f) => (
              <div key={f.id} style={S.faceBox(f)}>
                <div style={S.faceLabel(f)}>
                  <span style={S.dot(f.status === "danger")} />
                  {f.label}
                  <span style={{ opacity: 0.75, fontWeight: 500 }}>{f.confidence}%</span>
                </div>
              </div>
            ))}

            {/* HUD */}
            <div style={S.hud("left")}>
              <span style={{ ...S.dot(true), background: "#ef4444" }} />
              LIVE
            </div>
            {faces.length > 0 && (
              <div style={S.hud("right")}>
                {faces.length} face{faces.length !== 1 ? "s" : ""}
              </div>
            )}
          </div>

          {/* Stat bar — only when live */}
          {isLive && (
            <div style={S.statBar}>
              <div style={S.statItem}>
                <span style={S.statNum()}>{faces.length}</span>
                <span style={S.statLabel}>Detected</span>
              </div>
              <div style={S.divider} />
              <div style={S.statItem}>
                <span style={S.statNum("#22c55e")}>{stats.masked}</span>
                <span style={S.statLabel}>Masked</span>
              </div>
              <div style={S.divider} />
              <div style={S.statItem}>
                <span style={S.statNum("#ef4444")}>{stats.unmasked}</span>
                <span style={S.statLabel}>No Mask</span>
              </div>
              <div style={{ flex: 1 }} />
              <button className="cap-btn" style={S.capBtn} onClick={capture}>
                <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                  <path d="M23 19a2 2 0 0 1-2 2H3a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2h4l2-3h6l2 3h4a2 2 0 0 1 2 2z"/>
                  <circle cx="12" cy="13" r="4"/>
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
                  <circle cx="12" cy="12" r="10" stroke="rgba(255,255,255,0.4)" strokeWidth="1.5"/>
                  <circle cx="12" cy="12" r="4" fill="white"/>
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