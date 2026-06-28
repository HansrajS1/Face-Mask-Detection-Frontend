"use client";
import { useEffect, useRef, useState } from "react";
import * as tf from "@tensorflow/tfjs";
import "@tensorflow/tfjs-backend-webgl";
import * as blazeface from "@tensorflow-models/blazeface";
import * as ort from "onnxruntime-web";

import { startCamera } from "./utils/camera";
import { detect } from "./utils/detect";
import { capture } from "./utils/capture";

import Header from "./ui/Header";
import Loader from "./ui/Loader";
import ReadyScreen from "./ui/ReadyScreen";
import LiveScreen from "./ui/LiveScreen";
import StatsBar from "./ui/StatsBar";
import ErrorScreen from "./ui/ErrorScreen";

const PHASE = {
  BOOT: "boot",
  READY: "ready",
  STARTING: "starting",
  LIVE: "live",
  ERROR: "error",
};

export default function ProMaskDetector() {
  const videoRef = useRef(null);
  const containerRef = useRef(null);
  const audioRef = useRef(null);
  const animRef = useRef(null);
  const runningRef = useRef(false);
  const predBuffer = useRef([]);

  const faceModelRef = useRef(null);
  const onnxSessionRef = useRef(null); 
  const streamRef = useRef(null);

  const BUFFER_SIZE = 5;

  const [phase, setPhase] = useState(PHASE.BOOT);
  const [loadMsg, setLoadMsg] = useState("Initialising AI engine…");
  const [loadPct, setLoadPct] = useState(0);

  const [faces, setFaces] = useState([]);
  const [stats, setStats] = useState({
    masked: 0,
    unmasked: 0,
  });

  const [errorMsg, setErrorMsg] = useState("");
  const [camDebug, setCamDebug] = useState("");

  useEffect(() => {
    let mounted = true;

    async function loadModels() {
      try {
        setLoadMsg("Loading AI backend…");
        setLoadPct(10);

        await tf.setBackend("webgl");
        await tf.ready();

        if (!mounted) return;

        setLoadMsg("Loading face detector…");
        setLoadPct(40);
        faceModelRef.current = await blazeface.load();

        if (!mounted) return;

        setLoadMsg("Loading mask model…");
        setLoadPct(75);

        ort.env.wasm.wasmPaths =
          "https://cdn.jsdelivr.net/npm/onnxruntime-web/dist/";

        onnxSessionRef.current = await ort.InferenceSession.create(
          "/mask.onnx",
          { executionProviders: ["wasm"] }
        );

        if (!mounted) return;

        setLoadMsg("Ready!");
        setLoadPct(100);

        setTimeout(() => {
          if (mounted) setPhase(PHASE.READY);
        }, 400);

      } catch (err) {
        console.error(err);
        if (!mounted) return;

        setErrorMsg(`Model failed to load: ${err.message}`);
        setPhase(PHASE.ERROR);
      }
    }

    loadModels();

    return () => {
      mounted = false;
    };
  }, []);

  useEffect(() => {
    if (phase !== PHASE.LIVE) return;

    runningRef.current = true;

    detect({
      videoRef,
      animRef,
      onnxSessionRef,
      setFaces,
      setStats,
      audioRef,
      runningRef,
    });
    return () => {
      runningRef.current = false;
      cancelAnimationFrame(animRef.current);
    };
  }, [phase]);

  const handleStartCamera = () => {
    predBuffer.current = [];
    setFaces([]);
    setStats({ masked: 0, unmasked: 0 });
    setErrorMsg("");
    setCamDebug("");

    startCamera({
      videoRef,
      streamRef,
      setPhase,
      setCamDebug,
      setErrorMsg,
      PHASE,
    });
  };

  useEffect(() => {
    return () => {
      runningRef.current = false;
      cancelAnimationFrame(animRef.current);
      streamRef.current?.getTracks().forEach((t) => t.stop());
    };
  }, []);

  const isLive = phase === PHASE.LIVE;

  return (
    <div className="min-h-screen bg-[#0a0a0f] text-white flex flex-col items-center justify-center px-4 py-6">

      <Header />

      <div className="w-full max-w-[640px] bg-[#13131a] border border-[#1e1e2e] rounded-2xl overflow-hidden">

        <LiveScreen
          isLive={isLive}
          faces={faces}
          videoRef={videoRef}
          containerRef={containerRef}
        />

        {isLive && (
          <StatsBar
            faces={faces}
            stats={stats}
            capture={() => capture({ videoRef, faces })}
          />
        )}

        {phase === PHASE.BOOT && (
          <Loader loadMsg={loadMsg} loadPct={loadPct} />
        )}

        {phase === PHASE.READY && (
          <ReadyScreen startCamera={handleStartCamera} />
        )}

        {phase === PHASE.STARTING && (
          <Loader loadMsg="Connecting to camera..." />
        )}

        {phase === PHASE.ERROR && (
          <ErrorScreen
            errorMsg={errorMsg}
            camDebug={camDebug}
            retry={handleStartCamera}
          />
        )}
      </div>

      <p className="mt-5 text-xs text-[#2e2e40] text-center">
        Designed and Developed by Hans Raj, Deepak, and Naveen
      </p>

      <audio ref={audioRef} src="/alert.mp3" />
    </div>
  );
}