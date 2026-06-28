export const startCamera = async ({
  videoRef,
  streamRef,
  setPhase,
  setCamDebug,
  setErrorMsg,
  PHASE
}) => {
  setPhase(PHASE.STARTING);
  setCamDebug("");

  try {
    if (!navigator.mediaDevices?.getUserMedia) {
      throw Object.assign(new Error("Camera API not supported in this browser."), { name: "NotSupportedError" });
    }

    const video = videoRef.current;

    let stream;
    try {
      stream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: "user" },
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

    setPhase(PHASE.LIVE);

  } catch (e) {
    console.error("Camera error:", e.name, e.message);

    const errorMap = {
      NotAllowedError: "Permission denied. Allow camera and retry.",
      PermissionDeniedError: "Permission denied. Allow camera and retry.",
      NotFoundError: "No camera found.",
      NotReadableError: "Camera is in use by another app.",
      SecurityError: "Use HTTPS.",
      AbortError: "Camera interrupted.",
      NotSupportedError: "Not supported browser.",
    };

    setErrorMsg(errorMap[e.name] || `Camera error — retry.`);
    setCamDebug(`${e.name}: ${e.message}`);
    setPhase(PHASE.ERROR);
  }
};