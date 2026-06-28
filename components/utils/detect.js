import * as ort from "onnxruntime-web";

const MODEL_SIZE = 640;
const SCORE_THRESHOLD = 0.1;
const IOU_THRESHOLD = 0.2;

const letterbox = (video, size = 640) => {
  const canvas = document.createElement("canvas");
  const ctx = canvas.getContext("2d");

  const vw = video.videoWidth;
  const vh = video.videoHeight;

  const scale = Math.min(size / vw, size / vh);
  const nw = Math.round(vw * scale);
  const nh = Math.round(vh * scale);

  const dx = Math.round((size - nw) / 2);
  const dy = Math.round((size - nh) / 2);

  canvas.width = size;
  canvas.height = size;

  ctx.fillStyle = "#000";
  ctx.fillRect(0, 0, size, size);
  ctx.drawImage(video, dx, dy, nw, nh);

  const img = ctx.getImageData(0, 0, size, size).data;
  const input = new Float32Array(3 * size * size);

  for (let i = 0; i < size * size; i++) {
    input[i] = img[i * 4] / 255;
    input[i + size * size] = img[i * 4 + 1] / 255;
    input[i + 2 * size * size] = img[i * 4 + 2] / 255;
  }

  return { input, scale, dx, dy, vw, vh };
};

const iou = (a, b) => {
  const x1 = Math.max(a.x1, b.x1);
  const y1 = Math.max(a.y1, b.y1);
  const x2 = Math.min(a.x2, b.x2);
  const y2 = Math.min(a.y2, b.y2);

  const inter = Math.max(0, x2 - x1) * Math.max(0, y2 - y1);
  const union =
    (a.x2 - a.x1) * (a.y2 - a.y1) +
    (b.x2 - b.x1) * (b.y2 - b.y1) -
    inter;

  return union <= 0 ? 0 : inter / union;
};

const nms = (boxes) => {
  const sorted = [...boxes].sort((a, b) => b.score - a.score);
  const out = [];

  while (sorted.length) {
    const first = sorted.shift();
    out.push(first);

    for (let i = sorted.length - 1; i >= 0; i--) {
      if (
        first.classId === sorted[i].classId &&
        iou(first, sorted[i]) > IOU_THRESHOLD
      ) {
        sorted.splice(i, 1);
      }
    }
  }

  return out;
};

const postprocess = (output, meta) => {
  const { dims, data } = output;

  const numPreds = dims[2];
  const numClasses = dims[1] - 4;

  const { scale, dx, dy, vw, vh } = meta;

  const boxes = [];

  for (let i = 0; i < numPreds; i++) {
    let bestScore = -1;
    let classId = -1;

    for (let c = 0; c < numClasses; c++) {
      const s = data[(4 + c) * numPreds + i];
      if (s > bestScore) {
        bestScore = s;
        classId = c;
      }
    }

    if (bestScore < SCORE_THRESHOLD) continue;

    const cx = data[i];
    const cy = data[numPreds + i];
    const w = data[2 * numPreds + i];
    const h = data[3 * numPreds + i];

    const x1 = (cx - w / 2 - dx) / scale;
    const y1 = (cy - h / 2 - dy) / scale;
    const x2 = (cx + w / 2 - dx) / scale;
    const y2 = (cy + h / 2 - dy) / scale;

    boxes.push({
      x1,
      y1,
      x2,
      y2,
      w: x2 - x1,
      h: y2 - y1,
      score: bestScore,
      classId,
    });
  }

  return nms(boxes);
};

export const detect = async ({
  videoRef,
  animRef,
  onnxSessionRef,
  setFaces,
  setStats,
  audioRef,
  runningRef,
}) => {
  if (!runningRef.current) return;

  const video = videoRef.current;

  if (!video || video.videoWidth === 0) {
    animRef.current = requestAnimationFrame(() =>
      detect({
        videoRef,
        animRef,
        onnxSessionRef,
        setFaces,
        setStats,
        audioRef,
        runningRef,
      })
    );
    return;
  }

  try {
    const meta = letterbox(video);

    const tensor = new ort.Tensor(
      "float32",
      meta.input,
      [1, 3, MODEL_SIZE, MODEL_SIZE]
    );

    const results = await onnxSessionRef.current.run({
      [onnxSessionRef.current.inputNames[0]]: tensor,
    });

    const detections = postprocess(
      results[onnxSessionRef.current.outputNames[0]],
      meta
    );

    const faces = detections.map((d, i) => ({
      id: i,
      status: d.classId === 1 ? "safe" : "danger",
      label: d.classId === 1 ? "Mask" : "No Mask",
      confidence: Math.round(d.score * 100),
      left: d.x1,
      top: d.y1,
      width: d.w,
      height: d.h,
    }));

    setFaces(faces);

    const masked = faces.filter(f => f.status === "safe").length;
    const unmasked = faces.length - masked;

    setStats({ masked, unmasked });

    if (unmasked > 0) {
      if (audioRef.current?.paused) {
        audioRef.current.play().catch(() => {});
      }
    } else {
      if (audioRef.current && !audioRef.current.paused) {
        audioRef.current.pause();
        audioRef.current.currentTime = 0;
      }
    }

  } catch (err) {
    console.error("Detection error:", err);
  }

  animRef.current = requestAnimationFrame(() =>
    detect({
      videoRef,
      animRef,
      onnxSessionRef,
      setFaces,
      setStats,
      audioRef,
      runningRef,
    })
  );
};