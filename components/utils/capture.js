export const capture = ({ videoRef, faces }) => {
  const video = videoRef?.current;
  if (!video || video.videoWidth === 0) return;

  const canvas = document.createElement("canvas");
  canvas.width = video.videoWidth;
  canvas.height = video.videoHeight;

  const ctx = canvas.getContext("2d");
  if (!ctx) return;

  ctx.drawImage(video, 0, 0);

  faces.forEach(({ left, top, width, height, label, status }) => {
    const sx = left;
    const sy = top;
    const sw = width;
    const sh = height;

    const color = status === "danger" ? "#ef4444" : "#22c55e";

    ctx.strokeStyle = color;
    ctx.lineWidth = 3;
    ctx.strokeRect(sx, sy, sw, sh);

    ctx.font = "bold 18px sans-serif";
    const textWidth = ctx.measureText(label).width;

    const textY = sy > 30 ? sy - 28 : sy + 5;

    ctx.fillStyle = color;
    ctx.fillRect(sx, textY, textWidth + 16, 24);

    ctx.fillStyle = "#fff";
    ctx.fillText(label, sx + 8, textY + 4);
  });

  const filename = `mask-detection-${Date.now()}.png`;

  const link = document.createElement("a");
  link.download = filename;
  link.href = canvas.toDataURL("image/png", 1.0);
  link.click();
};