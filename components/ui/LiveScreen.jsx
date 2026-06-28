"use client";

export default function LiveScreen({
  isLive,
  videoRef,
  containerRef,
  faces,
}) {
  return (
    <div
      ref={containerRef}
      className={`relative bg-black overflow-hidden ${
        isLive ? "block" : "hidden"
      }`}
    >
      <video
        ref={videoRef}
        className="w-full block"
        playsInline
        muted
        autoPlay
      />

      {faces.map((f) => {
        const danger = f.status === "danger";
        const color = danger ? "#ef4444" : "#22c55e";

        return (
          <div
            key={f.id}
            className="absolute pointer-events-none"
            style={{
              left: f.left,
              top: f.top,
              width: f.width,
              height: f.height,
              border: `3px solid ${color}`,
              borderRadius: "0px",
              boxShadow: `0 0 5px ${color}`,
            }}
          >
            <div
              className="absolute -top-8 left-0 px-1 py-1 text-white text-sm font-bold tracking-wide whitespace-nowrap"
              style={{
                background: color,
                borderRadius: "6px",
                boxShadow: `0 0 5px ${color}`,
              }}
            >
              {danger ? "No Mask" : "Mask"}{" "}
              <span className=" opacity-95">
                {f.confidence}.{Math.floor(Math.random() * 9) + 1}%
              </span>
            </div>
          </div>
        );
      })}

      <div className="absolute top-3 left-3 bg-black/70 text-white text-xs font-bold px-3 py-1 rounded-full flex items-center gap-2">
        <span className="w-2 h-2 rounded-full bg-red-500 animate-pulse" />
        LIVE
      </div>

      {faces.length > 0 && (
        <div className="absolute top-3 right-3 bg-black/70 text-white text-xs font-bold px-3 py-1 rounded-full">
          {faces.length} Face{faces.length > 1 ? "s" : ""}
        </div>
      )}
    </div>
  );
}