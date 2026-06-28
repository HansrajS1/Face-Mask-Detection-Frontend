export default function StatsBar({
  faces,
  stats,
  capture,
}) {
  return (
    <div className="flex items-center justify-between gap-3 flex-wrap px-5 py-4 border-t border-zinc-800">
      <div className="text-center min-w-[60px]">
        <p className="text-xl font-bold text-white">
          {faces.length}
        </p>
        <p className="text-[11px] uppercase tracking-wider text-zinc-500">
          Detected
        </p>
      </div>

      <div className="w-px h-8 bg-zinc-800" />

      <div className="text-center min-w-[60px]">
        <p className="text-xl font-bold text-emerald-500">
          {stats.masked}
        </p>
        <p className="text-[11px] uppercase tracking-wider text-zinc-500">
          Masked
        </p>
      </div>

      <div className="w-px h-8 bg-zinc-800" />

      <div className="text-center min-w-[60px]">
        <p className="text-xl font-bold text-red-500">
          {stats.unmasked}
        </p>
        <p className="text-[11px] uppercase tracking-wider text-zinc-500">
          No Mask
        </p>
      </div>

      <div className="flex-1" />

      <button
        onClick={capture}
        className="border border-zinc-700 text-zinc-400 hover:text-white hover:border-zinc-500 transition px-4 py-2 rounded-lg text-sm"
      >
        Capture
      </button>
    </div>
  );
}