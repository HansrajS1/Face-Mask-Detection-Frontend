export default function Loader({
  loadMsg,
  loadPct,
}) {
  const showProgress =
    loadPct !== undefined &&
    loadPct !== null;

  const isCameraLoading =
    loadMsg === "Connecting to camera...";

  return (
    <div className="px-10 py-16 text-center">
      <div
        className={`w-[72px] h-[72px] rounded-full border-[3px] border-zinc-800 animate-spin mx-auto mb-7 ${
          isCameraLoading
            ? "border-t-emerald-500"
            : "border-t-violet-500"
        }`}
      />

      <p className="text-[15px] text-zinc-400 mb-5">
        {loadMsg}
      </p>

      {showProgress && (
        <>
          <div className="h-1 bg-zinc-800 rounded max-w-[280px] mx-auto overflow-hidden">
            <div
              className="h-full bg-violet-500 rounded transition-all duration-300"
              style={{ width: `${loadPct}%` }}
            />
          </div>

          <p className="text-xs text-zinc-700 mt-2">
            {loadPct}%
          </p>
        </>
      )}
    </div>
  );
}