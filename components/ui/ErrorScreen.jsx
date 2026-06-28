export default function ErrorScreen({
  errorMsg,
  camDebug,
  retry,
}) {
  return (
    <div className="px-10 py-16 text-center">
      <div className="text-4xl mb-5">🚫</div>

      <div className="bg-red-500/10 border border-red-500/20 rounded-xl p-4 text-left mb-5">
        <p className="text-sm text-red-300 mb-2">
          {errorMsg}
        </p>

        {camDebug && (
          <p className="text-xs text-red-700 font-mono">
            {camDebug}
          </p>
        )}
      </div>

      <div className="bg-zinc-900 border border-zinc-800 rounded-xl p-4 text-left text-sm text-zinc-500 leading-7 mb-5">
        <strong className="block text-zinc-300 mb-1">
          How to fix:
        </strong>

        1. Click the 🔒 lock icon in address bar <br />
        2. Allow Camera permission <br />
        3. Click Retry
      </div>

      <button
        onClick={retry}
        className="bg-violet-500 hover:brightness-110 active:scale-95 transition px-8 py-3 rounded-xl text-white font-semibold"
      >
        ↺ Retry
      </button>
    </div>
  );
}