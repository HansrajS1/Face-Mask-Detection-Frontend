export default function ReadyScreen({ startCamera }) {
  return (
    <div className="px-10 py-16 text-center">
      <div className="w-20 h-20 rounded-full bg-violet-500/10 border border-violet-500/30 flex items-center justify-center text-3xl mx-auto mb-6">
        😷
      </div>

      <h2 className="text-xl font-bold text-zinc-100 mb-2">
        Models Ready
      </h2>

      <p className="text-sm text-zinc-500 mb-7">
        Your camera stays local — nothing is uploaded or stored.
      </p>

      <button
        onClick={startCamera}
        className="bg-violet-500 hover:brightness-110 active:scale-95 transition px-8 py-3 rounded-xl text-white font-semibold inline-flex items-center gap-2"
      >
        Start Camera
      </button>
    </div>
  );
}