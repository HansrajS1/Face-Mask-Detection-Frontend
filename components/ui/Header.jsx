export default function Header() {
  return (
    <div className="text-center mb-8">
      <div className="inline-block text-[11px] font-semibold tracking-[0.12em] uppercase text-violet-400 bg-violet-500/10 border border-violet-500/25 rounded-full px-3 py-1 mb-3">
        AI Vision · Real-time
      </div>

      <h1 className="text-3xl md:text-4xl font-bold text-zinc-100 tracking-tight">
       Face Mask Detection Using CNN and Real-Time
      </h1>

      <p className="mt-2 text-sm text-zinc-500">
        On-device detection — no data leaves your browser
      </p>
    </div>
  );
}