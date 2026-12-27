export const api = async (url: string, opt?: RequestInit) => {
  let r: Response;
  try {
    r = await fetch("/api" + url, opt);
  } catch {
    throw new Error("Cannot reach SportIQ backend on port 8001.");
  }
  if (!r.ok) {
    const body = await r.json().catch(() => ({}));
    throw new Error(body.detail || r.statusText || `HTTP ${r.status}`);
  }
  return r.json();
};

export const fmt = (s: number) => {
  const sec = Math.max(0, Number.isFinite(s) ? s : 0);
  return `${Math.floor(sec / 60)}:${String(Math.floor(sec % 60)).padStart(2, "0")}`;
};

export const card = "rounded-xl border border-zinc-800/90 bg-zinc-900/80 p-4 shadow-sm";
export const btn =
  "inline-flex items-center gap-1.5 rounded-lg border border-zinc-700/80 bg-zinc-900 px-2.5 py-1.5 text-xs font-medium text-zinc-200 transition hover:border-zinc-600 hover:bg-zinc-800 disabled:cursor-not-allowed disabled:opacity-45";
export const btnPrimary =
  "inline-flex items-center gap-1.5 rounded-lg bg-emerald-500 px-3 py-1.5 text-xs font-semibold text-zinc-950 transition hover:bg-emerald-400 disabled:cursor-not-allowed disabled:opacity-45";

export const tierBadge = (tier: string) => {
  switch (tier) {
    case "detected":
      return "border-emerald-500/40 bg-emerald-500/10 text-emerald-300";
    case "estimated":
      return "border-sky-500/40 bg-sky-500/10 text-sky-300";
    case "derived":
      return "border-amber-500/40 bg-amber-500/10 text-amber-300";
    default:
      return "border-zinc-700 bg-zinc-800/80 text-zinc-400";
  }
};

export const teamColorHex = (team: string, teamColors?: Record<string, string>) => {
  if (team === "team_a") return teamColors?.team_a || "#f8fafc";
  if (team === "team_b") return teamColors?.team_b || "#ef4444";
  if (team === "official_gk") return "#facc15";
  if (team === "near_player") return "#38bdf8";
  if (team === "far_player") return "#4ade80";
  return "#a1a1aa";
};
