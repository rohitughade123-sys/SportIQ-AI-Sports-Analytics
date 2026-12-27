import { useEffect, useMemo, useRef, useState } from "react";
import { AlertCircle, ArrowUpDown, Download, Flame, Info, SlidersHorizontal, Users } from "lucide-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { api, btn, card, fmt, tierBadge } from "../../api";
import PitchMapSVG from "./PitchMapSVG";

interface Props {
  vid: string;
  summary: any;
  events: any[];
  onSeek: (t: number) => void;
  onHeatFilter: (team: string, tid: number | null) => void;
  heatTeam: string;
  heatTid: number | null;
  selectedTid?: number | null;
  onSelectPlayer?: (tid: number | null) => void;
  onPlayersLoaded?: (players: any[]) => void;
}

export default function FootballDashboard({
  vid,
  summary,
  events,
  onSeek,
  onHeatFilter,
  selectedTid = null,
  onSelectPlayer,
  onPlayersLoaded,
}: Props) {
  const [stats, setStats] = useState<any>(null);
  const [teamFilter, setTeamFilter] = useState("all");
  const [sortBy, setSortBy] = useState<"distance_m" | "avg_speed_kmh" | "peak_speed_kmh" | "moving_pct">("distance_m");
  const [localSelTid, setLocalSelTid] = useState<number | null>(null);
  const selTid = selectedTid ?? localSelTid;
  const setSelTid = (tid: number | null) => {
    setLocalSelTid(tid);
    onSelectPlayer?.(tid);
  };
  const [cmpTid, setCmpTid] = useState<number | null>(null);
  const [heatMode, setHeatMode] = useState<"team_a" | "team_b" | "player" | "compare">("team_a");
  const [pitchLen, setPitchLen] = useState(105);
  const [pitchWid, setPitchWid] = useState(68);
  const [calBusy, setCalBusy] = useState(false);
  const heatmapRef = useRef<HTMLDivElement>(null);

  const loadStats = (len = 105, wid = 68) =>
    api(`/videos/${vid}/football/stats?pitch_length_m=${len}&pitch_width_m=${wid}`)
      .then((d) => {
        setStats(d);
        onPlayersLoaded?.(d.players || []);
        if (d.players?.length > 0) setLocalSelTid((prev) => prev ?? d.players[0].tid);
        if (d.players?.length > 1) setCmpTid((prev) => prev ?? d.players[1].tid);
      })
      .catch(() => {});

  useEffect(() => {
    setStats(null);
    setLocalSelTid(null);
    setCmpTid(null);
    loadStats(105, 68);
  }, [vid]);

  const recalibrate = () => {
    setCalBusy(true);
    api(`/videos/${vid}/football/calibration`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ pitch_length_m: pitchLen, pitch_width_m: pitchWid }),
    })
      .then(() => loadStats(pitchLen, pitchWid))
      .finally(() => setCalBusy(false));
  };

  const players: any[] = stats?.players || [];
  const filteredPlayers = useMemo(() => {
    const base = teamFilter === "all" ? players : players.filter((p) => p.team === teamFilter);
    return [...base].sort((a, b) => (b[sortBy] || 0) - (a[sortBy] || 0));
  }, [players, teamFilter, sortBy]);

  if (!summary || summary.sport !== "football") return null;
  const colors = summary.team_colors || { team_a: "#f8fafc", team_b: "#334155" };
  const cal = stats?.calibration || {};
  const tactics = stats?.team_tactics || {};
  const ballProx = stats?.ball_proximity || {};
  const thresh = stats?.thresholds_kmh || { walking_max: 7, jogging_max: 14, running_max: 20 };
  const selPlayer = players.find((p) => p.tid === selTid) || null;
  const cmpPlayer = players.find((p) => p.tid === cmpTid) || null;

  const activeHeatPts: ([number, number] | [number, number, number])[] =
    heatMode === "player" && selPlayer
      ? selPlayer.heat_points || []
      : stats?.heatmaps?.[heatMode] || [];

  const activeHeatLabel =
    heatMode === "player" && selPlayer
      ? `Player #${selPlayer.tid} (${selPlayer.team === "team_a" ? "Team A" : "Team B"}) — Smooth Density Heatmap`
      : heatMode === "team_a"
      ? "Team A — Smooth Tactical Density Heatmap"
      : "Team B — Smooth Tactical Density Heatmap";

  const focusHeatmap = (mode: "team_a" | "team_b" | "player" | "compare") => {
    setHeatMode(mode);
    if (mode === "player" && selPlayer) onHeatFilter("", selPlayer.tid);
    else if (mode === "team_a") onHeatFilter("team_a", null);
    else if (mode === "team_b") onHeatFilter("team_b", null);
    heatmapRef.current?.scrollIntoView({ behavior: "smooth", block: "center" });
  };

  const topDistChart = filteredPlayers.slice(0, 10).map((p) => ({
    name: `#${p.tid}`,
    distance_m: p.distance_m,
    avg_speed: p.avg_speed_kmh,
  }));

  const zoneDistChart = selPlayer
    ? [
        { zone: "Walking (<7)", sec: selPlayer.zone_times_s?.walking || 0 },
        { zone: "Jogging (7–14)", sec: selPlayer.zone_times_s?.jogging || 0 },
        { zone: "Running (14–20)", sec: selPlayer.zone_times_s?.running || 0 },
        { zone: "High-Int (20+)", sec: selPlayer.zone_times_s?.high_intensity || 0 },
      ]
    : [];

  return (
    <div className="space-y-4">
      {/* Calibration Status & Pitch Dimension Override */}
      <div className={`${card} flex flex-wrap items-center justify-between gap-3`}>
        <div className="space-y-1">
          <div className="flex flex-wrap items-center gap-2">
            <span className="text-xs font-semibold uppercase tracking-wide text-zinc-200">
              Pitch Calibration:
            </span>
            <span
              className={`rounded-full border px-2 py-0.5 text-[10px] font-semibold uppercase ${tierBadge(
                cal.status === "calibrated" ? "detected" : cal.status === "approximate" ? "estimated" : "unavailable"
              )}`}
            >
              {cal.status || "Loading…"} ({Math.round((cal.confidence || 0) * 100)}% conf)
            </span>
            {cal.keyframes_calibrated > 0 && (
              <span className="text-[11px] text-zinc-400">
                {cal.keyframes_calibrated}/{cal.keyframes_sampled} keyframes · {cal.circle_keyframes || 0} with centre circle
              </span>
            )}
          </div>
          <div className="text-[11px] text-zinc-400">{cal.assumptions}</div>
        </div>

        <div className="flex flex-wrap items-center gap-2 text-xs">
          <SlidersHorizontal size={13} className="text-zinc-500" />
          <label className="text-zinc-400">
            L(m):{" "}
            <input
              type="number"
              className="w-14 rounded border border-zinc-700 bg-zinc-950 px-1.5 py-0.5 text-zinc-100"
              value={pitchLen}
              onChange={(e) => setPitchLen(+e.target.value)}
            />
          </label>
          <label className="text-zinc-400">
            W(m):{" "}
            <input
              type="number"
              className="w-14 rounded border border-zinc-700 bg-zinc-950 px-1.5 py-0.5 text-zinc-100"
              value={pitchWid}
              onChange={(e) => setPitchWid(+e.target.value)}
            />
          </label>
          <button className={btn} disabled={calBusy} onClick={recalibrate}>
            {calBusy ? "Calibrating…" : "Recalibrate"}
          </button>
          <a className={btn} href={`/api/videos/${vid}/report?format=json`}>
            <Download size={12} /> JSON
          </a>
        </div>
      </div>

      {/* Team-Level Real-World KPIs */}
      <div className="grid grid-cols-2 gap-3 lg:grid-cols-4">
        <div className={card}>
          <div className="text-[11px] uppercase text-zinc-500">Avg Active / Frame</div>
          <div className="mt-1 text-2xl font-semibold text-zinc-100">
            <span className="text-blue-400">{stats?.avg_active_per_frame?.team_a ?? 0}</span>{" "}
            <span className="text-zinc-600">/</span>{" "}
            <span className="text-yellow-400">{stats?.avg_active_per_frame?.team_b ?? 0}</span>
          </div>
          <div className="mt-0.5 text-[11px] text-zinc-400">
            Team A / B visible (peak {stats?.peak_active_per_frame?.total ?? 0})
          </div>
          <div className="mt-1 border-t border-zinc-800/80 pt-1 text-[10px] text-zinc-500">
            Unique track IDs across clip: A {stats?.unique_counts?.team_a ?? tactics.team_a?.active_players ?? 0} / B {stats?.unique_counts?.team_b ?? tactics.team_b?.active_players ?? 0} ({stats?.excluded_non_playing ?? 0} staff/short excl.)
          </div>
        </div>
        <div className={card}>
          <div className="text-[11px] uppercase text-zinc-500">Team Total Distance</div>
          <div className="mt-1 text-2xl font-semibold text-emerald-400">
            {Math.round(tactics.team_a?.total_distance_m || 0)}m{" "}
            <span className="text-zinc-600">/</span>{" "}
            {Math.round(tactics.team_b?.total_distance_m || 0)}m
          </div>
          <div className="mt-0.5 text-[11px] text-sky-400">Estimated (FIFA {pitchLen}×{pitchWid}m)</div>
        </div>
        <div className={card}>
          <div className="text-[11px] uppercase text-zinc-500">Avg Team Speed</div>
          <div className="mt-1 text-2xl font-semibold text-zinc-100">
            {tactics.team_a?.avg_speed_kmh ?? 0}{" "}
            <span className="text-sm font-normal text-zinc-500">km/h</span>
          </div>
          <div className="mt-0.5 text-[11px] text-zinc-400">
            Team B: {tactics.team_b?.avg_speed_kmh ?? 0} km/h
          </div>
        </div>
        <div className={card}>
          <div className="text-[11px] uppercase text-zinc-500">Avg Teammate Spacing</div>
          <div className="mt-1 text-2xl font-semibold text-amber-300">
            {tactics.team_a?.avg_spacing_m ?? "—"} m{" "}
            <span className="text-zinc-600">/</span>{" "}
            {tactics.team_b?.avg_spacing_m ?? "—"} m
          </div>
          <div className="mt-0.5 text-[11px] text-zinc-400">Team A / Team B compactness</div>
        </div>
      </div>

      {/* Interactive Calibrated 2D Football Pitch Heatmap (FIXED!) */}
      <div ref={heatmapRef} className={card}>
        <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
          <div className="flex flex-wrap items-center gap-2">
            <Flame size={15} className="text-amber-400" />
            <span className="text-xs font-semibold uppercase tracking-wide text-zinc-200">
              Calibrated 2D Pitch Heatmap ({cal.pitch_length_m || 105}×{cal.pitch_width_m || 68} m)
            </span>
          </div>
          <div className="flex flex-wrap gap-1.5">
            <button
              className={`${btn} ${heatMode === "team_a" ? "border-emerald-500 bg-emerald-500/15 text-emerald-300" : ""}`}
              onClick={() => focusHeatmap("team_a")}
            >
              Team A Heatmap
            </button>
            <button
              className={`${btn} ${heatMode === "team_b" ? "border-emerald-500 bg-emerald-500/15 text-emerald-300" : ""}`}
              onClick={() => focusHeatmap("team_b")}
            >
              Team B Heatmap
            </button>
            <button
              className={`${btn} ${heatMode === "player" ? "border-emerald-500 bg-emerald-500/15 text-emerald-300" : ""}`}
              disabled={!selPlayer}
              onClick={() => focusHeatmap("player")}
            >
              {selPlayer ? `Player #${selPlayer.tid}` : "Select Player"}
            </button>
            <button
              className={`${btn} ${heatMode === "compare" ? "border-emerald-500 bg-emerald-500/15 text-emerald-300" : ""}`}
              disabled={!selPlayer || !cmpPlayer}
              onClick={() => focusHeatmap("compare")}
            >
              Compare Players
            </button>
          </div>
        </div>
        {heatMode === "compare" && selPlayer && cmpPlayer ? (
          <div className="grid gap-4 lg:grid-cols-2">
            <PitchMapSVG
              points={selPlayer.heat_points || []}
              pitchLength={cal.pitch_length_m || 105}
              pitchWidth={cal.pitch_width_m || 68}
              label={`Player #${selPlayer.tid} (${selPlayer.team === "team_a" ? "Team A" : "Team B"})`}
              avgPos={{ x: selPlayer.avg_x_m, y: selPlayer.avg_y_m }}
              accent={selPlayer.team === "team_a" ? "#2563eb" : "#eab308"}
              bandwidthM={3.9}
              compact
            />
            <PitchMapSVG
              points={cmpPlayer.heat_points || []}
              pitchLength={cal.pitch_length_m || 105}
              pitchWidth={cal.pitch_width_m || 68}
              label={`Player #${cmpPlayer.tid} (${cmpPlayer.team === "team_a" ? "Team A" : "Team B"})`}
              avgPos={{ x: cmpPlayer.avg_x_m, y: cmpPlayer.avg_y_m }}
              accent={cmpPlayer.team === "team_a" ? "#2563eb" : "#eab308"}
              bandwidthM={3.9}
              compact
            />
          </div>
        ) : (
          <PitchMapSVG
            points={activeHeatPts}
            pitchLength={cal.pitch_length_m || 105}
            pitchWidth={cal.pitch_width_m || 68}
            label={activeHeatLabel}
            avgPos={heatMode === "player" && selPlayer ? { x: selPlayer.avg_x_m, y: selPlayer.avg_y_m } : null}
            defLine={heatMode !== "player" && heatMode !== "compare" ? tactics[heatMode]?.def_line_m : null}
            attLine={heatMode !== "player" && heatMode !== "compare" ? tactics[heatMode]?.att_line_m : null}
            accent={heatMode === "player" && selPlayer?.team === "team_b" ? "#eab308" : "#2563eb"}
            bandwidthM={heatMode === "player" ? 3.9 : 4.8}
          />
        )}
        <div className="mt-2 flex flex-wrap justify-between gap-2 text-[11px] text-zinc-500">
          <span>Blue dashed = avg defensive line · Rose dashed = avg attacking line</span>
          <span>Time-weighted Gaussian KDE on calibrated foot-point (cx, y2) metres</span>
        </div>
      </div>

      {/* Team Shape & Ball Proximity */}
      <div className="grid gap-3 lg:grid-cols-2">
        <div className={card}>
          <div className="mb-3 flex items-center justify-between">
            <span className="text-xs font-medium uppercase tracking-wide text-zinc-400">
              Team Shape & Tactical Lines (m)
            </span>
            <span className={`rounded-full border px-2 py-0.5 text-[10px] uppercase ${tierBadge("estimated")}`}>
              Estimated
            </span>
          </div>
          <div className="grid grid-cols-2 gap-3 text-xs">
            {(["team_a", "team_b"] as const).map((tm) => {
              const tt = tactics[tm] || {};
              return (
                <div key={tm} className="space-y-1.5 rounded-lg border border-zinc-800 bg-zinc-950/70 p-3">
                  <div className="flex items-center gap-1.5 font-semibold text-zinc-100">
                    <span className="h-2.5 w-2.5 rounded-full border border-zinc-600" style={{ background: colors[tm] }} />
                    {tm === "team_a" ? "Team A" : "Team B"}
                  </div>
                  <div className="flex justify-between text-zinc-400">
                    <span>Team width</span>
                    <span className="font-mono text-zinc-200">{tt.avg_width_m ?? "—"} m</span>
                  </div>
                  <div className="flex justify-between text-zinc-400">
                    <span>Team depth</span>
                    <span className="font-mono text-zinc-200">{tt.avg_depth_m ?? "—"} m</span>
                  </div>
                  <div className="flex justify-between text-zinc-400">
                    <span>Def / Att line</span>
                    <span className="font-mono text-zinc-200">
                      {tt.def_line_m ?? "—"} / {tt.att_line_m ?? "—"} m
                    </span>
                  </div>
                </div>
              );
            })}
          </div>
        </div>

        <div className={card}>
          <div className="mb-2 flex items-center justify-between">
            <span className="text-xs font-medium uppercase tracking-wide text-zinc-400">
              Ball Proximity & Control Proxy
            </span>
            <span className={`rounded-full border px-2 py-0.5 text-[10px] uppercase ${tierBadge(ballProx.available ? "derived" : "unavailable")}`}>
              {ballProx.available ? "Proxy Only" : "Unavailable"}
            </span>
          </div>
          {ballProx.available ? (
            <div className="space-y-3 pt-1">
              <div className="flex h-6 w-full overflow-hidden rounded-full border border-zinc-700">
                <div className="flex items-center justify-center bg-zinc-100 text-[11px] font-bold text-zinc-950" style={{ width: `${ballProx.team_a_pct}%` }}>
                  {ballProx.team_a_pct}%
                </div>
                <div className="flex items-center justify-center bg-rose-600 text-[11px] font-bold text-white" style={{ width: `${ballProx.team_b_pct}%` }}>
                  {ballProx.team_b_pct}%
                </div>
              </div>
              <div className="text-xs text-zinc-400">{ballProx.note}</div>
            </div>
          ) : (
            <div className="mt-2 flex items-start gap-2 rounded-lg border border-amber-800/60 bg-amber-950/30 p-3 text-xs leading-relaxed text-amber-200">
              <AlertCircle size={14} className="mt-0.5 shrink-0" />
              <span>{ballProx.note || "Insufficient verified on-pitch ball detections."}</span>
            </div>
          )}
        </div>
      </div>

      {/* Distance Leaderboard Chart */}
      {topDistChart.length > 0 && (
        <div className={`${card} h-64`}>
          <div className="mb-2 text-xs font-medium text-zinc-400">
            Top 10 Active Players — Distance Covered (m)
          </div>
          <ResponsiveContainer width="100%" height="86%">
            <BarChart data={topDistChart}>
              <CartesianGrid stroke="#27272a" strokeDasharray="3 3" vertical={false} />
              <XAxis dataKey="name" stroke="#71717a" fontSize={11} />
              <YAxis stroke="#71717a" fontSize={11} unit="m" />
              <Tooltip contentStyle={{ background: "#09090b", border: "1px solid #3f3f46", borderRadius: "8px", fontSize: "12px" }} />
              <Bar dataKey="distance_m" name="Distance (m)" fill="#10b981" radius={[4, 4, 0, 0]} />
            </BarChart>
          </ResponsiveContainer>
        </div>
      )}

      {/* Selected Player Real-World Performance Breakdown */}
      {selPlayer && (
        <div className={`${card} space-y-4 border-emerald-500/40`}>
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <div className="flex flex-wrap items-center gap-2">
                <span className="text-base font-semibold text-zinc-100">Player #{selPlayer.tid}</span>
                <span className="rounded-full border border-zinc-700 bg-zinc-800 px-2 py-0.5 text-[10px] font-medium uppercase text-zinc-200">
                  {selPlayer.team === "team_a" ? "Team A" : "Team B"} ({Math.round(selPlayer.team_conf * 100)}%)
                </span>
                <span className={`rounded-full border px-2 py-0.5 text-[10px] font-medium uppercase ${tierBadge("estimated")}`}>
                  {selPlayer.intensity} Intensity
                </span>
              </div>
              <div className="mt-0.5 text-xs text-zinc-500">
                Visible {fmt(selPlayer.first_t)} – {fmt(selPlayer.last_t)} ({selPlayer.duration_s}s) · Avg Pos ({selPlayer.avg_x_m} m, {selPlayer.avg_y_m} m) · {selPlayer.zone}
              </div>
            </div>
            <div className="flex flex-wrap gap-2">
              <button className={btn} onClick={() => onSeek(selPlayer.first_t)}>
                Jump to {fmt(selPlayer.first_t)}
              </button>
              <button className={btn} onClick={() => focusHeatmap("player")}>
                <Flame size={12} /> Show on Pitch Heatmap
              </button>
            </div>
          </div>

          <div className="grid grid-cols-2 gap-2.5 sm:grid-cols-4 lg:grid-cols-8">
            {[
              ["Distance", `${selPlayer.distance_m} m`],
              ["Dist / Min", `${selPlayer.distance_per_min_m} m/min`],
              ["Avg Speed", `${selPlayer.avg_speed_kmh} km/h`],
              ["Max Speed (p95)", `${selPlayer.peak_speed_kmh} km/h`],
              ["High-Int Run", `${selPlayer.hir_distance_m} m`],
              ["Sprints (23+)", `${selPlayer.sprints}`],
              ["Accel / Decel", `${selPlayer.accel_events} / ${selPlayer.decel_events}`],
              ["Nearest Mate", selPlayer.avg_teammate_dist_m ? `${selPlayer.avg_teammate_dist_m} m` : "—"],
            ].map(([k, val]) => (
              <div key={k} className="rounded-lg border border-zinc-800 bg-zinc-950/70 p-2.5">
                <div className="text-[10px] uppercase text-zinc-500">{k}</div>
                <div className="mt-0.5 font-mono text-sm font-semibold text-zinc-100">{val}</div>
              </div>
            ))}
          </div>

          <div className="grid gap-3 lg:grid-cols-2">
            <div className="h-52 rounded-lg border border-zinc-800 bg-zinc-950/60 p-3">
              <div className="mb-1 text-xs text-zinc-400">Speed Timeline (km/h, smoothed)</div>
              {selPlayer.speed_series?.length > 1 ? (
                <ResponsiveContainer width="100%" height="86%">
                  <LineChart data={selPlayer.speed_series}>
                    <CartesianGrid stroke="#27272a" strokeDasharray="3 3" />
                    <XAxis dataKey="t" stroke="#71717a" fontSize={10} tickFormatter={(x) => `${x}s`} />
                    <YAxis stroke="#71717a" fontSize={10} unit=" km/h" />
                    <Tooltip contentStyle={{ background: "#09090b", border: "1px solid #3f3f46", fontSize: "11px" }} />
                    <Line dataKey="speed_kmh" name="Speed (km/h)" stroke="#38bdf8" strokeWidth={2} dot={false} />
                  </LineChart>
                </ResponsiveContainer>
              ) : (
                <div className="py-12 text-center text-xs text-zinc-500">Insufficient frames.</div>
              )}
            </div>

            <div className="h-52 rounded-lg border border-zinc-800 bg-zinc-950/60 p-3">
              <div className="mb-1 text-xs text-zinc-400">
                Time in Movement Zones (s · &lt;{thresh.walking_max} / {thresh.jogging_max} / {thresh.running_max}+ km/h)
              </div>
              <ResponsiveContainer width="100%" height="86%">
                <BarChart data={zoneDistChart}>
                  <CartesianGrid stroke="#27272a" strokeDasharray="3 3" vertical={false} />
                  <XAxis dataKey="zone" stroke="#71717a" fontSize={10} />
                  <YAxis stroke="#71717a" fontSize={10} unit="s" />
                  <Tooltip contentStyle={{ background: "#09090b", border: "1px solid #3f3f46", fontSize: "11px" }} />
                  <Bar dataKey="sec" name="Seconds" fill="#f59e0b" radius={[4, 4, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>
        </div>
      )}

      {/* Player Comparison */}
      {selPlayer && cmpPlayer && players.length >= 2 && (
        <div className={card}>
          <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
            <span className="inline-flex items-center gap-1.5 text-xs font-medium uppercase tracking-wide text-zinc-400">
              <Users size={13} /> Head-to-Head Comparison
            </span>
            <select
              className="rounded-lg border border-zinc-700 bg-zinc-950 px-2 py-1 text-xs"
              value={cmpTid ?? ""}
              onChange={(e) => setCmpTid(+e.target.value)}
            >
              {players.map((p) => (
                <option key={p.tid} value={p.tid}>
                  #{p.tid} ({p.team === "team_a" ? "Team A" : "Team B"})
                </option>
              ))}
            </select>
          </div>
          <div className="grid grid-cols-3 gap-2 text-xs">
            <div className="text-zinc-500">Metric</div>
            <div className="font-semibold text-emerald-300">Player #{selPlayer.tid}</div>
            <div className="font-semibold text-sky-300">Player #{cmpPlayer.tid}</div>
            {[
              ["Distance Covered", `${selPlayer.distance_m} m`, `${cmpPlayer.distance_m} m`],
              ["Avg / Max Speed", `${selPlayer.avg_speed_kmh} / ${selPlayer.peak_speed_kmh} km/h`, `${cmpPlayer.avg_speed_kmh} / ${cmpPlayer.peak_speed_kmh} km/h`],
              ["High-Intensity Run", `${selPlayer.hir_distance_m} m`, `${cmpPlayer.hir_distance_m} m`],
              ["Sprints (23+ km/h)", `${selPlayer.sprints}`, `${cmpPlayer.sprints}`],
              ["Accel / Decel", `${selPlayer.accel_events} / ${selPlayer.decel_events}`, `${cmpPlayer.accel_events} / ${cmpPlayer.decel_events}`],
              ["Nearest Teammate", `${selPlayer.avg_teammate_dist_m ?? "—"} m`, `${cmpPlayer.avg_teammate_dist_m ?? "—"} m`],
            ].map(([lbl, a, b]) => (
              <div key={lbl} className="contents">
                <div className="border-t border-zinc-800/80 py-1.5 text-zinc-400">{lbl}</div>
                <div className="border-t border-zinc-800/80 py-1.5 font-mono text-zinc-100">{a}</div>
                <div className="border-t border-zinc-800/80 py-1.5 font-mono text-zinc-100">{b}</div>
              </div>
            ))}
          </div>
        </div>
      )}

      {/* Sortable Active Players Table */}
      <div className={card}>
        <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
          <div className="text-xs font-medium uppercase tracking-wide text-zinc-400">
            Tracked Player IDs Across Video ({filteredPlayers.length} unique tracks · not simultaneous) — Click to Inspect
          </div>
          <div className="flex flex-wrap gap-1.5">
            {(["all", "team_a", "team_b"] as const).map((k) => (
              <button
                key={k}
                className={`${btn} ${teamFilter === k ? "border-emerald-500 text-emerald-300" : ""}`}
                onClick={() => setTeamFilter(k)}
              >
                {k === "all" ? "All" : k === "team_a" ? "Team A" : "Team B"}
              </button>
            ))}
            <button
              className={btn}
              onClick={() =>
                setSortBy((prev) =>
                  prev === "distance_m"
                    ? "avg_speed_kmh"
                    : prev === "avg_speed_kmh"
                    ? "peak_speed_kmh"
                    : prev === "peak_speed_kmh"
                    ? "moving_pct"
                    : "distance_m"
                )
              }
            >
              <ArrowUpDown size={11} /> Sort: {sortBy}
            </button>
          </div>
        </div>
        <div className="max-h-72 overflow-auto">
          <table className="w-full text-left text-xs">
            <thead className="sticky top-0 bg-zinc-950 text-[11px] uppercase text-zinc-500">
              <tr>
                <th className="px-2 py-2">Player</th>
                <th className="px-2 py-2">Team</th>
                <th className="px-2 py-2">Distance</th>
                <th className="px-2 py-2">Avg Speed</th>
                <th className="px-2 py-2">Max Speed</th>
                <th className="px-2 py-2">Sprints</th>
                <th className="px-2 py-2">Zone</th>
                <th className="px-2 py-2">Time</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-zinc-800/70">
              {filteredPlayers.slice(0, 60).map((p) => (
                <tr
                  key={p.tid}
                  onClick={() => {
                    setSelTid(p.tid);
                    setHeatMode("player");
                  }}
                  className={`cursor-pointer transition hover:bg-zinc-800/50 ${
                    selTid === p.tid ? "bg-emerald-500/10" : ""
                  }`}
                >
                  <td className="px-2 py-1.5 font-mono font-semibold text-zinc-100">#{p.tid}</td>
                  <td className="px-2 py-1.5 text-zinc-300">{p.team === "team_a" ? "Team A" : "Team B"}</td>
                  <td className="px-2 py-1.5 font-mono text-emerald-300">{p.distance_m} m</td>
                  <td className="px-2 py-1.5 font-mono text-zinc-200">{p.avg_speed_kmh} km/h</td>
                  <td className="px-2 py-1.5 font-mono text-sky-300">{p.peak_speed_kmh} km/h</td>
                  <td className="px-2 py-1.5 font-mono text-amber-300">{p.sprints}</td>
                  <td className="px-2 py-1.5 text-zinc-400">{p.zone}</td>
                  <td className="px-2 py-1.5 font-mono text-zinc-500">{p.duration_s}s</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      <div className="flex items-start gap-2 rounded-xl border border-zinc-800 bg-zinc-900/50 p-3 text-xs text-zinc-400">
        <Info size={14} className="mt-0.5 shrink-0 text-sky-400" />
        <div>
          <strong className="text-zinc-200">Estimated Real-World Units Notice:</strong> Metrics are projected from player ground-contact feet coordinates into assumed FIFA {cal.pitch_length_m || 105}×{cal.pitch_width_m || 68} m space using per-keyframe homography. These are approximate computer-vision estimates, not official GPS/optical fitness-tracking readings.
        </div>
      </div>

      {events.length > 0 && (
        <div className={card}>
          <div className="mb-2 text-xs font-medium uppercase tracking-wide text-zinc-500">
            Timeline Events ({events.length})
          </div>
          <div className="flex flex-wrap gap-1.5">
            {events.map((ev) => (
              <button key={ev.id} className={btn} onClick={() => onSeek(ev.t)}>
                {fmt(ev.t)} · {ev.label}
              </button>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}
