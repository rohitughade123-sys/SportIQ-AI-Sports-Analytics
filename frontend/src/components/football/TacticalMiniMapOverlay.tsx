import { useMemo, useState } from "react";
import { ChevronDown, ChevronUp, ArrowLeftRight } from "lucide-react";

export interface FormationInfo {
  label: string;
  confidence: number;
  outfield_count?: number;
  avg_outfield_count?: number;
  lines?: number[];
  note?: string;
}

export interface FormationTimelineEntry {
  start_frame: number;
  end_frame: number;
  team_a: FormationInfo;
  team_b: FormationInfo;
}

export interface TacticalFrameData {
  pitch_length_m: number;
  pitch_width_m: number;
  calibration_status: string;
  calibration_confidence: number;
  fps: number;
  total_frames: number;
  frames: Record<string, [number, number, number, number][]>; // [tid, teamCode(0=A,1=B), x_m, y_m]
  ball_frames: Record<string, [number, number, number]>; // [x_m, y_m, conf]
  ball_stats?: { on_pitch_frames: number; off_pitch_rejected: number };
  track_retention?: { max_hold_gap_frames: number; short_gaps_bridged: number };
  formations?: {
    overall: { team_a: FormationInfo; team_b: FormationInfo };
    timeline: FormationTimelineEntry[];
  };
  unique_counts?: {
    team_a: number;
    team_b: number;
    excluded_non_playing: number;
    total_all_tracks: number;
  };
  avg_active_per_frame?: { team_a: number; team_b: number; total: number };
}

export interface PlayerQuickStat {
  tid: number;
  team: string;
  avg_speed_kmh: number;
  distance_m: number;
}

interface Props {
  data: TacticalFrameData | null;
  currentFrame: number;
  selectedTid: number | null;
  onSelectPlayer: (tid: number | null) => void;
  playerStatsMap: Record<number, PlayerQuickStat>;
}

// PERMANENT fixed team & ball colours — never change with speed, density, or frame
const TEAM_A_COLOR = "#2563eb"; // Blue
const TEAM_B_COLOR = "#eab308"; // Yellow
const BALL_COLOR = "#ef4444"; // Bright Red

export default function TacticalMiniMapOverlay({
  data,
  currentFrame,
  selectedTid,
  onSelectPlayer,
  playerStatsMap,
}: Props) {
  const [collapsed, setCollapsed] = useState(false);
  const [corner, setCorner] = useState<"right" | "left">("right");

  const plen = data?.pitch_length_m || 105;
  const pwid = data?.pitch_width_m || 68;

  // Lookup real CV positions for the exact current video frame (with backend <=6f gap bridging)
  const framePlayers = useMemo(() => {
    if (!data) return [];
    return data.frames[String(currentFrame)] || [];
  }, [data, currentFrame]);

  const { activeA, activeB } = useMemo(() => {
    let a = 0;
    let b = 0;
    for (const p of framePlayers) {
      if (p[1] === 0) a++;
      else b++;
    }
    return { activeA: a, activeB: b };
  }, [framePlayers]);

  // Rolling-window smoothed formation matching the current frame (no frame-by-frame flicker)
  const activeFormation = useMemo(() => {
    const tl = data?.formations?.timeline;
    if (!tl || !tl.length) {
      return data?.formations?.overall || null;
    }
    const found = tl.find((w) => currentFrame >= w.start_frame && currentFrame < w.end_frame);
    return found || tl[tl.length - 1];
  }, [data, currentFrame]);

  // Genuine on-pitch ball position ONLY (never fabricated)
  const currBall = data?.ball_frames?.[String(currentFrame)] || null;

  const ballTrail = useMemo(() => {
    if (!data || !currBall) return [];
    const pts: [number, number][] = [];
    for (let f = currentFrame - 12; f <= currentFrame; f++) {
      const bp = data.ball_frames[String(f)];
      if (bp) pts.push([bp[0], bp[1]]);
    }
    return pts;
  }, [data, currentFrame, currBall]);

  const selectedTrail = useMemo(() => {
    if (!data || selectedTid === null) return [];
    const pts: [number, number][] = [];
    for (let f = Math.max(0, currentFrame - 90); f <= currentFrame; f += 2) {
      const ps = data.frames[String(f)];
      if (!ps) continue;
      const found = ps.find((x) => x[0] === selectedTid);
      if (found) pts.push([found[2], found[3]]);
    }
    return pts;
  }, [data, selectedTid, currentFrame]);

  if (!data) return null;

  const selStat = selectedTid !== null ? playerStatsMap[selectedTid] : null;
  const selLive = selectedTid !== null ? framePlayers.find((p) => p[0] === selectedTid) : null;
  const cornerClass = corner === "right" ? "right-2.5 bottom-2.5" : "left-2.5 bottom-2.5";

  const penH = 40.32;
  const goalAreaH = 18.32;
  const goalH = 7.32;
  const cR = 1.8;

  const fmtForm = (f?: FormationInfo) =>
    !f || f.label === "Unclear" ? "Unclear" : `${f.label} est.`;

  return (
    <div
      className={`pointer-events-auto absolute ${cornerClass} z-20 select-none overflow-hidden rounded-lg border border-white/15 bg-zinc-950/88 shadow-2xl backdrop-blur-md`}
      style={{ width: collapsed ? "auto" : "30%", minWidth: collapsed ? undefined : 225, maxWidth: 335 }}
      data-testid="tactical-minimap"
    >
      {/* Header strip — static, zero blinking or pulsing */}
      <div className="flex items-center justify-between gap-2 border-b border-white/10 bg-zinc-950/95 px-2 py-1 text-[10px]">
        <div className="flex items-center gap-1.5 font-semibold tracking-wide text-zinc-100">
          <span>Tactical Map</span>
          <span className="font-mono font-normal text-blue-400">A:{activeA}</span>
          <span className="text-zinc-600">·</span>
          <span className="font-mono font-normal text-yellow-400">B:{activeB}</span>
        </div>
        <div className="flex items-center gap-1">
          {!collapsed && (
            <button
              onClick={() => setCorner((c) => (c === "right" ? "left" : "right"))}
              className="rounded p-0.5 text-zinc-400 hover:bg-white/10 hover:text-white"
              title="Move to other corner"
            >
              <ArrowLeftRight size={11} />
            </button>
          )}
          <button
            onClick={() => setCollapsed((v) => !v)}
            className="rounded p-0.5 text-zinc-400 hover:bg-white/10 hover:text-white"
            title={collapsed ? "Show tactical mini-map" : "Collapse tactical mini-map"}
          >
            {collapsed ? <ChevronUp size={12} /> : <ChevronDown size={12} />}
          </button>
        </div>
      </div>

      {!collapsed && (
        <div className="p-1.5">
          {/* Estimated formation strip */}
          {activeFormation && (
            <div className="mb-1 flex items-center justify-between rounded bg-zinc-900/90 px-1.5 py-0.5 text-[9px]">
              <span className="font-medium text-blue-300">
                A: {fmtForm(activeFormation.team_a)}
              </span>
              <span className="text-zinc-600">|</span>
              <span className="font-medium text-yellow-300">
                B: {fmtForm(activeFormation.team_b)}
              </span>
            </div>
          )}

          {/* Top-down FIFA Pitch SVG */}
          <svg
            viewBox={`-3.4 -2.2 ${plen + 6.8} ${pwid + 4.4}`}
            className="block w-full rounded border border-emerald-900/80 bg-[#082414]"
            role="img"
            aria-label="Live football tactical formation map"
            onClick={() => onSelectPlayer(null)}
          >
            {/* Alternating dark-green grass stripes */}
            {[0, 1, 2, 3, 4, 5, 6, 7, 8, 9].map((i) => (
              <rect
                key={i}
                x={(i * plen) / 10}
                y={0}
                width={plen / 10}
                height={pwid}
                fill={i % 2 === 0 ? "#124227" : "#0e351f"}
              />
            ))}

            {/* Complete FIFA Pitch Markings */}
            <g fill="none" stroke="rgba(255,255,255,0.78)" strokeWidth={0.44}>
              {/* Outer boundary */}
              <rect x={0} y={0} width={plen} height={pwid} />
              {/* Halfway line, centre circle & centre spot */}
              <line x1={plen / 2} y1={0} x2={plen / 2} y2={pwid} />
              <circle cx={plen / 2} cy={pwid / 2} r={9.15} />
              <circle cx={plen / 2} cy={pwid / 2} r={0.55} fill="rgba(255,255,255,0.9)" />

              {/* Left penalty area, goal area, goal, spot & arc */}
              <rect x={0} y={(pwid - penH) / 2} width={16.5} height={penH} />
              <rect x={0} y={(pwid - goalAreaH) / 2} width={5.5} height={goalAreaH} />
              <rect x={-2.3} y={(pwid - goalH) / 2} width={2.3} height={goalH} stroke="rgba(255,255,255,0.6)" />
              <circle cx={11} cy={pwid / 2} r={0.48} fill="rgba(255,255,255,0.85)" />
              <path d={`M 16.5 ${pwid / 2 - 7.3} A 9.15 9.15 0 0 1 16.5 ${pwid / 2 + 7.3}`} />

              {/* Right penalty area, goal area, goal, spot & arc */}
              <rect x={plen - 16.5} y={(pwid - penH) / 2} width={16.5} height={penH} />
              <rect x={plen - 5.5} y={(pwid - goalAreaH) / 2} width={5.5} height={goalAreaH} />
              <rect x={plen} y={(pwid - goalH) / 2} width={2.3} height={goalH} stroke="rgba(255,255,255,0.6)" />
              <circle cx={plen - 11} cy={pwid / 2} r={0.48} fill="rgba(255,255,255,0.85)" />
              <path d={`M ${plen - 16.5} ${pwid / 2 - 7.3} A 9.15 9.15 0 0 0 ${plen - 16.5} ${pwid / 2 + 7.3}`} />

              {/* Four corner arcs */}
              <path d={`M ${cR} 0 A ${cR} ${cR} 0 0 1 0 ${cR}`} />
              <path d={`M ${plen - cR} 0 A ${cR} ${cR} 0 0 0 ${plen} ${cR}`} />
              <path d={`M 0 ${pwid - cR} A ${cR} ${cR} 0 0 1 ${cR} ${pwid}`} />
              <path d={`M ${plen} ${pwid - cR} A ${cR} ${cR} 0 0 0 ${plen - cR} ${pwid}`} />
            </g>

            {/* Selected player recent movement trail (static, no animation) */}
            {selectedTrail.length >= 2 && (
              <polyline
                fill="none"
                stroke="#ffffff"
                strokeWidth={0.75}
                strokeOpacity={0.7}
                strokeDasharray="1.6 1.1"
                points={selectedTrail.map((p) => `${p[0]},${p[1]}`).join(" ")}
              />
            )}

            {/* Short ball trail ONLY when consecutive genuine detections exist */}
            {ballTrail.length >= 2 && (
              <polyline
                fill="none"
                stroke={BALL_COLOR}
                strokeWidth={0.75}
                strokeOpacity={0.85}
                points={ballTrail.map((p) => `${p[0]},${p[1]}`).join(" ")}
              />
            )}

            {/* Stable player circular markers: Team A = BLUE, Team B = YELLOW (never blink/change) */}
            {framePlayers.map(([tid, teamCode, xm, ym]) => {
              const isSel = selectedTid === tid;
              const fill = teamCode === 0 ? TEAM_A_COLOR : TEAM_B_COLOR;
              return (
                <g
                  key={tid}
                  className="cursor-pointer"
                  onClick={(e) => {
                    e.stopPropagation();
                    onSelectPlayer(isSel ? null : tid);
                  }}
                >
                  {isSel && (
                    <circle
                      cx={xm}
                      cy={ym}
                      r={3.5}
                      fill="none"
                      stroke="#ffffff"
                      strokeWidth={0.75}
                    />
                  )}
                  <circle
                    cx={xm}
                    cy={ym}
                    r={isSel ? 2.4 : 2.05}
                    fill={fill}
                    stroke="#09090b"
                    strokeWidth={0.55}
                  />
                  {isSel && (
                    <text
                      x={xm}
                      y={Math.max(4.5, ym - 3.9)}
                      textAnchor="middle"
                      fontSize={3.6}
                      fontWeight={700}
                      fill="#ffffff"
                      stroke="#09090b"
                      strokeWidth={0.6}
                      paintOrder="stroke"
                    >
                      #{tid}
                    </text>
                  )}
                </g>
              );
            })}

            {/* Genuine live football marker — ALWAYS bright red */}
            {currBall && (
              <circle
                cx={currBall[0]}
                cy={currBall[1]}
                r={1.45}
                fill={BALL_COLOR}
                stroke="#ffffff"
                strokeWidth={0.5}
              />
            )}
          </svg>

          {/* Selected player compact readout */}
          {selectedTid !== null && (
            <div className="mt-1 flex items-center justify-between rounded border border-white/20 bg-zinc-900/90 px-1.5 py-0.5 text-[10px]">
              <div className="flex items-center gap-1.5 font-medium text-zinc-100">
                <span
                  className="h-2 w-2 rounded-full"
                  style={{
                    backgroundColor: selLive
                      ? selLive[1] === 0
                        ? TEAM_A_COLOR
                        : TEAM_B_COLOR
                      : "#71717a",
                  }}
                />
                <span>
                  #{selectedTid} {selStat ? (selStat.team === "team_a" ? "Team A" : "Team B") : ""}
                </span>
              </div>
              <div className="font-mono text-[9.5px] text-zinc-200">
                {selStat ? `${selStat.avg_speed_kmh} km/h · ${selStat.distance_m}m` : "Active"}
              </div>
            </div>
          )}

          {/* Explicit Permanent-Color Legend & Status */}
          <div className="mt-1 flex flex-wrap items-center justify-between gap-1 text-[9px] text-zinc-300">
            <div className="flex items-center gap-2">
              <span className="inline-flex items-center gap-1">
                <span className="h-2 w-2 rounded-full" style={{ backgroundColor: TEAM_A_COLOR }} />
                Team A
              </span>
              <span className="inline-flex items-center gap-1">
                <span className="h-2 w-2 rounded-full" style={{ backgroundColor: TEAM_B_COLOR }} />
                Team B
              </span>
              <span className="inline-flex items-center gap-1">
                <span className="h-2 w-2 rounded-full" style={{ backgroundColor: BALL_COLOR }} />
                {currBall ? "Ball" : <span className="text-zinc-500">No ball</span>}
              </span>
            </div>
            <span className="rounded bg-white/10 px-1 font-mono text-[8.5px] text-zinc-300">
              {data.calibration_status === "calibrated" ? "Cal" : "Approx"} {plen}×{pwid}m
            </span>
          </div>
        </div>
      )}
    </div>
  );
}
