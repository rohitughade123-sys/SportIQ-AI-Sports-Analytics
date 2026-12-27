import { Download, Info } from "lucide-react";
import { btn, card, fmt, tierBadge } from "../../api";

interface Props {
  vid: string;
  summary: any;
  events: any[];
  onSeek: (t: number) => void;
}

export default function TennisDashboard({ vid, summary, events, onSeek }: Props) {
  if (!summary || summary.sport !== "tennis") return null;
  const rc = summary.role_counts || {};
  const rallies = summary.rally_segments || [];
  const bounces = summary.bounces || [];
  const cal = summary.calibration || {};
  const tiers = summary.tiers || {};

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex flex-wrap gap-1.5">
          {Object.entries(tiers).map(([k, val]) => (
            <span
              key={k}
              className={`rounded-full border px-2 py-0.5 text-[10px] font-medium uppercase ${tierBadge(
                String(val)
              )}`}
            >
              {k.replace(/_/g, " ")}: {String(val)}
            </span>
          ))}
        </div>
        <div className="flex gap-2">
          <a className={btn} href={`/api/videos/${vid}/report?format=json`}>
            <Download size={12} /> JSON Report
          </a>
          <a className={btn} href={`/api/videos/${vid}/report?format=csv`}>
            <Download size={12} /> CSV Tracks
          </a>
        </div>
      </div>

      <div className="grid grid-cols-2 gap-3 lg:grid-cols-4">
        <div className={card}>
          <div className="text-[11px] uppercase text-zinc-500">Wide-Court Rally View</div>
          <div className="mt-1 text-2xl font-semibold text-emerald-400">
            {summary.wide_court_pct ?? 0}%
          </div>
          <div className="mt-0.5 text-[11px] text-zinc-400">
            {summary.wide_court_frames ?? 0} frames · {summary.scene_cuts ?? 0} camera cuts
          </div>
        </div>
        <div className={card}>
          <div className="text-[11px] uppercase text-zinc-500">Ball Detections (In Rallies)</div>
          <div className="mt-1 text-2xl font-semibold text-amber-300">
            {summary.ball_frames_detected ?? 0}
          </div>
          <div className="mt-0.5 text-[11px] text-zinc-400">
            YOLO: {summary.ball_yolo_frames ?? 0} · Motion: {summary.ball_hsv_motion_frames ?? 0} (
            {summary.ball_visibility_pct_in_rallies ?? 0}%)
          </div>
        </div>
        <div className={card}>
          <div className="text-[11px] uppercase text-zinc-500">Estimated Bounces</div>
          <div className="mt-1 text-2xl font-semibold text-sky-400">
            {summary.estimated_bounces ?? 0}
          </div>
          <div className="mt-0.5 text-[11px] text-zinc-400">2D velocity-reversal candidates</div>
        </div>
        <div className={card}>
          <div className="text-[11px] uppercase text-zinc-500">Court Actors Tracked</div>
          <div className="mt-1 text-2xl font-semibold text-zinc-100">
            {(rc.near_player || 0) + (rc.far_player || 0)}
          </div>
          <div className="mt-0.5 text-[11px] text-zinc-400">
            Near: {rc.near_player || 0} · Far: {rc.far_player || 0}
          </div>
        </div>
      </div>

      <div className="grid gap-3 lg:grid-cols-2">
        <div className={card}>
          <div className="mb-2 text-xs font-medium uppercase tracking-wide text-zinc-500">
            Continuous Wide-Court Rally Segments ({rallies.length})
          </div>
          {rallies.length === 0 ? (
            <div className="text-xs text-zinc-500">No continuous wide-court segments detected.</div>
          ) : (
            <div className="space-y-1.5">
              {rallies.map((seg: any, i: number) => (
                <button
                  key={i}
                  onClick={() => onSeek(seg.start_t)}
                  className="flex w-full items-center justify-between rounded-lg border border-zinc-800 bg-zinc-950 px-3 py-2 text-xs hover:border-sky-500/60"
                >
                  <span className="font-medium text-zinc-200">Segment #{i + 1}</span>
                  <span className="font-mono text-sky-300">
                    {fmt(seg.start_t)} – {fmt(seg.end_t)} ({seg.duration_s}s)
                  </span>
                </button>
              ))}
            </div>
          )}
        </div>

        <div className={card}>
          <div className="mb-2 text-xs font-medium uppercase tracking-wide text-zinc-500">
            Estimated Bounce Events ({bounces.length}) — Click to Jump
          </div>
          {bounces.length === 0 ? (
            <div className="text-xs text-zinc-500">
              No clear parabolic vertical-reversal bounces detected in this clip.
            </div>
          ) : (
            <div className="grid max-h-56 grid-cols-2 gap-1.5 overflow-y-auto pr-1 sm:grid-cols-3">
              {bounces.map((b: any, i: number) => (
                <button
                  key={i}
                  onClick={() => onSeek(b.t)}
                  className="rounded-lg border border-zinc-800 bg-zinc-950 p-2 text-left text-xs hover:border-amber-400/60"
                >
                  <div className="font-semibold text-amber-300">Bounce #{i + 1}</div>
                  <div className="font-mono text-[11px] text-zinc-300">{fmt(b.t)}</div>
                  <div className="text-[10px] text-zinc-500">conf {(b.conf * 100).toFixed(0)}%</div>
                </button>
              ))}
            </div>
          )}
        </div>
      </div>

      <div className="flex items-start gap-2 rounded-xl border border-zinc-800 bg-zinc-900/50 p-3 text-xs text-zinc-400">
        <Info size={14} className="mt-0.5 shrink-0 text-sky-400" />
        <div>
          <strong className="text-zinc-200">Calibration & Honest Limitations:</strong>{" "}
          {cal.reason || "Monocular 2D broadcast view."} Exact Hawk-Eye in/out line calls and 3D serve speeds (km/h) are intentionally withheld.
        </div>
      </div>

      {events.length > 0 && (
        <div className={card}>
          <div className="mb-2 text-xs font-medium uppercase tracking-wide text-zinc-500">
            Event Timeline ({events.length})
          </div>
          <div className="flex flex-wrap gap-1.5">
            {events.slice(0, 24).map((ev) => (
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
