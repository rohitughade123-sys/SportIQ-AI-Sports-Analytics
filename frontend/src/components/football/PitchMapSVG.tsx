import { useEffect, useRef } from "react";

export type HeatSample = [number, number] | [number, number, number]; // [x_m, y_m] or [x_m, y_m, dt_weight]

interface Props {
  points: HeatSample[];
  pitchLength?: number;
  pitchWidth?: number;
  avgPos?: { x: number; y: number } | null;
  defLine?: number | null;
  attLine?: number | null;
  label: string;
  accent?: string;
  bandwidthM?: number;
  compact?: boolean;
}

// Continuous smooth RGBA ramp: transparent -> blue -> green -> yellow -> orange -> red
function sampleHeatmapColor(v: number): [number, number, number, number] {
  if (v <= 0.04) return [0, 0, 0, 0];
  const stops: [number, number, number, number, number][] = [
    // [t, r, g, b, alpha]
    [0.04, 14, 165, 233, 0],
    [0.18, 34, 197, 94, 115],
    [0.38, 163, 230, 53, 155],
    [0.58, 250, 204, 21, 192],
    [0.78, 249, 115, 22, 220],
    [1.0, 220, 38, 38, 238],
  ];
  for (let i = 1; i < stops.length; i++) {
    const a = stops[i - 1];
    const b = stops[i];
    if (v <= b[0]) {
      const f = (v - a[0]) / Math.max(1e-6, b[0] - a[0]);
      return [
        Math.round(a[1] + (b[1] - a[1]) * f),
        Math.round(a[2] + (b[2] - a[2]) * f),
        Math.round(a[3] + (b[3] - a[3]) * f),
        Math.round(a[4] + (b[4] - a[4]) * f),
      ];
    }
  }
  return [220, 38, 38, 238];
}

export default function PitchMapSVG({
  points,
  pitchLength = 105,
  pitchWidth = 68,
  avgPos = null,
  defLine = null,
  attLine = null,
  label,
  accent = "#38bdf8",
  bandwidthM = 4.6,
  compact = false,
}: Props) {
  const canvasRef = useRef<HTMLCanvasElement>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const W = 210;
    const H = 136;
    canvas.width = W;
    canvas.height = H;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    ctx.clearRect(0, 0, W, H);
    if (!points.length) return;

    // Continuous 2D Gaussian KDE on a fine field (2 px per metre) weighted by actual dwell time dt
    const field = new Float32Array(W * H);
    const sigmaPxX = (bandwidthM / pitchLength) * W;
    const sigmaPxY = (bandwidthM / pitchWidth) * H;
    const radX = Math.ceil(sigmaPxX * 3.0);
    const radY = Math.ceil(sigmaPxY * 3.0);
    const inv2SigX2 = 1.0 / (2.0 * sigmaPxX * sigmaPxX);
    const inv2SigY2 = 1.0 / (2.0 * sigmaPxY * sigmaPxY);

    for (let p = 0; p < points.length; p++) {
      const pt = points[p];
      const xm = pt[0];
      const ym = pt[1];
      const w = pt.length >= 3 && typeof pt[2] === "number" && pt[2] > 0 ? pt[2] : 1.0;

      const cx = (xm / pitchLength) * W;
      const cy = (ym / pitchWidth) * H;
      const x0 = Math.max(0, Math.floor(cx - radX));
      const x1 = Math.min(W - 1, Math.ceil(cx + radX));
      const y0 = Math.max(0, Math.floor(cy - radY));
      const y1 = Math.min(H - 1, Math.ceil(cy + radY));

      for (let yy = y0; yy <= y1; yy++) {
        const dy = yy - cy;
        const expY = Math.exp(-dy * dy * inv2SigY2);
        const rowOff = yy * W;
        for (let xx = x0; xx <= x1; xx++) {
          const dx = xx - cx;
          field[rowOff + xx] += w * expY * Math.exp(-dx * dx * inv2SigX2);
        }
      }
    }

    // Use 99.5th-percentile / max normalization for smooth contrast without single-spike washout
    let mx = 0;
    for (let i = 0; i < field.length; i++) {
      if (field[i] > mx) mx = field[i];
    }
    if (mx <= 0) return;

    const img = ctx.createImageData(W, H);
    const d = img.data;
    for (let i = 0; i < field.length; i++) {
      const norm = Math.pow(Math.min(1, field[i] / mx), 0.78);
      const [r, g, b, a] = sampleHeatmapColor(norm);
      const o = i * 4;
      d[o] = r;
      d[o + 1] = g;
      d[o + 2] = b;
      d[o + 3] = a;
    }
    ctx.putImageData(img, 0, 0);
  }, [points, pitchLength, pitchWidth, bandwidthM]);

  const penH = 40.32;
  const goalAreaH = 18.32;
  const goalH = 7.32;
  const cR = 1.6;

  return (
    <div className="space-y-2">
      <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
        <span className="font-medium text-zinc-200">{label}</span>
        <span className="font-mono text-[11px] text-zinc-500">
          {pitchLength}×{pitchWidth} m · Gaussian KDE · {points.length} samples
        </span>
      </div>

      {points.length === 0 ? (
        <div className={`flex ${compact ? "h-40" : "h-56"} items-center justify-center rounded-xl border border-dashed border-zinc-800 bg-zinc-950 text-xs text-zinc-500`}>
          Insufficient calibrated tracking points for this heatmap.
        </div>
      ) : (
        <div className="relative overflow-hidden rounded-xl border border-zinc-800 bg-[#082615]">
          {/* Base FIFA pitch stripes */}
          <svg
            viewBox={`-3 -2 ${pitchLength + 6} ${pitchWidth + 4}`}
            className="block w-full"
            role="img"
            aria-label={label}
          >
            {[0, 1, 2, 3, 4, 5, 6, 7, 8, 9].map((i) => (
              <rect
                key={i}
                x={(i * pitchLength) / 10}
                y={0}
                width={pitchLength / 10}
                height={pitchWidth}
                fill={i % 2 === 0 ? "#0e3820" : "#0b2e1a"}
              />
            ))}
          </svg>

          {/* Continuous smooth KDE canvas positioned exactly inside pitch touchlines */}
          <canvas
            ref={canvasRef}
            className="pointer-events-none absolute"
            style={{
              left: `${(3 / (pitchLength + 6)) * 100}%`,
              top: `${(2 / (pitchWidth + 4)) * 100}%`,
              width: `${(pitchLength / (pitchLength + 6)) * 100}%`,
              height: `${(pitchWidth / (pitchWidth + 4)) * 100}%`,
              filter: "blur(5px)",
            }}
          />

          {/* Crisp FIFA pitch markings & overlays rendered on top */}
          <svg
            viewBox={`-3 -2 ${pitchLength + 6} ${pitchWidth + 4}`}
            className="pointer-events-none absolute inset-0 h-full w-full"
          >
            <g fill="none" stroke="rgba(255,255,255,0.78)" strokeWidth={0.36}>
              {/* Outer pitch boundary */}
              <rect x={0} y={0} width={pitchLength} height={pitchWidth} />
              {/* Halfway line & centre circle + spot */}
              <line x1={pitchLength / 2} y1={0} x2={pitchLength / 2} y2={pitchWidth} />
              <circle cx={pitchLength / 2} cy={pitchWidth / 2} r={9.15} />
              <circle cx={pitchLength / 2} cy={pitchWidth / 2} r={0.5} fill="rgba(255,255,255,0.9)" />

              {/* Left penalty, goal area, spot, arc, goal */}
              <rect x={0} y={(pitchWidth - penH) / 2} width={16.5} height={penH} />
              <rect x={0} y={(pitchWidth - goalAreaH) / 2} width={5.5} height={goalAreaH} />
              <rect x={-2.2} y={(pitchWidth - goalH) / 2} width={2.2} height={goalH} stroke="rgba(255,255,255,0.6)" />
              <circle cx={11} cy={pitchWidth / 2} r={0.45} fill="rgba(255,255,255,0.85)" />
              <path d={`M 16.5 ${pitchWidth / 2 - 7.3} A 9.15 9.15 0 0 1 16.5 ${pitchWidth / 2 + 7.3}`} />

              {/* Right penalty, goal area, spot, arc, goal */}
              <rect x={pitchLength - 16.5} y={(pitchWidth - penH) / 2} width={16.5} height={penH} />
              <rect x={pitchLength - 5.5} y={(pitchWidth - goalAreaH) / 2} width={5.5} height={goalAreaH} />
              <rect x={pitchLength} y={(pitchWidth - goalH) / 2} width={2.2} height={goalH} stroke="rgba(255,255,255,0.6)" />
              <circle cx={pitchLength - 11} cy={pitchWidth / 2} r={0.45} fill="rgba(255,255,255,0.85)" />
              <path d={`M ${pitchLength - 16.5} ${pitchWidth / 2 - 7.3} A 9.15 9.15 0 0 0 ${pitchLength - 16.5} ${pitchWidth / 2 + 7.3}`} />

              {/* Corner arcs */}
              <path d={`M ${cR} 0 A ${cR} ${cR} 0 0 1 0 ${cR}`} />
              <path d={`M ${pitchLength - cR} 0 A ${cR} ${cR} 0 0 0 ${pitchLength} ${cR}`} />
              <path d={`M 0 ${pitchWidth - cR} A ${cR} ${cR} 0 0 1 ${cR} ${pitchWidth}`} />
              <path d={`M ${pitchLength} ${pitchWidth - cR} A ${cR} ${cR} 0 0 0 ${pitchLength - cR} ${pitchWidth}`} />
            </g>

            {/* Defensive / Attacking Line Overlays */}
            {defLine !== null && defLine !== undefined && (
              <line
                x1={defLine}
                y1={0}
                x2={defLine}
                y2={pitchWidth}
                stroke="#60a5fa"
                strokeWidth={0.55}
                strokeDasharray="1.8 1.4"
              />
            )}
            {attLine !== null && attLine !== undefined && (
              <line
                x1={attLine}
                y1={0}
                x2={attLine}
                y2={pitchWidth}
                stroke="#fb7185"
                strokeWidth={0.55}
                strokeDasharray="1.8 1.4"
              />
            )}

            {/* Clean unobtrusive Average Position marker */}
            {avgPos && (
              <g>
                <circle
                  cx={avgPos.x}
                  cy={avgPos.y}
                  r={1.7}
                  fill="#ffffff"
                  stroke={accent}
                  strokeWidth={0.7}
                />
                <text
                  x={avgPos.x}
                  y={Math.max(4.5, avgPos.y - 2.9)}
                  fill="#ffffff"
                  stroke="#09090b"
                  strokeWidth={0.85}
                  paintOrder="stroke"
                  fontSize={2.6}
                  fontWeight={700}
                  textAnchor="middle"
                >
                  AVG ({avgPos.x}m, {avgPos.y}m)
                </text>
              </g>
            )}
          </svg>
        </div>
      )}

      {/* Smooth density legend */}
      {points.length > 0 && (
        <div className="flex items-center justify-between text-[10px] text-zinc-400">
          <span>Low activity</span>
          <div
            className="mx-2 h-1.5 flex-1 rounded-full border border-white/10"
            style={{
              background:
                "linear-gradient(90deg, rgba(14,165,233,0.15) 0%, #22c55e 25%, #a3e635 45%, #facc15 65%, #f97316 83%, #dc2626 100%)",
            }}
          />
          <span>High activity</span>
        </div>
      )}
    </div>
  );
}
