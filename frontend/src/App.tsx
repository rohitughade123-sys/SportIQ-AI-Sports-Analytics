import { useEffect, useRef, useState } from "react";
import {
  Activity,
  Cpu,
  Flame,
  Pause,
  Play,
  Route,
  Square,
  Trash2,
  Trophy,
  Upload,
} from "lucide-react";
import { api, btn, btnPrimary, fmt, teamColorHex } from "./api";
import FootballDashboard from "./components/football/FootballDashboard";
import TacticalMiniMapOverlay, {
  type PlayerQuickStat,
  type TacticalFrameData,
} from "./components/football/TacticalMiniMapOverlay";
import TennisDashboard from "./components/tennis/TennisDashboard";

export default function App() {
  const [sport, setSport] = useState<"football" | "tennis">("football");
  const [videos, setVideos] = useState<any[]>([]);
  const [v, setV] = useState<any>(null);
  const [dets, setDets] = useState<Record<number, any[]>>({});
  const [ballMap, setBallMap] = useState<Record<number, any>>({});
  const [an, setAn] = useState<any>(null);
  const [sys, setSys] = useState<any>(null);
  const [err, setErr] = useState("");
  const [t, setT] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [speed, setSpeed] = useState(1);
  const [boxes, setBoxes] = useState(true);
  const [showBall, setShowBall] = useState(true);
  const [trails, setTrails] = useState(false);
  const [heat, setHeat] = useState(false);
  const [heatTeam, setHeatTeam] = useState("");
  const [heatTid, setHeatTid] = useState<number | null>(null);
  const [imgsz, setImgsz] = useState(640);
  const [tacticalData, setTacticalData] = useState<TacticalFrameData | null>(null);
  const [currentFrame, setCurrentFrame] = useState(0);
  const [selTid, setSelTid] = useState<number | null>(null);
  const [playerStatsMap, setPlayerStatsMap] = useState<Record<number, PlayerQuickStat>>({});

  const vd = useRef<HTMLVideoElement>(null);
  const cv = useRef<HTMLCanvasElement>(null);
  const S = useRef<any>({});
  const TR = useRef<Record<number, number[][]>>({});
  const lastFrameRef = useRef(-1);
  S.current = { dets, ballMap, sel: selTid, boxes, showBall, trails, v, an };

  const fail = (e: any) => setErr(e.message || String(e));
  const refresh = () => api("/videos").then(setVideos).catch(fail);

  const load = (id: string, sp?: string) => {
    Promise.all([
      api(`/videos/${id}/detections`),
      api(`/videos/${id}/ball`),
      api(`/videos/${id}/analytics`),
    ])
      .then(([d, b, a]) => {
        setDets(d.frames);
        const bm: Record<number, any> = {};
        for (const pt of b.points || []) bm[pt.frame] = pt;
        setBallMap(bm);
        setAn(a);
        TR.current = {};
        for (const f in d.frames) {
          for (const x of d.frames[f]) {
            (TR.current[x[0]] ||= []).push([+f, (x[3] + x[5]) / 2, x[6]]);
          }
        }
        const effectiveSport = sp || a?.sport;
        if (effectiveSport === "football") {
          api(`/videos/${id}/football/tactical-frames`)
            .then((tf) => setTacticalData(tf))
            .catch(() => setTacticalData(null));
        } else {
          setTacticalData(null);
        }
      })
      .catch(fail);
  };

  const open = (id: string) =>
    api(`/videos/${id}`)
      .then((x) => {
        setV(x);
        setSport(x.sport);
        setDets({});
        setBallMap({});
        setAn(null);
        setTacticalData(null);
        setPlayerStatsMap({});
        setSelTid(null);
        setCurrentFrame(0);
        lastFrameRef.current = -1;
        setErr("");
        setT(0);
        setHeat(false);
        setHeatTeam("");
        setHeatTid(null);
        setSpeed(1);
        if (x.status === "done") load(x.id, x.sport);
      })
      .catch(fail);

  useEffect(() => {
    refresh();
    api("/system").then(setSys).catch(() => {});
  }, []);

  useEffect(() => {
    if (v?.status !== "processing") return;
    const i = setInterval(() => {
      api(`/videos/${v.id}`)
        .then((x) => {
          setV(x);
          if (x.status !== "processing") {
            refresh();
            if (x.status === "done") load(x.id);
          }
        })
        .catch(fail);
    }, 1000);
    return () => clearInterval(i);
  }, [v?.status, v?.id]);

  useEffect(() => {
    let raf = 0;
    const loop = () => {
      const c = cv.current;
      const p = vd.current;
      const s = S.current;
      if (c && p && s.v) {
        const W = p.clientWidth;
        const H = p.clientHeight;
        if (c.width !== W || c.height !== H) {
          c.width = W;
          c.height = H;
        }
        const g = c.getContext("2d")!;
        g.clearRect(0, 0, W, H);
        const k = W / s.v.width;
        const f = Math.round(p.currentTime * s.v.fps);
        if (f !== lastFrameRef.current) {
          lastFrameRef.current = f;
          setCurrentFrame(f);
        }
        const teamColors = s.an?.summary?.team_colors;

        if (s.trails) {
          for (const key in TR.current) {
            const tid = +key;
            const pts = TR.current[tid].filter(
              (q) => q[0] <= f && (tid === s.sel || q[0] > f - 75)
            );
            if (pts.length < 2) continue;
            g.strokeStyle = tid === s.sel ? "#facc15" : "rgba(56,189,248,0.65)";
            g.lineWidth = tid === s.sel ? 3 : 1.5;
            g.beginPath();
            pts.forEach((q, idx) =>
              idx ? g.lineTo(q[1] * k, q[2] * k) : g.moveTo(q[1] * k, q[2] * k)
            );
            g.stroke();
          }
        }

        if (s.boxes) {
          for (const d of s.dets[f] || []) {
            const [tid, team, _conf, x1, y1, x2, y2] = d;
            const col = teamColorHex(team, teamColors);
            g.strokeStyle = tid === s.sel ? "#facc15" : col;
            g.lineWidth = tid === s.sel ? 3.5 : 1.8;
            g.strokeRect(x1 * k, y1 * k, (x2 - x1) * k, (y2 - y1) * k);
            g.fillStyle = "rgba(9,9,11,0.75)";
            const lbl = `#${tid}`;
            g.font = "600 10px Inter, system-ui, sans-serif";
            const tw = g.measureText(lbl).width;
            const ly = Math.max(12, y1 * k - 3);
            g.fillRect(x1 * k, ly - 10, tw + 5, 12);
            g.fillStyle = tid === s.sel ? "#facc15" : col;
            g.fillText(lbl, x1 * k + 2.5, ly - 1);
          }
        }

        if (s.showBall) {
          const arc: any[] = [];
          for (let df = -10; df <= 0; df++) {
            const bp = s.ballMap[f + df];
            if (bp) arc.push(bp);
          }
          if (arc.length >= 2) {
            g.strokeStyle = "rgba(250,204,21,0.85)";
            g.lineWidth = 2.5;
            g.beginPath();
            arc.forEach((pt, idx) =>
              idx ? g.lineTo(pt.x * k, pt.y * k) : g.moveTo(pt.x * k, pt.y * k)
            );
            g.stroke();
          }
          const currBall = s.ballMap[f];
          if (currBall) {
            g.strokeStyle = "#facc15";
            g.lineWidth = 2.5;
            g.beginPath();
            g.arc(currBall.x * k, currBall.y * k, 7, 0, Math.PI * 2);
            g.stroke();
          }
        }
      }
      raf = requestAnimationFrame(loop);
    };
    raf = requestAnimationFrame(loop);
    return () => cancelAnimationFrame(raf);
  }, []);

  const seek = (sec: number) => {
    if (vd.current) vd.current.currentTime = sec;
  };

  const upload = (f?: File) => {
    if (!f) return;
    const fd = new FormData();
    fd.append("sport", sport);
    fd.append("file", f);
    setErr("");
    api("/videos", { method: "POST", body: fd })
      .then((x) => {
        refresh();
        open(x.id);
      })
      .catch(fail);
  };

  const startAnalysis = () =>
    api(`/videos/${v.id}/analyze?imgsz=${imgsz}`, { method: "POST" })
      .then(() => setV({ ...v, status: "processing", progress: 0 }))
      .catch(fail);

  const removeVideo = (x: any, e: React.MouseEvent) => {
    e.stopPropagation();
    if (!window.confirm(`Delete "${x.name}"?`)) return;
    api(`/videos/${x.id}`, { method: "DELETE" })
      .then(() => {
        if (v?.id === x.id) setV(null);
        refresh();
      })
      .catch(fail);
  };

  const demoOnly = Boolean(sys?.demo_only);

  const sportVideos = videos.filter((x) => x.sport === sport);

  return (
    <div className="min-h-screen bg-zinc-950 text-sm text-zinc-200 lg:grid lg:grid-cols-[265px_1fr]">
      <aside className="flex flex-col gap-3 border-b border-zinc-800/90 bg-zinc-950 p-4 lg:sticky lg:top-0 lg:h-screen lg:overflow-y-auto lg:border-b-0 lg:border-r">
        <div className="flex items-center justify-between">
          <div>
            <div className="text-lg font-bold tracking-tight text-zinc-100">
              Sport<span className="text-emerald-400">IQ</span> AI
            </div>
            <div className="text-[11px] text-zinc-500">Football & Tennis Analytics</div>
          </div>
          <Trophy size={18} className="text-emerald-400" />
        </div>

        <div className="grid grid-cols-2 gap-1 rounded-xl border border-zinc-800 bg-zinc-900 p-1">
          {(["football", "tennis"] as const).map((sp) => (
            <button
              key={sp}
              onClick={() => {
                setSport(sp);
                const first = videos.find((x) => x.sport === sp);
                if (first) open(first.id);
                else setV(null);
              }}
              className={`rounded-lg px-2 py-1.5 text-xs font-semibold capitalize transition ${
                sport === sp
                  ? "bg-emerald-500 text-zinc-950"
                  : "text-zinc-400 hover:bg-zinc-800 hover:text-zinc-200"
              }`}
            >
              {sp}
            </button>
          ))}
        </div>

        {demoOnly ? (
          <div className="rounded-lg border border-emerald-500/30 bg-emerald-500/10 px-3 py-2 text-center text-[11px] font-medium text-emerald-300">
            Public Demo Mode · Uploads Disabled
          </div>
        ) : (
          <label className={`${btnPrimary} w-full cursor-pointer justify-center py-2`}>
            <Upload size={13} /> Upload {sport} Video
            <input type="file" accept="video/*" hidden onChange={(e) => upload(e.target.files?.[0])} />
          </label>
        )}

        <div className="mt-1 text-[11px] font-medium uppercase tracking-wider text-zinc-500">
          {sport} Videos & Demos
        </div>
        <div className="space-y-1.5">
          {sportVideos.map((x) => (
            <div
              key={x.id}
              onClick={() => open(x.id)}
              role="button"
              tabIndex={0}
              className={`flex cursor-pointer items-start justify-between gap-2 rounded-lg border p-2.5 transition ${
                v?.id === x.id
                  ? "border-emerald-500/80 bg-zinc-900"
                  : "border-zinc-800 bg-zinc-900/40 hover:border-zinc-700"
              }`}
            >
              <div className="min-w-0 flex-1">
                <div className="truncate text-xs font-medium text-zinc-100">{x.name}</div>
                <div className="mt-0.5 text-[11px] text-zinc-500">
                  {x.is_demo ? "Demo · " : ""}
                  {x.status} · {fmt(x.duration)} · {x.width}×{x.height}
                </div>
              </div>
              {!demoOnly && !x.is_demo && (
                <button
                  onClick={(e) => removeVideo(x, e)}
                  className="rounded p-1 text-zinc-500 hover:bg-red-950/60 hover:text-red-400"
                  title="Delete upload"
                >
                  <Trash2 size={13} />
                </button>
              )}
            </div>
          ))}
          {sportVideos.length === 0 && (
            <div className="rounded-lg border border-dashed border-zinc-800 p-3 text-xs text-zinc-500">
              No {sport} videos yet. Upload one above.
            </div>
          )}
        </div>

        {sys && (
          <div className="mt-auto border-t border-zinc-800/80 pt-3 text-[11px] text-zinc-500">
            <div className="flex items-center gap-1.5">
              <Cpu size={12} className="text-emerald-400" />
              <span className="truncate">{sys.device}</span>
            </div>
          </div>
        )}
      </aside>

      <main className="min-w-0 space-y-4 p-4 lg:p-6">
        {err && (
          <div className="rounded-xl border border-red-800/80 bg-red-950/60 p-3 text-xs text-red-200">
            {err}
          </div>
        )}

        {!v && (
          <div className="mx-auto max-w-3xl space-y-4 py-10">
            <div className="rounded-2xl border border-zinc-800 bg-gradient-to-br from-zinc-900 via-zinc-950 to-emerald-950/30 p-8">
              <div className="inline-flex items-center gap-1.5 rounded-full border border-emerald-500/30 bg-emerald-500/10 px-3 py-1 text-xs font-medium text-emerald-300">
                <Activity size={13} /> Multi-Sport Performance & Tactical Intelligence
              </div>
              <h1 className="mt-4 text-3xl font-bold tracking-tight text-zinc-50">
                SportIQ AI — Football & Tennis
              </h1>
              <p className="mt-2 text-sm text-zinc-400">
                Dedicated computer-vision pipelines for Football (BoT-SORT + GMC, CIELAB team
                clustering, proximity ball-control proxy) and Tennis (rally segmentation, hybrid
                ball tracking, estimated bounce detection).
              </p>
              <div className="mt-5 flex flex-wrap gap-3">
                {videos
                  .filter((x) => x.is_demo)
                  .map((d) => (
                    <button key={d.id} className={btnPrimary} onClick={() => open(d.id)}>
                      <Play size={13} /> Launch {d.sport === "football" ? "Football" : "Tennis"} Demo
                    </button>
                  ))}
              </div>
            </div>
          </div>
        )}

        {v && (
          <>
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div>
                <div className="flex items-center gap-2">
                  <span className="rounded-md bg-emerald-500/15 px-2 py-0.5 text-[10px] font-semibold uppercase text-emerald-300">
                    {v.sport}
                  </span>
                  <h1 className="text-lg font-semibold text-zinc-100">{v.name}</h1>
                </div>
                <div className="text-xs text-zinc-500">
                  {fmt(v.duration)} · {v.width}×{v.height} · {v.fps.toFixed(2)} fps · {v.frames} frames
                  {v.device ? ` · ${v.device}` : ""}
                </div>
              </div>
              {!demoOnly && (
                <div className="flex flex-wrap items-center gap-2">
                  <select
                    className="rounded-lg border border-zinc-700 bg-zinc-900 px-2 py-1.5 text-xs"
                    value={imgsz}
                    onChange={(e) => setImgsz(+e.target.value)}
                  >
                    {[480, 640, 960].map((n) => (
                      <option key={n} value={n}>
                        Size {n}px
                      </option>
                    ))}
                  </select>
                  <button
                    className={btnPrimary}
                    disabled={v.status === "processing"}
                    onClick={startAnalysis}
                  >
                    {v.status === "done" ? "Re-analyse" : "Start Analysis"}
                  </button>
                </div>
              )}
            </div>

            {v.status === "processing" && (
              <div className="h-2 overflow-hidden rounded-full bg-zinc-800">
                <div
                  className="h-full bg-emerald-500 transition-all"
                  style={{ width: `${Math.round(v.progress * 100)}%` }}
                />
              </div>
            )}

            <div
              className="relative mx-auto w-full overflow-hidden rounded-xl border border-zinc-800 bg-black shadow-lg"
              style={{ aspectRatio: `${v.width}/${v.height}`, maxWidth: `calc(65vh * ${v.width / v.height})` }}
            >
              <video
                ref={vd}
                src={`/api/videos/${v.id}/file`}
                className="block h-full w-full"
                onLoadedMetadata={(e) => {
                  e.currentTarget.playbackRate = speed;
                }}
                onTimeUpdate={(e) => setT(e.currentTarget.currentTime)}
                onPlay={() => setPlaying(true)}
                onPause={() => setPlaying(false)}
              />
              {heat && (
                <img
                  src={`/api/videos/${v.id}/heatmap.png${
                    heatTid !== null ? `?tid=${heatTid}` : heatTeam ? `?team=${heatTeam}` : ""
                  }`}
                  className="pointer-events-none absolute inset-0 h-full w-full object-fill opacity-65"
                />
              )}
              <canvas ref={cv} className="pointer-events-none absolute left-0 top-0" />
              {v.sport === "football" && v.status === "done" && (
                <TacticalMiniMapOverlay
                  data={tacticalData}
                  currentFrame={currentFrame}
                  selectedTid={selTid}
                  onSelectPlayer={setSelTid}
                  playerStatsMap={playerStatsMap}
                />
              )}
            </div>

            <div className="flex flex-wrap items-center gap-2">
              <button
                className={btn}
                onClick={() => (playing ? vd.current?.pause() : vd.current?.play())}
              >
                {playing ? <Pause size={13} /> : <Play size={13} />}
                {playing ? "Pause" : "Play"}
              </button>
              <input
                type="range"
                className="min-w-40 flex-1 accent-emerald-400"
                min={0}
                max={v.duration}
                step={0.04}
                value={t}
                onChange={(e) => seek(+e.target.value)}
              />
              <span className="w-24 text-right font-mono text-xs text-zinc-400">
                {fmt(t)} / {fmt(v.duration)}
              </span>
              {[0.25, 0.5, 0.75, 1, 1.25, 1.5, 2].map((s) => (
                <button
                  key={s}
                  className={`${btn} ${speed === s ? "border-emerald-500 text-emerald-300" : ""}`}
                  onClick={() => {
                    setSpeed(s);
                    if (vd.current) vd.current.playbackRate = s;
                  }}
                >
                  {s}x
                </button>
              ))}
            </div>

            {v.status === "done" && (
              <>
                <div className="flex flex-wrap items-center gap-2">
                  <button className={btn} onClick={() => setBoxes(!boxes)}>
                    <Square size={12} /> Boxes {boxes ? "on" : "off"}
                  </button>
                  <button className={btn} onClick={() => setShowBall(!showBall)}>
                    Ball Arc {showBall ? "on" : "off"}
                  </button>
                  <button className={btn} onClick={() => setTrails(!trails)}>
                    <Route size={12} /> Trails {trails ? "on" : "off"}
                  </button>
                  <button className={btn} onClick={() => setHeat(!heat)}>
                    <Flame size={12} /> Heatmap {heat ? "on" : "off"}
                  </button>
                </div>

                {v.sport === "football" ? (
                  <FootballDashboard
                    vid={v.id}
                    summary={an?.summary}
                    events={an?.events || []}
                    onSeek={seek}
                    heatTeam={heatTeam}
                    heatTid={heatTid}
                    selectedTid={selTid}
                    onSelectPlayer={setSelTid}
                    onPlayersLoaded={(list) => {
                      const mp: Record<number, PlayerQuickStat> = {};
                      for (const p of list) {
                        mp[p.tid] = {
                          tid: p.tid,
                          team: p.team,
                          avg_speed_kmh: p.avg_speed_kmh,
                          distance_m: p.distance_m,
                        };
                      }
                      setPlayerStatsMap(mp);
                    }}
                    onHeatFilter={(tm, pTid) => {
                      setHeatTeam(tm);
                      setHeatTid(pTid);
                      setHeat(true);
                    }}
                  />
                ) : (
                  <TennisDashboard
                    vid={v.id}
                    summary={an?.summary}
                    events={an?.events || []}
                    onSeek={seek}
                  />
                )}
              </>
            )}
          </>
        )}
      </main>
    </div>
  );
}
