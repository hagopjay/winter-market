// Runs inside a lane. Drives the tour and turns the stopwatch's frames into numbers.
import { STOPS, LENGTH, pose, stopTime } from './tour.js';
const sleep = ms => new Promise(r => setTimeout(r, ms));
const q = (a, p) => { if (!a.length) return null; const s = [...a].sort((x, y) => x - y); return s[Math.min(s.length - 1, Math.floor(p * s.length))]; };
const r1 = v => v == null ? null : Math.round(v * 10) / 10;
export const summary = f => ({ frames: f.length, ms: r1(q(f.map(x => x.dt), .5)), p95: r1(q(f.map(x => x.dt), .95)), cpu: r1(q(f.map(x => x.cpu), .5)),
  draws: q(f.map(x => x.draws), .5), tris: q(f.map(x => x.tris), .5) });

export function facts(lane) {
  const m = lane.marks, n = probe.net();
  return { id: lane.id, api: probe.api, adapter: probe.adapter, size: probe.canvas ? [probe.canvas.width, probe.canvas.height] : null,
    load: { engine: Math.round(m.engine - m.start), first: Math.round(m.first - m.start), full: Math.round(m.full - m.start) },
    mb: r1(n.bytes / 1e6), files: n.n, programs: probe.programs, textures: probe.textures, bufferMB: r1(probe.bufferBytes / 1e6),
    heapMB: performance.memory ? Math.round(performance.memory.usedJSHeapSize / 1e6) : null, errors: probe.errors.slice(0, 5) };
}

// The moving tour, `speed` times faster than real time. onStep(t) lets the stage follow along.
export async function tour(lane, { speed = 2, onStep } = {}) {
  const marks = []; let on = true;
  await sleep(500); probe.start();
  const t0 = performance.now();
  await new Promise(ok => { const go = () => {
    const t = (performance.now() - t0) / 1000 * speed; if (!on) return;
    lane.seek(Math.min(t, LENGTH)); marks.push([performance.now(), pose(Math.min(t, LENGTH)).stop]); onStep?.(Math.min(t, LENGTH));
    if (t >= LENGTH) { on = false; ok(); } else requestAnimationFrame(go);
  }; go(); });
  await sleep(300);
  const f = probe.stop(), stops = STOPS.map((_, i) => { const a = marks.find(x => x[1] === i)?.[0], b = [...marks].reverse().find(x => x[1] === i)?.[0]; return summary(f.filter(x => x.t >= a && x.t <= b)); });
  return { ...facts(lane), mode: 'tour', all: summary(f), stops };
}

// Standing still at each stop: for slow machines, and for the reference pictures.
export async function stills(lane, { frames = 4, limit = 20000, picture } = {}) {
  const stops = [], all = [];
  for (let i = 0; i < STOPS.length; i++) {
    lane.seek(stopTime(i));
    const d0 = probe.drawn, w0 = performance.now();
    while ((probe.drawn < d0 + 2 || probe.queued() > 1) && performance.now() - w0 < limit) await sleep(30);
    probe.start(); const t0 = performance.now();
    while (probe.stop().length < frames && performance.now() - t0 < limit) { probe.on = true; await sleep(50); }
    const f = probe.stop(); all.push(...f); stops.push(summary(f));
    if (picture) await picture(i, await probe.grab(640));
  }
  return { ...facts(lane), mode: 'stills', all: summary(all), stops };
}
