// The tour every renderer is driven along: the scene's own eight viewpoints, joined by arcs.
// pose(t) is a pure function of time, so all six engines see the same camera at the same moment.
export const STOPS = [
  { id: 'arrive', name: 'Arrival', p: [5.57713, 3.97155, 47.4366], o: [1, 0, 0, 0.177546] },
  { id: 'square', name: 'The square', p: [-0.00965857, 4, 27.0308], o: [-1, 0, 0, 0.180154] },
  { id: 'chestnuts', name: 'Chestnut stand', p: [-1.24553, 1.6, 11.9844], o: [0, 0.988076, 0.153966, 3.14159] },
  { id: 'choir', name: 'Sheep choir', p: [-6.46144, 2.99989, 10.2406], o: [0, 0.980893, 0.194546, 3.14159] },
  { id: 'village', name: 'Village houses', p: [1.00846, 1.59307, 15.1691], o: [1, 0, 0, 0.263606] },
  { id: 'sleigh', name: 'Rooftop sleigh', p: [3.61888, 10.7742, -2.39687], o: [-0.582887, 0.791496, 0.183783, 0.75818] },
  { id: 'reindeer', name: 'Reindeer', p: [1.63313, 3, 8.51414], o: [-0.0991436, -0.990122, -0.0991436, 1.58072] },
  { id: 'saloon', name: 'Santa at the bar', p: [17.4016, 1.87999, 10.2034], o: [-1, 0, 0, 0.385908] },
];
export const DWELL = 3, TRAVEL = 3, LEG = DWELL + TRAVEL, LENGTH = STOPS.length * LEG - TRAVEL;

const quat = ([x, y, z, a]) => { const n = Math.hypot(x, y, z) || 1, s = Math.sin(a / 2) / n; return [x * s, y * s, z * s, Math.cos(a / 2)]; };
const slerp = (a, b, t) => {
  let d = a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3], s = 1;
  if (d < 0) { d = -d; s = -1; }
  if (d > 0.9995) { const q = a.map((v, i) => v + (s * b[i] - v) * t), n = Math.hypot(...q); return q.map(v => v / n); }
  const w = Math.acos(d), k = Math.sin(w), p = Math.sin((1 - t) * w) / k, r = s * Math.sin(t * w) / k;
  return a.map((v, i) => v * p + b[i] * r);
};
export const rotate = ([x, y, z, w], v) => {
  const t = [2 * (y * v[2] - z * v[1]), 2 * (z * v[0] - x * v[2]), 2 * (x * v[1] - y * v[0])];
  return [v[0] + w * t[0] + y * t[2] - z * t[1], v[1] + w * t[1] + z * t[0] - x * t[2], v[2] + w * t[2] + x * t[1] - y * t[0]];
};
export const axisAngle = q => {
  const s = Math.hypot(q[0], q[1], q[2]);
  return s < 1e-7 ? [0, 1, 0, 0] : [q[0] / s, q[1] / s, q[2] / s, 2 * Math.atan2(s, q[3])];
};
const Q = STOPS.map(s => quat(s.o));

export function pose(t) {
  t = Math.min(Math.max(t, 0), LENGTH);
  const i = Math.min(Math.floor(t / LEG), STOPS.length - 1), u = t - i * LEG;
  if (u <= DWELL || i === STOPS.length - 1) return { p: STOPS[i].p.slice(), q: Q[i], stop: i };
  const s = (u - DWELL) / TRAVEL, e = s * s * (3 - 2 * s), a = STOPS[i].p, b = STOPS[i + 1].p;
  // Lift the path in proportion to the distance, so the camera flies over the stalls and not through them.
  const lift = Math.min(5, Math.hypot(b[0] - a[0], b[2] - a[2]) * 0.3) * 4 * e * (1 - e);
  return { p: [a[0] + (b[0] - a[0]) * e, a[1] + (b[1] - a[1]) * e + lift, a[2] + (b[2] - a[2]) * e], q: slerp(Q[i], Q[i + 1], e), stop: s < 0.5 ? i : i + 1 };
}
export const stopTime = i => i * LEG;
