// The casters of shadowed projectors as a tree the fragment shader walks
// (ProjectorNode in shaders/surface/data.slang), as the native host builds
// it in src/occluders.rs.
import { pointCoord32 } from './math.js';

const LEAF = 4, WORDS = 12;

// Positions along a Morton curve, ten bits per axis, as indices of `centers`.
function mortonOrder(centers) {
  const n = centers.length / 3, order = new Uint32Array(n);
  const lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity];
  for (let i = 0; i < centers.length; i++) {
    const k = i % 3, v = centers[i];
    if (v < lo[k]) lo[k] = v;
    if (v > hi[k]) hi[k] = v;
  }
  const spread = v => {
    v = (v | v << 16) & 0x030000ff;
    v = (v | v << 8) & 0x0300f00f;
    v = (v | v << 4) & 0x030c30c3;
    return (v | v << 2) & 0x09249249;
  };
  // Code and index share the 53 bits of a sort key.
  const keys = new Float64Array(n), indexRange = 2 ** 23;
  if (n > indexRange) return order.map((_, i) => i);
  for (let i = 0; i < n; i++) {
    let code = 0;
    for (let k = 0; k < 3; k++) {
      const cell = (centers[3 * i + k] - lo[k]) / (hi[k] - lo[k]) * 1023;
      code |= spread(cell > 0 ? Math.min(1023, Math.floor(cell)) : 0) << k;
    }
    keys[i] = code * indexRange + i;
  }
  keys.sort();
  return order.map((_, i) => keys[i] % indexRange);
}

/** The triangles of a mesh, neighbours close together. Any order draws the
 * same shadow, so a pose keeps the order of the mesh it moves. */
export function triangleOrder(positions, indices) {
  const n = Math.floor(indices.length / 3), centers = new Float32Array(3 * n);
  for (let i = 0; i < 3 * n; i++)
    for (let k = 0; k < 3; k++) centers[3 * Math.floor(i / 3) + k] += positions[3 * indices[i] + k] / 3;
  return mortonOrder(centers);
}

/** Elements of the tree over casters of these triangle counts. */
export const occluderCount = counts =>
  Math.max(0, counts.reduce((sum, n) => sum + (n && n + 2 * Math.ceil(n / LEAF)), 0) - 1);

/** The tree over casters { positions, indices, order, center, transform }, in
 * the space the transforms lead to times `scale`. */
export function buildOccluders(casters, scale) {
  casters = casters.filter(c => c.order.length);
  const words = new Float32Array(WORDS * occluderCount(casters.map(c => c.order.length)));
  const skips = new Uint32Array(words.buffer);
  let at = 0;
  // Each box is written after its content, from the boxes or corners there.
  const close = (o, x0, y0, z0, x1, y1, z1) => {
    // Rays within the rounding of a face still enter.
    const far = Math.max(Math.abs(x0), Math.abs(y0), Math.abs(z0), Math.abs(x1), Math.abs(y1), Math.abs(z1));
    const pad = Math.min(1 + far, 1e30) * 2 ** -18;
    words[o] = x0 - pad; words[o + 1] = y0 - pad; words[o + 2] = z0 - pad;
    words[o + 4] = x1 + pad; words[o + 5] = y1 + pad; words[o + 6] = z1 + pad;
    skips[o + 3] = at / WORDS;
    return o;
  };
  const join = (o, a, b) => close(o,
    Math.min(words[a], words[b]), Math.min(words[a + 1], words[b + 1]), Math.min(words[a + 2], words[b + 2]),
    Math.max(words[a + 4], words[b + 4]), Math.max(words[a + 5], words[b + 5]), Math.max(words[a + 6], words[b + 6]));
  const triangles = (c, from, to) => {
    const o = at;
    at += WORDS;
    if (to - from > LEAF) {
      const half = from + Math.ceil(Math.ceil((to - from) / LEAF) / 2) * LEAF;
      return join(o, triangles(c, from, half), triangles(c, half, to));
    }
    const { positions, indices, order, transform } = c;
    let x0 = Infinity, y0 = Infinity, z0 = Infinity, x1 = -Infinity, y1 = -Infinity, z1 = -Infinity;
    for (let i = from; i < to; i++) for (let j = 0; j < 3; j++, at += 4) {
      const p = 3 * indices[3 * order[i] + j];
      const x = words[at] = pointCoord32(transform, 0, positions, p) * scale;
      const y = words[at + 1] = pointCoord32(transform, 1, positions, p) * scale;
      const z = words[at + 2] = pointCoord32(transform, 2, positions, p) * scale;
      x0 = Math.min(x0, x); y0 = Math.min(y0, y); z0 = Math.min(z0, z);
      x1 = Math.max(x1, x); y1 = Math.max(y1, y); z1 = Math.max(z1, z);
    }
    // A corner that is not a number must not hide the other triangles.
    if (Number.isNaN(x0 + y0 + z0)) return close(o, -1e30, -1e30, -1e30, 1e30, 1e30, 1e30);
    return close(o, x0, y0, z0, x1, y1, z1);
  };
  const subtree = order => {
    if (order.length === 1) { const c = casters[order[0]]; return triangles(c, 0, c.order.length); }
    const o = at, half = order.length >> 1;
    at += WORDS;
    return join(o, subtree(order.subarray(0, half)), subtree(order.subarray(half)));
  };
  if (casters.length) subtree(mortonOrder(Float32Array.from(casters.flatMap(c => c.center))));
  return words;
}
