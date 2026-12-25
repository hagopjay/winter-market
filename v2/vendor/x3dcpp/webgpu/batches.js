import { C } from '../x3d_c.js';

// Instanced batches of a layer's opaque draws.
//
// Draws that share a mesh, texture group, winding, viewport and scissor become one
// instanced call. The depth test keeps the first writer of an equal depth, so
// a batch may only pull a draw ahead of earlier draws it cannot tie with:
// those whose world boxes, grown by the depth and coverage error, are apart.
// Every other pair keeps its scene order, and with it every tied pixel.

const MAX_CELLS = 27;        // a box spanning more grid cells is tested against every draw
const TESTS_PER_DRAW = 64;   // past this budget the remaining draws keep scene order
const MAX_WAIT = 64;         // frames in scene order between plans that keep failing
const SLACK = 1.25;          // growth of the margins and eye distances a plan stays valid for

/** World distance by which two boxes can be apart while their surfaces still
 *  tie: `scale` per unit of eye distance plus `constant`. It covers 1/8 pixel
 *  of vertex snapping and the rounding of positions and depth. */
export function tieMargin(projection, eye, width, height) {
  const pixel = 2 / Math.min(Math.abs(projection[0]) * width, Math.abs(projection[5]) * height) / 8;
  const rounding = 2 ** -20, origin = Math.hypot(eye[0], eye[1], eye[2]) * rounding;
  return projection[15] ? { scale: rounding, constant: pixel + origin + rounding / Math.abs(projection[10]) }
    : { scale: pixel + rounding, constant: origin };
}

// Lines and points cover whole pixels beyond their box, and particles have none.
const boundsOf = mesh => mesh.topology !== C.X3D_TOPOLOGY_TRIANGLES ? null : mesh.poseBounds || (mesh.lo ? mesh : null);
export const sameRect = (a, b) => a === b || (a.x === b.x && a.y === b.y && a.width === b.width && a.height === b.height);

/** The batches of one layer, kept across frames. A draw is { it, slot, texGroup,
 *  region, scissor, ccw, instanced }; `instanced` lets it join a batch. */
export class BatchPlan {
  constructor() {
    this.valid = false; this.age = MAX_WAIT; this.wait = 0; this.pause = 0;
    this.members = []; this.bySlot = [];
    this.next = new Int32Array(0); this.entry = new Int32Array(0);
    this.starts = new Int32Array(0); this.segments = new Int32Array(0);
    this.batchOf = new Int32Array(0);
  }

  /** Whether the plan still orders `draws` (a subsequence of the scene order),
   *  after re-placing the members whose model or pose changed. */
  accepts(draws, n, eye, margin) {
    if (this.ordered && !(margin.scale <= this.scale && margin.constant <= this.constant &&
        Math.hypot(eye[0] - this.eye[0], eye[1] - this.eye[1], eye[2] - this.eye[2]) <= this.slack)) return false;
    this.tests = TESTS_PER_DRAW * n;
    let previous = -1;
    for (let i = 0; i < n; i++) {
      const draw = draws[i], m = this.bySlot[draw.slot], { it } = draw;
      if (!m || m.index <= previous || m.instanced !== draw.instanced || !sameRect(m.region, draw.region)) return false;
      if (m.instanced && (m.mesh !== it.mesh || m.texGroup !== draw.texGroup || m.ccw !== draw.ccw || !sameRect(m.scissor, draw.scissor))) return false;
      previous = m.index;
      if (!this.ordered) continue;
      if (m.mesh !== it.mesh || m.model !== it.model || m.bounds !== it.mesh.poseBounds) {
        const bounds = boundsOf(it.mesh);
        if (!bounds !== !m.bounded) return false;
        m.mesh = it.mesh; m.model = it.model; m.bounds = it.mesh.poseBounds;
        if (bounds && !this._move(m, bounds)) return false;
      }
    }
    return true;
  }

  /** The calls for the first `n` of `draws`. `all()` lists every opaque draw of the
   *  layer in scene order, for a new plan. When plans fail within a few frames of
   *  each other, only neighbours in scene order share a call for a while. */
  calls(draws, n, all, eye, margin, out) {
    this.age++;
    // A plan refused halfway holds some new boxes and some old: it stays refused.
    if (!(this.valid &&= this.accepts(draws, n, eye, margin))) {
      if (this.pause-- > 0) return this._runs(draws, n, out);
      this.wait = this.age < 8 + this.wait ? Math.min(MAX_WAIT, 2 * this.wait + 1) : 0;
      this.pause = this.wait; this.age = 0;
      this.build(all(), eye, margin);
    }
    return this.list(draws, n, out);
  }

  _runs(draws, n, out) {
    const calls = [];
    let call = null;
    for (let i = 0; i < n; i++) {
      const draw = draws[i], last = call?.draw;
      out[i] = draw.slot;
      if (draw.instanced && last?.instanced && last.it.mesh === draw.it.mesh && last.texGroup === draw.texGroup && last.ccw === draw.ccw &&
          sameRect(last.region, draw.region) && sameRect(last.scissor, draw.scissor)) call.count++;
      else calls.push(call = { draw, first: i, count: draw.instanced ? 1 : 0 });
    }
    return calls;
  }

  /** Plan `draws` in scene order. */
  build(draws, eye, margin) {
    this.valid = true;
    const n = draws.length, keys = new Map();
    if (this.batchOf.length < n) {
      this.boxes = new Float64Array(12 * n); this.cells = new Float64Array(12 * n); this.batchOf = new Int32Array(2 * n);
      this.starts = new Int32Array(2 * n); this.segments = new Int32Array(2 * n);
    }
    this.members.length = n; this.bySlot.length = 0;
    this.large = []; this.entries = 0; this.tests = TESTS_PER_DRAW * n;
    // One key per mesh, texture group, winding and scissor. The viewport splits batches below.
    let keyCount = 0, key = null;
    for (let i = 0; i < n; i++) {
      const { it: { mesh, model }, slot, texGroup, ccw, scissor, region, instanced } = draws[i];
      if (!instanced) keyCount++;
      else if (key?.mesh !== mesh || key.texGroup !== texGroup || key.ccw !== ccw || !sameRect(key.scissor, scissor)) {
        let groups = keys.get(mesh);
        if (!groups) keys.set(mesh, groups = new Map());
        let list = groups.get(texGroup);
        if (!list) groups.set(texGroup, list = []);
        key = list.find(k => k.ccw === ccw && sameRect(k.scissor, scissor));
        if (!key) { list.push(key = { mesh, texGroup, ccw, scissor, batches: [] }); keyCount++; }
      }
      this.bySlot[slot] = this.members[i] = { index: i, key: instanced ? key : null, instanced, mesh, model, bounds: mesh.poseBounds,
        texGroup, ccw, scissor, region, bounded: !!boundsOf(mesh), large: false };
    }
    this.ordered = keyCount > 1;
    if (this.ordered) this._measure(eye, margin);

    // `floor`: no draw joins a batch before it. Batches between two floors form a segment.
    let floor = 0, count = 0, segment = 0, region = n ? draws[0].region : null;
    const { batchOf, segments } = this;
    for (const m of this.members) {
      if (!sameRect(m.region, region)) { floor = count; segment++; region = m.region; }   // boxes compare within one projection
      const last = m.key?.batches.at(-1) ?? -1;
      // Joining an older batch must not pass an earlier draw of a later one that can tie.
      if (last >= floor && (last === count - 1 || this._range(m, last, m.index))) batchOf[m.index] = last;
      else {
        segments[count] = segment;
        m.key?.batches.push(count);
        batchOf[m.index] = count++;
      }
      if (!m.bounded) { floor = count; segment++; }                            // nothing can move across it
      else if (this.ordered) this._insert(m);
    }
    this.batchCount = count;
  }

  /** The calls for `draws` in drawing order: { draw, first, count }, with `count`
   *  instances from `first` in `out`, which receives the item slots, or count 0
   *  for a draw of its own. */
  list(draws, n, out) {
    const { starts, bySlot, batchOf, batchCount } = this, calls = new Array(batchCount).fill(null);
    for (let i = 0; i < n; i++) {
      const batch = batchOf[bySlot[draws[i].slot].index], call = calls[batch];
      if (call) call.count++; else calls[batch] = { draw: draws[i], first: 0, count: 1 };
    }
    for (let b = 0, first = 0; b < batchCount; b++) {
      const call = calls[b];
      if (!call) continue;
      starts[b] = call.first = first;
      first += call.count;
      if (!call.draw.instanced) call.count = 0;
    }
    for (let i = 0; i < n; i++) out[starts[batchOf[bySlot[draws[i].slot].index]]++] = draws[i].slot;
    return calls.filter(Boolean);
  }

  // ---- tie test ----
  // World boxes of all members, and a hashed grid whose cells have twice their typical extent.
  _measure(eye, margin) {
    const { members, boxes } = this, n = members.length;
    this.eye = eye.slice();
    let sum = 0, sized = 0;
    for (const m of members) if (m.bounded) {
      this._box(m, boundsOf(m.mesh));
      const distance = this._distance(6 * m.index);
      if (distance > 0 && distance < Infinity) { sum += Math.log(distance); sized++; }
    }
    this.slack = sized ? Math.exp(sum / sized) * (SLACK - 1) : 0;
    this.scale = margin.scale * SLACK; this.constant = margin.constant * SLACK;
    sum = sized = 0;
    for (const m of members) if (m.bounded) {
      const o = 6 * m.index;
      this._grow(o);
      const extent = Math.max(boxes[o + 3] - boxes[o], boxes[o + 4] - boxes[o + 1], boxes[o + 5] - boxes[o + 2]);
      if (extent > 0 && extent < Infinity) { sum += Math.log(extent); sized++; }
    }
    this.perCell = sized ? Math.exp(-sum / sized) / 2 : 0;
    const size = 2 ** Math.ceil(Math.log2(2 * n));
    if (this.heads?.length === size) this.heads.fill(-1); else this.heads = new Int32Array(size).fill(-1);
  }

  // The world box of the vertices a draw uses.
  _box({ index, model }, { lo, hi }) {
    for (let r = 0, o = 6 * index; r < 3; r++, o++) {
      let a = model[12 + r], b = a;
      for (let c = 0; c < 3; c++) {
        const s = model[4 * c + r], x = s * lo[c], y = s * hi[c];
        if (x < y) { a += x; b += y; } else { a += y; b += x; }
      }
      this.boxes[o] = a; this.boxes[o + 3] = b;
    }
  }
  _distance(o) {
    const { boxes, eye } = this;
    let sum = 0;
    for (let r = 0; r < 3; r++) {
      const d = Math.max(Math.abs(boxes[o + r] - eye[r]), Math.abs(boxes[o + 3 + r] - eye[r]));
      sum += d * d;
    }
    return Math.sqrt(sum);
  }
  _grow(o) {
    const { boxes } = this, margin = (this._distance(o) + this.slack) * this.scale + this.constant;
    for (let r = 0; r < 3; r++) { boxes[o + r] -= margin; boxes[o + 3 + r] += margin; }
  }

  // Sets this.x0..z1 and returns whether the member spans more cells than the grid holds.
  _cells(o) {
    const { boxes: b, perCell: s } = this;
    this.x0 = Math.floor(b[o] * s); this.y0 = Math.floor(b[o + 1] * s); this.z0 = Math.floor(b[o + 2] * s);
    this.x1 = Math.floor(b[o + 3] * s); this.y1 = Math.floor(b[o + 4] * s); this.z1 = Math.floor(b[o + 5] * s);
    return !((this.x1 - this.x0 + 1) * (this.y1 - this.y0 + 1) * (this.z1 - this.z0 + 1) <= MAX_CELLS);
  }

  // The batches this.low..this.high that keep `m` in scene order with the placed
  // members it touches, among the first `end`. False when there is none, `m` would
  // have to come after batch `stop`, or the test budget is spent.
  _range(m, stop, end) {
    this.low = 0; this.high = Infinity;
    if (!m.bounded || this.tests < 0) return false;
    const { index } = m, { large, heads, next, entry } = this;
    if (this._cells(6 * index)) {
      this.tests -= end;
      for (let k = 0; k < end; k++) if (this._touches(index, k) && !this._narrow(index, k, stop)) return false;
      return true;
    }
    this.tests -= large.length;
    for (const k of large) if (this._touches(index, k) && !this._narrow(index, k, stop)) return false;
    const { x0, x1, y0, y1, z0, z1 } = this, mask = heads.length - 1;
    for (let x = x0; x <= x1; x++) for (let y = y0; y <= y1; y++) for (let z = z0; z <= z1; z++)
      for (let e = heads[(Math.imul(x, 73856093) ^ Math.imul(y, 19349663) ^ Math.imul(z, 83492791)) & mask]; e >= 0; e = next[e]) {
        this.tests--;
        if (this._touches(index, entry[e]) && !this._narrow(index, entry[e], stop)) return false;
      }
    return true;
  }
  // NaN bounds count as touching.
  _touches(i, k) {
    const b = this.boxes, o = 6 * i, q = 6 * k;
    return !(b[o] > b[q + 3] || b[o + 3] < b[q] || b[o + 1] > b[q + 4] || b[o + 4] < b[q + 1] || b[o + 2] > b[q + 5] || b[o + 5] < b[q + 2]);
  }
  _narrow(i, k, stop) {
    const batch = this.batchOf[k];
    if (k < i) this.low = Math.max(this.low, batch); else if (k > i) this.high = Math.min(this.high, batch);
    return this.low <= this.high && this.low <= stop;
  }

  _insert(m, again = false) {
    if (this._cells(6 * m.index)) {
      if (!m.large) this.large.push(m.index);
      m.large = true;
      return;
    }
    const { x0, x1, y0, y1, z0, z1, heads, cells } = this, c = 6 * m.index;
    if (again && cells[c] === x0 && cells[c + 1] === y0 && cells[c + 2] === z0 &&
        cells[c + 3] === x1 && cells[c + 4] === y1 && cells[c + 5] === z1) return;
    cells[c] = x0; cells[c + 1] = y0; cells[c + 2] = z0; cells[c + 3] = x1; cells[c + 4] = y1; cells[c + 5] = z1;
    const mask = heads.length - 1;
    for (let x = x0; x <= x1; x++) for (let y = y0; y <= y1; y++) for (let z = z0; z <= z1; z++) {
      if (this.entries === this.next.length) {
        const grown = Math.max(1024, 2 * this.entries), next = new Int32Array(grown), entry = new Int32Array(grown);
        next.set(this.next); entry.set(this.entry);
        this.next = next; this.entry = entry;
      }
      const h = (Math.imul(x, 73856093) ^ Math.imul(y, 19349663) ^ Math.imul(z, 83492791)) & mask, e = this.entries++;
      this.next[e] = heads[h]; this.entry[e] = m.index; heads[h] = e;
    }
  }

  // Give a member its new box. It keeps its batch, or moves to another of its key,
  // where that orders it against everything it now touches. Old grid entries only
  // cost tests, so a plan with many of them is rebuilt.
  _move(m, bounds) {
    const { members, batchOf, segments } = this;
    if (this.entries > 16 * members.length + 1024) return false;
    this._box(m, bounds);
    this._grow(6 * m.index);
    if (!this._range(m, Infinity, members.length)) return false;
    const { low, high } = this, batch = batchOf[m.index];
    if (batch < low || batch > high) {
      const other = m.key?.batches.find(b => b >= low && b <= high && segments[b] === segments[batch]);
      if (other === undefined) return false;
      batchOf[m.index] = other;
    }
    this._insert(m, true);
    return true;
  }
}
