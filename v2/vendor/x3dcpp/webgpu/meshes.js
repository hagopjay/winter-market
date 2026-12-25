import { C } from '../x3d_c.js';
import { STRIDE, WIDE_STRIDE, TC3, TC_WEIGHTS, WEIGHTED_COORDS } from './layout.js';
import { indexRuns, packAttributes } from './programs.js';
import { f32, mul } from './math.js';

// Sharing equal meshes keeps a CPU copy of each distinct one to compare against.
const SHARED_MESH_BYTES = 1 << 20, SHARED_TOTAL_BYTES = 64 << 20;
const SHARED_CANDIDATES = 8;          // meshes compared per hash

const words = a => a && new Uint32Array(a.buffer, a.byteOffset, a.length);
function hashWords(a, h) {
  for (let i = 0; i < a.length; i++) h = Math.imul(h ^ a[i], 16777619);
  return h;
}
function sameWords(a, b) {
  if (!a || !b) return a === b;
  if (a.length !== b.length) return false;
  for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) return false;
  return true;
}

/** Box and mean of packed positions. The mean is a blended item's sort key, so it
 *  is summed in float32 like the reference renderer's. */
function extent(p) {
  const lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity], sum = [0, 0, 0];
  for (let i = 0; i < p.length; i += 3) for (let k = 0; k < 3; k++) {
    lo[k] = Math.min(lo[k], p[i + k]); hi[k] = Math.max(hi[k], p[i + k]); sum[k] = f32(sum[k] + p[i + k]);
  }
  return { lo, hi, centroid: p.length ? sum.map(s => f32(s / (p.length / 3))) : sum };
}

export const meshMethods = {
  // Geometry nodes with equal data (every default Box) share one upload, so their
  // items can be drawn as instances. Compares the feed's streams (null for an
  // absent one) before they are packed: { equal } is the upload to use, otherwise
  // the result identifies the new one. Poses rewrite their own buffers and never
  // come here.
  _meshIdentity(streams, flags) {
    const data = streams.map(words), bytes = data.reduce((sum, a) => sum + (a ? a.byteLength : 0), 0);
    if (bytes > SHARED_MESH_BYTES) return null;
    const key = [...flags, ...data.map(a => a ? a.length : -1), data.reduce((h, a) => a ? hashWords(a, h) : h, 0x811c9dc5 | 0)].join();
    const candidates = this.sharedMeshes.get(key) ?? [];
    const equal = candidates.find(g => g.identity.data.every((a, i) => sameWords(a, data[i])));
    if (equal) return { equal };
    if (candidates.length >= SHARED_CANDIDATES || this.sharedMeshBytes + bytes > SHARED_TOTAL_BYTES) return null;
    return { key, bytes, data: data.map(a => a && a.slice()) };
  },

  _destroyMesh(g) { g.vb.destroy(); g.ib?.destroy(); g.ab?.destroy(); this._releaseSkin(g.skin); },

  // Free the uploads no item draws.
  _sweepMeshes() {
    const live = new Set(Array.from(this.items.values(), it => it.mesh));
    for (const [key, g] of this.meshes) if (!live.has(g)) {
      this._destroyMesh(g); this.meshes.delete(key);
      if (!g.identity) continue;
      const { key: identity, bytes } = g.identity, rest = this.sharedMeshes.get(identity).filter(other => other !== g);
      this.sharedMeshBytes -= bytes;
      if (rest.length) this.sharedMeshes.set(identity, rest); else this.sharedMeshes.delete(identity);
    }
  },

  // ---- feed ----
  _readMesh(id, cameraToWorld, base, shared, rest = false) {
    const br = this.browser, b = br.b, M = br.M;
    return b.scoped(a => {
      const out = a.out();
      if (cameraToWorld) {
        const right = a.bytes(12), up = a.bytes(12);
        M.HEAPF32.set(cameraToWorld.subarray(0, 3), right >> 2);
        M.HEAPF32.set(cameraToWorld.subarray(4, 7), up >> 2);
        br._check(b.fn.x3d_session_item_particle_mesh(br.session, id, right, up, out));
      } else br._check((rest ? b.fn.x3d_session_item_mesh : b.fn.x3d_session_item_deformed_mesh)(br.session, id, out));
      const mp = b.u32(out);
      try {
        const m = br._read('x3d_mesh_data', b.fn.x3d_mesh_view, mp), n = m.vertex_count;
        const f32 = (p, k) => p ? M.HEAPF32.subarray(p >> 2, (p >> 2) + n * k) : null;
        const P = f32(m.positions, 3), N = f32(m.normals, 3), Cc = f32(m.colors, 4), FD = f32(m.fog_depths, 1);
        // The feed has no skin flag on additions. Only share a USE's upload
        // when the placement draws the base positions and normals.
        const matches = (a, b) => {
          if (!a || !b) return a === b;
          if (a.length !== b.length) return false;
          for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) return false;
          return true;
        };
        const atRest = base && matches(P, base.positions) && matches(N, base.normals);
        if (atRest && shared) return null;
        const sets = [];
        for (let k = 0; k < Math.min(4, m.texcoord_set_count); k++) {
          const o = a.out();
          sets.push(b.fn.x3d_mesh_texcoord_set_at(mp, k, o) === C.X3D_OK && b.u32(o) ? M.HEAPF32.subarray(b.u32(o) >> 2, (b.u32(o) >> 2) + n * 2) : null);
        }
        const atlasUv = m.glyph_mesh && m.texcoords ? f32(m.texcoords, 2) : null;
        if (!sets.length && m.texcoords) sets.push(f32(m.texcoords, 2));
        // The authored 3D coordinates of each channel, whose set is the last one past the mesh's own.
        const o3 = a.out(), channels = read => [0, 1, 2, 3].map(k =>
          read(mp, Math.min(k, Math.max(1, m.texcoord_set_count) - 1), o3) === C.X3D_OK ? b.u32(o3) : 0);
        const channels3 = channels(b.fn.x3d_mesh_texcoord_set3_at);
        const weights = m.topology === C.X3D_TOPOLOGY_TRIANGLES ? channels(b.fn.x3d_mesh_texcoord_weights_at).map(p => f32(p, 1)) : [];
        const weighted = weights.some(Boolean);
        const authored3 = [...new Set(channels3.filter(Boolean))];
        const coords3 = channels3.reduce((mask, p, k) => p ? mask | 1 << k : mask, weighted ? WEIGHTED_COORDS : 0);
        const wide = weighted || authored3.length > 1 && m.topology === C.X3D_TOPOLOGY_TRIANGLES;
        const tc3 = (wide ? channels3 : authored3.slice(0, 1)).map(p => f32(p, 3));
        const indices = m.index_count ? M.HEAPU32.subarray(m.indices >> 2, (m.indices >> 2) + m.index_count) : null;
        // The program's §31.4.2 inputs. Meshes with any are not compared for sharing.
        const named = Array.from({ length: m.vertex_attribute_count }, (_, k) => {
          const v = br._read('x3d_vertex_attribute_data', b.fn.x3d_mesh_vertex_attribute_at, mp, k);
          return { name: b.str(v.name), components: v.components, values: f32(v.values, v.components) };
        });
        const identity = atRest && !named.length ? this._meshIdentity([P, N, Cc, FD, atlasUv, indices, ...sets, ...tc3, ...weights],
          [sets.length, coords3, m.topology, !!m.ccw, !!m.solid, !!m.glyph_mesh, !!m.color_alpha]) : null;
        if (identity?.equal) return identity;
        const S = wide ? WIDE_STRIDE : STRIDE, v = new Float32Array(n * S);
        // §33.2.4 default over the bounding box (Texture3D.hpp texCoords3Of), used when a 3D texture asks for it.
        const blo = [Infinity, Infinity, Infinity], bhi = [-Infinity, -Infinity, -Infinity];
        for (let i = 0; i < n * 3; i++) { blo[i % 3] = Math.min(blo[i % 3], P[i]); bhi[i % 3] = Math.max(bhi[i % 3], P[i]); }
        const binv = blo.map((l, k) => bhi[k] - l > 0 ? 1 / (bhi[k] - l) : 0);
        for (let i = 0; i < n; i++) {
          v.set(P.subarray(i * 3, i * 3 + 3), i * S);
          if (N) v.set(N.subarray(i * 3, i * 3 + 3), i * S + 3);
          if (Cc) v.set(Cc.subarray(i * 4, i * 4 + 4), i * S + 6); else v.fill(1, i * S + 6, i * S + 10);
          v[i * S + 10] = FD ? FD[i] : -1;
          for (let k = 0; k < 4; k++) {
            const set = sets[Math.min(k, sets.length - 1)];
            if (set) { v[i * S + 11 + 2 * k] = set[2 * i]; v[i * S + 12 + 2 * k] = set[2 * i + 1]; }
          }
          // A glyph quad's atlas coordinates (x3d_mesh_data.texcoords) ride in set 3; its sets are the surface's.
          if (atlasUv) { v[i * S + 17] = atlasUv[2 * i]; v[i * S + 18] = atlasUv[2 * i + 1]; }
          tc3.forEach((set, k) => { if (set) v.set(set.subarray(i * 3, i * 3 + 3), i * S + TC3 + 3 * k); });
          if (wide) for (let k = 0; k < 4; k++) v[i * S + TC_WEIGHTS + k] = weights[k]?.[i] ?? 1;
          if (!coords3) { v[i * S + TC3] = (P[i * 3] - blo[0]) * binv[0]; v[i * S + TC3 + 1] = (P[i * 3 + 1] - blo[1]) * binv[1]; v[i * S + TC3 + 2] = (bhi[2] - P[i * 3 + 2]) * binv[2]; }
        }
        const idx = indices && indices.slice();
        return { vertices: v, ...packAttributes(named, n), hasFogDepths: !!FD, hasTexcoords: !!sets.length, identity, atRest, poseBounds: atRest ? null : { lo: blo, hi: bhi },
          positions: this.fitShadows ? P?.slice() : null,
          indices: idx, count: idx ? idx.length : n, topology: m.topology,
          ccw: !!m.ccw, solid: !!m.solid && !m.glyph_mesh, glyph: !!m.glyph_mesh, hasNormals: !!N, coords3, stride: S, hasColors: Cc ? (m.color_alpha ? 2 : 1) : 0 };
      } finally { b.fn.x3d_mesh_free(mp); }
    });
  },
  _mesh(id, previousPose) {
    // sceneWorldBounds and transparent sorting use the base mesh. Pose
    // deltas only change the vertices drawn in the colour and depth passes.
    if (previousPose?.skin) return this._skinMesh(id, previousPose);
    const base = previousPose ? null : this.browser.itemMesh(id);
    const skin = !previousPose && this._readSkin(id);
    if (skin) return this._skinMesh(id, null, base, skin);
    const source = base && this.browser.itemMeshKey(id);
    const shared = base && (this.meshes.get(source) ?? this.meshAliases.get(source));
    const m = this._readMesh(id, null, base, shared);
    if (!m) return shared;
    if (m.equal) { this.meshAliases.set(source, m.equal); return m.equal; }
    // A shared upload outlives the node it was read from, whose identity can be reused.
    const key = m.identity ? `shared:${this.meshSerial++}` : m.atRest ? source : `pose:${id}`;
    const g = this._uploadMesh(m, this.meshes.get(key));
    if (m.identity) {
      this.meshAliases.set(source, g);
      this.sharedMeshes.set(m.identity.key, [...(this.sharedMeshes.get(m.identity.key) ?? []), g]);
      this.sharedMeshBytes += m.identity.bytes;
    }
    if (previousPose || shared) {
      const { lo, hi, centroid } = previousPose || shared;
      Object.assign(g, { lo, hi, centroid });
    } else {
      Object.assign(g, extent(base.positions || []));
    }
    this.meshes.set(key, g);
    return g;
  },

  // A skin placement draws its own vertex buffer: the base mesh, with
  // positions and normals rewritten by the skin compute pass at each pose.
  _skinMesh(id, previous, base, skin) {
    let g = previous;
    if (!g) {
      const m = this._readMesh(id, null, null, null, true);
      g = this._uploadMesh(m, this.meshes.get(`pose:${id}`));
      this._releaseSkin(this.meshes.get(`pose:${id}`)?.skin);
      Object.assign(g, { ...extent(base.positions || []), skin, basePositions: base.positions, atRest: false });
      this.meshes.set(`pose:${id}`, g);
    }
    const positions = this._poseSkin(id, g, g.basePositions);
    const lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity];
    for (let i = 0; i < positions.length; i++) { lo[i % 3] = Math.min(lo[i % 3], positions[i]); hi[i % 3] = Math.max(hi[i % 3], positions[i]); }
    g.poseBounds = { lo, hi };
    g.positions = positions;
    return g;
  },

  _uploadMesh(m, previous) {
    const d = this.device;
    const upload = (data, usage, buf) => {
      if (!buf || buf.size < data.byteLength) {
        buf?.destroy();
        buf = d.createBuffer({ size: Math.max(16, data.byteLength), usage: usage | GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
      }
      d.queue.writeBuffer(buf, 0, data);
      return buf;
    };
    const vb = upload(m.vertices, GPUBufferUsage.VERTEX, previous?.vb);
    if (!m.indices) previous?.ib?.destroy();
    const ib = m.indices ? upload(m.indices, GPUBufferUsage.INDEX, previous?.ib) : null;
    const primGroup = m.topology !== C.X3D_TOPOLOGY_TRIANGLES && ib ? this._primGroup(vb, ib) : null;
    const lines = m.topology === C.X3D_TOPOLOGY_LINES;
    if (!m.attributes) previous?.ab?.destroy();
    const ab = m.attributes ? upload(m.attributeData, GPUBufferUsage.VERTEX, previous?.ab) : null;
    const streams = new Set([C.X3D_SHADER_STREAM_POSITION, ...m.hasNormals ? [C.X3D_SHADER_STREAM_NORMAL] : [],
      ...m.hasColors ? [C.X3D_SHADER_STREAM_COLOR] : [], ...m.hasFogDepths ? [C.X3D_SHADER_STREAM_FOG_DEPTH] : []]);
    // What a program's vertex state depends on.
    const vertexLayout = [...streams, m.glyph, m.coords3, m.stride, m.attributeStride,
      ...Array.from(m.attributes ?? [], ([name, { offset, components }]) => `${name}:${offset}:${components}`)].join();
    return { ...m, attributeData: null, ab, streams, vertexLayout, runs: m.topology === C.X3D_TOPOLOGY_POINTS && m.indices ? indexRuns(m.indices) : null, vertices: lines ? m.vertices : null, indices: lines ? m.indices : null, vb, ib, primGroup,
      triangleOrder: previous?.triangleOrder };
  },

  _primGroup(vb, ib, dash = this.solidDash) {
    return this.device.createBindGroup({ layout: this.shared.primLayout, entries: [
      { binding: 0, resource: { buffer: vb } }, { binding: 1, resource: { buffer: ib || this.solidDash } },
      { binding: 2, resource: { buffer: dash } }] });
  },

  // §12.4.4 a dashed line (LineProperties applied, linetype 2-5): each segment's pattern offset, as Rasterizer
  // drawLines accumulates it: the clipped screen length of the segments before it in its chain, a chain
  // restarting where a segment does not begin at the previous one's end. Null for anything drawn solid.
  _dashGroup(it, view, region, n) {
    const g = it.mesh, m = it.material;
    if (g.topology !== C.X3D_TOPOLOGY_LINES || !g.primGroup || !g.indices || !m.line_applied || !(m.line_type >= 2 && m.line_type <= 5)) return null;
    const mvp = mul(this._projection(region.width / region.height), mul(view, it.model));
    const V = g.vertices, I = g.indices, segs = Math.floor(I.length / 2), data = new Float32Array(3 + segs);
    data[0] = m.line_type; data[1] = Math.max(1, m.linewidth_scale > 0 ? m.linewidth_scale : 1); data[2] = 1;
    // The ends in clip space. Along a chain the last one is the next one's first.
    let a = [0, 0, 0, 0], b = [0, 0, 0, 0], along = 0;
    const place = (c, i) => {
      const o = i * STRIDE, x = V[o], y = V[o + 1], z = V[o + 2];
      for (let r = 0; r < 4; r++) c[r] = mvp[r] * x + mvp[4 + r] * y + mvp[8 + r] * z + mvp[12 + r];
    };
    for (let s = 0; s < segs; s++) {
      if (s > 0 && I[2 * s] === I[2 * s - 1]) [a, b] = [b, a];
      else { along = 0; place(a, I[2 * s]); }
      place(b, I[2 * s + 1]);
      data[3 + s] = along;
      let enter = 0, leave = 1;
      for (let k = 0; k < 6; k++) {                 // vsLine: x, y against w; z against [0, w]
        const axis = k >> 1, sg = k & 1 ? 1 : -1;
        const da = axis < 2 ? a[3] + sg * a[axis] : sg < 0 ? a[2] : a[3] - a[2];
        const db = axis < 2 ? b[3] + sg * b[axis] : sg < 0 ? b[2] : b[3] - b[2];
        if (da < 0 && db < 0) leave = -1;
        else if (da < 0) enter = Math.max(enter, da / (da - db));
        else if (db < 0) leave = Math.min(leave, da / (da - db));
      }
      if (enter > leave) continue;
      const at = (r, t) => a[r] + (b[r] - a[r]) * t, wa = at(3, enter), wb = at(3, leave);
      if (!(wa > 0 && wb > 0)) continue;
      along += Math.hypot((at(0, leave) / wb - at(0, enter) / wa) * region.width, (at(1, leave) / wb - at(1, enter) / wa) * region.height) / 2;
    }
    let buf = this.dashPool[n];
    if (!buf || buf.size < data.byteLength) {
      buf?.destroy();
      buf = this.dashPool[n] = this.device.createBuffer({ size: Math.max(16, data.byteLength), usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    }
    this.device.queue.writeBuffer(buf, 0, data);
    return this._primGroup(g.vb, g.ib, buf);
  }
};
