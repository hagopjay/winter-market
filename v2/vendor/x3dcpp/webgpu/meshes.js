import { C } from '../x3d_c.js';
import { STRIDE } from './layout.js';
import { mul } from './math.js';

export const meshMethods = {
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
        const S = STRIDE, v = new Float32Array(n * S);
        const sets = [];
        for (let k = 0; k < Math.min(4, m.texcoord_set_count); k++) {
          const o = a.out();
          sets.push(b.fn.x3d_mesh_texcoord_set_at(mp, k, o) === C.X3D_OK && b.u32(o) ? M.HEAPF32.subarray(b.u32(o) >> 2, (b.u32(o) >> 2) + n * 2) : null);
        }
        const atlasUv = m.glyph_mesh && m.texcoords ? f32(m.texcoords, 2) : null;
        if (!sets.length && m.texcoords) sets.push(f32(m.texcoords, 2));
        const o3 = a.out();
        const T3 = b.fn.x3d_mesh_texcoord_set3_at(mp, 0, o3) === C.X3D_OK ? b.u32(o3) : 0;
        const tc3 = T3 ? M.HEAPF32.subarray(T3 >> 2, (T3 >> 2) + n * 3) : null;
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
          if (tc3) v.set(tc3.subarray(i * 3, i * 3 + 3), i * S + 19);
          else { v[i * S + 19] = (P[i * 3] - blo[0]) * binv[0]; v[i * S + 20] = (P[i * 3 + 1] - blo[1]) * binv[1]; v[i * S + 21] = (bhi[2] - P[i * 3 + 2]) * binv[2]; }
        }
        const idx = m.index_count ? M.HEAPU32.slice(m.indices >> 2, (m.indices >> 2) + m.index_count) : null;
        return { vertices: v, atRest, poseBounds: atRest ? null : { lo: blo, hi: bhi },
          positions: this.fitShadows ? P?.slice() : null,
          indices: idx, count: idx ? idx.length : n, topology: m.topology,
          ccw: !!m.ccw, solid: !!m.solid && !m.glyph_mesh, glyph: !!m.glyph_mesh, hasNormals: !!N, hasTc3: !!tc3, hasColors: Cc ? (m.color_alpha ? 2 : 1) : 0 };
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
    const shared = base && this.meshes.get(source);
    const m = this._readMesh(id, null, base, shared);
    if (!m) return shared;
    const key = m.atRest ? source : `pose:${id}`;
    const g = this._uploadMesh(m, this.meshes.get(key));
    if (previousPose || shared) {
      const { lo, hi, centroid } = previousPose || shared;
      Object.assign(g, { lo, hi, centroid });
    } else {
      const lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity], centroid = [0, 0, 0];
      const p = base.positions || [], n = p.length / 3;
      for (let i = 0; i < p.length; i += 3) for (let k = 0; k < 3; k++) {
        lo[k] = Math.min(lo[k], p[i + k]); hi[k] = Math.max(hi[k], p[i + k]); centroid[k] += p[i + k] / n;
      }
      Object.assign(g, { lo, hi, centroid });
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
      const lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity], centroid = [0, 0, 0];
      const p = base.positions || [], n = p.length / 3;
      for (let i = 0; i < p.length; i += 3) for (let k = 0; k < 3; k++) {
        lo[k] = Math.min(lo[k], p[i + k]); hi[k] = Math.max(hi[k], p[i + k]); centroid[k] += p[i + k] / n;
      }
      Object.assign(g, { lo, hi, centroid, skin, basePositions: base.positions, atRest: false });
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
    const primGroup = m.topology !== C.X3D_TRIANGLES && ib ? this._primGroup(vb, ib) : null;
    const lines = m.topology === C.X3D_LINES;
    return { ...m, vertices: lines ? m.vertices : null, indices: lines ? m.indices : null, vb, ib, primGroup };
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
    if (g.topology !== C.X3D_LINES || !g.primGroup || !g.indices || !m.line_applied || !(m.line_type >= 2 && m.line_type <= 5)) return null;
    const mvp = mul(this._projection(region.width / region.height), mul(view, it.model));
    const V = g.vertices, I = g.indices, segs = Math.floor(I.length / 2), data = new Float32Array(2 + segs);
    data[0] = m.line_type; data[1] = Math.max(1, m.linewidth_scale > 0 ? m.linewidth_scale : 1);
    const clipOf = i => { const o = i * STRIDE, x = V[o], y = V[o + 1], z = V[o + 2];
      return [0, 1, 2, 3].map(r => mvp[r] * x + mvp[4 + r] * y + mvp[8 + r] * z + mvp[12 + r]); };
    let along = 0;
    for (let s = 0; s < segs; s++) {
      if (s === 0 || I[2 * s] !== I[2 * s - 1]) along = 0;
      data[2 + s] = along;
      const a = clipOf(I[2 * s]), b = clipOf(I[2 * s + 1]);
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
      const pa = a.map((v, k) => v + (b[k] - v) * enter), pb = a.map((v, k) => v + (b[k] - v) * leave);
      if (!(pa[3] > 0 && pb[3] > 0)) continue;
      const sx = c => (c[0] / c[3] * 0.5 + 0.5) * region.width, sy = c => (c[1] / c[3] * 0.5 + 0.5) * region.height;
      along += Math.hypot(sx(pb) - sx(pa), sy(pb) - sy(pa));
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
