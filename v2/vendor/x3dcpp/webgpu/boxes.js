import { C } from '../x3d_c.js';
import { STRIDE } from './layout.js';
import { f32, pointCoord32 } from './math.js';

// The corners of a box of side 2 around the origin, and its edges.
const CORNERS = Array.from({ length: 8 }, (_, i) => [i & 1 ? 1 : -1, i & 2 ? 1 : -1, i & 4 ? 1 : -1]);
const EDGES = [0, 1, 2, 3, 4, 5, 6, 7, 0, 2, 1, 3, 4, 6, 5, 7, 0, 4, 1, 5, 2, 6, 3, 7];

export const boxMethods = {
  /** The boxes that bboxDisplay asks for (§10.3.1), around their nodes and aligned with the world.
   *  No delta lists them, so read them at each sync. */
  _readBoxes() {
    const br = this.browser, { b } = br;
    const count = b.scoped(a => {
      const n = a.out();
      br._check(b.fn.x3d_session_bbox_display_count(br.session, n));
      return b.u32(n);
    });
    if (count !== this.boxes.length) this.itemsChanged = true;
    this.boxes = Array.from({ length: count }, (_, i) => {
      const box = br._read('x3d_bbox_display_data', b.fn.x3d_session_bbox_display_at, br.session, i);
      const lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity];
      for (const corner of CORNERS) {
        const p = corner.map((c, k) => f32(box.center[k] + f32(f32(box.size[k] * 0.5) * c)));
        for (let k = 0; k < 3; k++) {
          const v = pointCoord32(box.world, k, p);
          lo[k] = Math.min(lo[k], v); hi[k] = Math.max(hi[k], v);
        }
      }
      const model = new Float32Array(16);
      for (let k = 0; k < 3; k++) { model[5 * k] = hi[k] - lo[k]; model[12 + k] = f32(lo[k] + hi[k]) * 0.5; }
      model[15] = 1;
      const old = this.boxes[i];
      const viewport = !box.target && this.layers.find(L => L.ordinal === box.layer)?.viewport || [0, 1, 0, 1];
      const place = { layer: box.layer, target: box.target, viewport, clip: viewport };
      if (old?.model.every((v, k) => v === model[k])) return Object.assign(old, place);
      return { ...this._whiteLines(), id: `box ${i}`, model, ...place };
    });
  },

  // What the boxes share: their edges, in a colour that no light or fog changes.
  _whiteLines() {
    if (this.boxLines) return this.boxLines;
    const vertices = new Float32Array(CORNERS.length * STRIDE);
    CORNERS.forEach((corner, i) => {
      vertices.set(corner.map(c => c / 2), i * STRIDE);
      vertices.fill(1, i * STRIDE + 6, i * STRIDE + 10);
      vertices[i * STRIDE + 10] = -1;
    });
    const mesh = this._uploadMesh({ vertices, indices: new Uint32Array(EDGES), count: EDGES.length, topology: C.X3D_TOPOLOGY_LINES,
      ccw: true, solid: false, glyph: false, hasNormals: false, coords3: 0, stride: STRIDE, hasColors: 0, hasFogDepths: false, hasTexcoords: false,
      attributes: null, attributeStride: 0, positions: new Float32Array(CORNERS.flat().map(c => c / 2)) });
    Object.assign(mesh, { lo: [-0.5, -0.5, -0.5], hi: [0.5, 0.5, 0.5], centroid: [0, 0, 0] });
    const material = this.browser._read('x3d_material_data', () => C.X3D_OK);
    Object.assign(material, { model: C.X3D_MATERIAL_UNLIT, emissive: [1, 1, 1], filled: 1 });
    return this.boxLines = { mesh, material, tex: this._itemTextures({ list: [], boxDefault: false }, C.X3D_MATERIAL_UNLIT),
      isBox: true, particles: false, pointSprite: false, backMaterial: null, program: null, lights: [], castShadow: false, localFog: -1,
      clipCount: 0, projectorMask: 0, envStart: 0, envCount: 0 };
  }
};
