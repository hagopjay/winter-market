import { mul, invert } from './math.js';

// §24.4.1 Background: the sky/ground colour ramps and the panorama cube behind the
// geometry, drawn as cpu_raster SceneRender drawBackground does (one ray per pixel).
export const BG_BYTES = 816;

export const backgroundMethods = {
  // Background panorama faces (front, back, left, right, top, bottom) into one atlas, CubeFace order.
  _backgroundFaces(L) {
    const gen = (L.bgGen = (L.bgGen || 0) + 1);
    const order = [0, 1, 3, 2, 4, 5], src = new Array(6).fill(null);
    L.env.faces.forEach((fc, k) => { src[order[k]] = fc; });
    const images = src.map(fc => fc && { ...fc, base: fc.baseURL });
    this._whenImages(images, imgs => {
      if (gen !== L.bgGen || this.destroyed || L.dropped) return;
      const { texture, rows } = this._sharedAtlas(imgs);
      this._releaseTexture(L.bgAtlas);
      L.bgAtlas = texture;
      L.bgFaces = rows.map(r => r || [0, 1, 1, 0]);
    });
  },

  _writeBackground(L, cameraToWorld, proj, target, capture) {
    const e = L.env, { f, u } = this._stage(target);
    f.set(mul(invert(Float32Array.from(e.orientation)), cameraToWorld), 0);
    f[16] = proj[0]; f[17] = proj[5]; u[18] = proj[11] === 0 ? 1 : 0; f[19] = 1 - e.transparency;
    const ramp = (cols, angs, o) => {
      const nc = Math.min(16, cols.length / 3), na = Math.min(15, angs.length);
      for (let i = 0; i < nc; i++) { f.set(cols.slice(i * 3, i * 3 + 3), o + i * 4); if (i >= 1 && i - 1 < na) f[o + i * 4 + 3] = angs[i - 1]; }
      return [nc, na];
    };
    [u[20], u[21]] = ramp(e.skyColor, e.skyAngle, 24);
    [u[22], u[23]] = ramp(e.groundColor, e.groundAngle, 88);
    // a ground angle past the last colour still bounds the ground (CPU: groundAngle.back())
    if (e.groundAngle.length && e.groundColor.length / 3 <= e.groundAngle.length) f[88 + Math.min(15, e.groundAngle.length) * 4 + 3] = e.groundAngle[e.groundAngle.length - 1];
    const order = [0, 1, 3, 2, 4, 5];
    f[202] = proj[8]; f[203] = proj[9];
    u[200] = capture ? 1 : 0;
    // A panorama composites over the clear colour and leaves an opaque pixel.
    u[201] = L.target && L.bgAtlas !== this.white ? 1 : 0;
    L.bgFaces.forEach((r, i) => f.set(r, 152 + i * 4));
    e.faces.forEach((fc, k) => { if (!fc) return; const o = 176 + order[k] * 4; u[o] = fc.repeatS ? 1 : 3; u[o + 1] = fc.repeatT ? 1 : 3; u[o + 2] = 1; });
    this._uploadChanged(target);
    const cached = this.bgGroups.get(target);
    if (cached?.atlas === L.bgAtlas) return cached.group;
    const group = this.device.createBindGroup({ layout: this.shared.bgLayout, entries: [{ binding: 0, resource: { buffer: target } },
      { binding: 1, resource: L.bgAtlas.createView() }] });
    this.bgGroups.set(target, { atlas: L.bgAtlas, group });
    return group;
  }
};
