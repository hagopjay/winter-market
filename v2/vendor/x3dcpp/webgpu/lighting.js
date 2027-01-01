import { C } from '../x3d_c.js';
import { SHADOW_SIDE, MAX_SHADOW_FACES, LIGHT_BYTES, MAX_PROJECTORS, EYE_TO_WORLD_OFF,
  FRAME_BYTES, WIDE_STRIDE } from './layout.js';
import { buildOccluders, occluderCount, triangleOrder } from './occluders.js';
import { invert, xformPoint, xformDir, cubeFaceViews, f32, mul32, rowDot3, pointCoord32 } from './math.js';

export const shadowEnabled = l => l.shadows && l.shadow_intensity > 0;

function shadowBounds({ model, mesh }) {
  const lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity];
  const p = mesh.positions;
  for (let i = 0; i < p.length; i += 3) {
    const x = pointCoord32(model, 0, p, i), y = pointCoord32(model, 1, p, i), z = pointCoord32(model, 2, p, i);
    if (!Number.isFinite(x) || !Number.isFinite(y) || !Number.isFinite(z)) continue;
    lo[0] = Math.min(lo[0], x); lo[1] = Math.min(lo[1], y); lo[2] = Math.min(lo[2], z);
    hi[0] = Math.max(hi[0], x); hi[1] = Math.max(hi[1], y); hi[2] = Math.max(hi[2], z);
  }
  return { lo, hi };
}

function shadowRotation(axis) {
  const unit = v => {
    const n = f32(Math.sqrt(v.reduce((s, x) => f32(s + f32(x * x)), 0)));
    return n > 1e-12 ? v.map(x => f32(x / n)) : v;
  };
  const cross = (a, b) => [0, 1, 2].map(i => {
    const j = (i + 1) % 3, k = (i + 2) % 3;
    return f32(f32(a[j] * b[k]) - f32(a[k] * b[j]));
  });
  const d = unit(axis);
  const s = unit(cross(d, Math.abs(d[1]) > f32(0.99) ? [1, 0, 0] : [0, 1, 0]));
  const u = cross(s, d);
  return new Float32Array([s[0], u[0], -d[0], 0, s[1], u[1], -d[1], 0, s[2], u[2], -d[2], 0, 0, 0, 0, 1]);
}

// Match ShadowMap.hpp. Tighten receiver bounds against the host half-spaces,
// retaining the full scope diagonal for off-screen caster depth.
function clipReceivers(lo, hi, clip) {
  for (const axis of [2, 0, 1]) for (const sign of [1, -1]) {
    const plane = c => (axis === 2 && sign === 1 ? 0 : clip[4*c+3]) + sign * clip[4*c+axis];
    let d = plane(3);
    for (let i = 0; i < 3; ++i) d += plane(i) * (plane(i) > 0 ? hi[i] : lo[i]);
    if (d < 0) return false;
    for (let i = 0; i < 3; ++i) {
      if (plane(i) > 0) lo[i] = Math.max(lo[i], f32(hi[i] - d / plane(i)));
      if (plane(i) < 0) hi[i] = Math.min(hi[i], f32(lo[i] - d / plane(i)));
    }
  }
  return true;
}

function shadowFrusta(l, scoped, clip) {
  const translate = p => new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, -p[0], -p[1], -p[2], 1]);
  const proj = new Float32Array(16);
  if (l.type === C.X3D_LIGHT_DIRECTIONAL) {
    const lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity];
    for (const draw of scoped) {
      const bounds = draw.bounds ??= shadowBounds(draw.it);
      for (let i = 0; i < 3; i++) {
        lo[i] = Math.min(lo[i], bounds.lo[i]); hi[i] = Math.max(hi[i], bounds.hi[i]);
      }
    }
    const depth = clip && f32(f32(Math.hypot(...hi.map((v, i) => f32(v - lo[i])))) * (65 / 64));
    if (clip && !clipReceivers(lo, hi, clip)) return [];
    const r = f32(f32(Math.hypot(...hi.map((v, i) => f32(v - lo[i])))) * (0.5 * 65 / 64));
    if (!(r > 0 && Number.isFinite(r) && Number.isFinite(f32(1 / r)) && Math.hypot(...l.direction) > 0)) return [];
    const center = lo.map((v, i) => f32(v + hi[i]) * 0.5);
    proj[0] = proj[5] = 1 / r;
    proj[10] = -0.5 / (clip ? depth : r); proj[14] = 0.5; proj[15] = 1;
    return [{ view: mul32(shadowRotation(l.direction), translate(center)), proj }];
  }
  const near = f32(l.radius / 4096);
  if (!(near > 0 && Number.isFinite(near))) return [];
  const frame = mul32(l.world_to_falloff, translate(l.location));
  proj[0] = proj[5] = 1;
  proj[10] = -4096 / 4095; proj[11] = -1; proj[14] = near * proj[10];
  if (l.type === C.X3D_LIGHT_SPOT && l.cut_off_angle < f32(1.4)) {
    const axis = [0, 1, 2].map(r => rowDot3(frame, r, l.direction));
    if (!(l.cut_off_angle > 0 && Math.hypot(...axis) > 0)) return [];
    proj[0] = proj[5] = 1 / f32(Math.tan(l.cut_off_angle));
    if (!Number.isFinite(proj[0])) return [];
    return [{ view: mul32(shadowRotation(axis), frame), proj }];
  }
  return cubeFaceViews([0, 0, 0]).map(rotation => ({ view: mul32(rotation, frame), proj }));
}

export const lightingMethods = {
  _itemLights(id) {
    const br = this.browser, b = br.b, M = br.M;
    return b.scoped(a => {
      const cnt = a.out();
      let buf = a.bytes(4 * 64);
      br._check(b.fn.x3d_session_item_lights(br.session, id, buf, 64, cnt));
      const n = b.u32(cnt);
      if (n > 64) {
        buf = a.bytes(4 * n);
        br._check(b.fn.x3d_session_item_lights(br.session, id, buf, n, cnt));
      }
      return Array.from(M.HEAPU32.subarray(buf >> 2, (buf >> 2) + n));
    });
  },

  // §42 projectors, the images they project (one atlas) and the items each reaches.
  // `values`: only their values changed, so keep the images and scopes.
  _readProjectors(values) {
    const br = this.browser, b = br.b, M = br.M;
    if (values) {
      b.scoped(a => {
        const out = a.out(); br._check(b.fn.x3d_session_projectors(br.session, out));
        const pp = b.u32(out);
        try {
          this.projectors.forEach((P, i) => Object.assign(P, br._read('x3d_projector_data', b.fn.x3d_projectors_at, pp, i)));
        } finally { b.fn.x3d_projectors_free(pp); }
      });
      return;
    }
    const gen = (this.projectorGen = (this.projectorGen || 0) + 1);
    const read = b.scoped(a => {
      const out = a.out(); br._check(b.fn.x3d_session_projectors(br.session, out));
      const pp = b.u32(out);
      try {
        const cnt = a.out(); br._check(b.fn.x3d_projectors_count(pp, cnt));
        const n = Math.min(MAX_PROJECTORS, b.u32(cnt)), list = [];
        if (!n && !this.projectors.length) return null;
        for (let i = 0; i < n; i++) {
          const P = br._read('x3d_projector_data', b.fn.x3d_projectors_at, pp, i);
          let img = null;
          const [, t] = b.fill('x3d_texture_data', b.fn.x3d_projectors_texture, pp, i);
          if (t) {
            const bytes = t.width * t.height * 4;
            img = { urls: Array.from({ length: t.url_count }, (_, k) => b.xstr(b.read('x3d_string', t.urls + k * 8))), base: b.str(t.base_url),
              width: t.width, height: t.height, rgba: t.rgba && bytes && t.depth <= 1 ? M.HEAPU8.slice(t.rgba, t.rgba + bytes) : null,
              wrap: [t.boundary_mode[0] || (t.repeat_s ? 1 : 3), t.boundary_mode[1] || (t.repeat_t ? 1 : 3)], mag: t.mag_filter, border: t.border_color };
          }
          list.push({ ...P, img });
        }
        const masks = new Map(), buf = a.bytes(4 * 64), got = a.out();
        for (const id of this.items.keys()) {
          let mask = 0;
          if (n && b.fn.x3d_projectors_for_item(pp, br.session, id, buf, 64, got) === C.X3D_OK)
            for (const k of M.HEAPU32.subarray(buf >> 2, (buf >> 2) + Math.min(64, b.u32(got)))) if (k < n) mask |= 1 << k;
          masks.set(id, mask);
        }
        return { list, masks };
      } finally { b.fn.x3d_projectors_free(pp); }
    });
    if (!read) return;
    this.projectors = read.list;
    for (const [id, mask] of read.masks) this.items.get(id).projectorMask = mask;
    this._whenImages(this.projectors.map(P => P.img), imgs => {
      if (gen !== this.projectorGen || this.destroyed) return;
      const { texture, rows } = this._sharedAtlas(imgs);
      this._releaseTexture(this.projectorAtlas);
      this.projectorAtlas = texture;
      this.projectors.forEach((P, i) => { P.region = rows[i] || [0, 1, 1, 0]; });
    });
  },

  // Store each placement's full list: a light that cannot fit in the
  // depth array still contributes, even after eight point lights.
  _writeLightIndices(items) {
    let count = 0;
    for (const it of items) {
      if (it.splats || it.volume) continue;
      it.lightStart = count;
      count += 1 + it.lights.length;
    }
    this.lightIndices = this._pooled(this.lightPool, 0, Math.max(4, 4 * count), GPUBufferUsage.STORAGE);
    if (!count) return;
    const { u } = this._stage(this.lightIndices, count * 4);
    for (const it of items) {
      if (it.splats || it.volume) continue;
      let offset = it.lightStart;
      u[offset++] = it.lights.length;
      for (const i of it.lights) u[offset++] = i;
    }
    this._uploadChanged(this.lightIndices);
  },

  // SceneRender §42.3.1 tests the layer's indexed triangles, including blended
  // shapes and casters outside the projector's scope. Use the placement meshes
  // before particle expansion, viewport clipping and material discards.
  _projectorCasters(layer, view, used) {
    let mask = 0;
    this.projectors.forEach((p, i) => { if (shadowEnabled(p)) mask |= 1 << i; });
    if (!mask || !layer.items.some(it => it.projectorMask & mask)) return null;

    // Cube users contribute to the layer bounds even when excluded from a face.
    const scale = f32(this._bounds(layer.boundsItems || layer.items, true).diag);
    const inverseScale = scale > 0 ? f32(1 / scale) : 1;
    const casters = [];
    for (const { id, mesh, model, castShadow, volume, sourceBrowser } of layer.items) {
      if (!castShadow || mesh.topology !== C.X3D_TOPOLOGY_TRIANGLES || (!volume && !mesh.ib)) continue;
      // Cache the CPU arrays only for meshes used by projector rays. A skin
      // pose or geometry change replaces the mesh, including this cache.
      if (!mesh.indices) {
        const { positions, indices } = (sourceBrowser || this.browser).itemMesh(id, true);
        mesh.positions = positions;
        mesh.indices = indices;
      }
      if (!mesh.indices) continue;
      if (mesh.triangleOrder?.length !== Math.floor(mesh.indices.length / 3))
        mesh.triangleOrder = triangleOrder(mesh.positions, mesh.indices);
      const center = mesh.lo.map((lo, k) => (lo + mesh.hi[k]) / 2);
      casters.push({ positions: mesh.positions, indices: mesh.indices, order: mesh.triangleOrder,
        center: xformPoint(model, center), transform: mul32(view, model) });
    }
    const size = 48 * occluderCount(casters.map(c => c.order.length));  // three 16-byte vectors an element
    if (!size) return null;
    if (size > this.device.limits.maxStorageBufferBindingSize)
      throw new RangeError('projector casters exceed storage binding limit');
    const buffer = this._pooled(this.lightPool, used.lights++, size, GPUBufferUsage.STORAGE);
    // This slot may have held light records. Don't retain a second copy of the casters.
    this.staging.delete(buffer);
    this.device.queue.writeBuffer(buffer, 0, buildOccluders(casters, inverseScale));
    return { mask, inverseScale, binding: { buffer, size } };
  },

  _lighting(draws, layer, view, cameraToWorld, used) {
    const lights = this.lights, faces = [];
    const size = (lights.length + 1) * LIGHT_BYTES;
    const buffer = this._pooled(this.lightPool, used.lights++, size, GPUBufferUsage.STORAGE);
    const { f, u } = this._stage(buffer, size);
    const put = (slot, kind, dir, pos, color, ambient, radius, beam, cutoff, atten) => {
      const o = slot * (LIGHT_BYTES / 4);
      f.set(dir, o); f[o + 3] = kind; f.set(pos, o + 4); f[o + 7] = radius;
      f.set(color, o + 8); f[o + 11] = beam; f.set(ambient, o + 12); f[o + 15] = cutoff; f.set(atten, o + 16);
      return o;
    };
    lights.forEach((l, i) => {
      const kind = l.type === C.X3D_LIGHT_DIRECTIONAL ? 0 : l.type === C.X3D_LIGHT_POINT ? 1 : 2;
      const o = put(i, kind, xformDir(view, l.direction), xformPoint(view, l.location),
        l.color.map(c => c * l.intensity), l.color.map(c => c * l.ambient_intensity),
        l.radius, l.beam_width, l.cut_off_angle, l.attenuation);
      if (kind) {
        const falloff = mul32(l.world_to_falloff, cameraToWorld);
        for (let c = 0; c < 3; c++) f.set(falloff.subarray(4 * c, 4 * c + 3), o + 20 + 4 * c);
      }
      if (!shadowEnabled(l) || faces.length === MAX_SHADOW_FACES) return;
      const scoped = draws.filter(d => d.it.mesh.ib && d.it.mesh.count && d.it.lights.includes(i));
      const casters = scoped.filter(d => !d.blend && d.it.castShadow && d.it.mesh.topology === C.X3D_TOPOLOGY_TRIANGLES);
      if (!casters.length) return;
      const p = layer.camera.hostProjection;
      const views = shadowFrusta(l, scoped, p && mul32(p, view));
      if (!views.length || faces.length + views.length > MAX_SHADOW_FACES) return;
      f[o + 19] = Math.min(1, l.shadow_intensity);
      u[o + 32] = faces.length; u[o + 33] = views.length;
      const masks = this._visibility(views.map(v => mul32(v.proj, v.view)), SHADOW_SIDE, SHADOW_SIDE);
      views.forEach(({ view, proj }, face) => {
        const visible = casters.filter(d => d.it.sourceBrowser || (masks[d.it.id] & (1 << face)));
        faces.push({ view, proj, casters: visible, eyeToClip: mul32(proj, mul32(view, cameraToWorld)) });
      });
    });
    put(lights.length, 0, [0, 0, -1], [0, 0, 0], [1, 1, 1], [0, 0, 0], 0, 0, 0, [1, 0, 0]);   // §23.4.4 headlight
    this._uploadChanged(buffer);
    if (faces.length > (this.shadowDepth?.depthOrArrayLayers || 0)) {
      if (this.shadowDepth) this.frameResources.push(this.shadowDepth);
      this.shadowDepth = this.device.createTexture({ size: [SHADOW_SIDE, SHADOW_SIDE, faces.length],
        format: 'depth32float', usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING });
    }
    return { faces, buffer, depth: this.shadowDepth, occluders: this._projectorCasters(layer, view, used) };
  },

  _drawShadowMaps(encoder, lighting, used) {
    if (!lighting.faces.length) return;
    const depthOnly = (this.shared.depthOnly ??= {});
    const depthPipeline = stride => depthOnly[stride] ??= this.device.createRenderPipeline({
      layout: this.device.createPipelineLayout({ bindGroupLayouts: [this.frameLayout, this.itemLayout] }),
      vertex: { module: this.module, entryPoint: 'vsDepth', buffers: [{ arrayStride: stride * 4,
        attributes: [{ shaderLocation: 0, offset: 0, format: 'float32x3' }] }] },
      depthStencil: { format: 'depth32float', depthWriteEnabled: true, depthCompare: 'less', depthBiasSlopeScale: 1 },
    });
    for (const [layer, face] of lighting.faces.entries()) {
      const target = this._pooled(this.framePool, used.frames++, FRAME_BYTES);
      const { f } = this._stage(target);
      f.set(face.view); f.set(face.proj, 16);
      const inverse = invert(face.view);
      for (let c = 0; c < 3; c++) f.set(inverse.subarray(4 * c, 4 * c + 3), EYE_TO_WORLD_OFF / 4 + 4 * c);
      this._uploadChanged(target);
      const pass = encoder.beginRenderPass({ colorAttachments: [], depthStencilAttachment: {
        view: lighting.depth.createView({ dimension: '2d', baseArrayLayer: layer, arrayLayerCount: 1 }),
        depthLoadOp: 'clear', depthClearValue: 1, depthStoreOp: 'store' } });
      pass.setBindGroup(0, this._frameGroup(target)); // never sample the active depth attachment
      for (const { it, slot, texGroup, ccw } of face.casters) {
        const g = it.mesh;
        const discard = it.clipCount || g.glyph || !it.material.filled || it.material.alpha_mode === C.X3D_ALPHA_MASK;
        if (discard) {
          pass.setPipeline(this._pipeline(g.topology, false, ccw, false, false, 'depth32float', 1, false, false, false, g.stride === WIDE_STRIDE));
          pass.setBindGroup(2, texGroup);
        } else pass.setPipeline(depthPipeline(g.stride));
        pass.setBindGroup(1, this.itemGroup, this.itemOffsets, slot, 1);
        pass.setVertexBuffer(0, g.vb);
        pass.setIndexBuffer(g.ib, 'uint32'); pass.drawIndexed(g.count);
      }
      pass.end();
    }
  }
};
