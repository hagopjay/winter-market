import { C } from '../x3d_c.js';
import { contentKey } from './textures.js';
import { mul, invert, xformPoint, xformDir } from './math.js';

// X3D §41 volumes (cpu_raster VolumeRender.hpp over runtime/extract/VolumeTrace.hpp): one ray per
// pixel of the box's screen rectangle, marched front to back to the depth already drawn, the style
// chain applied per sample; blended back to front over the frame without writing depth.
const VOL_FRAME_FLOATS = 80, VOL_LIGHT_FLOATS = 40, VOL_STYLE_FLOATS = 60, VOL_TEX_WORDS = 8;

export const volumeMethods = {
  // A §41 volume item: its data, styles and textures (x3d_session_item_volume), with the iso
  // values and styles VolumeDesc::isoValues / isoStyleFor resolve.
  _readVolume(id, info) {
    const br = this.browser, b = br.b, M = br.M;
    const images = [];
    const vol = b.scoped(a => {
      const out = a.out();
      br._check(b.fn.x3d_session_item_volume(br.session, id, out));
      const h = b.u32(out);
      try {
        const d = br._read('x3d_volume_data', b.fn.x3d_volume_view, h);
        const limit = this.device.limits.maxStorageBufferBindingSize;
        if (d.texture_count * VOL_TEX_WORDS * 4 > limit || d.total_style_count * VOL_STYLE_FLOATS * 4 > limit || d.surface_value_count * 8 > limit)
          throw new RangeError('volume data exceeds storage binding limit');
        const textures = [], styles = [];
        for (let k = 0; k < d.total_style_count; k++) styles.push(br._read('x3d_volume_style_data', b.fn.x3d_volume_style_at, h, k));
        for (let k = 0; k < d.texture_count; k++) {
          const t = br._read('x3d_texture_data', b.fn.x3d_volume_texture_at, h, k);
          const depth = Math.max(1, t.depth), n = t.width * t.height * depth;
          if (!t.rgba && t.url_count) {
            const urls = Array.from({ length: t.url_count }, (_, j) => b.xstr(b.read('x3d_string', t.urls + j * 8)));
            images.push({ k, urls, base: b.str(t.base_url), options: { volume: t.source === C.X3D_TEXTURE_SOURCE_3D, generation: t.refresh_generation } });
          }
          textures.push(t.rgba && n ? { w: t.width, h: t.height, d: depth, comps: t.components || 4, rgba: M.HEAPU8.slice(t.rgba, t.rgba + n * 4) } : null);
        }
        const surface = d.surface_values ? Array.from(M.HEAPF32.subarray(d.surface_values >> 2, (d.surface_values >> 2) + d.surface_value_count)) : [];
        const disabled = new Uint32Array(8);
        for (let i = 0; i < Math.min(256, d.segment_enabled_count); i++)
          if (!M.HEAPU8[d.segment_enabled + i]) disabled[i >> 5] |= 1 << (i & 31);
        return { kind: d.kind, dims: Array.from(d.dimensions), voxels: d.voxels, gradients: d.gradients, segIds: d.segment_identifiers,
          styleCount: d.style_count, contour: d.contour_step_size, tolerance: d.surface_tolerance, surface, disabled, textures, styles };
      } finally { b.fn.x3d_volume_free(h); }
    });
    // Volume.hpp isoValues and isoStyleFor.
    const f = Math.fround, sv = vol.surface, indices = new Map();
    let values = [];
    if (sv.length === 1 && vol.contour !== 0) {
      const base = sv[0], step = Math.abs(vol.contour), kLo = Math.ceil((0 - base) / step), kHi = Math.floor((1 - base) / step);
      if (Number.isFinite(base) && Number.isFinite(step) && kHi >= kLo && kHi - kLo < 256) {
        for (let i = 0; i <= kHi - kLo; i++) { const k = kLo + i, v = k === 0 ? base : f(base + k * step); if (v >= 0 && v <= 1) values.push(v); }
      } else if (base >= 0 && base <= 1) values.push(base);
      if (base > 1) values.push(base);
      indices.set(base, 0);
      for (const v of values) if (!indices.has(v)) indices.set(v, indices.size);
    } else {
      sv.forEach((v, i) => { if (!indices.has(v)) indices.set(v, i); });
      values = sv.sort((x, y) => x - y);
    }
    vol.surfaces = new Float32Array(values.length * 2);
    values.forEach((v, i) => vol.surfaces.set([v, Math.min(indices.get(v), vol.styleCount - 1)], 2 * i));
    const half = vol.dims.map(x => x / 2);
    const it = { id, volume: vol, mesh: { lo: half.map(x => -x), hi: half, topology: C.X3D_TOPOLOGY_TRIANGLES },
      model: br.itemTransform(id), layer: info.layer, target: info.render_target,
      castShadow: !!info.cast_shadow, localFog: info.local_fog, viewport: Array.from(info.viewport), lights: this._itemLights(id), tex: { texSlots: [], gpu: [] } };
    for (const { k, urls, base, options } of images) {
      const install = img => {
        if (!img || this.destroyed || it.tex.released) return;
        vol.textures[k] = { w: img.width, h: img.height, d: img.depth, comps: img.components || 4, rgba: img.rgba };
        // A frame may have drawn without this image while it was loading.
        if (it.vres !== undefined) {
          for (const resource of it.tex.gpu) resource.destroy();
          it.tex.gpu.length = 0;
          this._releaseTexture(it.tex.atlas);
          it.tex.atlas = null;
          it.vres = undefined;
        }
      };
      this._whenDecoded(this._decodeURL(urls, base, options), install);
    }
    return it;
  },

  // Pack x-fastest RGBA8 data consecutively. Array layers are pages, so a large
  // voxel grid and small transfer tables need neither equal dimensions nor a layer per slice.
  _volumeAtlas(it, records) {
    const d = this.device, { maxTextureDimension2D: max, maxTextureArrayLayers } = d.limits;
    let count = 0, slices = 0;
    it.volume.textures.forEach((t, k) => {
      if (!t) return;
      records.set([t.w, t.h, t.d, count, t.comps], k * VOL_TEX_WORDS);
      count += t.w * t.h * t.d;
      slices += t.d;
    });
    const layers = Math.min(maxTextureArrayLayers, Math.max(slices, Math.ceil(count / (max * max))));
    const w = Math.ceil(Math.sqrt(count / layers)), h = Math.ceil(count / (w * layers));
    if (w > max || h > max || count > 0x100000000) throw new RangeError('volume exceeds texture array limits');
    // Kept across a re-read of the same voxels: a style or clip change uploads only the tables.
    const key = `voxels:${it.volume.textures.map(t => t ? `${t.w}x${t.h}x${t.d}:${contentKey(t.rgba)}` : '-')}`;
    it.tex.atlas = this._cachedTexture(key, () => this._uploadAtlas(it.volume.textures, w, h, layers));
    return it.tex.atlas.createView({ dimension: '2d-array' });
  },

  _uploadAtlas(textures, w, h, layers) {
    const d = this.device;
    const atlas = d.createTexture({ size: [w, h, layers], format: 'rgba8unorm', usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST });
    const page = new Uint8Array(w * h * 4);
    let layer = 0, used = 0;
    const flush = () => {
      d.queue.writeTexture({ texture: atlas, origin: [0, 0, layer++] }, page, { bytesPerRow: w * 4 }, [w, h]);
      used = 0;
    };
    for (const t of textures) if (t) {
      for (let i = 0; i < t.rgba.length;) {
        const n = Math.min(page.length - used, t.rgba.length - i);
        page.set(t.rgba.subarray(i, i + n), used);
        i += n; used += n;
        if (used === page.length) flush();
      }
    }
    if (used) flush();
    return atlas;
  },

  _volumeResources(it) {
    if (it.vres !== undefined) return it.vres;
    const v = it.volume, d = this.device;
    if (!v.textures[v.voxels]) return it.vres = null;
    const textures = new Uint32Array(v.textures.length * VOL_TEX_WORDS);
    const atlas = this._volumeAtlas(it, textures);
    // Each style emits at most two ops, so the op buffer fits whenever the styles do.
    // Flatten each top-level program once. Only composed children contribute
    // to the first opacity map used for shadows (VolumeTrace densityStyle).
    const ops = [];
    const emit = i => {
      const S = v.styles[i];
      if (!S?.enabled) return -1;
      if (S.kind === C.X3D_VOLUME_STYLE_COMPOSED) {
        let density = -1;
        for (let k = 0; k < S.child_count; k++) {
          const child = emit(S.first_child + k);
          if (density < 0) density = child;
        }
        return density;
      }
      if (S.kind === C.X3D_VOLUME_STYLE_BLENDED) {
        if (!v.textures[S.voxels]) return -1;
        const style = !S.child_count ? 0 : v.styles[S.first_child].enabled ? 1 : 2; // none, on, disabled
        ops.push(1, i, S.voxels, style);
        if (style === 1) emit(S.first_child);
        ops.push(2, i, 0, 0);
      } else if (S.kind !== C.X3D_VOLUME_STYLE_PROJECTION) ops.push(0, i, 0, 0);
      return S.kind === C.X3D_VOLUME_STYLE_OPACITY_MAP ? i : -1;
    };
    // A storage binding needs room for at least one record, even for empty lists.
    const f = new Float32Array(Math.max(1, v.styles.length) * VOL_STYLE_FLOATS), meta = new Int32Array(f.buffer);
    v.styles.forEach((S, i) => {
      const off = i * VOL_STYLE_FLOATS;
      f.set([S.kind, S.enabled, S.surface_normals, S.transfer_function, S.retained_opacity, S.boundary_opacity, S.opacity_factor, S.color_steps,
        ...S.orthogonal_color, ...S.parallel_color, ...S.edge_color,
        S.gradient_threshold, S.projection_type, S.intensity_threshold, S.silhouette_boundary_opacity,
        S.silhouette_retained_opacity, S.silhouette_sharpness, S.lighting, S.shadows,
        S.has_material, S.ambient_intensity, S.shininess, S.transparency,
        ...S.diffuse, S.voxels, ...S.specular, S.weight_constant1, ...S.emissive, S.weight_constant2,
        ...S.cool_color, ...S.warm_color, S.weight_function1, S.weight_function2, S.weight_transfer_function1, S.weight_transfer_function2], off);
      if (i < v.styleCount) {
        const first = ops.length / 4, density = emit(i);
        meta.set([density, first, ops.length / 4 - first], off + 56);
      }
    });
    const commands = ops.length ? new Int32Array(ops) : new Int32Array(4);
    const tables = [textures, f, commands, v.surfaces.length ? v.surfaces : new Float32Array(2)].map(data => {
      const buffer = d.createBuffer({ size: data.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
      it.tex.gpu.push(buffer);
      d.queue.writeBuffer(buffer, 0, data);
      return buffer;
    });
    return it.vres = { atlas, tables };
  },

  // Per-frame volume record (shaders/volume/data.slang Vol): camera, frame, region and the item's
  // fog. The lights in the volume's frame are a second record.
  _writeVolume(it, slot, view, proj, regionFb, headlight) {
    const v = it.volume, m = it.model, inv = invert(m);
    const lights = [];
    for (const li of it.lights) { const L = this.lights[li]; if (L) lights.push(L); }
    if (headlight) lights.push({ type: C.X3D_LIGHT_DIRECTIONAL, color: [1, 1, 1], intensity: 1, ambient_intensity: 0,
      direction: xformDir(invert(view), [0, 0, -1]), location: [0, 0, 0], attenuation: [1, 0, 0], radius: 100, beam_width: 1.5708, cut_off_angle: 0.7854 });
    const size = 4 * Math.max(1, lights.length) * VOL_LIGHT_FLOATS;
    if (size > this.device.limits.maxStorageBufferBindingSize) throw new RangeError('volume lights exceed storage binding limit');
    const f = new Float32Array(VOL_FRAME_FLOATS), l = new Float32Array(size / 4);
    f.set(invert(mul(proj, view)), 0); f.set(inv, 16); f.set(m, 32); f.set(regionFb, 48);
    f.set([...v.dims, v.kind], 52);
    f.set([v.voxels, v.gradients, v.segIds, lights.length], 56);
    f.set([v.tolerance, v.surfaces.length / 2, v.styleCount], 60);
    new Uint32Array(f.buffer).set(v.disabled, 64);
    const fog = this._fogOf(it);
    if (fog.visibility_range > 0) f.set([...fog.color, fog.fog_type === C.X3D_FOG_EXPONENTIAL ? 2 : 1], 72);
    f.set([...xformPoint(invert(view), [0, 0, 0]), fog.visibility_range], 76);
    const norm = x => { const n = Math.hypot(...x); return n > 0 ? x.map(c => c / n) : [0, 0, 0]; };
    lights.forEach((L, i) => {
      const o = i * VOL_LIGHT_FLOATS, kind = L.type === C.X3D_LIGHT_DIRECTIONAL ? 0 : L.type === C.X3D_LIGHT_POINT ? 1 : 2;
      l.set([kind, L.intensity, L.ambient_intensity, L.radius], o);
      l.set([...L.color, L.beam_width], o + 4);
      l.set([...norm(xformDir(inv, L.direction.map(c => -c))), L.cut_off_angle], o + 8);
      l.set(xformPoint(inv, L.location), o + 12); l.set(L.location, o + 16); l.set(L.direction, o + 20); l.set(L.attenuation, o + 24);
      if (kind) l.set(L.world_to_falloff.slice(0, 12), o + 28);
    });
    const frame = this._pooled(this.volumePool, 2 * slot, f.byteLength);
    const records = this._pooled(this.volumePool, 2 * slot + 1, size, GPUBufferUsage.STORAGE);
    this.device.queue.writeBuffer(frame, 0, f);
    this.device.queue.writeBuffer(records, 0, l);
    return { frame, records };
  },

  // VolumeRender.hpp: the screen rectangle of the box (the whole region when a corner is behind the eye).
  _volumeRect(it, viewProj, region) {
    const d = it.volume.dims, lo = [1e9, 1e9], hi = [-1e9, -1e9];
    for (let c = 0; c < 8; c++) {
      const w = xformPoint(it.model, [(c & 1 ? 0.5 : -0.5) * d[0], (c & 2 ? 0.5 : -0.5) * d[1], (c & 4 ? 0.5 : -0.5) * d[2]]);
      const m = viewProj, cw = m[3] * w[0] + m[7] * w[1] + m[11] * w[2] + m[15];
      if (cw <= 1e-6) return region;
      const ndc = xformPoint(m, w);
      for (let k = 0; k < 2; k++) {
        let x = ndc[k] / cw;
        x = Number.isFinite(x) ? Math.min(2, Math.max(-2, x)) : x > 0 ? 2 : -2;
        lo[k] = Math.min(lo[k], x); hi[k] = Math.max(hi[k], x);
      }
    }
    const x0 = Math.max(region.x, region.x + Math.floor((lo[0] * 0.5 + 0.5) * region.width));
    const x1 = Math.min(region.x + region.width, region.x + Math.ceil((hi[0] * 0.5 + 0.5) * region.width) + 1);
    const y0 = Math.max(region.y, region.y + Math.floor((lo[1] * 0.5 + 0.5) * region.height));
    const y1 = Math.min(region.y + region.height, region.y + Math.ceil((hi[1] * 0.5 + 0.5) * region.height) + 1);
    return { x: x0, y: y0, width: Math.max(0, x1 - x0), height: Math.max(0, y1 - y0) };
  }
};
