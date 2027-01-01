import { C, STRUCTS } from '../x3d_c.js';
import { ENV_BYTES, SLOTS, TEX_BYTES, TEXS_BYTES } from './layout.js';
import { mul, mul32, invert } from './math.js';
import { sharedPipelines, pipelineMethods } from './pipelines.js';
import { meshMethods } from './meshes.js';
import { boxMethods } from './boxes.js';
import { skinMethods } from './skin.js';
import { textureMethods } from './textures.js';
import { shadowEnabled, lightingMethods } from './lighting.js';
import { environmentMethods } from './environment.js';
import { backgroundMethods } from './background.js';
import { captureMethods } from './captures.js';
import { splatMethods } from './splats.js';
import { volumeMethods } from './volumes.js';
import { frameMethods } from './frame.js';
import { programMethods } from './programs.js';

export class X3DWebGPUView {
  /** Draws `browser` into colour targets of `format`; `render(view)` encodes one frame. */
  // options.clearColor: the colour without a Background (black, the default sky).
  // options.fitCamera: frame the scene as cpu_raster does when no Viewpoint is bound.
  constructor(device, browser, format = 'rgba8unorm', options = {}) {
    this.device = device; this.browser = browser; this.format = format;
    this.options = { clearColor: [0, 0, 0], fitCamera: true, ...options };
    if (options.hostCamera) this.setHostCamera(options.hostCamera);
    // options.samples 4: 4x MSAA at the standard sample positions, as cpu_raster --samples 4.
    // `samples` may change between frames, with the targets given to render().
    this.samples = this.options.samples === 4 ? 4 : 1;
    const shared = sharedPipelines(device);
    this.shared = shared;
    this.rendered = []; this.cubes = []; this.images = new Map(); this.captureTargets = new Map();
    this.capturePool = []; this.captureParams = []; this.volumePool = []; this.retiredCaptures = [];
    // Capture targets whose one-shot draw a sync has seen but no render() has drawn yet.
    this.pendingCaptures = new Set();
    this.layers = []; this.framePool = []; this.bgPool = []; this.splatPool = new Map(); this.splatScratch = new Map(); this.dashPool = [];
    this.slotPool = []; this.batchPlans = new Map();
    this.frameGroups = new WeakMap(); this.bgGroups = new WeakMap(); this.staging = new WeakMap();
    Object.assign(this, { module: shared.module, frameLayout: shared.frameLayout, itemLayout: shared.itemLayout,
      texLayout: shared.texLayout, layout: shared.layout, pipelines: shared.pipelines });
    this.texCache = new Map(); this.texGroups = new Map();
    this.white = this._uploadTexture({ width: 1, height: 1, rgba: new Uint8Array([255, 255, 255, 255]) }, false);
    this.solidDash = device.createBuffer({ size: 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    device.queue.writeBuffer(this.solidDash, 0, new Float32Array([1, 1, 0, 0]));
    this.emptyEnvironment = device.createBuffer({ size: ENV_BYTES, usage: GPUBufferUsage.STORAGE });
    this.emptyDepth = device.createTexture({ size: [1, 1], format: 'depth32float', usage: GPUTextureUsage.TEXTURE_BINDING });
    this.lightPool = [];
    this.environmentLights = []; this.envImages = new Map(); this.frameResources = [];
    this.irradiance = new Map();
    this.pending = new Set(); this.decoded = new Map();
    this.projectors = []; this.projectorAtlas = this.white;
    // options.glyphAtlas {width, height, rgba}: the atlas the browser's glyph handler indexes.
    this.glyphAtlas = this.options.glyphAtlas ? this._uploadTexture(this.options.glyphAtlas, false) : this.white;
    this.meshes = new Map(); this.meshAliases = new Map(); this.sharedMeshes = new Map(); this.sharedMeshBytes = 0; this.meshSerial = 0;
    this.items = new Map(); this.boxes = []; this.particleMeshes = [];
    this.attached = new Map();
    this.slotsByPass = new Map(); this.freeSlots = []; this.slotCount = 0;
    this.programPool = []; this.programGroups = new WeakMap(); this.cubeTextures = new Map(); this.whites = {};
    this.stages = new Map(); this.compiling = new Set();
    this.itemsChanged = true;
    this.textureQuality = null;   // the browser option the items' textures were read with
    this.inverseModel = new Float32Array(16);
    this.itemCap = 0; this._ensureItemBuffer(64);
    browser.setShaderCompiler(this);
  }

  /** Also draw `view`'s items (another X3DWebGPUView on this device, synced by its owner), once per
   *  column-major model-to-world matrix in `placements`. They take this world's global lights, fog,
   *  layers and camera; `view`'s own environment is not drawn. Attach again to move them. */
  attach(view, placements) { this.attached.set(view, { placements: placements.map(m => Float32Array.from(m)), placed: new Map() }); }
  detach(view) { this.attached.delete(view); }
  _attachedItems() {
    const out = [];
    if (!this.attached.size) return out;
    const lights = (this.lights || []).flatMap((L, i) => L.global ? [i] : []);
    const layer = this.layers[0]?.ordinal ?? 0;
    for (const [view, { placements, placed }] of this.attached) {
      if (view.destroyed) continue;
      for (const it of [...view.items.values(), ...view.boxes]) {
        if (it.volume || it.particles) continue;   // both are read from their own view's session each frame
        placements.forEach((p, k) => {
          const key = `${it.id}:${k}`;
          let c = placed.get(key);
          if (!c || c.model !== it.model) placed.set(key, c = { model: it.model, matrix: mul(p, it.model), slotKey: c?.slotKey ?? {} });
          if (this.fitShadows && !it.splats) it.mesh.positions ??= view.browser.itemMesh(it.id, true).positions;
          out.push({ ...it, slotKey: c.slotKey, model: c.matrix, sourceBrowser: view.browser, lights, localFog: -1, projectorMask: 0, layer, envStart: 0, envCount: 0 });
        });
      }
    }
    return out;
  }

  _pooled(pool, i, size, usage = GPUBufferUsage.UNIFORM) {
    if (!pool[i] || pool[i].size < size) {
      pool[i]?.destroy();
      pool[i] = this.device.createBuffer({ size, usage: usage | GPUBufferUsage.COPY_DST });
    }
    return pool[i];
  }

  // A pooled buffer can change roles between frames. Clear optional fields before
  // packing and compare the resulting bits, including signed zero, with the last upload.
  _stage(buffer, size = buffer.size) {
    let data = this.staging.get(buffer);
    if (!data || data.u.byteLength !== size) {
      const u = new Uint32Array(size / 4);
      data = { u, f: new Float32Array(u.buffer), previous: null };
      this.staging.set(buffer, data);
    } else data.u.fill(0);
    return data;
  }

  _uploadChanged(buffer) {
    const data = this.staging.get(buffer), { u, previous } = data;
    if (previous) {
      let i = 0;
      while (i < u.length && u[i] === previous[i]) i++;
      if (i === u.length) return;
    }
    this.device.queue.writeBuffer(buffer, 0, u);
    if (previous) previous.set(u);
    else data.previous = u.slice();
  }

  destroy() {
    this.destroyed = true;
    if (this.browser.shaderCompiler === this) this.browser.setShaderCompiler(null);
    this._destroyPrograms();
    this.emptyEnvironment.destroy(); this.envIndices?.destroy();
    for (const r of [...this.splatPool.values(), ...this.splatScratch.values()]) r.destroy();
    this.emptyDepth.destroy(); this.shadowDepth?.destroy();
    for (const b of this.lightPool) b.destroy();
    for (const r of [...this.envImages.values(), ...this.frameResources]) r.destroy();
    this.envCache?.buffer.destroy();
    if (this.specularCache?.owned) this.specularCache.atlas.destroy();
    for (const { sh } of this.irradiance.values()) sh.destroy();
    if (this.glyphAtlas !== this.white) this.glyphAtlas.destroy();
    for (const target of [...this.retiredCaptures, ...this.captureTargets.values()]) this._releaseCapture(target);
    for (const b of [...this.framePool, ...this.bgPool, ...this.capturePool, ...this.volumePool, ...this.captureParams, ...this.slotPool]) b.destroy();
    for (const it of this.items.values()) this._releaseItem(it);
    this._releaseTexGroup(this.untextured?.texRecord);
    for (const rec of this.texCache.values()) rec.texture.destroy();
    this.texCache.clear();
    if (this.boxLines) this._destroyMesh(this.boxLines.mesh);
    for (const g of [...this.meshes.values(), ...this.particleMeshes]) this._destroyMesh(g);
    this.meshes.clear(); this.meshAliases.clear(); this.sharedMeshes.clear(); this.items.clear(); this.itemBuf.destroy(); this.white.destroy(); this.solidDash.destroy();
    this.itemSlots.length = 0; this.itemData = this.itemOffsets = null;
    this.batchPlans.clear();
    this.staging = this.frameGroups = this.bgGroups = null;
    for (const b of this.dashPool) b?.destroy();
  }

  // ---- textures ----
  static MODES = ['MODULATE', 'OFF', 'REPLACE', 'SELECTARG2', 'MODULATE2X', 'MODULATE4X', 'ADD', 'ADDSIGNED',
    'ADDSIGNED2X', 'SUBTRACT', 'ADDSMOOTH', 'BLENDDIFFUSEALPHA', 'BLENDTEXTUREALPHA', 'BLENDFACTORALPHA',
    'BLENDCURRENTALPHA', 'MODULATEALPHA_ADDCOLOR', 'MODULATEINVALPHA_ADDCOLOR', 'MODULATEINVCOLOR_ADDALPHA', 'DOTPRODUCT3'];
  static modeId(name) {
    const n = (name || '').trim();
    if (n === 'SELECTARG1') return 2;
    const i = X3DWebGPUView.MODES.indexOf(n);
    return i < 0 ? 0 : i;
  }

  // Copy the image before freeing the material or light snapshot. A sibling
  // face can still be waiting for a URL when the snapshot goes away.
  _textureImage(t) {
    const { b, M } = this.browser, n = t.width * t.height * 4;
    return { urls: Array.from({ length: t.url_count }, (_, k) => b.xstr(b.read('x3d_string', t.urls + k * 8))),
      base: b.str(t.base_url), width: t.width, height: t.height, mag: t.mag_filter, refresh: t.refresh_generation,
      rgba: t.rgba && n && t.depth <= 1 ? M.HEAPU8.slice(t.rgba, t.rgba + n) : null };
  }

  // §34.4: the feed lists left before right. Texture.hpp CubeFace and the shaders use right before left.
  // `stage(k)` reads face k of a cube given as six textures.
  _cubeFaces(t, stage) {
    const { M } = this.browser, n = t.width * t.height * 4;
    return [0, 1, 3, 2, 4, 5].map(k => {
      if (t.depth === 6 && t.rgba && n)
        return { width: t.width, height: t.height, mag: t.mag_filter, rgba: M.HEAPU8.slice(t.rgba + n * k, t.rgba + n * (k + 1)) };
      const face = k < t.stage_count ? stage(k) : null;
      if (!face) return null;
      return face.rgba || face.source === C.X3D_TEXTURE_SOURCE_URL ? this._textureImage(face) : null;
    });
  }

  // The image and sampling of an x3d_texture_data. `stage(k)` reads its stage k.
  _readTexture(t, stage) {
    const { M } = this.browser, n = t.width * t.height * 4;
    const faces = t.source === C.X3D_TEXTURE_SOURCE_CUBE && (t.rgba || t.stage_count) ? this._cubeFaces(t, stage) : null;
    const wrap = [t.repeat_s, t.repeat_t, t.repeat_r].map((r, a) => t.boundary_mode[a] || (r ? 1 : 3));
    let volume = null;
    if (t.source === C.X3D_TEXTURE_SOURCE_3D) {
      if (t.rgba && n && t.depth >= 1) volume = { width: t.width, height: t.height, depth: t.depth, rgba: M.HEAPU8.slice(t.rgba, t.rgba + n * t.depth) };
      else {
        const slices = Array.from({ length: t.stage_count }, (_, k) => {
          const slice = stage(k);
          return slice && this._textureImage(slice);
        });
        if (slices.length) volume = { slices };
        else if (t.url_count) {
          const { urls, base, refresh } = this._textureImage(t);
          volume = { urls, base, refresh };
        }
      }
      if (volume) volume.wrap = wrap;
    }
    return { slot: t.slot, source: t.source, target: t.target, ...this._textureImage(t), faces, volume, wrap: wrap.slice(0, 2),
      min: t.min_filter, mipmaps: !!t.generate_mipmaps, aniso: t.anisotropic_degree || 1, ...this._defaultFilters(t) };
  }

  // The browser option TextureQuality, for an ImageTexture or PixelTexture that leaves its filters to
  // the browser. Medium is what the shader draws those with, and what every other texture stays at:
  // a movie and a rendered image change every frame without new mipmaps.
  _defaultFilters(t) {
    const q = this.textureQuality;
    if ((q !== 'Low' && q !== 'High') || (t.source !== C.X3D_TEXTURE_SOURCE_URL && t.source !== C.X3D_TEXTURE_SOURCE_PIXELS)) return {};
    if (q === 'Low') return { mag: t.mag_filter === C.X3D_MAG_DEFAULT ? C.X3D_MAG_NEAREST_PIXEL : t.mag_filter,
      min: t.min_filter === C.X3D_MIN_DEFAULT ? C.X3D_MIN_NEAREST_PIXEL : t.min_filter };
    if (t.min_filter !== C.X3D_MIN_DEFAULT) return {};
    return { min: C.X3D_MIN_AVG_PIXEL_AVG_MIPMAP, mipmaps: true, aniso: Math.max(16, t.anisotropic_degree) };
  }

  _readMaterial(id, includeBack) {
    const br = this.browser, b = br.b, M = br.M;
    return b.scoped(a => {
      const out = a.out();
      br._check(b.fn.x3d_session_item_material(br.session, id, out));
      const mp = b.u32(out);
      try {
        const m = br._read('x3d_material_data', b.fn.x3d_material_view, mp), list = [];
        for (let i = 0; i < m.texture_count; i++) {
          const t = br._read('x3d_texture_data', b.fn.x3d_material_texture_at, mp, i);
          const stage = k => b.fill('x3d_texture_data', b.fn.x3d_material_texture_stage_at, mp, i, k)[1];
          const P = t.tex_coord_gen_parameter ? Array.from(M.HEAPF32.subarray(t.tex_coord_gen_parameter >> 2, (t.tex_coord_gen_parameter >> 2) + t.tex_coord_gen_parameter_count)) : [];
          list.push({ ...this._readTexture(t, stage), channel: t.texcoord_set, components: t.components,
            genMode: t.has_tex_coord_gen ? (t.tex_coord_gen_mode || 1) : 0, genParams: P,
            genXform: Array.from(t.generated_transform), m3d: Array.from(t.texture3d_matrix),
            border: t.border_color, mode: b.str(t.multi_mode), sourceArg: b.str(t.multi_source),
            func: b.str(t.multi_function), factor: [...t.multi_color, t.multi_alpha] });
        }
        let backMaterial = null;
        if (includeBack && m.has_back_material && m.back_material_constraint_met) {
          // Compatible materials share the same effective texture inputs.
          br._check(b.fn.x3d_material_back(mp, out));
          backMaterial = br._read('x3d_material_data', b.fn.x3d_material_view, b.u32(out));
        }
        return { material: m, backMaterial, list, boxDefault: !!m.volume_box_default };
      } finally { b.fn.x3d_material_free(mp); }
    });
  }

  // Material textures into slots: base stages first (BASE_COLOR, DIFFUSE, or EMISSIVE on an
  // unlit material, in authored order), then one texture per other slot (MaterialShader buildTextures).
  _itemTextures({ list, boxDefault }, model) {
    // With no stages the texture uniforms are all zero and all slots sample white.
    if (!list.length && this.untextured) return this.untextured;
    const unlit = model === C.X3D_MATERIAL_UNLIT;
    const isBase = t => t.slot === C.X3D_TEXTURE_SLOT_BASE_COLOR || t.slot === C.X3D_TEXTURE_SLOT_DIFFUSE || (unlit && t.slot === C.X3D_TEXTURE_SLOT_EMISSIVE);
    const slots = new Array(SLOTS).fill(null);
    const stages = list.filter(isBase).slice(0, 4);
    stages.forEach((t, k) => { slots[k] = t; });
    const phys = model === C.X3D_MATERIAL_PHYSICAL;
    const other = { [C.X3D_TEXTURE_SLOT_NORMAL]: 4, [C.X3D_TEXTURE_SLOT_EMISSIVE]: 5,
      [phys ? C.X3D_TEXTURE_SLOT_METALLIC_ROUGHNESS : C.X3D_TEXTURE_SLOT_SPECULAR]: 6,
      [C.X3D_TEXTURE_SLOT_OCCLUSION]: 7, [C.X3D_TEXTURE_SLOT_AMBIENT]: 8, [C.X3D_TEXTURE_SLOT_SHININESS]: 9 };
    for (const t of list) { const k = other[t.slot]; if (k !== undefined && !slots[k] && !(unlit && t.slot === C.X3D_TEXTURE_SLOT_EMISSIVE)) slots[k] = t; }
    const entry = { texRecord: null, texGroup: null, texViews: new Array(SLOTS).fill(this.white), texSlots: slots, stageCount: stages.length, boxDefault, alpha: false };
    // MaterialDesc::alphaTexture(): a colour stage with an alpha channel and a pixel alpha below 255. The
    // channel is enough for a MultiTexture stage and for CLAMP_TO_BOUNDARY with a translucent border.
    for (const t of stages) {
      if (t.faces || t.volume || !t.rgba) continue;
      if (t.components === 1 || t.components === 3) continue;
      if (t.components && (t.mode || (t.border[3] < 1 && t.wrap.includes(4)))) entry.alpha = true;
      for (let i = 3; i < t.rgba.length && !entry.alpha; i += 4) entry.alpha = t.rgba[i] !== 255;
    }
    const isStage = k => k < stages.length;
    const pack = views => {
      const data = new ArrayBuffer(TEXS_BYTES), f = new Float32Array(data), u = new Uint32Array(data);
      slots.forEach((t, k) => {
        const o = k * TEX_BYTES / 4, tex = views[k];
        if (!t) return;
        const bound = tex !== this.white;
        f[o] = tex.width; f[o + 1] = tex.height; u[o + 2] = t.mipmaps ? tex.levels || 1 : 1; u[o + 3] = bound ? 1 : 0;
        u[o + 4] = t.wrap[0]; u[o + 5] = t.wrap[1]; u[o + 6] = t.mag; u[o + 7] = t.min;
        f.set(t.border, o + 8);
        u[o + 12] = t.channel; f[o + 13] = t.aniso;
        const [mr, ma] = (t.mode || 'MODULATE').split(',');
        u[o + 14] = X3DWebGPUView.modeId(mr); u[o + 15] = X3DWebGPUView.modeId(ma ?? mr);
        u[o + 16] = { DIFFUSE: 1, SPECULAR: 2, FACTOR: 3 }[t.sourceArg] || 0;
        u[o + 17] = { COMPLEMENT: 1, ALPHAREPLICATE: 2 }[t.func] || 0;
        u[o + 84] = phys && (k < 4 || k === 5) ? 1 : 0;   // colour textures decode from sRGB (buildTextures)
        u[o + 18] = t.genMode; u[o + 19] = t.source === C.X3D_TEXTURE_SOURCE_CUBE || t.source === C.X3D_TEXTURE_SOURCE_GENERATED_CUBE ? 1 : t.volume ? 2 : 0;
        f.set(t.factor, o + 20);
        const g = (i, fb) => i < t.genParams.length ? t.genParams[i] : fb;
        if (t.genMode === 8 || t.genMode === 9) { f.set([g(0, 1), g(1, 1), g(2, 1), g(3, 0), g(4, 0), g(5, 0)], o + 24); }
        else if (t.genMode === 10 || t.genMode === 11) { f.set([g(0, 1), g(1, 0), g(2, 0), g(3, 0)], o + 24); }
        for (let r = 0; r < 3; r++) for (let c = 0; c < 3; c++) f[o + 32 + r * 4 + c] = t.genXform[c * 3 + r];
        f.set(t.m3d, o + 44);
        if (tex.faces) tex.faces.forEach((fc, i) => f.set(fc, o + 60 + i * 4));
        if (tex.volume) { f.set(tex.volume, o + 60); f.set([...t.volume.wrap, t.mag === 3 || t.mag === 4 ? 1 : 0], o + 64); }
      });
      u[SLOTS * TEX_BYTES / 4] = stages.length;
      return u;
    };
    const write = () => {
      const previous = entry.texRecord;
      entry.texRecord = this._sharedTexGroup(pack(entry.texViews), entry.texViews);
      entry.texGroup = entry.texRecord.group;
      this._releaseTexGroup(previous);
    };
    if (slots.some(t => t?.target)) entry.bindCaptures = buffer => {
      const views = slots.map((t, k) => this.images.get(t?.target) || entry.texViews[k]);
      return this._texGroup(buffer, pack(views), views);
    };
    slots.forEach((t, k) => {
      if (!t) return;
      const mip = t.mipmaps && [3, 4, 6, 7].includes(t.min);
      if (t.volume) {
        this._whenVolume(t.volume, volume => {
          if (this.destroyed || entry.released) return;
          entry.texViews[k] = this._sharedVolume(volume);
          if (entry.texGroup) write();
        });
        return;
      }
      if (t.faces) {
        this._whenCubeFaces(t.faces, faces => {
          if (this.destroyed || entry.released) return;
          entry.texViews[k] = this._sharedCube(faces);
          if (entry.texGroup) write();
        });
        return;
      }
      if (t.rgba && t.width && t.height) entry.texViews[k] = this._shared2D(t, mip);
      else if ((t.source === C.X3D_TEXTURE_SOURCE_URL || t.source === C.X3D_TEXTURE_SOURCE_CUBE) && t.urls.length) {
        const cube = t.source === C.X3D_TEXTURE_SOURCE_CUBE;
        this._whenDecoded(this._decodeURL(t.urls, t.base, cube ? { cube, generation: t.refresh } : undefined), img => {
          if (!img || this.destroyed || entry.released) return;
          entry.texViews[k] = cube ? this._sharedImageCube(img) : this._shared2D(img, mip);
          if (cube) entry.imageCube = true;
          if (isStage(k) && img.alpha) entry.alpha = true;
          if (entry.texGroup) write();
        });
      }
    });
    write();
    if (!list.length) this.untextured = entry;
    return entry;
  }
  _releaseItem(it) { this._releaseTextures(it.tex); this._releaseProgram(it.program); }
  _releaseTextures(entry) {
    if (entry === this.untextured) return;        // owned by the view
    if (entry.gpu) for (const g of entry.gpu) g.destroy();
    this._releaseTexture(entry.atlas);
    entry.atlas = null;
    entry.released = true;
    if (!entry.texRecord) return;                 // splat and volume items own no material textures
    this._releaseTexGroup(entry.texRecord);
    for (const t of entry.texViews) this._releaseTexture(t);
  }
  /** Resolves when every texture image started so far has been decoded. */
  async texturesReady() { while (this.pending.size) await Promise.all([...this.pending]); }

  /** Before tick, select one reverse-Z camera for extraction and drawing. */
  setHostCamera(camera) {
    const br = this.browser, b = br.b;
    if (!camera) {
      br._check(b.fn.x3d_session_set_views(br.session, 0, 0));
      this.hostCamera = null;
      return;
    }
    const { width, height } = camera;
    const view = new Float32Array(camera.view), projection = new Float32Array(camera.projection);
    if ([view, projection].some(m => m.length !== 16 || !m.every(Number.isFinite)))
      throw new TypeError('expected two finite 4x4 matrices');
    const pose = invert(view);
    b.scoped(a => {
      br._check(b.fn.x3d_session_set_views(br.session, a.struct('x3d_view', { struct_size: STRUCTS.x3d_view.size,
        clip_depth: C.X3D_CLIP_ZERO_TO_ONE, world_to_clip: mul32(projection, view), width, height,
        has_eye: 1, eye: { position: pose.slice(12, 15), up: pose.slice(4, 7) } }), 1));
    });
    this.hostCamera = { view, hostProjection: projection, ortho: projection[15] !== 0 };
  }

  _clipPlanes(info) {
    return { clipCount: Math.min(6, info.clip_plane_count), clipPlanes: Float32Array.from(info.clip_planes) };
  }

  /** Pull the whole feed (snapshot) or the changes since the last call. */
  sync(full = false) {
    this._sweepTextures();   // what an earlier sync released and no frame has taken back
    this.meshAliases.clear();  // node identities hold for one sync
    const br = this.browser, d = br.delta(full, this.hostCamera ? 0 : C.X3D_VIEW_NONE);
    if (d.lights || full) {
      this.lights = br.lights();
      this.fitShadows = this.lights.some(l => l.type === C.X3D_LIGHT_DIRECTIONAL && shadowEnabled(l));
    }
    if (full) { for (const it of this.items.values()) this._releaseItem(it); this.items.clear(); }
    for (const id of d.removed) { const it = this.items.get(id); if (it) this._releaseItem(it); this.items.delete(id); }
    const changedMeshes = new Set([...d.added, ...d.geometry]);
    const touched = new Set([...changedMeshes, ...d.material]);
    const quality = br.browserOption('TextureQuality');
    if (quality !== this.textureQuality) {
      this.textureQuality = quality;
      for (const [id, it] of this.items) if (!it.splats && !it.volume) touched.add(id);
    }
    for (const id of d.skin) {
      const it = this.items.get(id);
      if (it && !changedMeshes.has(id)) it.mesh = this._mesh(id, it.mesh);
    }
    // A light change moves no mesh, material or texture: re-read which lights reach each item.
    if (d.lights) for (const [id, it] of this.items) {
      if (it.splats || touched.has(id)) continue;
      it.lights = this._itemLights(id);
      if (this.fitShadows && !it.particles && !it.volume) it.mesh.positions ??= br.itemMesh(id, true).positions;
    }
    // A moved item keeps them too: re-read its placement, and its world clip planes.
    for (const id of d.transform) {
      const it = this.items.get(id);
      if (touched.has(id)) continue;
      if (!it) { touched.add(id); continue; }
      it.model = br.itemTransform(id);
      if (it.splats || it.volume) continue;
      const info = br.itemInfo(id);
      it.clip = info.clip;
      if (it.clipCount) Object.assign(it, this._clipPlanes(info));
    }
    for (const id of touched) {
      const info = br.itemInfo(id);
      if (info.role !== C.X3D_ITEM_ROLE_VISUAL) continue;
      if (info.kind === C.X3D_ITEM_KIND_SPLATS || info.kind === C.X3D_ITEM_KIND_VOLUME) {
        const old = this.items.get(id);
        if (old) this._releaseItem(old);
        this.items.set(id, info.kind === C.X3D_ITEM_KIND_SPLATS ? this._readSplats(id, info) : this._readVolume(id, info));
        continue;
      }
      const particles = info.kind === C.X3D_ITEM_KIND_PARTICLES;
      if (!particles && info.kind !== C.X3D_ITEM_KIND_MESH) continue;
      const old = this.items.get(id);
      if (old) this._releaseItem(old);
      const lights = this._itemLights(id);
      const mesh = !old || changedMeshes.has(id) ? this._mesh(id) : old.mesh;
      if (this.fitShadows && !particles) mesh.positions ??= br.itemMesh(id, true).positions;
      const surface = this._readMaterial(id, particles || mesh.topology === C.X3D_TOPOLOGY_TRIANGLES && !mesh.solid);
      const m = surface.material;
      const pointSprite = !!m.point_sprite;
      const program = this._readProgram(id, m);
      this.items.set(id, { id, mesh, particles, pointSprite, model: br.itemTransform(id), material: m, backMaterial: surface.backMaterial, program,
        tex: this._itemTextures(surface, pointSprite && !mesh.hasNormals ? C.X3D_MATERIAL_UNLIT : m.model),
        lights, castShadow: !!info.cast_shadow, localFog: info.local_fog, layer: info.layer, target: info.render_target, viewport: info.viewport, clip: info.clip,
        ...this._clipPlanes(info) });
    }
    // Coplanar surfaces and blended surfaces at one distance follow the order of this.items.
    if (d.added.length && !full) {
      const items = this.items;
      this.items = new Map();
      for (const id of br.itemOrder()) if (items.has(id)) this.items.set(id, items.get(id));
    }
    if (full || d.removed.length || touched.size) this.itemsChanged = true;
    if (full || d.removed.length || touched.size || d.transform.length || d.skin.length) this.sceneBounds = null;
    // A morph can publish a new geometry version every tick.
    if (full || d.removed.length || d.geometry.length || d.skin.length) this._sweepMeshes();
    if (d.camera || full) this.unbound = !br.viewpoints().some(v => v.bound);
    // §35 layers: re-read each sync (cameras follow navigation); environments when they change.
    // The delta flags compare the navigation layer only, so read the other layers' each time.
    const layers = br.layers(), envChanged = d.background || d.fog || full || layers.length !== this.layers.length ||
      layers.some((ld, i) => ld.ordinal !== this.layers[i].ordinal);
    if (envChanged) for (const L of this.layers) { L.dropped = true; this._releaseTexture(L.bgAtlas); }
    this.layers = layers.map((ld, i) => {
      const L = envChanged ? { env: br.environment(i) } : this.layers[i];
      Object.assign(L, { ordinal: ld.ordinal, active: !!ld.active, pickable: !!ld.pickable, viewport: Array.from(ld.viewport), headlight: !!ld.headlight, camera: ld.camera });
      const env = !envChanged && !ld.active && br.environment(i);
      const changed = env && !sameEnvironment(env, L.env);
      if (changed) L.env = env;
      if (envChanged || changed) this._backgroundFaces(L);
      return L;
    });
    this._readBoxes();
    this._readCaptures();
    // No delta flag covers these lights, but the session counts their changes.
    const revisions = br._read('x3d_projected_light_revisions', br.b.fn.x3d_session_projected_light_revisions, br.session);
    const last = !full && !touched.size && !d.removed.length && this.lightRevisions;
    const moved = name => !last || revisions[name] !== last[name];
    if (moved('environment_lights')) this._readEnvironmentLights();
    if (moved('projectors')) this._readProjectors(!moved('projector_bindings'));
    this.lightRevisions = revisions;
    if (d.background || d.fog || full) {
      this.localFogs = br.b.scoped(a => {
        const n = a.out(); br._check(br.b.fn.x3d_session_local_fog_count(br.session, n));
        return Array.from({ length: br.b.u32(n) }, (_, i) =>
          br._read('x3d_local_fog_data', br.b.fn.x3d_session_local_fog_at, br.session, i));
      });
    }
  }
}

function sameEnvironment(a, b) {
  const text = e => JSON.stringify(e, (key, value) => key === 'rgba' ? value?.length : value);
  return text(a) === text(b) && a.faces.every((face, i) =>
    !face?.rgba || face.rgba.every((byte, k) => byte === b.faces[i].rgba[k]));
}

// Keep the view's methods non-enumerable, like methods declared in the class.
for (const methods of [pipelineMethods, meshMethods, boxMethods, skinMethods, textureMethods, lightingMethods, environmentMethods,
  backgroundMethods, captureMethods, splatMethods, volumeMethods, frameMethods, programMethods]) {
  for (const [name, value] of Object.entries(methods))
    Object.defineProperty(X3DWebGPUView.prototype, name, { value, writable: true, configurable: true });
}
