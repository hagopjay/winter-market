import { C, STRUCTS } from '../x3d_c.js';
import { PROJ_BYTES, PROJ_OFF, EYE_TO_WORLD_OFF, SHADOW_OFF, FRAME_BYTES, ITEM_BYTES, TEXS_BYTES, WIDE_STRIDE, BOX_COORDS } from './layout.js';
import { mul, invert, transpose, xformPoint, cubeFaceViews, f32, rowDot3, pointCoord32, eyeDepth, perspectiveProjection, mirrored } from './math.js';
import { BG_BYTES } from './background.js';
import { shadowEnabled } from './lighting.js';
import { BatchPlan, tieMargin } from './batches.js';

// ExtractTypes viewportRegion (truncating edges) and clipRegion (rounded edges), lower-left origin.
function viewportRegion(f, W, H, round = false) {
  const e = (x, n) => { const v = Math.min(1, Math.max(0, x)) * n; return round ? Math.round(v) : Math.trunc(v); };
  const l = e(f[0], W), r = e(f[1], W), b = e(f[2], H), t = e(f[3], H);
  return { x: l, y: b, width: Math.max(0, r - l), height: Math.max(0, t - b) };
}

// Most items of a layer have one viewport and one clip rectangle.
function lastRegion(round) {
  let last = null, a, b, c, d, w, h;
  return (f, W, H) => {
    if (last && f[0] === a && f[1] === b && f[2] === c && f[3] === d && W === w && H === h) return last;
    [a, b, c, d] = f; w = W; h = H;
    return last = viewportRegion(f, W, H, round);
  };
}
const itemRegion = lastRegion(false), clipRegion = lastRegion(true);
// A mirrored placement turns the winding of its mesh around, as in Rasterizer::rasterTriangle.
const frontCCW = it => it.mesh.ccw !== mirrored(it.model);

export const frameMethods = {
  // Copy out of wasm before the next allocation can grow its memory. IDs can
  // have gaps after deltas, so the live count is only an initial estimate.
  _visibility(matrices, width, height) {
    const br = this.browser, { b, M } = br;
    return b.scoped(a => {
      const size = STRUCTS.x3d_view.size, views = a.bytes(size * matrices.length), count = a.out();
      M.HEAPU8.fill(0, views, views + size * matrices.length);
      matrices.forEach((world_to_clip, i) => b.write('x3d_view', views + size * i,
        { struct_size: size, clip_depth: C.X3D_CLIP_ZERO_TO_ONE, world_to_clip, width, height }));
      let capacity = Math.max(1, this.items.size);
      for (;;) {
        const out = a.bytes(capacity * 2);
        br._check(b.fn.x3d_session_visible_items(br.session, views, matrices.length, out, capacity, count));
        const n = b.u32(count);
        if (n <= capacity) return new Uint16Array(M.HEAPU8.buffer, out, n).slice();
        capacity = n;
      }
    });
  },

  // ADR-0119. Eye distance is -z. The C feed resolves the scene's
  // clip distances independently for each layer and capture.
  _projection(aspect) {
    const c = this.camera, near = c.near_plane, far = c.far_plane;
    if (c.hostProjection) return c.hostProjection;
    if (!c.ortho) return perspectiveProjection(c, aspect);
    const p = new Float32Array(16);
    const [l, b, r, t] = c.ortho_extent;
    const cx = (l + r) / 2, cy = (b + t) / 2; let hw = (r - l) / 2, hh = (t - b) / 2;
    if (aspect > hw / hh) hw = hh * aspect; else hh = hw / aspect;
    p[0] = 1 / hw; p[5] = 1 / hh; p[12] = -cx / hw; p[13] = -cy / hh;
    p[10] = 1 / (far - near); p[14] = far / (far - near); p[15] = 1;
    return p;
  },

  // World bounds of the placements in this scene, excluding other capture targets.
  _bounds(items, binary32 = false, depthView = null) {
    const lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity];
    const include = (model, { lo: a, hi: b }) => {
      if (!(a[0] <= b[0])) return;
      for (let c = 0; c < 8; c++) {
        const corner = [c & 1 ? b[0] : a[0], c & 2 ? b[1] : a[1], c & 4 ? b[2] : a[2]];
        const p = binary32 ? [0, 1, 2].map(r => pointCoord32(model, r, corner)) : xformPoint(model, corner);
        for (let k = 0; k < 3; k++) { lo[k] = Math.min(lo[k], p[k]); hi[k] = Math.max(hi[k], p[k]); }
      }
    };
    for (const it of items) {
      include(it.model, it.mesh);
      if (!depthView) continue;
      const pose = it.particles ? this._readMesh(it.id, invert(depthView)) : it.mesh;
      if (pose.poseBounds) include(it.model, pose.poseBounds);
    }
    const center = lo.map((v, k) => (v + hi[k]) / 2);
    const extent = lo.map((v, k) => binary32 ? f32(hi[k] - v) : hi[k] - v);
    return { lo, hi, center, diag: lo[0] <= hi[0] ? Math.hypot(...extent) : -1 };
  },

  // Orthographic projection and linear depth images need a finite span.
  // For an unlimited perspective depth image this only sets the white point.
  _depthCamera(camera, items, depthMap = false) {
    if (camera.hostProjection || camera.far_limited || !(camera.ortho || depthMap)) return camera;
    const { lo, hi, diag } = this._bounds(items, false, camera.view);
    if (diag < 0) return camera;
    const v = camera.view;
    const back = lo.map((x, k) => v[4 * k + 2] < 0 ? hi[k] : x);
    const depth = -xformPoint(v, back)[2];
    const far = Math.min(3.4028234663852886e38, 2 * Math.max(camera.near_plane, depth));
    return { ...camera, far_plane: Math.fround(far) };
  },

  // SceneRender fits an unbound main camera along (0.45, 0.35, 1) with a 1.25 margin.
  _fittedCamera(camera, bounds) {
    const { center, diag } = bounds;
    if (diag < 0) return camera;
    const fov = camera.field_of_view > 0 && camera.field_of_view < Math.PI ? camera.field_of_view : 0.7854;
    const radius = diag > 0 ? diag / 2 : 1;
    const distance = radius / Math.sin(Math.max(0.1, fov) / 2) * 1.25;
    const n = Math.hypot(0.45, 0.35, 1), dir = [0.45 / n, 0.35 / n, 1 / n];
    // lookAt takes SFVec3f positions. If the eye and centre coincide on an
    // axis at that precision, its direction component must be zero as well.
    const eye = center.map((c, k) => {
      const e = c + dir[k] * distance;
      return Math.fround(e) === Math.fround(c) ? c : e;
    });
    const norm = v => { const l = Math.hypot(...v); return v.map(x => x / l); };
    const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
    const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    const f = norm(center.map((c, k) => c - eye[k])), sv = norm(cross(f, [0, 1, 0])), u = cross(sv, f);
    const view = new Float32Array([sv[0], u[0], -f[0], 0, sv[1], u[1], -f[1], 0, sv[2], u[2], -f[2], 0,
      -dot(sv, eye), -dot(u, eye), dot(f, eye), 1]);
    const fitted = { ...camera, view, field_of_view: fov };
    if (diag > 0 && !camera.far_limited)
      fitted.near_plane = Math.fround(Math.max(1.17549435e-38, diag * 0.001));
    return fitted;
  },

  _writeFrame(view, cameraToWorld, region, target, headlight, lighting, splatDepth = false) {
    const { f, u } = this._stage(target);
    f.set(view, 0); f.set(this._projection(region.width / region.height), 16);
    u[35] = splatDepth ? 1 : 0;
    u[32] = this.lights.length; u[33] = headlight ? 1 : 0; u[34] = this.projectors.length; f.set([region.width, region.height, region.x, region.y], 36);
    lighting?.faces.forEach((face, i) => f.set(face.eyeToClip, SHADOW_OFF / 4 + i * 16));
    this.projectors.forEach((P, i) => {
      const o = PROJ_OFF / 4 + i * (PROJ_BYTES / 4), parallel = P.type === C.X3D_PROJECTOR_PARALLEL, im = P.img;
      f.set(P.view, o); f.set(P.projection, o + 16); f.set(P.region || [0, 1, 1, 0], o + 32);
      u[o + 36] = im ? im.wrap[0] : 1; u[o + 37] = im ? im.wrap[1] : 1; u[o + 38] = im ? im.mag : 1; u[o + 39] = parallel ? 1 : 0;
      if (im) f.set(im.border, o + 40);
      f[o + 44] = P.near_distance; f[o + 45] = P.far_distance;
      if (lighting?.occluders?.mask & (1 << i)) {
        f[o + 46] = Math.min(1, P.shadow_intensity);
        f[o + 47] = lighting.occluders.inverseScale;
      }
      for (let r = 0; r < 3; r++)
        f[o + 48 + r] = parallel ? rowDot3(view, r, P.direction) : pointCoord32(view, r, P.location);
      f.set(P.color.map(c => c * P.intensity), o + 52); f.set(P.color.map(c => c * P.ambient_intensity), o + 56);
    });
    if (this.envIndices) {
      for (let c = 0; c < 3; c++) f.set(cameraToWorld.subarray(4 * c, 4 * c + 3), EYE_TO_WORLD_OFF / 4 + 4 * c);
    }
    this._uploadChanged(target);
  },

  // Uniform slots belong to an item, not to its place in the draw order, so
  // culling or a changed order rewrites nothing else. A generated cube draws the
  // same items at its own height and keeps a second set, shared by its six faces.
  _itemSlot(pass, it) {
    let slots = this.slotsByPass.get(pass);
    if (!slots) this.slotsByPass.set(pass, slots = new Map());
    const key = it.slotKey ?? it.id;
    let slot = slots.get(key);
    if (slot === undefined) slots.set(key, slot = this.freeSlots.pop() ?? this.slotCount++);
    return slot;
  },

  // Return the slots of removed items and cubes, then size the buffer for every
  // item in every set before any pass binds it.
  _reserveItemSlots(items) {
    const sets = this.cubes.map(c => c.target).join();
    if (!this.itemsChanged && !this.attached.size && sets === this.slotSets) return;
    this.itemsChanged = this.attached.size > 0; this.slotSets = sets;
    const live = new Set(items.map(it => it.slotKey ?? it.id));
    const passes = new Set([0, ...this.cubes.map(c => c.target)]);
    for (const [pass, slots] of this.slotsByPass) {
      for (const [key, slot] of slots) if (!passes.has(pass) || !live.has(key)) {
        this.freeSlots.push(slot);
        slots.delete(key);
      }
      if (!passes.has(pass)) this.slotsByPass.delete(pass);
    }
    this._ensureItemBuffer(items.length * passes.size);
  },

  // §24.4.3: an item's LocalFog, else the layer's bound Fog.
  _fogOf(it) {
    const { fogColor: color, fogType: fog_type, fogVisibilityRange: visibility_range } = this.env;
    return this.localFogs[it.localFog] ?? { color, fog_type, visibility_range };
  },

  _writeItem(slot, it, height, blend) {
    // sync replaces the material snapshot, model or mesh when its inputs change.
    const cached = this.itemSlots[slot] ??= {
      f: new Float32Array(this.itemData, slot * ITEM_BYTES, ITEM_BYTES / 4),
      u: new Uint32Array(this.itemData, slot * ITEM_BYTES, ITEM_BYTES / 4)
    };
    const m = it.material;
    const fogSource = it.localFog >= 0 ? this.localFogs[it.localFog] : this.env;
    const { f, u } = cached, moved = cached.model !== it.model;
    if (moved) {
      cached.model = it.model;
      f.set(it.model, 0); transpose(invert(it.model, this.inverseModel), f, 16);
    }
    if (cached.material === m && cached.mesh === it.mesh && cached.fog === fogSource &&
        cached.lightStart === it.lightStart && cached.projectorMask === it.projectorMask && cached.height === height &&
        cached.blend === blend && cached.envStart === it.envStart && cached.envCount === it.envCount) return moved;
    cached.material = m; cached.mesh = it.mesh; cached.fog = fogSource;
    cached.lightStart = it.lightStart; cached.projectorMask = it.projectorMask; cached.height = height;
    cached.blend = blend; cached.envStart = it.envStart; cached.envCount = it.envCount;
    u.fill(0, 32);
    const unlit = m.model === C.X3D_MATERIAL_UNLIT, phys = m.model === C.X3D_MATERIAL_PHYSICAL;
    const putMaterial = (o, mat) => {
      f.set(phys ? mat.base_color : mat.diffuse, o); f[o + 3] = 1 - mat.transparency;
      f.set(mat.emissive, o + 4); f[o + 7] = phys ? 0 : mat.ambient_intensity;
      f.set(phys ? [0, 0, 0] : mat.specular, o + 8); f[o + 11] = mat.shininess;
      f[o + 12] = mat.metallic; f[o + 13] = mat.roughness;
      f[o + 14] = mat.normal_scale; f[o + 15] = mat.occlusion_strength;
    };
    putMaterial(32, m);
    if (it.backMaterial) putMaterial(48, it.backMaterial);
    const triangles = it.mesh.topology === C.X3D_TOPOLOGY_TRIANGLES;
    // §11.2.2.5: authored normals light lines and points; without them they take the unlit colour.
    u[64] = unlit || (!triangles && !it.mesh.hasNormals) ? 1 : phys ? 2 : 0;
    u[65] = it.mesh.hasColors;
    u[66] = it.lightStart; u[67] = it.mesh.hasNormals ? 1 : 0;
    const fog = this._fogOf(it);
    if (fog.visibility_range > 0) { f.set(fog.color, 68); f[71] = fog.fog_type === C.X3D_FOG_EXPONENTIAL ? 2 : 1; f[72] = fog.visibility_range; }
    u[73] = triangles ? it.clipCount : 0;
    u[74] = m.alpha_mode === C.X3D_ALPHA_MASK ? 2 : 0; f[75] = m.alpha_cutoff;
    u[76] = it.mesh.coords3 || (it.tex.boxDefault ? BOX_COORDS : 0); u[77] = it.projectorMask || 0;
    u[78] = it.mesh.glyph ? 1 : 0; u[79] = it.mesh.ib ? 1 : 0;
    if (it.clipCount) f.set(it.clipPlanes.subarray(0, 4 * it.clipCount), 80);
    f.set(m.hatch_color, 104); u[107] = m.hatch_style;
    u[108] = triangles ? m.filled : 1; u[109] = triangles ? m.hatched : 0;
    u[110] = it.backMaterial && !it.mesh.solid ? 1 : 0; u[111] = height;
    f.set(m.point_attenuation, 112); f[115] = m.line_applied ? m.linewidth_scale : 1;
    f[116] = m.point_size_scale; f[117] = m.point_size_min; f[118] = m.point_size_max;
    u[119] = it.pointSprite ? 1 : 0;
    u[120] = blend ? 1 : 0; u[121] = it.envStart; u[122] = it.envCount;
    return true;
  },

  // MaterialDesc::blended(): BLEND, or AUTO with transparency, RGBA vertex colours or a colour texture with alpha.
  _blended(it) {
    const m = it.material;
    if (m.alpha_mode === C.X3D_ALPHA_BLEND) return true;
    return m.alpha_mode === C.X3D_ALPHA_AUTO && (m.transparency > 0 || it.mesh.hasColors === 2 || !!it.tex.alpha);
  },

  /** Encode one frame into `colorView` (and a matching depth view) of size w x h. With samples 4,
   * both views are 4x multisampled and the frame resolves into `resolveView`. */
  render(encoder, colorView, depthView, w, h, resolveView) {
    for (const target of this.retiredCaptures) this._releaseCapture(target);
    this.retiredCaptures.length = 0;
    for (const r of this.frameResources) r.destroy();
    this.frameResources.length = 0;
    const used = { lights: 1, frames: 0, backgrounds: 0, splats: new Set(), volumes: 0, particles: 0, dashes: 0, slots: 0, textures: 0, params: 0, programs: 0 };
    this._sweepCubes();
    const items = [...this.items.values(), ...this.boxes, ...this._attachedItems()], main = items.filter(it => !it.target);
    this._writeLightIndices(items);
    const layers = [];
    for (const L of this.layers) {
      const region = viewportRegion(L.viewport, w, h);
      if (!region.width || !region.height) continue;
      const mine = main.filter(it => it.layer === L.ordinal);
      let camera = L.camera;
      if (this.hostCamera && L.active) camera = { ...camera, ...this.hostCamera };
      else if (this.layers.length === 1 && !L.ordinal && this.options.fitCamera && this.unbound) {
        // Attached views have independent feeds and can move without a sync here.
        const fitted = () => this._bounds(main.filter(it => !it.isBox));
        const bounds = this.attached.size ? fitted() : (this.sceneBounds ??= fitted());
        camera = this._fittedCamera(camera, bounds);
      }
      layers.push({ ...L, camera: this._depthCamera(camera, mine), region, items: mine });
    }

    const side = v => Math.min(4096, Math.max(1, v));
    const captures = [];
    for (const t of this.rendered) {
      if (!t.render) continue;
      const mine = items.filter(it => it.target === t.target);
      captures.push({ desc: t, layer: t, items: mine, cameras: [this._depthCamera(t.camera, mine, t.depth_map)],
        w: side(t.width), h: side(t.height) });
    }
    for (const cube of this.cubes) {
      if (!cube.render || !layers.length) continue;
      const first = cube.users.values().next().value;
      // generatedCubePass searches in draw order, including background-only layers.
      const layer = layers.find(L => this.environmentLights.some(e => !e.target && e.layer === L.ordinal &&
        (e.diffuse?.target === cube.target || e.specular?.target === cube.target))) ||
        layers.find(L => L.items.some(it => it.id === first)) || layers[0];
      const cameras = cubeFaceViews(cube.origin).map(view => ({ ...layer.camera, hostProjection: null, view, ortho: false, field_of_view: Math.PI / 2 }));
      captures.push({ desc: cube, layer, items: layer.items.filter(it => !cube.users.has(it.id)), cameras,
        w: side(cube.size), h: side(cube.size) });
    }
    this._reserveItemSlots(items);

    const mipmaps = new Set();
    if (captures.length) for (const it of items) for (const t of it.tex.texSlots)
      if (t?.target && t.mipmaps && [3, 4, 6, 7].includes(t.min)) mipmaps.add(t.target);
    const sky = [...this.options.clearColor, 1], cubes = [];
    this._prepareEnvironment(encoder);
    for (const c of captures) {
      const { desc, cameras } = c, cube = cameras.length === 6;
      const target = this._captureTarget(desc, c.w, c.h, cameras.length, !cube && mipmaps.has(desc.target));
      const color = target.color.createView(), depth = target.depth.createView();
      const region = { x: 0, y: 0, width: c.w, height: c.h };
      // Cube faces share the viewport. Query the six clip matrices together.
      const masks = cube && this._visibility(cameras.map(camera =>
        mul(this._projection.call({ camera }, c.w / c.h), camera.view)), c.w, c.h);
      for (const [face, camera] of cameras.entries()) {
        // All six faces of a generated cube share one eye and splat order.
        const layer = { ...c.layer, items: c.items, boundsItems: c.layer.items, camera, region, splatTarget: desc.target, masks, face,
          slotPass: cube ? desc.target : 0 };
        this._drawLayers(encoder, [layer], color, depth, c.w, c.h, undefined, used, true, cube ? sky : [0, 0, 0, 0]);
        this._storeCapture(encoder, target.output, face, color, depth, camera, cube ? 3 : desc.depth_map ? 0 : desc.color_depth, used);
      }
      // Nested RenderedTextures appear first. Other cubes sample last frame's faces.
      if (cube) cubes.push([desc.target, target]);
      else this.images.set(desc.target, target.output);
      if (this.capturesFinal) this.pendingCaptures.delete(desc.target);
    }
    for (const [key, t] of cubes) {
      this.images.set(key, t.output);
      [t.output, t.spare] = [t.spare, t.output];
    }
    if (cubes.length && this.environmentLights.some(e => e.diffuse?.target || e.specular?.target))
      this._prepareEnvironment(encoder);
    this._drawLayers(encoder, layers, colorView, depthView, w, h, resolveView, used, false, sky);
    for (const [key, r] of this.splatPool) if (!used.splats.has(key)) {
      r.destroy();
      this.splatPool.delete(key);
    }
    this._sweepTextures();   // every user of a texture has taken it by now
  },

  // Turn a step's draws into calls: batches of the first `n`, which are opaque and in
  // scene order, then each blended draw alone. `culled(i)` describes opaque item i for
  // the plan, so an item entering the view already has its place.
  _batch(step, key, n, regions, opaque, culled, eye, used) {
    const { draws } = step;
    step.calls = [];
    let single = 0;
    if (n && draws.some(d => d.instanced)) {
      const margin = { scale: 0, constant: 0 };
      for (const { region } of regions) {
        const m = tieMargin(this._projection(region.width / region.height), eye, region.width, region.height);
        margin.scale = Math.max(margin.scale, m.scale); margin.constant = Math.max(margin.constant, m.constant);
      }
      let plan = this.batchPlans.get(key);
      if (!plan) this.batchPlans.set(key, plan = new BatchPlan());
      const all = () => {
        const list = [];
        for (let i = 0, next = 0; i < opaque.length; i++) {
          const draw = next < n && draws[next].index === i ? draws[next++] : culled(i);
          if (draw) list.push(draw);
        }
        return list;
      };
      const buffer = step.slots = this._pooled(this.slotPool, used.slots++, 4 * 2 ** Math.ceil(Math.log2(n)), GPUBufferUsage.VERTEX);
      step.calls = plan.calls(draws, n, all, eye, margin, this._stage(buffer).u);
      this._uploadChanged(buffer);
      single = n;
    }
    for (let i = single; i < draws.length; i++) step.calls.push({ draw: draws[i], first: 0, count: 0 });
  },

  _drawLayers(encoder, layers, colorView, depthView, w, h, resolveView, used, capture, sky) {
    const n = capture ? 1 : this.samples, format = capture ? 'rgba8unorm' : this.format;
    const flip = r => [r.x, h - r.y - r.height, r.width, r.height];   // lower-left regions to WebGPU's top-left
    // Per layer (back to front): clear its depth, draw its Background, then its opaque and blended
    // items, each projected into its own viewport and scissored by its Layout clip.
    const plan = [];
    for (const L of layers) {
      const region = L.region;
      this.env = L.env; this.camera = L.camera;
      const view = new Float32Array(this.camera.view);
      const cameraToWorld = invert(view);
      const proj = this._projection(region.width / region.height);
      const step = { region, bg: null, draws: [] };
      if (L.env.hasBackground && L.bgAtlas)
        step.bg = this._writeBackground(L, cameraToWorld, proj, this._pooled(this.bgPool, used.backgrounds++, BG_BYTES), capture);
      let mainMasks = L.masks;
      const visibility = new Map();
      const visible = (it, r) => {
        // Attached scenes have their own ID space and a host-side transform.
        if (it.sourceBrowser || it.isBox) return true;
        if (r.width === region.width && r.height === region.height) {
          mainMasks ||= this._visibility([mul(proj, view)], r.width, r.height);
          return mainMasks[it.id] & (1 << (L.face ?? 0));
        }
        const key = r.width + ',' + r.height;
        if (!visibility.has(key)) {
          const clip = mul(this._projection(r.width / r.height), view);
          visibility.set(key, this._visibility([clip], r.width, r.height));
        }
        return visibility.get(key)[it.id];
      };
      const mine = L.items;
      const opaque = [], blended = [], splats = [], volumes = [];
      for (const it of mine) (it.splats ? splats : it.volume ? volumes : this._blended(it) ? blended : opaque).push(it);
      // VolumeRender.hpp: back to front by eye depth of the placement origin; a disabled VolumeData style draws nothing.
      step.volumes = [];
      const viewProj = volumes.length ? mul(proj, view) : null;
      volumes.sort((a, b) => eyeDepth(view, a.model, [0, 0, 0]) - eyeDepth(view, b.model, [0, 0, 0]));
      for (const it of volumes) {
        const v = it.volume;
        if (v.kind === C.X3D_VOLUME_KIND_DATA && v.styles[0] && !v.styles[0].enabled) continue;
        const resources = this._volumeResources(it);
        if (!resources) continue;
        const rect = this._volumeRect(it, viewProj, region);
        if (!rect.width || !rect.height) continue;
        const buffers = this._writeVolume(it, used.volumes++, view, proj, [region.x, h - region.y - region.height, region.width, region.height], L.headlight);
        step.volumes.push({ ...resources, buffers, rect });
      }
      // The group is one draw. Preserve every input to the LOD budget and
      // equal-distance tie sort, including across faces sharing a cube eye.
      if (splats.some(it => visible(it, region))) {
        const count = splats.reduce((sum, it) => sum + it.splats.count, 0);
        if (count) {
          const key = capture ? L.splatTarget : L.ordinal; // bigint target or numeric layer ordinal
          used.splats.add(key);
          const inputs = this._splatGroup(encoder, key, splats, count, view);
          const fb = this._pooled(this.framePool, used.frames++, FRAME_BYTES);
          // Fragment positions are relative to the target's top left.
          const viewport = { ...region, y: h - region.y - region.height };
          this._writeFrame(view, cameraToWorld, viewport, fb, L.headlight, null);
          step.splats = { count, frame: fb, inputs };
        }
      }
      const depthOf = it => eyeDepth(view, it.model, it.particles ? [0, 0, 0] : it.mesh.centroid);
      blended.sort((a, b) => depthOf(a) - depthOf(b));            // far (more negative z) first
      // Prepare both passes before camera viewport and Layout clipping.
      // Expand sprites with the colour camera's right and up axes.
      const draws = [];
      const samplesCapture = it => !!it.tex.bindCaptures && it.tex.texSlots.some(t => this.images.has(t?.target));
      // Interpolate image cube directions, specular highlights and fog
      // from unsnapped vertices, as Rasterizer::rasterTriangle does.
      const preciseCoordinates = it => samplesCapture(it) || !!it.tex.imageCube || !!((it.backMaterial || it.material.hatched) &&
        (it.material.model === C.X3D_MATERIAL_PHYSICAL || it.localFog >= 0 || L.env.fogVisibilityRange > 0));
      const fitShadows = this.lights.some(shadowEnabled);
      const changed = [];
      for (let i = 0; i < opaque.length + blended.length; i++) {
        const blend = i >= opaque.length;  // partition on the template, before expanding particles
        let it = blend ? blended[i - opaque.length] : opaque[i];
        // Sorting is complete. Only shadow fitting and casting still need
        // camera-invisible draws. Projector rays use the original layer list.
        const r = capture ? region : itemRegion(it.viewport, w, h);
        const inView = r.width && r.height && visible(it, r);
        if (!inView && !fitShadows) continue;
        if (it.particles) {
          const m = this._readMesh(it.id, cameraToWorld);
          if (!m.indices?.length) continue;
          const mesh = this.particleMeshes[used.particles] = this._uploadMesh(m, this.particleMeshes[used.particles]);
          used.particles++;
          it = { ...it, mesh };
        }
        const texGroup = samplesCapture(it) ? it.tex.bindCaptures(this._pooled(this.capturePool, used.textures++, TEXS_BYTES)) : it.tex.texGroup;
        const slot = this._itemSlot(L.slotPass ?? 0, it);
        if (this._writeItem(slot, it, h, blend)) changed.push(slot);
        draws.push({ index: i, it, blend, slot, texGroup, ccw: frontCCW(it), region: inView ? r : null, frame: null, scissor: null,
          captureCoordinates: false, instanced: false, prim: null, author: null });
      }
      // Upload each contiguous run of changed slots in one queue operation.
      changed.sort((a, b) => a - b);
      for (let i = 0, first = 0; i < changed.length; i++) if (changed[i + 1] !== changed[i] + 1) {
        const offset = changed[first] * ITEM_BYTES;
        this.device.queue.writeBuffer(this.itemBuf, offset, this.itemData, offset, (changed[i] + 1) * ITEM_BYTES - offset);
        first = i + 1;
      }
      step.lighting = this._lighting(draws, L, view, cameraToWorld, used);
      // The part of the item's viewport inside its Layout clip, or null.
      let lastScissor = null, scissorRegion, scissorClip;
      const scissorOf = (it, r) => {
        const c = capture ? region : clipRegion(it.clip, w, h);
        if (r === scissorRegion && c === scissorClip) return lastScissor;
        const x = Math.max(r.x, c.x), y = Math.max(r.y, c.y);
        const width = Math.min(r.x + r.width, c.x + c.width) - x, height = Math.min(r.y + r.height, c.y + c.height) - y;
        scissorRegion = r; scissorClip = c;
        return lastScissor = width > 0 && height > 0 ? { x, y, width, height } : null;
      };
      const captures = it => preciseCoordinates(it) || it.envCount > 0 || step.lighting.faces.length > 0 ||
        !!(step.lighting.occluders?.mask & it.projectorMask);
      // Only the vertex-buffer pipeline draws instances: capture draws use the instance index for the sample.
      const instanced = (it, captureCoordinates) => it.mesh.topology === C.X3D_TOPOLOGY_TRIANGLES && !captureCoordinates && !!this.itemArrayGroup;
      const groups = new Map();
      let lastGroup = null, opaqueCount = 0;
      for (const draw of draws) {
        const { it, region: r } = draw;
        if (!r) continue;
        // A coplanar splat must tie the opaque face at either sample count.
        const splatDepth = !!step.splats && !draw.blend && it.mesh.topology === C.X3D_TOPOLOGY_TRIANGLES;
        const same = lastGroup?.region === r && lastGroup.splatDepth === splatDepth;
        const key = same ? '' : `${r.x},${r.y},${r.width},${r.height},${splatDepth}`;
        let g = same ? lastGroup : groups.get(key);
        if (!g) {
          const buf = this._pooled(this.framePool, used.frames++, FRAME_BYTES);
          this._writeFrame(view, cameraToWorld, r, buf, L.headlight, step.lighting, splatDepth);
          groups.set(key, g = { region: r, group: this._frameGroup(buf, step.lighting), splatDepth });
        }
        lastGroup = g;
        const scissor = scissorOf(it, r);
        if (!scissor) continue;
        draw.scissor = scissor;
        draw.frame = g;
        draw.captureCoordinates = splatDepth || capture || captures(it);
        if (it.program) draw.author = this._programDraw(encoder, it, r, h, L.headlight, used);
        draw.instanced = !draw.blend && !draw.author && instanced(it, draw.captureCoordinates);
        if (!draw.blend) opaqueCount++;
        draw.prim = this._dashGroup(it, view, r, used.dashes++);
        step.draws.push(draw);
      }
      const culled = i => {
        const it = opaque[i], r = itemRegion(it.viewport, w, h), scissor = !it.particles && r.width && r.height && scissorOf(it, r);
        return scissor && { it, slot: this._itemSlot(L.slotPass ?? 0, it), texGroup: it.tex.texGroup, ccw: frontCCW(it), region: r, scissor,
          instanced: it.program?.program.state !== 'valid' && instanced(it, captures(it)) };
      };
      this._batch(step, L.ordinal, opaqueCount, groups.values(), opaque, culled, cameraToWorld.subarray(12, 15), used);
      plan.push(step);
    }
    // A splat pass reads the preceding colour samples. Alternate scratch
    // attachments until the last such pass writes the caller's target.
    let remaining = plan.filter(step => step.splats).length;
    const scratch = [];
    const nextColor = () => {
      if (!remaining) return colorView;
      const i = remaining % 2;
      if (!scratch[i]) {
        const texture = this.device.createTexture({ size: [w, h], sampleCount: n, format,
          usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING });
        this.frameResources.push(texture);
        scratch[i] = texture.createView();
      }
      return scratch[i];
    };
    let current = nextColor();
    // Volumes read the layer's depth: they draw in a pass whose depth attachment is read-only.
    const begin = (first, readOnly) => encoder.beginRenderPass({
      colorAttachments: [{ view: current, resolveTarget: !remaining && n > 1 ? resolveView : undefined,
        loadOp: first ? 'clear' : 'load', storeOp: 'store', clearValue: { r: sky[0], g: sky[1], b: sky[2], a: sky[3] } }],
      depthStencilAttachment: readOnly ? { view: depthView, depthReadOnly: true }
        : { view: depthView, depthLoadOp: first ? 'clear' : 'load', depthStoreOp: 'store', depthClearValue: 0 } });
    // Reuse the depth array only after the preceding view has sampled it.
    if (!plan.length) begin(true, false).end();
    for (const [index, step] of plan.entries()) {
      this._drawShadowMaps(encoder, step.lighting, used);
      let pass = begin(index === 0, false);
      pass.setViewport(...flip(step.region), 0, 1); pass.setScissorRect(...flip(step.region));
      pass.setPipeline(this.shared.clearPipeline(format, n)); pass.draw(3);
      if (step.bg) { pass.setPipeline(this.shared.bgPipeline(format, n)); pass.setBindGroup(0, step.bg); pass.draw(3); }
      // All surface pipelines share the first three bind group layouts.
      let lastFrame, lastPipeline, lastTexture, lastMesh, itemsBound = false, clip = step.region;
      if (step.slots) pass.setVertexBuffer(1, step.slots);
      for (const { draw, first, count } of step.calls) {
        const { it, blend, slot: i, texGroup, ccw, captureCoordinates, frame, scissor, prim } = draw;
        const g = it.mesh, r = frame.region;
        if (frame !== lastFrame) {
          pass.setViewport(...flip(r), 0, 1);
          pass.setBindGroup(0, frame.group);
          lastFrame = frame;
        }
        if (scissor.x !== clip.x || scissor.y !== clip.y || scissor.width !== clip.width || scissor.height !== clip.height) {
          pass.setScissorRect(...flip(scissor));
          clip = scissor;
        }
        if (draw.author) {
          this._drawProgram(pass, draw, blend, format, n);
          lastFrame = lastPipeline = lastTexture = lastMesh = undefined; itemsBound = false;
          continue;
        }
        const wide = g.topology === C.X3D_TOPOLOGY_LINES && !!it.material.line_applied && it.material.linewidth_scale >= 1.5;
        const pipeline = this._pipeline(g.topology, g.solid, ccw, blend, wide, format, n, captureCoordinates, it.envCount > 0, count > 0, g.stride === WIDE_STRIDE);
        if (pipeline !== lastPipeline) { pass.setPipeline(pipeline); lastPipeline = pipeline; }
        if (!count) { pass.setBindGroup(1, this.itemGroup, this.itemOffsets, i, 1); itemsBound = false; }
        else if (!itemsBound) { pass.setBindGroup(1, this.itemArrayGroup); itemsBound = true; }
        if (texGroup !== lastTexture) { pass.setBindGroup(2, texGroup); lastTexture = texGroup; }
        if (g.topology !== C.X3D_TOPOLOGY_TRIANGLES) {
          if (!g.primGroup) continue;                 // cpu_raster draws only indexed lines and points
          pass.setBindGroup(3, prim || g.primGroup);
          // Each line instance walks one segment. Each point instance draws one square.
          if (g.topology === C.X3D_TOPOLOGY_LINES) pass.draw((Math.max(r.width, r.height) + 2) * (wide ? 6 : 1), Math.floor(g.count / 2));
          else pass.draw(4, g.count);
          continue;
        }
        if (captureCoordinates) {
          // One masked instance per depth sample. Using sample_index here
          // makes SwiftShader unroll the full material shader four times.
          g.primGroup ??= this._primGroup(g.vb, g.ib);
          pass.setBindGroup(3, g.primGroup);
          pass.draw(g.count, n);
          continue;
        }
        if (g !== lastMesh) {
          pass.setVertexBuffer(0, g.vb);
          if (g.ib) pass.setIndexBuffer(g.ib, 'uint32');
          lastMesh = g;
        }
        if (g.ib) pass.drawIndexed(g.count, count || 1, 0, 0, first); else pass.draw(g.count, count || 1, 0, first);
      }
      if (step.volumes.length) {
        pass.end(); pass = begin(false, true);
        pass.setViewport(...flip(step.region), 0, 1);
        pass.setPipeline(this.shared.volPipeline(format, n));
        for (const { atlas, tables, buffers, rect } of step.volumes) {
          pass.setScissorRect(...flip(rect));
          pass.setBindGroup(0, this.device.createBindGroup({ layout: this.shared.volLayout[n], entries: [
            { binding: 0, resource: { buffer: buffers.frame } }, { binding: 1, resource: atlas }, { binding: 2, resource: depthView },
            ...[...tables, buffers.records].map((buffer, i) => ({ binding: 3 + i, resource: { buffer } }))] }));
          pass.draw(3);
        }
      }
      pass.end();
      if (step.splats) {
        --remaining;
        const target = nextColor();
        this._compositeSplats(encoder, step, current, depthView, target,
          !remaining && n > 1 ? resolveView : undefined, format, n);
        current = target;
      }
    }
  }
};
