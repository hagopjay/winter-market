import { C } from '../x3d_c.js';
import { ENV_BYTES, SH_BYTES } from './layout.js';
import { SH_BASIS } from './shading.js';
import { contentKey } from './textures.js';

// Project a bottom-up cube into irradiance / pi, as projectIrradiance does.
// Each invocation integrates one face column. The second pass sums columns and
// applies the cosine-lobe convolution to each band, once per captured image.
const IRRADIANCE_WGSL = SH_BASIS + /* wgsl */`
@group(0) @binding(0) var cube : texture_2d_array<f32>;
@group(0) @binding(1) var<storage, read_write> columns : array<array<vec4f, 9>>;
@group(0) @binding(2) var<storage, read_write> coefficients : array<vec4f, 9>;
@group(0) @binding(3) var<uniform> faces : array<vec4u, 6>;
@compute @workgroup_size(64) fn project(@builtin(global_invocation_id) id : vec3u) {
  let n = faces[id.y].yz;
  if (id.x >= n.x) { return; }
  var sum : array<vec3f, 9>;
  let u = 2.0 * (f32(id.x) + 0.5) / f32(n.x) - 1.0;
  for (var y = 0u; y < n.y; y++) {
    let v = 2.0 * (f32(y) + 0.5) / f32(n.y) - 1.0;
    var d : vec3f;
    switch id.y {
      case 0u: { d = vec3f(u, v, -1.0); }
      case 1u: { d = vec3f(-u, v, 1.0); }
      case 2u: { d = vec3f(1.0, v, u); }
      case 3u: { d = vec3f(-1.0, v, -u); }
      case 4u: { d = vec3f(u, 1.0, v); }
      default: { d = vec3f(u, -1.0, -v); }
    }
    let r2 = 1.0 + u*u + v*v;
    let weight = 4.0 / f32(n.x*n.y) / (r2 * sqrt(r2));
    let c = textureLoad(cube, vec2u(id.x, y), id.y, 0).xyz;
    let linear = select(pow((c + 0.055) / 1.055, vec3f(2.4)), c / 12.92, c <= vec3f(0.04045));
    let basis = shBasis(d / length(d));
    for (var k = 0u; k < 9u; k++) { sum[k] += linear * basis[k] * weight; }
  }
  let column = id.y * textureDimensions(cube).x + id.x;
  for (var k = 0u; k < 9u; k++) { columns[column][k] = vec4f(sum[k], 0.0); }
}
@compute @workgroup_size(9) fn convolve(@builtin(local_invocation_index) k : u32) {
  var sum = vec4f(0.0);
  for (var i = 0u; i < arrayLength(&columns); i++) { sum += columns[i][k]; }
  let band = select(select(0.25, 2.0 / 3.0, k < 4u), 1.0, k == 0u);
  coefficients[k] = sum * band;
}
`;

const sameWords = (a, b) => !!b && a.length === b.length && a.every((x, i) => x === b[i]);
// Cube textures with the captures drawn into them: a generated cube keeps its
// texture objects and rewrites their pixels, which `version` counts.
const imageState = images => images.flatMap(image => [image, image.version || 0]);
const sameState = (a, b) => !!b && a.length === b.length && a.every((x, i) => x === b[i]);

export const environmentMethods = {
  // The light list and per-placement indices belong to one C feed snapshot.
  // EnvironmentLight field edits can leave the ordinary light delta unchanged.
  _readEnvironmentLights() {
    const br = this.browser, b = br.b, d = this.device;
    // A light snapshot is rebuilt every tick. Reuse the upload while the
    // same decoded image supplies any diffuse or specular cube.
    const previous = this.envImages, images = new Map();
    this.envImages = images;
    this.environmentLights = [];
    b.scoped(a => {
      const out = a.out(); br._check(b.fn.x3d_session_environment_lights(br.session, out));
      const lights = b.u32(out);
      try {
        br._check(b.fn.x3d_environment_lights_count(lights, out));
        const n = b.u32(out);
        const nearest = mag => mag === C.X3D_MAG_NEAREST_PIXEL || mag === C.X3D_MAG_FASTEST;
        const texture = (i, which) => {
          const t = br._read('x3d_texture_data', b.fn.x3d_environment_lights_texture, lights, i, which);
          const ref = { nearestMask: nearest(t.mag_filter) ? 0x3f : 0 };
          if (t.source === C.X3D_TEXTURE_GENERATED_CUBE) return { ...ref, target: t.target };
          if (t.source !== C.X3D_TEXTURE_CUBE) return null;
          if (t.stage_count || (t.rgba && t.depth === 6)) {
            const faces = this._cubeFaces(t, k => b.fill('x3d_texture_data', b.fn.x3d_environment_lights_texture_stage_at, lights, i, which, k)[1]);
            ref.nearestMask = faces.reduce((mask, f, k) => nearest(f?.mag) ? mask | (1 << k) : mask, 0);
            this._whenCubeFaces(faces, decoded => {
              if (this.destroyed || images !== this.envImages) return;
              // cubeFacesOf needs all six faces. Texture::sampleCube returns white for a missing specular face.
              if (which === C.X3D_ENVIRONMENT_DIFFUSE && !decoded.every(Boolean)) return;
              // URL faces are stable until a refresh, inline pixels while their bytes are.
              const key = JSON.stringify(faces.map(f => f && (f.rgba ? [f.width, f.height, contentKey(f.rgba)]
                : [f.base, f.urls, String(f.refresh)])));
              ref.image = images.get(key) || previous.get(key) || this._uploadCubeLayers(decoded);
              if (ref.image) images.set(key, ref.image);
            });
            return ref;
          }
          if (!t.rgba && t.url_count) {
            const { urls, base, refresh } = this._textureImage(t);
            this._whenDecoded(this._decodeURL(urls, base, { cube: true, generation: refresh }), img => {
              if (!img || this.destroyed || images !== this.envImages) return;
              ref.image = images.get(img) || previous.get(img) || this._uploadImageCube(img);
              images.set(img, ref.image);
            });
            return ref;
          }
          return null;
        };
        for (let i = 0; i < n; i++) {
          const light = br._read('x3d_environment_light_data', b.fn.x3d_environment_lights_at, lights, i);
          const p = light.diffuse_coefficients >> 2;
          this.environmentLights.push({ ...light, sh: p ? br.M.HEAPF32.slice(p, p + 27) : null,
            diffuse: light.has_diffuse_texture ? texture(i, C.X3D_ENVIRONMENT_DIFFUSE) : null,
            specular: light.has_specular_texture ? texture(i, C.X3D_ENVIRONMENT_SPECULAR) : null });
        }
        const ids = a.bytes(n * 4), indices = [];
        for (const [id, it] of this.items) {
          it.envStart = indices.length;
          if (n) {
            br._check(b.fn.x3d_environment_lights_for_item(lights, br.session, id, ids, n, out));
            for (const i of br.M.HEAPU32.subarray(ids >> 2, (ids >> 2) + b.u32(out))) {
              // planLayers scopes even global lights to their own pass.
              const light = this.environmentLights[i];
              if (light.target === it.target && (it.target || light.layer === it.layer)) indices.push(i);
            }
          }
          it.envCount = indices.length - it.envStart;
        }
        // Same list, same buffer: the frame bind groups stay valid.
        const data = new Uint32Array(indices);
        if (!sameWords(data, this.envIndexData)) {
          this.envIndices?.destroy();
          this.envIndices = null;
          this.envIndexData = data;
          if (data.length) {
            this.envIndices = d.createBuffer({ size: data.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
            d.queue.writeBuffer(this.envIndices, 0, data);
          }
        }
      } finally { b.fn.x3d_environment_lights_free(lights); }
    });
    for (const [key, image] of previous) if (!images.has(key)) image.destroy();
    previous.clear(); // A pending URL must not pick up a destroyed upload.
  },

  _envBuffer(size, usage) {
    const buf = this.device.createBuffer({ size, usage });
    this.frameResources.push(buf);
    return buf;
  },

  _projectIrradiance(encoder, image) {
    const d = this.device;
    if (!this.shared.irradiance) {
      const module = d.createShaderModule({ label: 'irradiance', code: IRRADIANCE_WGSL });
      const pipeline = entryPoint => d.createComputePipeline({ layout: 'auto', compute: { module, entryPoint } });
      this.shared.irradiance = { project: pipeline('project'), convolve: pipeline('convolve') };
    }
    const { project, convolve } = this.shared.irradiance;
    const columns = this._envBuffer(6 * image.width * SH_BYTES, GPUBufferUsage.STORAGE);
    const sh = d.createBuffer({ size: SH_BYTES, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
    const faces = this._envBuffer(6 * 16, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST);
    d.queue.writeBuffer(faces, 0, new Uint32Array(image.faces.flat()));
    const dispatch = (pipeline, entries, x, y) => {
      const pass = encoder.beginComputePass();
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, d.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries }));
      pass.dispatchWorkgroups(x, y); pass.end();
    };
    const sums = { binding: 1, resource: { buffer: columns } };
    dispatch(project, [{ binding: 0, resource: image.createView({ dimension: '2d-array' }) }, sums,
      { binding: 3, resource: { buffer: faces } }], Math.ceil(image.width / 64), 6);
    dispatch(convolve, [sums, { binding: 2, resource: { buffer: sh } }], 1, 1);
    return sh;
  },

  // Every scoped light can have a different specular map. Pack their six-layer
  // images in strips so the shader uses one texture binding for the whole list.
  // The atlas is kept until one of its images changes.
  _specularRegions(encoder, images) {
    const state = imageState(images);
    if (this.specularCache && sameState(state, this.specularCache.state)) return this.specularCache;
    const d = this.device, regions = new Map();
    let atlas = null, owned = false;
    if (images.length === 1) {
      atlas = images[0];
      regions.set(atlas, [0, 0]);
    } else if (images.length) {
      let y = 0, layer = 0, width = 0, height = 0;
      for (const image of images) {
        if (y + image.height > d.limits.maxTextureDimension2D) { y = 0; layer += 6; }
        regions.set(image, [y, layer]);
        y += image.height;
        width = Math.max(width, image.width); height = Math.max(height, y);
      }
      atlas = d.createTexture({ size: [width, height, layer + 6], format: 'rgba8unorm',
        usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST });
      owned = true;
      for (const [image, [row, firstLayer]] of regions)
        encoder.copyTextureToTexture({ texture: image }, { texture: atlas, origin: [0, row, firstLayer] },
          [image.width, image.height, 6]);
    }
    // Passes encoded earlier in this frame may still sample the previous atlas.
    if (this.specularCache?.owned) this.frameResources.push(this.specularCache.atlas);
    return this.specularCache = { state, regions, atlas, owned };
  },

  // The projection of one diffuse cube, redone only when its pixels change.
  _irradiance(encoder, image) {
    let cached = this.irradiance.get(image);
    if (cached?.version !== (image.version || 0)) {
      if (cached) this.frameResources.push(cached.sh);
      this.irradiance.set(image, cached = { version: image.version || 0, sh: this._projectIrradiance(encoder, image) });
    }
    return cached.sh;
  },

  // The light records, specular atlas and irradiance depend on the lights and
  // their images, not on the camera: a static scene builds them once.
  _prepareEnvironment(encoder) {
    this.envData = null; this.specularAtlas = null;
    if (!this.envIndices) return;
    const lights = this.environmentLights;
    const imageOf = t => t?.image || this.images.get(t?.target);
    const { regions, atlas } = this._specularRegions(encoder, [...new Set(lights.map(e => imageOf(e.specular)).filter(Boolean))]);
    this.specularAtlas = atlas;
    const data = new ArrayBuffer(lights.length * ENV_BYTES), f = new Float32Array(data), u = new Uint32Array(data);
    const diffuse = [];
    lights.forEach((e, i) => {
      const o = i * ENV_BYTES / 4;
      for (let k = 0; k < 3; k++) f.set(e.environment_to_world.slice(k * 4, k * 4 + 3), o + k * 4);
      f.set(e.color.map(c => c * e.intensity), o + 12);
      u[o + 15] = !e.sh && e.diffuse?.target ? 1 : 0;
      f.set(e.color.map(c => c * e.ambient_intensity), o + 16);
      u[o + 19] = e.specular?.target ? 1 : 0;
      const specular = imageOf(e.specular);
      if (specular) {
        u.set(regions.get(specular), o + 20);
        u[o + 22] = 1; u[o + 23] = e.specular.nearestMask;
        specular.faces.forEach(([, w, h], k) => u.set([w, h], o + 24 + k * 2));
      }
      if (e.sh) {
        for (let k = 0; k < 9; k++) f.set(e.sh.subarray(k * 3, k * 3 + 3), o + 36 + k * 4);
      } else {
        const img = imageOf(e.diffuse);
        if (img) diffuse.push({ img, offset: (o + 36) * 4 });
      }
    });
    const state = [...imageState(diffuse.map(d => d.img)), ...diffuse.map(d => d.offset)];
    const cached = this.envCache;
    if (cached && sameWords(u, cached.words) && sameState(state, cached.state)) {
      this.envData = cached.buffer;
      return;
    }
    // A new buffer: queue writes land before this frame's commands, which may
    // already read the old one.
    if (cached) this.frameResources.push(cached.buffer);
    const buffer = this.device.createBuffer({ size: data.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    this.device.queue.writeBuffer(buffer, 0, data);
    for (const { img, offset } of diffuse)
      encoder.copyBufferToBuffer(this._irradiance(encoder, img), 0, buffer, offset, SH_BYTES);
    const live = new Set(diffuse.map(d => d.img));
    for (const [image, { sh }] of this.irradiance) if (!live.has(image)) {
      this.frameResources.push(sh);
      this.irradiance.delete(image);
    }
    this.envData = buffer;
    this.envCache = { buffer, words: u, state };
  }
};
