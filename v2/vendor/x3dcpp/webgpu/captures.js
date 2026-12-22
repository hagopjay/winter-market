import { FULLSCREEN_VS } from './background.js';

const CAPTURE_WGSL = FULLSCREEN_VS + /* wgsl */`
@group(0) @binding(0) var color : texture_2d<f32>;
@group(0) @binding(1) var depth : texture_depth_2d;
@group(0) @binding(2) var<uniform> params : vec4f; // near, white distance, channels, projection
@fragment fn store(@builtin(position) p : vec4f) -> @location(0) vec4f {
  let xy = vec2i(i32(p.x), i32(textureDimensions(color).y) - 1 - i32(p.y));
  var c = textureLoad(color, xy, 0);
  if (params.z == 0.0) {
    let z = textureLoad(depth, xy, 0);
    // Linear eye distance, black at near and white at far (or the scene bound).
    var linear = 1.0 - z;
    if (params.w <= 0.0 && z > 0.0) {
      let a = params.x * (1.0 - z);
      let span = select(a + params.y * z, (params.y - params.x) * z, params.w < 0.0);
      linear = min(1.0, a / span);
    }
    return vec4f(vec3f(floor(linear * 255.0 + 0.5) / 255.0), 1.0);
  }
  if (params.z <= 2.0) { c = vec4f(c.rrr, c.a); }
  if (params.z == 1.0 || params.z == 3.0) { c.a = 1.0; }
  return c;
}
@fragment fn mip(@builtin(position) p : vec4f) -> @location(0) vec4f {
  let xy = vec2i(p.xy) * 2; let edge = vec2i(textureDimensions(color)) - 1;
  var sum = vec4f(0.0);
  for (var y = 0; y < 2; y++) { for (var x = 0; x < 2; x++) {
    sum += round(textureLoad(color, min(edge, xy + vec2i(x, y)), 0) * 255.0);
  }}
  return floor((sum + 2.0) * 0.25) / 255.0;
}
`;

export const captureMethods = {
  _captureEnvironment(index) {
    const br = this.browser, b = br.b, M = br.M;
    return b.scoped(a => {
      const out = a.out();
      br._check(b.fn.x3d_session_rendered_texture_environment(br.session, index, out));
      const ep = b.u32(out);
      try {
        const e = br._read('x3d_environment_data', b.fn.x3d_environment_view, ep);
        const floats = (p, n) => M.HEAPF32.slice(p >> 2, (p >> 2) + n);
        const faces = Array.from({ length: 6 }, (_, i) => {
          const [, t] = b.fill('x3d_texture_data', b.fn.x3d_environment_face, ep, i);
          return t && { width: t.width, height: t.height, repeatS: t.repeat_s, repeatT: t.repeat_t,
            urls: Array.from({ length: t.url_count }, (_, k) => b.xstr(b.read('x3d_string', t.urls + k * 8))),
            baseURL: b.str(t.base_url), rgba: t.rgba ? M.HEAPU8.slice(t.rgba, t.rgba + t.width * t.height * 4) : null };
        });
        return { hasBackground: !!e.has_background, orientation: e.background_orientation, transparency: e.background_transparency,
          skyColor: floats(e.sky_color, 3 * e.sky_color_count), skyAngle: floats(e.sky_angle, e.sky_angle_count),
          groundColor: floats(e.ground_color, 3 * e.ground_color_count), groundAngle: floats(e.ground_angle, e.ground_angle_count),
          fogColor: e.fog_color, fogType: e.fog_type, fogVisibilityRange: e.fog_visibility_range, faces };
      } finally { b.fn.x3d_environment_free(ep); }
    });
  },

  _readCaptures() {
    const br = this.browser, b = br.b;
    for (const L of this.rendered) {
      L.dropped = true;
      this._releaseTexture(L.bgAtlas);
    }
    this.rendered = []; this.cubes = [];
    // A one-shot capture (RenderedTexture update NEXT_FRAME_ONLY, GeneratedCubeMapTexture
    // NEXT_FRAME_ONLY) asks for a draw during one tick only. A host that ticks and syncs twice
    // before drawing still draws it: the request stays pending until render() consumes it.
    const pending = br.session === this.captureSession ? this.pendingCaptures : new Set();
    this.pendingCaptures = new Set();
    const keep = t => {
      if (!t.render && pending.has(t.target)) t.render = 1;
      if (t.render) this.pendingCaptures.add(t.target);
    };
    b.scoped(a => {
      const count = a.out();
      br._check(b.fn.x3d_session_rendered_texture_count(br.session, count));
      for (let i = 0; i < b.u32(count); i++) {
        const t = br._read('x3d_rendered_texture_data', b.fn.x3d_session_rendered_texture_at, br.session, i);
        t.camera = br._read('x3d_camera_data', b.fn.x3d_session_rendered_texture_camera, br.session, i);
        keep(t);
        if (t.render) {
          t.env = this._captureEnvironment(i);
          this._backgroundFaces(t);
        }
        this.rendered.push(t);
      }
      const out = a.out();
      br._check(b.fn.x3d_session_generated_cube_maps(br.session, out));
      const maps = b.u32(out);
      try {
        br._check(b.fn.x3d_generated_cube_maps_count(maps, count));
        const got = a.out();
        for (let i = 0; i < b.u32(count); i++) {
          const cube = br._read('x3d_generated_cube_map_data', b.fn.x3d_generated_cube_maps_at, maps, i);
          const ids = a.bytes(cube.user_count * 4);
          br._check(b.fn.x3d_generated_cube_maps_users(maps, i, ids, cube.user_count, got));
          cube.users = new Set(br.M.HEAPU32.subarray(ids >> 2, (ids >> 2) + b.u32(got)));
          keep(cube);
          this.cubes.push(cube);
        }
      } finally { b.fn.x3d_generated_cube_maps_free(maps); }
    });
    const live = new Set([...this.rendered, ...this.cubes].map(t => t.target));
    for (const [key, target] of this.captureTargets) if (!live.has(key) || br.session !== this.captureSession) {
      this._releaseCapture(target);
      this.captureTargets.delete(key); this.images.delete(key);
    }
    this.captureSession = br.session;
  },

  _releaseCapture(t) {
    t.color.destroy(); t.depth.destroy(); t.output.destroy(); t.spare?.destroy();
  },

  _captureTarget(desc, w, h, layers, mipmaps) {
    const levels = mipmaps ? 1 + Math.floor(Math.log2(Math.max(w, h))) : 1;
    let t = this.captureTargets.get(desc.target);
    if (t && t.color.width === w && t.color.height === h && t.output.levels === levels) return t;
    // Earlier passes encoded this frame may still sample the previous size.
    if (t) this.retiredCaptures.push(t);
    const usage = GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING;
    const image = () => {
      const texture = this.device.createTexture({ size: [w, h, layers], format: 'rgba8unorm', mipLevelCount: levels, usage: usage | GPUTextureUsage.COPY_SRC });
      texture.levels = levels;
      if (layers === 6) texture.faces = Array.from({ length: 6 }, (_, i) => [0, w, h, i + 1]);
      return texture;
    };
    t = { color: this.device.createTexture({ size: [w, h], format: 'rgba8unorm', usage }),
      depth: this.device.createTexture({ size: [w, h], format: 'depth32float', usage }),
      output: image(), spare: layers === 6 ? image() : null };
    this.captureTargets.set(desc.target, t);
    return t;
  },

  // Convert the top-down framebuffer to bottom-up texture pixels. Each material
  // samples the result through its ordinary sampler, including its mip levels.
  _storeCapture(encoder, image, face, color, depth, camera, channels, used) {
    const d = this.device;
    if (!this.shared.capturePipelines) {
      const module = d.createShaderModule({ label: 'capture', code: CAPTURE_WGSL });
      const pipeline = entryPoint => d.createRenderPipeline({ layout: 'auto', vertex: { module, entryPoint: 'vs' },
        fragment: { module, entryPoint, targets: [{ format: 'rgba8unorm' }] } });
      this.shared.capturePipelines = { store: pipeline('store'), mip: pipeline('mip') };
    }
    const { store, mip } = this.shared.capturePipelines;
    const level = i => image.createView({ dimension: '2d', baseArrayLayer: face, arrayLayerCount: 1, baseMipLevel: i, mipLevelCount: 1 });
    const draw = (pipeline, target, entries) => {
      const pass = encoder.beginRenderPass({ colorAttachments: [{ view: target, loadOp: 'clear', storeOp: 'store' }] });
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, d.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries }));
      pass.draw(3); pass.end();
    };
    const buffer = this._pooled(this.captureParams, used.params++, 16);
    const projection = camera.ortho ? 1 : camera.far_limited ? 0 : -1;
    d.queue.writeBuffer(buffer, 0, new Float32Array([camera.near_plane, camera.far_plane, channels, projection]));
    image.version = (image.version || 0) + 1;
    draw(store, level(0), [{ binding: 0, resource: color }, { binding: 1, resource: depth }, { binding: 2, resource: { buffer } }]);
    for (let i = 1; i < image.levels; i++) draw(mip, level(i), [{ binding: 0, resource: level(i - 1) }]);
  }
};
