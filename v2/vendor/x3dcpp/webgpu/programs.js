import { C, STRUCTS } from '../x3d_c.js';
import { STRIDE, WIDE_STRIDE, TC3 } from './layout.js';
import { loadGlsl } from './glsl.js';
import { SHADERS } from './shaders.js';
import { SURFACE_BLEND } from './pipelines.js';
import { contentKey, imageKey } from './textures.js';

// §31 author shaders. The runtime rewrites a program's GLSL to one form
// (x3d_shader_translate), glsl.wasm compiles that to WGSL, and the WebGPU
// device checks it. A program is then drawn with bind groups of its own:
// group 0 the uniforms, group 1 the textures and samplers, group 2 the glyph
// atlas for Text.

const MAX_PROGRAMS = 256;             // compiled programs kept per device
const ZERO_BYTES = 64;
const MAX_ATTRIBUTE_FLOATS = 512;     // per vertex: WebGPU's 2048-byte stride

// Where a program's streams are in a mesh's vertex buffer: first float and components.
const STREAMS = { [C.X3D_SHADER_STREAM_POSITION]: [0, 3], [C.X3D_SHADER_STREAM_NORMAL]: [3, 3],
  [C.X3D_SHADER_STREAM_COLOR]: [6, 4], [C.X3D_SHADER_STREAM_FOG_DEPTH]: [10, 1] };
const GLYPH_UV = 17;
const FORMATS = { [C.X3D_SHADER_SCALAR_FLOAT]: ['float32', 'float32x2', 'float32x3', 'float32x4'],
  [C.X3D_SHADER_SCALAR_INT]: ['sint32', 'sint32x2', 'sint32x3', 'sint32x4'],
  [C.X3D_SHADER_SCALAR_UINT]: ['uint32', 'uint32x2', 'uint32x3', 'uint32x4'] };
const VIEW_DIMENSIONS = { [C.X3D_SHADER_SAMPLER_2D]: '2d', [C.X3D_SHADER_SAMPLER_3D]: '3d', [C.X3D_SHADER_SAMPLER_CUBE]: 'cube' };

/** Layouts and compiled programs, shared by the views of one device. */
function programShared(device, shared) {
  if (shared.programs) return shared.programs;
  const visibility = GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT;
  return shared.programs = {
    compiled: new Map(), samplers: new Map(),
    uniformLayout: device.createBindGroupLayout({ entries: [{ binding: 0, visibility, buffer: { type: 'read-only-storage' } }] }),
    glyphLayout: device.createBindGroupLayout({ entries: [{ binding: 0, visibility, texture: {} }, { binding: 1, visibility, sampler: {} }] }),
    glyphSampler: device.createSampler({ magFilter: 'linear', minFilter: 'linear' }),
  };
}

/** One program's shader modules and pipelines. `state` is 'pending', 'valid' or 'invalid'. */
class Program {
  constructor(device, shared, text) {
    Object.assign(this, { device, shared, text, state: 'pending', error: '', modules: {}, pipelines: new Map() });
    const visibility = GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT;
    this.textureLayout = device.createBindGroupLayout({ entries: text.samplers.flatMap((s, k) => [
      { binding: 2 * k, visibility, texture: { viewDimension: VIEW_DIMENSIONS[s.kind] } },
      { binding: 2 * k + 1, visibility, sampler: {} }]) });
    this.layout = glyphs => device.createPipelineLayout({ bindGroupLayouts:
      [shared.uniformLayout, this.textureLayout, ...glyphs ? [shared.glyphLayout] : []] });
    this.ready = this._compile();
  }
  async _compile() {
    try {
      this.wgsl = await loadGlsl();
      this.device.pushErrorScope('validation');
      const options = this._describe({ topology: 'triangle-list', format: 'rgba8unorm', samples: 1 });
      // The scope has the shader compiler's messages, the rejection only that the pipeline failed.
      const pipeline = Promise.resolve(this.device.createRenderPipelineAsync(options)).catch(e => e);
      const failure = await this.device.popErrorScope() || await pipeline;
      if (failure instanceof Error || failure?.message) throw failure;
      this.state = 'valid';
    } catch (e) { this.state = 'invalid'; this.error = e.message || String(e); }
  }
  module(name) {
    // texture() and dFdx() are allowed anywhere in GLSL. WGSL wants uniform control flow or this line.
    return this.modules[name] ??= this.device.createShaderModule({ label: `author ${name}`,
      code: `diagnostic(off, derivative_uniformity);\n${this.wgsl(this.text[name], name === 'fragment' || name === 'glyphFragment')}` });
  }
  /** The vertex buffers of slots 0 (the mesh), 2 (its named attributes) and 3 (zeros). Slot 1 is
   *  the instance slots of the built-in surfaces. */
  _vertexBuffers(mesh, stepMode) {
    const own = [], named = [], zero = [];
    for (const a of this.text.attributes) {
      const stream = mesh?.attributes?.get(a.name), float = a.scalar === C.X3D_SHADER_SCALAR_FLOAT;
      const matches = stream && float && (a.columns === 1 ? stream.components <= 4 : stream.components === a.columns * a.rows);
      let at = null;
      if (!matches && mesh && float && a.columns === 1) {
        if (a.stream === C.X3D_SHADER_STREAM_TEXCOORD)
          at = a.texcoord_set < 4 && mesh.coords3 >> a.texcoord_set & 1 ? [TC3 + (mesh.stride === WIDE_STRIDE ? 3 * a.texcoord_set : 0), 3] : a.texcoord_set < (mesh.glyph ? 3 : 4) ? [11 + 2 * a.texcoord_set, 2] : null;
        else if (mesh.streams.has(a.stream)) at = STREAMS[a.stream];
      }
      for (let c = 0; c < a.columns; c++) {
        const shaderLocation = a.location + c, format = n => FORMATS[a.scalar][n - 1];
        if (matches) named.push({ shaderLocation, offset: 4 * (stream.offset + c * a.rows), format: format(a.columns === 1 ? stream.components : a.rows) });
        else if (at) own.push({ shaderLocation, offset: 4 * at[0], format: format(at[1]) });
        else zero.push({ shaderLocation, offset: 0, format: format(4) });
      }
    }
    if (mesh?.glyph) own.push({ shaderLocation: this.text.glyphLocation, offset: 4 * GLYPH_UV, format: 'float32x2' });
    const slot = (attributes, arrayStride) => attributes.length ? { arrayStride, stepMode, attributes } : null;
    return [slot(own, 4 * (mesh?.stride ?? STRIDE)), null, slot(named, 4 * (mesh?.attributeStride || 0)), slot(zero, 0)];
  }
  _describe({ topology, format, samples, mesh = null, cull = false, ccw = true, blend = false }) {
    const points = topology === 'triangle-strip', glyphs = !!mesh?.glyph;
    return { layout: this.layout(glyphs), multisample: { count: samples },
      vertex: { module: this.module(points ? 'pointVertex' : glyphs ? 'glyphVertex' : 'vertex'), entryPoint: 'main',
        buffers: this._vertexBuffers(mesh, points ? 'instance' : 'vertex') },
      fragment: { module: this.module(glyphs ? 'glyphFragment' : 'fragment'), entryPoint: 'main', targets: [{ format, blend: blend ? SURFACE_BLEND : undefined }] },
      primitive: { topology, cullMode: cull ? 'back' : 'none', frontFace: ccw ? 'ccw' : 'cw' },
      depthStencil: { format: 'depth32float', depthWriteEnabled: !blend, depthCompare: 'greater' } };
  }
  pipeline(options) {
    const { mesh, topology, format, samples, cull, ccw, blend } = options;
    const key = [mesh.vertexLayout, topology, format, samples, cull, ccw, blend].join();
    let p = this.pipelines.get(key);
    if (!p) this.pipelines.set(key, p = this.device.createRenderPipeline(this._describe(options)));
    return p;
  }
}

export const programMethods = {
  _programs() { return programShared(this.device, this.shared); },

  /** A translation's texts and interface, copied out of the runtime. */
  _programText(translation) {
    const { b } = this.browser, br = this.browser;
    const t = br._read('x3d_shader_translation_data', b.fn.x3d_shader_translation_view, translation);
    return { vertex: b.xstr(t.vertex), fragment: b.xstr(t.fragment), pointVertex: b.xstr(t.point_vertex),
      glyphVertex: b.xstr(t.glyph_vertex), glyphFragment: b.xstr(t.glyph_fragment), glyphLocation: t.glyph_location,
      uniformBytes: t.uniform_bytes,
      attributes: Array.from({ length: t.attribute_count }, (_, i) => {
        const a = br._read('x3d_shader_attribute_data', b.fn.x3d_shader_translation_attribute_at, translation, i);
        return { ...a, name: b.str(a.name) };
      }),
      samplers: Array.from({ length: t.sampler_count }, (_, i) =>
        br._read('x3d_shader_sampler_data', b.fn.x3d_shader_translation_sampler_at, translation, i)) };
  },

  _program(text) {
    const shared = this._programs(), { compiled } = shared;
    const key = `${text.vertex}\0${text.fragment}\0${text.samplers.map(s => s.kind)}`;
    let program = compiled.get(key);
    if (program) return program;
    // Items keep the program they draw with, so forgetting it here costs at most another compile.
    if (compiled.size >= MAX_PROGRAMS) compiled.delete(compiled.keys().next().value);
    compiled.set(key, program = new Program(this.device, shared, text));
    const done = program.ready.finally(() => { this.compiling.delete(done); });
    this.compiling.add(done);
    return program;
  },

  /** X3DBrowser asks for a verdict on a translated program: { state, error }. */
  checkProgram(translation) { return this._program(this._programText(translation)); },
  /** The same for one stage on its own. */
  checkStage(translation) {
    const { vertex, fragment } = this._programText(translation), text = vertex || fragment;
    let stage = this.stages.get(text);
    if (!stage) {
      if (this.stages.size >= MAX_PROGRAMS) this.stages.delete(this.stages.keys().next().value);
      this.stages.set(text, stage = { state: 'pending', error: '' });
      const done = loadGlsl().then(wgsl => { wgsl(text, !vertex); stage.state = 'valid'; })
        .catch(e => { stage.state = 'invalid'; stage.error = e.message; })
        .finally(() => { this.compiling.delete(done); });
      this.compiling.add(done);
    }
    return stage;
  },
  /** Resolves when every shader program started so far has compiled. The next tick selects them. */
  async programsReady() { while (this.compiling.size) await Promise.all([...this.compiling]); },

  // ---- a placement's program ----
  _readProgram(id, material) {
    const br = this.browser, { b, M } = br;
    return b.scoped(a => {
      const out = a.out(), status = b.fn.x3d_session_item_shader(br.session, id, out);
      if (status === C.X3D_ERR_NOT_FOUND) return null;
      br._check(status);
      const shader = b.u32(out);
      let translation;
      // Without a check by this view (a session that started before it) the text can have no
      // translation. The session hears that on its next tick.
      try { if (b.fn.x3d_shader_translate(shader, out) !== C.X3D_OK) return null; translation = b.u32(out); }
      finally { b.fn.x3d_shader_free(shader); }
      const text = this._programText(translation);
      const it = { translation, program: this._program(text), textures: [], group: null, groupTextures: null };
      it.textures = text.samplers.map((s, k) => {
        if (!s.has_texture) return { kind: s.kind, texture: null, srgb: false };
        const [, t] = b.fill('x3d_texture_data', b.fn.x3d_shader_translation_texture, translation, k);
        const stage = n => b.fill('x3d_texture_data', b.fn.x3d_shader_translation_texture_stage, translation, k, n)[1];
        const source = t.source === C.X3D_TEXTURE_SOURCE_MULTI && t.stage_count ? stage(0) && this._readTexture(stage(0), () => null) : this._readTexture(t, stage);
        return source ? this._programTexture(it, s, source, material) : { kind: s.kind, texture: null, srgb: false };
      });
      return it;
    });
  },
  _releaseProgram(it) {
    if (!it) return;
    it.released = true;
    this.browser.b.fn.x3d_shader_translation_free(it.translation);
    for (const t of it.textures) this._releaseTexture(t.texture);
  },

  _programTexture(it, { kind, from_field }, t, material) {
    // A colour texture of a PhysicalMaterial is stored sRGB, as the surface shader reads it.
    const srgb = !from_field && material.model === C.X3D_MATERIAL_PHYSICAL &&
      (t.slot === C.X3D_TEXTURE_SLOT_BASE_COLOR || t.slot === C.X3D_TEXTURE_SLOT_EMISSIVE);
    const entry = { kind, srgb, texture: null, target: t.target, sampler: this._sampler(t, kind) };
    const install = texture => {
      if (this.destroyed || it.released || !texture || texture === this.white) return;
      this._releaseTexture(entry.texture);
      entry.texture = texture;
    };
    if (kind === C.X3D_SHADER_SAMPLER_2D) {
      const mip = t.mipmaps && [3, 4, 6, 7].includes(t.min);
      if (t.rgba && t.width && t.height) install(this._shared2D(t, mip));
      else if (!t.target && t.urls.length)
        this._whenDecoded(this._decodeURL(t.urls, t.base), img => { if (img && !this.destroyed && !it.released) install(this._shared2D(img, mip)); });
    } else if (kind === C.X3D_SHADER_SAMPLER_3D && t.volume) {
      this._whenVolume(t.volume, volume => { if (!this.destroyed && !it.released) install(this._shared3D(volume)); });
    } else if (kind === C.X3D_SHADER_SAMPLER_CUBE && !t.target) {
      if (t.faces) this._whenCubeFaces(t.faces, faces => { if (!this.destroyed && !it.released) install(this._sharedCubeLayers(faces)); });
      else if (t.urls.length) this._whenDecoded(this._decodeURL(t.urls, t.base, { cube: true, generation: t.refresh }), img => {
        if (img && !this.destroyed && !it.released) install(this._sharedCubeLayers(img.rgba.map(rgba => ({ width: img.width, height: img.height, rgba }))));
      });
    }
    return entry;
  },

  _sampler(t, kind) {
    const wrap = kind === C.X3D_SHADER_SAMPLER_3D && t.volume ? t.volume.wrap : kind === C.X3D_SHADER_SAMPLER_CUBE ? [3, 3] : t.wrap;
    // WebGPU has no border colour, so CLAMP_TO_BOUNDARY clamps to the edge.
    const [addressModeU, addressModeV, addressModeW] = [0, 1, 2].map(i =>
      wrap[i] === C.X3D_BOUNDARY_REPEAT ? 'repeat' : wrap[i] === C.X3D_BOUNDARY_MIRRORED_REPEAT ? 'mirror-repeat' : 'clamp-to-edge');
    const nearest = [C.X3D_MIN_NEAREST_PIXEL, C.X3D_MIN_NEAREST_PIXEL_AVG_MIPMAP, C.X3D_MIN_NEAREST_PIXEL_NEAREST_MIPMAP, C.X3D_MIN_FASTEST];
    const minFilter = nearest.includes(t.min) ? 'nearest' : 'linear';
    const magFilter = t.mag === C.X3D_MAG_NEAREST_PIXEL || t.mag === C.X3D_MAG_FASTEST ? 'nearest' : 'linear';
    const mipmapFilter = [C.X3D_MIN_AVG_PIXEL_AVG_MIPMAP, C.X3D_MIN_NEAREST_PIXEL_AVG_MIPMAP].includes(t.min) ? 'linear' : 'nearest';
    const maxAnisotropy = minFilter === 'linear' && magFilter === 'linear' && mipmapFilter === 'linear' ? Math.min(16, Math.max(1, Math.floor(t.aniso))) : 1;
    const { samplers } = this._programs(), desc = { addressModeU, addressModeV, addressModeW, minFilter, magFilter, mipmapFilter, maxAnisotropy };
    const key = Object.values(desc).join();
    if (!samplers.has(key)) samplers.set(key, this.device.createSampler(desc));
    return samplers.get(key);
  },

  _shared3D(volume) {
    const { slices } = volume;
    const key = slices ? slices.map(imageKey) : `${volume.width}x${volume.height}x${volume.depth}:${contentKey(volume.rgba)}`;
    return this._cachedTexture(`3d:${key}`, () => {
      const v = this._volumePixels(volume);
      if (!v) return this.white;
      const { width, height, depth, rgba } = v, limit = this.device.limits.maxTextureDimension3D;
      if (Math.max(width, height, depth) > limit) return this.white;
      const texture = this.device.createTexture({ dimension: '3d', size: [width, height, depth], format: 'rgba8unorm',
        viewFormats: ['rgba8unorm-srgb'], usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST });
      this.device.queue.writeTexture({ texture }, rgba, { bytesPerRow: width * 4, rowsPerImage: height }, [width, height, depth]);
      return texture;
    });
  },
  _sharedCubeLayers(faces) {
    return this._cachedTexture(`cubelayers:${faces.map(imageKey)}`, () =>
      this._uploadCubeLayers(faces.map(f => f?.rgba && f.width && f.height ? f : null)));
  },

  // The samplerCube form of a six-layer texture. `layers` is uploaded once, or drawn by a
  // generated cube, whose version counts its draws.
  _cubeOf(encoder, layers) {
    let cube = this.cubeTextures.get(layers);
    if (cube) cube.idle = 0;
    if (cube && cube.version === layers.version) return cube.texture;
    const d = this.device, shared = this._programs();
    if (!shared.cubePipeline) {
      const module = d.createShaderModule({ label: 'cube', code: SHADERS.cube });
      shared.cubePipeline = d.createRenderPipeline({ layout: 'auto', vertex: { module, entryPoint: 'vs' },
        fragment: { module, entryPoint: 'fs', targets: [{ format: 'rgba8unorm' }] } });
    }
    if (!cube) {
      const side = Math.max(layers.width, layers.height), sizes = new Float32Array(24);
      layers.faces.forEach(([, w, h, layer], i) => sizes.set([w, h, layer ? 1 : 0], 4 * i));
      const buffer = d.createBuffer({ size: 96, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
      d.queue.writeBuffer(buffer, 0, sizes);
      cube = { buffer, idle: 0, texture: d.createTexture({ size: [side, side, 6], format: 'rgba8unorm', viewFormats: ['rgba8unorm-srgb'],
        usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING }),
        group: d.createBindGroup({ layout: shared.cubePipeline.getBindGroupLayout(0), entries: [
          { binding: 0, resource: layers.createView({ dimension: '2d-array', baseMipLevel: 0, mipLevelCount: 1 }) },
          { binding: 1, resource: { buffer } }] }) };
      this.cubeTextures.set(layers, cube);
    }
    cube.version = layers.version;
    for (let face = 0; face < 6; face++) {
      const pass = encoder.beginRenderPass({ colorAttachments: [{ loadOp: 'clear', storeOp: 'store',
        view: cube.texture.createView({ dimension: '2d', baseArrayLayer: face, arrayLayerCount: 1 }) }] });
      pass.setPipeline(shared.cubePipeline); pass.setBindGroup(0, cube.group); pass.draw(3, 1, 0, face); pass.end();
    }
    return cube.texture;
  },
  // At the start of a frame. A generated cube alternates between two images, so a cube that
  // no program sampled for a frame can be back in the next.
  _sweepCubes() {
    for (const [layers, cube] of this.cubeTextures) {
      if (++cube.idle <= 2) continue;
      cube.texture.destroy(); cube.buffer.destroy(); this.cubeTextures.delete(layers);
    }
  },

  /** What a pass needs to draw `it` with its author's program in the viewport `r` (from the bottom)
   *  of a target `height` rows high, or null to draw its material. */
  _programDraw(encoder, it, r, height, headlight, used) {
    const own = it.program, { program } = own, g = it.mesh, points = g.topology === C.X3D_TOPOLOGY_POINTS;
    if (program.state !== 'valid' || g.glyph && !program.text.glyphVertex) return null;
    if (g.topology !== C.X3D_TOPOLOGY_TRIANGLES && !g.ib) return null;
    const br = it.sourceBrowser ?? this.browser, { b, M } = br, { uniformBytes } = program.text;
    const uniforms = this._pooled(this.programPool, used.programs++, Math.ceil(uniformBytes / 4) * 4, GPUBufferUsage.STORAGE);
    const camera = this.camera, env = this.env;
    b.scoped(a => {
      const frame = a.struct('x3d_shader_frame', { struct_size: STRUCTS.x3d_shader_frame.size, view: camera.view,
        projection: this._projection(r.width / r.height), model: it.model, viewport: [r.x, r.y, r.width, r.height], target_height: height,
        near_plane: camera.near_plane, far_plane: camera.far_plane, headlight,
        fog_color: env.fogColor, fog_type: env.fogType, fog_visibility_range: env.fogVisibilityRange });
      const out = a.bytes(uniformBytes);
      br._check(b.fn.x3d_session_shader_uniforms(br.session, it.id, own.translation, frame, out, uniformBytes));
      this.device.queue.writeBuffer(uniforms, 0, M.HEAPU8, out, uniformBytes);
    });
    const shared = this._programs();
    let group = this.programGroups.get(uniforms);
    if (!group) this.programGroups.set(uniforms, group = this.device.createBindGroup({ layout: shared.uniformLayout,
      entries: [{ binding: 0, resource: { buffer: uniforms } }] }));
    const textures = own.textures.map(({ kind, texture, target }) => {
      const captured = target && this.images.get(target);
      if (kind === C.X3D_SHADER_SAMPLER_CUBE) {
        const layers = target ? captured : texture;
        if (!layers?.faces) return this._whiteTexture(kind);
        return this._cubeOf(encoder, layers);
      }
      return captured || texture || this._whiteTexture(kind);
    });
    if (!own.group || textures.some((t, k) => t !== own.groupTextures[k])) {
      own.groupTextures = textures;
      own.group = this.device.createBindGroup({ layout: program.textureLayout, entries: textures.flatMap((t, k) => {
        const { kind, srgb, sampler, texture, target } = own.textures[k];
        const format = srgb && texture && !target ? 'rgba8unorm-srgb' : 'rgba8unorm';
        return [{ binding: 2 * k, resource: t.createView({ dimension: VIEW_DIMENSIONS[kind], format }) },
          { binding: 2 * k + 1, resource: sampler ?? shared.glyphSampler }];
      }) });
    }
    return { program, uniforms: group, textures: own.group, squares: points && !!program.text.pointVertex };
  },

  _drawProgram(pass, draw, blend, format, samples) {
    const { it, ccw, author } = draw, g = it.mesh, { squares } = author;
    const topology = squares ? 'triangle-strip' : g.topology === C.X3D_TOPOLOGY_TRIANGLES ? 'triangle-list' : g.topology === C.X3D_TOPOLOGY_LINES ? 'line-list' : 'point-list';
    pass.setPipeline(author.program.pipeline({ mesh: g, topology, format, samples, ccw, blend,
      cull: g.topology === C.X3D_TOPOLOGY_TRIANGLES && g.solid }));
    pass.setBindGroup(0, author.uniforms); pass.setBindGroup(1, author.textures);
    if (g.glyph) {
      if (this.glyphGroupOf !== this.glyphAtlas) {
        this.glyphGroupOf = this.glyphAtlas;
        const { glyphLayout, glyphSampler } = this._programs();
        this.glyphGroup = this.device.createBindGroup({ layout: glyphLayout, entries: [
          { binding: 0, resource: this.glyphAtlas.createView() }, { binding: 1, resource: glyphSampler }] });
      }
      pass.setBindGroup(2, this.glyphGroup);
    }
    this.zeroVertex ??= this.device.createBuffer({ size: ZERO_BYTES, usage: GPUBufferUsage.VERTEX });
    pass.setVertexBuffer(0, g.vb); pass.setVertexBuffer(2, g.ab ?? this.zeroVertex); pass.setVertexBuffer(3, this.zeroVertex);
    // One instance per point. The index list becomes runs of consecutive vertices.
    if (squares) for (const [first, count] of g.runs) pass.draw(4, count, 0, first);
    else if (g.ib) { pass.setIndexBuffer(g.ib, 'uint32'); pass.drawIndexed(g.count); }
    else pass.draw(g.count);
  },

  _whiteTexture(kind) {
    if (kind === C.X3D_SHADER_SAMPLER_2D) return this.white;
    return this.whites[kind] ??= (() => {
      const cube = kind === C.X3D_SHADER_SAMPLER_CUBE, layers = cube ? 6 : 1;
      const texture = this.device.createTexture({ dimension: cube ? '2d' : '3d', size: [1, 1, layers], format: 'rgba8unorm',
        usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST });
      this.device.queue.writeTexture({ texture }, new Uint8Array(4 * layers).fill(255), { bytesPerRow: 4, rowsPerImage: 1 }, [1, 1, layers]);
      return texture;
    })();
  },

  _destroyPrograms() {
    for (const buffer of this.programPool) buffer.destroy();
    for (const { texture, buffer } of this.cubeTextures.values()) { texture.destroy(); buffer.destroy(); }
    for (const texture of Object.values(this.whites)) texture.destroy();
    this.zeroVertex?.destroy();
  }
};

/** A mesh's §31.4.2 vertex attributes as one interleaved stream, or nothing. A stream past
 *  WebGPU's vertex size is left out and reads as zeros. */
export function packAttributes(streams, vertexCount) {
  const attributes = new Map();
  let stride = 0;
  for (const { name, components } of streams)
    if (!attributes.has(name) && stride + components <= MAX_ATTRIBUTE_FLOATS) {
      attributes.set(name, { offset: stride, components });
      stride += components;
    }
  if (!stride) return {};
  const attributeData = new Float32Array(stride * vertexCount);
  for (const { name, components, values } of streams) {
    const { offset, components: size } = attributes.get(name) ?? {};
    if (size !== components) continue;
    for (let i = 0; i < vertexCount; i++)
      for (let k = 0; k < components; k++) attributeData[i * stride + offset + k] = values[i * components + k];
  }
  return { attributes, attributeStride: stride, attributeData };
}

/** An index list as [first, count] runs of consecutive vertices. */
export function indexRuns(indices) {
  const runs = [];
  for (const i of indices) {
    const last = runs.at(-1);
    if (last && last[0] + last[1] === i) last[1]++; else runs.push([i, 1]);
  }
  return runs;
}
