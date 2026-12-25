import { SHADERS } from './shaders.js';
import { C } from '../x3d_c.js';

const KEEP = 0xFFFFFFFF;

export const skinMethods = {
  _skinPipeline() {
    if (!this.shared.skin) {
      const d = this.device, module = d.createShaderModule({ label: 'skin', code: SHADERS.skin });
      this.shared.skin = d.createComputePipeline({ layout: 'auto', compute: { module, entryPoint: 'skin' } });
    }
    return this.shared.skin;
  },

  /** The placement's fixed skinning input on the GPU, or null without a skin. */
  _readSkin(id) {
    const br = this.browser, b = br.b, M = br.M, d = this.device;
    return b.scoped(a => {
      const out = a.out(), status = b.fn.x3d_session_item_skin(br.session, id, out);
      if (status === C.X3D_ERR_ARGUMENT) return null;
      br._check(status);
      const skin = b.u32(out);
      try {
        const s = br._read('x3d_skin_data', b.fn.x3d_skin_view, skin), V = s.vertex_count, S = s.source_count, I = s.influence_count;
        const u32 = (p, n) => M.HEAPU32.subarray(p >> 2, (p >> 2) + n);
        const f32 = (p, n) => M.HEAPF32.subarray(p >> 2, (p >> 2) + n);
        const indices = new Uint32Array(V + S + 1 + 2 * I);
        const sources = u32(s.corner_sources, V).slice();
        indices.set(sources);
        indices.set(u32(s.influence_offsets, S + 1), V);
        const joints = I ? u32(s.influence_joints, I) : null;
        const weights = I ? new Uint32Array(f32(s.influence_weights, I).slice().buffer) : null;
        for (let k = 0; k < I; k++) { indices[V + S + 1 + 2 * k] = joints[k]; indices[V + S + 2 + 2 * k] = weights[k]; }
        const normals = !!s.corner_normals;
        const bindData = new Float32Array(3 * S + (normals ? 3 * V : 0));
        bindData.set(f32(s.bind_positions, 3 * S));
        if (normals) bindData.set(f32(s.corner_normals, 3 * V), 3 * S);
        const buffer = data => {
          const buf = d.createBuffer({ size: Math.max(16, data.byteLength), usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
          d.queue.writeBuffer(buf, 0, data);
          return buf;
        };
        return { vertexCount: V, sourceCount: S, jointCount: s.joint_count, normals, displacers: !!s.has_displacers,
          sources, indices: buffer(indices), bindData: buffer(bindData), pose: null, params: null, group: null };
      } finally { b.fn.x3d_skin_free(skin); }
    });
  },

  /**
   * Deform the mesh `g` (its own vertex buffer, holding the base mesh) to the
   * placement's current pose. Returns the deformed positions, read from the
   * posed sources, for bounds and shadow fits.
   */
  _poseSkin(id, g, base) {
    const br = this.browser, b = br.b, M = br.M, d = this.device, skin = g.skin;
    const J = skin.jointCount, S = skin.sourceCount, V = skin.vertexCount;
    let posed;
    const data = b.scoped(a => {
      const out = a.out();
      br._check(b.fn.x3d_session_item_skin_pose(br.session, id, out));
      const pose = b.u32(out);
      try {
        const p = br._read('x3d_skin_pose_data', b.fn.x3d_skin_pose_view, pose);
        const f32 = (ptr, n) => M.HEAPF32.subarray(ptr >> 2, (ptr >> 2) + n);
        const displaced = skin.displacers && p.pre_offsets && p.post_offsets;
        const v = new Float32Array(32 * J + (displaced ? 6 * S : 0));
        if (J) { v.set(f32(p.palette, 16 * J)); v.set(f32(p.normal_palette, 16 * J), 16 * J); }
        if (displaced) { v.set(f32(p.pre_offsets, 3 * S), 32 * J); v.set(f32(p.post_offsets, 3 * S), 32 * J + 3 * S); }
        posed = S ? f32(p.posed_positions, 3 * S).slice() : new Float32Array(0);
        return { values: v, displaced };
      } finally { b.fn.x3d_skin_pose_free(pose); }
    });
    if (!skin.pose || skin.pose.size < data.values.byteLength) {
      skin.pose?.destroy();
      skin.pose = d.createBuffer({ size: Math.max(16, data.values.byteLength), usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
      skin.group = null;
    }
    d.queue.writeBuffer(skin.pose, 0, data.values);
    if (!skin.params) skin.params = d.createBuffer({ size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    d.queue.writeBuffer(skin.params, 0, new Uint32Array([V, g.stride, J, S, (skin.normals ? 1 : 0) | (data.displaced ? 2 : 0), 0, 0, 0]));
    const pipeline = this._skinPipeline();
    if (!skin.group || skin.groupVb !== g.vb) {
      skin.group = d.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries: [
        { binding: 0, resource: { buffer: skin.params } }, { binding: 1, resource: { buffer: g.vb } },
        { binding: 2, resource: { buffer: skin.indices } }, { binding: 3, resource: { buffer: skin.bindData } },
        { binding: 4, resource: { buffer: skin.pose } }] });
      skin.groupVb = g.vb;
    }
    if (V) {
      const encoder = d.createCommandEncoder(), pass = encoder.beginComputePass();
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, skin.group);
      pass.dispatchWorkgroups(Math.ceil(V / 64));
      pass.end();
      d.queue.submit([encoder.finish()]);
    }
    // The vertices the shader writes, on the CPU: posed sources by corner.
    const positions = new Float32Array(3 * V);
    for (let i = 0; i < V; i++) {
      const s = skin.sources[i];
      if (s === KEEP) positions.set(base.subarray(3 * i, 3 * i + 3), 3 * i);
      else positions.set(posed.subarray(3 * s, 3 * s + 3), 3 * i);
    }
    return positions;
  },

  _releaseSkin(skin) {
    if (!skin) return;
    for (const buf of [skin.indices, skin.bindData, skin.pose, skin.params]) buf?.destroy();
  },
};
