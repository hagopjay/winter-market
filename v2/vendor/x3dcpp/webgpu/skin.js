import { C } from '../x3d_c.js';
import { STRIDE } from './layout.js';

// HAnim skinning on the GPU (ADR-0055): the formula in x3d_c.h's
// x3d_session_item_skin, one invocation per vertex, written into the
// placement's own vertex buffer. `indices` holds the corner sources, then the
// source_count + 1 influence offsets, then (joint, weight bits) pairs;
// `bindData` the bind positions, then the corner normals; `pose` the palette,
// the normal palette, then the pre and post displacer offsets.
const SKIN_WGSL = /* wgsl */`
struct Params { vertexCount : u32, stride : u32, jointCount : u32, sourceCount : u32, flags : u32 };
@group(0) @binding(0) var<uniform> params : Params;
@group(0) @binding(1) var<storage, read_write> vertices : array<f32>;
@group(0) @binding(2) var<storage, read> indices : array<u32>;
@group(0) @binding(3) var<storage, read> bindData : array<f32>;
@group(0) @binding(4) var<storage, read> pose : array<f32>;
fn vec3At(base : u32) -> vec3f { return vec3f(pose[base], pose[base + 1u], pose[base + 2u]); }
fn matrix(j : u32) -> mat4x4f {
  let b = 16u * j;
  return mat4x4f(pose[b], pose[b + 1u], pose[b + 2u], pose[b + 3u], pose[b + 4u], pose[b + 5u], pose[b + 6u], pose[b + 7u],
                 pose[b + 8u], pose[b + 9u], pose[b + 10u], pose[b + 11u], pose[b + 12u], pose[b + 13u], pose[b + 14u], pose[b + 15u]);
}
@compute @workgroup_size(64) fn skin(@builtin(global_invocation_id) id : vec3u) {
  let i = id.x;
  if (i >= params.vertexCount) { return; }
  let s = indices[i];
  if (s == 0xffffffffu) { return; }
  let joints = params.jointCount;
  let normals = (params.flags & 1u) != 0u;
  let displaced = (params.flags & 2u) != 0u;
  let offsets = params.vertexCount;
  let first = indices[offsets + s];
  let last = indices[offsets + s + 1u];
  let pairs = offsets + params.sourceCount + 1u;
  var q = vec3f(bindData[3u * s], bindData[3u * s + 1u], bindData[3u * s + 2u]);
  let displacers = 32u * joints;
  if (displaced) { q += vec3At(displacers + 3u * s); }
  let nb = 3u * (params.sourceCount + i);
  let n0 = select(vec3f(0.0), vec3f(bindData[nb], bindData[nb + 1u], bindData[nb + 2u]), normals);
  var p = q;
  var n = vec3f(0.0);
  if (first < last) {
    p = vec3f(0.0);
    for (var k = first; k < last; k++) {
      let j = indices[pairs + 2u * k];
      if (j >= joints) { continue; }
      let w = bitcast<f32>(indices[pairs + 2u * k + 1u]);
      p += (matrix(j) * vec4f(q, 1.0)).xyz * w;
      n += (matrix(joints + j) * vec4f(n0, 0.0)).xyz * w;
    }
  }
  if (displaced) { p += vec3At(displacers + 3u * (params.sourceCount + s)); }
  let v = i * params.stride;
  vertices[v] = p.x; vertices[v + 1u] = p.y; vertices[v + 2u] = p.z;
  if (normals) {
    var out = n0;
    let l = length(n);
    if (first < last && l > 0.0 && (bitcast<u32>(l) & 0x7f800000u) != 0x7f800000u) { out = n * (1.0 / l); }
    vertices[v + 3u] = out.x; vertices[v + 4u] = out.y; vertices[v + 5u] = out.z;
  }
}
`;

const KEEP = 0xFFFFFFFF;

export const skinMethods = {
  _skinPipeline() {
    if (!this.shared.skin) {
      const d = this.device, module = d.createShaderModule({ label: 'skin', code: SKIN_WGSL });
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
    d.queue.writeBuffer(skin.params, 0, new Uint32Array([V, STRIDE, J, S, (skin.normals ? 1 : 0) | (data.displaced ? 2 : 0), 0, 0, 0]));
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
