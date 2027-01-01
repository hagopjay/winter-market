import { SHADERS } from './shaders.js';
import { f32 } from './math.js';

function splatSortPipelines(device) {
  const module = device.createShaderModule({ label: 'splat-sort', code: SHADERS['splat-sort'] });
  const group = device.createBindGroupLayout({ entries:
    ['uniform', 'uniform', 'read-only-storage', 'storage', 'storage', 'storage', 'storage', 'storage', 'storage'].map((type, binding) =>
      ({ binding, visibility: GPUShaderStage.COMPUTE, buffer: { type, hasDynamicOffset: binding === 0 } })) });
  const layout = device.createPipelineLayout({ bindGroupLayouts: [group] });
  const pipelines = { group };
  for (const entryPoint of ['keys', 'histogram', 'prefix', 'scatter', 'ties', 'partitionRange', 'finishTies'])
    pipelines[entryPoint] = device.createComputePipeline({ layout, compute: { module, entryPoint } });
  return pipelines;
}

// `stable` keeps equal distances in input order. Otherwise they take the order of
// projectSplats. The returned function sorts for an eye that `write` uploads.
function gpuSplatSort(device, pipelines, count, [order, centres], storage, buffers, stable) {
  const tiles = Math.ceil(count / 128), capacity = Math.ceil(count / 1024), depth = 2 * (31 - Math.clz32(count));
  // At most capacity disjoint large ranges at any depth, each producing
  // at most two terminal jobs. Only adjacent levels need separate queues.
  const leaves = Math.min(count, 1 + 2 * capacity * depth);
  const tmp = storage(8 * count), offsets = storage(16 * tiles * 4), scratch = storage(stable ? 8 : 8 * count);
  const jobs = storage(stable ? 32 : (1 + 2 * capacity + leaves) * 16);
  const init = new Uint32Array(3 * Math.max(1, depth));
  for (let i = 0; i < depth; i++) init.set([0, 1, 1], 3 * i);
  const dispatch = [0, 1].map(() => device.createBuffer({ size: init.byteLength,
    usage: GPUBufferUsage.INDIRECT | GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST }));
  buffers.push(...dispatch);
  const stride = Math.max(16, device.limits.minUniformBufferOffsetAlignment);
  const params = device.createBuffer({ size: Math.max(8, depth) * stride, usage: GPUBufferUsage.UNIFORM, mappedAtCreation: true });
  const u = new Uint32Array(params.getMappedRange());
  for (let i = 0; i < Math.max(8, depth); i++) u.set([i, tiles, capacity, depth], i * stride / 4);
  params.unmap();
  const camera = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  buffers.push(params, camera);
  const groups = [[order, tmp, 0], [tmp, order, 0], [order, tmp, 1]].map(([a, b, out]) => device.createBindGroup({ layout: pipelines.group,
    entries: [params, camera, centres, a, b, offsets, scratch, jobs, dispatch[out]].map((buffer, binding) =>
      ({ binding, resource: { buffer, size: binding === 0 ? 16 : buffer.size } })) }));
  return (encoder, eye, write = (buffer, data) => device.queue.writeBuffer(buffer, 0, data)) => {
    write(camera, eye);
    if (!stable) {
      encoder.clearBuffer(jobs, 0, 4);
      for (const buf of dispatch) device.queue.writeBuffer(buf, 0, init);
    }
    const pass = encoder.beginComputePass();
    const run = (pipeline, n) => { pass.setPipeline(pipeline); pass.dispatchWorkgroups(n); };
    pass.setBindGroup(0, groups[0], [0]);
    run(pipelines.keys, Math.ceil(count / 256));
    for (let i = 0; i < 8; i++) {
      pass.setBindGroup(0, groups[i % 2], [i * stride]);
      run(pipelines.histogram, Math.ceil(tiles / 64));
      run(pipelines.prefix, 1);
      run(pipelines.scatter, Math.ceil(tiles / 64));
    }
    if (count > 16 && !stable) {
      pass.setBindGroup(0, groups[0], [0]);
      run(pipelines.ties, Math.ceil(count / 256));
      if (count > 1024) for (let i = 0; i < depth; i++) {
        pass.setBindGroup(0, groups[i % 2 ? 0 : 2], [i * stride]);
        pass.setPipeline(pipelines.partitionRange);
        pass.dispatchWorkgroupsIndirect(dispatch[i % 2], 12 * i);
      }
      run(pipelines.finishTies, Math.ceil(leaves / 64));
    }
    pass.end();
  };
}

// Mat4::inverse for an affine view. Keep the binary32 rounding of the cofactor
// expansion, including the reciprocal: a last-bit change can break a tie.
function splatEye(m) {
  const term = (i, j, k) => f32(f32(m[i] * m[j]) * m[k]);
  const minor = (a, b, c, d) => f32(f32(m[a] * m[b]) - f32(m[c] * m[d]));
  const det = f32(f32(f32(m[0] * minor(5, 10, 9, 6)) + f32(m[1] * minor(8, 6, 4, 10))) +
    f32(m[2] * minor(4, 9, 8, 5)));
  const eye = new Float32Array(3);
  if (det) for (let i = 0; i < 3; i++) {
    const a = i === 0 ? 4 : 0, b = i === 2 ? 4 : 8;
    let v = f32(term(a, b + 2, 13) - term(a, b + 1, 14));
    v = f32(v + term(b, a + 1, 14));
    v = f32(v - term(b, a + 2, 13));
    v = f32(v - term(12, a + 1, b + 2));
    v = f32(v + term(12, a + 2, b + 1));
    eye[i] = v * f32((i === 1 ? -1 : 1) / det);
  }
  return eye;
}

// SplatProjection.hpp compares squared camera distances with std::sort.
// libstdc++ partitions before the final stable insertion sort, so ties do
// not in general follow mesh order. Mirror its pivot and heap tie choices.
function cpuSplatOrder(centres, eye, pairs, stable) {
  const n = pairs.length / 2;
  const distances = new Float32Array(pairs.buffer);
  for (let i = 0; i < n; i++) {
    const x = f32(centres[4*i] - eye[0]), y = f32(centres[4*i+1] - eye[1]), z = f32(centres[4*i+2] - eye[2]);
    distances[2*i] = f32(f32(x*x) + f32(y*y)) + f32(z*z);
    pairs[2*i+1] = i;
  }
  if (stable) {
    const d = distances.filter((_, i) => i % 2 === 0), order = Uint32Array.from(d, (_, i) => i).sort((a, b) => d[b] - d[a] || a - b);
    order.forEach((from, i) => { distances[2*i] = d[from]; pairs[2*i+1] = from; });
    return;
  }
  const key = i => pairs[2*i];
  const swap = (i, j) => {
    const k = pairs[2*i], v = pairs[2*i+1];
    pairs[2*i] = pairs[2*j]; pairs[2*i+1] = pairs[2*j+1];
    pairs[2*j] = k; pairs[2*j+1] = v;
  };
  function heap(lo, len) {
    function sift(top, end) {
      let i = top;
      while (2*i + 1 < end) {
        let c = 2*i + 1;
        if (c + 1 < end && key(lo+c+1) <= key(lo+c)) c++;
        swap(lo+i, lo+c); i = c;
      }
      while (i > top) {
        const p = (i - 1) >> 1;
        if (key(lo+p) <= key(lo+i)) break;
        swap(lo+p, lo+i); i = p;
      }
    }
    for (let i = len >> 1; i > 0; i--) sift(i-1, len);
    while (--len) { swap(lo, lo+len); sift(0, len); }
  }
  function sort(lo, hi, depth) {
    while (hi - lo > 16) {
      if (!depth--) return heap(lo, hi-lo);
      const a = lo+1, b = (lo+hi) >> 1, c = hi-1;
      const x = key(a), y = key(b), z = key(c);
      swap(lo, x > y ? (y > z ? b : x > z ? c : a) : (x > z ? a : y > z ? c : b));
      const pivot = key(lo);
      let i = a, j = c;
      for (;;) {
        while (key(i) > pivot) i++;
        while (key(j) < pivot) j--;
        if (i >= j) break;
        swap(i++, j--);
      }
      sort(i, hi, depth);
      hi = i;
    }
    for (let i = lo+1; i < hi; i++)
      for (let j = i; j > lo && key(j) > key(j-1); j--) swap(j, j-1);
  }
  sort(0, n, 2 * (31 - Math.clz32(n)));
}

export { splatSortPipelines, gpuSplatSort, splatEye, cpuSplatOrder };
