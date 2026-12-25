import { SHADERS } from './shaders.js';

const BLOCK = 256, PLACED = 48, HEADER = 16 + 256 * 4; // cut.slang: slots, words of Placed, bytes before STARTS

function splatCutPipelines(device) {
  const module = device.createShaderModule({ label: 'splat-cut', code: SHADERS['splat-cut'] });
  const layout = types => device.createBindGroupLayout({ entries: types.map((type, binding) =>
    ({ binding, visibility: GPUShaderStage.COMPUTE, buffer: { type } })) });
  const read = 'read-only-storage', write = 'storage';
  const pipelines = { shared: layout(['uniform', read, read, write, write]),
    measured: layout([read, read]), emitted: layout([read, read, write, write]) };
  for (const [entryPoint, own] of Object.entries({ measure: pipelines.measured, settle: null, tally: null, refine: null,
    count: null, prefix: null, emit: pipelines.emitted }))
    pipelines[entryPoint] = device.createComputePipeline({ compute: { module, entryPoint },
      layout: device.createPipelineLayout({ bindGroupLayouts: own ? [pipelines.shared, own] : [pipelines.shared] }) });
  return pipelines;
}

// The slot blocks and splats of `counts` placements under a budget, or null when
// the device cannot bind or dispatch them.
function splatCutShape(limits, counts, budget) {
  const starts = [], blocks = [];
  let roots = 0, leaves = 0;
  counts.forEach((n, j) => {
    starts.push(BLOCK * blocks.length);
    if (!n || roots === budget) return;
    roots++; leaves += n;
    for (let i = 0; i < 2 * n; i += BLOCK) blocks.push(j);
  });
  const fits = limits.maxStorageBuffersPerShaderStage >= 8 && blocks.length < 1 << 16 &&
    blocks.length <= limits.maxComputeWorkgroupsPerDimension &&
    blocks.length * BLOCK * 4 <= Math.min(limits.maxStorageBufferBindingSize, limits.maxBufferSize);
  return fits ? { starts, blocks: new Uint32Array(blocks), splits: budget - roots, capacity: Math.min(budget, leaves) } : null;
}

/** The cut of one view into `centres` and `shapes`, which hold `capacity` splats. The rest of them stay
 * transparent. Returns the buffers to fill for a view and a function that takes the cut in a pass. */
function gpuSplatCut(device, pipelines, shape, { nodes, reaches, sources }, [centres, shapes], placements, storage, buffers) {
  const count = shape.blocks.length;
  const placed = storage(placements * PLACED * 4), blocks = storage(count * 4), sizes = storage(count * BLOCK * 4);
  const state = storage(HEADER + count * 4);
  const params = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  buffers.push(params);
  device.queue.writeBuffer(blocks, 0, shape.blocks);
  const bind = (layout, ...entries) => device.createBindGroup({ layout,
    entries: entries.map((buffer, binding) => ({ binding, resource: { buffer } })) });
  const shared = bind(pipelines.shared, params, placed, blocks, sizes, state);
  const measured = bind(pipelines.measured, nodes, reaches), emitted = bind(pipelines.emitted, nodes, sources, centres, shapes);
  return { params, placed, take(encoder) {
    encoder.clearBuffer(state, 0, HEADER);
    encoder.clearBuffer(centres);
    const pass = encoder.beginComputePass();
    const run = (name, groups) => { pass.setPipeline(pipelines[name]); pass.dispatchWorkgroups(groups); };
    pass.setBindGroup(0, shared);
    pass.setBindGroup(1, measured);
    run('measure', count); run('settle', count);
    for (let i = 0; i < 7; i++) { run('tally', count); run('refine', 1); }
    run('count', count); run('prefix', 1);
    pass.setBindGroup(1, emitted);
    run('emit', count);
    pass.end();
  } };
}

export { PLACED, splatCutPipelines, splatCutShape, gpuSplatCut };
