import { SHADERS } from './shaders.js';

const STRIDE = 256, STEPS = 7, HEADER = 112;

function splatTilePipelines(device) {
  const module = device.createShaderModule({ label: 'splat-tiles', code: SHADERS['splat-tiles'] });
  const types = ['uniform', 'uniform', 'read-only-storage', 'storage', 'storage', 'storage', 'storage'];
  const group = device.createBindGroupLayout({ entries: types.map((type, binding) =>
    ({ binding, visibility: GPUShaderStage.COMPUTE, buffer: { type, hasDynamicOffset: binding === 1 } })) });
  const layout = device.createPipelineLayout({ bindGroupLayouts: [group] });
  const params = device.createBuffer({ size: STEPS * STRIDE, usage: GPUBufferUsage.UNIFORM, mappedAtCreation: true });
  const steps = new Uint32Array(params.getMappedRange());
  for (let i = 0; i < STEPS; i++) steps[i * STRIDE / 4] = i;
  params.unmap();
  const pipelines = { group, params };
  for (const entryPoint of ['measure', 'choose', 'count', 'prefix', 'emit', 'histogram', 'scatter', 'ranges'])
    pipelines[entryPoint] = device.createComputePipeline({ layout, compute: { module, entryPoint } });
  return pipelines;
}

/** List the projected splats of each tile in draw order (tiles.slang). The grid starts at 16 px
 * tiles; the shader doubles them until the pairs fit. Returns the grid and pair bindings. */
function listSplatTiles(device, encoder, pipelines, frame, projected, count, { width, height }, scratch) {
  const cells = Math.ceil(width / 16) * Math.ceil(height / 16);
  // Four pairs per splat keep 16 px tiles for most captures. One per splat always suffices.
  const capacity = Math.min(Math.max(4 * count, 65536), Math.floor(device.limits.maxStorageBufferBindingSize / 8));
  const blocks = Math.ceil(capacity / 128), digits = Math.ceil((32 - Math.clz32(cells - 1)) / 4);
  const pairs = scratch('pairs', capacity * 8), sorted = scratch('sorted', capacity * 8);
  const offsets = scratch('offsets', Math.max(Math.ceil(count / 128), 16 * blocks) * 4);
  const grid = scratch('grid', HEADER + cells * 8);
  const groups = [[pairs, sorted], [sorted, pairs]].map(([src, dst]) => device.createBindGroup({ layout: pipelines.group,
    entries: [{ buffer: frame }, { buffer: pipelines.params, size: 16 }, projected, src, dst, offsets, grid]
      .map((resource, binding) => ({ binding, resource })) }));
  encoder.clearBuffer(grid.buffer, 0, grid.size);
  const pass = encoder.beginComputePass();
  const run = (name, n = 1) => { pass.setPipeline(pipelines[name]); pass.dispatchWorkgroups(n); };
  const perSplat = Math.ceil(count / 8192), perPair = Math.ceil(capacity / 8192);
  pass.setBindGroup(0, groups[0], [0]);
  run('measure', perSplat); run('choose'); run('count', perSplat); run('prefix'); run('emit', perSplat);
  for (let i = 0; i < digits; i++) {
    pass.setBindGroup(0, groups[i % 2], [(i + 1) * STRIDE]);
    run('histogram', perPair); run('prefix'); run('scatter', perPair);
  }
  pass.setBindGroup(0, groups[digits % 2], [0]);
  run('ranges', perPair);
  pass.end();
  return [grid, digits % 2 ? sorted : pairs];
}

export { splatTilePipelines, listSplatTiles };
