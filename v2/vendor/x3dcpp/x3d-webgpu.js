// x3d-webgpu.js — draws an X3DBrowser's render feed with WebGPU and WGSL.
export { X3DWebGPUView } from './webgpu/view.js';
export { WGSL } from './webgpu/surface.js';
export { BG_WGSL } from './webgpu/background.js';

export async function requestDevice() {
  if (!navigator.gpu) throw new Error('this browser does not offer WebGPU; open the page in a recent Chrome, Edge or Safari');
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) throw new Error('the browser offers WebGPU but gave no GPU adapter, usually because the GPU is blocklisted or hardware acceleration is off');
  // Large SH streams can exceed WebGPU's default 128 MiB per binding.
  const size = Math.min(adapter.limits.maxStorageBufferBindingSize, adapter.limits.maxBufferSize);
  return adapter.requestDevice({ requiredLimits: { maxStorageBufferBindingSize: size, maxBufferSize: adapter.limits.maxBufferSize } });
}

// Framebuffer::resolve4 averages stored bytes and rounds half steps up. A native
// MSAA resolve may round ties differently, including at a particle silhouette.
function resolveBytes(view, encoder, source, target) {
  const d = view.device;
  const pipelines = view.shared.byteResolves ??= new Map();
  let pipeline = pipelines.get(view.format);
  if (!pipeline) {
    const module = d.createShaderModule({ label: 'resolve', code: `
      @group(0) @binding(0) var samples : texture_multisampled_2d<f32>;
      @vertex fn vs(@builtin(vertex_index) i : u32) -> @builtin(position) vec4f {
        return vec4f(vec2f(f32((i << 1u) & 2u), f32(i & 2u)) * 2.0 - 1.0, 0.0, 1.0);
      }
      @fragment fn fs(@builtin(position) p : vec4f) -> @location(0) vec4f {
        var sum = vec4f(0.0);
        for (var i = 0; i < 4; i++) { sum += round(textureLoad(samples, vec2i(p.xy), i) * 255.0); }
        return floor((sum + 2.0) * 0.25) / 255.0;
      }` });
    pipeline = d.createRenderPipeline({ layout: 'auto', vertex: { module, entryPoint: 'vs' },
      fragment: { module, entryPoint: 'fs', targets: [{ format: view.format }] } });
    pipelines.set(view.format, pipeline);
  }
  const pass = encoder.beginRenderPass({ colorAttachments: [{ view: target, loadOp: 'clear', storeOp: 'store' }] });
  pass.setPipeline(pipeline);
  pass.setBindGroup(0, d.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries: [{ binding: 0, resource: source }] }));
  pass.draw(3); pass.end();
}

/** Render the current feed into an offscreen w x h image; resolves to RGBA bytes, top row first. */
export async function renderToPixels(view, w, h) {
  const d = view.device;
  const n = view.samples;
  const color = d.createTexture({ size: [w, h], format: view.format, usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC });
  const byteResolve = n === 4 && (view.format === 'rgba8unorm' || view.format === 'bgra8unorm');
  const msaa = n > 1 ? d.createTexture({ size: [w, h], format: view.format, sampleCount: n,
    usage: GPUTextureUsage.RENDER_ATTACHMENT | (byteResolve ? GPUTextureUsage.TEXTURE_BINDING : 0) }) : null;
  // Volumes sample the depth buffer, so it is also a texture.
  const depth = d.createTexture({ size: [w, h], format: 'depth32float', sampleCount: n, usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING });
  const row = Math.ceil(w * 4 / 256) * 256;
  const out = d.createBuffer({ size: row * h, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
  const enc = d.createCommandEncoder();
  const target = color.createView(), drawTarget = msaa ? msaa.createView() : target;
  view.render(enc, drawTarget, depth.createView(), w, h, byteResolve ? undefined : target);
  if (byteResolve) resolveBytes(view, enc, drawTarget, target);
  enc.copyTextureToBuffer({ texture: color }, { buffer: out, bytesPerRow: row }, [w, h]);
  d.queue.submit([enc.finish()]);
  await out.mapAsync(GPUMapMode.READ);
  const src = new Uint8Array(out.getMappedRange()), px = new Uint8Array(w * h * 4);
  for (let y = 0; y < h; y++) px.set(src.subarray(y * row, y * row + w * 4), y * w * 4);
  out.unmap(); out.destroy(); color.destroy(); depth.destroy(); msaa?.destroy();
  return px;
}
