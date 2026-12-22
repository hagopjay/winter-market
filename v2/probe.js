// One stopwatch for all six engines. It wraps the browser's own drawing calls before any engine loads, so
// draw calls, triangles and frame times are counted the same way whoever makes them. Nothing here is engine code.
(() => {
  const P = window.probe = { frames: [], on: false, api: '', adapter: '', draws: 0, tris: 0, programs: 0, textures: 0, bufferBytes: 0, errors: [], last: { draws: 0, tris: 0 }, plateau: null, maxTris: 0 };
  let cpu = 0, prevDrawn = 0, stamp = -1, open = false;
  const add = (n, mode, inst = 1) => { P.draws++; P.tris += inst * (mode === 4 ? n / 3 : mode === 5 || mode === 6 ? Math.max(0, n - 2) : 0); };

  // --- WebGL 1 and 2
  const wrap = (o, name, f) => { const g = o && o[name]; if (g) o[name] = function (...a) { f(a, this); if (this.canvas) P.canvas = this.canvas; return g.apply(this, a); }; };
  for (const C of [window.WebGLRenderingContext, window.WebGL2RenderingContext]) {
    const o = C && C.prototype; if (!o) continue;
    wrap(o, 'drawArrays', a => add(a[2], a[0])); wrap(o, 'drawElements', a => add(a[1], a[0]));
    wrap(o, 'drawArraysInstanced', a => add(a[2], a[0], a[3])); wrap(o, 'drawElementsInstanced', a => add(a[1], a[0], a[4]));
    wrap(o, 'drawRangeElements', a => add(a[3], a[0])); wrap(o, 'linkProgram', () => P.programs++); wrap(o, 'createTexture', () => P.textures++);
    wrap(o, 'bufferData', a => { P.bufferBytes += typeof a[1] === 'number' ? a[1] : a[1]?.byteLength || 0; });
    const ge = o.getExtension;
    o.getExtension = function (n) {
      const e = ge.call(this, n);
      if (e && !e.__probe) {
        try { e.__probe = 1; } catch { return e; }
        if (n === 'ANGLE_instanced_arrays') { wrap(e, 'drawArraysInstancedANGLE', a => add(a[2], a[0], a[3])); wrap(e, 'drawElementsInstancedANGLE', a => add(a[1], a[0], a[4])); }
        if (n === 'WEBGL_multi_draw') wrap(e, 'multiDrawElementsWEBGL', a => { for (let i = 0; i < a[6]; i++) add(a[1][a[2] + i], a[0]); });
      }
      return e;
    };
  }
  const gc = HTMLCanvasElement.prototype.getContext;
  HTMLCanvasElement.prototype.getContext = function (k, ...a) {
    const c = gc.call(this, k, ...a);
    if (c && /webgl|webgpu/.test(k) && this.width * this.height > 4) {
      P.api = k === 'webgpu' ? 'WebGPU' : /2/.test(k) ? 'WebGL 2' : 'WebGL 1'; P.canvas = this;
      if (k !== 'webgpu' && !P.adapter) { const e = c.getExtension('WEBGL_debug_renderer_info'); P.adapter = e ? c.getParameter(e.UNMASKED_RENDERER_WEBGL) : ''; }
    }
    return c;
  };

  // --- WebGPU. A render bundle's draws are tallied when it is recorded and added each time it runs.
  const topo = new WeakMap(), pass = window.GPURenderPassEncoder?.prototype, bundle = window.GPURenderBundleEncoder?.prototype, dev = window.GPUDevice?.prototype;
  const MODE = { 'triangle-list': 4, 'triangle-strip': 5 };
  if (pass) {
    for (const n of ['createRenderPipeline', 'createRenderPipelineAsync']) {
      const g = dev[n]; dev[n] = function (d) { P.programs++; const r = g.call(this, d), m = MODE[d.primitive?.topology || 'triangle-list'] || 0; if (r.then) r.then(p => topo.set(p, m), () => {}); else topo.set(r, m); return r; };
    }
    wrap(dev, 'createTexture', () => P.textures++); wrap(dev, 'createBuffer', a => { P.bufferBytes += a[0].size || 0; });
    for (const o of [pass, bundle]) {
      wrap(o, 'setPipeline', (a, t) => { t.__m = topo.get(a[0]) ?? 4; });
      const tally = o === pass ? (t, n, i) => add(n, t.__m, i) : (t, n, i) => { (t.__l ||= []).push([n, t.__m, i]); };
      wrap(o, 'draw', (a, t) => tally(t, a[0], a[1] ?? 1)); wrap(o, 'drawIndexed', (a, t) => tally(t, a[0], a[1] ?? 1));
      wrap(o, 'drawIndirect', (a, t) => tally(t, 0, 1)); wrap(o, 'drawIndexedIndirect', (a, t) => tally(t, 0, 1));
    }
    const fin = bundle.finish; bundle.finish = function (...a) { const b = fin.apply(this, a); b.__l = this.__l || []; return b; };
    wrap(pass, 'executeBundles', a => { for (const b of a[0]) for (const d of b.__l || []) add(...d); });
    // WebGPU hands frames over without waiting, so a WebGPU frame is timed when the GPU says it has finished.
    let sub = 0, done = 0, lastDone = 0; P.queued = () => sub - done;
    P.submitted = f => { sub++; const q = P.queue; q.onSubmittedWorkDone().then(() => { done++; const n = performance.now(); if (lastDone) f.dt = Math.max(1, n - lastDone); else f.dt = 0; lastDone = n; f.done = n; }, () => done++); };
    P.resetQueue = () => { lastDone = 0; };
    wrap(GPUQueue.prototype, 'submit', (a, t) => { P.queue = t; });
    // Pictures: read the canvas texture itself, since copying a WebGPU canvas comes out blank on some machines.
    const ctx = window.GPUCanvasContext.prototype, conf = ctx.configure, cur = ctx.getCurrentTexture;
    ctx.configure = function (d) { P.device = d.device; P.format = d.format; return conf.call(this, { ...d, usage: (d.usage ?? GPUTextureUsage.RENDER_ATTACHMENT) | GPUTextureUsage.COPY_SRC }); };
    ctx.getCurrentTexture = function () { return P.tex = cur.call(this); };
    P.read = async w => {
      const t = P.tex, W = t.width, H = t.height, row = Math.ceil(W * 4 / 256) * 256, buf = P.device.createBuffer({ size: row * H, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ }), e = P.device.createCommandEncoder();
      e.copyTextureToBuffer({ texture: t }, { buffer: buf, bytesPerRow: row }, [W, H]); P.device.queue.submit([e.finish()]);
      await buf.mapAsync(GPUMapMode.READ);
      const src = new Uint8Array(buf.getMappedRange()), px = new ImageData(W, H), swap = P.format.startsWith('bgra');
      for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) { const i = y * row + x * 4, o = (y * W + x) * 4; px.data[o] = src[i + (swap ? 2 : 0)]; px.data[o + 1] = src[i + 1]; px.data[o + 2] = src[i + (swap ? 0 : 2)]; px.data[o + 3] = 255; }
      buf.destroy();
      const a = document.createElement('canvas'), b = document.createElement('canvas'); a.width = W; a.height = H; a.getContext('2d').putImageData(px, 0, 0);
      b.width = w; b.height = Math.round(w * H / W); b.getContext('2d').drawImage(a, 0, 0, b.width, b.height); return b;
    };
    const ra = GPU.prototype.requestAdapter;
    GPU.prototype.requestAdapter = async function (...a) { const r = await ra.apply(this, a); if (r?.info) P.adapter = [r.info.vendor, r.info.architecture, r.info.description].filter(Boolean).join(' '); return r; };
  }

  // --- Frames. A frame counts when something was drawn in it. cpu is the time the page's own code took.
  const raf = window.requestAnimationFrame.bind(window), close = () => {
    open = false;
    if (P.draws) {
      const now = stamp, f = { t: now, dt: prevDrawn ? now - prevDrawn : 0, cpu, draws: P.draws, tris: Math.round(P.tris) };
      prevDrawn = now; P.last = f; P.drawn = (P.drawn || 0) + 1;
      if (f.tris > P.maxTris * 1.02) { P.maxTris = f.tris; P.plateau = performance.now(); }
      if (P.queue) P.submitted(f);
      if (P.on) P.frames.push(f);
      if (!P.first) P.first = performance.now();
    }
    P.draws = 0; P.tris = 0; cpu = 0;
  };
  window.requestAnimationFrame = cb => raf(t => {
    if (t !== stamp) { if (open) close(); stamp = t; open = true; }
    const s = performance.now(); try { cb(t); } finally { cpu += performance.now() - s; }
    if (P.want && P.draws && P.api === 'WebGPU' && P.tex) { const w = P.want; P.want = null; P.read(w.w).then(w.ok, w.no); }
    else if (P.want && P.draws && P.canvas?.width) {         // copy the picture while the frame is still in the canvas
      const w = P.want, c = document.createElement('canvas'); c.width = w.w; c.height = Math.round(w.w * P.canvas.height / P.canvas.width);
      try { c.getContext('2d').drawImage(P.canvas, 0, 0, c.width, c.height); P.want = null; w.ok(c); } catch (e) { P.want = null; w.no(e); }
    }
  });
  addEventListener('error', e => P.errors.push(String(e.message).slice(0, 200)));
  addEventListener('unhandledrejection', e => P.errors.push(String(e.reason?.message || e.reason).slice(0, 200)));
  P.queued ||= () => 0;
  P.grab = (w = 640) => new Promise((ok, no) => { P.want = { w, ok, no }; });
  P.start = () => { P.frames = []; prevDrawn = 0; P.resetQueue?.(); P.on = true; }; P.stop = () => { P.on = false; return P.frames.filter(f => f.dt > 0 && (!P.queue || f.done)); };
  P.net = () => { let bytes = 0, n = 0, end = 0; for (const r of performance.getEntriesByType('resource')) { bytes += r.decodedBodySize || 0; n++; end = Math.max(end, r.responseEnd); } return { bytes, n, end }; };
})();
