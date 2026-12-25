// x3d-webgpu-canvas.js — runs an X3DBrowser live in a <canvas> with the WebGPU renderer
// (x3d-webgpu.js): ticks the runtime from the frame clock, syncs the render feed, draws into the
// canvas, and turns pointer, wheel, touch and keyboard input into runtime navigation and sensors.
import { MODIFIERS, NAV_KEYS } from './x3d.js';
import { X3DWebGPUView, requestDevice } from './x3d-webgpu.js';

const ACTION_KEYS = { F1: 1, F2: 2, F3: 3, F4: 4, F5: 5, F6: 6, F7: 7, F8: 8, F9: 9, F10: 10, F11: 11, F12: 12,
  Home: 13, End: 14, PageUp: 15, PageDown: 16, ArrowUp: 17, ArrowDown: 18, ArrowLeft: 19, ArrowRight: 20 };
const VIEWPOINT_KEYS = { Home: 'first', End: 'last', PageDown: 'next', PageUp: 'previous' };
const NAV_KEY_OF = { ArrowUp: NAV_KEYS.FORWARD, KeyW: NAV_KEYS.FORWARD, ArrowDown: NAV_KEYS.BACK, KeyS: NAV_KEYS.BACK,
  ArrowLeft: NAV_KEYS.LEFT, KeyA: NAV_KEYS.LEFT, ArrowRight: NAV_KEYS.RIGHT, KeyD: NAV_KEYS.RIGHT };

// Inverse of a rigid column-major view matrix: eye position and eye-to-world rotation (row-major).
function invRigid(m) {
  const r = [m[0], m[1], m[2], m[4], m[5], m[6], m[8], m[9], m[10]];   // rows of the inverse rotation
  const t = [m[12], m[13], m[14]];
  return { rot: r, eye: [-(r[0] * t[0] + r[1] * t[1] + r[2] * t[2]), -(r[3] * t[0] + r[4] * t[1] + r[5] * t[2]), -(r[6] * t[0] + r[7] * t[1] + r[8] * t[2])] };
}
const rotate = (r, v) => [r[0] * v[0] + r[1] * v[1] + r[2] * v[2], r[3] * v[0] + r[4] * v[1] + r[5] * v[2], r[6] * v[0] + r[7] * v[1] + r[8] * v[2]];

/**
 * Starts a WebGPUCanvas on a new device. WebGPU is the only renderer: when it is missing or fails
 * to start this throws, and when the device is lost later the canvas stops and `onLost` gets the
 * reason. Both messages begin "WebGPU required." and say what went wrong.
 */
export async function startWebGPUCanvas(canvas, browser, { onLost, ...options } = {}) {
  let device, view;
  try {
    device = await requestDevice();
    view = new WebGPUCanvas(canvas, device, browser, options);
  } catch (e) {
    device?.destroy();
    throw new Error(`WebGPU required. This page draws only with WebGPU, and ${String(e.message || e).replace(/\.$/, '')}.`);
  }
  device.lost.then(info => {
    if (view.disposed || info.reason === 'destroyed') return;
    view.dispose();
    onLost?.(`WebGPU required. The GPU device was lost (${info.message || 'no reason given'}). Reload the page to draw again.`);
  });
  return view;
}

export class WebGPUCanvas {
  constructor(canvas, device, browser, { glyphAtlas, onFrame } = {}) {
    Object.assign(this, { canvas, device, browser, glyphAtlas, onFrame });
    this.format = navigator.gpu.getPreferredCanvasFormat();
    this.ctx = canvas.getContext('webgpu');
    this.ctx.configure({ device, format: this.format, alphaMode: 'opaque' });
    this.view = null; this.depth = null; this.size = [0, 0]; this.frames = 0; this.fps = 0;
    this._bindInput();
    // X3D time is seconds since 1970, so a clock whose one cycle ended long ago stays still.
    browser.startTime = () => Date.now() / 1000;
    browser.browserOptions = { ...browser.browserOptions, Antialiased: 'TRUE', TextureQuality: 'Medium' };
    browser.addEventListener('load', () => this._onLoad());
    browser.addEventListener('unload', () => this._drop());
    this._raf = requestAnimationFrame(() => this._frame());
  }
  /** Stops drawing and ignores later loads. */
  dispose() { this.disposed = true; cancelAnimationFrame(this._raf); this._drop(); this.depth?.destroy(); this.msaa?.destroy(); }
  _drop() { this.view?.destroy(); this.view = null; }
  _onLoad() {
    if (this.disposed) return;
    this._drop();
    this._readOptions();
    this._t0 = this.browser.time - performance.now() / 1000; this._sized = false;
    this._resize();
    this._tick();
    this.view = new X3DWebGPUView(this.device, this.browser, this.format, { fitCamera: false, glyphAtlas: this.glyphAtlas, samples: this.samples });
    this.view.sync(true);
    // Hold the first frame until the world's shaders have compiled and its images have decoded (their GPU readback waits on the queue).
    const view = this.view;
    this.waiting = true;
    this.ready = Promise.all([view.programsReady(), view.texturesReady()]).finally(() => { if (this.view === view) this.waiting = false; });
  }
  // Antialiased as the world has it now. The view follows TextureQuality itself.
  _readOptions() {
    const samples = this.browser.browserOption('Antialiased') === 'FALSE' ? 1 : 4;
    if (samples === this.samples) return;
    this.samples = samples; this._sized = false;
    if (this.view) this.view.samples = samples;
  }
  _resize() {
    const dpr = Math.min(2, devicePixelRatio || 1), cw = Math.max(1, this.canvas.clientWidth), ch = Math.max(1, this.canvas.clientHeight);
    const w = Math.round(cw * dpr), h = Math.round(ch * dpr);
    if (w === this.size[0] && h === this.size[1] && this._sized) return;
    this.size = [w, h]; this._sized = true;
    this.canvas.width = w; this.canvas.height = h;
    this.depth?.destroy(); this.msaa?.destroy();
    // 4x MSAA: draw into a multisampled colour target that resolves into the canvas. With one
    // sample a frame goes to the canvas itself.
    const { samples } = this;
    this.depth = this.device.createTexture({ size: [w, h], format: 'depth32float', sampleCount: samples, usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING });
    this.msaa = samples === 1 ? null : this.device.createTexture({ size: [w, h], format: this.format, sampleCount: samples, usage: GPUTextureUsage.RENDER_ATTACHMENT });
    if (this.browser.session) this.browser.setSurface(cw, ch);   // Layout PIXEL units are CSS pixels
  }
  _tick() {
    const br = this.browser;
    br.tick(Math.max(this._t0 + performance.now() / 1000, br.time));
  }
  _frame() {
    if (this.disposed) return;
    this._raf = requestAnimationFrame(() => this._frame());
    const br = this.browser;
    if (!br.session || !this.view || this.paused || this.waiting) return;
    // At most two frames queued on the GPU: a browser whose GPU falls behind the
    // animation frames would otherwise pile up staged uploads (skinned meshes
    // write their vertices every frame) until the device runs out of memory.
    if (this._inFlight >= 2) return;
    this._resize();
    if (this._wheel) { br.zoom(this._wheel); this._wheel = 0; }
    this._tick();
    this._readOptions(); this._resize();
    this.view.sync(false);
    const enc = this.device.createCommandEncoder();
    const canvas = this.ctx.getCurrentTexture().createView();
    this.view.render(enc, this.msaa?.createView() ?? canvas, this.depth.createView(), this.size[0], this.size[1], this.msaa ? canvas : undefined);
    this.device.queue.submit([enc.finish()]);
    this._inFlight = (this._inFlight || 0) + 1;
    Promise.resolve(this.device.queue.onSubmittedWorkDone()).finally(() => { this._inFlight--; });
    const now = performance.now();
    this.frames++; this.drawn = (this.drawn || 0) + 1;
    if (!this._fpsAt) this._fpsAt = now;
    if (now - this._fpsAt >= 1000) { this.fps = Math.round(this.frames * 1000 / (now - this._fpsAt)); this.frames = 0; this._fpsAt = now; }
    this.onFrame?.(this);
  }
  // The pick ray through a point (x, y in [0, 1] from the top left) of a viewport, from camera `c`,
  // and the distance along it to the far plane.
  _ray(c, x, y, aspect) {
    const { rot, eye } = invRigid(c.view), far = c.far_limited ? c.far_plane : Infinity;
    const nx = x * 2 - 1, ny = 1 - y * 2;
    if (c.ortho) {
      let [l, b, r, t] = c.ortho_extent;
      const cx = (l + r) / 2, cy = (b + t) / 2; let hw = (r - l) / 2, hh = (t - b) / 2;
      if (aspect > hw / hh) hw = hh * aspect; else hh = hw / aspect;
      const o = rotate(rot, [cx + nx * hw, cy + ny * hh, 0]);
      return { origin: [eye[0] + o[0], eye[1] + o[1], eye[2] + o[2]], direction: rotate(rot, [0, 0, -1]), far };
    }
    const tan = Math.tan((c.field_of_view > 0 ? c.field_of_view : Math.PI / 4) / 2);   // fieldOfView spans the smaller side
    const tx = aspect >= 1 ? tan * aspect : tan, ty = aspect >= 1 ? tan : tan / aspect;
    const d = rotate(rot, [nx * tx, ny * ty, -1]), n = Math.hypot(...d);
    return { origin: eye, direction: d.map(v => v / n), far: far * n };
  }
  _bindInput() {
    const cv = this.canvas, br = this.browser;
    cv.style.touchAction = 'none'; if (!cv.hasAttribute('tabindex')) cv.tabIndex = 0;
    this._pointers = new Map(); this._mods = 0; this._wheel = 0;
    const norm = ev => { const r = cv.getBoundingClientRect(); return [(ev.clientX - r.left) / r.width, (ev.clientY - r.top) / r.height]; };
    const send = (x, y, button, present = true) => {
      const aspect = cv.clientWidth / Math.max(1, cv.clientHeight), layers = this.view?.layers || [];
      const whole = l => l.viewport.join() === '0,1,0,1';
      let own = null;   // where the pointer is in the navigation layer's viewport
      if (layers.length > 1 || layers.some(l => !whole(l))) {
        // Each layer has its own camera and viewport, so one pointer is a different ray in each.
        const rays = [];
        for (const l of layers) {
          const [left, right, bottom, top] = l.viewport, w = right - left, h = top - bottom;
          if (!(w > 0 && h > 0)) continue;
          const u = (x - left) / w, v = (y - (1 - top)) / h, r = this._ray(l.camera, u, v, aspect * w / h);
          const inside = u >= 0 && u < 1 && v >= 0 && v < 1;
          rays.push({ layer: l.ordinal, origin: r.origin, direction: r.direction, distance: inside && l.pickable ? r.far : 0 });
          if (l.active) own = { x: u, y: 1 - v, origin: r.origin, direction: r.direction };
        }
        br.setLayerRays(rays);
      }
      own ??= { x, y: 1 - y, ...this._ray(br.camera(), x, y, aspect) };
      br.setPointer({ x: own.x, y: own.y, origin: own.origin, direction: own.direction, button, present, modifiers: this._mods });
    };
    const modsOf = ev => (ev.shiftKey ? MODIFIERS.SHIFT : 0) | (ev.ctrlKey || ev.metaKey ? MODIFIERS.CTRL : 0) | (ev.altKey ? MODIFIERS.ALT : 0);
    const gesture = () => {
      const ps = [...this._pointers.values()];
      return { cx: (ps[0].x + ps[1].x) / 2, cy: (ps[0].y + ps[1].y) / 2, d: Math.hypot(ps[0].x - ps[1].x, (ps[0].y - ps[1].y) * cv.clientHeight / cv.clientWidth) };
    };
    cv.addEventListener('pointerdown', ev => {
      if (!br.session) return;
      cv.focus({ preventScroll: true }); cv.setPointerCapture(ev.pointerId);
      const [x, y] = norm(ev); this._mods = modsOf(ev);
      this._pointers.set(ev.pointerId, { x, y, button: ev.button });
      if (this._pointers.size === 2) { send(x, y, false); this._g = gesture(); return; }
      if (this._pointers.size > 2) return;
      if (ev.button === 0) send(x, y, true);
    });
    cv.addEventListener('pointermove', ev => {
      if (!br.session) return;
      const [x, y] = norm(ev); this._mods = modsOf(ev);
      const p = this._pointers.get(ev.pointerId);
      if (p) {
        const dx = x - p.x, dy = y - p.y; p.x = x; p.y = y;
        if (this._pointers.size === 2) {
          const g = gesture();
          if (this._g && this._g.d > 0 && g.d > 0) br.zoom(Math.log(g.d / this._g.d) * 2);
          if (this._g) br.pan(g.cx - this._g.cx, -(g.cy - this._g.cy));
          this._g = g; return;
        }
        if (p.button === 1 || p.button === 2) { br.pan(dx, -dy); return; }
      }
      if (this._pointers.size < 2) send(x, y, !!p && p.button === 0);
      if (!p) { const t = br.pointerTarget(); cv.style.cursor = t.sensor || t.anchor ? 'pointer' : ''; cv.title = t.description; }
      else if (ev.pointerType === 'mouse' && cv.style.cursor !== 'pointer') cv.style.cursor = 'grabbing';
    });
    const up = ev => {
      if (!this._pointers.has(ev.pointerId)) return;
      const p = this._pointers.get(ev.pointerId); this._pointers.delete(ev.pointerId);
      const [x, y] = norm(ev);
      if (this._pointers.size === 1) { const [q] = this._pointers.values(); this._g = null; send(q.x, q.y, false); return; }
      if (cv.style.cursor === 'grabbing') cv.style.cursor = '';
      // A cancelled touch leaves the view, so the release is not a click on what it was over.
      if (this._pointers.size === 0 && p.button === 0 && br.session) send(x, y, false, ev.type !== 'pointercancel');
    };
    cv.addEventListener('pointerup', up); cv.addEventListener('pointercancel', up);
    cv.addEventListener('pointerleave', ev => { if (!this._pointers.size && br.session) { const [x, y] = norm(ev); send(x, y, false, false); } });
    cv.addEventListener('contextmenu', ev => ev.preventDefault());
    cv.addEventListener('wheel', ev => {
      if (!br.session) return; ev.preventDefault();
      const px = ev.deltaMode === 1 ? ev.deltaY * 16 : ev.deltaMode === 2 ? ev.deltaY * 400 : ev.deltaY;
      this._wheel -= px * (ev.ctrlKey ? 0.01 : 0.0015);
    }, { passive: false });
    cv.addEventListener('dblclick', () => {
      const t = br.session && br.pointerTarget();
      if (t && !t.sensor && !t.anchor) br.viewObject(); // two clicks on a sensor are for the world
    });
    // Held keys by code, each with what releases it: the character a key-up reports can differ from
    // its key-down's (Shift changed in between), and a canvas that loses focus gets no key-up at all.
    const held = new Map();
    const release = code => { const up = held.get(code); held.delete(code); if (br.session) up?.(); };
    br.addEventListener('unload', () => held.clear());
    cv.addEventListener('keydown', ev => {
      if (!br.session) return;
      this._mods = modsOf(ev);
      const which = { Shift: 1, Control: 2, Alt: 3 }[ev.key], action = ACTION_KEYS[ev.key];
      const nav = ev.ctrlKey || ev.metaKey || ev.altKey ? undefined : NAV_KEY_OF[ev.code];
      const repeat = held.has(ev.code), ups = [];
      const press = fn => { fn(true); ups.push(fn); };
      if (which) press(down => br.modifierKey(which, down));
      if (nav) press(down => br.navKey(nav, down));
      if (action) press(down => br.actionKey(action, down));
      else if (ev.key.length === 1) press(down => br.keyCharacter(ev.key, down));
      else if (ev.key === 'Enter') br.stringKey('terminate');
      else if (ev.key === 'Backspace') br.stringKey('delete');
      if (!repeat) held.set(ev.code, () => ups.forEach(fn => fn(false)));
      if (nav) ev.preventDefault();
      // Ctrl, Alt and Command combinations belong to the page and the browser.
      if (ev.ctrlKey || ev.metaKey || ev.altKey) return;
      const step = VIEWPOINT_KEYS[ev.key];   // §G.2 of ISO/IEC 19775-1
      if (!step) return;
      if (br.viewpoints().length) br.changeViewpoint(step);
      else if (step === 'first') br.resetView();
      else if (step === 'last') br.viewAll();
      ev.preventDefault();
    });
    const releaseAll = () => { for (const code of [...held.keys()]) release(code); };
    // macOS sends no key-up for a key let go while Command is down.
    cv.addEventListener('keyup', ev => { this._mods = modsOf(ev); if (ev.key === 'Meta') releaseAll(); else release(ev.code); });
    cv.addEventListener('blur', () => { this._mods = 0; releaseAll(); });
  }
}
