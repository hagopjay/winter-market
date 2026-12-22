// The six lanes. Each adapter loads the same scene text and moves the same camera; everything else is the engine's own.
import { rotate, axisAngle } from './tour.js';

export const LANES = {
  A: { id: 'A', name: 'X_ITE', by: 'Holger Seelig', version: '16.9.3', api: 'WebGL 2', lang: 'JavaScript', color: '#338ced', kind: 'X3D browser' },
  B: { id: 'B', name: 'X3DOM', by: 'Fraunhofer IGD and community', version: '1.8.3', api: 'WebGL', lang: 'JavaScript', color: '#e76624', kind: 'X3D in the page' },
  C: { id: 'C', name: 'three.js', by: 'x3d.threejs', version: 'three.js r187', api: 'WebGL 2', lang: 'JavaScript', color: '#00a888', kind: 'X3D bridge' },
  D: { id: 'D', name: 'Babylon.js', by: 'x3d.babylonjs', version: 'Babylon.js 9.32.0', api: 'WebGPU or WebGL 2', lang: 'JavaScript', color: '#d28e05', kind: 'X3D bridge' },
  E: { id: 'E', name: 'xgpu', by: 'x3d.wgpu', version: 'as in v1', api: 'WebGPU or WebGL 2', lang: 'Rust to WebAssembly', color: '#e24d8b', kind: 'X3D renderer' },
  F: { id: 'F', name: 'x3d-cpp', by: 'Ben Sandbrook', version: 'commit 785e3b2', api: 'WebGPU only', lang: 'C++ to WebAssembly', color: '#0aac23', kind: 'X3D runtime' },
};
const script = src => new Promise((ok, no) => { const s = document.createElement('script'); s.src = src; s.onload = ok; s.onerror = () => no(new Error('could not load ' + src)); document.head.append(s); });
const css = href => { const l = document.createElement('link'); l.rel = 'stylesheet'; l.href = href; document.head.append(l); };
const canvasIn = host => { const c = document.createElement('canvas'); c.style.cssText = 'width:100%;height:100%;display:block'; host.append(c); return c; };

// The market as v1 publishes it, with one camera added in front, sound taken out (the stage plays the music) and full asset urls.
export async function sceneText() {
  const base = new URL('../', import.meta.url).href, xml = await (await fetch(base + 'scene.x3d')).text();
  return { base, xml: xml.replace(/<Sound\b[\s\S]*?<\/Sound>/g, '').replace(/<ROUTE[^>]*(Sound_|Clip_)[^>]*\/>/g, '')
    .replace(/"\.\/assets\//g, `"${base}assets/`)
    .replace(/<NavigationInfo type='[^']*'/, `<NavigationInfo type='"FLY" "ANY"' transitionType='"TELEPORT"'`)
    .replace(/<Viewpoint /, '<Viewpoint DEF="BenchCam" description="tour" position="5.57713 3.97155 47.4366" orientation="1 0 0 0.177546"/><Viewpoint ') };
}

const bridge = tag => async (host, { xml }, api) => {
  await import(tag === 'x3d-three' ? '../x3d-three.js' : '../x3d-babylon.js');
  const el = document.createElement(tag);
  for (const a of ['shadows', 'keep-running', 'trusted']) el.setAttribute(a, '');
  if (api) el.setAttribute('backend', api); el.setAttribute('tone', 'none'); el.style.cssText = 'position:absolute;inset:0;width:100%;height:100%;border-radius:0';
  host.append(el);
  await new Promise((ok, no) => { el.addEventListener('load', ok); el.addEventListener('error', e => no(new Error(e.detail.message))); el.loadXml(xml, 'market').catch(no); });
  return { pose(p, q) { const b = el.runtime.body; b.tr = null; b.pose = { ...b.pose, pos: p, q, center: p }; b.applyCamera(); }, native: el };
};

export const ADAPTERS = {
  async A(host, { xml }) {
    await script('vendor/x_ite/x_ite.min.js');
    await new Promise((ok, no) => window.X3D(ok, no));
    const X3D = window.X3D, el = document.createElement('x3d-canvas');
    el.style.cssText = 'width:100%;height:100%;border:0'; el.setAttribute('splashScreen', 'false'); el.setAttribute('notifications', 'false'); el.setAttribute('contextMenu', 'false');
    host.append(el);
    const br = X3D.getBrowser(el); br.setBrowserOption('SplashScreen', false);
    const sc = await br.createX3DFromString(xml); await br.replaceWorld(sc);
    const cam = sc.getNamedNode('BenchCam'); cam.set_bind = true;
    const vp = cam.getValue();                      // drop the walk offset X_ITE keeps beside the Viewpoint's own pose
    return { native: br, pose(p, q) { vp.resetUserOffsets?.(); cam.position = new X3D.SFVec3f(...p); cam.orientation = new X3D.SFRotation(...axisAngle(q)); } };
  },

  async B(host, { xml }) {
    css('vendor/x3dom/x3dom.css'); await script('vendor/x3dom/x3dom.js');
    // X3DOM reads a whole file through an Inline, and wants to be told when an Inline holds a glTF file.
    // Its fog paints over everything above eye height in this scene, so the fog node is left out and that is scored.
    const text = xml.replace(/<Fog [^>]*\/>/, '').replace(/(<Inline [^>]*\.glb[^>]*?)(\/?>)/g, '$1 contentType="model/gltf-binary"$2');
    const url = URL.createObjectURL(new Blob([text], { type: 'model/x3d+xml' }));
    host.innerHTML = `<x3d width="100%" height="100%" showStat="false" showLog="false" style="width:100%;height:100%;border:0"><scene><inline nameSpaceName="m" mapDEFToID="true" contentType="model/x3d+xml" url='"${url}"'></inline></scene></x3d>`;
    window.x3dom.reload();
    const el = host.querySelector('x3d');
    let cam; for (let i = 0; i < 600 && !(cam = host.querySelector('[DEF="BenchCam"],#m__BenchCam')); i++) await new Promise(r => setTimeout(r, 100));
    if (!cam) throw new Error('X3DOM did not read the scene');
    cam.setAttribute('set_bind', 'true');
    return { native: el, pose(p, q) { cam.setAttribute('position', p.join(' ')); cam.setAttribute('orientation', axisAngle(q).join(' ')); el.runtime.triggerRedraw?.(); } };
  },

  C: bridge('x3d-three'),
  D: bridge('x3d-babylon'),

  async E(host, { xml, base }, api) {
    const m = await import('../pkg/x3d_web.js'); await m.default();
    let v, c, why = [];
    for (const be of api ? [api] : ['webgpu', 'gl']) { host.textContent = ''; c = canvasIn(host); size(); try { v = await m.Viewer.create(c, be); break; } catch (e) { why.push(`${be}: ${e}`); } }
    if (!v) throw new Error(why.join('; '));
    function size() { const d = Math.min(devicePixelRatio || 1, 2); c.width = Math.max(1, Math.round(c.clientWidth * d)); c.height = Math.max(1, Math.round(c.clientHeight * d)); }
    addEventListener('resize', () => { size(); v.resize(c.width, c.height); });
    v.set_option('shadows', 1); v.set_option('tone_map', 0); v.set_option('bloom', 0);
    const text = xml.replaceAll(`"${base}assets/`, '"./assets/'), urls = [...new Set([...text.matchAll(/"([^"]+\.glb)"/g)].map(x => x[1]))];
    await Promise.all(urls.map(async u => v.provide_file(u, new Uint8Array(await (await fetch(new URL(u, base))).arrayBuffer()))));
    v.load_scene(text);
    let last = null; const t0 = performance.now();
    const loop = now => {
      requestAnimationFrame(loop);
      if (last) v.set_camera(...last);
      if (probe.queued() < 3) v.frame((now - t0) / 1000);      // do not let frames pile up behind a slow GPU
    };
    requestAnimationFrame(loop); probe.adapter ||= v.adapter();
    let drag = null;                                   // this canvas has no navigation of its own: give it orbit and zoom
    c.addEventListener('pointerdown', e => { drag = [e.clientX, e.clientY]; c.setPointerCapture(e.pointerId); });
    c.addEventListener('pointermove', e => { if (drag) { v.orbit(e.clientX - drag[0], e.clientY - drag[1]); drag = [e.clientX, e.clientY]; } });
    c.addEventListener('pointerup', () => { drag = null; });
    c.addEventListener('wheel', e => { e.preventDefault(); v.zoom(-Math.sign(e.deltaY)); }, { passive: false });
    return { native: v, losses: v.losses(), release() { last = null; }, pose(p, q) {
      const f = rotate(q, [0, 0, -1]), d = 10;     // this camera orbits a target: put the target ten metres ahead
      last = [p[0] + f[0] * d, p[1] + f[1] * d, p[2] + f[2] * d, d, Math.atan2(-f[0], -f[2]), Math.asin(Math.max(-1, Math.min(1, -f[1])))];
    } };
  },

  async F(host, { xml, base }) {
    const [{ loadRuntime }, { canvasFont }, { startWebGPUCanvas }] = await Promise.all([import('./vendor/x3dcpp/x3d.js'), import('./vendor/x3dcpp/x3d-canvas-font.js'), import('./vendor/x3dcpp/x3d-webgpu-canvas.js')]);
    const [rt, glyphs] = await Promise.all([loadRuntime(), canvasFont('system-ui', 500)]), br = rt.createBrowser();
    br.glyphs = glyphs.metrics;
    const view = await startWebGPUCanvas(canvasIn(host), br, { glyphAtlas: glyphs.atlas, onLost: w => probe.errors.push(w) });
    br.addEventListener('error', e => probe.errors.push(String(e.detail?.error?.message)));
    await br.loadString(xml, base);
    const cam = br.node('BenchCam');
    return { native: br, view, pose(p, q) { cam.set('position', p); cam.set('orientation', axisAngle(q)); } };
  },
};
