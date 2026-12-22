// The stage: one live renderer, or two side by side on one clock. A renderer is an iframe, so leaving it frees everything it held.
import { LANES } from './lanes.js';
import { STOPS, LENGTH, LEG, stopTime } from './tour.js';
const $ = id => document.getElementById(id), body = document.body, params = new URLSearchParams(location.search);
const state = { picks: (params.get('r') || 'A').toUpperCase().split('').filter(x => LANES[x]).slice(0, 2), duel: false, t: 0, playing: true, racing: false, slots: [] };
if (!state.picks.length) state.picks = ['A']; state.duel = state.picks.length === 2;

function open(id) {
  const L = LANES[id], el = document.createElement('section'); el.className = 'lane'; el.style.setProperty('--c', L.color); el.dataset.id = id;
  el.innerHTML = `<iframe title="${L.name} drawing the Winter Market" allow="autoplay; xr-spatial-tracking"></iframe>
    <div class="wait"><div class="big">${id}</div><p><b>${L.name}</b> is unpacking the market</p><div class="bar"><i></i></div><p class="why">about 90 MB the first time, then from your cache</p></div>
    <div class="plate"><div class="letter">${id}</div><div><b>${L.name}</b><small>${L.lang} · ${L.kind}</small></div></div>`;
  $('lanes').append(el);
  const f = el.querySelector('iframe'), slot = { id, el, f, get lane() { try { return f.contentWindow?.lane; } catch { return null; } }, get probe() { try { return f.contentWindow?.probe; } catch { return null; } } };
  const api = params.get('api'); f.src = `lane.html?r=${id}${api ? '&api=' + api : ''}`;
  f.addEventListener('load', () => {     // touch the picture and the tour lets go, so each engine's own navigation can be tried
    for (const e of ['pointerdown', 'wheel']) f.contentWindow.addEventListener(e, () => { if (!state.racing) play(false); }, { capture: true, passive: true });
  });
  slot.seen = new Promise(ok => { slot.ok = ok; });
  return slot;
}
function show(picks) {
  const keep = state.slots.filter(s => picks.includes(s.id));
  for (const s of state.slots) if (!keep.includes(s)) { s.f.src = 'about:blank'; s.el.remove(); }
  state.slots = picks.map(id => keep.find(s => s.id === id) || open(id));
  state.slots.forEach(s => { s.el.style.order = picks.indexOf(s.id); });
  state.picks = picks; state.duel = picks.length === 2;
  $('solo').setAttribute('aria-pressed', !state.duel); $('duel').setAttribute('aria-pressed', state.duel);
  for (const b of $('picks').children) b.setAttribute('aria-pressed', picks.includes(b.dataset.id));
  if (!state.racing) { const u = new URL(location.href); u.searchParams.set('r', picks.join('')); history.replaceState(null, '', u); }
}
for (const L of Object.values(LANES)) {
  const b = document.createElement('button'); b.dataset.id = L.id; b.style.setProperty('--c', L.color); b.innerHTML = `<i>${L.id}</i>${L.name}`; b.title = `${L.name}: ${L.lang}, ${L.api}`; b.setAttribute('aria-label', L.name);
  b.onclick = () => { if (!state.duel) return show([L.id]); if (!state.picks.includes(L.id)) show([state.picks[1], L.id]); };
  $('picks').append(b);
}
$('solo').onclick = () => state.duel && show([state.picks[0]]);
$('duel').onclick = () => { if (state.duel) return; const ids = Object.keys(LANES), a = state.picks[0]; show([a, ids[(ids.indexOf(a) + 1) % ids.length]]); };

// --- the tour clock
$('time').max = LENGTH;
STOPS.forEach((s, i) => { const b = document.createElement('button'); b.textContent = s.name; b.style.left = stopTime(i) / LENGTH * 100 + '%'; b.onclick = () => { state.t = stopTime(i); play(false); seek(); }; $('stops').append(b); });
function seek() { for (const s of state.slots) if (s.lane?.state === 'ready') s.lane.seek(state.t); paint(); }
function paint() { $('time').value = state.t; const i = Math.round((state.t - 1.5) / LEG); [...$('stops').children].forEach((b, k) => b.classList.toggle('on', k === Math.max(0, i))); }
function play(on) { state.playing = on; $('play').textContent = on ? '❚❚' : '▶'; $('play').setAttribute('aria-label', on ? 'Pause the tour' : 'Play the tour'); if (!on) for (const s of state.slots) s.lane?.release?.(); }
$('play').onclick = () => play(!state.playing);
$('time').oninput = e => { state.t = +e.target.value; play(false); seek(); };
let last = performance.now();
(function tick(now = performance.now()) {
  const ready = state.slots.every(s => ['ready', 'failed'].includes(s.lane?.state));
  if (state.playing && ready && !state.racing) { state.t = (state.t + Math.min(0.1, (now - last) / 1000)) % (LENGTH + 2); seek(); }
  last = now; requestAnimationFrame(tick);
})();

// --- the live readout, twice a second
const n = v => v >= 1e6 ? (v / 1e6).toFixed(1) + ' M' : v >= 1e3 ? Math.round(v / 1e3) + ' k' : String(v);
setInterval(() => { for (const s of state.slots) {
  const l = s.lane, p = s.probe, small = s.el.querySelector('.plate small'), bar = s.el.querySelector('.bar i');
  if (!l) continue;
  if (l.state === 'failed') { s.el.querySelector('.wait p').textContent = `${LANES[s.id].name} could not start here`; s.el.querySelector('.why').textContent = l.message; bar.style.width = 0; s.ok(false); continue; }
  if (l.state === 'loading') { bar.style.width = Math.min(95, p.net().n / 78 * 95) + '%'; if (l.marks.engine && p.maxTris > 2e5) s.el.classList.add('live'); continue; }
  s.el.classList.add('live'); s.ok(true);
  const drawn = p.drawn || 0, now = performance.now(), fps = s.at ? (drawn - s.d) / (now - s.at) * 1000 : 0; s.at = now; s.d = drawn;
  small.textContent = `${fps.toFixed(fps < 10 ? 1 : 0)} fps · ${p.last.cpu.toFixed(1)} ms of code · ${n(p.last.draws)} draws · ${n(p.last.tris)} triangles · ${p.api}`;
} }, 500);

// --- music: the stage plays it, so no renderer carries it and nothing is measured with it on
let tune; $('music').onclick = () => { tune ||= Object.assign(new Audio('../assets/sonican-nordic-choir-loop-633615.mp3'), { loop: true, volume: .5 }); const on = tune.paused; on ? tune.play() : tune.pause(); $('music').setAttribute('aria-pressed', on); };

// --- the benchmark: each renderer alone on stage, one after another, along the same tour at double speed
$('race').onclick = async () => {
  if (state.racing) { location.reload(); return; }
  state.racing = true; body.classList.add('racing'); play(true); $('play').disabled = $('time').disabled = true; tune?.pause();
  const out = { when: new Date().toISOString(), ua: navigator.userAgent, cores: navigator.hardwareConcurrency, screen: [innerWidth, innerHeight, devicePixelRatio], lanes: {} };
  const ids = params.get('race')?.split('').filter(x => LANES[x]) || Object.keys(LANES);     // ?race=CD runs only those
  for (const [k, id] of ids.entries()) {
    $('race').textContent = `Stop (${k + 1} of ${ids.length})`;
    for (const s of state.slots) { s.f.src = 'about:blank'; s.el.remove(); } state.slots = [];
    await new Promise(r => setTimeout(r, 800)); show([id]);
    const slot = state.slots[0], ok = await Promise.race([slot.seen, new Promise(r => setTimeout(() => r(null), 180000))]);
    if (!ok) { out.lanes[id] = { id, failed: slot.lane?.message || 'not ready after three minutes' }; continue; }
    if (document.hidden) await new Promise(r => document.addEventListener('visibilitychange', r, { once: true }));
    let hid = false; const h = () => { hid = true; }; document.addEventListener('visibilitychange', h);
    try { out.lanes[id] = await slot.lane.bench.tour(slot.lane, { onStep: t => { state.t = t; paint(); } }); if (hid) out.lanes[id].note = 'the tab was hidden during part of this run'; }
    catch (e) { out.lanes[id] = { id, failed: String(e.message || e) }; }
    document.removeEventListener('visibilitychange', h);
  }
  localStorage.setItem('benchmarket', JSON.stringify(out)); location.href = 'scoreboard.html#yours';
};
document.addEventListener('keydown', e => { if (e.target.tagName === 'INPUT') return; const L = LANES[e.key.toUpperCase()]; if (L && !e.ctrlKey && !e.metaKey && !e.altKey) [...$('picks').children].find(b => b.dataset.id === L.id).click(); else if (e.key === ' ' && e.target.tagName !== 'BUTTON') { play(!state.playing); e.preventDefault(); } });
show(state.picks);
