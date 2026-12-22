// The scoreboard. Numbers come from results/reference.json, or from the visitor's own run kept in this browser.
import { LANES } from './lanes.js';
import { STOPS } from './tour.js';
const $ = id => document.getElementById(id), IDS = Object.keys(LANES);
const ref = await (await fetch('results/reference.json')).json();
let mine = null; try { mine = JSON.parse(localStorage.getItem('benchmarket')); } catch { /* private window: no stored run */ }
let own = !!mine && location.hash === '#yours';
const run = () => own ? mine : ref, lane = id => run().lanes[id], good = id => lane(id) && !lane(id).failed;
const badge = id => `<span class="letter" style="--c:${LANES[id].color}">${id}</span>`, who = id => `<span class="who">${badge(id)}${LANES[id].name}</span>`;
const fmt = (v, d = 1) => v == null ? '–' : v >= 1e6 ? (v / 1e6).toFixed(1) + ' M' : v >= 1e4 ? Math.round(v / 1e3) + ' k' : v >= 100 ? String(Math.round(v)) : String(+v.toFixed(d));

// --- two pictures
const look = { stop: 1, l: 'A', r: 'F' };
function chips(host, items, on, pick) { host.replaceChildren(...items.map(([id, name, title]) => { const b = document.createElement('button'); b.textContent = name; if (title) b.setAttribute('aria-label', title); b.setAttribute('aria-pressed', id === on()); b.onclick = () => { pick(id); }; return b; })); }
function paintLook() {
  chips($('places'), STOPS.map((s, i) => [i, s.name]), () => look.stop, i => { look.stop = i; paintLook(); });
  for (const [host, k] of [['pickL', 'l'], ['pickR', 'r']]) chips($(host), IDS.map(i => [i, i, `${LANES[i].name} on the ${k === 'l' ? 'left' : 'right'}`]), () => look[k], id => { const o = k === 'l' ? 'r' : 'l'; if (look[o] === id) look[o] = look[k]; look[k] = id; paintLook(); });
  for (const [img, k, tag] of [['left', 'l', '.l'], ['right', 'r', '.r']]) { $(img).src = `results/${look[k]}-${look.stop}.jpg`; $(img).alt = `${LANES[look[k]].name} at ${STOPS[look.stop].name}`; document.querySelector('.tag' + tag).textContent = LANES[look[k]].name; }
  $('agree').textContent = `Across all eight places these two differ by ${ref.difference[look.l][look.r].toFixed(1)}% in brightness and colour on average.`;
  $('golive').href = `./?r=${look.l}${look.r}`;
}
document.querySelector('#wipe input').oninput = e => $('wipe').style.setProperty('--x', e.target.value + '%');

// --- one measurement at a time
const M = {
  ms: { name: 'Frame time', unit: 'ms', help: 'Milliseconds between finished frames, the middle value along the tour. Lower is smoother: 16.7 ms is 60 frames a second.', get: l => l.all.ms, extra: l => l.all.ms ? `${fmt(1000 / l.all.ms)} fps, slowest 5% over ${fmt(l.all.p95)} ms` : '' },
  cpu: { name: 'Code per frame', unit: 'ms', help: 'Time the engine\'s own code runs for each frame before the graphics chip takes over. Low numbers leave room for your app.', get: l => l.all.cpu },
  full: { name: 'Time to full scene', unit: 's', help: 'From the start of loading the engine until the whole village is drawn and nothing more is arriving.', get: l => l.load.full && l.load.full / 1000 },
  gz: { name: 'Engine download', unit: 'MB', help: 'The renderer itself, compressed. The market\'s models are the same for everyone and are not counted.', get: (l, id) => ref.engine[id].gzip / 1e6, extra: (l, id) => `${fmt(ref.engine[id].raw / 1e6)} MB unpacked`, d: 2 },
  draws: { name: 'Draw calls', unit: '', help: 'Separate orders sent to the graphics chip for each frame. Fewer means better batching.', get: l => l.all.draws },
  tris: { name: 'Triangles', unit: '', help: 'Triangles submitted per frame, shadow passes included. More can mean finer shadows, or less culling of what is out of sight.', get: l => l.all.tris },
  buf: { name: 'Geometry uploaded', unit: 'MB', help: 'Bytes sent into graphics buffers over the whole visit, animation updates included.', get: l => l.bufferMB },
  prog: { name: 'Shader programs', unit: '', help: 'Distinct programs compiled. Each one costs time at the start, and can cause a hitch when it appears late.', get: l => l.programs },
};
let tab = 'ms';
function paintBars() {
  chips($('tabs'), Object.entries(M).map(([k, m]) => [k, m.name]), () => tab, k => { tab = k; paintBars(); });
  const m = M[tab], rows = IDS.map(id => [id, good(id) ? m.get(lane(id), id) : null]), top = Math.max(...rows.map(r => r[1] || 0));
  $('mname').textContent = m.name; $('mhelp').textContent = m.help; $('means').textContent = own && !['gz'].includes(tab) ? 'These bars are from your own run.' : ref.means[tab] || '';
  $('bars').innerHTML = rows.sort((a, b) => (a[1] ?? 1e99) - (b[1] ?? 1e99)).map(([id, v]) => `<div class="row" data-id="${id}">${who(id)}<div class="track" style="--c:${LANES[id].color}">${v == null ? `<em>${good(id) ? 'not measured' : 'did not finish'}</em>` : `<i style="width:${Math.max(.4, v / top * 74)}%"></i><span>${fmt(v, m.d ?? 1)} ${m.unit}</span>`}</div></div>`).join('');
  for (const r of $('bars').children) { const id = r.dataset.id;
    const text = good(id) ? [m.extra?.(lane(id), id), lane(id).api, lane(id).note].filter(Boolean).join(' · ') : lane(id)?.failed || 'not run';
    r.tabIndex = 0; r.onpointermove = e => tip(text, e.clientX, e.clientY); r.onfocus = () => { const b = r.getBoundingClientRect(); tip(text, b.left + 150, b.top); }; r.onpointerleave = r.onblur = () => $('tip').classList.remove('on'); }
}
function tip(text, x, y) { const t = $('tip'); t.textContent = text; t.style.left = Math.min(x + 14, innerWidth - 270) + 'px'; t.style.top = y + 16 + 'px'; t.classList.add('on'); }

// --- what each one drew
function paintFeatures() {
  const word = { 1: ['yes', 'Yes'], 0.5: ['part', 'Partly'], 0: ['no', 'No'] };
  $('feat').innerHTML = `<thead><tr><th></th>${IDS.map(i => `<th title="${LANES[i].name}">${badge(i)}</th>`).join('')}</tr></thead><tbody>${ref.features.map(f => `<tr><th>${f.name}</th>${f.got.map(g => `<td class="${word[g][0]}">${word[g][1]}</td>`).join('')}</tr>`).join('')}</tbody>`;
  $('notes').innerHTML = IDS.map(i => `<li><b>${LANES[i].name}.</b> ${ref.notes[i]}</li>`).join('');
}

// --- the scoreboard. Speed and similar categories: the best gets 10, twice as slow gets 5, ten times as slow gets 1.
const CATS = {
  picture: { name: 'Picture', get: id => ref.features.reduce((s, f) => s + f.got[IDS.indexOf(id)], 0) / ref.features.length * 10 },
  speed: { name: 'Speed', low: id => good(id) ? lane(id).all.ms : null },
  start: { name: 'Start', low: id => good(id) ? lane(id).load.full : null },
  light: { name: 'Size', low: id => ref.engine[id].gzip },
  lean: { name: 'Leanness', low: id => good(id) ? lane(id).all.draws : null },
  reach: { name: 'Reach', get: id => ref.reach[id] },
};
const weight = Object.fromEntries(Object.keys(CATS).map(k => [k, 5]));
function score(k, id) { const c = CATS[k]; if (c.get) return c.get(id); const v = c.low(id); return v ? 10 * Math.min(...IDS.map(c.low).filter(Boolean)) / v : good(id) ? null : 0; }
function paintRank() {
  const w = Object.values(weight);         // a category that was not measured is left out of that engine's average
  const list = IDS.map(id => { const s = Object.keys(CATS).map(k => score(k, id)), sum = s.reduce((a, v, i) => a + (v == null ? 0 : w[i]), 0) || 1; return { id, s, all: s.reduce((a, v, i) => a + (v ?? 0) * w[i], 0) / sum }; }).sort((a, b) => b.all - a.all);
  $('rank').innerHTML = list.map((r, i) => `<li><span class="n">${i + 1}</span>${who(r.id)}<div class="mini" style="--c:${LANES[r.id].color}">${Object.values(CATS).map((c, k) => `<div>${c.name} ${r.s[k]?.toFixed(1) ?? '–'}<u><b style="width:${(r.s[k] ?? 0) * 10}%"></b></u></div>`).join('')}</div><span class="s">${r.all.toFixed(1)}</span></li>`).join('');
}
for (const [k, c] of Object.entries(CATS)) { const l = document.createElement('label'); l.textContent = c.name; const i = Object.assign(document.createElement('input'), { type: 'range', min: 0, max: 10, value: 5 }); i.oninput = () => { weight[k] = +i.value; paintRank(); }; l.append(i); $('weights').append(l); }

function paintAll() {
  const rows = [['Graphics API', l => l.api], ['Drawn at', l => l.size?.join(' × ')], ['Frame time, middle (ms)', l => fmt(l.all.ms)], ['Frame time, slowest 5% (ms)', l => fmt(l.all.p95)], ['Code per frame (ms)', l => fmt(l.all.cpu)], ['Engine ready (s)', l => fmt(l.load.engine && l.load.engine / 1000)], ['Full scene (s)', l => fmt(l.load.full && l.load.full / 1000)],
    ['Engine, compressed (MB)', (l, i) => fmt(ref.engine[i].gzip / 1e6, 2)], ['Everything unpacked (MB)', l => fmt(l.mb)], ['Files fetched', l => l.files], ['Draw calls', l => fmt(l.all.draws)], ['Triangles', l => fmt(l.all.tris)], ['Shader programs', l => l.programs], ['Textures', l => l.textures], ['Buffer uploads (MB)', l => fmt(l.bufferMB)], ['Script memory (MB)', l => l.heapMB ?? '–'], ['Frames timed', l => l.all.frames], ...STOPS.map((s, k) => [`${s.name} (ms)`, l => fmt(l.stops[k]?.ms)]), ['Errors reported', l => l.errors.length]];
  $('all').innerHTML = `<thead><tr><th></th>${IDS.map(i => `<th title="${LANES[i].name}">${badge(i)}</th>`).join('')}</tr></thead><tbody>${rows.map(([n, g]) => `<tr><th>${n}</th>${IDS.map(i => `<td>${good(i) ? g(lane(i), i) ?? '–' : '–'}</td>`).join('')}</tr>`).join('')}</tbody>`;
}
function paint() {
  $('ref').setAttribute('aria-pressed', !own); $('mine').setAttribute('aria-pressed', own); $('save').hidden = !own;
  $('whose').innerHTML = own ? `Measured in this browser on ${new Date(mine.when).toLocaleString()}. <a href="./">Run it again</a>. The pictures and the picture score always come from the reference run.` : ref.about + (mine ? '' : ' <a href="./">Run the benchmark</a> to see your own.');
  paintBars(); paintRank(); paintAll();
}
$('ref').onclick = () => { own = false; paint(); };
$('mine').onclick = () => { if (!mine) { $('whose').innerHTML = 'You have not run it in this browser yet. <a href="./">Open the stage</a> and press “Run the benchmark”; it takes about five minutes.'; return; } own = true; paint(); };
$('save').onclick = () => { const a = document.createElement('a'); a.href = URL.createObjectURL(new Blob([JSON.stringify(mine, null, 1)], { type: 'application/json' })); a.download = 'winter-benchmarket.json'; a.click(); };
$('how').textContent = ref.how; $('method').innerHTML = ref.method.map(p => `<p>${p}</p>`).join('');
paintLook(); paintFeatures(); paint(); if (location.hash === '#yours') $('scores').scrollIntoView();
