import { C } from '../x3d_c.js';
import { contentKey } from './textures.js';
import { mul, invert, xformPoint, xformDir } from './math.js';
import { SPOT_ANGLE } from './shading.js';

// X3D §41 volumes (cpu_raster VolumeRender.hpp over runtime/extract/VolumeTrace.hpp): one ray per
// pixel of the box's screen rectangle, marched front to back to the depth already drawn, the style
// chain applied per sample; blended back to front over the frame without writing depth.
const VOL_FRAME_FLOATS = 72, VOL_LIGHT_FLOATS = 40, VOL_STYLE_FLOATS = 60, VOL_TEX_WORDS = 8;
export const VOL_WGSL = /* wgsl */`
struct VLight { a : vec4f, color : vec4f, ldir : vec4f, lpos : vec4f, wpos : vec4f, wdir : vec4f, atten : vec4f, worldToFalloff : mat3x3f };
struct VTex { dims : vec3u, base : u32, components : u32 };
struct VStyle { v : array<vec4f, 14>, density : i32, first : u32, count : u32 };
struct Vol {
  invVP : mat4x4f, invWorld : mat4x4f, world : mat4x4f,
  region : vec4f,                 // framebuffer x, top y, width, height
  dims : vec4f,                   // box size, kind
  ids : vec4f,                    // voxels, gradients, segment identifiers, light count
  iso : vec4f,                    // surface tolerance, iso value count, top-level style count
  disabled : array<vec4u, 2>,     // one bit per 8-bit segment identifier
  lights : array<VLight>,
};
@group(0) @binding(0) var<storage, read> V : Vol;
@group(0) @binding(1) var atlas : texture_2d_array<f32>;
@group(0) @binding(2) var depthTex : texture_depth_2d;
@group(0) @binding(3) var<storage, read> textures : array<VTex>;
@group(0) @binding(4) var<storage, read> styles : array<VStyle>;
// (0, style) applies a leaf, (1, style, voxels2, child on) opens a blend, (2, style) closes it.
@group(0) @binding(5) var<storage, read> ops : array<vec4i>;
@group(0) @binding(6) var<storage, read> surfaces : array<vec2f>;  // sorted (iso value, style)

var<private> gOrigin : vec3f;
var<private> gDir : vec3f;
var<private> gView : vec3f;
var<private> gDensity : i32;
var<private> gSpacing : vec3f;
var<private> gRefStep : f32;
var<private> gStep : f32;

fn sv(s : i32, k : u32) -> vec4f { return styles[s].v[k]; }
fn texOk(i : i32) -> bool { return i >= 0 && u32(i) < arrayLength(&textures) && textures[i].dims.x != 0u; }
fn vecTexOk(i : i32) -> bool { return texOk(i) && textures[i].components >= 3u; }
// Texture3D.hpp sampleVolume without repeat. Clamp before mapping the linear texel
// index into the array so interpolation never crosses into another volume.
fn texel(t : VTex, i : vec3i) -> vec4f {
  let j = vec3u(clamp(i, vec3i(0), vec3i(t.dims) - 1));
  let index = t.base + j.x + t.dims.x * (j.y + t.dims.y * j.z);
  let size = textureDimensions(atlas);
  let row = index / size.x;
  let bytes = round(textureLoad(atlas, vec2u(index % size.x, row % size.y), row / size.y, 0) * 255.0);
  return bytes * (1.0 / 256.0) + bytes * (1.0 / 65280.0);
}
fn samp(i : i32, stp : vec3f, linear : bool) -> vec4f {
  let t = textures[i];
  let c = clamp(stp, vec3f(-1.0), vec3f(2.0)) * vec3f(t.dims);
  if (!linear) { return texel(t, vec3i(floor(c))); }
  let u = c - 0.5; let i0 = vec3i(floor(u)); let f = u - floor(u);
  var out = vec4f(0.0);
  for (var k = 0; k < 8; k++) {
    let b = vec3i(k & 1, (k >> 1) & 1, (k >> 2) & 1);
    let w = select(1.0 - f, f, b == vec3i(1));
    out += texel(t, i0 + b) * (w.x * w.y * w.z);
  }
  return out;
}
fn voxelsId() -> i32 { return i32(V.ids.x); }
fn texCoord(p : vec3f) -> vec3f {
  let d = V.dims.xyz;
  return select(vec3f(0.5), p / d + 0.5, d != vec3f(0.0));
}
fn scalar(stp : vec3f) -> f32 { return samp(voxelsId(), stp, true).r; }
fn gradient(stp : vec3f) -> vec3f {
  let gi = i32(V.ids.y);
  if (vecTexOk(gi)) { let v = samp(gi, stp, true); return v.rgb * 2.0 - 1.0; }
  let d = 1.0 / vec3f(textures[voxelsId()].dims);
  return vec3f(scalar(stp + vec3f(d.x, 0.0, 0.0)) - scalar(stp - vec3f(d.x, 0.0, 0.0)),
               scalar(stp + vec3f(0.0, d.y, 0.0)) - scalar(stp - vec3f(0.0, d.y, 0.0)),
               scalar(stp + vec3f(0.0, 0.0, d.z)) - scalar(stp - vec3f(0.0, 0.0, d.z))) * 0.5;
}
fn safeNormalize(v : vec3f) -> vec3f { let l = length(v); return select(vec3f(0.0), v / l, l > 0.0); }
fn normalAt(s : i32, stp : vec3f) -> vec3f {
  let ni = i32(sv(s, 0u).z);
  if (vecTexOk(ni)) { return safeNormalize(samp(ni, stp, true).rgb * 2.0 - 1.0); }
  let g = gradient(stp);
  if (length(g) < 1e-6) { return vec3f(0.0); }
  return -safeNormalize(g / gSpacing);
}
fn toLight(L : VLight, p : vec3f) -> vec3f {
  if (L.a.x == 0.0) { return L.ldir.xyz; }
  return safeNormalize(L.lpos.xyz - p);
}
fn lightDistance(L : VLight, p : vec3f) -> f32 {
  if (L.a.x == 0.0) { return 1e30; }
  return length(L.lpos.xyz - p);
}
${SPOT_ANGLE}
// RenderItem.hpp lightFalloff (world frame).
fn falloff(L : VLight, w : vec3f) -> f32 {
  if (L.a.x == 0.0) { return 1.0; }
  let fl = L.worldToFalloff * (w - L.wpos.xyz);
  let d = length(fl);
  if (d > L.a.w) { return 0.0; }
  var f = 1.0 / max(L.atten.x + L.atten.y * d + L.atten.z * d * d, 1.0);
  if (L.a.x == 2.0 && d > 0.0) {
    let ang = spotAngle(L.worldToFalloff * L.wdir.xyz, fl, d);
    let beam = L.color.w; let cutoff = L.ldir.w;
    if (ang >= cutoff) { return 0.0; }
    if (ang > beam && cutoff > beam) { f *= (ang - cutoff) / (beam - cutoff); }
  }
  return f;
}
fn opacityMap(s : i32, voxel : vec4f, c : vec4f) -> vec4f {
  let tf = i32(sv(s, 0u).w);
  if (!texOk(tf)) { return vec4f(c.rgb, voxel.r); }
  let comps = textures[voxelsId()].components;
  var comp = vec3f(voxel.r, 0.0, 0.0);
  if (comps == 2u) { comp.y = voxel.a; }
  if (comps >= 3u) { comp = vec3f(voxel.r, voxel.g, voxel.b); }
  let r = select(0.5, comp.z, textures[tf].dims.z > 1u);
  let t = select(0.5, comp.y, textures[tf].dims.y > 1u);
  return samp(tf, vec3f(comp.x, t, r), true);
}
fn shadowTransmittance(L : VLight, p : vec3f) -> f32 {
  let l = toLight(L, p);
  var t0 = 0.0; var t1 = 0.0;
  if (!rayBox(p, l, &t0, &t1)) { return 1.0; }
  t1 = min(t1, lightDistance(L, p));
  let m = march(0.0, t1, gStep * 2.0);
  var trans = 1.0;
  for (var i = 1; i < i32(m.y) && trans > 0.005; i++) {
    let q = p + l * (f32(i) * m.x);
    let voxel = samp(voxelsId(), texCoord(q), true);
    var c = voxel;
    if (gDensity >= 0) { c = opacityMap(gDensity, voxel, c); } else { c.a = voxel.r; }
    trans *= pow(1.0 - clamp(c.a, 0.0, 1.0), m.x / gRefStep);
  }
  return trans;
}
fn weight(f : f32, constant : f32, table : i32, o1 : f32, o2 : f32) -> f32 {
  if (f == 1.0) { return constant; }
  if (f == 2.0) { return o1; }
  if (f == 3.0) { return o2; }
  if (f == 4.0) { return 1.0 - o1; }
  if (f == 5.0) { return 1.0 - o2; }
  if (f == 6.0) { if (texOk(table)) { return samp(table, vec3f(o1, o2, 0.5), true).r; } return o1; }
  return constant;
}
fn toHsv(c : vec3f) -> vec3f {
  let mx = max(c.r, max(c.g, c.b)); let mn = min(c.r, min(c.g, c.b)); let d = mx - mn;
  var h = 0.0;
  if (d > 0.0) {
    if (mx == c.r) { h = (c.g - c.b) / d; h = h - 6.0 * trunc(h / 6.0); }
    else if (mx == c.g) { h = (c.b - c.r) / d + 2.0; }
    else { h = (c.r - c.g) / d + 4.0; }
    h /= 6.0;
    if (h < 0.0) { h += 1.0; }
  }
  return vec3f(h, select(0.0, d / mx, mx > 0.0), mx);
}
fn fromHsv(h : f32, s : f32, v : f32) -> vec3f {
  let c = v * s; let hp = h * 6.0;
  let x = c * (1.0 - abs(hp - 2.0 * trunc(hp / 2.0) - 1.0));
  var rgb = vec3f(c, 0.0, x);
  if (hp < 1.0) { rgb = vec3f(c, x, 0.0); }
  else if (hp < 2.0) { rgb = vec3f(x, c, 0.0); }
  else if (hp < 3.0) { rgb = vec3f(0.0, c, x); }
  else if (hp < 4.0) { rgb = vec3f(0.0, x, c); }
  else if (hp < 5.0) { rgb = vec3f(x, 0.0, c); }
  return rgb + (v - c);
}
fn cartoonMix(par : vec4f, orth : vec4f, w : f32) -> vec4f {
  var a = toHsv(par.rgb); var b = toHsv(orth.rgb);
  if (a.y == 0.0) { a.x = b.x; }
  if (b.y == 0.0) { b.x = a.x; }
  var dh = b.x - a.x;
  if (dh > 0.5) { dh -= 1.0; }
  if (dh < -0.5) { dh += 1.0; }
  var h = a.x + w * dh;
  if (h < 0.0) { h += 1.0; }
  if (h >= 1.0) { h -= 1.0; }
  return vec4f(fromHsv(h, a.y + w * (b.y - a.y), a.z + w * (b.z - a.z)), par.a + w * (orth.a - par.a));
}
// §41.4.4-§41.4.13 for every style but Composed and Blended.
fn applyLeaf(s : i32, p : vec3f, stp : vec3f, voxel : vec4f, cin : vec4f) -> vec4f {
  var c = cin;
  if (sv(s, 0u).y == 0.0) { return c; }
  let kind = u32(sv(s, 0u).x);
  if (kind == 1u) { return opacityMap(s, voxel, c); }
  if (kind == 2u) {
    let d = 1.0 / vec3f(textures[voxelsId()].dims);
    let f = scalar(stp);
    let g = vec3f(scalar(stp + vec3f(d.x, 0.0, 0.0)) - f, scalar(stp + vec3f(0.0, d.y, 0.0)) - f, scalar(stp + vec3f(0.0, 0.0, d.z)) - f);
    let b = sv(s, 1u);
    c.a = c.a * (b.x + b.y * pow(length(g), b.z));
    return c;
  }
  if (kind == 6u || kind == 4u || kind == 10u) { return c; }
  let lighting = sv(s, 6u).z; let hasMat = sv(s, 7u).x > 0.0;
  if (kind == 8u && lighting == 0.0) {
    if (hasMat) { c = vec4f(sv(s, 8u).xyz, c.a * (1.0 - sv(s, 7u).w)); }
    return c;
  }
  let n = normalAt(s, stp);
  if (length(n) == 0.0) { return c; }
  let nv = dot(n, gView);
  if (kind == 3u) {
    if (nv < 0.0) { c.a = 0.0; return c; }
    let theta = acos(min(1.0, nv));
    let steps = max(1, i32(sv(s, 1u).w));
    var col = sv(s, 2u);
    if (steps != 1) {
      let i = min(steps - 1, i32(theta / 1.5707963 * f32(steps)));
      var w = 1.0 - (f32(i) + 0.5) / f32(steps);
      if (i == 0) { w = 1.0; } else if (i == steps - 1) { w = 0.0; }
      col = cartoonMix(sv(s, 3u), sv(s, 2u), w);
    }
    return vec4f(col.rgb, c.a);
  }
  if (kind == 5u) {
    let a = abs(nv);
    if (a >= cos(sv(s, 5u).x)) { return c; }
    return vec4f(c.rgb * a + sv(s, 4u).rgb * (1.0 - a), c.a);
  }
  if (kind == 7u) {
    c.a = c.a * (sv(s, 6u).x + sv(s, 5u).w * pow(1.0 - abs(nv), sv(s, 6u).y));
    return c;
  }
  if (kind == 9u) {
    var rgb = vec3f(0.0);
    for (var k = 0; k < i32(V.ids.w); k++) {
      let cc = (1.0 + dot(toLight(V.lights[k], p), n)) / 2.0;
      rgb += cc * sv(s, 12u).rgb + (1.0 - cc) * sv(s, 11u).rgb;
    }
    return vec4f(clamp(rgb, vec3f(0.0), vec3f(1.0)), c.a);
  }
  if (kind == 8u) {
    let om = select(1.0, 1.0 - sv(s, 7u).w, hasMat);
    let cd = select(c.rgb, sv(s, 8u).xyz, hasMat);
    let cs = select(vec3f(0.0), sv(s, 9u).xyz, hasMat);
    let ce = select(vec3f(0.0), sv(s, 10u).xyz, hasMat);
    let ca = select(0.0, sv(s, 7u).y, hasMat);
    let shin = select(0.0, sv(s, 7u).z * 128.0, hasMat);
    var sum = ce;
    let world = (V.world * vec4f(p, 1.0)).xyz;
    for (var k = 0; k < i32(V.ids.w); k++) {
      let L = V.lights[k];
      let fall = falloff(L, world);
      if (fall <= 0.0) { continue; }
      let l = toLight(L, p);
      let h = safeNormalize(l + gView);
      let ndl = max(0.0, dot(n, l)); let ndh = max(0.0, dot(n, h));
      let spec = select(0.0, pow(ndh, shin), cs.x + cs.y + cs.z > 0.0);
      var shadow = 1.0;
      if (sv(s, 6u).w > 0.0) { shadow = shadowTransmittance(L, p); }
      let amb = L.a.z * L.color.rgb * cd * ca;
      let lit = L.a.y * L.color.rgb * (cd * ndl + cs * spec);
      sum += (amb + lit * shadow) * fall;
    }
    return vec4f(clamp(sum, vec3f(0.0), vec3f(1.0)), c.a * om);
  }
  return c;
}
fn blended(s : i32, c : vec4f, b : vec4f) -> vec4f {
  let w = sv(s, 13u);
  let w1 = weight(w.x, sv(s, 9u).w, i32(w.z), c.a, b.a);
  let w2 = weight(w.y, sv(s, 10u).w, i32(w.w), c.a, b.a);
  return clamp(c * w1 + b * w2, vec4f(0.0), vec4f(1.0));
}
// §41.4.4 ComposedVolumeStyle and §41.4.13 BlendedVolumeStyle as the host's flattened op list.
fn runStyle(s : i32, p : vec3f, stp : vec3f, voxel : vec4f) -> vec4f {
  let first = styles[s].first; let count = styles[s].count;
  var c = voxel; var vox = voxel;
  // Volume.hpp styleOf accepts the root and children through depth 16.
  var savedC : array<vec4f, 17>; var savedV : array<vec4f, 17>; var depth = 0;
  for (var k = 0u; k < count; k++) {
    let op = ops[first + k];
    if (op.x == 0) { c = applyLeaf(op.y, p, stp, vox, c); }
    else if (op.x == 1) {
      savedC[depth] = c; savedV[depth] = vox; depth++;
      vox = samp(op.z, stp, true);
      c = select(vec4f(vox.rgb, vox.r), vox, op.w > 0);
    } else {
      depth--;
      c = blended(op.y, savedC[depth], c); vox = savedV[depth];
    }
  }
  return c;
}
// A style index, or -1 for the default OpacityMap (opacity = the scalar); a disabled style is absent.
fn applyStyle(s : i32, p : vec3f, stp : vec3f, voxel : vec4f) -> vec4f {
  if (s < 0 || sv(s, 0u).y == 0.0) { return vec4f(voxel.rgb, voxel.r); }
  return runStyle(s, p, stp, voxel);
}
fn rayBox(o : vec3f, d : vec3f, t0 : ptr<function, f32>, t1 : ptr<function, f32>) -> bool {
  *t0 = -1e30; *t1 = 1e30;
  let lo = -V.dims.xyz / 2.0;
  for (var a = 0; a < 3; a++) {
    if (abs(d[a]) < 1e-12) { if (o[a] < lo[a] || o[a] > -lo[a]) { return false; } continue; }
    var ta = (lo[a] - o[a]) / d[a]; var tb = (-lo[a] - o[a]) / d[a];
    if (ta > tb) { let t = ta; ta = tb; tb = t; }
    *t0 = max(*t0, ta); *t1 = min(*t1, tb);
  }
  return *t1 > *t0;
}
// (step, count): VolumeTrace March, at most 65536 samples.
fn march(t0 : f32, t1 : f32, step : f32) -> vec2f {
  let span = t1 - t0;
  if (!(span > 0.0) || !(step > 0.0)) { return vec2f(1.0, 0.0); }
  let n = ceil(span / step);
  if (!(n <= 65536.0)) { return vec2f(span / 65536.0, 65536.0); }
  return vec2f(step, n);
}
fn over(acc : vec4f, c : vec4f, alpha : f32) -> vec4f {
  let w = (1.0 - acc.a) * clamp(alpha, 0.0, 1.0);
  return vec4f(acc.rgb + w * c.rgb, acc.a + w);
}
fn finish(acc : vec4f) -> vec4f {
  if (acc.a <= 0.0) { return vec4f(0.0); }
  return clamp(vec4f(acc.rgb / acc.a, acc.a), vec4f(0.0), vec4f(1.0));
}
struct Proj { best : f32, alpha : f32, sum : f32, alphaSum : f32, count : f32, found : bool, settled : bool };
fn projectSample(s : i32, pr : ptr<function, Proj>, voxel : vec4f) {
  let I = (voxel.r + voxel.g + voxel.b) / 3.0;
  let comps = textures[voxelsId()].components;
  let a = select(1.0, voxel.a, comps == 2u || comps == 4u);
  (*pr).count += 1.0; (*pr).sum += I; (*pr).alphaSum += a;
  if ((*pr).settled) { return; }
  let ptype = sv(s, 5u).y;
  if (ptype == 3.0) { return; }
  let isMax = ptype == 1.0;
  let thr = sv(s, 5u).z;
  let better = !(*pr).found || select((I < (*pr).best), (I > (*pr).best), isMax);
  if (thr > 0.0) {
    let past = select(((*pr).best < thr), ((*pr).best > thr), isMax);
    if ((*pr).found && past && !better) { (*pr).settled = true; return; }
  }
  if (better) { (*pr).best = I; (*pr).alpha = a; (*pr).found = true; }
}
fn projectResult(s : i32, pr : Proj) -> vec4f {
  if (pr.count == 0.0) { return vec4f(0.0); }
  if (sv(s, 5u).y == 3.0) { let I = pr.sum / pr.count; return vec4f(I, I, I, pr.alphaSum / pr.count); }
  return vec4f(pr.best, pr.best, pr.best, pr.alpha);
}
fn at(t : f32) -> vec3f { return gOrigin + gDir * t; }
fn project(s : i32, t0 : f32, t1 : f32) -> vec4f {
  var pr = Proj(0.0, 1.0, 0.0, 0.0, 0.0, false, false);
  let m = march(t0, t1, gStep);
  for (var i = 0; i < i32(m.y) && t0 + (f32(i) + 0.5) * m.x < t1; i++) {
    projectSample(s, &pr, samp(voxelsId(), texCoord(at(t0 + (f32(i) + 0.5) * m.x)), true));
  }
  return clamp(projectResult(s, pr), vec4f(0.0), vec4f(1.0));
}
fn segmentAt(stp : vec3f) -> i32 {
  let ids = i32(V.ids.z);
  if (!texOk(ids)) { return 0; }
  if (any(textures[ids].dims != textures[voxelsId()].dims)) { return 0; }
  return i32(round(samp(ids, stp, false).r * 255.0));
}
fn segmentOn(id : i32) -> bool {
  return (V.disabled[id / 128][(id / 32) % 4] & (1u << (u32(id) % 32u))) == 0u;
}
fn composite(t0 : f32, t1 : f32) -> vec4f {
  var acc = vec4f(0.0);
  var projected : array<Proj, 256>;
  var lastProjected = -1;
  let segmented = V.dims.w == 3.0;
  let m = march(t0, t1, gStep);
  for (var i = 0; i < i32(m.y) && t0 + (f32(i) + 0.5) * m.x < t1 && acc.a < 0.995; i++) {
    let p = at(t0 + (f32(i) + 0.5) * m.x);
    let stp = texCoord(p);
    let voxel = samp(voxelsId(), stp, true);
    var style = select(-1, 0, V.iso.z > 0.0);
    if (segmented) {
      let id = segmentAt(stp);
      if (!segmentOn(id)) { continue; }
      style = select(-1, id, id >= 0 && f32(id) < V.iso.z);
      if (style >= 0 && u32(sv(style, 0u).x) == 6u && sv(style, 0u).y > 0.0) {
        projectSample(style, &projected[id], voxel);
        lastProjected = max(lastProjected, id);
        continue;
      }
    }
    gDensity = -1;
    if (style >= 0) { gDensity = styles[style].density; }
    let c = applyStyle(style, p, stp, voxel);
    acc = over(acc, c, 1.0 - pow(1.0 - clamp(c.a, 0.0, 1.0), m.x / gRefStep));
  }
  for (var k = 0; k <= lastProjected; k++) {
    if (projected[k].count > 0.0) { let r = projectResult(k, projected[k]); acc = over(acc, r, r.a); }
  }
  return finish(acc);
}
fn isoSurfaces(t0 : f32, t1 : f32) -> vec4f {
  let nv = i32(V.iso.y);
  if (nv == 0) { return vec4f(0.0); }
  var acc = vec4f(0.0);
  var prevT = t0;
  var prev = scalar(texCoord(at(t0)));
  let m = march(t0, t1, gStep);
  for (var i = 1; i <= max(1, i32(m.y)) && acc.a < 0.995; i++) {
    let tc = min(t0 + f32(i) * m.x, t1);
    let cur = scalar(texCoord(at(tc)));
    // Values are sorted. Traverse in the direction of the scalar change so
    // crossings are already in ray order, without a fixed-size hit list.
    for (var k = 0; k < nv; k++) {
      let surface = surfaces[select(nv - 1 - k, k, cur >= prev)];
      let v = surface.x;
      if (!((prev < v && cur >= v) || (prev > v && cur <= v))) { continue; }
      let p = at(prevT + (v - prev) / (cur - prev) * (tc - prevT));
      let stp = texCoord(p);
      let g = gradient(stp);
      if (!(length(g) > V.iso.x)) { continue; }
      var voxel = samp(voxelsId(), stp, true);
      voxel.a = 1.0;
      var c = voxel;
      let s = i32(surface.y);
      if (s >= 0 && sv(s, 0u).y > 0.0) { gDensity = styles[s].density; c = runStyle(s, p, stp, voxel); }
      acc = over(acc, c, c.a);
    }
    prev = cur; prevT = tc;
    if (tc >= t1) { break; }
  }
  return finish(acc);
}
override byteTarget : bool = true;
@vertex fn vs(@builtin(vertex_index) i : u32) -> @builtin(position) vec4f {
  return vec4f(vec2f(f32((i << 1u) & 2u), f32(i & 2u)) * 2.0 - vec2f(1.0), 0.0, 1.0);
}
@fragment fn fs(@builtin(position) pos : vec4f) -> @location(0) vec4f {
  let R = V.region;
  let nx = (pos.x - R.x) / R.z * 2.0 - 1.0;
  let ny = (R.y + R.w - pos.y) / R.w * 2.0 - 1.0;
  let depth = textureLoad(depthTex, vec2i(pos.xy), 0);
  if (depth >= 1.0) { discard; }
  let start = V.invVP * vec4f(nx, ny, 1.0, 1.0);
  let end = V.invVP * vec4f(nx, ny, depth, 1.0);
  let o = (V.invWorld * vec4f(start.xyz / start.w, 1.0)).xyz;
  // At infinity the homogeneous endpoint is a direction. Only the box
  // bounds the ray in that case, even for a translated volume or camera.
  var direction = (V.invWorld * end).xyz;
  if (end.w != 0.0) { direction = (V.invWorld * vec4f(end.xyz / end.w, 1.0)).xyz - o; }
  gSpacing = V.dims.xyz / vec3f(textures[voxelsId()].dims);
  gRefStep = max(1e-6, min(abs(gSpacing.x), min(abs(gSpacing.y), abs(gSpacing.z))));
  gStep = gRefStep;
  gDir = safeNormalize(direction); gOrigin = o; gDensity = -1;
  var t0 = 0.0; var t1 = 0.0;
  if (!rayBox(o, gDir, &t0, &t1)) { discard; }
  t0 = max(t0, 0.0);
  if (end.w != 0.0) { t1 = min(t1, length(direction)); }
  if (t1 <= t0) { discard; }
  gView = -gDir;
  var c = vec4f(0.0);
  if (V.dims.w == 2.0) { c = isoSurfaces(t0, t1); }
  else if (V.dims.w == 1.0 && u32(sv(0, 0u).x) == 6u && sv(0, 0u).y > 0.0) { c = project(0, t0, t1); }
  else { c = composite(t0, t1); }
  if (c.a < 1.0 / 255.0) { discard; }
  // As for opaque triangles, a transfer table can land exactly on a half step.
  if (byteTarget && c.a == 1.0) { return floor(c * 255.0 + 0.5) / 255.0; }
  return c;
}
`;

export const volumeMethods = {
  // A §41 volume item: its data, styles and textures (x3d_session_item_volume), with the iso
  // values and styles VolumeDesc::isoValues / isoStyleFor resolve.
  _readVolume(id, info) {
    const br = this.browser, b = br.b, M = br.M;
    const images = [];
    const vol = b.scoped(a => {
      const out = a.out();
      br._check(b.fn.x3d_session_item_volume(br.session, id, out));
      const h = b.u32(out);
      try {
        const d = br._read('x3d_volume_data', b.fn.x3d_volume_view, h);
        const limit = this.device.limits.maxStorageBufferBindingSize;
        if (d.texture_count * VOL_TEX_WORDS * 4 > limit || d.total_style_count * VOL_STYLE_FLOATS * 4 > limit || d.surface_value_count * 8 > limit)
          throw new RangeError('volume data exceeds storage binding limit');
        const textures = [], styles = [], transfers = new Set();
        for (let k = 0; k < d.total_style_count; k++) {
          const style = br._read('x3d_volume_style_data', b.fn.x3d_volume_style_at, h, k);
          styles.push(style);
          transfers.add(style.transfer_function);
          transfers.add(style.weight_transfer_function1);
          transfers.add(style.weight_transfer_function2);
        }
        for (let k = 0; k < d.texture_count; k++) {
          const t = br._read('x3d_texture_data', b.fn.x3d_volume_texture_at, h, k);
          const depth = Math.max(1, t.depth), n = t.width * t.height * depth;
          if (!t.rgba && t.url_count && transfers.has(k)) {
            const urls = Array.from({ length: t.url_count }, (_, j) => b.xstr(b.read('x3d_string', t.urls + j * 8)));
            images.push({ k, urls, base: b.str(t.base_url) });
          }
          textures.push(t.rgba && n ? { w: t.width, h: t.height, d: depth, comps: t.components || 4, rgba: M.HEAPU8.slice(t.rgba, t.rgba + n * 4) } : null);
        }
        const surface = d.surface_values ? Array.from(M.HEAPF32.subarray(d.surface_values >> 2, (d.surface_values >> 2) + d.surface_value_count)) : [];
        const disabled = new Uint32Array(8);
        for (let i = 0; i < Math.min(256, d.segment_enabled_count); i++)
          if (!M.HEAPU8[d.segment_enabled + i]) disabled[i >> 5] |= 1 << (i & 31);
        return { kind: d.kind, dims: Array.from(d.dimensions), voxels: d.voxels, gradients: d.gradients, segIds: d.segment_identifiers,
          styleCount: d.style_count, contour: d.contour_step_size, tolerance: d.surface_tolerance, surface, disabled, textures, styles };
      } finally { b.fn.x3d_volume_free(h); }
    });
    // Volume.hpp isoValues and isoStyleFor.
    const f = Math.fround, sv = vol.surface, indices = new Map();
    let values = [];
    if (sv.length === 1 && vol.contour !== 0) {
      const base = sv[0], step = Math.abs(vol.contour), kLo = Math.ceil((0 - base) / step), kHi = Math.floor((1 - base) / step);
      if (Number.isFinite(base) && Number.isFinite(step) && kHi >= kLo && kHi - kLo < 256) {
        for (let i = 0; i <= kHi - kLo; i++) { const k = kLo + i, v = k === 0 ? base : f(base + k * step); if (v >= 0 && v <= 1) values.push(v); }
      } else if (base >= 0 && base <= 1) values.push(base);
      if (base > 1) values.push(base);
      indices.set(base, 0);
      for (const v of values) if (!indices.has(v)) indices.set(v, indices.size);
    } else {
      sv.forEach((v, i) => { if (!indices.has(v)) indices.set(v, i); });
      values = sv.sort((x, y) => x - y);
    }
    vol.surfaces = new Float32Array(values.length * 2);
    values.forEach((v, i) => vol.surfaces.set([v, Math.min(indices.get(v), vol.styleCount - 1)], 2 * i));
    const half = vol.dims.map(x => x / 2);
    const it = { id, volume: vol, mesh: { lo: half.map(x => -x), hi: half, topology: C.X3D_TRIANGLES },
      model: br.itemTransform(id), layer: info.layer, target: info.render_target,
      castShadow: !!info.cast_shadow, viewport: Array.from(info.viewport), lights: this._itemLights(id), tex: { texSlots: [], gpu: [] } };
    // Opacity and blend weight tables use the same URL list, base and bottom-up pixels as materials.
    for (const { k, urls, base } of images) {
      const install = img => {
        if (!img || this.destroyed || it.tex.released) return;
        vol.textures[k] = { w: img.width, h: img.height, d: 1, comps: 4, rgba: img.rgba };
        // A frame may have drawn with the default ramp while this image was loading.
        if (it.vres) {
          for (const resource of it.tex.gpu) resource.destroy();
          it.tex.gpu.length = 0;
          this._releaseTexture(it.tex.atlas);
          it.tex.atlas = null;
          it.vres = undefined;
        }
      };
      this._whenDecoded(this._decodeURL(urls, base), install);
    }
    return it;
  },

  // Pack x-fastest RGBA8 data consecutively. Array layers are pages, so a large
  // voxel grid and small transfer tables need neither equal dimensions nor a layer per slice.
  _volumeAtlas(it, records) {
    const d = this.device, { maxTextureDimension2D: max, maxTextureArrayLayers } = d.limits;
    let count = 0, slices = 0;
    it.volume.textures.forEach((t, k) => {
      if (!t) return;
      records.set([t.w, t.h, t.d, count, t.comps], k * VOL_TEX_WORDS);
      count += t.w * t.h * t.d;
      slices += t.d;
    });
    const layers = Math.min(maxTextureArrayLayers, Math.max(slices, Math.ceil(count / (max * max))));
    const w = Math.ceil(Math.sqrt(count / layers)), h = Math.ceil(count / (w * layers));
    if (w > max || h > max || count > 0x100000000) throw new RangeError('volume exceeds texture array limits');
    // Kept across a re-read of the same voxels: a style or clip change uploads only the tables.
    const key = `voxels:${it.volume.textures.map(t => t ? `${t.w}x${t.h}x${t.d}:${contentKey(t.rgba)}` : '-')}`;
    it.tex.atlas = this._cachedTexture(key, () => this._uploadAtlas(it.volume.textures, w, h, layers));
    return it.tex.atlas.createView({ dimension: '2d-array' });
  },

  _uploadAtlas(textures, w, h, layers) {
    const d = this.device;
    const atlas = d.createTexture({ size: [w, h, layers], format: 'rgba8unorm', usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST });
    const page = new Uint8Array(w * h * 4);
    let layer = 0, used = 0;
    const flush = () => {
      d.queue.writeTexture({ texture: atlas, origin: [0, 0, layer++] }, page, { bytesPerRow: w * 4 }, [w, h]);
      used = 0;
    };
    for (const t of textures) if (t) {
      for (let i = 0; i < t.rgba.length;) {
        const n = Math.min(page.length - used, t.rgba.length - i);
        page.set(t.rgba.subarray(i, i + n), used);
        i += n; used += n;
        if (used === page.length) flush();
      }
    }
    if (used) flush();
    return atlas;
  },

  _volumeResources(it) {
    if (it.vres !== undefined) return it.vres;
    const v = it.volume, d = this.device;
    if (!v.textures[v.voxels]) return it.vres = null;
    const textures = new Uint32Array(v.textures.length * VOL_TEX_WORDS);
    const atlas = this._volumeAtlas(it, textures);
    // Each style emits at most two ops, so the op buffer fits whenever the styles do.
    // Flatten each top-level program once. Only composed children contribute
    // to the first opacity map used for shadows (VolumeTrace densityStyle).
    const ops = [];
    const emit = i => {
      const S = v.styles[i];
      if (!S?.enabled) return -1;
      if (S.kind === C.X3D_VOLUME_STYLE_COMPOSED) {
        let density = -1;
        for (let k = 0; k < S.child_count; k++) {
          const child = emit(S.first_child + k);
          if (density < 0) density = child;
        }
        return density;
      }
      if (S.kind === C.X3D_VOLUME_STYLE_BLENDED) {
        if (!v.textures[S.voxels]) return -1;
        const on = S.child_count && v.styles[S.first_child].enabled;
        ops.push(1, i, S.voxels, on ? 1 : 0);
        if (on) emit(S.first_child);
        ops.push(2, i, 0, 0);
      } else if (S.kind !== C.X3D_VOLUME_STYLE_PROJECTION) ops.push(0, i, 0, 0);
      return S.kind === C.X3D_VOLUME_STYLE_OPACITY_MAP ? i : -1;
    };
    // A storage binding needs room for at least one record, even for empty lists.
    const f = new Float32Array(Math.max(1, v.styles.length) * VOL_STYLE_FLOATS), meta = new Int32Array(f.buffer);
    v.styles.forEach((S, i) => {
      const off = i * VOL_STYLE_FLOATS;
      f.set([S.kind, S.enabled, S.surface_normals, S.transfer_function, S.retained_opacity, S.boundary_opacity, S.opacity_factor, S.color_steps,
        ...S.orthogonal_color, ...S.parallel_color, ...S.edge_color,
        S.gradient_threshold, S.projection_type, S.intensity_threshold, S.silhouette_boundary_opacity,
        S.silhouette_retained_opacity, S.silhouette_sharpness, S.lighting, S.shadows,
        S.has_material, S.ambient_intensity, S.shininess, S.transparency,
        ...S.diffuse, S.voxels, ...S.specular, S.weight_constant1, ...S.emissive, S.weight_constant2,
        ...S.cool_color, ...S.warm_color, S.weight_function1, S.weight_function2, S.weight_transfer_function1, S.weight_transfer_function2], off);
      if (i < v.styleCount) {
        const first = ops.length / 4, density = emit(i);
        meta.set([density, first, ops.length / 4 - first], off + 56);
      }
    });
    const commands = ops.length ? new Int32Array(ops) : new Int32Array(4);
    const tables = [textures, f, commands, v.surfaces.length ? v.surfaces : new Float32Array(2)].map(data => {
      const buffer = d.createBuffer({ size: data.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
      it.tex.gpu.push(buffer);
      d.queue.writeBuffer(buffer, 0, data);
      return buffer;
    });
    return it.vres = { atlas, tables };
  },

  // Per-frame volume record (VOL_WGSL Vol): camera, frame, region, lights in the volume's frame.
  _writeVolume(it, slot, view, proj, regionFb, headlight) {
    const v = it.volume, m = it.model, inv = invert(m);
    const lights = [];
    for (const li of it.lights) { const L = this.lights[li]; if (L) lights.push(L); }
    if (headlight) lights.push({ type: C.X3D_LIGHT_DIRECTIONAL, color: [1, 1, 1], intensity: 1, ambient_intensity: 0,
      direction: xformDir(invert(view), [0, 0, -1]), location: [0, 0, 0], attenuation: [1, 0, 0], radius: 100, beam_width: 1.5708, cut_off_angle: 0.7854 });
    const size = 4 * (VOL_FRAME_FLOATS + Math.max(1, lights.length) * VOL_LIGHT_FLOATS);
    if (size > this.device.limits.maxStorageBufferBindingSize) throw new RangeError('volume lights exceed storage binding limit');
    const f = new Float32Array(size / 4);
    f.set(invert(mul(proj, view)), 0); f.set(inv, 16); f.set(m, 32); f.set(regionFb, 48);
    f.set([...v.dims, v.kind], 52);
    f.set([v.voxels, v.gradients, v.segIds, lights.length], 56);
    f.set([v.tolerance, v.surfaces.length / 2, v.styleCount], 60);
    new Uint32Array(f.buffer).set(v.disabled, 64);
    const norm = x => { const l = Math.hypot(...x); return l > 0 ? x.map(c => c / l) : [0, 0, 0]; };
    lights.forEach((L, i) => {
      const o = VOL_FRAME_FLOATS + i * VOL_LIGHT_FLOATS, kind = L.type === C.X3D_LIGHT_DIRECTIONAL ? 0 : L.type === C.X3D_LIGHT_POINT ? 1 : 2;
      f.set([kind, L.intensity, L.ambient_intensity, L.radius], o);
      f.set([...L.color, L.beam_width], o + 4);
      f.set([...norm(xformDir(inv, L.direction.map(c => -c))), L.cut_off_angle], o + 8);
      f.set(xformPoint(inv, L.location), o + 12); f.set(L.location, o + 16); f.set(L.direction, o + 20); f.set(L.attenuation, o + 24);
      if (kind) f.set(L.world_to_falloff.slice(0, 12), o + 28);
    });
    const buffer = this._pooled(this.volumePool, slot, size, GPUBufferUsage.STORAGE);
    this.device.queue.writeBuffer(buffer, 0, f);
    return buffer;
  },

  // VolumeRender.hpp: the screen rectangle of the box (the whole region when a corner is behind the eye).
  _volumeRect(it, viewProj, region) {
    const d = it.volume.dims, lo = [1e9, 1e9], hi = [-1e9, -1e9];
    for (let c = 0; c < 8; c++) {
      const w = xformPoint(it.model, [(c & 1 ? 0.5 : -0.5) * d[0], (c & 2 ? 0.5 : -0.5) * d[1], (c & 4 ? 0.5 : -0.5) * d[2]]);
      const m = viewProj, cw = m[3] * w[0] + m[7] * w[1] + m[11] * w[2] + m[15];
      if (cw <= 1e-6) return region;
      const ndc = xformPoint(m, w);
      for (let k = 0; k < 2; k++) {
        let x = ndc[k] / cw;
        x = Number.isFinite(x) ? Math.min(2, Math.max(-2, x)) : x > 0 ? 2 : -2;
        lo[k] = Math.min(lo[k], x); hi[k] = Math.max(hi[k], x);
      }
    }
    const x0 = Math.max(region.x, region.x + Math.floor((lo[0] * 0.5 + 0.5) * region.width));
    const x1 = Math.min(region.x + region.width, region.x + Math.ceil((hi[0] * 0.5 + 0.5) * region.width) + 1);
    const y0 = Math.max(region.y, region.y + Math.floor((lo[1] * 0.5 + 0.5) * region.height));
    const y1 = Math.min(region.y + region.height, region.y + Math.ceil((hi[1] * 0.5 + 0.5) * region.height) + 1);
    return { x: x0, y: y0, width: Math.max(0, x1 - x0), height: Math.max(0, y1 - y0) };
  }
};
