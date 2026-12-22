import { SHADOW_SIDE, MAX_SHADOW_FACES, MAX_PROJECTORS, SLOTS, STRIDE } from './layout.js';
import { SH_BASIS, SPOT_ANGLE } from './shading.js';

// The shading is the X3D lighting model (ISO/IEC 19775-1 §17.2.2) as the
// reference CPU rasterizer evaluates it (ADR-0027): Phong and unlit colours
// written without a transfer function and clamped at 1, the headlight as an
// extra directional light, scoped lights, LINEAR/EXPONENTIAL fog.
export const WGSL = /* wgsl */`
struct Light {
  dir : vec3f, kind : f32,            // kind 0 directional, 1 point, 2 spot
  pos : vec3f, radius : f32,
  color : vec3f, beam : f32,          // color = rgb * intensity
  ambient : vec3f, cutoff : f32,      // ambient = rgb * ambientIntensity
  atten : vec3f, shadowIntensity : f32,
  eyeToFalloff : mat3x3f,
  firstFace : u32, faceCount : u32,
};
// §42 texture projector (ADR-0061): a light whose colour is filtered by the texel it
// projects. Images share one atlas (region: atlas row, width, height, bound).
struct Projector {
  view : mat4x4f, proj : mat4x4f,
  region : vec4f,
  wrap : vec2u, mag : u32, parallel : u32,
  border : vec4f,
  near : f32, far : f32, shadowIntensity : f32, inverseScale : f32,
  at : vec4f,                                // eye-space location (perspective) or direction
  color : vec4f,                             // rgb * intensity
  ambient : vec4f,                           // rgb * ambientIntensity
  pad2 : vec4f,
};
struct Frame {
  view : mat4x4f, proj : mat4x4f,
  numLights : u32, headlight : u32, numProjectors : u32, splatDepth : u32,
  viewport : vec2f, origin : vec2f,          // viewport size and lower-left corner in pixels
  projectors : array<Projector, ${MAX_PROJECTORS}>,
  eyeToWorld : mat3x3f,
  shadowClip : array<mat4x4f, ${MAX_SHADOW_FACES}>,
};
struct Material {
  diffuse : vec4f,                    // rgb, a = 1 - transparency
  emissive : vec3f, ambientIntensity : f32,
  specular : vec3f, shininess : f32,
  metallic : f32, roughness : f32, normalScale : f32, occlusionStrength : f32,
};
struct Item {
  model : mat4x4f, normalModel : mat4x4f,
  material : Material, backMaterial : Material,
  shading : u32, hasColors : u32, lightStart : u32, hasNormals : u32,
  fogColor : vec3f, fogType : f32,    // the item's fog: its LocalFog, else the bound Fog
  fogRange : f32, clipCount : u32, alphaMode : u32, alphaCutoff : f32,
  hasTc3 : u32, projectorMask : u32, glyph : u32, glyphTextured : u32,
  clip : array<vec4f, 6>,             // world planes; visible where dot(plane, (p, 1)) >= 0
  ink : vec4f,                         // a glyph quad's colour (MaterialDesc::toRGBA)
  hatchColor : vec3f, hatchStyle : i32,
  filled : u32, hatched : u32, hasBack : u32, framebufferHeight : i32,
  pointAttenuation : vec3f, lineWidth : f32,
  pointScale : f32, pointMin : f32, pointMax : f32, pointSprite : u32,
  primitiveBlend : u32, envStart : u32, envCount : u32, indexed : u32,
};
@group(0) @binding(0) var<uniform> F : Frame;
@group(0) @binding(1) var projectorAtlas : texture_2d<f32>;
@group(0) @binding(2) var glyphAtlas : texture_2d<f32>;
struct EnvironmentLight {
  environmentToWorld : mat3x3f,
  direct : vec3f, diffuseWorld : u32,
  ambient : vec3f, specularWorld : u32,
  region : vec2u,                      // atlas row, first layer
  hasSpecular : u32, nearestMask : u32,
  faceSize : array<vec2u, 6>,          // CubeFace order, zero for an unresolved face
  sh : array<vec4f, 9>,
};
@group(0) @binding(3) var<storage, read> environment : array<EnvironmentLight>;
@group(0) @binding(4) var<storage, read> envIndices : array<u32>;
@group(0) @binding(5) var specularAtlas : texture_2d_array<f32>;
@group(0) @binding(6) var shadowDepth : texture_depth_2d_array;
@group(0) @binding(7) var<storage, read> lights : array<Light>;
@group(0) @binding(8) var<storage, read> lightIndices : array<u32>;
struct ProjectorTriangle { a : vec3f, b : vec3f, c : vec3f };
@group(0) @binding(9) var<storage, read> projectorTriangles : array<ProjectorTriangle>;
override environmentLighting : bool = false;
override shadowPass : bool = false;
// Text glyph coverage (SceneRender glyph path): the atlas bilinear and clamped to its edge.
fn glyphCoverage(uv : vec2f) -> f32 {
  let n = vec2i(textureDimensions(glyphAtlas));
  let p = clamp(uv, vec2f(0.5) / vec2f(n), vec2f(1.0) - vec2f(0.5) / vec2f(n)) * vec2f(n) - vec2f(0.5);
  let i0 = vec2i(floor(p)); let t = p - floor(p);
  let a = mix(textureLoad(glyphAtlas, clamp(i0, vec2i(0), n - 1), 0).w, textureLoad(glyphAtlas, clamp(i0 + vec2i(1, 0), vec2i(0), n - 1), 0).w, t.x);
  let b = mix(textureLoad(glyphAtlas, clamp(i0 + vec2i(0, 1), vec2i(0), n - 1), 0).w, textureLoad(glyphAtlas, clamp(i0 + vec2i(1, 1), vec2i(0), n - 1), 0).w, t.x);
  return mix(a, b, t.y);
}
@group(1) @binding(0) var<uniform> I : Item;

// Textures (examples/cpu_raster Texture.hpp, sampled texel by texel so that
// wrap, border and filter rules are the reference's, not the GPU sampler's).
// Slots 0-3: base-colour stages (§18.4.3); 4 normal, 5 emissive, 6 specular,
// 7 occlusion, 8 ambient, 9 shininess.
struct Tex {
  size : vec2f, levels : u32, bound : u32,
  wrap : vec2u, mag : u32, minf : u32,       // x3d_boundary_mode, x3d_mag_filter, x3d_min_filter
  border : vec4f,
  channel : u32, aniso : f32, modeRGB : u32, modeA : u32,
  source : u32, func : u32, genMode : u32, kind : u32,   // kind 1: a §34 cube map
  factor : vec4f,
  gp0 : vec4f, gp1 : vec4f,                  // §18.4.8 generator parameters, defaults filled in
  gx0 : vec4f, gx1 : vec4f, gx2 : vec4f,     // generated_transform rows on (s, t, 1)
  m3d : mat4x4f,                             // texture3d_matrix on (s, t, r, 1)
  faces : array<vec4f, 6>,                   // cube faces in CubeFace order: atlas row, width, height, array layer + 1 (0: unbound)
  srgb : u32, pad0b : u32, pad1b : u32, pad2b : u32,   // srgb: decode colour texels (PhysicalMaterial)
};
struct Texs { t : array<Tex, ${SLOTS}>, stages : u32, pad0 : u32, pad1 : u32, pad2 : u32 };
@group(2) @binding(0) var<uniform> T : Texs;
${Array.from({ length: SLOTS }, (_, i) => `@group(2) @binding(${i + 1}) var t${i} : texture_2d_array<f32>;`).join('\n')}

fn load(slot : u32, p : vec2i, level : u32, layer : u32) -> vec4f {
  switch slot {
${Array.from({ length: SLOTS }, (_, i) => `    case ${i}u: { return textureLoad(t${i}, p, layer, level); }`).join('\n')}
    default: { return vec4f(1.0); }
  }
}
fn decode(c : vec4f) -> vec4f {                // Texture::srgbToLinear
  let lo = c.xyz / 12.92; let hi = pow((c.xyz + vec3f(0.055)) / 1.055, vec3f(2.4));
  return vec4f(select(hi, lo, c.xyz <= vec3f(0.04045)), c.w);
}
fn fetch(slot : u32, p : vec2i, level : u32, layer : u32) -> vec4f {
  // Texture::texel divides the byte by 255. Split 1/255 into high and low
  // parts to avoid a rounded reciprocal at MASK and captured shadow edges.
  let bytes = round(load(slot, p, level, layer) * 255.0);
  let c = bytes * (1.0 / 256.0) + bytes * (1.0 / 65280.0);
  return select(c, decode(c), T.t[slot].srgb != 0u);
}
fn levelSize(slot : u32, level : u32) -> vec2i {
  let s = vec2i(T.t[slot].size);
  return max(vec2i(1), vec2i(s.x >> level, s.y >> level));
}
// Integer wrap (Texture::wrapIndex); -1 marks a border read.
fn wrapIndex(x : i32, n : i32, m : u32) -> i32 {
  if (m == 1u) { return ((x % n) + n) % n; }
  if (m == 5u) { let p = 2 * n; let k = ((x % p) + p) % p; return select(p - 1 - k, k, k < n); }
  if (m == 3u) { return clamp(x, 0, n - 1); }
  if (x < 0 || x >= n) { return -1; }
  return x;
}
fn texel(slot : u32, level : u32, x : i32, y : i32) -> vec4f {
  let n = levelSize(slot, level); let w = T.t[slot].wrap;
  let ix = wrapIndex(x, n.x, w.x); let iy = wrapIndex(y, n.y, w.y);
  if (ix < 0 || iy < 0) { return T.t[slot].border; }
  return fetch(slot, vec2i(ix, iy), level, 0u);
}
// Coordinate into the mode's §18.4.9 Table 18.7 range (Texture::wrapf).
fn wrapf(c : f32, m : u32, n : i32) -> f32 {
  let half = 0.5 / f32(n);
  if (m == 1u) { return c - floor(c); }
  if (m == 5u) { let f = c - floor(c); let i = i32(floor(c)); return clamp(select(f, 1.0 - f, (i & 1) != 0), half, 1.0 - half); }
  if (m == 2u) { return clamp(c, 0.0, 1.0); }
  if (m == 3u) { return clamp(c, half, 1.0 - half); }
  if (m == 4u) { return clamp(c, -half, 1.0 + half); }
  return clamp(c, 0.0, 1.0);
}
fn nearestTexel(slot : u32, level : u32, fx : f32, fy : f32) -> vec4f {
  let n = levelSize(slot, level); let w = T.t[slot].wrap;
  var ix = i32(floor(fx + 0.5)); var iy = i32(floor(fy + 0.5));
  if (w.x == 2u && ix >= n.x) { ix = n.x - 1; }   // §18.2.3: CLAMP holds s = 1 on the last pixel
  if (w.y == 2u && iy >= n.y) { iy = n.y - 1; }
  return texel(slot, level, ix, iy);
}
fn bilinear(slot : u32, level : u32, fx : f32, fy : f32) -> vec4f {
  let x0 = i32(floor(fx)); let y0 = i32(floor(fy));
  let tx = fx - f32(x0); let ty = fy - f32(y0);
  let a = mix(texel(slot, level, x0, y0), texel(slot, level, x0 + 1, y0), tx);
  let b = mix(texel(slot, level, x0, y0 + 1), texel(slot, level, x0 + 1, y0 + 1), tx);
  return mix(a, b, ty);
}
fn at(slot : u32, level : u32, uv : vec2f, nearest : bool) -> vec4f {
  let n = levelSize(slot, level); let w = T.t[slot].wrap;
  let fx = wrapf(uv.x, w.x, n.x) * f32(n.x) - 0.5; let fy = wrapf(uv.y, w.y, n.y) * f32(n.y) - 0.5;
  if (nearest) { return nearestTexel(slot, level, fx, fy); }
  return bilinear(slot, level, fx, fy);
}
fn sampleMinified(slot : u32, uv : vec2f, lodIn : f32) -> vec4f {
  let f = T.t[slot].minf;
  let nearest = f == 5u || f == 6u || f == 7u || f == 8u;
  let mip = f == 3u || f == 4u || f == 6u || f == 7u;
  let linearMip = f == 3u || f == 6u;
  let extra = T.t[slot].levels - 1u;
  if (!mip || extra == 0u) { return at(slot, 0u, uv, nearest); }
  let lod = clamp(lodIn, 0.0, f32(extra));
  if (!linearMip) { return at(slot, u32(floor(lod + 0.5)), uv, nearest); }
  let low = u32(floor(lod));
  return mix(at(slot, low, uv, nearest), at(slot, min(low + 1u, extra), uv, nearest), lod - f32(low));
}
// Texture::sample(uv, dx, dy): magnification, or footprint-aware minification.
fn sampleTex(slot : u32, uv : vec2f, dx : vec2f, dy : vec2f) -> vec4f {
  if (T.t[slot].bound == 0u) { return vec4f(1.0); }
  let s = T.t[slot].size;
  let lx = sqrt(dx.x * dx.x * s.x * s.x + dx.y * dx.y * s.y * s.y);
  let ly = sqrt(dy.x * dy.x * s.x * s.x + dy.y * dy.y * s.y * s.y);
  let major = max(lx, ly); let minor = max(min(lx, ly), 1.0);
  if (major <= 1.0) { return at(slot, 0u, uv, T.t[slot].mag == 3u || T.t[slot].mag == 4u); }
  let taps = i32(ceil(min(major / minor, clamp(T.t[slot].aniso, 1.0, 16.0))));
  let lod = log2(max(major / f32(taps), 1.0));
  let axis = select(dy, dx, lx >= ly);
  var r = vec4f(0.0);
  for (var i = 0; i < taps; i++) { r += sampleMinified(slot, uv + axis * ((f32(i) + 0.5) / f32(taps) - 0.5), lod); }
  return r * (1.0 / f32(taps));
}
// §34 cube map: six faces stacked in one atlas, each clamped to its edge (Texture::sampleCube).
fn faceTexel(slot : u32, f : vec4f, x : i32, y : i32) -> vec4f {
  let w = i32(f.y); let h = i32(f.z);
  return fetch(slot, vec2i(clamp(x, 0, w - 1), clamp(y, 0, h - 1) + i32(f.x)), 0u, u32(f.w) - 1u);
}
fn cubeFaceUv(dir : vec3f) -> vec3f {
  let a = abs(dir);
  var face = 0u; var uv : vec2f;                 // Texture.hpp cubeFaceUv
  if (a.z >= a.x && a.z >= a.y) {
    let u = dir.x / a.z; let v = dir.y / a.z;
    if (dir.z < 0.0) { face = 0u; uv = vec2f(u, v); } else { face = 1u; uv = vec2f(-u, v); }
  } else if (a.x >= a.y) {
    let u = -dir.z / a.x; let v = dir.y / a.x;
    if (dir.x > 0.0) { face = 2u; uv = vec2f(-u, v); } else { face = 3u; uv = vec2f(u, v); }
  } else {
    let u = dir.x / a.y; let v = -dir.z / a.y;
    if (dir.y > 0.0) { face = 4u; uv = vec2f(u, -v); } else { face = 5u; uv = vec2f(u, v); }
  }
  return vec3f(uv * 0.5 + vec2f(0.5), f32(face));
}
fn sampleCube(slot : u32, dir : vec3f) -> vec4f {
  if (T.t[slot].bound == 0u || all(dir == vec3f(0.0))) { return vec4f(1.0); }
  let lookup = cubeFaceUv(dir);
  let uv = lookup.xy;
  let f = T.t[slot].faces[u32(lookup.z)];
  if (f.w == 0.0) { return vec4f(1.0); }
  let n = vec2f(f.y, f.z); let half = vec2f(0.5) / n;
  let p = clamp(uv, half, vec2f(1.0) - half) * n - vec2f(0.5);
  let mag = T.t[slot].mag;
  if (mag == 3u || mag == 4u) { return faceTexel(slot, f, i32(floor(p.x + 0.5)), i32(floor(p.y + 0.5))); }
  let x0 = i32(floor(p.x)); let y0 = i32(floor(p.y)); let t = p - floor(p);
  // Texture::lerp uses a + (b - a) * t. The order matters at half-byte steps.
  let lo = faceTexel(slot, f, x0, y0); let hi = faceTexel(slot, f, x0, y0 + 1);
  let a = lo + (faceTexel(slot, f, x0 + 1, y0) - lo) * t.x;
  let b = hi + (faceTexel(slot, f, x0 + 1, y0 + 1) - hi) * t.x;
  return a + (b - a) * t.y;
}
// §33 3D texture: slices stacked in one atlas (faces[0] = width, height, depth, bound;
// faces[1] = repeat s, t, r, nearest). Texture3D.hpp sampleVolume after texture3d_matrix.
fn volTexel(slot : u32, i : vec3i) -> vec4f {
  let d = vec3i(T.t[slot].faces[0].xyz); let r = T.t[slot].faces[1];
  var j = i;
  for (var a = 0; a < 3; a++) {
    if (r[a] != 0.0) { j[a] = ((i[a] % d[a]) + d[a]) % d[a]; } else { j[a] = clamp(i[a], 0, d[a] - 1); }
  }
  return load(slot, vec2i(j.x, j.y + j.z * d.y), 0u, 0u);
}
fn sample3D(slot : u32, strIn : vec3f) -> vec4f {
  if (T.t[slot].bound == 0u) { return vec4f(1.0); }
  let m = T.t[slot].m3d * vec4f(strIn, 1.0);
  let st = m.xyz / select(1.0, m.w, m.w != 0.0);
  let d = T.t[slot].faces[0].xyz; let r = T.t[slot].faces[1];
  var c : vec3f;
  for (var a = 0; a < 3; a++) {
    let x = st[a];
    if (x != x || abs(x) > 3.4e38) { c[a] = 0.0; } else if (r[a] != 0.0) { c[a] = x - floor(x); } else { c[a] = clamp(x, -1.0, 2.0); }
  }
  if (r.w != 0.0) { let o = volTexel(slot, vec3i(floor(c * d))); return select(o, decode(o), T.t[slot].srgb != 0u); }
  let u = c * d - vec3f(0.5); let i0 = vec3i(floor(u)); let f = u - floor(u);
  var out = vec4f(0.0);
  for (var k = 0; k < 8; k++) {
    let b = vec3i(k & 1, (k >> 1) & 1, (k >> 2) & 1);
    let w = select(1.0 - f.x, f.x, b.x == 1) * select(1.0 - f.y, f.y, b.y == 1) * select(1.0 - f.z, f.z, b.z == 1);
    out += volTexel(slot, i0 + b) * w;
  }
  return select(out, decode(out), T.t[slot].srgb != 0u);
}
// Deterministic gradient noise (MaterialShader perlinNoise; Table 18.6 names no seed).
fn perlinGrad(a : i32, b : i32, c : i32, dx : f32, dy : f32, dz : f32, seed : u32) -> f32 {
  var h = ((u32(a) & 255u) * 374761393u) ^ ((u32(b) & 255u) * 668265263u) ^ ((u32(c) & 255u) * 2246822519u) ^ seed;
  h = (h ^ (h >> 13u)) * 1274126177u;
  h = (h ^ (h >> 16u)) & 15u;
  let u = select(dy, dx, h < 8u);
  let v = select(select(dz, dx, h == 12u || h == 14u), dy, h < 4u);
  return select(u, -u, (h & 1u) != 0u) + select(v, -v, (h & 2u) != 0u);
}
fn perlinNoise(p : vec3f, seed : u32) -> f32 {
  let i = vec3i(floor(p % vec3f(256.0)));
  let q = p - floor(p);
  let fd = q * q * q * (q * (q * 6.0 - vec3f(15.0)) + vec3f(10.0));
  var a : array<f32, 2>;
  for (var k = 0; k < 2; k++) {
    var b : array<f32, 2>;
    for (var j = 0; j < 2; j++) {
      b[j] = mix(perlinGrad(i.x, i.y + j, i.z + k, q.x, q.y - f32(j), q.z - f32(k), seed),
                 perlinGrad(i.x + 1, i.y + j, i.z + k, q.x - 1.0, q.y - f32(j), q.z - f32(k), seed), fd.x);
    }
    a[k] = mix(b[0], b[1], fd.y);
  }
  return mix(a[0], a[1], fd.z);
}
// §18.4.8 Table 18.6 (MaterialShader texCoordGenVec).
fn genVec(mode : u32, slot : u32, pe : vec3f, ne : vec3f, pl : vec3f, nlIn : vec3f, front : bool) -> vec3f {
  let n = select(-normalize(ne), normalize(ne), front);
  let nl = select(-normalize(nlIn), normalize(nlIn), front);
  let g0 = T.t[slot].gp0; let g1 = T.t[slot].gp1;
  switch mode {
    case 5u: { return nl * 0.5 + vec3f(0.5); }
    case 6u: { return pl; }
    case 8u, 9u: {
      let p = select(pe, pl, mode == 8u) * g0.xyz + vec3f(g0.w, g1.x, g1.y);
      return vec3f(perlinNoise(p, 0u), perlinNoise(p, 1013u), perlinNoise(p, 2026u));
    }
    case 10u, 11u: {
      let local = mode == 11u;
      let incident = normalize(select(pe, pl - g0.yzw, local));
      let nn = -select(n, nl, local);
      let eta = g0.x; let d = dot(nn, incident);
      let k = 1.0 - eta * eta * (1.0 - d * d);
      if (k < 0.0) { return vec3f(0.0); }
      return incident * eta - nn * (eta * d + sqrt(k));
    }
    case 2u: { return n; }
    case 3u, 7u: { return pe; }
    case 4u: {
      // glsl::normalize divides by length. A reciprocal multiply can move a
      // filtered reflection across an 8-bit rounding boundary.
      return reflect(pe / max(length(pe), 1e-12), ne / max(length(ne), 1e-12));
    }
    default: { return n * 0.5 + vec3f(0.5); }
  }
}
fn transformUv(slot : u32, uv : vec2f) -> vec2f {
  let s = vec3f(uv, 1.0);
  let w = dot(T.t[slot].gx2.xyz, s);
  return vec2f(dot(T.t[slot].gx0.xyz, s), dot(T.t[slot].gx1.xyz, s)) / select(1.0, w, w != 0.0);
}
fn genUv(slot : u32, pe : vec3f, ne : vec3f, pl : vec3f, nl : vec3f, front : bool) -> vec2f {
  return transformUv(slot, genVec(T.t[slot].genMode, slot, pe, ne, pl, nl, front).xy);
}
fn eyeSpaceGen(mode : u32) -> bool { return mode == 2u || mode == 3u || mode == 4u || mode == 7u || mode == 9u || mode == 10u; }

fn projTexel(P : Projector, x : i32, y : i32) -> vec4f {
  let n = vec2i(P.region.yz);
  let ix = wrapIndex(x, n.x, P.wrap.x); let iy = wrapIndex(y, n.y, P.wrap.y);
  if (ix < 0 || iy < 0) { return P.border; }
  return textureLoad(projectorAtlas, vec2i(ix, iy + i32(P.region.x)), 0);
}
// The projected rgb x alpha at a world point (white when unresolved); false outside the volume.
fn projected(P : Projector, world : vec3f, rgb : ptr<function, vec3f>) -> bool {
  let e = P.view * vec4f(world, 1.0);
  let d = -e.z;
  if (select(d <= 0.0, d < 0.0, P.parallel != 0u)) { return false; }
  if (P.near > 0.0 && d < P.near) { return false; }
  if (P.far > 0.0 && d > P.far) { return false; }
  let c = P.proj * e;
  if (c.w <= 0.0 || c.x < -c.w || c.x > c.w || c.y < -c.w || c.y > c.w) { return false; }
  if (P.region.w == 0.0) { *rgb = vec3f(1.0); return true; }
  let st = c.xy / c.w * 0.5 + vec2f(0.5);
  let n = vec2i(P.region.yz);
  let fx = wrapf(st.x, P.wrap.x, n.x) * f32(n.x) - 0.5; let fy = wrapf(st.y, P.wrap.y, n.y) * f32(n.y) - 0.5;
  var t : vec4f;
  if (P.mag == 3u || P.mag == 4u) {
    var ix = i32(floor(fx + 0.5)); var iy = i32(floor(fy + 0.5));
    if (P.wrap.x == 2u && ix >= n.x) { ix = n.x - 1; }
    if (P.wrap.y == 2u && iy >= n.y) { iy = n.y - 1; }
    t = projTexel(P, ix, iy);
  } else {
    let x0 = i32(floor(fx)); let y0 = i32(floor(fy)); let tx = fx - f32(x0); let ty = fy - f32(y0);
    t = mix(mix(projTexel(P, x0, y0), projTexel(P, x0 + 1, y0), tx), mix(projTexel(P, x0, y0 + 1), projTexel(P, x0 + 1, y0 + 1), tx), ty);
  }
  *rgb = t.xyz * t.w;
  return true;
}

// §18.4.3 MultiTexture stage operator (MaterialShader multiCombine).
fn combine(mode : u32, func : u32, a1 : vec4f, a2 : vec4f, diffuseAlpha : f32, factorAlpha : f32) -> vec4f {
  var r : vec4f;
  switch mode {
    case 1u: { r = a2; }
    case 2u: { r = a1; }
    case 3u: { r = a2; }
    case 4u: { r = a1 * a2 * 2.0; }
    case 5u: { r = a1 * a2 * 4.0; }
    case 6u: { r = a1 + a2; }
    case 7u: { r = a1 + a2 - vec4f(0.5); }
    case 8u: { r = (a1 + a2 - vec4f(0.5)) * 2.0; }
    case 9u: { r = a1 - a2; }
    case 10u: { r = a1 + a2 - a1 * a2; }
    case 11u, 12u, 13u, 14u: {
      var al = a2.w;
      if (mode == 11u) { al = diffuseAlpha; } else if (mode == 12u) { al = a1.w; } else if (mode == 13u) { al = factorAlpha; }
      r = a1 * al + a2 * (1.0 - al);
    }
    case 15u: { r = vec4f(a1.xyz + a2.xyz * a1.w, a1.w * a2.w); }
    case 16u: { r = vec4f(a1.xyz + a2.xyz * (1.0 - a1.w), a1.w * a2.w); }
    case 17u: { r = vec4f((vec3f(1.0) - a1.xyz) * a2.xyz + vec3f(a1.w), a1.w * a2.w); }
    case 18u: { r = vec4f(dot(a1.xyz * 2.0 - vec3f(1.0), a2.xyz * 2.0 - vec3f(1.0))); }
    default: { r = a1 * a2; }
  }
  if (func == 1u) { r = vec4f(1.0) - r; } else if (func == 2u) { r = vec4f(r.w); }
  return clamp(r, vec4f(0.0), vec4f(1.0));
}

struct VOut {
  @builtin(position) clip : vec4f,
  @location(0) posEye : vec3f,
  @location(1) normalEye : vec3f,
  @location(2) color : vec4f,
  @location(3) posWorld : vec3f,
  @location(4) fogDepth : f32,
  @location(5) uv01 : vec4f,          // texture coordinate sets 0 and 1
  @location(6) uv23 : vec4f,          // sets 2 and 3
  @location(7) posLocal : vec3f,
  @location(8) normalLocal : vec3f,
  @location(9) tc3 : vec3f,           // authored TextureCoordinate3D/4D
};

fn eyeNormal(n : vec3f) -> vec3f {
  let world = (I.normalModel * vec4f(n, 0.0)).xyz;
  if (environmentLighting || shadowPass) { return transpose(F.eyeToWorld) * world; }
  return (F.view * vec4f(world, 0.0)).xyz;
}
// Fully covered opaque casters need only position and fixed-function depth.
@vertex fn vsDepth(@location(0) p : vec3f) -> @builtin(position) vec4f {
  return (F.proj * (F.view * I.model)) * vec4f(p, 1.0);
}
@vertex fn vs(@location(0) p : vec3f, @location(1) n : vec3f, @location(2) c : vec4f,
              @location(3) fd : f32, @location(4) uv01 : vec4f, @location(5) uv23 : vec4f,
              @location(6) tc3 : vec3f) -> VOut {
  return triangleVertex(p, n, c, fd, uv01, uv23, tc3);
}
fn triangleVertex(p : vec3f, n : vec3f, c : vec4f, fd : f32, uv01 : vec4f, uv23 : vec4f, tc3 : vec3f) -> VOut {
  var o : VOut;
  o.uv01 = uv01; o.uv23 = uv23; o.posLocal = p; o.normalLocal = n; o.tc3 = tc3;
  let world = I.model * vec4f(p, 1.0);
  o.posWorld = world.xyz;
  o.fogDepth = fd;
  if (shadowPass || F.splatDepth != 0u) {
    let mv = F.view * I.model;
    o.clip = (F.proj * mv) * vec4f(p, 1.0);
    o.posEye = (mv * vec4f(p, 1.0)).xyz;
  } else {
    let eye = F.view * world;
    o.clip = F.proj * eye;
    o.posEye = eye.xyz;
  }
  o.normalEye = eyeNormal(n);
  o.color = c;
  return o;
}

${SPOT_ANGLE}
// §17.2.2.3 attenuation and §17.4.3 spot factor; false when the light misses.
fn resolveLight(L : Light, posEye : vec3f, Lout : ptr<function, vec3f>, att : ptr<function, f32>) -> bool {
  if (L.kind == 0.0) {
    *Lout = select(vec3f(0.0), normalize(-L.dir), length(L.dir) > 1e-12);
    *att = 1.0;
    return true;
  }
  let toLight = L.pos - posEye;
  let dist = length(toLight);
  *Lout = select(vec3f(0.0, 0.0, 1.0), toLight * (1.0 / dist), dist > 1e-6);
  let fromLight = L.eyeToFalloff * -toLight;
  let d = length(fromLight);
  if (d > L.radius) { return false; }
  *att = 1.0 / max(L.atten.x + L.atten.y * d + L.atten.z * d * d, 1.0);
  if (L.kind == 2.0 && d > 0.0) {
    let ang = spotAngle(L.eyeToFalloff * L.dir, fromLight, d);
    if (ang >= L.cutoff) { return false; }
    if (ang > L.beam && L.cutoff > L.beam) { *att *= (L.cutoff - ang) / (L.cutoff - L.beam); }
  }
  return true;
}

// First face in the closed clip volume wins, including at cube seams. The
// receiver moves one texel along its unit normal, then the 3 x 3 texel block
// around its texel votes (ShadowMap.hpp occlusion).
fn visibility(first : u32, count : u32, intensity : f32, posEye : vec3f, normalEye : vec3f) -> f32 {
  for (var i = first; i < first + count; i++) {
    let M = F.shadowClip[i];
    var c = M * vec4f(posEye, 1.0);
    if (!(c.w > 0.0 && all(abs(c.xy) <= c.ww) && c.z >= 0.0 && c.z <= c.w)) { continue; }
    let texelSize = 2.0 * c.w / (${SHADOW_SIDE}.0 * length(vec3f(M[0].x, M[1].x, M[2].x)));
    let n = length(normalEye);
    if (n > 0.5 && n < 2.0) {
      c = M * vec4f(posEye + normalEye * texelSize, 1.0);
      if (!(c.w > 0.0)) { return 1.0; }
    }
    let uv = vec2f(0.5) + vec2f(0.5, -0.5) * (c.xy / c.w);
    let texel = clamp(vec2i(floor(uv * ${SHADOW_SIDE}.0)), vec2i(0), vec2i(${SHADOW_SIDE - 1}));
    let z = c.z / c.w - 0x1p-20;
    var hits = 0u;
    for (var dy = -1; dy <= 1; dy++) {
      for (var dx = -1; dx <= 1; dx++) {
        let t = clamp(texel + vec2i(dx, dy), vec2i(0), vec2i(${SHADOW_SIDE - 1}));
        if (z > textureLoad(shadowDepth, t, i, 0)) { hits++; }
      }
    }
    return 1.0 - intensity * (f32(hits) * (1.0 / 9.0));
  }
  return 1.0;
}

// §42.3.1: offset the ray in layer-diagonal units. Only a perspective
// projector has an endpoint. Projector near/far planes clip receivers only.
fn projectorVisibility(P : Projector, posEye : vec3f, dir : vec3f, dist : f32) -> f32 {
  const epsilon = 1e-5;
  let origin = posEye * P.inverseScale + dir * epsilon;
  let limit = dist * P.inverseScale - epsilon;
  for (var i = 0u; i < arrayLength(&projectorTriangles); i++) {
    // Intersect.hpp rayTriangleBary: two-sided, with a relative determinant
    // threshold of four times binary64 epsilon (2^-50).
    let tri = projectorTriangles[i];
    let e1 = tri.b - tri.a; let e2 = tri.c - tri.a;
    let p = cross(dir, e2);
    let det = dot(e1, p);
    if (abs(det) <= 0x1p-50 * dot(abs(e1), abs(p))) { continue; }
    let tv = origin - tri.a;
    let q = cross(tv, e1);
    let b = dot(tv, p) / det; let c = dot(dir, q) / det;
    let hit = dot(e2, q) / det;
    if (b >= 0.0 && c >= 0.0 && b + c <= 1.0 && hit > epsilon && (P.parallel != 0u || hit < limit)) {
      return 1.0 - P.shadowIntensity;
    }
  }
  return 1.0;
}

struct Surface {
  N : vec3f, V : vec3f, base : vec3f, ambient : vec3f, specCol : vec3f, expo : f32,
  physical : bool, NdV : f32, F0 : vec3f, diffColor : vec3f, alpha2 : f32,
};
const PI = 3.14159265358979323846;
// One light's contribution: direct = its colour x intensity x attenuation, amb = colour x ambientIntensity x attenuation.
fn lightTerm(S : Surface, L : vec3f, direct : vec3f, amb : vec3f) -> vec3f {
  if (S.physical) {
    var r = S.diffColor * amb;
    let NdL = max(dot(S.N, L), 0.0);
    if (NdL <= 0.0 || S.NdV <= 0.0) { return r; }
    // Match glsl::normalize's division. A rounded inverse length can
    // move a GGX highlight across an 8-bit colour boundary.
    let h = L + S.V;
    let len = length(h);
    let H = select(vec3f(0.0), h / len, len > 1e-12);
    let NdH = max(dot(S.N, H), 0.0); let VdH = max(dot(S.V, H), 0.0);
    let den = NdH * NdH * (S.alpha2 - 1.0) + 1.0;
    let D = S.alpha2 / (PI * den * den);
    let GV = NdL * sqrt(S.NdV * S.NdV * (1.0 - S.alpha2) + S.alpha2);
    let GL = S.NdV * sqrt(NdL * NdL * (1.0 - S.alpha2) + S.alpha2);
    let Vis = 0.5 / max(GV + GL, 1e-5);
    let f = 1.0 - VdH; let grazing = f * f * f * f * f;
    let F = S.F0 + (vec3f(1.0) - S.F0) * grazing;
    let diffuse = S.diffColor * (0.96 * (1.0 - grazing) / PI);
    return r + (diffuse + D * Vis * F) * direct * NdL;
  }
  var r = S.ambient * amb + S.base * direct * max(dot(S.N, L), 0.0);
  let H = L + S.V;
  let hl = length(H);
  let ndh = select(0.0, max(dot(S.N, H) / hl, 0.0), hl > 1e-6);
  return r + S.specCol * direct * select(1.0, pow(ndh, S.expo), S.expo > 0.0);
}
fn linearToSRGB(c : vec3f) -> vec3f {
  let hi = 1.055 * pow(clamp(c, vec3f(0.0), vec3f(1.0)), vec3f(1.0 / 2.4)) - vec3f(0.055);
  return select(hi, c * 12.92, c < vec3f(0.0031308));
}

${SH_BASIS}
fn irradiance(i : u32, direction : vec3f) -> vec3f {
  let len = length(direction);
  let basis = shBasis(select(vec3f(0.0), direction / len, len > 1e-12));
  var e = vec3f(0.0);
  for (var k = 0u; k < 9u; k++) { e += environment[i].sh[k].xyz * basis[k]; }
  return max(e, vec3f(0.0));
}
fn envTexel(p : vec2i, layer : i32, physical : bool) -> vec3f {
  let c = textureLoad(specularAtlas, p, layer, 0);
  return select(c.xyz, decode(c).xyz, physical);
}
fn envSpecular(i : u32, direction : vec3f, physical : bool) -> vec3f {
  if (all(direction == vec3f(0.0))) { return vec3f(1.0); }
  let lookup = cubeFaceUv(direction);
  let face = u32(lookup.z);
  let size = vec2i(environment[i].faceSize[face]);
  if (size.x == 0) { return vec3f(1.0); }
  let half = vec2f(0.5) / vec2f(size);
  let p = clamp(lookup.xy, half, vec2f(1.0) - half) * vec2f(size) - 0.5;
  let region = environment[i].region;
  let offset = vec2i(0, i32(region.x));
  let layer = i32(region.y + face);
  if ((environment[i].nearestMask & (1u << face)) != 0u) {
    return envTexel(vec2i(floor(p + 0.5)) + offset, layer, physical);
  }
  let lo = max(vec2i(floor(p)), vec2i(0)) + offset;
  let hi = min(vec2i(floor(p)) + 1, size - 1) + offset;
  let t = fract(p);
  let c00 = envTexel(lo, layer, physical);
  let c01 = envTexel(vec2i(lo.x, hi.y), layer, physical);
  let a = c00 + (envTexel(vec2i(hi.x, lo.y), layer, physical) - c00) * t.x;
  let b = c01 + (envTexel(hi, layer, physical) - c01) * t.x;
  return a + (b - a) * t.y;
}
fn envBRDF(F0 : vec3f, roughness : f32, NdV : f32) -> vec3f {
  let r = vec4f(-1.0, -0.0275, -0.572, 0.022) * roughness + vec4f(1.0, 0.0425, 1.04, -0.04);
  let a = min(r.x*r.x, exp2(-9.28*NdV)) * r.x + r.y;
  return F0 * (-1.04*a + r.z) + (1.04*a + r.w);
}
fn environmentTerm(i : u32, S : Surface, roughness : f32, N : vec3f, R : vec3f) -> vec3f {
  let rotation = transpose(environment[i].environmentToWorld);
  let localR = rotation * R;
  let worldSH = environment[i].diffuseWorld != 0u;
  let diffuse = irradiance(i, select(rotation * N, N, worldSH));
  let hasSpecular = environment[i].hasSpecular != 0u;
  var specular = vec3f(0.0);
  if (hasSpecular) {
    specular = envSpecular(i, select(localR, R, environment[i].specularWorld != 0u), S.physical);
  }
  let direct = environment[i].direct;
  let ambient = environment[i].ambient;
  if (S.physical) {
    var radiance = irradiance(i, select(localR, R, worldSH));
    if (hasSpecular) { radiance = specular + (radiance - specular) * roughness; }
    return S.diffColor * ambient + (S.diffColor * diffuse + radiance * envBRDF(S.F0, roughness, S.NdV)) * direct;
  }
  return S.ambient * ambient + S.base * linearToSRGB(diffuse) * direct + S.specCol * specular * direct;
}

// Rasterizer::stamp: a square of whole pixels centred on each rounded DDA step or point.
override wideLine : bool = false;
@group(3) @binding(0) var<storage, read> verts : array<f32>;
@group(3) @binding(1) var<storage, read> indices : array<u32>;
// §12.4.4 linetype: (linetype, run unit, then each segment's pattern offset in pixels), as Rasterizer drawLines
// carries the pattern along a chain of segments; linetype 1 draws solid.
@group(3) @binding(2) var<storage, read> dash : array<f32>;
// Rasterizer linetypeOn: Table 12.3 runs in units of the line width.
fn linetypeOn(lt : u32, along : f32, unit : f32) -> bool {
  var runs = array<f32, 6>(0.0, 0.0, 0.0, 0.0, 0.0, 0.0); var n = 0;
  switch lt {
    case 2u: { runs = array<f32, 6>(8.0, 4.0, 0.0, 0.0, 0.0, 0.0); n = 2; }
    case 3u: { runs = array<f32, 6>(2.0, 3.0, 0.0, 0.0, 0.0, 0.0); n = 2; }
    case 4u: { runs = array<f32, 6>(8.0, 3.0, 2.0, 3.0, 0.0, 0.0); n = 4; }
    case 5u: { runs = array<f32, 6>(8.0, 3.0, 2.0, 3.0, 2.0, 3.0); n = 6; }
    default: { return true; }
  }
  var period = 0.0;
  for (var i = 0; i < n; i++) { period += runs[i] * unit; }
  var at = max(0.0, along) - floor(max(0.0, along) / period) * period;
  for (var i = 0; i < n; i++) {
    if (at < runs[i] * unit) { return i % 2 == 0; }
    at -= runs[i] * unit;
  }
  return true;
}
struct Prim { clip : vec4f, posEye : vec3f, normalEye : vec3f, color : vec4f, fog : f32, world : vec3f };
fn primVertex(i : u32) -> Prim {
  let o = i * ${STRIDE}u;
  let p = vec3f(verts[o], verts[o + 1u], verts[o + 2u]);
  let n = vec3f(verts[o + 3u], verts[o + 4u], verts[o + 5u]);
  var r : Prim;
  let world = I.model * vec4f(p, 1.0);
  let eye = F.view * world;
  r.world = world.xyz; r.posEye = eye.xyz; r.clip = F.proj * eye;
  r.normalEye = eyeNormal(n);
  r.color = vec4f(verts[o + 6u], verts[o + 7u], verts[o + 8u], verts[o + 9u]);
  r.fog = verts[o + 10u];
  return r;
}
fn lround(x : f32) -> f32 { return select(-floor(-x + 0.5), floor(x + 0.5), x >= 0.0); }
fn screen(c : vec4f) -> vec3f { let n = c.xyz * (1.0 / c.w); return vec3f((n.xy * 0.5 + vec2f(0.5)) * F.viewport, n.z); }
fn primOut(px : vec2f, z : f32, a : Prim, b : Prim, t : f32) -> VOut {
  var o : VOut;
  o.clip = vec4f(px / F.viewport * 2.0 - vec2f(1.0), z, 1.0);
  o.posEye = mix(a.posEye, b.posEye, t); o.normalEye = mix(a.normalEye, b.normalEye, t);
  o.color = mix(a.color, b.color, t); o.fogDepth = mix(a.fog, b.fog, t); o.posWorld = mix(a.world, b.world, t);
  o.normalLocal = vec3f(0.0, 0.0, 1.0);
  return o;
}
fn culled() -> VOut { var o : VOut; o.clip = vec4f(2.0, 2.0, 2.0, 1.0); return o; }
fn lerpPrim(a : Prim, b : Prim, t : f32) -> Prim {
  var r : Prim;
  r.clip = mix(a.clip, b.clip, t); r.posEye = mix(a.posEye, b.posEye, t); r.normalEye = mix(a.normalEye, b.normalEye, t);
  r.color = mix(a.color, b.color, t); r.fog = mix(a.fog, b.fog, t); r.world = mix(a.world, b.world, t);
  return r;
}
fn stampSide(size : f32) -> f32 {
  return floor(clamp(size, 1.0, 2.0 * max(F.viewport.x, F.viewport.y) + 1.0) + 0.5);
}
fn corner(i : u32) -> vec2f { return vec2f(f32(i & 1u), f32(i >> 1u)); }

@vertex fn vsLine(@builtin(vertex_index) vertex : u32, @builtin(instance_index) seg : u32) -> VOut {
  let a = primVertex(indices[2u * seg]); let b = primVertex(indices[2u * seg + 1u]);
  var enter = 0.0; var leave = 1.0;
  for (var k = 0; k < 6; k++) {                 // x, y against w; z against [0, w]
    var da : f32; var db : f32;
    let axis = k / 2; let sg = select(-1.0, 1.0, (k & 1) == 1);
    if (axis < 2) { da = a.clip.w + sg * a.clip[axis]; db = b.clip.w + sg * b.clip[axis]; }
    else if (sg < 0.0) { da = a.clip.z; db = b.clip.z; }
    else { da = a.clip.w - a.clip.z; db = b.clip.w - b.clip.z; }
    if (da < 0.0 && db < 0.0) { leave = -1.0; }
    else if (da < 0.0) { enter = max(enter, da / (da - db)); }
    else if (db < 0.0) { leave = min(leave, da / (da - db)); }
  }
  if (enter > leave) { return culled(); }
  let fa = lerpPrim(a, b, enter); let fb = lerpPrim(a, b, leave);
  if (!(fa.clip.w > 0.0 && fb.clip.w > 0.0)) { return culled(); }
  let sa = screen(fa.clip); let sb = screen(fb.clip);
  let steps = max(1u, u32(ceil(max(abs(sb.x - sa.x), abs(sb.y - sa.y)))));
  let step = select(vertex, vertex / 6u, wideLine);
  if (step > steps) { return culled(); }
  let t = f32(step) / f32(steps);
  let lt = u32(dash[0]);
  if (lt > 1u && !linetypeOn(lt, dash[2u + seg] + t * length(sb.xy - sa.xy), dash[1])) { return culled(); }
  let pz = sa.z + (sb.z - sa.z) * t;
  if (pz <= 0.0 || pz > 1.0) { return culled(); }
  let centre = vec2f(lround(sa.x + (sb.x - sa.x) * t), lround(sa.y + (sb.y - sa.y) * t));
  var px = centre + 0.5;
  if (wideLine) {
    let side = stampSide(I.lineWidth);
    let corners = array<u32, 6>(0, 1, 2, 2, 1, 3);
    px = centre - floor(side * 0.5) + corner(corners[vertex % 6u]) * side;
  }
  return primOut(px, pz, fa, fb, t);
}
@vertex fn vsPoint(@builtin(vertex_index) vertex : u32, @builtin(instance_index) i : u32) -> VOut {
  let a = primVertex(indices[i]);
  let c = a.clip;
  if (!(c.w > 0.0) || abs(c.x) > c.w || abs(c.y) > c.w) { return culled(); }
  let s = screen(c);
  if (s.z <= 0.0 || s.z > 1.0) { return culled(); }
  let d = length(a.posEye);
  let att = I.pointAttenuation;
  let denom = att.x + att.y * d + att.z * d * d;
  var size = I.pointMax;
  if (denom > 0.0) {
    let scaled = I.pointScale / denom;
    size = select(min(scaled, I.pointMax), I.pointMin, scaled < I.pointMin);
  }
  if (!(size > 0.0)) { return culled(); }
  let side = stampSide(size);
  let lower = vec2f(lround(s.x), lround(s.y)) - floor(side * 0.5);
  var o = primOut(lower + corner(vertex) * side, s.z, a, a, 0.0);
  // Constant across both triangles, including when a viewport clips the footprint.
  if (I.pointSprite != 0u) { o.uv01 = vec4f(lower + F.origin, 1.0 / side, 0.0); }
  return o;
}

// §24.4.2 fog; §24.4.3 an authored FogCoordinate depth replaces the distance.
fn applyFog(c : vec3f, posEye : vec3f, fogDepth : f32) -> vec3f {
  let V = I.fogRange;
  if (I.fogType == 0.0 || V <= 0.0) { return c; }
  if (fogDepth >= 0.0) { return mix(c, I.fogColor, min(fogDepth, 1.0)); }
  let d = length(posEye);
  var f = 0.0;
  if (d < V) { f = select((V - d) / V, exp(-d / (V - d)), I.fogType == 2.0); }
  return c * f + I.fogColor * (1.0 - f);
}

fn shade(v : VOut, front : bool, sprite : bool) -> vec4f {
  for (var k = 0u; k < I.clipCount; k++) {       // §11.4.1 ClipPlane
    if (dot(I.clip[k], vec4f(v.posWorld, 1.0)) < 0.0) { discard; }
  }
  if (I.glyph != 0u && glyphCoverage(v.uv23.zw) < 0.5) { discard; }
  if (shadowPass && I.alphaMode != 2u) { return vec4f(0.0); }
  // Coordinates and their screen derivatives, in uniform control flow.
  let ddx01 = dpdxFine(v.uv01); let ddy01 = dpdyFine(v.uv01); let ddx23 = dpdxFine(v.uv23); let ddy23 = dpdyFine(v.uv23);
  let dPx = dpdxFine(v.posEye); let dPy = dpdyFine(v.posEye);
  var uvs = array<vec2f, 4>(v.uv01.xy, v.uv01.zw, v.uv23.xy, v.uv23.zw);
  var dxs = array<vec2f, 4>(ddx01.xy, ddx01.zw, ddx23.xy, ddx23.zw);
  var dys = array<vec2f, 4>(ddy01.xy, ddy01.zw, ddy23.xy, ddy23.zw);
  if (sprite) {
    let pixel = vec2f(v.clip.x, f32(I.framebufferHeight) - v.clip.y);
    let step = v.uv01.z;
    for (var k = 0u; k < 4u; k++) {
      uvs[k] = (pixel - v.uv01.xy) * step;
      dxs[k] = vec2f(step, 0.0); dys[k] = vec2f(0.0, step);
    }
  }
  let dNx = dpdxFine(v.normalEye); let dNy = dpdyFine(v.normalEye);
  let dLx = dpdxFine(v.posLocal); let dLy = dpdyFine(v.posLocal);
  let dMx = dpdxFine(v.normalLocal); let dMy = dpdyFine(v.normalLocal);
  var eyeToWorld = transpose(mat3x3f(F.view[0].xyz, F.view[1].xyz, F.view[2].xyz));
  if (shadowPass) { eyeToWorld = F.eyeToWorld; }
  var texels : array<vec4f, ${SLOTS}>;
  for (var k = 0u; k < ${SLOTS}u; k++) {
    let c = min(T.t[k].channel, 3u);
    let mode = T.t[k].genMode;
    if (T.t[k].kind == 1u) {                       // Texture3D.hpp cubeLookupDirection
      var d : vec3f;
      if (mode != 0u) {
        d = genVec(mode, k, v.posEye, v.normalEye, v.posLocal, v.normalLocal, front);
        if (eyeSpaceGen(mode)) { d = eyeToWorld * d; }
      } else if (I.hasTc3 == 1u) { d = v.tc3; }
      else { d = eyeToWorld * genVec(4u, k, v.posEye, v.normalEye, v.posLocal, v.normalLocal, front); }
      let m = T.t[k].m3d * vec4f(d, 1.0);
      texels[k] = sampleCube(k, m.xyz / select(1.0, m.w, m.w != 0.0));
    } else if (T.t[k].kind == 2u) {                // MaterialShader volumeTextureCoordinate
      var str = vec3f(uvs[c], 0.0);
      if (I.hasTc3 != 0u) { str = v.tc3; }
      else if (mode != 0u) { str = vec3f(genUv(k, v.posEye, v.normalEye, v.posLocal, v.normalLocal, front), 0.0); }
      texels[k] = sample3D(k, str);
    } else {                                       // MaterialShader textureCoordinates
      var uv = uvs[c]; var ux = dxs[c]; var uy = dys[c];
      if (sprite) {
        uv = transformUv(k, uvs[c]);
        ux = transformUv(k, uvs[c] + ux) - uv;
        uy = transformUv(k, uvs[c] + uy) - uv;
      } else if (mode != 0u) {
        uv = genUv(k, v.posEye, v.normalEye, v.posLocal, v.normalLocal, front);
        ux = genUv(k, v.posEye + dPx, v.normalEye + dNx, v.posLocal + dLx, v.normalLocal + dMx, front) - uv;
        uy = genUv(k, v.posEye + dPy, v.normalEye + dNy, v.posLocal + dLy, v.normalLocal + dMy, front) - uv;
      }
      texels[k] = sampleTex(k, uv, ux, uy);
    }
  }

  // A glyph quad draws where its atlas cell has ink: the material colour, or the textured material.
  if (!shadowPass && I.glyph != 0u && I.glyphTextured == 0u) { return I.ink; }
  var m = I.material;
  if (!front && I.hasBack != 0u) { m = I.backMaterial; }
  let unlit = I.shading == 1u;
  let physical = I.shading == 2u;
  // Unlit colour is the emissive colour (UnlitMaterial, no material, lines, points).
  let surface = select(m.diffuse.rgb, m.emissive, unlit);
  var base = select(surface, v.color.rgb, I.hasColors != 0u);
  var alpha = select(m.diffuse.a, v.color.a, I.hasColors == 2u);
  // §18.4.3: fold each base-colour stage into the surface colour.
  let initial = vec4f(base, alpha);
  var acc = initial;
  for (var k = 0u; k < T.stages; k++) {
    let st = T.t[k];
    var a2 = acc;
    if (st.source == 1u) { a2 = vec4f(base, initial.w); }
    else if (st.source == 2u) { a2 = vec4f(select(m.specular, vec3f(1.0), I.shading != 0u), initial.w); }
    else if (st.source == 3u) { a2 = st.factor; }
    let rgb = combine(st.modeRGB, st.func, texels[k], a2, initial.w, st.factor.w);
    let al = combine(st.modeA, st.func, texels[k], a2, initial.w, st.factor.w);
    acc = vec4f(rgb.xyz, al.w);
  }
  base = acc.rgb; alpha = acc.a;
  if (I.alphaMode == 2u && alpha < I.alphaCutoff) { discard; }    // §12.4.2 MASK
  if (shadowPass) { return vec4f(0.0); }
  if (unlit) {
    return vec4f(clamp(applyFog(base, v.posEye, v.fogDepth), vec3f(0.0), vec3f(1.0)), alpha);
  }
  var Ngeo = normalize(v.normalEye);
  if (I.hasNormals == 0u) { Ngeo = normalize(cross(dPx, dPy)); }
  if (!front) { Ngeo = -Ngeo; }
  var N = Ngeo;
  if (T.t[4].bound != 0u) {                     // tangent-space normal map, derivative TBN
    let c = min(T.t[4].channel, 3u);
    var tsN = texels[4].xyz * 2.0 - vec3f(1.0);
    tsN = normalize(vec3f(tsN.xy * m.normalScale, tsN.z));
    let duvx = dxs[c]; let duvy = dys[c];
    let det = duvx.x * duvy.y - duvx.y * duvy.x;
    if (abs(det) > 1e-6) {
      var Tg = normalize((dPx * duvy.y - dPy * duvx.y) / det);
      Tg = normalize(Tg - dot(Tg, Ngeo) * Ngeo);
      let uvB = (dPy * duvx.x - dPx * duvy.x) / det;
      var B = cross(Ngeo, Tg);
      if (dot(B, uvB) < 0.0) { B = -B; }
      N = normalize(Tg * tsN.x + B * tsN.y + Ngeo * tsN.z);
    }
  }
  let V = normalize(-v.posEye);
  var emissive = m.emissive;
  if (T.t[5].bound != 0u) { emissive *= texels[5].xyz; }
  var S : Surface;
  S.N = N; S.V = V; S.base = base; S.physical = physical;
  S.specCol = m.specular;
  if (!physical && T.t[6].bound != 0u) { S.specCol *= texels[6].xyz; }
  S.ambient = m.ambientIntensity * base;
  if (T.t[8].bound != 0u) { S.ambient *= texels[8].xyz; }
  var shin = 1.0;
  if (T.t[9].bound != 0u) { shin = texels[9].w; }
  S.expo = m.shininess * shin * 128.0;
  // §12.4.6 PhysicalMaterial (MaterialShader makePbrShader): metallic-roughness texture in slot 6.
  var metallic = m.metallic; var roughness = m.roughness;
  if (physical && T.t[6].bound != 0u) { roughness *= texels[6].y; metallic *= texels[6].z; }
  let a2r = max(roughness * roughness, 0.001);
  S.alpha2 = a2r * a2r;
  S.NdV = max(dot(N, V), 0.0);
  S.F0 = mix(vec3f(0.04), base, metallic);
  S.diffColor = (1.0 - metallic) * base;
  var lit = vec3f(0.0);
  let count = lightIndices[I.lightStart];
  for (var j = 0u; j < count + F.headlight; j++) {
    var i = F.numLights; // headlight follows the authored lights
    if (j < count) { i = lightIndices[I.lightStart + 1u + j]; }
    let Lt = lights[i];
    var L : vec3f; var att = 1.0;
    if (!resolveLight(Lt, v.posEye, &L, &att)) { continue; }
    if (Lt.faceCount != 0u) { att *= visibility(Lt.firstFace, Lt.faceCount, Lt.shadowIntensity, v.posEye, Ngeo); }
    lit += lightTerm(S, L, Lt.color * att, Lt.ambient * att);
  }
  for (var p = 0u; p < F.numProjectors; p++) {     // §42 projectors as lights, no attenuation
    if ((I.projectorMask & (1u << p)) == 0u) { continue; }
    let P = F.projectors[p];
    var filt : vec3f;
    if (!projected(P, v.posWorld, &filt)) { continue; }
    let delta = select(P.at.xyz - v.posEye, -P.at.xyz, P.parallel != 0u);
    let dist = length(delta);
    let dir = select(vec3f(0.0), delta / dist, dist > 1e-12);
    if (P.shadowIntensity > 0.0) { filt *= projectorVisibility(P, v.posEye, dir, dist); }
    let toLight = select(vec3f(0.0, 0.0, 1.0), delta * (1.0 / dist), dist > 1e-6);
    let L = select(toLight, dir, P.parallel != 0u);
    lit += lightTerm(S, L, P.color.xyz * filt, P.ambient.xyz * filt);
  }
  if (environmentLighting) {
    let worldN = F.eyeToWorld * N;
    let worldR = F.eyeToWorld * reflect(-V, N);
    for (var j = 0u; j < I.envCount; j++) {
      lit += environmentTerm(envIndices[I.envStart + j], S, roughness, worldN, worldR);
    }
  }
  // §17.2.2.3 occlusion(): scales the light sum, not the emissive term.
  if (T.t[7].bound != 0u) { lit *= mix(1.0, texels[7].x, m.occlusionStrength); }
  lit += emissive;
  if (physical) { lit = linearToSRGB(lit); }      // shaded in linear, written encoded
  return vec4f(clamp(applyFog(lit, v.posEye, v.fogDepth), vec3f(0.0), vec3f(1.0)), alpha);
}

// Rasterizer::hatchAt: one-pixel lines every eight pixels in the lower-left
// framebuffer coordinates, independent of the viewport and sample positions.
fn hatchAt(pos : vec2f, height : i32) -> bool {
  let x = i32(pos.x);
  let y = height - 1 - i32(pos.y);
  let vertical = x % 8 == 0;
  let horizontal = y % 8 == 0;
  let rising = (x - y) % 8 == 0;
  let falling = (x + y) % 8 == 0;
  switch I.hatchStyle {
    case 2: { return vertical; }
    case 3: { return rising; }
    case 4: { return falling; }
    case 5: { return vertical || horizontal; }
    case 6: { return rising || falling; }
    default: { return horizontal; }
  }
}

// The CPU framebuffer rounds half steps up when storing opaque colour.
override byteTarget : bool = true;
fn primColor(c : vec4f) -> vec4f {
  if (!byteTarget || I.primitiveBlend != 0u) { return c; }
  return floor(clamp(c, vec4f(0.0), vec4f(1.0)) * 255.0 + 0.5) / 255.0;
}
@fragment fn fsStamp(v : VOut) -> @location(0) vec4f {
  if (I.hasNormals != 0u || I.pointSprite != 0u) {
    return primColor(shade(v, true, I.pointSprite != 0u));
  }
  return primColor(vec4f(select(I.material.emissive, v.color.rgb, I.hasColors != 0u),
                         select(I.material.diffuse.a, v.color.a, I.hasColors == 2u)));
}
fn triangleColor(v : VOut, front : bool) -> vec4f {
  let color = shade(v, front, false);
  if (I.hatched != 0u && hatchAt(v.clip.xy, I.framebufferHeight)) {
    return vec4f(applyFog(I.hatchColor, v.posEye, v.fogDepth), color.a);
  }
  if (I.filled == 0u) { discard; }
  return color;
}
@fragment fn fs(v : VOut, @builtin(front_facing) front : bool) -> @location(0) vec4f {
  return primColor(triangleColor(v, front));
}
@fragment fn fsShadow(v : VOut, @builtin(front_facing) front : bool) {
  if (I.filled == 0u && (I.hatched == 0u || !hatchAt(v.clip.xy, ${SHADOW_SIDE}))) { discard; }
  _ = shade(v, front, false);
}

// Capture lookups magnify interpolation errors. Keep hardware coverage, but
// evaluate the original triangle as Rasterizer::rasterTriangle does. At a
// silhouette the nearest face at a sample can differ from the one at the centre.
struct Triangle {
  @builtin(position) clip : vec4f,
  @location(0) @interpolate(flat) ids : vec3u,
  @location(1) @interpolate(flat) sampleIndex : u32,
};
@vertex fn vsCapture(@builtin(vertex_index) i : u32, @builtin(instance_index) sampleIndex : u32) -> Triangle {
  let first = i - i % 3u;
  var ids = vec3u(first, first + 1u, first + 2u);
  if (I.indexed != 0u) { ids = vec3u(indices[ids.x], indices[ids.y], indices[ids.z]); }
  return Triangle(captureVertex(ids[i % 3u]).clip, ids, sampleIndex);
}
fn captureVertex(i : u32) -> VOut {
  let o = i * ${STRIDE}u;
  return triangleVertex(vec3f(verts[o], verts[o + 1u], verts[o + 2u]),
    vec3f(verts[o + 3u], verts[o + 4u], verts[o + 5u]),
    vec4f(verts[o + 6u], verts[o + 7u], verts[o + 8u], verts[o + 9u]), verts[o + 10u],
    vec4f(verts[o + 11u], verts[o + 12u], verts[o + 13u], verts[o + 14u]),
    vec4f(verts[o + 15u], verts[o + 16u], verts[o + 17u], verts[o + 18u]),
    vec3f(verts[o + 19u], verts[o + 20u], verts[o + 21u]));
}
fn captureScreen(c : vec4f) -> vec4f {
  let iw = 1.0 / select(1e-12, c.w, c.w != 0.0);
  let n = c.xyz * iw;
  return vec4f(F.origin + (n.xy * 0.5 + 0.5) * F.viewport, n.z, iw);
}
fn edge(a : vec2f, b : vec2f, p : vec2f) -> f32 {
  return (b.x - a.x) * (p.y - a.y) - (b.y - a.y) * (p.x - a.x);
}
fn edges(a : vec2f, b : vec2f, c : vec2f, p : vec2f) -> vec3f {
  return vec3f(edge(b, c, p), edge(c, a, p), edge(a, b, p));
}
struct Fragment { @location(0) color : vec4f, @builtin(frag_depth) depth : f32, @builtin(sample_mask) mask : u32 };
override msaa : bool = false;
@fragment fn fsCapture(t : Triangle, @builtin(front_facing) front : bool) -> Fragment {
  let A = captureVertex(t.ids.x); let B = captureVertex(t.ids.y); let C = captureVertex(t.ids.z);
  let a = captureScreen(A.clip); let b = captureScreen(B.clip); let c = captureScreen(C.clip);
  let area = edge(a.xy, b.xy, c.xy);
  if (abs(area) < 1e-9) { discard; }
  let inv = 1.0 / area;
  let pixel = floor(t.clip.xy) + 0.5;
  let p = vec2f(pixel.x, f32(I.framebufferHeight) - pixel.y);
  let r = edges(a.xy, b.xy, c.xy, p) * inv * vec3f(a.w, b.w, c.w);
  let iw = r.x + r.y + r.z;
  let w = select(0.0, 1.0 / iw, abs(iw) > 1e-12);
  var v : VOut;
  v.clip = vec4f(pixel, t.clip.zw);
  ${['posEye', 'normalEye', 'color', 'posWorld', 'fogDepth', 'uv01', 'uv23', 'posLocal', 'normalLocal', 'tc3'].map(k =>
    `v.${k} = (A.${k} * r.x + B.${k} * r.y + C.${k} * r.z) * w;`).join('\n  ')}
  // Framebuffer::kOffsets4 relative to the centre, in bottom-up coordinates.
  let offsets = array<vec2f, 4>(vec2f(-0.125, 0.375), vec2f(0.375, 0.125), vec2f(-0.375, -0.125), vec2f(0.125, -0.375));
  let s = edges(a.xy, b.xy, c.xy, p + select(vec2f(0.0), offsets[t.sampleIndex], msaa)) * inv;
  // Affine z/w in screen space. Constant planes stay exact on shared samples.
  let depth = a.z + s.y * (b.z - a.z) + s.z * (c.z - a.z);
  return Fragment(primColor(triangleColor(v, front)), depth, 1u << t.sampleIndex);
}
`;
