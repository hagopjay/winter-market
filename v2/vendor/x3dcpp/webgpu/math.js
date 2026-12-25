// ---- small column-major mat4 helpers ----
const mul = (a, b) => { const o = new Float32Array(16);
  for (let c = 0; c < 4; c++) for (let r = 0; r < 4; r++) {
    let s = 0; for (let k = 0; k < 4; k++) s += a[k * 4 + r] * b[c * 4 + k]; o[c * 4 + r] = s; }
  return o; };
function invert(a, inv = new Float32Array(16)) {
  inv[0] = a[5]*a[10]*a[15]-a[5]*a[11]*a[14]-a[9]*a[6]*a[15]+a[9]*a[7]*a[14]+a[13]*a[6]*a[11]-a[13]*a[7]*a[10];
  inv[4] = -a[4]*a[10]*a[15]+a[4]*a[11]*a[14]+a[8]*a[6]*a[15]-a[8]*a[7]*a[14]-a[12]*a[6]*a[11]+a[12]*a[7]*a[10];
  inv[8] = a[4]*a[9]*a[15]-a[4]*a[11]*a[13]-a[8]*a[5]*a[15]+a[8]*a[7]*a[13]+a[12]*a[5]*a[11]-a[12]*a[7]*a[9];
  inv[12] = -a[4]*a[9]*a[14]+a[4]*a[10]*a[13]+a[8]*a[5]*a[14]-a[8]*a[6]*a[13]-a[12]*a[5]*a[10]+a[12]*a[6]*a[9];
  inv[1] = -a[1]*a[10]*a[15]+a[1]*a[11]*a[14]+a[9]*a[2]*a[15]-a[9]*a[3]*a[14]-a[13]*a[2]*a[11]+a[13]*a[3]*a[10];
  inv[5] = a[0]*a[10]*a[15]-a[0]*a[11]*a[14]-a[8]*a[2]*a[15]+a[8]*a[3]*a[14]+a[12]*a[2]*a[11]-a[12]*a[3]*a[10];
  inv[9] = -a[0]*a[9]*a[15]+a[0]*a[11]*a[13]+a[8]*a[1]*a[15]-a[8]*a[3]*a[13]-a[12]*a[1]*a[11]+a[12]*a[3]*a[9];
  inv[13] = a[0]*a[9]*a[14]-a[0]*a[10]*a[13]-a[8]*a[1]*a[14]+a[8]*a[2]*a[13]+a[12]*a[1]*a[10]-a[12]*a[2]*a[9];
  inv[2] = a[1]*a[6]*a[15]-a[1]*a[7]*a[14]-a[5]*a[2]*a[15]+a[5]*a[3]*a[14]+a[13]*a[2]*a[7]-a[13]*a[3]*a[6];
  inv[6] = -a[0]*a[6]*a[15]+a[0]*a[7]*a[14]+a[4]*a[2]*a[15]-a[4]*a[3]*a[14]-a[12]*a[2]*a[7]+a[12]*a[3]*a[6];
  inv[10] = a[0]*a[5]*a[15]-a[0]*a[7]*a[13]-a[4]*a[1]*a[15]+a[4]*a[3]*a[13]+a[12]*a[1]*a[7]-a[12]*a[3]*a[5];
  inv[14] = -a[0]*a[5]*a[14]+a[0]*a[6]*a[13]+a[4]*a[1]*a[14]-a[4]*a[2]*a[13]-a[12]*a[1]*a[6]+a[12]*a[2]*a[5];
  inv[3] = -a[1]*a[6]*a[11]+a[1]*a[7]*a[10]+a[5]*a[2]*a[11]-a[5]*a[3]*a[10]-a[9]*a[2]*a[7]+a[9]*a[3]*a[6];
  inv[7] = a[0]*a[6]*a[11]-a[0]*a[7]*a[10]-a[4]*a[2]*a[11]+a[4]*a[3]*a[10]+a[8]*a[2]*a[7]-a[8]*a[3]*a[6];
  inv[11] = -a[0]*a[5]*a[11]+a[0]*a[7]*a[9]+a[4]*a[1]*a[11]-a[4]*a[3]*a[9]-a[8]*a[1]*a[7]+a[8]*a[3]*a[5];
  inv[15] = a[0]*a[5]*a[10]-a[0]*a[6]*a[9]-a[4]*a[1]*a[10]+a[4]*a[2]*a[9]+a[8]*a[1]*a[6]-a[8]*a[2]*a[5];
  const det = a[0]*inv[0]+a[1]*inv[4]+a[2]*inv[8]+a[3]*inv[12];
  for (let i = 0; i < 16; i++) inv[i] /= det || 1;
  return inv;
}
function transpose(m, out = new Float32Array(16), offset = 0) {
  for (let c = 0; c < 4; c++) for (let r = 0; r < 4; r++) out[offset + c * 4 + r] = m[r * 4 + c];
  return out;
}
/** Whether a model reverses the winding of its triangles. */
const mirrored = m => m[0] * (m[5] * m[10] - m[6] * m[9]) - m[4] * (m[1] * m[10] - m[2] * m[9]) + m[8] * (m[1] * m[6] - m[2] * m[5]) < 0;
const xformPoint = (m, p) => [0, 1, 2].map(r => m[r] * p[0] + m[4 + r] * p[1] + m[8 + r] * p[2] + m[12 + r]);
const xformDir = (m, d) => [0, 1, 2].map(r => m[r] * d[0] + m[4 + r] * d[1] + m[8 + r] * d[2]);

// ADR-0119. X3D's field of view spans the shorter viewport side.
export function perspectiveProjection(camera, aspect) {
  const { near_plane: near, far_plane: far, far_limited, field_of_view } = camera;
  const f = 1 / Math.tan((field_of_view > 0 ? field_of_view : Math.PI / 4) / 2);
  const p = new Float32Array(16);
  p[0] = aspect >= 1 ? f / aspect : f;
  p[5] = aspect >= 1 ? f : f * aspect;
  p[10] = far_limited ? near / (far - near) : 0;
  p[11] = -1;
  p[14] = far_limited ? near * far / (far - near) : near;
  return p;
}

export function tileWorldToClip(camera, aspect) {
  const p = perspectiveProjection(camera, aspect);
  // Use the default signed clip range. Map z to 2z - w so the far
  // half-space of an unlimited view is the constant 2 * near >= 0.
  p[10] = 2 * p[10] - p[11];
  p[14] *= 2;
  return mul(p, camera.view);
}

// Rows of the world-to-eye rotations in CubeFace order (-Z, +Z, +X, -X, +Y, -Y).
function cubeFaceViews(origin) {
  return [
    [[1, 0, 0], [0, 1, 0], [0, 0, 1]], [[-1, 0, 0], [0, 1, 0], [0, 0, -1]],
    [[0, 0, 1], [0, 1, 0], [-1, 0, 0]], [[0, 0, -1], [0, 1, 0], [1, 0, 0]],
    [[1, 0, 0], [0, 0, 1], [0, -1, 0]], [[1, 0, 0], [0, 0, -1], [0, 1, 0]],
  ].map(rows => {
    const view = new Float32Array(16);
    rows.forEach((axis, r) => {
      for (let i = 0; i < 3; i++) view[4 * i + r] = axis[i];
      view[12 + r] = -axis.reduce((sum, v, i) => sum + v * origin[i], 0);
    });
    view[15] = 1;
    return view;
  });
}

// ShadowMap.hpp. Round each multiply and add to binary32: a last-bit change
// in a projected coordinate can select the neighbouring depth texel.
const f32 = Math.fround;
function mul32(a, b) {
  const out = new Float32Array(16);
  for (let c = 0; c < 4; c++) for (let r = 0; r < 4; r++) {
    for (let k = 0; k < 4; k++) out[c * 4 + r] += f32(a[k * 4 + r] * b[c * 4 + k]);
  }
  return out;
}
function rowDot3(m, r, v, i = 0) {
  const xy = f32(f32(m[r] * v[i]) + f32(m[4 + r] * v[i + 1]));
  return f32(xy + f32(m[8 + r] * v[i + 2]));
}
function pointCoord32(m, r, v, i = 0) {
  return f32(rowDot3(m, r, v, i) + m[12 + r]);
}
/** Eye-space z of a placement's local point `p`, the sort key of blended items. */
const eyeDepth = (view, model, p) => pointCoord32(view, 2, [0, 1, 2].map(r => pointCoord32(model, r, p)));

export { mul, invert, transpose, xformPoint, xformDir, cubeFaceViews, f32, mul32, rowDot3, pointCoord32, eyeDepth, mirrored };
