const SH_BASIS = /* wgsl */`
fn shBasis(d : vec3f) -> array<f32, 9> {
  return array<f32, 9>(0.282095, 0.488603*d.y, 0.488603*d.z, 0.488603*d.x,
    1.092548*d.x*d.y, 1.092548*d.y*d.z, 0.315392*(3.0*d.z*d.z - 1.0),
    1.092548*d.x*d.z, 0.546274*(d.x*d.x - d.y*d.y));
}
`;

// Both surface and volume lighting measure the spot angle in the falloff
// frame. SwiftShader's acos loses precision in a narrow beam-to-cutoff ramp.
const SPOT_ANGLE = /* wgsl */`
fn spotAngle(axis : vec3f, fromLight : vec3f, d : f32) -> f32 {
  let n = length(axis);
  let unit = axis / select(1.0, n, n > 1e-12);
  let c = clamp(dot(unit, fromLight) / d, -1.0, 1.0);
  return atan2(sqrt((1.0 - c) * (1.0 + c)), c);
}
`;

export { SH_BASIS, SPOT_ANGLE };
