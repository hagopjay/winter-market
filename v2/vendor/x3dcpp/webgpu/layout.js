const SHADOW_SIDE = 1024, MAX_SHADOW_FACES = 48; // ADR-0113
const LIGHT_BYTES = 144;
const MAX_PROJECTORS = 4;             // §42 texture projectors per frame
const PROJ_BYTES = 256;
const PROJ_OFF = 160;
const EYE_TO_WORLD_OFF = PROJ_OFF + MAX_PROJECTORS * PROJ_BYTES;
const SHADOW_OFF = EYE_TO_WORLD_OFF + 48;
const FRAME_BYTES = SHADOW_OFF + MAX_SHADOW_FACES * 64;
const ITEM_BYTES = 512;
const ENV_BYTES = 288;                // EnvironmentLight: frame, colours, specular region and face sizes, nine SH coefficients
const SH_BYTES = 9 * 16;
const SLOTS = 10;                     // texture slots per placement (see WGSL)
const TEX_BYTES = 352, TEXS_BYTES = SLOTS * TEX_BYTES + 16;
const STRIDE = 22;                    // floats per vertex: pos 3, normal 3, colour 4, fog 1, uv 4 x 2, authored (s, t, r) 3

export { SHADOW_SIDE, MAX_SHADOW_FACES, LIGHT_BYTES, MAX_PROJECTORS, PROJ_BYTES, PROJ_OFF,
  EYE_TO_WORLD_OFF, SHADOW_OFF, FRAME_BYTES, ITEM_BYTES, ENV_BYTES, SH_BYTES, SLOTS, TEX_BYTES, TEXS_BYTES, STRIDE };
