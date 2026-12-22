// builtin-font.js — the glyph atlas and metrics examples/cpu_raster uses (BuiltinFont.hpp), so
// Text renders with the same 8x8 letters: a 16 x 8 grid of 8-pixel cells, white ink, bottom-up
// rows, ASCII only (anything else draws '?'), 0.6 em advance.
import { FONT8X8 } from './font8x8.js';

export function builtinFont(advanceEm = 0.6) {
  const C = 16, R = 8, S = 8, W = C * S, H = R * S, rgba = new Uint8Array(W * H * 4);
  for (let cp = 0; cp < 128; cp++) {
    const col = cp % C, cellBottom = (R - 1 - Math.floor(cp / C)) * S;
    for (let lyr = 0; lyr < S; lyr++) {
      const bits = FONT8X8[cp * 8 + S - 1 - lyr];
      for (let lx = 0; lx < S; lx++) if (bits & (1 << lx)) rgba.fill(255, ((cellBottom + lyr) * W + col * S + lx) * 4, ((cellBottom + lyr) * W + col * S + lx) * 4 + 4);
    }
  }
  const metrics = ({ codepoint }) => {
    const cp = codepoint >= 128 ? 63 : codepoint, col = cp % C, cellBottom = (R - 1 - Math.floor(cp / C)) * S;
    return { advance_em: advanceEm, has_atlas_uv: 1, atlas: 1,
      u0: col * S / W, u1: (col * S + S) / W, v0: cellBottom / H, v1: (cellBottom + S) / H };
  };
  return { atlas: { width: W, height: H, rgba }, metrics };
}
