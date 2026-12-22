// x3d-canvas-font.js — a glyph atlas drawn with the browser's own text engine, for the runtime's glyph
// handler: printable ASCII in one font, white ink in the alpha channel, rows bottom-up, each glyph
// with its real advance and ink box (x3d_glyph_metrics, em units).
export async function canvasFont(family = 'Inter', weight = 500, em = 64) {
  try { await document.fonts.load(`${weight} ${em}px "${family}"`); } catch { /* the fallback font draws */ }
  const font = `${weight} ${em}px "${family}", system-ui, sans-serif`;
  const cell = Math.ceil(em * 1.5), pad = Math.ceil(em / 8), cols = 16, rows = 6;   // 32..127
  const W = cols * cell, H = rows * cell;
  const cv = document.createElement('canvas'); cv.width = W; cv.height = H;
  const g = cv.getContext('2d', { willReadFrequently: true });
  g.font = font; g.fillStyle = '#fff'; g.textBaseline = 'alphabetic';
  const probe = g.measureText('Hg');
  const ascent = probe.fontBoundingBoxAscent || em * 0.8, descent = probe.fontBoundingBoxDescent || em * 0.2;
  const glyphs = new Map();
  for (let cp = 32; cp < 127; cp++) {
    const ch = String.fromCharCode(cp), m = g.measureText(ch), i = cp - 32;
    const cx = (i % cols) * cell, cy = Math.floor(i / cols) * cell;
    const left = Math.ceil(m.actualBoundingBoxLeft || 0) + 1, right = Math.ceil(m.actualBoundingBoxRight || 0) + 1;
    const up = Math.ceil(m.actualBoundingBoxAscent || 0) + 1, down = Math.ceil(m.actualBoundingBoxDescent || 0) + 1;
    const baseX = cx + pad + left, baseY = cy + pad + Math.ceil(ascent);
    g.fillText(ch, baseX, baseY);
    const x0 = baseX - left, x1 = baseX + right, y0 = baseY - up, y1 = baseY + down;
    glyphs.set(cp, { advance_em: m.width / em, has_glyph_box: cp === 32 ? 0 : 1,
      bearing_x: -left / em, size_x: (left + right) / em, size_y: (up + down) / em, top: up / em,
      ascent: ascent / em, descent: -descent / em, has_atlas_uv: cp === 32 ? 0 : 1, atlas: 2,
      u0: x0 / W, u1: x1 / W, v0: 1 - y1 / H, v1: 1 - y0 / H });
  }
  // Canvas rows run top-down; the renderer's atlas rows run bottom-up.
  const px = g.getImageData(0, 0, W, H).data, rgba = new Uint8Array(W * H * 4);
  for (let y = 0; y < H; y++) rgba.set(px.subarray((H - 1 - y) * W * 4, (H - y) * W * 4), y * W * 4);
  const fallback = glyphs.get(63);
  const metrics = ({ codepoint }) => glyphs.get(codepoint) || fallback;
  return { atlas: { width: W, height: H, rgba }, metrics };
}
