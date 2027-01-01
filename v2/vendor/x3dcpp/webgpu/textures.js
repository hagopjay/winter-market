import { resolveURL } from './urls.js';
import { C } from '../x3d_c.js';

// §18.2.2 whether a decoded image carries alpha, as the CPU decoders report it: a PNG by its colour
// type (grey+alpha, RGBA) or a tRNS chunk, a JPEG never; any other format by a pixel alpha below 255.
function imageAlpha(bytes, rgba) {
  const png = [0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a];
  if (bytes.length > 33 && png.every((v, i) => bytes[i] === v)) {
    const type = bytes[25];
    if (type === 4 || type === 6) return true;
    for (let o = 8; o + 8 <= bytes.length;) {
      const len = (bytes[o] << 24 | bytes[o + 1] << 16 | bytes[o + 2] << 8 | bytes[o + 3]) >>> 0;
      const tag = String.fromCharCode(bytes[o + 4], bytes[o + 5], bytes[o + 6], bytes[o + 7]);
      if (tag === 'tRNS') return true;
      if (tag === 'IDAT' || tag === 'IEND') return false;
      o += 12 + len;
    }
    return false;
  }
  if (bytes[0] === 0xff && bytes[1] === 0xd8) return false;
  for (let i = 3; i < rgba.length; i += 4) if (rgba[i] !== 255) return true;
  return false;
}

// ImageBitmap cannot unpack a DDS cube. Match DdsDecode.hpp's top mip,
// including BC1/2/3 interpolation in integer space before sRGB conversion.
function ddsBlock(data, offset, bc, palette, alpha, pixels) {
  const color = offset + (bc === 1 ? 0 : 8);
  const a = data.getUint16(color, true), b = data.getUint16(color + 2, true);
  const four = bc !== 1 || a > b;
  for (let c = 0; c < 3; c++) {
    const shift = c === 0 ? 11 : c === 1 ? 5 : 0, mask = c === 1 ? 63 : 31;
    palette[c] = ((a >> shift) & mask) * 255 / mask;
    palette[4 + c] = ((b >> shift) & mask) * 255 / mask;
    const x = palette[c], y = palette[4 + c];
    palette[8 + c] = four ? (2 * x + y) / 3 : (x + y) / 2;
    palette[12 + c] = four ? (x + 2 * y) / 3 : 0;
  }
  if (bc === 3) {
    const x = data.getUint8(offset), y = data.getUint8(offset + 1);
    alpha[0] = x; alpha[1] = y; alpha[6] = 0; alpha[7] = 255;
    const n = x > y ? 7 : 5;
    for (let i = 1; i < n; i++) alpha[i + 1] = ((n - i) * x + i * y) / n;
  }
  const indices = data.getUint32(color + 4, true);
  for (let i = 0; i < 16; i++) {
    const k = (indices >>> (2 * i)) & 3;
    for (let c = 0; c < 3; c++) pixels[4 * i + c] = palette[4 * k + c];
    let opacity = !four && k === 3 ? 0 : 255;
    if (bc === 2) opacity = ((data.getUint8(offset + (i >> 1)) >> (4 * (i & 1))) & 15) * 17;
    if (bc === 3) {
      const bit = 3 * i;
      opacity = alpha[(data.getUint16(offset + 2 + (bit >> 3), true) >> (bit & 7)) & 7];
    }
    pixels[4 * i + 3] = opacity;
  }
}

function ddsCube(bytes, limit) {
  const data = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const word = i => data.getUint32(i, true);
  if (bytes.length < 128 || word(4) !== 124 || word(76) !== 32) return;
  const w = word(16), h = word(12), levels = Math.max(1, word(28)), flags = word(80), caps = word(112);
  if (!w || !h || w > limit || h > limit || levels > 32 - Math.clz32(Math.max(w, h))) return;
  let faces = caps & 0x200 ? caps & 0xfc00 : 0, offset = 128, bc = 0, stride = word(88) / 8;
  let masks = [word(92), word(96), word(100), flags & 1 ? word(104) : 0];
  if (flags & 4) {
    const code = String.fromCharCode(...bytes.subarray(84, 88));
    if (code === 'DX10') {
      if (bytes.length < 148 || word(132) !== 3 || word(140) !== 1) return;
      offset = 148;
      if (word(136) & 4) faces = 0xfc00;
      const format = word(128);
      stride = 4;
      if ([71, 72, 74, 75, 77, 78].includes(format)) bc = 1 + Math.floor((format - 71) / 3);
      else if ([28, 29].includes(format)) masks = [0xff, 0xff00, 0xff0000, 0xff000000];
      else if ([87, 91, 88, 93].includes(format)) masks = [0xff0000, 0xff00, 0xff, format === 88 || format === 93 ? 0 : 0xff000000];
      else return;
    } else {
      bc = { DXT1: 1, DXT2: 2, DXT3: 2, DXT4: 3, DXT5: 3 }[code];
      if (!bc) return;
    }
  } else if (!(flags & 0x20040) || ![1, 2, 3, 4].includes(stride)) return;
  if (bc) stride = bc === 1 ? 8 : 16;
  const size = (x, y) => stride * (bc ? Math.ceil(x / 4) * Math.ceil(y / 4) : x * y);
  const top = size(w, h);
  if (offset + top > bytes.length) return;
  if ((!faces && !(caps & 0x200)) || (caps & 0x200000)) return null; // A decoded flat image or volume.
  let chain = 0;
  for (let i = 0; i < levels; i++) chain += size(Math.max(1, w >> i), Math.max(1, h >> i));
  // DDS stores +X, -X, +Y, -Y, +Z, -Z. Mirror Z into CubeFace order
  // (front, back, right, left, top, bottom) and flip each face bottom-up.
  const order = [2, 3, 4, 5, 0, 1], present = order.filter((_, i) => faces & (0x400 << i));
  // Validate the last present top mip and bound all six RGBA8 layers before allocating.
  if (!present.length || offset + (present.length - 1) * chain + top > bytes.length || w * h * 6 * 4 > 2 ** 30) return;
  const rgba = new Array(6);
  if (present.length < 6) rgba.fill(new Uint8Array(w * h * 4).fill(255));
  const palette = new Uint8Array(16), alpha = new Uint8Array(8), pixels = new Uint8Array(64);
  if ((flags & 0x20000) && !(flags & 0x40)) masks[1] = masks[2] = masks[0];
  const shifts = masks.map(m => 31 - Math.clz32(m & -m)), max = masks.map((m, i) => m >>> shifts[i]);
  for (const face of present) {
    const out = rgba[face] = new Uint8Array(w * h * 4);
    if (bc) {
      let at = offset;
      for (let y = 0; y < h; y += 4) for (let x = 0; x < w; x += 4) {
        ddsBlock(data, at, bc, palette, alpha, pixels);
        at += stride;
        for (let r = 0; r < 4 && y + r < h; r++)
          out.set(pixels.subarray(16 * r, 16 * r + 4 * Math.min(4, w - x)), 4 * ((h - 1 - y - r) * w + x));
      }
    } else {
      let at = offset;
      for (let y = h - 1; y >= 0; y--) for (let x = 0; x < w; x++) {
        let pixel = 0;
        for (let i = 0; i < stride; i++) pixel |= bytes[at++] << (i * 8);
        for (let c = 0; c < 4; c++) {
          const value = (pixel & masks[c]) >>> shifts[c];
          out[4 * (y * w + x) + c] = max[c] ? Math.round(value * 255 / max[c]) : c === 3 ? 255 : 0;
        }
      }
    }
    offset += chain;
  }
  return { width: w, height: h, rgba };
}

// Two 32-bit lanes over the pixels, computed once per array. Textures with equal
// keys share one upload; a PixelTexture read again after a sync keeps its texture.
const contentKeys = new WeakMap();
export function contentKey(bytes) {
  let key = contentKeys.get(bytes);
  if (key !== undefined) return key;
  const n = bytes.byteLength;
  const words = bytes.byteOffset % 4 ? new Uint32Array(bytes.slice(0, n & ~3).buffer)
    : new Uint32Array(bytes.buffer, bytes.byteOffset, n >>> 2);
  let a = 0x811c9dc5, b = 0x9e3779b9;
  for (let i = 0; i < words.length; i++) {
    const w = words[i];
    a = Math.imul(a ^ w, 0x01000193);
    b = Math.imul(b ^ w, 0x85ebca6b);
    b = b << 13 | b >>> 19;
  }
  for (let i = n & ~3; i < n; i++) a = Math.imul(a ^ bytes[i], 0x01000193);
  contentKeys.set(bytes, key = `${n}:${a >>> 0}:${b >>> 0}`);
  return key;
}
export const imageKey = im => im && im.rgba && im.width && im.height ? `${im.width}x${im.height}:${contentKey(im.rgba)}` : '-';

export const textureMethods = {
  // Reference-counted uploads shared by everything that samples the same source.
  // A texture whose last user let go lives until _sweepTextures() (end of a frame,
  // start of a sync), so a rebuild reuses it.
  _cachedTexture(key, upload) {
    let rec = this.texCache.get(key);
    if (!rec) {
      const texture = upload();
      if (!texture || texture === this.white) return this.white;
      texture.cacheKey = key;
      this.texCache.set(key, rec = { texture, refs: 0 });
    }
    rec.refs++;
    return rec.texture;
  },
  _releaseTexture(texture) {
    if (!texture || texture === this.white) return;
    const rec = this.texCache.get(texture.cacheKey);
    if (rec) rec.refs--;
  },
  _sweepTextures() {
    for (const [key, rec] of this.texCache) if (rec.refs <= 0) {
      rec.texture.destroy();
      this.texCache.delete(key);
    }
  },
  // The texture uniforms and bind group of a material. Items whose words and
  // textures are equal share one, so they can be drawn as instances.
  _texGroup(buffer, words, textures) {
    this.device.queue.writeBuffer(buffer, 0, words);
    return this.device.createBindGroup({ layout: this.texLayout, entries: [{ binding: 0, resource: { buffer } },
      ...textures.map((t, k) => ({ binding: k + 1, resource: t.createView({ dimension: '2d-array' }) }))] });
  },
  _sharedTexGroup(words, textures) {
    const key = contentKey(words), records = this.texGroups.get(key) ?? [];
    let record = records.find(r => r.textures.every((t, k) => t === textures[k]) && r.words.every((w, i) => w === words[i]));
    if (!record) {
      const buffer = this.device.createBuffer({ size: words.byteLength, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
      record = { key, words, textures: textures.slice(), buffer, group: this._texGroup(buffer, words, textures), refs: 0 };
      this.texGroups.set(key, [...records, record]);
    }
    record.refs++;
    return record;
  },
  _releaseTexGroup(record) {
    if (!record || --record.refs) return;
    record.buffer.destroy();
    const rest = this.texGroups.get(record.key).filter(r => r !== record);
    if (rest.length) this.texGroups.set(record.key, rest); else this.texGroups.delete(record.key);
  },
  _shared2D(img, mipmaps) {
    return this._cachedTexture(`2d:${+mipmaps}:${imageKey(img)}`, () => this._uploadTexture(img, mipmaps));
  },
  _sharedCube(faces) {
    return this._cachedTexture(`cube:${faces.map(imageKey)}`, () => this._uploadCube(faces));
  },
  _sharedImageCube(img) {
    const { width, height } = img;
    return this._cachedTexture(`layers:${img.rgba.map(rgba => imageKey({ width, height, rgba }))}`, () => this._uploadImageCube(img));
  },
  _sharedVolume(vol) {
    const key = vol.slices ? vol.slices.map(imageKey)
      : vol.rgba ? `${vol.width}x${vol.height}x${vol.depth}:${contentKey(vol.rgba)}` : '-';
    return this._cachedTexture(`volume:${key}`, () => this._uploadVolume(vol));
  },


  // Images stacked bottom to top into one shared atlas; rows[i] is [row, width, height, 1],
  // or null for a missing image.
  _sharedAtlas(images) {
    const ok = images.map(im => im && im.rgba && im.width && im.height ? im : null);
    let height = 0;
    const rows = ok.map(im => {
      if (!im) return null;
      height += im.height;
      return [height - im.height, im.width, im.height, 1];
    });
    if (!height) return { texture: this.white, rows };
    const texture = this._cachedTexture(`atlas:${ok.map(imageKey)}`, () => {
      const width = Math.max(...ok.map(im => im ? im.width : 1));
      const t = this.device.createTexture({ size: [width, height], format: 'rgba8unorm', usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST });
      ok.forEach((im, i) => {
        if (im) this.device.queue.writeTexture({ texture: t, origin: [0, rows[i][0]] }, im.rgba.subarray(0, im.width * im.height * 4), { bytesPerRow: im.width * 4 }, [im.width, im.height]);
      });
      return t;
    });
    return { texture, rows };
  },
  // Install the images synchronously once every URL is decoded, so a rebuild
  // never draws without them. Until then, install what is already there.
  _whenImages(images, install) {
    let done = false;
    this._whenCubeFaces(images, ready => { done = true; install(ready); });
    if (!done) install(images);
  },

  // RGBA8 rows from the bottom; levels 1.. are the 2 x 2 box averages Texture.hpp builds.
  _uploadTexture(img, mipmaps) {
    const levels = [img.rgba];
    let w = img.width, h = img.height;
    if (mipmaps) {
      let prev = img.rgba, pw = w, ph = h;
      while (pw > 1 || ph > 1) {
        const lw = Math.max(1, pw >> 1), lh = Math.max(1, ph >> 1), out = new Uint8Array(lw * lh * 4);
        for (let y = 0; y < lh; y++) for (let x = 0; x < lw; x++) for (let c = 0; c < 4; c++) {
          let sum = 0;
          for (let j = 0; j < 2; j++) for (let i = 0; i < 2; i++)
            sum += prev[(Math.min(ph - 1, 2 * y + j) * pw + Math.min(pw - 1, 2 * x + i)) * 4 + c];
          out[(y * lw + x) * 4 + c] = (sum + 2) >> 2;
        }
        levels.push(out); prev = out; pw = lw; ph = lh;
      }
    }
    const t = this.device.createTexture({ size: [w, h], format: 'rgba8unorm', mipLevelCount: levels.length,
      viewFormats: ['rgba8unorm-srgb'],
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST });
    levels.forEach((data, level) => {
      const lw = Math.max(1, w >> level), lh = Math.max(1, h >> level);
      this.device.queue.writeTexture({ texture: t, mipLevel: level }, data, { bytesPerRow: lw * 4 }, [lw, lh]);
    });
    t.levels = levels.length;
    return t;
  },

  // Six faces (CubeFace order, null when unresolved) stacked bottom to top in one atlas.
  _uploadCube(faces) {
    const ok = faces.map(fc => fc && fc.rgba && fc.width && fc.height ? fc : null);
    if (!ok.some(Boolean)) return this.white;
    const W = Math.max(...ok.map(fc => fc ? fc.width : 1)), H = ok.reduce((s, fc) => s + (fc ? fc.height : 0), 0);
    const t = this.device.createTexture({ size: [W, H], format: 'rgba8unorm', usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST });
    let y = 0;
    t.faces = ok.map(fc => {
      if (!fc) return [0, 0, 0, 0];
      this.device.queue.writeTexture({ texture: t, origin: [0, y] }, fc.rgba, { bytesPerRow: fc.width * 4 }, [fc.width, fc.height]);
      const r = [y, fc.width, fc.height, 1]; y += fc.height; return r;
    });
    t.levels = 1;
    return t;
  },

  _uploadImageCube({ width, height, rgba }) {
    return this._uploadCubeLayers(rgba.map(data => ({ width, height, rgba: data })));
  },

  // Like a generated cube, use one layer per face. A composed cube can
  // have different image sizes, so preserve each face's actual extent.
  _uploadCubeLayers(faces) {
    const width = Math.max(1, ...faces.map(f => f?.width || 0));
    const height = Math.max(1, ...faces.map(f => f?.height || 0));
    if (Math.max(width, height) > this.device.limits.maxTextureDimension2D || width * height * 6 * 4 > 2 ** 30) return null;
    const t = this.device.createTexture({ size: [width, height, 6], format: 'rgba8unorm',
      usage: GPUTextureUsage.COPY_SRC | GPUTextureUsage.COPY_DST | GPUTextureUsage.TEXTURE_BINDING });
    t.faces = faces.map((f, i) => {
      if (!f) return [0, 0, 0, 0];
      this.device.queue.writeTexture({ texture: t, origin: [0, 0, i] }, f.rgba, { bytesPerRow: f.width * 4 }, [f.width, f.height]);
      return [0, f.width, f.height, i + 1];
    });
    return t;
  },

  // A volume's pixels (RGBA8, x fastest, then y, then z), or null without them. A
  // ComposedTexture3D takes the first slice's size; others are sampled to it (nearest).
  _volumePixels(vol) {
    let { width: w, height: h, depth: d, rgba } = vol;
    if (vol.slices) {
      const sl = vol.slices;
      if (!sl.length || sl.some(x => !x || !x.rgba || !x.width || !x.height)) return null;
      w = sl[0].width; h = sl[0].height; d = sl.length; rgba = new Uint8Array(w * h * d * 4);
      sl.forEach((p, z) => { for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
        const sx = Math.floor(x * p.width / w), sy = Math.floor(y * p.height / h);
        rgba.set(p.rgba.subarray((sy * p.width + sx) * 4, (sy * p.width + sx) * 4 + 4), ((z * h + y) * w + x) * 4); } });
    }
    return w && h && d && rgba ? { width: w, height: h, depth: d, rgba } : null;
  },
  // A volume as its slices stacked bottom to top, in as many layers as they need.
  _uploadVolume(vol) {
    const pixels = this._volumePixels(vol);
    if (!pixels) return this.white;
    const { width: w, height: h, depth: d, rgba } = pixels;
    const { maxTextureDimension2D: max, maxTextureArrayLayers } = this.device.limits;
    const perLayer = Math.min(d, Math.floor(max / h)), layers = Math.ceil(d / perLayer);
    if (w > max || h > max || layers > maxTextureArrayLayers) return this.white;
    const t = this.device.createTexture({ size: [w, h * perLayer, layers], format: 'rgba8unorm', usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST });
    for (let layer = 0; layer < layers; layer++) {
      const first = layer * perLayer, rows = h * Math.min(perLayer, d - first);
      this.device.queue.writeTexture({ texture: t, origin: [0, 0, layer] },
        rgba.subarray(first * w * h * 4, (first * h + rows) * w * 4), { bytesPerRow: w * 4 }, [w, rows]);
    }
    t.levels = 1; t.volume = [w, h, d, perLayer];
    return t;
  },

  // Decode a texture url the SDK has no pixels for: RGBA8, bottom row first, no colour conversion.
  // Decoded images by url list and base, shared by every item and rebuild that names them.
  // `volume` also reads the volume files of an ImageTexture3D.
  _decodeURL(urls, base, { cube = false, volume = false, generation = 0n } = {}) {
    const key = JSON.stringify([urls, base || '', cube, volume]);
    let p = this.decoded.get(key);
    if (!p || p.generation !== generation) {
      this.decoded.set(key, p = this._fetchImage(urls, base, cube, volume));
      p.generation = generation;
      p.then(img => { p.image = img; });
    }
    return p;
  },
  // Install synchronously on subsequent ticks once all URL faces are cached.
  _whenCubeFaces(faces, install) {
    const images = faces.map(f => {
      if (f?.rgba) return f;
      if (!f?.urls.length) return null;
      const p = this._decodeURL(f.urls, f.base, { generation: f.refresh });
      return p.image === undefined ? p : p.image;
    });
    if (images.some(img => img instanceof Promise)) this._whenDecoded(Promise.all(images), install);
    else install(images);
  },
  // Install a volume with its pixels, unless its file cannot be read.
  _whenVolume(volume, install) {
    if (volume.slices) this._whenCubeFaces(volume.slices, slices => install({ ...volume, slices }));
    else if (volume.rgba) install(volume);
    else this._whenDecoded(this._decodeURL(volume.urls, volume.base, { volume: true, generation: volume.refresh }),
      voxels => { if (voxels) install({ ...volume, ...voxels }); });
  },
  // The voxels of a volume file, or null for any other.
  _decodeVoxels(bytes) {
    const br = this.browser, { b, M } = br;
    return b.scoped(a => {
      const data = a.bytes(bytes.length), out = a.out();
      M.HEAPU8.set(bytes, data);
      if (b.fn.x3d_voxels_decode(data, bytes.length, out) !== C.X3D_OK) return null;
      const voxels = b.u32(out);
      try {
        const { width, height, depth, components, rgba } = br._read('x3d_voxel_data', b.fn.x3d_voxels_view, voxels);
        return { width, height, depth, components, rgba: M.HEAPU8.slice(rgba, rgba + width * height * depth * 4) };
      } finally { b.fn.x3d_voxels_free(voxels); }
    });
  },
  _whenDecoded(decoded, install) {
    if (decoded.image !== undefined) { install(decoded.image); return; }
    const p = decoded.then(install).finally(() => this.pending.delete(p));
    this.pending.add(p);
  },
  async _fetchImage(urls, base, cube, volume) {
    let error = '';
    for (const u of urls) {
      try {
        const res = await fetch(resolveURL(u, base));
        if (!res.ok) { error = `HTTP ${res.status}`; continue; }
        const blob = await res.blob(), head = new Uint8Array(await blob.arrayBuffer());
        if (cube && String.fromCharCode(...head.subarray(0, 4)) === 'DDS ') {
          const image = ddsCube(head, this.device.limits.maxTextureDimension2D);
          if (image === undefined) { error = 'malformed or unsupported DDS'; continue; }
          return image;
        }
        const voxels = volume && this._decodeVoxels(head);
        if (voxels) return voxels;
        const bmp = await createImageBitmap(blob, { colorSpaceConversion: 'none', premultiplyAlpha: 'none', imageOrientation: 'flipY' });
        // A successfully resolved 2D image stops URL fallback but has no cube layers.
        if (cube) { bmp.close(); return null; }
        const d = this.device, t = d.createTexture({ size: [bmp.width, bmp.height], format: 'rgba8unorm',
          usage: GPUTextureUsage.COPY_DST | GPUTextureUsage.COPY_SRC | GPUTextureUsage.RENDER_ATTACHMENT });
        d.queue.copyExternalImageToTexture({ source: bmp, flipY: false }, { texture: t, premultipliedAlpha: false }, [bmp.width, bmp.height]);
        const row = Math.ceil(bmp.width * 4 / 256) * 256, buf = d.createBuffer({ size: row * bmp.height, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
        const enc = d.createCommandEncoder();
        enc.copyTextureToBuffer({ texture: t }, { buffer: buf, bytesPerRow: row }, [bmp.width, bmp.height]);
        d.queue.submit([enc.finish()]);
        await buf.mapAsync(GPUMapMode.READ);
        const src = new Uint8Array(buf.getMappedRange()), rgba = new Uint8Array(bmp.width * bmp.height * 4);
        for (let y = 0; y < bmp.height; y++) rgba.set(src.subarray(y * row, y * row + bmp.width * 4), y * bmp.width * 4);
        buf.unmap(); buf.destroy(); t.destroy();
        return { width: bmp.width, height: bmp.height, depth: 1, rgba, alpha: imageAlpha(head, rgba) };
      } catch (e) { error = e.message; }   // next url
    }
    if (error) this.browser.dispatchEvent(new CustomEvent('resource',
      { detail: { url: resolveURL(urls.at(-1), base).href, kind: 'texture', state: 'failed', error } }));
    return null;
  }
};
