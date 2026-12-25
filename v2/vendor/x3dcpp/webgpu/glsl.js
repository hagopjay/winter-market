// glsl.js — GLSL to WGSL for authors' shaders, by naga compiled to WebAssembly (examples/web/glsl).
// Fetched when the first world with a shader asks for it.
let compiled;

async function fetchModule() {
  const url = new URL('./glsl.wasm', import.meta.url), response = await fetch(url);
  if (!response.ok) throw new Error(`${url.pathname}: HTTP ${response.status}`);
  return WebAssembly.compile(await response.arrayBuffer());
}

/** Resolves to `wgsl(text, fragment)`, which returns the WGSL of one stage or throws its error. */
export async function loadGlsl() {
  // A failed download is tried again by the next program.
  const module = await (compiled ??= fetchModule().catch(e => { compiled = undefined; throw e; }));
  let instance = await WebAssembly.instantiate(module);
  return (text, fragment) => {
    const bytes = new TextEncoder().encode(text);
    instance ??= new WebAssembly.Instance(module);
    const { memory, input, translate, output, output_length } = instance.exports;
    try {
      const at = input(bytes.length);      // first: it can grow the memory, which replaces the buffer
      new Uint8Array(memory.buffer, at, bytes.length).set(bytes);
      const ok = translate(fragment ? 1 : 0);
      const result = new TextDecoder().decode(new Uint8Array(memory.buffer, output(), output_length()));
      if (ok) return result;
      throw new Error(result);
    } catch (e) {
      // A trap leaves the instance unusable.
      if (!(e instanceof WebAssembly.RuntimeError)) throw e;
      instance = undefined;
      throw new Error('the shader is too large or too deeply nested to compile');
    }
  };
}
