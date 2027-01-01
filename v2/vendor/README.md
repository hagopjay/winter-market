Engines served with v2, unmodified:

| folder | what | version | licence |
|---|---|---|---|
| `x_ite` | [X_ITE](https://create3000.github.io/x_ite/) from npm `x_ite` | 16.9.3 | MIT, see `LICENSE.md` |
| `x3dom` | [X3DOM](https://www.x3dom.org/) from npm `x3dom` | 1.8.3 | MIT or GPL-3.0; used under MIT |
| `x3dcpp` | [x3d-cpp](https://github.com/delta9000/x3d-cpp) `examples/web`, target `x3d_viewer` | commit `60e4639` | MIT, see `LICENSE` |

x3d-cpp was built with emsdk 7.0.5, Draco 1.5.9 and Slang 2026.24.2:

    python3 examples/web/gen_bindings.py adapters/c_api/include/x3d/x3d_c.h $W/gen
    emcmake cmake -S examples/web -B $W/wasm -G Ninja -DX3D_WEB_GEN_DIR=$W/gen
    cmake --build $W/wasm --target x3d_viewer
    python3 examples/web/gen_shaders.py examples/web/shaders/modules.json browser webgpu/shaders.js

`webgpu/glsl.wasm` is left out: x3d-cpp loads it only for scenes with their own GLSL shaders, and this one has none.

three.js and Babylon.js come inside `../../x3d-three.js` and `../../x3d-babylon.js`; xgpu is `../../pkg`.
