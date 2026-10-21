# AmigaOS MiniGL backend (`RW_MINI`)

`src/mini/` is a fixed-function backend that renders librw scenes through the
PiStorm3D shared **minigl.library 29.x** (`proto/minigl.h` dispatch ABI). It has
no shaders, no VBOs and no vertex-shader lighting: geometry is instanced into
interleaved client arrays and drawn with `glVertexPointer`/`glDrawElements`,
while Im2D/Im3D use immediate mode.

Select the backend at build time with `-DRW_MINI`. `RW_MINI` also selects the
`mini` RWDEVICE in `src/rwbase.h`.

## The two seams

The backend deliberately touches the rest of librw (and its host) in only two
places, both small and single-purpose:

| Concern | File |
| --- | --- |
| MiniGL ABI (`<proto/minigl.h>` dispatch) | `src/mini/mglapi.h` |
| Host services + feature options | `src/mini/rwminihost.h` |

### `mglapi.h`

Exposes one lowercase call surface for the rest of the backend on top of the
minigl.library 29.x dispatch ABI.

### `rwminihost.h` / `rwminihost.cpp`

The backend's single contact point with its host application. `rwminihost.cpp`
provides **weak** defaults, so librw builds and links standalone:

- `rwminiHostLog`, `rwminiHostDelay`, `rwminiHostFrontScreen` -- weak no-ops.
- `rwminiHostFopen` -- weak default is the C library's `fopen`.
- `RwMiniOptions` / `rwminiSetOptions` -- the render-path feature switches
  (`vertexArrays`, `lockArrays`, `lockWin`, `motionBlur`, `drawSort`, `texUniq`,
  `matfx`, `windowed`; CPU per-vertex LIGHT shading is unconditional). An
  application supplies strong definitions and calls `rwminiSetOptions()` before
  opening the device.

There are no application types or symbols in the backend: `amiga_boot_*`-style
hooks and all profiler/timing hooks are gone.

## Portable, testable extraction

The parts that can be exercised without a GPU live in dependency-free headers,
shared by the backend and host tests:

- `src/mini/minidecode.h` -- texture decode/convert/downscale.
- `src/mini/minibmp.h` -- BMP header/pixel decode.
- `src/mini/miniskin.h` -- CPU skinning math.
- `src/mini/minilight.h` -- per-vertex LIGHT shading math.
- `src/mini/miniarray.h` -- client-array submission policy and chunk sizes.
- `src/mini/miniatlas.h` -- texture packing / UV-transform math.

## Building

The core and the extraction headers build anywhere:

```sh
cmake -S . -B build-null -DLIBRW_PLATFORM=NULL -DLIBRW_TOOLS=OFF -DLIBRW_INSTALL=OFF
cmake --build build-null -j
```

The MINI backend itself needs the AmigaOS minigl.library 29.x headers
(`<proto/minigl.h>`), so it is cross-built, e.g. with the
`amigadev/m68k-amigaos-gcc` toolchain:

```sh
cmake -S . -B build-mini -DLIBRW_PLATFORM=NULL -DLIBRW_BUILD_MINI=ON \
      -DCMAKE_TOOLCHAIN_FILE=<m68k-amigaos-toolchain>
cmake --build build-mini -j
```
