# ChimeraX-ROCm

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25008812.svg)](https://doi.org/10.5281/zenodo.25008812)

Headless GPU rendering for [UCSF ChimeraX](https://www.rbvi.ucsf.edu/chimerax/) on AMD
Instinct GPUs that have no graphics pipeline, such as the MI250X on Pawsey's Setonix. Images are
rendered by a HIP compute rasteriser, with no OpenGL, EGL or Vulkan. It reproduces ChimeraX's own
lighting, key-light shadows, 64-direction multishadow ambient occlusion, single-layer
transparency and silhouettes.

Status: **0.4.1, public beta.** Verified only on MI250X with ROCm 7.0.1 and a
ChimeraX 1.13 release candidate; an independent install test and ChimeraX 1.12 are pending
([`docs/COMPATIBILITY.md`](docs/COMPATIBILITY.md)). Please report problems as GitHub issues. Matches ChimeraX 1.13's published images of
all 45,754 PHROG_structures at a median of 59.7 dB PSNR (minimum 52.4 dB) with no fallbacks; passes
36/36 feature tests, 17/17 cache-invalidation steps, 14/14 asynchronous-save tests and the HIP RT tests.
On one MI250X GCD it is about 200× faster than llvmpipe on 8 cores for `lighting full`/`soft`
images and for movie recording, 3× for small default-lit images, and 32× for a mixed 400-structure
batch (repeated runs on distinct nodes; `docs/VALIDATION.md`). Tested only on MI250X
(`docs/COMPATIBILITY.md`). See
[`docs/VALIDATION.md`](docs/VALIDATION.md), [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md),
[`docs/INSTALL.md`](docs/INSTALL.md) and [`docs/TECHNICAL_SUMMARY.md`](docs/TECHNICAL_SUMMARY.md).

## Commands

| Command | What it does |
| --- | --- |
| `rocm backend [true\|false] [fallback B] [compressLevel 0-9] [asyncSave B]` | Route ordinary `save image.png …` commands and movie frames (`View.image_rgba`) through the GPU. Existing scripts need no changes. |
| `rocm save FILE [width W] [height H] [supersample N] [transparentBackground B] [method raster\|rt] [allowUnsupported B]` | Save a GPU-rendered image explicitly. Refuses if the scene contains anything the GPU path does not reproduce. |
| `rocm wait` | Wait for asynchronous image writes. |
| `rocm export FILE.npz [allowUnsupported B]` | Write the flattened scene and render parameters (for standalone use or debugging). Refuses a scene with content the GPU path does not draw, unless `allowUnsupported true` (which omits it, with a warning). |
| `rocm info` | Show the HIP device and what the GPU path would render. |

Setting the environment variable `CHIMERAX_ROCM_BACKEND=1` turns `rocm backend on` at startup,
so a production script runs completely unmodified. `CHIMERAX_ROCM_ASYNC_SAVE=1` and
`CHIMERAX_ROCM_COMPRESS_LEVEL=N` set the PNG options:

```bash
LIBGL_ALWAYS_SOFTWARE=1 singularity exec --rocm --env CHIMERAX_ROCM_BACKEND=1 \
    -B /scratch,/software,/opt/rocm-7.0.1 chimerax.sif chimerax --offscreen --nogui --exit render.cxc
```

**Never silently wrong.** Anything visible that the GPU path does not reproduce is detected:

- 2D overlays;
- labels and other textured drawings;
- custom-rendered drawings (volume image styles, arrows, colour keys, …);
- mesh/dot styles;
- selection highlight outlines;
- `on_top` overlays;
- stereo/360 cameras;
- more than 8 clip planes;
- `pixelSize`;
- no usable GPU.

`rocm save` then refuses. With the backend on, that save goes to ChimeraX's own OpenGL instead and
the log says why; `fallback false` makes it an error. Clip planes (up to 8), near- and far-plane
clipping, `transparent_cast_shadows` and the per-drawing flags (`use_lighting`, `accept_shadow`,
`accept_multishadow`, `allow_depth_cue`, `allow_clipping`) **are** reproduced by the rasteriser.
This list and these guarantees are for the default rasteriser; the optional ray-traced mode
reproduces less and refuses more (below).

`LIBGL_ALWAYS_SOFTWARE=1` matters on GPU nodes. With `--rocm` alone, Mesa picks the radeonsi
driver, which cannot create a context on a compute-only GPU, and ChimeraX's own OpenGL (and so
the fallback) is then unavailable. With it, llvmpipe and HIP coexist in one process.

## Build and install

Requirements: ROCm with `hipcc` (tested with 7.0.1), ChimeraX ≥ 1.10 (tested with 1.13), and a
GPU the HIP code targets (default `gfx90a`).

```bash
./build_hip.sh                                   # src/lib/libchxhip.so  (OFFLOAD_ARCH, ROCM to override)
chimerax --nogui --exit --cmd "devel install $PWD"
```

The library's rpath points at `$ROCM/lib`. Inside a container, bind that directory, for example
`-B /opt/rocm-7.0.1`; the container's own libraries satisfy the rest (`libnuma`, `libdrm`, `libelf`).
To reinstall a version that is already loaded, use `toolshed uninstall ChimeraX-ROCm` first: the
bundle is imported at startup (`custom-init`), so ChimeraX otherwise defers the reinstall.

### Optional, experimental: ray-traced mode (`method rt`)

```bash
git clone https://github.com/GPUOpen-LibrariesAndSDKs/HIPRT   # tested at e3e2581 (3.2.0), MIT
./install.sh --hiprt /path/to/HIPRT                           # also builds and installs libchxhiprt.so
export HIPRT_PATH=/path/to/HIPRT                              # HIP RT compiles kernels at run time
```

This traces exact shadow and ambient-occlusion rays instead of using shadow maps, giving slightly
crisper contact shadows. The first use compiles kernels for about 40 s; they are cached in
`$CHIMERAX_ROCM_HIPRT_CACHE` (default `~/.cache/ChimeraX-ROCm/hiprt`).

This mode is **experimental** and reproduces only opaque, lit geometry: ChimeraX lighting, key-light
shadows, multishadow ambient occlusion, depth cue and near/far clipping. It **refuses** (`rocm save`
raises an error and writes nothing) any scene with clip planes, transparency, transparent shadow
casters, silhouettes, drawings with non-default lighting/shadow/clipping flags, orthographic
supersampling with ChimeraX's half-pixel spread (use `orthoSampling full`), or content the rasteriser
cannot draw (unless `allowUnsupported true`, which omits that content). Note that showing atoms together with a
cartoon draws ChimeraX's semi-transparent ribbon tethers, so such scenes are refused; 0.3.0b1 drew
the tethers opaque.

When several processes compile HIP RT kernels into an empty cache at
the same time, HIP RT can occasionally load a broken kernel and return success (1 of 5 trials with 8
processes). The bundle serialises each process's first render with a file lock and refuses any
ray-traced image whose coverage differs from the rasteriser's by more than 10% in either direction,
so such a failure raises an error rather than saving a wrong image. The coverage check cannot
detect wrong colours or shading inside the covered area. Warm the cache with one process before
starting many.

From 0.4.0 each ray-traced render runs in a short-lived worker process (`hiprt_worker.py`) whose
working directory is the cache directory, because HIP RT writes part of its cache to `./cache`, a
path it does not let callers change. ChimeraX's own working directory is never changed, and a crash
inside HIP RT ends the worker (the save fails with an error) instead of ChimeraX. The worker loads
HIP RT's library from the built HIP RT tree in `$HIPRT_PATH` (`dist/bin/Release/libhiprt*.so`), so
`libchxhiprt.so` no longer records the build machine's HIP RT path.

## Environment variables

| Variable | Meaning |
| --- | --- |
| `CHIMERAX_ROCM_BACKEND` | `1` turns the backend on at startup |
| `CHIMERAX_ROCM_LIBRARY` | Path to `libchxhip.so` (default: the bundle's `lib/`) |
| `CHIMERAX_ROCM_PATH` | ROCm root for the HIP RT preload (default `/opt/rocm-7.0.1`) |
| `CHIMERAX_ROCM_HIPRT_LIBRARY`, `HIPRT_PATH`, `CHIMERAX_ROCM_HIPRT_CACHE` | `method rt` only |

## Testing

Fetch the public inputs with `tests/data/fetch_test_data.sh` (checksums verified), then
`sbatch --account=<project>-gpu --export=ALL,CHIMERAX_SIF=... tests/run_tests.slurm` runs everything
on one GPU in about 13 minutes (see `docs/INSTALL.md`):

- `test_kernel.py`: exact visibility against a CPU ray caster;
- `test_suite.py`: 36 cases covering geometry, colours, lighting presets, shadows, transparency,
  silhouettes, perspective and orthographic projection, clip planes, near-plane clipping,
  per-drawing flags, labels and 2D overlays, and refusal/fallback for unsupported content (including `rocm export`). Each
  compares against ChimeraX's own `save` in the same session;
- `test_cache.py`: no stale frames across scene changes (cached output must equal uncached);
- `test_async.py`: bounded, atomic, ordered asynchronous saving, failure propagation, shutdown (a
  write failure found at exit gives exit status 1) and kill;
- `regress.py`: a structure directory, with a PSNR threshold.

It exits non-zero on any failure.

## Layout

```text
pyproject.toml        bundle metadata (ChimeraX bundle builder)
build_hip.sh          builds src/lib/*.so (not committed)
hip/chxhip.hip        HIP renderer: shading kernel, host code, scene cache, C API            (MIT)
hip/raster.h          rasteriser: instancing, clip planes, shadow maps, visibility buffer,
                      near-plane clipping, blending, supersample resolve                      (MIT)
hip/chx_api.h         C API structs                                                          (MIT)
hip/chimerax_shading.h  ChimeraX lighting, depth cue, silhouettes                  (LGPL-2.1-only)
hip/basic_shading.h   generic shading for the MIT-only build                                 (MIT)
hip/chxhiprt.cpp      optional HIP RT renderer                                               (MIT)
hip/chimerax_shading_rt.h  ChimeraX lighting for HIP RT                            (LGPL-2.1-only)
src/__init__.py       bundle API: lazy command registration, CHIMERAX_ROCM_BACKEND at startup
src/cmd.py            commands and the `save` backend
src/scene.py          scene extraction, camera, lighting parameters, caching (no OpenGL)     (MIT)
src/chimerax_shadows.py  ChimeraX shadow-map transforms, caster selection        (LGPL-2.1-only)
src/renderer.py       ctypes interface to libchxhip.so
src/raytrace.py       ctypes interface to libchxhiprt.so
tests/                kernel test, feature suite, structure regression, run_tests.slurm
docs/                 INSTALL, ARCHITECTURE, VALIDATION, TECHNICAL_SUMMARY
examples/             Slurm job and movie example
install.sh            reproducible build + install + smoke test
ATTRIBUTION.md        third-party licences and attribution; CITATION.cff, CHANGELOG.md
```

## Known limitations (0.4.1)

- Orthographic images reproduce two ChimeraX behaviours exactly: the view vector
  `normalize(eye-space position)` and the half-pixel supersample spread (see
  `docs/upstream/chimerax_ortho_supersample.md`). `orthoSampling full` gives correct full-pixel
  antialiasing, which differs from ChimeraX.
- Labels with `onTop false` (they need the scene's depth), volume image styles, mesh/dot styles and
  selection highlight outlines are not rendered on the GPU: `rocm save` refuses, and the backend falls
  back to OpenGL.
- On-top labels and 2D overlays are composited from ChimeraX's OpenGL, so they need it available
  (`LIBGL_ALWAYS_SOFTWARE=1` on GPU nodes). At their edges under supersampling the composite is a
  close approximation (48–55 dB in tests).
- One thread per triangle, so very large screen-space triangles are slow.
- Tested only on MI250X (gfx90a), ROCm 7.0.1 and ChimeraX 1.13rc202611192222. Anything else is
  proposed compatibility, not tested.

## Citing

Please cite the archived release and UCSF ChimeraX. All versions of ChimeraX-ROCm are archived on
Zenodo under the concept DOI [10.5281/zenodo.25008812](https://doi.org/10.5281/zenodo.25008812),
which always resolves to the latest version; 0.4.1 is
[10.5281/zenodo.25008813](https://doi.org/10.5281/zenodo.25008813). Citation details are in
`CITATION.cff` (GitHub's "Cite this repository" button reads it).

## Licence

Copyright (c) 2026 Robert A. Edwards. **Original code is MIT**; documentation is CC BY 4.0;
benchmark data are CC0. Three small files contain code translated or adapted from UCSF ChimeraX's
graphics bundle (offered upstream under LGPL-2.1) and are **LGPL-2.1-only**, with the UCSF notice
embedded: `hip/chimerax_shading.h` (lighting, depth cue, silhouettes), `hip/chimerax_shading_rt.h`
(the same for HIP RT) and `src/chimerax_shadows.py` (shadow-map transforms). The compiled
`libchxhip.so` includes `chimerax_shading.h` and is therefore distributed under LGPL-2.1-only as a
whole; `./build_hip.sh --mit-only` builds an MIT-only rasteriser without it (not ChimeraX-compatible).
See `LICENSE`, `NOTICE`, `LICENSES/`, `REUSE.toml`, `ATTRIBUTION.md` and the provenance audit
`docs/LICENSING_AUDIT.md`. The wheel carries the legal files in `chimerax/rocm/legal/`.

**ChimeraX itself is not included.** Obtain it from <https://www.rbvi.ucsf.edu/chimerax/> under its
own licence (UCSF ChimeraX Non-Commercial Software License). Redistributing ChimeraX, for example in a
shared container image, needs the Regents' permission. This is not legal advice; see the open
questions in the audit.
