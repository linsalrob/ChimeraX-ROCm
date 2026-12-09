# Compatibility matrix

"Tested" means the full test suite (`tests/run_tests.slurm`) passed on that configuration and the
job is recorded in `docs/VALIDATION.md`. Everything else is **untested** until demonstrated; it is
listed because the code is not specific to it, not because it is expected to work.

**Status for 0.3.0b1 (9 December 2026).** Verified only on MI250X, ROCm 7.0.1 and the ChimeraX 1.13
release candidate, by the developer: the full suite passed on a clean install from the public
snapshot (job 54376713). **An independent human install and test is pending**
(`docs/INDEPENDENT_TEST.md`), as is any numbered ChimeraX release.

## GPUs

| GPU (architecture) | ROCm | Status | Notes |
| --- | --- | --- | --- |
| AMD Instinct MI250X (gfx90a), one GCD | 7.0.1 | **Tested** (Setonix) | All results in this repository |
| AMD Instinct MI210 / MI250 (gfx90a) | 7.x | Untested | Same ISA as MI250X; build unchanged |
| AMD Instinct MI300A / MI300X (gfx942) | 7.x | Untested | Build with `OFFLOAD_ARCH=gfx942` |
| AMD Instinct MI350 / MI355X (gfx950) | 7.x | Untested | Build with `OFFLOAD_ARCH=gfx950`; needs a ROCm release that supports it |
| AMD Radeon / Radeon Pro (RDNA 2/3/4, gfx103x/gfx110x/gfx120x) | 6.x/7.x | Untested | These GPUs have a graphics pipeline, so ChimeraX's own OpenGL path may already be accelerated there; the bundle is aimed at compute-only accelerators. Wave32 hardware: kernels make no wavefront-size assumptions, but this is unverified |
| NVIDIA GPUs | — | Not supported | HIP-on-CUDA is possible in principle; not attempted |
| No GPU | — | **Tested** (Setonix CPU node) | `rocm backend` falls back to ChimeraX's OpenGL (llvmpipe) with a log message; `rocm save` refuses |

## ChimeraX

| ChimeraX | Python | Status | Notes |
| --- | --- | --- | --- |
| 1.13rc202611192222 (Ubuntu 26.04 deb, Singularity) | 3.14 | **Tested** | All results in this repository |
| 1.13 final | 3.14 | Untested | Expected identical to the RC for the graphics code cited in `LICENSING_AUDIT.md`; re-run the suite |
| 1.12 (current production release, June 2026) | see release | Untested; **validation requested** | Needs a licensed container: `docs/INDEPENDENT_TEST.md` |
| 1.10–1.11 | see release | Untested | `pyproject.toml` allows ChimeraX-Core ≥ 1.10; the bundle relies on `View.image_rgba(camera=…)`, `Drawing.on_top`, `View.near_far_distances` and the `'shape changed'` trigger |
| ≤ 1.9 | — | Not supported | |

The bundle patches two ChimeraX internals at run time (`chimerax.image_formats.save.save_image` and
`View.image_rgba`). A ChimeraX release that renames or changes them breaks the backend; the
fallback cannot help in that case. `docs/upstream/renderer_provider_api.md` proposes a supported
interface to RBVI.

## Software stack

| Component | Tested | Notes |
| --- | --- | --- |
| ROCm / HIP | 7.0.1 (`hipcc` HIP 7.0.51831, AMD clang 20) | ROCm 6.3 is also installed on Setonix; not tested. The library's RUNPATH is the build's ROCm |
| Container runtime | Singularity CE 4.1.0, `--rocm` | Apptainer and podman untested. `-B /dev/dri` fails on Setonix (binds are `nodev`) and is not needed |
| Host OS / driver | SLES 15 SP7, kernel 6.4, amdgpu 6.14.14 | |
| OpenGL in the same process | Mesa 26.0.8 llvmpipe (`LIBGL_ALWAYS_SOFTWARE=1`) | Needed for fallback, labels and overlays |
| HIP RT (optional, **experimental**) | 3.2.0, commit e3e2581, built with GCC | Software BVH traversal on gfx90a; HIPRT#75 workaround. Concurrent first use with an empty kernel cache can silently build a wrong BVH (HIP RT/Orochi cache race: in a standalone reproducer, 10 of 40 trials of 8 processes had at least one silently wrong BVH, and 7 had a crash): the bundle serialises first use with a file lock and refuses images that fail a coverage check. Warm the cache with one process before running many. From 0.3.0b2, `method rt` refuses clip planes, transparency, silhouettes, non-default per-drawing flags and ChimeraX-style orthographic supersampling, which it does not implement |

## Rendering features

| Feature | Status |
| --- | --- |
| Triangles: cartoons, sticks, spheres, surfaces, shapes; instancing; vertex and instance colours | Reproduced (≥ 53 dB against OpenGL) |
| Lighting: default, simple, soft, full, flat, gentle; key shadow; multishadow ambient occlusion; depth cue | Reproduced |
| Single-layer transparency; silhouettes | Reproduced |
| Perspective (mono) and orthographic cameras | Reproduced (orthographic: ChimeraX's half-pixel supersampling by default) |
| Near/far clipping, up to 8 clip planes | Reproduced (far-plane clipping enforced from 0.3.0b2) |
| `material.transparent_cast_shadows` | Reproduced from 0.3.0b2 (earlier versions ignored it) |
| On-top 3D labels, 2D labels, colour keys and other 2D overlays | Composited from ChimeraX's own OpenGL rendering |
| Labels with `onTop false`, textures, mesh/dot styles, volume image styles, selection/highlight outlines, stereo/360 cameras, `pixelSize`, more than 8 clip planes | **Not reproduced**: `rocm save` refuses; the backend falls back to OpenGL |
| Very large screen-space triangles | Reproduced, but slow (one thread per triangle) |

## Known limitations

- Host memory grows when many different structures are opened in one ChimeraX session. A matched
  OpenGL control shows that the growth comes from ChimeraX, not the backend (`VALIDATION.md`); for
  very long batches, restart ChimeraX every few thousand structures.
- Agreement with ChimeraX's renderer is close but not bit-exact: differences are confined to triangle
  edges and silhouettes (`VALIDATION.md`).
- The backend replaces two ChimeraX internals at run time (see above).
