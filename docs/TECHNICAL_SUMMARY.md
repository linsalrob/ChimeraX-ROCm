# ChimeraX-ROCm: GPU rendering for UCSF ChimeraX on AMD Instinct MI250X

*Technical summary for discussion with UCSF ChimeraX developers, AMD and Pawsey. Draft for release
candidate 0.3.0rc1, 9 December 2026. Not yet published.*

## Problem

Setonix's GPU partition uses AMD Instinct MI250X accelerators. The MI250X (CDNA2) has no graphics
queue, so no OpenGL, EGL or Vulkan context can be created on it: Mesa's radeonsi refuses with "can't
create a graphics context on a compute chip". Headless ChimeraX therefore renders with llvmpipe on
the CPU. That is slow exactly where publication figures and large structure catalogues need it
(shadows, `lighting soft/full` ambient occlusion, high supersampling, movies), and on Setonix it
does not get faster with more cores.

## What we built

**ChimeraX-ROCm**, an independent ChimeraX bundle (MIT; three small files translated from ChimeraX shader and shadow code are LGPL-2.1-only). It renders the live ChimeraX scene with HIP
compute kernels on the GPU:

- No changes to ChimeraX. The scene is read through Python APIs (`Drawing`, `View`, `Lighting`,
  `Material`, `Silhouette`, `ClipPlanes`). `rocm backend on`, or `CHIMERAX_ROCM_BACKEND=1`, reroutes
  the ordinary `save` and `View.image_rgba` (movies), so **existing `.cxc` scripts run unmodified**.
- A visibility-buffer rasteriser that reimplements ChimeraX 1.13's shading: key/fill/ambient Phong,
  two-sided lighting by winding, shadow maps, 64-direction multishadow ambient occlusion with the
  same 128² tiles and PCF, single-layer transparency, silhouettes on window depth, depth cue, clip
  planes, near-plane clipping, and ChimeraX's supersample positions.
- On-top labels and 2D overlays (2D labels, colour keys) are drawn by ChimeraX's own OpenGL and
  composited exactly over the GPU image.
- **Never silently wrong.** Content the GPU path does not reproduce (labels with `onTop false`, mesh/dot
  styles, highlight outlines, volume image styles, stereo cameras) is detected. `rocm save` refuses
  it, and the backend falls back to ChimeraX's own OpenGL in the same process.
- Optional ray-traced mode using AMD HIP RT 3.2.0.

## Results (one MI250X GCD; details in `VALIDATION.md`)

| | ChimeraX llvmpipe (8 cores) | ChimeraX-ROCm |
| --- | ---: | ---: |
| Agreement with ChimeraX's published images, **all 45,754 PHROG_structures** | n/a | median 59.7 dB, minimum 52.4 dB; 0 fallbacks |
| Feature suite (lighting presets, shadows, transparency, silhouettes, clipping, orthographic, labels) | n/a | 34/34 pass, 48–60 dB |
| 400 PHROG structures, whole job including start-up (5 CPU and 8 GPU runs, distinct nodes) | 1,315–1,752 s | 40.8–42.5 s (**32×**, range 31–43×) |
| Per structure, ambient-occlusion lighting chosen by ChimeraX (n = 42; medians) | 29 s | 0.15 s (**196×**) |
| Per structure, default lighting (n = 358; medians) | 0.17 s | 0.055 s (3.0×) |
| Save only, two PHROG structures (3,354 and 14,215 atoms), 256 → 4,096 px | 3.3–24 s | 0.010–1.9 s (307–562× → 6–14×) |
| 36-frame `lighting full` movie, 640×480 ss3 (3 runs), recording | 392–424 s | 2.02–2.15 s (194–204×) |
| PHROG throughput, 8 processes per GCD (3 runs) | n/a | 31–40 images/s |

All timings are from 9 December 2026. Measurements from the afternoon of 8 December are not used:
the same CPU work ran about 1.5× slower then, and other timings changed by different factors
(`VALIDATION.md`).

## Points for UCSF ChimeraX developers

1. **A supported image-backend hook.** We currently patch `chimerax.image_formats.save.save_image`
   and `View.image_rgba`. A documented provider interface for "render this view to RGBA" would make
   alternative renderers (GPU compute, ray tracing, remote) robust across versions.
2. **Orthographic supersampling** (reproducer in `docs/upstream/`). `camera.ortho()` adds the supersample pixel shift to NDC x
   without the factor 2 used in `frustum()`, so orthographic subsamples cover only half of each
   pixel, which weakens antialiasing. We reproduce it for fidelity; it looks unintended.
3. **Documentation.** The `--offscreen` documentation still describes OSMesa; 1.13 uses EGL/llvmpipe.
4. **Licensing.** Our bundle is an original plugin (licence clause 2). Pawsey would need written
   permission to offer ChimeraX itself in a shared container or module. Can RBVI grant site-level
   redistribution for HPC centres?
5. Interest in upstreaming? The approach would also serve other GPU-only or display-less HPC systems.

## Points for AMD

1. CDNA parts have no graphics queue. Compute rasterisation and HIP RT software traversal make
   scientific visualisation feasible on them anyway. We measured about 1–2 billion rays/s with HIP RT
   on one MI250X GCD.
2. HIP RT works on gfx90a. Robustness issues found: a segfault in `hiprtBuildTraceKernels` without
   custom functions (reported as **HIPRT#75**); kernel sources located relative to the working
   directory (#7, #55); and CMake on Cray systems picking the `CC` wrapper, which links
   xpmem/MPI/libsci into `libhiprt`. New in 0.3.0rc1: with eight processes compiling into an empty
   shared kernel cache, HIP RT once printed "oroModuleLoadData failed", returned success and traced
   almost nothing (and another process aborted with `std::length_error`). Not yet reported upstream.
3. We would welcome review of the rasteriser kernels. One thread per triangle is simple, but large
   screen-space triangles serialise; binning or tiling advice would help. Validation on MI300A/MI300X
   is also of interest.

## Points for Pawsey

1. **Cost** at Pawsey's published rates (1 SU per core-hour; 64 SU per GCD-hour; to be confirmed):
   - for ambient-occlusion lighting the GPU is about 200× faster and far cheaper;
   - for small default-lit images, one GPU process per GCD can cost more than CPU per image;
     packing processes is expected to reverse that (measured only on the mixed set);
   - on the mixed PHROG set, 2.0 SU per 1,000 images with one process per GCD and 0.58 with eight,
     against 7.4 on 8 CPU cores (one process; CPU packing not tried);
   - the whole 45,754-structure collection used 11,318 GCD-seconds of allocation (201 SU), of which
     7,019 were rendering.
2. **CPU performance change.** The same fixed CPU workload took 21–24 s on GPU nodes before about
   16:00 AWST on 8 December, 35.7–35.9 s between 16:15 and 18:45, and 19.7–25.1 s on 9 December
   (different nodes before and after). Was there a configuration change (power capping, frequency
   policy, kernel or microcode)?
3. **Deployment.** The bundle installs per user from source (`install.sh`). A site module needs
   ChimeraX redistribution permission from RBVI (see above) and a pinned numbered ChimeraX release.
4. **Platform notes.** ROCm is present only on GPU and login nodes, not CPU compute nodes. GPU
   access in Singularity needs `--rocm`; `-B /dev/dri` does not work because binds are `nodev`.
   `LIBGL_ALWAYS_SOFTWARE=1` keeps llvmpipe usable next to HIP.
5. Validation: an automated suite (`tests/run_tests.slurm`) runs on one GCD in about 15 minutes.

## Status and next steps

0.3.0rc1 is validated on MI250X, ROCm 7.0.1 and ChimeraX 1.13rc. Copyright: Robert A. Edwards. MIT for
original code; LGPL-2.1-only for three files translated from ChimeraX shader and shadow code (see
`LICENSING_AUDIT.md`). Public release awaits Rob's approval; RBVI's view is a review item. Next steps:
binning for large triangles; non-on-top labels; validation on ChimeraX 1.12 and other GPUs.

Contact: Rob Edwards (Flinders University). Source and full validation: https://github.com/linsalrob/ChimeraX-ROCm
