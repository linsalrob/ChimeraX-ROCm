# Changelog

## 0.4.1 (2026-12-09)

Metadata only; the code is unchanged from 0.4.0.

- Added `.zenodo.json` so that Zenodo can archive releases. Zenodo refused 0.4.0 because it reads
  only a single licence from `CITATION.cff`, which lists three. The Zenodo record gives the licence
  as "Other (Open)" and states the breakdown (MIT, LGPL-2.1-only, CC BY 4.0, CC0) in its notes.
  `CITATION.cff` still lists all three licences.

## 0.4.0 (2026-12-09)

Fixes from a second independent code review (OpenAI Codex, of 0.3.0b2, 9 December 2026); see
`docs/CODE_AUDIT.md`.

- **Licensing boundary:** the HIP RT light colour products (reflectivity × intensity × colour) were in
  the MIT file `chxhiprt.cpp`, although the licensing audit classifies them as translated from
  ChimeraX. They are now `chx_rt_light_products` in the LGPL-2.1-only `chimerax_shading_rt.h`, and
  the licensing check detects them in MIT files.
- **Mesh API:** `render_meshes` and `GPUScene.set_meshes` took the native vertex and triangle counts
  from the arrays as given, so flat `(3n,)` arrays made the library read past the end of the
  buffer. Every array is now reshaped and checked once, and the counts come from the checked arrays.
- **Image size:** width × supersample and height × supersample are checked in Python and in both C
  libraries before any 32-bit arithmetic (signed overflow was possible).
- **HIP RT runs in a worker process** (`hiprt_worker.py`) with the cache directory as its working
  directory, instead of changing ChimeraX's working directory for the whole process. A crash inside
  HIP RT now fails the save instead of ending ChimeraX. `libchxhiprt.so` no longer has a run path to
  the build machine's HIP RT; the worker loads HIP RT's library from `$HIPRT_PATH`.
- HIP RT's first render keeps the cache lock until a render passes the coverage check (a refused
  render no longer counts as a successful first use).
- **Thread safety:** the cached upload-and-render sequence holds one lock, so concurrent callers
  cannot render each other's geometry; `GPUScene` creation holds the library lock.
- **Asynchronous saving:** a pending write failure no longer stops `rocm backend off` half way (the
  save hooks are restored, then the error is reported); a write failure found only at exit makes
  ChimeraX exit with status 1 instead of 0.
- `rocm export` refuses scenes with content it would omit, unless `allowUnsupported true`.
- **Release:** the wheel is built from an export of the committed tree; the wheel check requires the
  exact expected contents; libraries with a run path outside ROCm are refused.
- Tests: malformed-array and size cases for every mesh entry point, a blocking bounded-queue test,
  backend-off-after-failure and exit-status tests, an export refusal case, and HIP RT worker checks.
- Not changed: the key-light shadow direction is computed from the camera-relative light direction
  even when lights do not move with the camera. This matches ChimeraX's own `opengl.py` (1531–1535),
  so the images match ChimeraX.

## 0.3.0b2 (2026-12-09, public beta, pre-release)

Fixes from an independent code review (OpenAI Codex, 9 December 2026); see `docs/CODE_AUDIT.md`.

- **HIP RT (`method rt`) no longer renders features it does not implement.** Clip planes,
  transparency, transparent shadow casters, silhouettes, non-default per-drawing flags, ChimeraX-style
  orthographic supersampling and unsupported content are refused before rendering. (Scenes showing atoms
  with a cartoon are now refused: their ribbon tethers are semi-transparent, and 0.3.0b1 drew them
  opaque.) Near/far
  clipping is now implemented. The coverage check also refuses images with extra geometry.
- HIP RT releases its context, events and device memory on every path, including errors.
- **Asynchronous saving:** an OpenGL fallback (or `rocm save`) to a path with a queued GPU write
  now waits for it, so the later image is the one kept; temporary files use `mkstemp`;
  `rocm backend off` closes the writer.
- **Rasteriser:** far-plane clipping is enforced; `material.transparent_cast_shadows` is honoured.
- Every library call, including the flat `Renderer.render`/`visibility` API, validates input
  and holds the GPU lock; the C library repeats the index check. Validation errors fall back to
  OpenGL instead of escaping.
- A failure in ChimeraX's structure update is no longer ignored (it falls back or refuses).
- Tests: kernel test checks near/far clipping and input validation; new transparent-shadow,
  async-ordering, writer-lifecycle and HIP RT refusal cases; `run_tests.slurm` rejects stale reports
  and counts each stage's exit status.
- Release: the default build removes a stale `libchxhiprt.so`; `make_release.sh` refuses it unless
  requested and records library dependencies; the licensing check pins the LGPL files by hash and
  is described as a regression guard.

## 0.3.0b1 (2026-12-09, public beta, pre-release)

First public release. The code is 0.3.0rc1 plus the changes below; the validation in
`docs/VALIDATION.md` was run on 0.3.0rc1.

- HIP RT (`method rt`) is labelled **experimental**: the first use in a session logs a warning, and
  the README explains the cold-cache concurrency problem and its safeguards (file lock and coverage
  check). The rasteriser, the default path, is unaffected.
- Leak test: a matched OpenGL control shows that the host-memory growth on varied scenes comes from
  ChimeraX's structure loading, not from the backend (`docs/VALIDATION.md`).
- Benchmark and test job scripts take the ChimeraX image, data and output paths from environment
  variables instead of the developer's paths; the independent-test handoff is generic.
- Project URL is now https://github.com/linsalrob/ChimeraX-ROCm.
- Benchmarks re-run on 9 December 2026 on distinct nodes with 0.3.0b1, replacing the 8 December
  figures, which were affected by a temporary CPU slowdown: whole job 32× (31–43×), 196× per
  structure with ambient occlusion, 194–204× for movie recording (`docs/VALIDATION.md`).
- Standalone HIP RT cold-cache reproducer (`docs/upstream/hiprt_cache_race/`).
- Manuscript: revised after an independent review (node counts, timing periods, cost accounting,
  difference distribution, limitations); figures regenerated; leak and concurrency data collected.
- REUSE: a file's own SPDX header now takes precedence over the `docs/**` default.

## 0.3.0rc1 (2026-12-09, release candidate, unpublished)

- **Licensing:** copyright holder recorded as Robert A. Edwards (confirmed by the copyright holder). The
  ChimeraX-derived code moved, unchanged, into three LGPL-2.1-only files (`hip/chimerax_shading.h`,
  `hip/chimerax_shading_rt.h`, `src/chimerax_shadows.py`); every other source file is now MIT
  (`chxhip.hip`, `chxhiprt.cpp` and `scene.py` were LGPL-2.1-only in 0.2.0rc1). The rasteriser is in
  `hip/raster.h` and the C API in `hip/chx_api.h`. Documentation is CC BY 4.0 and benchmark data
  CC0 1.0 (`REUSE.toml`). The move changes no formula: images match 0.2.0rc1 except 21 of 11.25 million pixels (0.0002%) that differ by one 8-bit level (floating-point rounding after the code moved; job 54347372).
- `build_hip.sh --mit-only`: an MIT-only rasteriser library with a generic shading model
  (`hip/basic_shading.h`). It is not ChimeraX-compatible, so the bundle falls back to OpenGL with it
  unless `CHIMERAX_ROCM_ALLOW_BASIC_SHADING=1`; `rocm info` reports the shading model.
- Fixes: `method rt` did not compile in 0.2.0rc1 (now tested by `tests/test_rt.py`); `asyncSave false`
  leaked the writer's threads; HIP RT cold-cache race between processes (lock around each process's
  first HIP RT render, plus a coverage check that refuses ray-traced images missing geometry); HIP RT
  wrote part of its kernel cache to `./cache` in the working directory (calls now run from the cache
  directory).
- `tools/check_licensing.py` (SPDX/REUSE coverage, UCSF notice in LGPL files, no derived code in MIT
  files, wheel allow-list), run by `tools/make_release.sh`, which also writes a git bundle.
- Validation: the complete PHROG_structures set against the published images
  (`benchmarks/batch_validate.*`), a long-running memory/resource test (`tests/test_leak.py`),
  concurrent HIP RT first-use compilation, a resolution sweep (`benchmarks/resolution.py`), repeated
  benchmarks across nodes with a node-speed probe, and movie encode timing.
- Documentation: `docs/COMPATIBILITY.md`, `docs/INDEPENDENT_TEST.md`, `docs/manuscript/`.

## 0.2.0rc1 (2026-12-08, release candidate, unpublished)

- **Licensing:** files containing code translated or adapted from UCSF ChimeraX
  (`hip/chxhip.hip`, `hip/chxhiprt.cpp`, `src/scene.py`) are now LGPL-2.1-only, with the UCSF notice
  embedded; all other files are MIT. SPDX identifiers on every file; `LICENSES/`, `NOTICE`,
  provenance audit `docs/LICENSING_AUDIT.md`; legal files are shipped in the wheel.
- On-top drawings (3D labels) and 2D overlays (2D labels, colour keys) are composited from ChimeraX's
  own OpenGL over the GPU image instead of being refused.
- Orthographic view vector follows ChimeraX (`normalize(eye-space position)`); this fixes the residual
  orthographic difference (45.8 → 54.7 dB). New `orthoSampling chimerax|full` option (default `chimerax`).
- `asyncSave`: bounded queue, atomic replacement, per-path ordering, error propagation, and flush
  before `movie encode`, exit and session save/close; ordinary saves stay synchronous.
- Cache invalidation follows ChimeraX `shape changed` triggers.
- Robustness: host-side validation of triangle indices (a GPU fault would abort the process), a GPU
  memory pre-check, grid-limit checks, and a lock serialising GPU calls.
- Tests: `test_cache.py`, `test_async.py`, label/overlay cases, and `tests/data/fetch_test_data.sh`
  with checksums.

## 0.1.0 (2026-12-08, unreleased)

- HIP visibility-buffer rasteriser reproducing ChimeraX 1.13 lighting, key shadows, multishadow
  ambient occlusion, single-layer transparency, silhouettes and depth cue.
- Clip planes (per fragment, including the shadow passes), near-plane clipping of triangles, and the
  per-drawing flags `use_lighting`, `accept_shadow`, `accept_multishadow`, `allow_depth_cue` and
  `allow_clipping`.
- Two-sided lighting by triangle winding (`gl_FrontFacing`), and ChimeraX's half-pixel orthographic
  supersample spread.
- Unsupported content (2D overlays, labels/textures, mesh/dot styles, highlight outlines,
  custom-rendered drawings, stereo cameras) is detected: `rocm save` refuses, and `rocm backend`
  falls back to OpenGL.
- `rocm backend` covers both `save` and `View.image_rgba` (movie recording); geometry and shadow maps
  are cached across frames.
- Optional HIP RT ray-traced mode (`method rt`).
- ChimeraX bundle packaging, `install.sh`, and a regression suite against ChimeraX's own renderer.
