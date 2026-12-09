# Licensing and provenance audit (release candidate 0.3.0rc1)

Dates: first audit 2026-12-08; revised 2026-12-09 for the file split. Prepared by the developing
agent for Rob Edwards. **This is not legal advice and implies no legal clearance.**

**Copyright in the original code:** Robert A. Edwards. Rob confirmed on 2026-12-08 (project records) that Rob owns the copyright in the original software and does not consider Flinders University
ownership an outstanding issue. This records Rob's confirmation; it is not an independent legal
determination.

Upstream reference: RBVI/ChimeraX `ce6f2b3fe31388d98a76a9a435da8a91a61179bb` (2026-12-07).
Installed and tested: ChimeraX 1.13rc202611192222, whose files match the lines cited below.

## 1. Upstream licence terms (verified at the pinned commit)

| Upstream file | Licence offered | "or later"? | Notice requirement |
| --- | --- | --- | --- |
| `graphics/src/fragmentShader.txt` | ChimeraX licence **or LGPL-2.1** | no (LGPL-2.1 only) | "This notice must be embedded in or attached to all copies, including partial copies, of the software or any revisions or derivations thereof." |
| `graphics/src/vertexShader.txt` | ChimeraX licence or LGPL-2.1 | no | same |
| `graphics/src/opengl.py`, `camera.py`, `view.py`, `clipping.py`, `drawing.py` | ChimeraX licence or LGPL-2.1 | no | same |
| `geometry/src/sphere.py`, `place.py`, `bounds.py` | ChimeraX licence or LGPL-2.1 | no | same |
| `image_formats/src/save.py`, `save_command/src/cmd.py` | ChimeraX licence or LGPL-2.1 | no | same |
| `movie/src/movie.py`, `moviecmd.py` | **ChimeraX licence only** (no LGPL option) | n/a | same |
| Repository `License.md` (UCSF ChimeraX Non-Commercial Software License Agreement, rev. 5 May 2020) | covers ChimeraX as a whole | n/a | clause 2: original plugins may be distributed without permission; "Improvements" (modifications/derivatives) may not |

Note a discrepancy to raise with RBVI: the per-file headers say the ChimeraX licence "covers
academic and commercial uses", while `License.md` restricts use to non-commercial purposes.

## 2. Provenance, file by file

Categories: **T** = translated/closely adapted from upstream code (treated as a derivative work);
**S** = reproduces documented behaviour or standard OpenGL/maths semantics with upstream parameter
values, written independently; **O** = original; **C** = calls ChimeraX APIs only.

In 0.3.0rc1 every **T** portion was moved, unchanged, into one of three LGPL-2.1-only files. The
remaining files contain only **S**, **O** and **C** code and are MIT. Moving code between files does
not change who wrote it: the provenance of each function is listed below, and the move changed no formula:
images match 0.2.0rc1 except 21 of 11.25 million pixels that differ by one 8-bit level, from
floating-point rounding (job 54347372).

### LGPL-2.1-only files (derived from ChimeraX)

| File | Downstream function | Upstream source | Cat. |
| --- | --- | --- | --- |
| `hip/chimerax_shading.h` | `chx_shade_lit`: two-sided normal, key/fill diffuse, Phong specular via `reflect`, `Iamb/Idiff/Ispec` combination, multishadow accumulation and `/ (0.25·n)` normalisation, view-angle alpha `1-(1-a)^(1/abs(v·N))` | `fragmentShader.txt` 428–512 | **T** |
| | light colour products (`diffuse·intensity·colour`, etc.) | `opengl.py` `_light_shader_parameter_values` 995–1033 | **T** |
| | `chx_depth_cue` (`mix(depth_cue_color, I, clamp(dim))`) | `fragmentShader.txt` 502–506 (within 428–512) | **T** |
| | `k_silhouette`: test `nf·(d0−ds) < jump·(1−(1−nf)ds)·(1−(1−nf)d0)` and disc neighbourhood | `fragmentShader.txt` 81–95; `opengl.py` `Silhouette` 1876–1950 | **T** |
| `hip/chimerax_shading_rt.h` | `chx_rt_shade` lighting, multishadow ambient (with shadow rays) and depth cue for HIP RT | `fragmentShader.txt` 428–512 | **T** |
| | `chx_rt_light_products`: light colour products for HIP RT (host code; until 0.4.0 these were in the MIT `chxhiprt.cpp`, an error found in the 0.3.0b2 review) | `opengl.py` `_light_shader_parameter_values` 995–1033 | **T** |
| `src/chimerax_shadows.py` | `shadow_params.stf()`: light frame `translation(center − r·ld)·orthonormal_frame(−ld)`, texture transform `translation((0.5,0.5,0))·scale((0.5/r,0.5/r,−0.5/r))·lvinv`, sub-texture transform | `opengl.py` `Shadow._shadow_transforms` 1590–1616 | **T** |
| | multishadow tiling `d = ceil(sqrt(n))`, `s = size // d`, tile `(l % d, l // d)` | `opengl.py` `Multishadow.use_multishadow_map` 1675–1737 | **T** |
| | `casts_shadow` (opaque, `casts_shadows`, `transparent_cast_shadows`) and `union_bounds` | `view.py` `_compute_shadowmaps` 609–631; `opengl.py` `_shadow_bounds` 1624–1635 | **T** |
| | `depth_cue_range` `n + (f−n)·start` | `opengl.py` `_depth_cue_range` 1051–1055 | **T** (one line) |

### MIT files (original)

| File | Content | Upstream relationship | Cat. |
| --- | --- | --- | --- |
| `hip/chx_api.h` | C API structs and flag bits | flag names mirror ChimeraX `Drawing` attribute names | O |
| `hip/raster.h` | `k_expand_*` (instance expansion), opaque/transparent split at alpha 0.99, clip-plane tests, `k_shadow_raster`, `shadow_lookup`, `k_transform`, projection and `spos` supersample positions, `k_clear`, `raster_tri`/`k_raster` (visibility buffer, Sutherland–Hodgman near-plane clipping), `win_depth`, `k_blend`, `k_resolve`, `k_depth_range` | `shadow_lookup` implements OpenGL `sampler2DShadow` (LINEAR, LEQUAL, border 1, D24 reference clamp) with parameter choices from `opengl.py` 3064–3130; clip planes keep `n·x + w ≥ 0` as `vertexShader.txt` 129–151 and `clipping.py` 115–119; `spos` reproduces ChimeraX's jitter positions (`view.py` 457–519, `camera.py` 275–290, 613–650); `win_depth` is standard `glFrustum`/`glOrtho` depth; `k_blend` is the GL blend equation set by `opengl.py` 1302–1320; the 0.99 alpha threshold is one constant from `fragmentShader.txt` 410–419 | **S**/O |
| `hip/chxhip.hip` | `k_shade` (exact ray/triangle barycentrics, attribute interpolation, `gl_FrontFacing` rule, calls the shading model), host code, scene cache, C API | `gl_FrontFacing` is OpenGL semantics | O |
| `hip/basic_shading.h` | generic Lambert/fog/outline model for the MIT-only build | written from textbook formulas; not ChimeraX-compatible | O |
| `hip/chxhiprt.cpp` | HIP RT context, geometry, traversal and primary-ray kernel | HIP RT public API (MIT); not copied from HIP RT tests | O |
| `src/hiprt_worker.py` | worker process that loads `libchxhiprt.so` and runs one render (0.4.0) | none | O |
| `src/scene.py` | `extract_meshes`, `flatten`, `view_params`, `image_size`, caching, `render_image`, `image_rgba`, overlay compositing | `image_size` reproduces `view.py` `_window_size_matching_aspect` 547–558 behaviour; extraction follows `drawing.py` semantics through public attributes | O/**S**/C |

### Other files

| File | Notes | Cat. |
| --- | --- | --- |
| `src/cmd.py` | Commands, backend patching, async writer. `_gpu_save_image` mirrors the **signature** of `image_formats/save.py` `save_image` (25–40) for interface compatibility; the body is original. | O (interface compatibility) |
| `src/renderer.py` | ctypes bindings. `default_params` uses ChimeraX's default lighting/material **values** (`opengl.py` 2432–2562) as data. | O (values are facts) |
| `src/raytrace.py`, `src/__init__.py`, `install.sh`, `build_hip.sh`, `pyproject.toml` | — | O |
| `tests/*.py`, `benchmarks/*` | Drive ChimeraX through commands; no upstream code | O / C |
| `docs/*`, `README.md`, examples | Quote short identifiers and line references only | O |

No code from `movie/` (ChimeraX licence only) was copied; the bundle only calls `movie` commands in
tests and examples.

## 3. Licensing architecture (implemented in 0.3.0rc1)

- **MIT** for every original source file, with "Copyright (c) 2026 Robert A. Edwards".
- **LGPL-2.1-only** for the three derived files above. Each carries the UCSF notice verbatim, as
  the upstream headers require, and dated statements of what was derived and changed (LGPL-2.1 §2(b)).
  "Or later" is not available: upstream offers LGPL-2.1 only.
- **CC BY 4.0** for original documentation (`*.md`, `docs/`), and **CC0 1.0** for benchmark data,
  sample lists and metadata (`*.json`, `*.tsv`, `CITATION.cff`), assigned in `REUSE.toml`.
- No non-commercial or other new restrictions on our original code. Users obtain ChimeraX
  separately under its own terms.
- SPDX identifiers in every source file; full texts in `LICENSES/`; file assignment in `LICENSE`;
  UCSF notice in `NOTICE`; package metadata `MIT AND LGPL-2.1-only AND CC-BY-4.0 AND CC0-1.0`.
  The legal files are copied into the wheel (`chimerax/rocm/legal/`).

**Compiled libraries are combined works.** `libchxhip.so` is compiled from MIT files together with
`chimerax_shading.h` in one translation unit, so the library as distributed is under LGPL-2.1-only
(MIT terms are compatible). The MIT files themselves stay MIT and can be reused separately. The same
applies to `libchxhiprt.so` and `chimerax_shading_rt.h`, whose source string is compiled at run time.
`build_hip.sh --mit-only` builds the rasteriser with `basic_shading.h` instead: a library with no
ChimeraX-derived code (MIT only). That library does not reproduce ChimeraX's lighting, so the bundle
refuses to use it (falls back to OpenGL) unless `CHIMERAX_ROCM_ALLOW_BASIC_SHADING=1` is set. It
passes the exact-visibility kernel test (job 54347372).

Separating the files was not an attempt to relicense derived code. File separation alone does not
remove copyleft from a combined work. It does keep the LGPL portion small and replaceable (the
LGPL-2.1 §6 relinking/replacement requirement), and it makes the original rasteriser reusable under
MIT.

LGPL-2.1 obligations when distributing, as we read them:

- **Source:** publish the complete corresponding source (repository or sdist) alongside any wheel,
  with the licence texts and notices.
- **Binary wheel:** ship or offer the corresponding source and build script (`build_hip.sh`) of
  `libchxhip.so`, and allow replacement. The bundle loads the library dynamically, and
  `CHIMERAX_ROCM_LIBRARY` lets users substitute a rebuilt library.
- **Notices:** keep the UCSF notice and the change statements; do not remove upstream copyright lines.
- ChimeraX itself is never included: no ChimeraX source, executable, `.deb` or container image is in
  the repository or the wheel (section 5).

## 4. Third-party components (not redistributed)

| Component | Licence | In repository / wheel? |
| --- | --- | --- |
| AMD ROCm / HIP runtime (`libamdhip64`, `libhiprtc`) | MIT (HIP), various ROCm | No. Linked dynamically from the host installation. |
| GPUOpen HIP RT 3.2.0 (`e3e2581`), Orochi | MIT (`license.txt`, `contrib/Orochi/LICENSE`) | No. Optional; built by the user. If a future release bundles `libhiprt*.so`, its MIT notice must be included. |
| Mesa / llvmpipe, NumPy, Pillow | MIT; BSD-3-Clause; MIT-CMU | No (part of ChimeraX). |
| Test inputs: RCSB PDB entry 1UBQ | wwPDB data: CC0 1.0 | No. Fetched by `tests/data/fetch_test_data.sh` and verified by SHA-256. |
| PHROG_structures (structures and published PNGs; 400-structure sample and the complete 45,754-structure set) | Data **CC BY 4.0** (Zenodo record 24912350, version DOI 10.5281/zenodo.24912351, checked 2026-12-09 via the Zenodo API); code repository `linsalrob/PHROG_structures` MIT | No. Only paths and SHA-256 are listed (`benchmarks/phrog400_sample.tsv`; the full-set list is generated by `batch_validate.py sample`). Figures in the manuscript that show PHROG structures need CC BY attribution. |

## 5. Built-artefact check

The release-candidate wheel's contents are listed in `release/<version>/WHEEL_CONTENTS.txt` (from
`unzip -l`): the Python modules, `lib/libchxhip.so` and the legal files. `tools/make_release.sh`
fails if the wheel contains anything else, such as a ChimeraX file or the MIT-only library.

## 6. Open questions

**Resolved since 0.2.0rc1**

- Copyright holder: Robert A. Edwards (Rob's confirmation, 2026-12-08; not independent legal
  clearance).
- PHROG_structures data licence: CC BY 4.0 (Zenodo).
- Licence model: mixed MIT / LGPL-2.1-only retained, with the derived code separated as far as the
  provenance allows (external review recommendation, agreed by Rob).

**Release review item (not a blocker to internal use)**

- RBVI's view on distributing the translated shader and shadow code under LGPL-2.1-only with their
  notice. Rob will contact RBVI; the questions are below (Rob holds the draft email).

**Questions for RBVI** (draft; send only after Rob approves)

1. Is a translation of `fragmentShader.txt` lighting/silhouette code and of
   `opengl.py` shadow-transform code into HIP/Python, distributed under LGPL-2.1-only with your
   notice embedded, acceptable to you? Would you prefer different attribution?
2. Would RBVI consider a documented renderer/provider API (render a view to RGBA) so external
   renderers need not monkey-patch `save_image` and `View.image_rgba`? See
   `docs/upstream/renderer_provider_api.md`.
3. Can ChimeraX-ROCm be listed on the ChimeraX Toolshed? Are there requirements for bundles
   with compiled GPU code?
4. Can Pawsey (or other HPC centres) obtain site-level permission to provide ChimeraX in a shared
   container or module? That is separate from distributing this plugin.
5. The per-file headers say the ChimeraX licence "covers academic and commercial uses", but
   `License.md` restricts use to non-commercial purposes. Which applies?
6. The orthographic supersampling report (`docs/upstream/chimerax_ortho_supersample.md`).
