# Attribution and third-party licences

ChimeraX-ROCm is Copyright (c) 2026 Robert A. Edwards and distributed under **MIT** (original code),
**LGPL-2.1-only** (`hip/chimerax_shading.h`, `hip/chimerax_shading_rt.h`, `src/chimerax_shadows.py`,
which contain code translated or adapted from UCSF ChimeraX), **CC BY 4.0** (documentation) and
**CC0 1.0** (benchmark data). See `LICENSE`, `NOTICE`, `LICENSES/`, `REUSE.toml` and the provenance
audit `docs/LICENSING_AUDIT.md`. Nothing
listed below is redistributed in this repository or in the wheel.

| Component | Use | Licence | Notes |
| --- | --- | --- | --- |
| UCSF ChimeraX (RBVI, UCSF) | Host application. The bundle reads its scene through public Python APIs and patches `chimerax.image_formats.save.save_image` and `View.image_rgba` at run time. | UCSF ChimeraX Non-Commercial Software Licence (rev. 5 May 2020) | Clause 2: "extensions or 'plugins' developed by the Licensee as original works ... may [be distributed] ... without prior written permission". No ChimeraX source is included. ChimeraX itself must not be redistributed (e.g. inside a shared container image) without the Regents' permission. |
| ChimeraX graphics bundle: `fragmentShader.txt`, `vertexShader.txt`, `opengl.py`, `camera.py`, `view.py`, `clipping.py` | The lighting, depth-cue and silhouette shader code is **translated** into `hip/chimerax_shading.h` / `hip/chimerax_shading_rt.h`; the shadow-transform and shadow-caster code is **adapted** in `src/chimerax_shadows.py`; other behaviour (projection, clipping, blending) is reproduced from its documented semantics. | Upstream offers these files under the ChimeraX licence **or LGPL-2.1** (no "or later") | The derived files are distributed under LGPL-2.1-only, with the upstream notice embedded as the upstream headers require. Exact line ranges: `docs/LICENSING_AUDIT.md`. Please cite ChimeraX when publishing images made with this bundle. |
| AMD ROCm / HIP runtime | Compiler (`hipcc`) and runtime (`libamdhip64`) | MIT / NCSA (ROCm components) | Used from the host installation; not redistributed. |
| GPUOpen HIP RT 3.2.0 (optional, `method rt`) | Ray-tracing library for the optional quality mode | MIT | Built from source by `build_hip.sh --hiprt`; not redistributed. Workarounds for HIPRT#75 (reported by this project), #7 and #55 are in `hip/chxhiprt.cpp` and `src/raytrace.py`. |
| PHROG_structures (Edwards lab; Zenodo 10.5281/zenodo.24912351) | Validation and benchmark inputs, and the published reference images | Data CC BY 4.0 | Fetched by the scripts and verified by SHA-256; not redistributed. Images derived from it need attribution. |
| Mesa (llvmpipe) | ChimeraX's own OpenGL renderer, used as fallback and as the reference in the tests | MIT | Part of the ChimeraX container or OS. |
| NumPy, Pillow | Array handling and PNG encoding inside ChimeraX's Python | BSD-3-Clause, MIT-CMU (HPND) | Provided by ChimeraX. |

## Citing

If you publish images rendered with this bundle, cite UCSF ChimeraX as its documentation asks
(<https://www.rbvi.ucsf.edu/chimerax/docs/credits.html>), and this software (`CITATION.cff`).
