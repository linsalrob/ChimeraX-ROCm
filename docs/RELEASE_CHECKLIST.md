# Release checklist: ChimeraX-ROCm 0.3.0b1 (public beta)

Status: **public beta approved by Rob (2026-12-09).** The public repository starts from a squashed
snapshot; the full development history is kept privately. The RBVI email is Rob's to send.
Excluded from the public tree: the draft manuscript (until the authors agree) and the RBVI email
draft.

## Release decisions

| # | Item | Owner | Status |
| --- | --- | --- | --- |
| R1 | Copyright holder for the original code | Rob | **Resolved:** Robert A. Edwards (Rob's confirmation, 2026-12-08; not independent legal clearance). Notices updated. |
| R2 | Licence model | Rob | **Resolved:** MIT for original code, LGPL-2.1-only for the three ChimeraX-derived files, CC BY 4.0 docs, CC0 data. |
| R3 | PHROG_structures data licence | — | **Resolved:** CC BY 4.0 (Zenodo). Nothing is redistributed; manuscript figures that show PHROG images need attribution. |
| R4 | RBVI's view on the LGPL-2.1-only distribution of the translated code; Toolshed; renderer API | Rob → RBVI | **Open (review item).** Rob is contacting RBVI (draft email held privately); questions in `LICENSING_AUDIT.md` §6. Not sent. |
| R5 | Create `linsalrob/ChimeraX-ROCm` and push | Rob | **Approved** (2026-12-09): squashed public snapshot; full history kept privately as a git bundle. |
| R6 | File the orthographic supersampling report with UCSF | Rob | Not filed; draft in `docs/upstream/` for Rob's discussion with RBVI. |
| R7 | HIP RT cold-cache race reported upstream | Rob | **Approved** (2026-12-09); standalone reproducer in the private record. |

## Verified for this candidate (see `docs/VALIDATION.md` for job IDs)

- `tools/check_licensing.py`: every tracked file has an SPDX identifier or a `REUSE.toml` entry; the
  three LGPL files carry the UCSF notice; no MIT file contains the derived formulas.
- Wheel allow-list check: only bundle modules, `libchxhip.so` and legal files; no ChimeraX source,
  executable, `.deb` or container image; listing in `release/<version>/WHEEL_CONTENTS.txt`.
- The library split is behaviour-neutral: images match 0.2.0rc1 except 21 of 11.25 million pixels (0.0002%) that differ by one 8-bit level (floating-point rounding after the code moved; job 54347372).
- The MIT-only build passes the exact-visibility kernel test, and the bundle uses it only
  with an explicit opt-in (otherwise it falls back to OpenGL).
- LGPL corresponding source: the source archive is built from the same commit as the wheel;
  `libchxhip.so` is replaceable at run time (`CHIMERAX_ROCM_LIBRARY`).
- Full test suite, complete-dataset validation, leak test, concurrency tests and repeated
  benchmarks.
- Benchmark inputs reproducible from public sources with checksums; environment metadata in
  `release/<version>/ENVIRONMENT.txt`.

## Before a public release (non-blocking for internal use)

- Independent human install test and a numbered ChimeraX release (1.12 or 1.13 final):
  `docs/INDEPENDENT_TEST.md` (handoff for an independent tester).
- Other AMD architectures (MI300A/X, MI350, Radeon) untested; Setonix has only MI250X
  (`docs/COMPATIBILITY.md`).
- Confirm Pawsey SU rates with Pawsey before quoting costs.
- Manuscript (`docs/manuscript/`): author list, affiliations, references and journal choice.

## Tested configuration

MI250X (gfx90a), ROCm 7.0.1, ChimeraX 1.13rc202611192222 (Ubuntu 26.04 container, Python 3.14),
Singularity CE 4.1.0, Setonix (SLES 15 SP7, kernel 6.4, amdgpu 6.14.14). Everything else is
proposed compatibility, not tested.
