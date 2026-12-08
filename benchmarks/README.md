# Benchmarks and validation studies

Scripts behind `docs/VALIDATION.md`. Paths inside the Slurm scripts point to the development area on
Setonix; adjust `DS`, `W`, `SIF` and the Singularity path before reuse.

| Script | What it measures |
| --- | --- |
| `fetch_sample.py N_MONO N_OLIGO SEED` | Seeded sample of PHROG_structures monomers and oligomers plus the published PNGs, verified against `SHA256SUMS` |
| `compare_published.py` | PSNR, foreground IoU and difference of GPU renders against the published PNGs |
| `pack.slurm` | 1, 2, 4 and 8 ChimeraX processes per GCD on the 400-structure set |
| `pngmodes.slurm` | Synchronous vs asynchronous PNG writing and compression level, with a decoded-pixel identity check |
| `png_study.py` | Pillow PNG encoder: compression level, optimize, threads |
| `movie_test.py` | `movie record` through OpenGL vs the GPU backend, frame-by-frame PSNR and per-frame cache statistics |
| `ortho_study.py` | Orthographic silhouette discrepancy on minimal synthetic scenes |

Note: ChimeraX resolves relative paths in an opened `.cxc` against the script's directory, so
generated scripts use absolute input paths.
