# Manuscript materials

- `manuscript.md`: draft manuscript, "ChimeraX-ROCm: compute-native molecular visualisation on AMD
  Instinct accelerators". Not submitted, and not included in the public repository until the authors
  agree to share it; author list, affiliations and references to be completed.
- `figures/`: Figures 1–7 (PDF and 300-dpi PNG).
- `data/`: the summary data behind every number and figure (CC0). `fidelity_all.json.gz` has one row
  per PHROG_structures image (PSNR, foreground IoU, maximum difference, atoms, chains).
- `collect_data.py RAW_DIR`: rebuilds `data/` from the raw job outputs (Slurm logs and benchmark
  JSON files in the development area; job IDs are listed in `docs/VALIDATION.md`).
- `make_figures.py`: rebuilds `figures/` from `data/` (Seaborn/Matplotlib). Figure 2 needs the example
  images, given in `FIG2_CASES` as `label|cpu.png|gpu.png` triples separated by `;`. They are not
  redistributed. To regenerate them: the PHROG rows use the published PHROG_structures images
  (`benchmarks/fetch_sample.py`) and the GPU images of the same structures from any 400-structure run
  (`benchmarks/stratified.py ... gpu`, which writes `<out>/<pdb>.png`); the feature rows are written by
  `tests/run_tests.slurm` to `<out>/suite/<case>_cpu.png` and `<case>_gpu.png`. The current figure uses
  `phrog_32441` (median-PSNR monomer), `phrog_12458` (lowest-PSNR oligomer of the sample), and the
  suite cases `transparent_silhouettes` and `ortho_silhouettes`.

The raw benchmark inputs are public and fetched with SHA-256 verification
(`benchmarks/fetch_sample.py`, `benchmarks/batch_validate.py sample`). Images derived from
PHROG_structures (Figure 2) are CC BY 4.0 and need attribution.
