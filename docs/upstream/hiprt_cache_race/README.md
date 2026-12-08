# HIP RT cold-cache race: standalone reproducer

Reproduces, without ChimeraX, the fault that made ChimeraX-ROCm's experimental `method rt` save nearly
blank images. Several processes start HIP RT at once with an empty kernel cache, and some of them
build a wrong BVH while every HIP RT call returns `hiprtSuccess`.

`cache_race.cpp` builds a BVH over an n×n grid of triangles in the plane z = 1 and traces one ray per
cell along +z, so every ray must hit. It exits 0 only if every ray hits. `run.slurm` runs `TRIALS`
trials (default 20). Each trial starts 8 processes together in one empty working directory with one
shared empty cache, then runs one more process on the warm cache.

Results on MI250X, ROCm 7.0.1, HIP RT `e3e2581` (9 December 2026; jobs 54376677 and 54376754):

| Grid | Trials with a wrong result (exit 0 from HIP RT) | Trials with a crash | Warm-cache runs |
| --- | ---: | ---: | --- |
| 512 × 512 (524,288 triangles) | 5 / 20 (245,760 of 262,144 rays hit) | 4 / 20 | 20 / 20 correct |
| 30 × 30 (1,800 triangles) | 5 / 20 (1 of 900 rays hit) | 3 / 20 | 20 / 20 correct |

Our reading of the cause is in `../../VALIDATION.md` (0.3.0b1 section): non-atomic cache writes and
unchecked kernel loads in the bundled Orochi library, whose cache also ignores `hiprtSetCacheDirPath`.
ChimeraX-ROCm works around it with a file lock and a coverage check.
