# Validation and benchmarks (ChimeraX-ROCm 0.3.0rc1, 2026-12-08/09)

Platform: Pawsey Setonix, one AMD Instinct MI250X GCD (`gfx90a`, 8 CPU cores per GPU allocation),
ROCm 7.0.1, ChimeraX 1.13 (`1.13rc202611192222`, Ubuntu 26.04 Singularity image, Mesa 26.0.8 llvmpipe
as the reference). PSNR is over RGB, 8-bit. "OpenGL" means ChimeraX's own `save` in the same session
(llvmpipe).

## 0.3.0b1 additions (9 December 2026): the benchmark figures to quote

Every benchmark set ran as one multi-node Slurm job with one run per node, so the repeats in a set
used distinct nodes at the same time (scripts `dev/studies/p3/`; data
`docs/manuscript/data/period3.json`). The bundle was 0.3.0b1, installed from a clean checkout of the
public snapshot. Other users' jobs may have shared the nodes.

| Test | Result |
| --- | --- |
| Full test suite on the clean public install (job 54376713) | **ALL PASSED**: kernel 0 mismatches; suite 34/34; cache 17/17; async 8/8; PHROG 11/11; HIP RT 4/4 (36.2, 44.6, 50.9 dB and the blank-result guard). HIP RT used an empty kernel cache: nothing was written to the working directory, so the stray-cache fix is now verified with a cold cache |
| Fixed CPU workload (kernel-test CPU reference) | 19.7–25.1 s on 16 GPU nodes (benchmark nodes and probe jobs 54376682–84), the same as before 16:00 on 8 December |
| 400 PHROG structures (CPU 54376834: 5 nodes; GPU 54376835: 8 nodes) | Whole job: CPU 1,315–1,752 s, GPU 40.8–42.5 s, **32× (31–43×)**. Per structure (medians over runs): default lighting 0.17 → 0.055 s (3.0×, n = 358); ambient occlusion 29 → 0.15 s (**196×**, n = 42); ≥ 5,000 atoms 3.4× with default lighting (n = 23) and 185× with ambient occlusion (n = 33). Per-structure sums 1,320 s and 32 s (42×). GPU render 1.5 ms median; open 23 ms, set-up 16 ms, PNG encode 14 ms |
| Resolution sweep (54376837 CPU, 54376838 GPU; 2 nodes each) | Save-only speed-up for two PHROG structures (3,354 and 14,215 atoms): 307–562× at 256 px to 6–14× at 4,096 px; ubiquitin 3–12×. CPU save is about 3.3 s (default) and 9.5 s (full) at 256 px, mostly geometry |
| Packing (54376839–41; all three ran together on one node, different GCDs) | 9.1–9.3 / 17.4 / 26.7 / 30.8–40.0 images/s for 1 / 2 / 4 / 8 processes per GCD; 0 fallbacks |
| Cost (Pawsey published rates, to confirm) | 400-structure mix: CPU 7.4 SU per 1,000 images (one 8-core process; CPU packing not tried); GPU 2.0 (1 process/GCD), 0.58 (8 processes/GCD) |
| Complete-dataset cost (array 54347334) | 11,318 GCD-seconds allocated (201 SU), 7,019 of them rendering |
| Movies (54376836; 3 GPU nodes; the OpenGL baseline used the same nodes' 8-core chiplets) | OpenGL record 392–424 s, GPU 2.02–2.15 s (**194–204×**); with MP4 encoding 171–180×. GPU 28–29 ms for frame 1, 3.2 ms per later frame. Frames 53.5–54.5 dB |
| HIP RT cold-cache race, standalone reproducer (`docs/upstream/hiprt_cache_race/`; jobs 54376677, 54376754) | 40 trials of 8 processes, empty cache, no ChimeraX. In 10 trials at least one process built a wrong BVH while every HIP RT call returned success (524,288 triangles: 245,760 of 262,144 rays hit; 1,800 triangles: 1 of 900); 7 trials had a crash (`std::length_error`, `std::bad_alloc`, SIGSEGV). Warm cache: always correct. Cause: non-atomic writes and unchecked loads in HIP RT's Orochi kernel cache, which also ignores `hiprtSetCacheDirPath` (writes `./cache`). Draft upstream report prepared |

## 0.3.0rc1 additions

**Timing caveat (revised).** On 8 December 2026 the same fixed CPU computation (the kernel test's CPU
reference) took 21–24 s on Setonix GPU nodes before about 16:00 AWST and 35.7–35.9 s between 16:15 and
18:45 (jobs 54333371–54341285 against 54343737, 54347372 and 54355628). The jobs before and after ran
on different nodes. Other timings changed by different factors (CPU whole job ×1.25, GPU whole job
×2.0), and the GPU code also changed between them, so **the timing rows below (38×, 237×, packing,
cost, movies) are superseded by the 0.3.0b1 section above**, and so are the 0.2.0rc1 single-run
figures (61×, 437×). Cause unknown (question for Pawsey).

| Test | Result |
| --- | --- |
| Full test suite (job 54355628) | **ALL PASSED**: kernel 0 mismatches; suite 34/34; cache 17/17; async 8/8; PHROG 11/11; HIP RT 3/3 (36.2, 44.6, 50.9 dB) |
| Licensing split (job 54347372) | Suite 34/34 and PHROG 11/11 with the old and the new library; 21 of 11.25 million pixels (0.0002%) differ by one 8-bit level. MIT-only build: kernel test 0 mismatches, renders |
| **Complete PHROG_structures set** (array 54347334, 92 GCDs; `benchmarks/batch_validate.*`) | **45,754** structures (38,853 monomers, 6,901 oligomers), all fetched and SHA-256-verified; **0 fallbacks, 0 errors**. PSNR against the published images: monomers min 52.4, 0.1st percentile 53.8, 5th 56.6, median 60.0 dB; oligomers 52.6 / 53.2 / 54.5 / 57.3 dB; none below 50 dB. Foreground IoU ≥ 0.997. Largest pixel difference < 30/255 for 92% of structures, at most 86 (edge pixels). 7,019 GCD-seconds of rendering |
| Stratified end to end, repeated (5 CPU runs 54347290–98, 12 GPU runs 54347291–99 and 54347423–29; 12 nodes) | Whole job 2,965–3,394 s CPU against 78–94 s GPU: **38× (32–44×)**. Per-structure medians: default lighting 0.36 → 0.11 s (3.2×); full/soft lighting 70.4 → 0.30 s (**237×**); ≥ 5k atoms 138×. GPU render 1.9 ms median; the rest is ChimeraX CPU work (open 45 ms, set-up 33 ms, PNG encode 28 ms) |
| Storage ablation (job 54355763) | Inputs and outputs on node-local NVMe instead of Lustre, and ChimeraX cache/config on NVMe: 76–81 s in every variant. Storage does not explain the slowdown |
| Resolution sweep (jobs 54347403 GPU, 54347404 CPU) | Save-only speed-up falls with image size: two 9–14k-atom oligomers 350–580× at 256 px to 7–14× at 4,096 px; ubiquitin 3–12× |
| Packing, repeated (54356770–72) | 4.9 / 8.9 / 14.0 / 19.1 images/s for 1 / 2 / 4 / 8 processes per GCD (0 fallbacks) |
| Cost (Pawsey published rates, to confirm) | 400-structure mix: CPU 17.9 SU per 1,000 images; GPU 3.6 (1 process/GCD), 0.93 (8 processes/GCD) |
| Movies, repeated (54347450–52) | OpenGL record 827–909 s, GPU 4.3–4.4 s (188–209×); with MP4 encoding 167–186×. Frames 53.5–54.5 dB |
| Long-running resources (`tests/test_leak.py`, job 54355637) | 2,000 varied cycles, 3,479 renders: GPU memory 478 MB after warm-up and at the end (max 478); fds 15 → 15; threads 40 → 40. Host RSS 1,256 → 2,053 MB (40 MB per 1,000 renders, second half). Simple scenes, 600 renders: RSS +1.6 MB. OpenGL control on the same simple scenes (600 renders): RSS +48 MB. Matched varied-scene control, 400 cycles and 679 renders at 200 px: GPU backend (job 54357158) RSS 1,010 → 1,649 MB; ChimeraX's own OpenGL on the identical sequence (job 54357159) 825 → 1,513 MB. Both grow in the same steps at the same cycles (40, 60 and 100, when the largest structures are first opened) and then plateau: from cycle 100 to 400 the GPU backend went 1,627 → 1,649 MB and OpenGL fluctuated between 1,334 and 1,513 MB. The growth is therefore ChimeraX's (structure loading), not render-proportional; the backend adds an offset of 110–320 MB (median about 220 MB) that does not grow with the number of renders (HIP runtime and device buffers). **Mitigation** for very long runs: restart ChimeraX every few thousand structures (one process per chunk, as `benchmarks/batch_validate.slurm` does) |
| Async writer thread leak (found by the leak pilot, 54347368) | Toggling `asyncSave` off left the writer's 2 threads, trigger handlers and exit hook alive (threads 44 → 52 in 60 cycles). **Fixed** (`_AsyncWriter.close`); 40 → 40 after 2,000 cycles |
| HIP RT `method rt` | **Broken in 0.2.0rc1**: the runtime-compiled kernel failed to compile ("redefinition of 'g'") after the two-sided-lighting change; no test covered it. **Fixed** by the file split; `tests/test_rt.py` added |
| HIP RT stray cache files | A run from the repository root left `./cache/*.bin` (HIP RT writes part of its cache before `hiprtSetCacheDirPath` applies). **Fixed** by running HIP RT calls from the cache directory; RT test 4/4 left 0 files in its working directory (job 54367102; warm default cache, so a cold-cache check is still to do) |
| HIP RT concurrent first use (8 processes, empty shared cache; 54355650, 54356767–69, 54356864–66) | One of 5 lock-free trials: 1 process aborted (`std::length_error` in HIP RT) and 4 rendered nearly blank images after "oroModuleLoadData failed" with success returned. **Mitigated:** file lock around each process's first HIP RT render, and a coverage check against the rasteriser that refuses a ray-traced image whose rays miss the geometry (fault-injection test passes, job 54356944). The other 4 lock-free trials and 2 locked trials: 16/16 identical images each. Warm cache: 8 processes in 6–20 s |

## 0.2.0rc1 additions

| Test | Result |
| --- | --- |
| Feature suite with labels and overlays (job 54341285) | **34/34**: 2D label 54.6 dB; colour key 55.0 dB; on-top 3D labels 51.6 dB, and 48.7 dB under `lighting full`; `onTop false` labels refused, and the backend falls back to an identical OpenGL image |
| Cache invalidation, `test_cache.py` (job 54342823) | **17/17**: cached output is bit-identical to uncached after camera, instance-colour, model-transform, visibility, surface vertex-colour, transparency, clip, lighting, atom-coordinate and NMR-trajectory (frames 1/3/6/9) changes, and after an in-place vertex edit (54.2 dB vs OpenGL refreshed with `set_geometry`; ChimeraX's own OpenGL keeps a stale buffer after in-place edits) |
| Asynchronous saving, `test_async.py` | **8/8**: identical to synchronous output; bounded queue (≤ 8 pending); last save to a duplicate path wins; injected encoder failure raised at the next save, leaving neither a temporary nor a partial file; all 20 pending writes flushed at `exit`; after SIGKILL mid-batch, 25 target PNGs exist and all are complete (2 temporary files left, as expected) |
| Orthographic residual, `benchmarks/ortho_residual.py` (job 54340105) | 1ubq surface, ortho ss3: **54.7 dB** with ChimeraX's view vector against 45.8 dB with a parallel one; identical when specular is off (`material dull`). Cause: ChimeraX uses `normalize(eye-space position)` as the view vector in orthographic mode too. Now the default; the suite's orthographic cases are now 54.7 dB (plain, was 43.5) and 54.0 dB (with silhouettes, was 49.0). |
| Clean install by an independent agent from the docs (isolated `XDG_DATA_HOME`) | Install and GPU smoke test worked as documented (1ubq surface 600×450 ss3, GPU 22 ms). It found the test runner failing when submitted from the repository root and eleven documentation gaps; all fixed in this candidate. A human test is still recommended. |

## End-to-end speed-up by stratum (400 PHROG structures; jobs 54340127 CPU, 54340128 GPU)

`benchmarks/stratified.py` timed open + setup + save for each structure, using the production
commands; `stratified_report.py` summarises (medians per image; per-structure data in
`benchmarks/stratified_{cpu,gpu}.json`):

| Stratum | n | CPU, 8 cores | GPU, 1 process | Speed-up |
| --- | ---: | ---: | ---: | ---: |
| default lighting | 358 | 0.212 s | 0.055 s | 3.8× |
| `lighting full/soft` (multishadow; chosen automatically by ChimeraX) | 42 | 65.5 s | 0.150 s | 437× |
| < 1k atoms | 116 | 0.123 s | 0.043 s | 2.8× |
| 1k–5k atoms | 228 | 0.300 s | 0.065 s | 4.6× |
| ≥ 5k atoms | 56 | 36.8 s | 0.158 s | 233× |

- **Totals:** 2,569 s against 31.6 s of per-structure work (81×); 2,582 s against 42.5 s including
  container and ChimeraX start-up (61×).
- **GPU path medians:** open 23 ms, GPU render 1.4 ms, PNG encode 13.8 ms. PNG encoding now
  dominates the save.
- **Variance:** the same 400-structure CPU run took 1,794 s in an earlier job (54335272) on a different
  node. CPU timings vary by about 40% between nodes.
- **Cost:** for default-lit images, CPU (0.21 s at 8 SU/h ≈ 0.0005 SU) is cheaper than one GPU
  process (0.055 s at 64 SU/h ≈ 0.001 SU). It is comparable to or dearer than 8 processes per GCD
  (≈ 0.00025 SU). GPU rendering pays for itself on AO lighting and large structures, and on mixed
  batches overall (≈ 0.014 against 0.0019 SU per image for this set, one process per GCD).

## Service units (Pawsey charging)

Pawsey's published rates differ from Slurm's `AllocTRES billing` field: CPU is 1 SU per core-hour on
the larger of the core and memory fractions, so an 8-core, 14 GB job costs 8 SU/h (Slurm billing
16); GPU is **64 SU per GCD-hour** (Slurm billing 128). Both are half the billing figure, so
relative costs are unchanged. For the 400-structure PHROG set:

| | SU per image |
| --- | ---: |
| llvmpipe, 8 cores | ~0.010 |
| GPU, 1 process per GCD | ~0.0017 |
| GPU, 8 processes per GCD | ~0.0005 |

These follow from Pawsey's documentation (Setonix General Information); confirm with Pawsey before
budgeting.

## Automated tests (`tests/run_tests.slurm`, job 54334274: ALL PASSED)

| Test | Result |
| --- | --- |
| `test_kernel.py`: GPU visibility buffer vs a float64 CPU ray caster on every pixel (15,360 triangles) | 0 triangle-ID mismatches, 0 coverage mismatches |
| `test_suite.py`: 31 cases | 31/31 |
| `regress.py`: 7 PHROG oligomers plus lighting/silhouette/transparency variants, ≥ 40 dB | 11/11 |

Feature suite, PSNR against OpenGL:

| Area | Cases (PSNR) |
| --- | --- |
| Geometry and colour | shapes 60.0; cartoon rainbow 57.7; sticks by heteroatom 55.4; spheres by chain 54.1; surface by B-factor 55.0; surface zone colouring (vertex colours) 54.6 |
| Lighting | simple 54.1; soft 53.5; full 53.8; flat 54.6; gentle 53.7; key shadow only 54.2; depth cue off 54.6 |
| Transparency and silhouettes | transparent surface 54.0; transparent + silhouettes 52.8; width 1 54.2; width 3 red, depth jump 0.01 54.1 |
| Projection | perspective FOV 60 57.4; orthographic 43.5; orthographic + silhouettes 49.0 |
| Clipping | near/far clip planes 60.0 (899 triangles clipped at near plane); arbitrary scene plane 55.8; camera inside surface 59.1 (257 near-clipped) |
| Per-drawing flags | `use_lighting False` 60.5; `accept_shadow`/`accept_multishadow False` 58.8 |
| Background | black 54.6 |
| Unsupported content | 2D label, 3D label, mesh style, selection highlight: **refused** by `rocm save`; 2D label under `rocm backend`: **falls back** to OpenGL (identical image) |

## PHROG_structures validation set (400 structures)

`phrog_dataset/fetch_sample.py`: seeded random sample (seed 59) of 200 monomers and 200 oligomers
from the public PHROG_structures bucket, verified against `SHA256SUMS`. Sizes are 161–21,350 atoms
and 1–10 chains. They were rendered with the **unmodified production commands** and
`CHIMERAX_ROCM_BACKEND=1`, and compared with the **published production PNGs**:

| Set | n | PSNR min | 5th percentile | median | foreground IoU |
| --- | --- | --- | --- | --- | --- |
| Monomers | 200 | 54.8 | 56.8 | 59.6 | ≥ 0.9997 |
| Oligomers | 200 | 53.9 | 54.6 | 57.0 | ≥ 0.9997 |

0 fallbacks and 0 errors; 400 images in 46 s, including ChimeraX start-up. Before the
`gl_FrontFacing` fix, the minimum was 36.9 dB: thin ribbon edges were lit from the wrong side.

## Throughput and cost

400 PHROG structures, production commands, one GCD; `pack.slurm` (job 54335043):

| ChimeraX processes per GCD | wall | images/s |
| --- | ---: | ---: |
| 1 | 39 s | 10.3 |
| 2 | 22 s | 18.2 |
| 4 | 14 s | 28.6 |
| 8 | 11 s | 36.4 |

At 8 processes that is about 0.001 Slurm billing-hours per image (billing 128 per GCD-hour).

PNG writing (job 54335286, one process, 400 structures): synchronous level 6 took 43 s;
**asynchronous** level 6 took **33 s** with byte-identical files; asynchronous level 1 took 33 s
with files 11% larger. All decoded images are pixel-identical (0 of 800 comparisons differ).
Encoder study (`studies/png_study.py`, Pillow 13.0): the encoder releases the GIL (4 threads take
2.9 against 11.5 ms per 512² image); at 4000² level 1 takes 0.58 s against 1.77 s for level 6, with
files 14% larger.

Earlier single-image measurements against llvmpipe on 8 cores: `lighting full` oligomers 0.05–0.25 s
against 22–45 s; 4v6x ribosome surfaces at 4000² ss3 2.3 s against 349 s. llvmpipe was slower on 32
cores than on 8.

## Movies (job 54334970)

`movie record size 640,480 supersample 3`, 36 frames, `lighting full`, PHROG 01116 (4.5M triangles):

| | record time | per frame |
| --- | ---: | ---: |
| OpenGL (llvmpipe) | 428.9 s | 11.9 s |
| ChimeraX-ROCm | **2.26 s** | 63 ms (GPU 3.3 ms after the first frame) |

Each frame matches its OpenGL counterpart at 53.5–54.5 dB. From the second frame, geometry is reused
from the GPU and the multishadow atlas is reused, so GPU time per frame falls from 30.9 to 3.3 ms; only
the key-light shadow map is rebuilt (0.9 ms). Both MP4s encode normally.

## Orthographic silhouette investigation (`studies/ortho_study.py`, job 54334278)

Minimal synthetic scenes (box, two boxes, sphere, crossed cylinders), silhouette width 1–3,
supersample 1 and 3:

- perspective, any setting: GPU and OpenGL agree at 50–99 dB;
- orthographic with supersample 1: 96–99 dB;
- orthographic with supersample 3 and subsamples spread over the whole pixel: 35–46 dB, with
  too few outline pixels;
- orthographic with supersample 3 and subsamples spread over **half** a pixel: **55–69 dB**,
  with an identical outline-pixel count.

Cause: ChimeraX `camera.ortho()` adds the supersampling pixel shift to NDC x without the factor 2
that `frustum()` applies, so ChimeraX's orthographic subsamples span half a pixel. ChimeraX-ROCm
reproduces this (`CHIMERAX_ROCM_ORTHO_SPREAD`, default 0.5). It is probably unintended upstream and
reduces orthographic antialiasing.

## HIP RT (optional mode)

HIP RT 3.2.0 passes its own tests on gfx90a. Ray-traced images match ChimeraX at 39–42 dB for AO
scenes, with crisper contact shadows. The first use compiles kernels for about 40 s, then reuses
the persistent cache. Reported upstream: GPUOpen-LibrariesAndSDKs/HIPRT#75.

## Known limitations

- Orthographic differences are resolved (view vector and half-pixel spread); see above.
- Not reproduced (refused, or OpenGL fallback): 2D overlays, labels and other textures, mesh/dot
  styles, volume image styles, highlight outlines, stereo/360 cameras, more than 8 clip planes,
  `pixelSize`.
- One thread per triangle: very large screen-space triangles are slow (milliseconds each).
- Tested only on MI250X with ROCm 7.0.1 and ChimeraX 1.13.
