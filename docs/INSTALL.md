# Installing ChimeraX-ROCm

## Requirements

- An AMD GPU supported by ROCm. Tested: MI250X (`gfx90a`). Other architectures need
  `OFFLOAD_ARCH=gfxNNN` and validation with `tests/`.
- ROCm with `hipcc`. Tested: 7.0.1.
- UCSF ChimeraX ≥ 1.10. Tested: 1.13 (`1.13rc202611192222`), in an Ubuntu 26.04 Singularity image.
- At run time: the ROCm runtime libraries at the path the library was linked against (rpath), and
  access to the GPU (`/dev/kfd` and the render node; `singularity --rocm` provides both).

## Generic install

```bash
git clone <this repository> ChimeraX-ROCm && cd ChimeraX-ROCm
CHIMERAX=chimerax ./install.sh            # builds src/lib/libchxhip.so and the wheel, installs, smoke-tests
```

`install.sh` runs `build_hip.sh`, then `devel build`, `toolshed uninstall ChimeraX-ROCm` and
`toolshed install <wheel>`. The wheel goes into your per-user ChimeraX bundle directory
(`~/.local/share/ChimeraX/<version>/`). To remove it: `chimerax --nogui --exit --cmd "toolshed uninstall ChimeraX-ROCm"`.

## Setonix (Pawsey)

ROCm is installed only on GPU nodes and login nodes (`/opt/rocm-7.0.1`), **not on CPU compute
nodes**. Build on a login node; render on GPU nodes.

**1. ChimeraX container.** ChimeraX is not provided by Pawsey; build or obtain a Singularity image
yourself. That means accepting the ChimeraX licence, and the image must not be shared without
RBVI's permission. Tested: Ubuntu 26.04 image with ChimeraX 1.13rc202611192222.

```bash
export SIF=/path/to/chimerax_1.13_26.04.sif
```

**2. Singularity.** Use `module load singularity/4.1.0-nohost` in interactive shells. In scripts and
non-interactive shells, where the module may not load, call the binary directly, e.g.
`/software/setonix/2025.08/software/linux-sles15-zen3/gcc-14.2.0/singularityce-4.1.0-oywepmdbs2cm4lhqsz5ipg5gjty6ddc4/bin/singularity`.
Its hashed path changes with each software stack: find it with
`ls -d /software/setonix/*/software/linux-sles15-zen3/*/singularityce-4.1.0-*/bin`.

**3. Install** (login node):

```bash
export CHIMERAX="singularity exec -B /scratch,/software $SIF chimerax"
./install.sh
```

- Always bind `/scratch` and `/software`: `~/.local` on Setonix lives under `/software`, and ChimeraX
  keeps per-user bundles in `~/.local/share/ChimeraX`.
- **Isolated install** (testing, or several versions): add `--env XDG_DATA_HOME=/some/dir` to
  every `singularity exec`, both in `CHIMERAX` and at run time. The bundle is then installed under
  `/some/dir/ChimeraX/...` instead of `~/.local/share/ChimeraX`.

**4. Render** in a GPU job (`examples/phrog_render.slurm`); submit with
`sbatch --account=${PAWSEY_PROJECT}-gpu ...`:

```bash
LIBGL_ALWAYS_SOFTWARE=1 singularity exec --rocm --env CHIMERAX_ROCM_BACKEND=1 \
    -B /scratch,/software,/opt/rocm-7.0.1 "$SIF" chimerax --offscreen --nogui --exit render.cxc
```

- `--rocm` is needed for HIP. `-B /dev/dri` does **not** work: Singularity mounts user binds `nodev`.
- `LIBGL_ALWAYS_SOFTWARE=1` is needed with `--rocm`. Otherwise Mesa selects radeonsi, which cannot
  create a context on the compute-only MI250X, and ChimeraX's own OpenGL (fallback and label
  compositing) is lost. The warning "Not allowed to force software rendering …" is harmless.
- `-B /opt/rocm-7.0.1` makes the ROCm runtime visible inside the container. Binding a path that does
  not exist on the node (e.g. on CPU nodes) makes Singularity refuse to start, so drop it there.
  With `CHIMERAX_ROCM_BACKEND=1` on a CPU node, every save falls back to OpenGL and the log says so.
- Pawsey sets `SBATCH_EXPORT=NONE`: a job does not inherit your shell variables. Set them inside the
  job script, or submit with `sbatch --export=ALL,...`.
- Each 1-GCD job is an 8-core allocation. Running several ChimeraX processes per GCD raises
  throughput; see `docs/VALIDATION.md`.

## Optional ray-traced mode

```bash
git clone https://github.com/GPUOpen-LibrariesAndSDKs/HIPRT && git -C HIPRT checkout e3e2581
./install.sh --hiprt HIPRT    # builds libchxhiprt.so too; a plain ./install.sh removes it
export HIPRT_PATH=$PWD/HIPRT              # HIP RT compiles its kernels at run time
```

`HIPRT_PATH` must be the tree that `--hiprt` built: from 0.4.0 the HIP RT library
(`HIPRT/dist/bin/Release/libhiprt*.so`) is loaded from there at run time rather than through a path
recorded in `libchxhiprt.so`. Each ray-traced render runs in a worker process started with
ChimeraX's own Python, with the cache directory as its working directory.

The first `rocm save ... method rt` compiles kernels for about 40 s. They are then cached in
`$CHIMERAX_ROCM_HIPRT_CACHE` (default `~/.cache/ChimeraX-ROCm/hiprt`).

## Verifying an installation

```bash
tests/data/fetch_test_data.sh               # public inputs (RCSB, PHROG bucket), SHA-256 verified
sbatch --account=${PAWSEY_PROJECT}-gpu --export=ALL,CHIMERAX_SIF=$SIF tests/run_tests.slurm
```

The job runs the kernel test, feature suite, cache invalidation, asynchronous saving and PHROG
regression on one GCD in about 13 minutes. It works when submitted from the repository root or from
`tests/`, and exits non-zero on any failure. Overrides (pass with `--export=ALL,...`):

- `CHIMERAX_SIF`;
- `SINGULARITY` (binary path);
- `ROCM_TEST_DATA` (default `tests/data/inputs`);
- `ROCM_SINGULARITY_ARGS`, e.g. `--env XDG_DATA_HOME=/some/dir` to test an isolated install.
