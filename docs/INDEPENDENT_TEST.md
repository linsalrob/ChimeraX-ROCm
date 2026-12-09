# Independent install and test: handoff

For: a tester who is not the developer.
Goal: (1) build a licensed container with a **stable, numbered ChimeraX release** (1.12, or 1.13 if
it is final by then), and (2) install and test ChimeraX-ROCm on Setonix **using only the
documentation**, then report what was unclear or broken. Expected effort: about two hours, most of it
waiting for Slurm.

Please do not share the container image outside the project: ChimeraX may not be redistributed
without UCSF's permission.

## Part 1: build the ChimeraX container (you accept the ChimeraX licence)

1. On <https://www.cgl.ucsf.edu/chimerax/download.html>, accept the licence and download the
   **Ubuntu `.deb` of the numbered release** (not a daily or candidate build). Pick the Ubuntu version
   the release offers that is closest to 26.04. Record the file name and its SHA-256
   (`sha256sum file.deb`).
2. Build the image the same way as the 1.13 RC image (podman on `setonix-podman01`, then convert),
   for example:

   ```dockerfile
   FROM ubuntu:<matching version>
   COPY ucsf-chimerax_<version>_amd64.deb /tmp/
   RUN apt-get update && apt-get install -y /tmp/ucsf-chimerax_<version>_amd64.deb \
       && rm /tmp/*.deb && rm -rf /var/lib/apt/lists/*
   ```

   ```bash
   podman build -t chimerax:<version> .
   podman save --format oci-archive -o chimerax_<version>.tar chimerax:<version>
   singularity build chimerax_<version>.sif oci-archive://chimerax_<version>.tar
   ```
3. Put the `.sif` in `/scratch/$PAWSEY_PROJECT/` (project-only) and note its SHA-256 and
   `singularity exec chimerax_<version>.sif chimerax --version`.

## Part 2: install and test, following the documentation only

Work from a fresh checkout of the beta tag, and use an isolated ChimeraX user directory so that the
developer's install does not interfere:

```bash
git clone --branch v0.3.0b2 https://github.com/linsalrob/ChimeraX-ROCm.git && cd ChimeraX-ROCm
git rev-parse HEAD                      # record this commit in your report
export CHIMERAX_SIF=/scratch/$PAWSEY_PROJECT/chimerax_<version>.sif
export XDG_DATA_HOME=/scratch/$PAWSEY_PROJECT/$USER/rocm-test-xdg     # isolated bundle install
```

Then follow `README.md` and `docs/INSTALL.md` exactly as written:

1. Build and install the bundle (`install.sh`, on a login node, as `docs/INSTALL.md` describes).
2. Run the smoke test the docs give.
3. Fetch the test data and submit the test suite (about 15 minutes on one GCD):

   ```bash
   tests/data/fetch_test_data.sh
   ROCM_SINGULARITY_ARGS="--env XDG_DATA_HOME=$XDG_DATA_HOME" \
     sbatch --account=${PAWSEY_PROJECT}-gpu --export=ALL tests/run_tests.slurm
   ```

   The log's last line should be `ALL TESTS PASSED`. (The HIP RT test is skipped unless you also build
   the optional ray tracer; that is fine.)
4. Render one of your own existing `.cxc` scripts, unmodified, with `CHIMERAX_ROCM_BACKEND=1`
   (`examples/phrog_render.slurm`), and compare the image with your CPU render by eye.

If practical, repeat Part 2 with the ChimeraX 1.13 release-candidate image the developer used
(`chimerax_1.13_26.04.sif`, project-only), so that the two ChimeraX versions can be compared.

## What to report (open an issue on https://github.com/linsalrob/ChimeraX-ROCm, or tell the maintainer)

- ChimeraX version, deb file name and SHA-256; SIF SHA-256.
- For each step: worked / failed, time taken, and the exact command if you had to deviate from the docs.
- The last line of the test log (`ALL TESTS PASSED` or `FAILED`), plus the job ID.
- Anything in the docs that was ambiguous, missing or wrong, however small.

The developer will add the result to `docs/COMPATIBILITY.md` and `docs/VALIDATION.md`, marking that
ChimeraX release as tested only if the full suite passes.
