#!/bin/bash
# SPDX-License-Identifier: MIT
# Render an existing, unmodified ChimeraX script on one Setonix MI250X GCD with ChimeraX-ROCm.
#   sbatch --account=${PAWSEY_PROJECT}-gpu examples/phrog_render.slurm render.cxc
#   (#SBATCH lines do not expand variables, so pass the account on the command line)
#SBATCH --job-name=chimerax_gpu
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --time=01:00:00
module load singularity/4.1.0-nohost
SIF=${CHIMERAX_SIF:?set CHIMERAX_SIF to the ChimeraX container image}
# LIBGL_ALWAYS_SOFTWARE=1 keeps ChimeraX's own (llvmpipe) OpenGL usable next to HIP, for the fallback.
LIBGL_ALWAYS_SOFTWARE=1 singularity exec --rocm --env CHIMERAX_ROCM_BACKEND=1 -B /opt/rocm-7.0.1 "$SIF" \
    chimerax --offscreen --nogui --exit "$1"
