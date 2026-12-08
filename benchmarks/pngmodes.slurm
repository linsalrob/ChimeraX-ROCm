#!/bin/bash
# SPDX-License-Identifier: MIT
# PNG save modes (sync/async, compression level) on the 400-structure sample.
#   sbatch --account=<project>-gpu --export=ALL benchmarks/pngmodes.slurm
# Needs CHIMERAX_SIF, PHROG_DATASET, WORK, and PYTHON (a python3 with numpy and Pillow).
#SBATCH --job-name=rocm_pngmodes
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --time=00:40:00
#SBATCH --output=pngmodes_%j.log
S=${SINGULARITY:-/software/setonix/2025.08/software/linux-sles15-zen3/gcc-14.2.0/singularityce-4.1.0-oywepmdbs2cm4lhqsz5ipg5gjty6ddc4/bin/singularity}
DS=${PHROG_DATASET:?set PHROG_DATASET}
SIF=${CHIMERAX_SIF:?set CHIMERAX_SIF to a ChimeraX .sif image}
W=${WORK:?set WORK}/pngmodes_$SLURM_JOB_ID
for mode in "sync6 0 6" "async6 1 6" "async1 1 1"; do set -- $mode; tag=$1 async=$2 lvl=$3
  mkdir -p $W/$tag; sed "s|^save gpu_|save $W/$tag/|; s|^open |open $DS/|" $DS/render_sample.cxc > $W/$tag.cxc
  grep '^save' $W/$tag.cxc | awk '{print $2}' | xargs -n1 dirname | sort -u | xargs mkdir -p
  SECONDS=0
  LIBGL_ALWAYS_SOFTWARE=1 $S exec --rocm --env CHIMERAX_ROCM_BACKEND=1,CHIMERAX_ROCM_ASYNC_SAVE=$async,CHIMERAX_ROCM_COMPRESS_LEVEL=$lvl \
    -B /scratch,/software,/opt/rocm-7.0.1 "$SIF" \
    chimerax --offscreen --nogui --exit $W/$tag.cxc > $W/$tag.log 2>&1
  echo "$tag wall=${SECONDS}s files=$(find $W/$tag -name '*.png' | wc -l) bytes=$(du -sb $W/$tag | cut -f1) errors=$(grep -ciE 'error|fail' $W/$tag.log)"
done
${PYTHON:-python3} - $W <<'PY'
import sys, glob, os, numpy as np
from PIL import Image
W = sys.argv[1]; bad = 0; n = 0
for f in glob.glob(f"{W}/sync6/**/*.png", recursive=True):
    a = np.asarray(Image.open(f))
    for t in ("async6", "async1"):
        b = np.asarray(Image.open(f.replace("/sync6/", f"/{t}/")))
        n += 1; bad += int(not np.array_equal(a, b))
print(f"decoded pixel comparisons: {n}, differing: {bad}")
PY
