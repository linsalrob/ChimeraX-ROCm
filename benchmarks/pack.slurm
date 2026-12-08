#!/bin/bash
# SPDX-License-Identifier: MIT
# Concurrency study: N ChimeraX processes sharing one GCD (8 cores), 400 PHROG structures total.
#   sbatch --account=<project>-gpu --export=ALL benchmarks/pack.slurm
# Needs CHIMERAX_SIF, PHROG_DATASET (directory holding render_sample.cxc and its inputs, from
# benchmarks/fetch_sample.py) and WORK (output directory).
#SBATCH --job-name=rocm_pack
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --time=01:30:00
#SBATCH --output=pack_%j.log
S=${SINGULARITY:-/software/setonix/2025.08/software/linux-sles15-zen3/gcc-14.2.0/singularityce-4.1.0-oywepmdbs2cm4lhqsz5ipg5gjty6ddc4/bin/singularity}
SIF=${CHIMERAX_SIF:?set CHIMERAX_SIF to a ChimeraX .sif image}
DS=${PHROG_DATASET:?set PHROG_DATASET}
W=${WORK:?set WORK}/pack_$SLURM_JOB_ID; mkdir -p $W
echo "host=$(hostname) cpus=$(nproc)"
for N in 1 2 4 8; do
  rm -rf $W/n$N; mkdir -p $W/n$N
  # split the 400 open..close blocks round-robin into N scripts writing to their own directory
  python3 - $DS/render_sample.cxc $W/n$N $N <<'PY'
import os, sys
src, out, n = sys.argv[1], sys.argv[2], int(sys.argv[3])
lines = open(src).read().splitlines()
blocks = [lines[i:i + 6] for i in range(0, len(lines), 6)]
for k in range(n):
    with open(f"{out}/part{k}.cxc", "w") as f:
        for b in blocks[k::n]:
            # ChimeraX resolves relative paths in a .cxc against the script's directory: use absolute inputs
            f.write("\n".join(l.replace("save gpu_", f"save {out}/").replace("open ", f"open {os.path.dirname(src)}/") for l in b) + "\n")
import os
for b in blocks:
    path = b[4].split()[1].replace("gpu_", f"{out}/", 1)
    os.makedirs(os.path.dirname(path), exist_ok=True)
PY
  cd $DS; SECONDS=0
  for k in $(seq 0 $((N-1))); do
    LIBGL_ALWAYS_SOFTWARE=1 $S exec --rocm --env CHIMERAX_ROCM_BACKEND=1 -B /scratch,/software,/opt/rocm-7.0.1 $SIF \
      chimerax --offscreen --nogui --exit $W/n$N/part$k.cxc > $W/n$N/log$k.txt 2>&1 &
  done
  wait
  T=$SECONDS; n=$(find $W/n$N -name "*.png" | wc -l); fb=$(cat $W/n$N/log*.txt | grep -c "using the OpenGL")
  echo "N=$N wall=${T}s images=$n fallbacks=$fb images_per_s=$(python3 -c "print(round($n/max($T,1),2))")"
done
