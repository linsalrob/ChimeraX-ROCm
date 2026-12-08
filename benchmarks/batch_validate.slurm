#!/bin/bash
# SPDX-License-Identifier: MIT
# Large-batch validation: one array element per chunk, one GCD each, inputs on node-local storage.
#   sbatch --account=${PAWSEY_PROJECT}-gpu --array=0-19 \
#     --export=NONE,SAMPLE=/path/sample10k.tsv,NCHUNKS=20,OUT=/path/out,BV=/path/benchmarks benchmarks/batch_validate.slurm
# Needs CHIMERAX_SIF, a host python3 with numpy+Pillow (PYTHON), and the bundle installed.
#SBATCH --job-name=rocm_batch
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --time=01:30:00
#SBATCH --output=batch_%A_%a.log
set -u
S=${SINGULARITY:-/software/setonix/2025.08/software/linux-sles15-zen3/gcc-14.2.0/singularityce-4.1.0-oywepmdbs2cm4lhqsz5ipg5gjty6ddc4/bin/singularity}
SIF=${CHIMERAX_SIF:?set CHIMERAX_SIF to a ChimeraX .sif image}
PY=${PYTHON:-python3}
K=$SLURM_ARRAY_TASK_ID
WD=${TMPDIR:-/tmp}/rocm_batch_${SLURM_ARRAY_JOB_ID}_$K
mkdir -p "$OUT" "$WD"; trap 'rm -rf "$WD"' EXIT
echo "host=$(hostname) chunk=$K/$NCHUNKS workdir=$WD"
SECONDS=0
$PY "$BV/batch_validate.py" fetch "$SAMPLE" "$K" "$NCHUNKS" - "$WD" || exit 1
echo "FETCH ${SECONDS}s"
$PY "$BV/batch_validate.py" cxc "$WD"
SECONDS=0
LIBGL_ALWAYS_SOFTWARE=1 $S exec --rocm --env CHIMERAX_ROCM_BACKEND=1 -B /scratch,/software,/opt/rocm-7.0.1,"$WD" "$SIF" \
  chimerax --offscreen --nogui --exit "$WD/render.cxc" > "$WD/chimerax.log" 2>&1
RC=$?
echo "RENDER ${SECONDS}s rc=$RC images=$(find "$WD/gpu" -name '*.png' | wc -l) fallbacks=$(grep -c 'using the OpenGL' "$WD/chimerax.log") errors=$(grep -cE 'Traceback|Error' "$WD/chimerax.log")"
grep -E 'using the OpenGL|Traceback|Error' "$WD/chimerax.log" | head -20 > "$OUT/chunk_$K.issues.txt"
$PY "$BV/batch_validate.py" compare "$WD" "$OUT/chunk_$K.json"
tar -C "$WD" -cf "$OUT/chunk_${K}_gpu.tar" gpu
