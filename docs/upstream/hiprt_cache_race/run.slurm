#!/bin/bash
# SPDX-License-Identifier: MIT
# Build: hipcc -O2 -std=c++17 -I$HIPRT_PATH -L$HIPRT_PATH/dist/bin/Release -l:libhiprt0300264.so \
#          -Wl,-rpath,$HIPRT_PATH/dist/bin/Release -o cache_race cache_race.cpp
# Run:   sbatch --account=<project>-gpu --export=ALL,HIPRT_PATH=/path/to/HIPRT[,GRID=30] run.slurm
# TRIALS rounds: N processes start together in the same empty working directory, with one shared
# empty HIP RT cache directory; then one warm round. Records exit status and hit count per process.
#SBATCH --job-name=hiprt_race
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --time=02:00:00
#SBATCH --output=race_%j.log
cd "$SLURM_SUBMIT_DIR"
export HIPRT_PATH=${HIPRT_PATH:?} LD_LIBRARY_PATH=/opt/rocm-7.0.1/lib
N=${N:-8}; TRIALS=${TRIALS:-20}
echo "host=$(hostname) N=$N TRIALS=$TRIALS GRID=${GRID:-512} $(date -Is)"
for t in $(seq 1 $TRIALS); do
  W=$PWD/work_${SLURM_JOB_ID}/t$t; rm -rf $W; mkdir -p $W/hiprtcache; cd $W
  for k in $(seq 1 $N); do ( ../../${BIN:-cache_race} $W/hiprtcache ${GRID:-512} > p$k.log 2>&1; echo $? > p$k.rc ) & done; wait
  cold=$(for k in $(seq 1 $N); do echo -n "$(cat p$k.rc):$(grep -o 'hits [0-9]*' p$k.log | cut -c6-) "; done)
  ../../${BIN:-cache_race} $W/hiprtcache ${GRID:-512} > warm.log 2>&1; wrc=$?
  echo "trial $t cold [$cold] warm [$wrc:$(grep -o 'hits [0-9]*' warm.log | cut -c6-)] cwd_cache_files=$(find cache -type f 2>/dev/null | wc -l) hiprtcache_files=$(find hiprtcache -type f | wc -l)"
  grep -h -v "^hits" p*.log | sort | uniq -c | sed "s/^/    /"
  cd - > /dev/null
done
echo "done $(date -Is)"
