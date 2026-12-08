#!/bin/bash
# SPDX-License-Identifier: MIT
# Full ChimeraX-ROCm test run on one MI250X GCD (about 13 minutes).
# Usage, from the repository root or from tests/:
#   sbatch --account=<project>-gpu --export=ALL tests/run_tests.slurm [OUTDIR]
# (--export=ALL passes the variables below; Pawsey sets SBATCH_EXPORT=NONE site-wide.)
# Overrides: CHIMERAX_SIF, SINGULARITY, ROCM_TEST_DATA (default tests/data/inputs, from
# tests/data/fetch_test_data.sh), ROCM_SINGULARITY_ARGS (extra exec arguments, e.g.
# "--env XDG_DATA_HOME=/path" for an isolated ChimeraX install).
#SBATCH --job-name=rocm_tests
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --time=01:00:00
#SBATCH --output=rocm_tests_%j.log
set -u
HERE=${SLURM_SUBMIT_DIR:-$(pwd)}
[ -f "$HERE/test_kernel.py" ] || HERE=$HERE/tests        # submitted from the repository root
[ -f "$HERE/test_kernel.py" ] || { echo "cannot find tests/ (submit from the repository root or tests/)"; exit 2; }
OUT=${1:-$HERE/out_$SLURM_JOB_ID}
SIF=${CHIMERAX_SIF:?set CHIMERAX_SIF to a ChimeraX .sif image}
S=${SINGULARITY:-/software/setonix/2025.08/software/linux-sles15-zen3/gcc-14.2.0/singularityce-4.1.0-oywepmdbs2cm4lhqsz5ipg5gjty6ddc4/bin/singularity}
DATA=${ROCM_TEST_DATA:-$HERE/data/inputs}          # tests/data/fetch_test_data.sh
X="$S exec --rocm -B /scratch,/software,/opt/rocm-7.0.1 ${ROCM_SINGULARITY_ARGS:-} $SIF"
mkdir -p $OUT; rc=0
echo "== kernel test (exact visibility vs CPU ray casting)"
LD_LIBRARY_PATH=/opt/rocm-7.0.1/lib $X /usr/lib/ucsf-chimerax/bin/python3.14 $HERE/test_kernel.py $OUT/kernel 2>&1 | grep -E "DEVICE|VALIDATION|BIG run 3|Error" || rc=1
python3 -c "import json,sys; v=json.load(open('$OUT/kernel/report.json'))['validation']; sys.exit(0 if v['triangle_id_mismatch']==0 and v['coverage_mismatch']==0 else 1)" || { echo "kernel test FAILED"; rc=1; }
echo "== feature suite"
LIBGL_ALWAYS_SOFTWARE=1 $X chimerax --offscreen --exit --script "$HERE/test_suite.py $DATA/1ubq.pdb $OUT/suite" 2>&1 | grep -E '^\{|SUITE|Traceback' | cut -c1-400 || true
python3 -c "import json,sys; sys.exit(0 if json.load(open('$OUT/suite/report.json'))['passed'] else 1)" || rc=1
echo "== cache invalidation"
LIBGL_ALWAYS_SOFTWARE=1 $X chimerax --offscreen --exit --script "$HERE/test_cache.py $DATA $OUT/cache" 2>&1 | grep -E '^\{|CACHE|Traceback' | cut -c1-300 || true
python3 -c "import json,sys; sys.exit(0 if json.load(open('$OUT/cache/report.json'))['passed'] else 1)" || rc=1
echo "== asynchronous saving"
LIBGL_ALWAYS_SOFTWARE=1 $X chimerax --offscreen --exit --script "$HERE/test_async.py $DATA/1ubq.pdb $OUT/async chimerax" 2>&1 | grep -E '^\{|ASYNC|Traceback' | cut -c1-300 || true
python3 -c "import json,sys; sys.exit(0 if json.load(open('$OUT/async/report.json'))['passed'] else 1)" || rc=1
echo "== PHROG regression"
LIBGL_ALWAYS_SOFTWARE=1 $X chimerax --offscreen --exit --script "$HERE/regress.py $DATA/phrog/pdb $OUT/phrog 40" 2>&1 | grep -E 'REGRESSION|Traceback' || true
python3 -c "import json,sys; sys.exit(0 if json.load(open('$OUT/phrog/report.json'))['passed'] else 1)" || rc=1
if [ -n "${HIPRT_PATH:-}" ] && [ -n "${CHIMERAX_ROCM_HIPRT_LIBRARY:-}" ]; then
  echo "== HIP RT (method rt)"
  LIBGL_ALWAYS_SOFTWARE=1 $X chimerax --offscreen --exit --script "$HERE/test_rt.py $DATA/1ubq.pdb $OUT/rt" 2>&1 | grep -E '^\{|RT |Traceback' | cut -c1-300 || true
  python3 -c "import json,sys; sys.exit(0 if json.load(open('$OUT/rt/report.json'))['passed'] else 1)" || rc=1
else
  echo "== HIP RT skipped (set HIPRT_PATH and CHIMERAX_ROCM_HIPRT_LIBRARY to test method rt)"
fi
echo "ALL TESTS $([ $rc = 0 ] && echo PASSED || echo FAILED)"; exit $rc
