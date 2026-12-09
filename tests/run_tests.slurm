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
set -uo pipefail
HERE=${SLURM_SUBMIT_DIR:-$(pwd)}
[ -f "$HERE/test_kernel.py" ] || HERE=$HERE/tests        # submitted from the repository root
[ -f "$HERE/test_kernel.py" ] || { echo "cannot find tests/ (submit from the repository root or tests/)"; exit 2; }
OUT=${1:-$HERE/out_$SLURM_JOB_ID}
SIF=${CHIMERAX_SIF:?set CHIMERAX_SIF to a ChimeraX .sif image}
S=${SINGULARITY:-/software/setonix/2025.08/software/linux-sles15-zen3/gcc-14.2.0/singularityce-4.1.0-oywepmdbs2cm4lhqsz5ipg5gjty6ddc4/bin/singularity}
DATA=${ROCM_TEST_DATA:-$HERE/data/inputs}          # tests/data/fetch_test_data.sh
X="$S exec --rocm -B /scratch,/software,/opt/rocm-7.0.1 ${ROCM_SINGULARITY_ARGS:-} $SIF"
mkdir -p "$OUT"; rc=0
# Every report must be written by this run: a stale report.json left in a reused OUTDIR must
# never count as a pass. Reports older than this stamp are rejected, and each stage's own exit
# status counts as well as the report (pipefail; PIPESTATUS[0] is the application, not grep).
STAMP="$OUT/.run_started"; : > "$STAMP"
check() {   # check NAME REPORT PYTHON-EXPRESSION-ON-r
  python3 - "$2" "$STAMP" "$3" <<'PY' || { echo "$1 FAILED"; rc=1; }
import json, os, sys
rep, stamp, expr = sys.argv[1:]
if not os.path.exists(rep) or os.path.getmtime(rep) < os.path.getmtime(stamp):
    print(f"{rep}: missing or left over from an earlier run"); sys.exit(1)
r = json.load(open(rep))
sys.exit(0 if eval(expr) else 1)
PY
}
stage() {   # stage NAME FILTER COMMAND...: run, show filtered output, record the exit status
  local name=$1 filter=$2; shift 2
  "$@" > "$OUT/$name.log" 2>&1; local ec=$?
  grep -E "$filter" "$OUT/$name.log" | cut -c1-400
  [ $ec = 0 ] || { echo "$name exited with status $ec (log: $OUT/$name.log)"; rc=1; }
}
echo "== kernel test (exact visibility vs CPU ray casting)"
stage kernel "DEVICE|VALIDATION|BIG run 3|Error" env LD_LIBRARY_PATH=/opt/rocm-7.0.1/lib $X /usr/lib/ucsf-chimerax/bin/python3.14 $HERE/test_kernel.py $OUT/kernel
check kernel "$OUT/kernel/report.json" "r['validation']['triangle_id_mismatch'] == 0 and r['validation']['coverage_mismatch'] == 0 and r['clip_validation']['coverage_mismatch'] <= 0.001 * r['clip_validation']['pixels'] and r['clip_validation']['coverage_cpu'] < r['clip_validation']['coverage_unclipped'] and r['input_validation']['all_refused'] and r['input_validation']['flat_arrays_identical']"
echo "== feature suite"
stage suite '^\{|SUITE|Traceback' env LIBGL_ALWAYS_SOFTWARE=1 $X chimerax --offscreen --exit --script "$HERE/test_suite.py $DATA/1ubq.pdb $OUT/suite"
check suite "$OUT/suite/report.json" "r['passed']"
echo "== cache invalidation"
stage cache '^\{|CACHE|Traceback' env LIBGL_ALWAYS_SOFTWARE=1 $X chimerax --offscreen --exit --script "$HERE/test_cache.py $DATA $OUT/cache"
check cache "$OUT/cache/report.json" "r['passed']"
echo "== asynchronous saving"
stage async '^\{|ASYNC|Traceback' env LIBGL_ALWAYS_SOFTWARE=1 $X chimerax --offscreen --exit --script "$HERE/test_async.py $DATA/1ubq.pdb $OUT/async chimerax"
check async "$OUT/async/report.json" "r['passed']"
echo "== PHROG regression"
stage phrog 'REGRESSION|Traceback' env LIBGL_ALWAYS_SOFTWARE=1 $X chimerax --offscreen --exit --script "$HERE/regress.py $DATA/phrog/pdb $OUT/phrog 40"
check phrog "$OUT/phrog/report.json" "r['passed']"
if [ -n "${HIPRT_PATH:-}" ]; then        # library: the bundle's, or $CHIMERAX_ROCM_HIPRT_LIBRARY
  echo "== HIP RT (method rt)"
  stage rt '^\{|RT |Traceback' env LIBGL_ALWAYS_SOFTWARE=1 $X chimerax --offscreen --exit --script "$HERE/test_rt.py $DATA/1ubq.pdb $OUT/rt"
  check rt "$OUT/rt/report.json" "r['passed']"
else
  echo "== HIP RT skipped (set HIPRT_PATH to a built HIP RT tree to test method rt)"
fi
echo "ALL TESTS $([ $rc = 0 ] && echo PASSED || echo FAILED)"; exit $rc
