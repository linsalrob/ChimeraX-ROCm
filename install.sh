#!/bin/bash
# SPDX-License-Identifier: MIT
# Reproducible build + install of ChimeraX-ROCm into the user's ChimeraX bundle directory.
#   ./install.sh                      build libchxhip.so and the wheel, (re)install, smoke-test
#   ./install.sh --hiprt DIR          also build libchxhiprt.so against HIP RT in DIR (optional
#                                     method rt) and include it in the wheel
# Environment:
#   CHIMERAX   command that runs ChimeraX, e.g. 'singularity exec -B /scratch,/software chimerax.sif chimerax'
#              (default: chimerax on PATH)
#   ROCM, OFFLOAD_ARCH   passed to build_hip.sh (defaults /opt/rocm-7.0.1, gfx90a)
set -euo pipefail
cd "$(dirname "$0")"
CHIMERAX=${CHIMERAX:-chimerax}
./build_hip.sh "$@"            # no arguments: rasteriser only (removes a stale libchxhiprt.so)
rm -rf build dist ./*.egg-info
$CHIMERAX --nogui --exit --cmd "devel build $PWD" 2>&1 | grep -E "Distribution is|rror" || true
WHEEL=$(ls dist/chimerax_rocm-*.whl | head -1)
[ -f "$WHEEL" ] || { echo "wheel was not built" >&2; exit 1; }
# The bundle is imported at startup (custom-init), so uninstall first instead of a deferred reinstall.
$CHIMERAX --nogui --exit --cmd "toolshed uninstall ChimeraX-ROCm" 2>&1 | grep -E "Removed|not installed|rror" || true
$CHIMERAX --nogui --exit --cmd "toolshed install $PWD/$WHEEL" 2>&1 | grep -E "Installed|rror"
USAGE=$($CHIMERAX --nogui --exit --cmd "usage rocm save" 2>&1 || true)
if grep -q "'rocm save'" <<< "$USAGE"; then echo "smoke test: rocm commands registered"
else echo "smoke test FAILED: 'rocm save' not registered" >&2; exit 1; fi
echo "installed $WHEEL"
