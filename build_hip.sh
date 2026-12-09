#!/bin/bash
# SPDX-License-Identifier: MIT
# Build the HIP renderer library into src/lib/ before building the bundle.
#   ./build_hip.sh                 libchxhip.so (rasteriser, required)
#   ./build_hip.sh --hiprt DIR     also HIP RT 3.2.0 in DIR and libchxhiprt.so (optional, method rt)
#   ./build_hip.sh --mit-only      generic MIT-only rasteriser (no ChimeraX-derived shading; NOT
#                                  pixel-compatible with ChimeraX), written to build-mit/ (not packaged)
# Environment: ROCM (default /opt/rocm-7.0.1), OFFLOAD_ARCH (default gfx90a, MI250X).
set -euo pipefail
ROCM=${ROCM:-/opt/rocm-7.0.1}
ARCH=${OFFLOAD_ARCH:-gfx90a}
cd "$(dirname "$0")"
mkdir -p src/lib src/legal
# legal files travel inside the wheel (chimerax/rocm/legal/); LGPL-2.1 source offer: see NOTICE
cp LICENSE NOTICE ATTRIBUTION.md src/legal/ && cp LICENSES/*.txt src/legal/
if [ "${1:-}" = "--mit-only" ]; then
  mkdir -p build-mit
  $ROCM/bin/hipcc --offload-arch=$ARCH -O3 -fPIC -shared -std=c++17 -DCHX_BASIC_SHADING -Wl,-rpath,$ROCM/lib \
      -o build-mit/libchxhip_mit.so hip/chxhip.hip
  echo "built build-mit/libchxhip_mit.so (MIT-only, basic shading; not packaged); use with CHIMERAX_ROCM_LIBRARY"
  exit 0
fi
$ROCM/bin/hipcc --offload-arch=$ARCH -O3 -fPIC -shared -std=c++17 -Wl,-rpath,$ROCM/lib \
    -o src/lib/libchxhip.so hip/chxhip.hip
echo "built src/lib/libchxhip.so for $ARCH with $ROCM"
# The optional HIP RT library is rebuilt only with --hiprt: never leave one from an earlier build
# behind, where it would be packaged into the wheel (pyproject includes src/lib/*.so).
[ "${1:-}" = "--hiprt" ] || rm -f src/lib/libchxhiprt.so
if [ "${1:-}" = "--hiprt" ]; then
  H=$(cd "$2" && pwd)
  # Plain GCC: on Cray systems CMake otherwise picks the CC wrapper, which silently links
  # xpmem/cray-mpich/libsci into libhiprt.
  cmake -DCMAKE_BUILD_TYPE=Release -DBITCODE=OFF -DHIP_PATH=$ROCM -DFORCE_DISABLE_CUDA=ON -DNO_UNITTEST=ON \
        -DCMAKE_CXX_COMPILER=$(command -v g++) -DCMAKE_C_COMPILER=$(command -v gcc) -S "$H" -B "$H/build-rocm"
  cmake --build "$H/build-rocm" -j 8
  LIB=$(ls "$H"/dist/bin/Release/libhiprt*.so | head -1)
  # No run path to the HIP RT build tree (it would be this machine's path): at run time
  # hiprt_worker.py loads libhiprt*.so from $HIPRT_PATH/dist/bin/Release before this library.
  $ROCM/bin/hipcc -O2 -fPIC -shared -std=c++17 -I"$H" -L"$(dirname "$LIB")" -l:$(basename "$LIB") \
      -Wl,-rpath,$ROCM/lib -o src/lib/libchxhiprt.so hip/chxhiprt.cpp
  echo "built src/lib/libchxhiprt.so; set HIPRT_PATH=$H when using 'method rt'"
fi
