#!/bin/bash
# SPDX-License-Identifier: MIT
# Build release artefacts into release/<version>/ (local only; nothing is published):
#   source archive from the committed tree, wheel, SHA256SUMS, environment metadata, wheel listing,
#   and a git bundle of the repository history (for creating the standalone repository later).
# The wheel is built from an export of the committed tree (git archive), never from the working
# directory, so it cannot contain untracked or ignored files that the source archive lacks.
# Checks: every tracked file has an SPDX identifier or a REUSE.toml entry; the wheel contains exactly
# the committed modules, libchxhip.so (and optionally libchxhiprt.so) and the legal files; no shared
# library has a run path outside the ROCm installation (no path on the build machine).
# Usage: CHIMERAX='...' tools/make_release.sh
set -euo pipefail
cd "$(dirname "$0")/.."
VERSION=$(python3 -c "import re;print(re.search(r'__version__ = \"([^\"]+)\"', open('src/__init__.py').read()).group(1))")
[ -z "$(git status --porcelain --untracked-files=no)" ] || { echo "commit changes first" >&2; exit 1; }
OUT=release/$VERSION; rm -rf "$OUT"; mkdir -p "$OUT"
COMMIT=$(git rev-parse HEAD)
python3 tools/check_licensing.py
git archive --format=tar.gz --prefix="ChimeraX-ROCm-$VERSION/" -o "$OUT/ChimeraX-ROCm-$VERSION-src.tar.gz" HEAD
# RELEASE_WITH_HIPRT=1 HIPRT_DIR=/path/to/HIPRT also builds and ships libchxhiprt.so (method rt).
HIPRT_ARGS=()
if [ "${RELEASE_WITH_HIPRT:-0}" = 1 ]; then
  HIPRT_ARGS=(--hiprt "$(cd "${HIPRT_DIR:?set HIPRT_DIR to the HIP RT source tree when RELEASE_WITH_HIPRT=1}" && pwd)")
fi
BUILD=$(mktemp -d "$PWD/release/.build-$VERSION.XXXXXX")
trap 'rm -rf "$BUILD"' EXIT
git archive HEAD | tar -x -C "$BUILD"
(cd "$BUILD" && CHIMERAX=${CHIMERAX:-chimerax} ./install.sh "${HIPRT_ARGS[@]}") > "$OUT/install.log" 2>&1
cp "$BUILD"/dist/*.whl "$OUT/"
python3 - "$OUT" <<'PY' > "$OUT/WHEEL_CONTENTS.txt"
import sys, glob, zipfile
w = glob.glob(sys.argv[1] + "/*.whl")[0]
for i in zipfile.ZipFile(w).infolist():
    print(f"{i.file_size:>10}  {i.filename}")
PY
python3 tools/check_licensing.py --wheel "$OUT"/*.whl $([ "${RELEASE_WITH_HIPRT:-0}" = 1 ] && echo --with-hiprt)
# Shared libraries in the wheel and what they load. libchxhiprt.so needs HIP RT's library, which
# raytrace.py loads from $HIPRT_PATH at run time; it is only shipped when asked for (RELEASE_WITH_HIPRT=1).
python3 - "$OUT" "${RELEASE_WITH_HIPRT:-0}" <<'PY' > "$OUT/LIBRARY_DEPENDENCIES.txt"
import glob, subprocess, sys, tempfile, zipfile
out, with_rt = sys.argv[1], sys.argv[2] == "1"
w = zipfile.ZipFile(glob.glob(out + "/*.whl")[0])
sos = [n for n in w.namelist() if n.endswith(".so")]
if any(n.endswith("libchxhiprt.so") for n in sos) and not with_rt:
    sys.exit("wheel contains libchxhiprt.so but RELEASE_WITH_HIPRT is not 1")
if with_rt and not any(n.endswith("libchxhiprt.so") for n in sos):
    sys.exit("RELEASE_WITH_HIPRT=1 but the wheel has no libchxhiprt.so")
with tempfile.TemporaryDirectory() as d:
    for n in sos:
        p = w.extract(n, d)
        dyn = subprocess.run(["readelf", "-d", p], capture_output=True, text=True, check=True).stdout
        print(n)
        for line in dyn.splitlines():
            if "(NEEDED)" in line or "(RUNPATH)" in line or "(RPATH)" in line:
                print("   ", line.strip())
            if "(RUNPATH)" in line or "(RPATH)" in line:
                for d in line.split("[", 1)[1].rstrip("]").split(":"):
                    if not (d.startswith("/opt/rocm") or d.startswith("$ORIGIN")):
                        sys.exit(f"{n} has run path {d}, a directory on the build machine")
PY
git bundle create "$OUT/ChimeraX-ROCm-$VERSION.gitbundle" --all
{
  echo "version: $VERSION"
  echo "commit: $COMMIT"
  echo "built: $(date -Is)"
  echo "host: $(uname -srm)"
  echo "rocm: $(cat ${ROCM:-/opt/rocm-7.0.1}/.info/version 2>/dev/null)"
  echo "hipcc: $(${ROCM:-/opt/rocm-7.0.1}/bin/hipcc --version 2>&1 | head -1)"
  echo "clang: $(${ROCM:-/opt/rocm-7.0.1}/bin/hipcc --version 2>&1 | grep -m1 'clang version')"
  echo "offload_arch: ${OFFLOAD_ARCH:-gfx90a}"
  echo "chimerax: $($CHIMERAX --nogui --exit --cmd version 2>/dev/null | grep -o "UCSF ChimeraX version: .*" | head -1)"
  echo "library_sha256: $(sha256sum "$BUILD"/src/lib/libchxhip.so | cut -d' ' -f1)"
} > "$OUT/ENVIRONMENT.txt"
(cd "$OUT" && sha256sum ChimeraX-ROCm-*-src.tar.gz *.whl *.gitbundle > SHA256SUMS)
echo "release candidate artefacts in $OUT:"; ls -l "$OUT"
