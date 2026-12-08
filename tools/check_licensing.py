# SPDX-License-Identifier: MIT
"""Release checks for licensing.

  python3 tools/check_licensing.py             every tracked file has an SPDX identifier or a REUSE.toml
                                               entry; LGPL files carry the UCSF notice; MIT files do not
                                               contain the ChimeraX-derived functions
  python3 tools/check_licensing.py --wheel W   the wheel holds only bundle modules, libraries, legal files
"""
import fnmatch, re, subprocess, sys, zipfile

LGPL_FILES = {"hip/chimerax_shading.h", "hip/chimerax_shading_rt.h", "src/chimerax_shadows.py"}
DERIVED_SYMBOLS = ["// reflect(Lk, N1)", "1.f / cosv", "float4 chx_rt_shade(", "def shadow_params", "def casts_shadow",
                   "def depth_cue_range", "nf * (d0 - ds)", "0.25f * SH.ms_count", "0.25f * p.ms_count"]


def check_tree():
    globs = []
    for line in open("REUSE.toml"):
        if line.startswith("path"):
            globs += re.findall(r'"([^"]+)"', line)
    files = subprocess.run(["git", "ls-files"], capture_output=True, text=True, check=True).stdout.split()
    errors = []
    for f in files:
        if f.startswith("LICENSES/"):
            continue
        covered = any(fnmatch.fnmatch(f, g.replace("**", "*")) or fnmatch.fnmatch(f, g) for g in globs)
        try:
            text = open(f, errors="replace").read()
        except OSError:
            text = ""
        m = re.search(r"SPDX-License-Identifier: (\S+)", text[:2000])
        if not m and not covered:
            errors.append(f"{f}: no SPDX identifier and no REUSE.toml entry")
            continue
        lic = m.group(1) if m else None
        if f in LGPL_FILES:
            if lic != "LGPL-2.1-only" or "=== UCSF ChimeraX Copyright ===" not in text:
                errors.append(f"{f}: must be LGPL-2.1-only with the UCSF notice")
        elif lic and lic != "MIT" and not f.startswith(("REUSE.toml",)):
            if lic not in ("CC0-1.0", "CC-BY-4.0"):
                errors.append(f"{f}: unexpected licence {lic}")
        if lic == "MIT":
            for sym in DERIVED_SYMBOLS:
                if sym in text and f != "tools/check_licensing.py":
                    errors.append(f"{f}: MIT file contains ChimeraX-derived code ({sym!r})")
    for f in LGPL_FILES:
        if f not in files:
            errors.append(f"{f}: expected LGPL file is not tracked")
    if errors:
        sys.exit("licensing check FAILED:\n  " + "\n  ".join(errors))
    print(f"licensing check: {len(files)} tracked files covered; LGPL files: {', '.join(sorted(LGPL_FILES))}")


def check_wheel(path):
    ok = re.compile(r"^(chimerax/rocm/[A-Za-z_]+\.py|chimerax/rocm/lib/libchxhip(rt)?\.so|chimerax/rocm/legal/[^/]+"
                    r"|chimerax_rocm-[^/]+\.dist-info/(licenses/)?[^/]+)$")
    names = zipfile.ZipFile(path).namelist()
    bad = [n for n in names if not ok.match(n)]
    need = ["chimerax/rocm/legal/LICENSE", "chimerax/rocm/legal/NOTICE", "chimerax/rocm/legal/LGPL-2.1-only.txt",
            "chimerax/rocm/legal/MIT.txt", "chimerax/rocm/chimerax_shadows.py"]
    missing = [n for n in need if n not in names]
    if bad or missing:
        sys.exit(f"wheel check FAILED: unexpected {bad}; missing {missing}")
    print(f"wheel check: {len(names)} entries, only bundle modules, libraries and legal files")


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "--wheel":
        check_wheel(sys.argv[2])
    else:
        check_tree()
