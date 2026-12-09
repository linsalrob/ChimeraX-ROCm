# SPDX-License-Identifier: MIT
"""Release checks for licensing.

  python3 tools/check_licensing.py             every tracked file has an SPDX identifier or a REUSE.toml
                                               entry; LGPL files carry the UCSF notice; regression guards
                                               on the MIT/LGPL boundary (below)
  python3 tools/check_licensing.py --wheel W [--with-hiprt]
                                               the wheel holds exactly the committed bundle modules,
                                               libchxhip.so (and libchxhiprt.so), and the legal files
  python3 tools/check_licensing.py --update-boundary-hashes
                                               after a reviewed change to an LGPL file

What this can and cannot establish. The boundary was set by a function-level review
(docs/LICENSING_AUDIT.md); this script only guards against regressions of that review:
  * the three LGPL files are pinned by SHA-256 (tools/lgpl_boundary.sha256), so any change to
    them fails until someone reviews the boundary and updates the hashes;
  * no MIT file may define or redefine a function defined in an LGPL file;
  * no MIT file may contain known fragments of the derived formulas (whitespace-insensitive).
A rewritten or reordered formula passes these checks: they are not a provenance test, and code
review remains the control for new code near the boundary.
"""
import fnmatch, hashlib, os, re, subprocess, sys, zipfile

LGPL_FILES = {"hip/chimerax_shading.h", "hip/chimerax_shading_rt.h", "src/chimerax_shadows.py"}
DERIVED_SYMBOLS = ["// reflect(Lk, N1)", "1.f / cosv", "float4 chx_rt_shade(", "def shadow_params", "def casts_shadow",
                   "def depth_cue_range", "nf * (d0 - ds)", "0.25f * SH.ms_count", "0.25f * p.ms_count",
                   # light colour products (opengl.py _light_shader_parameter_values), as written in the
                   # LGPL files; MIT files must call chx_rt_light_products / chx_shade_lit instead
                   "p.diffuse_reflectivity * p.key_intensity", "p.specular_reflectivity * p.key_intensity",
                   "p.diffuse_reflectivity * p.fill_intensity", "p.ambient_reflectivity * p.ambient_intensity",
                   "P.key_intensity * P.diffuse_reflectivity", "P.key_intensity * P.specular_reflectivity",
                   "P.fill_intensity * P.diffuse_reflectivity", "P.ambient_intensity * P.ambient_reflectivity"]


HASH_FILE = "tools/lgpl_boundary.sha256"


def _sha(f):
    return hashlib.sha256(open(f, "rb").read()).hexdigest()


def _squash(text):
    return re.sub(r"\s+", "", text)


def lgpl_function_names():
    """Functions defined in the LGPL files (Python def, C/C++/HIP function definitions)."""
    names = set()
    for f in LGPL_FILES:
        text = open(f).read()
        names |= set(re.findall(r"^def\s+([A-Za-z_]\w*)\s*\(", text, re.M))       # top-level only
        names |= set(re.findall(r"^\s*(?:__device__|__host__|static|inline|__forceinline__|\s)+[\w:<>,\s\*&]*?\b"
                                r"([A-Za-z_]\w*)\s*\([^;{]*\)\s*\{", text, re.M))
    return names - {"if", "for", "while", "switch", "return", "sizeof"}


# hip/basic_shading.h is the independently written MIT alternative (build_hip.sh --mit-only): it
# implements the same interface, so it defines functions with the same names by design.
SAME_INTERFACE = {"hip/basic_shading.h": {"chx_shade_lit", "chx_depth_cue"}}


def check_boundary(files):
    errors = []
    pinned = {}
    if os.path.exists(HASH_FILE):
        for line in open(HASH_FILE):
            if line.strip() and not line.startswith("#"):
                h, f = line.split()
                pinned[f] = h
    for f in sorted(LGPL_FILES):
        if pinned.get(f) != _sha(f):
            errors.append(f"{f}: changed since the boundary was last reviewed; review it against "
                          f"docs/LICENSING_AUDIT.md, then run --update-boundary-hashes")
    names = lgpl_function_names()
    for f in files:
        if f in LGPL_FILES or f == "tools/check_licensing.py" or not f.endswith((".py", ".h", ".hip", ".cpp")):
            continue
        text = open(f, errors="replace").read()
        for n in names - SAME_INTERFACE.get(f, set()):
            if re.search(r"^\s*def\s+%s\s*\(" % n, text, re.M) or \
               re.search(r"\b%s\s*\([^;{]*\)\s*\{" % n, text):
                errors.append(f"{f}: defines {n}(), which is defined in an LGPL file")
    return errors


def update_hashes():
    with open(HASH_FILE, "w") as fh:
        fh.write("# SPDX-License-Identifier: MIT\n")
        fh.write("# SHA-256 of the LGPL-2.1-only files at the last boundary review (tools/check_licensing.py)\n")
        for f in sorted(LGPL_FILES):
            fh.write(f"{_sha(f)}  {f}\n")
    print(f"wrote {HASH_FILE}")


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
            squashed = _squash(text)
            for sym in DERIVED_SYMBOLS:
                if _squash(sym) in squashed and f != "tools/check_licensing.py":
                    errors.append(f"{f}: MIT file contains ChimeraX-derived code ({sym!r})")
    for f in LGPL_FILES:
        if f not in files:
            errors.append(f"{f}: expected LGPL file is not tracked")
    errors += check_boundary(files)
    if errors:
        sys.exit("licensing check FAILED:\n  " + "\n  ".join(errors))
    print(f"licensing check: {len(files)} tracked files covered; LGPL files: {', '.join(sorted(LGPL_FILES))} "
          f"(unchanged since review; {len(lgpl_function_names())} LGPL functions not redefined in MIT files)")


def expected_wheel(version):
    """The exact wheel contents, from the committed tree: every tracked bundle module, the
    rasteriser library, the legal files that build_hip.sh copies, and the dist-info files."""
    tracked = subprocess.run(["git", "ls-files"], capture_output=True, text=True, check=True).stdout.split()
    names = {"chimerax/rocm/" + f[len("src/"):] for f in tracked if re.fullmatch(r"src/[A-Za-z_]+\.py", f)}
    names.add("chimerax/rocm/lib/libchxhip.so")
    legal = ["LICENSE", "NOTICE", "ATTRIBUTION.md"] + [os.path.basename(f) for f in tracked
                                                       if re.fullmatch(r"LICENSES/[^/]+\.txt", f)]
    names |= {"chimerax/rocm/legal/" + f for f in legal}
    di = f"chimerax_rocm-{version}.dist-info/"
    names |= {di + f for f in ("licenses/LICENSE", "licenses/NOTICE", "METADATA", "WHEEL", "top_level.txt", "RECORD")}
    return names


def check_wheel(path, with_hiprt=False):
    version = re.search(r'__version__ = "([^"]+)"', open("src/__init__.py").read()).group(1)
    need = expected_wheel(version)
    if with_hiprt:
        need.add("chimerax/rocm/lib/libchxhiprt.so")
    names = set(zipfile.ZipFile(path).namelist())
    extra, missing = sorted(names - need), sorted(need - names)
    if extra or missing:
        sys.exit(f"wheel check FAILED: unexpected {extra}; missing {missing}")
    print(f"wheel check: {len(names)} entries, exactly the committed bundle modules, libraries and legal files")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--update-boundary-hashes":
        update_hashes()
    elif len(sys.argv) > 2 and sys.argv[1] == "--wheel":
        check_wheel(sys.argv[2], with_hiprt="--with-hiprt" in sys.argv[3:])
    else:
        check_tree()
