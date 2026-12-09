# SPDX-License-Identifier: MIT
"""Runs one HIP RT render in a separate process (used by raytrace.py; not imported).

  python -I hiprt_worker.py LIBCHXHIPRT LIBHIPRT INPUT.npz OUTPUT.f32 RESULT.json

HIP RT (through Orochi) reads and writes part of its kernel cache in ./cache, a path that cannot be
configured. Running it here, with the cache directory as the working directory, keeps that out of
the user's directory without changing the working directory of ChimeraX itself, and a crash inside
HIP RT (seen with a cold cache shared between processes) ends this process rather than ChimeraX.

INPUT.npz holds the scene arrays, the ChxParams bytes and the scalar arguments; OUTPUT.f32 is the
float RGBA sample buffer, created by the caller and filled in place. The return code, error text and
timings are written to RESULT.json (not stdout, where HIP RT's own buffered output may follow).
"""
import ctypes as C
import json
import os
import struct
import sys

import numpy as np


def main(libpath, hiprt_lib, inp, outp, resp):
    rocm_lib = os.path.join(os.environ.get("CHIMERAX_ROCM_PATH", "/opt/rocm-7.0.1"), "lib")
    # hipew inside HIP RT dlopens libamdhip64.so.7 / libhiprtc.so.7 by bare soname; preload them.
    C.CDLL(os.path.join(rocm_lib, "libamdhip64.so.7"), mode=C.RTLD_GLOBAL)
    C.CDLL(os.path.join(rocm_lib, "libhiprtc.so.7"), mode=C.RTLD_GLOBAL)
    # libchxhiprt.so has no run path to HIP RT; load HIP RT's library first so the loader finds it
    # by its soname (raytrace.hiprt_library checked that it exists).
    C.CDLL(hiprt_lib, mode=C.RTLD_GLOBAL)
    lib = C.CDLL(libpath)
    fp = np.ctypeslib.ndpointer
    lib.hrt_last_error.restype = C.c_char_p
    lib.hrt_render.argtypes = [fp(np.float32, flags="C"), fp(np.float32, flags="C"), fp(np.uint8, flags="C"),
                               fp(np.uint32, flags="C"), C.c_int, C.c_int, C.c_void_p,
                               C.c_int, C.c_int, fp(np.float32, flags="C"), C.c_float, C.c_char_p,
                               fp(np.float32, flags="C"), C.c_void_p]
    a = np.load(inp)
    h, w = (int(x) for x in a["shape"])
    buf = np.memmap(outp, np.float32, "r+", shape=(h, w, 4))
    params = C.create_string_buffer(a["params"].tobytes(), a["params"].size)
    tm = C.create_string_buffer(24)
    V, N, Cc, T = a["V"], a["N"], a["C"], a["T"]
    rc = lib.hrt_render(V, N, Cc, T, len(V), len(T), C.addressof(params), int(a["key_shadow"]), int(a["nms"]),
                        a["ms_dir"], float(a["eps"]), os.environ["HIPRT_PATH"].encode(), buf, C.addressof(tm))
    err = lib.hrt_last_error().decode() if rc != 0 else ""
    buf.flush()
    t = struct.unpack("5fi", tm.raw)
    with open(resp + ".tmp", "w") as f:
        json.dump(dict(rc=rc, error=err, timings=dict(zip(
            ("context_ms", "compile_ms", "build_ms", "trace_ms", "total_ms", "rays_per_sample"), t))), f)
    os.replace(resp + ".tmp", resp)


if __name__ == "__main__":
    main(*sys.argv[1:6])
