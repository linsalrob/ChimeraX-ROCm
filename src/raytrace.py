# SPDX-License-Identifier: MIT
"""Optional HIP RT (ray-traced) renderer: `rocm save ... method rt`.

Exact shadow rays for the key light and the multishadow directions instead of shadow maps.
Requires libchxhiprt.so (built by build_hip.sh --hiprt) and a HIP RT 3.2.0 source checkout
named by $HIPRT_PATH, because HIP RT compiles its kernels at run time with hiprtc.
"""
import ctypes as C
import os
import time

import numpy as np

from . import renderer as R
from . import scene

_lib = None
_first_render_done = False
# HIP RT is run from its cache directory (os.chdir, below), which affects every thread in the
# process: serialise all HIP RT calls in this process so they never interleave.
_chdir_lock = __import__("threading").Lock()


def unsupported_features(stats, meshes, params, supersample):
    """What the ray tracer does not reproduce, for this scene. The RT kernel implements ChimeraX's
    lighting, shadows, multishadow and depth cue for opaque, lit geometry, and near/far clipping;
    anything else would be rendered wrongly, so it is refused instead."""
    out = [f"{k} ({len(v)})" for k, v in stats["skipped"].items()]
    if params.num_clip_planes:
        out.append(f"clip planes ({params.num_clip_planes})")
    if params.silhouettes:
        out.append("silhouettes")
    if params.orthographic and supersample > 1 and abs(params.sample_spread - 1.0) > 1e-6:
        out.append("orthographic supersampling with ChimeraX's half-pixel spread (use orthoSampling full)")
    flagged = sum(1 for m in meshes if m.get("flags", 0))
    if flagged:
        out.append(f"drawings without lighting, shadows, depth cue or clipping ({flagged})")
    if any(m["cast_shadows"] == 2 for m in meshes):
        out.append("transparent shadow casting")
    for m in meshes:
        c = m.get("vertex_colors")
        if c is None:
            c = m.get("instance_colors")
        if c is not None and len(c) and int(np.asarray(c)[:, 3].min()) < 253:
            out.append("transparency")
            break
    return out


class _CacheLock:
    """Exclusive lock on the shared HIP RT kernel cache for a process's first render.

    HIP RT compiles its kernels on first use and writes them to the cache directory. When several
    processes start with a cold cache, one may read a file that another is still writing; in testing
    (8 processes, one GCD) one process aborted inside HIP RT with std::length_error, which no
    fallback can catch. Holding this lock during each process's first render makes the first process
    compile and write the cache while the others wait and then load it."""

    def __init__(self, cache_dir):
        self.path = os.path.join(cache_dir, ".chimerax-rocm-compile.lock")
        self.f = None

    def __enter__(self):
        import fcntl
        self.f = open(self.path, "a")
        fcntl.flock(self.f, fcntl.LOCK_EX)
        return self

    def __exit__(self, *exc):
        import fcntl
        fcntl.flock(self.f, fcntl.LOCK_UN)
        self.f.close()


class HrtTimings(C.Structure):
    _fields_ = [(n, C.c_float) for n in ("context_ms", "compile_ms", "build_ms", "trace_ms", "total_ms")] + \
               [("rays_per_sample", C.c_int32)]


def _load():
    global _lib
    if _lib is not None:
        return _lib
    from chimerax.core.errors import UserError
    libpath = os.environ.get("CHIMERAX_ROCM_HIPRT_LIBRARY",
                             os.path.join(os.path.dirname(os.path.abspath(__file__)), "lib", "libchxhiprt.so"))
    hiprt_path = os.environ.get("HIPRT_PATH")
    if not os.path.exists(libpath):
        raise UserError(f"method rt needs {libpath} (build with build_hip.sh --hiprt DIR)")
    if not hiprt_path or not os.path.exists(os.path.join(hiprt_path, "hiprt", "hiprt_device.h")):
        # Without it HIP RT looks for its kernel sources in ".." and crashes (upstream issues #7, #55).
        raise UserError("method rt needs HIPRT_PATH set to a HIP RT 3.2.0 source checkout")
    cache = os.environ.setdefault("CHIMERAX_ROCM_HIPRT_CACHE",
                                  os.path.expanduser("~/.cache/ChimeraX-ROCm/hiprt"))
    cache = os.environ["CHIMERAX_ROCM_HIPRT_CACHE"] = os.path.abspath(cache)     # we chdir there (below)
    os.makedirs(cache, exist_ok=True)
    # hipew inside HIP RT dlopens libamdhip64.so.7 / libhiprtc.so.7 by bare soname; preload them.
    rocm_lib = os.path.join(os.environ.get("CHIMERAX_ROCM_PATH", "/opt/rocm-7.0.1"), "lib")
    C.CDLL(os.path.join(rocm_lib, "libamdhip64.so.7"), mode=C.RTLD_GLOBAL)
    C.CDLL(os.path.join(rocm_lib, "libhiprtc.so.7"), mode=C.RTLD_GLOBAL)
    lib = C.CDLL(libpath)
    fp = np.ctypeslib.ndpointer
    lib.hrt_last_error.restype = C.c_char_p
    lib.hrt_render.argtypes = [fp(np.float32, flags="C"), fp(np.float32, flags="C"), fp(np.uint8, flags="C"),
                               fp(np.uint32, flags="C"), C.c_int, C.c_int, C.POINTER(R.ChxParams),
                               C.c_int, C.c_int, fp(np.float32, flags="C"), C.c_float, C.c_char_p,
                               fp(np.float32, flags="C"), C.POINTER(HrtTimings)]
    _lib = lib
    return lib


_warned = False


def render_image(session, width=None, height=None, supersample=3, transparent_background=False,
                 allow_unsupported=False, ortho_sampling=None):
    """allow_unsupported: omit content the GPU path cannot draw at all (labels, mesh style, ...),
    as `rocm save allowUnsupported true`. Features the ray tracer does not reproduce on drawn
    geometry (transparency, clip planes, silhouettes, per-drawing flags) are always refused."""
    from PIL import Image
    global _warned
    lib = _load()
    if not _warned:
        _warned = True
        session.logger.warning("ChimeraX-ROCm: 'method rt' (HIP RT) is experimental. Results are checked "
                               "against the rasteriser and refused if rays miss geometry; see README.")
    t0 = time.time()
    w, h = scene.image_size(session, width, height)
    meshes, sdrawings, stats = scene.extract_meshes(session)
    p = scene.view_params(session, w, h, supersample, transparent_background, ortho_sampling)
    skipped = stats["skipped"]
    if allow_unsupported:
        stats = dict(stats, skipped={})
    bad = unsupported_features(stats, meshes, p, supersample)
    stats["skipped"] = skipped
    if bad:
        raise scene.UnsupportedScene("method rt does not reproduce: " + "; ".join(bad))
    V, N, Cc, T = scene.flatten(meshes)
    sh, shinfo = scene.shadow_params(session, sdrawings)
    lp = session.main_view.lighting
    nms = int(sh.ms_count) if sh is not None else 0
    ms_dir = sh._keep[1] if nms else np.zeros(3, np.float32)
    eps = 1e-3 * shinfo.get("radius", 1.0)
    ss = max(supersample, 1)
    buf = np.zeros((h * ss, w * ss, 4), np.float32)
    tm = HrtTimings()
    t1 = time.time()
    def call():
        # HIP RT writes part of its kernel cache to ./cache before hiprtSetCacheDirPath takes effect
        # (seen with 3.2.0): run it from the cache directory so nothing lands in the user's directory.
        with _chdir_lock:
            cwd = os.getcwd()
            os.chdir(os.environ["CHIMERAX_ROCM_HIPRT_CACHE"])
            try:
                rc = _hrt_render()
                return rc, (lib.hrt_last_error().decode() if rc != 0 else "")   # error text of this call
            finally:
                os.chdir(cwd)

    def _hrt_render():
        return lib.hrt_render(V, N, Cc, np.ascontiguousarray(T, np.uint32), len(V), len(T), C.byref(p),
                              int(bool(lp.shadows)), nms, np.ascontiguousarray(ms_dir, np.float32), eps,
                              os.environ["HIPRT_PATH"].encode(), buf, C.byref(tm))
    global _first_render_done
    if _first_render_done or os.environ.get("CHIMERAX_ROCM_HIPRT_NO_LOCK") == "1":   # testing only
        rc, err = call()
    else:
        with _CacheLock(os.environ["CHIMERAX_ROCM_HIPRT_CACHE"]):
            rc, err = call()
        _first_render_done = rc == 0
    if rc != 0:
        raise RuntimeError(err)
    t2 = time.time()
    # Guard against a silently broken HIP RT kernel: when its kernel cache was being written by
    # another process, HIP RT has been seen to print "oroModuleLoadData failed", return success
    # and trace almost nothing. Compare the ray-traced coverage (samples not equal to the
    # background) with the rasteriser's coverage of the same scene; refuse if rays missed geometry,
    # or hit noticeably more than the rasteriser drew (geometry that should have been clipped).
    bg = np.array([p.background[i] for i in range(4)], np.float32)
    rt_cov = int(np.any(buf != bg, axis=2).sum())
    # Same sampling positions as the ray tracer (orthoSampling), or thin geometry covers different
    # samples and a correct image could be refused.
    _, rst = scene.render_image(session, w, h, supersample, transparent_background,
                                extracted=(meshes, sdrawings, dict(stats)), cache=True,
                                ortho_sampling=ortho_sampling)
    raster_cov = int(rst["gpu_ms"].get("covered_pixels", 0))
    stats["coverage_check"] = dict(rt=rt_cov, raster=raster_cov)
    if (raster_cov > 0 and rt_cov < 0.9 * raster_cov) or rt_cov > 1.1 * raster_cov + 0.001 * buf.shape[0] * buf.shape[1]:
        raise RuntimeError(f"HIP RT result failed the coverage check ({rt_cov} samples hit, rasteriser "
                           f"{raster_cov}); the HIP RT kernel may not have loaded correctly")
    rgba = np.clip(buf.reshape(h, ss, w, ss, 4).mean(axis=(1, 3)) * 255 + 0.5, 0, 255).astype(np.uint8)
    if stats.get("composite") or stats.get("overlays"):
        rgba = scene.composite_overlays(session, rgba, w, h, supersample, stats["composite"], transparent_background)
    img = Image.fromarray(rgba if transparent_background else np.ascontiguousarray(rgba[:, :, :3]))
    stats.update(extract_s=t1 - t0, render_s=t2 - t1, size=(w, h), supersample=supersample, shadows=shinfo,
                 gpu_ms={"total": tm.total_ms, "context": tm.context_ms, "compile": tm.compile_ms,
                         "bvh_build": tm.build_ms, "trace": tm.trace_ms, "rays_per_sample": tm.rays_per_sample})
    return img, stats
