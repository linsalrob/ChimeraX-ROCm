# SPDX-License-Identifier: MIT
"""Optional HIP RT (ray-traced) renderer: `rocm save ... method rt`.

Exact shadow rays for the key light and the multishadow directions instead of shadow maps.
Requires libchxhiprt.so (built by build_hip.sh --hiprt) and a HIP RT 3.2.0 source checkout
named by $HIPRT_PATH, because HIP RT compiles its kernels at run time with hiprtc.
"""
import glob
import json
import os
import subprocess
import sys
import tempfile
import time

import numpy as np

from . import renderer as R
from . import scene

_config = None
_first_render_done = False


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


def _load():
    """Check the HIP RT set-up and return (libchxhiprt.so, HIP RT's libhiprt*.so, cache directory).
    The libraries are loaded only in the worker process (hiprt_worker.py)."""
    global _config
    if _config is not None:
        return _config
    from chimerax.core.errors import UserError
    libpath = os.environ.get("CHIMERAX_ROCM_HIPRT_LIBRARY",
                             os.path.join(os.path.dirname(os.path.abspath(__file__)), "lib", "libchxhiprt.so"))
    hiprt_path = os.environ.get("HIPRT_PATH")
    if not os.path.exists(libpath):
        raise UserError(f"method rt needs {libpath} (build with build_hip.sh --hiprt DIR)")
    if not hiprt_path or not os.path.exists(os.path.join(hiprt_path, "hiprt", "hiprt_device.h")):
        # Without it HIP RT looks for its kernel sources in ".." and crashes (upstream issues #7, #55).
        raise UserError("method rt needs HIPRT_PATH set to a HIP RT 3.2.0 source checkout")
    hiprt_lib = hiprt_library(hiprt_path)
    if hiprt_lib is None:
        raise UserError(f"method rt needs HIP RT built in HIPRT_PATH ({hiprt_path}/dist/bin/Release/libhiprt*.so; "
                        "build_hip.sh --hiprt builds it)")
    cache = os.environ.setdefault("CHIMERAX_ROCM_HIPRT_CACHE",
                                  os.path.expanduser("~/.cache/ChimeraX-ROCm/hiprt"))
    cache = os.environ["CHIMERAX_ROCM_HIPRT_CACHE"] = os.path.abspath(cache)   # the worker runs there
    os.makedirs(cache, exist_ok=True)
    _config = (os.path.abspath(libpath), hiprt_lib, cache)
    return _config


def hiprt_library(hiprt_path):
    """HIP RT's shared library in a built HIP RT tree, or None."""
    found = sorted(glob.glob(os.path.join(hiprt_path, "dist", "bin", "Release", "libhiprt*.so")))
    return found[-1] if found else None


def _python():
    """A Python interpreter with numpy: ChimeraX's own (sys.executable may be the ChimeraX launcher)."""
    exe = sys.executable
    if os.path.basename(exe).startswith("python"):
        return exe
    # e.g. /usr/bin/chimerax -> /usr/lib/ucsf-chimerax/bin/ChimeraX, next to bin/python3.14
    found = sorted(glob.glob(os.path.join(os.path.dirname(os.path.realpath(exe)), "python3*")))
    if not found:
        raise RuntimeError(f"no Python interpreter next to {exe} to run HIP RT in")
    return found[0]


def _exchange_dir(need):
    """Where to put the worker's input and output files: /dev/shm (memory) when it has room for
    them with a margin, otherwise ordinary temporary storage. A $TMPDIR set by the user is always
    respected. Returns None for tempfile's default."""
    if os.environ.get("TMPDIR"):
        return None
    try:
        st = os.statvfs("/dev/shm")
        if os.access("/dev/shm", os.W_OK) and st.f_bavail * st.f_frsize > 1.5 * need + (64 << 20):
            return "/dev/shm"
    except OSError:
        pass
    return None


def _run_hrt(libpath, hiprt_lib, cache, arrays, params, shape):
    """Render in a worker process whose working directory is the HIP RT cache directory (HIP RT
    writes part of its cache to ./cache). Returns (rc, error text, float RGBA samples, timings)."""
    need = int(np.prod(shape)) * 4 + sum(np.asarray(v).nbytes for v in arrays.values()) + len(bytes(params))
    with tempfile.TemporaryDirectory(prefix="chimerax-rocm-rt-", dir=_exchange_dir(need)) as d:
        inp, outp, resp = (os.path.join(d, f) for f in ("in.npz", "out.f32", "result.json"))
        np.savez(inp, params=np.frombuffer(bytes(params), np.uint8), shape=np.array(shape[:2]), **arrays)
        buf = np.memmap(outp, np.float32, "w+", shape=shape)
        del buf
        timeout = float(os.environ.get("CHIMERAX_ROCM_HIPRT_TIMEOUT", "900"))
        worker = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hiprt_worker.py")
        try:
            pr = subprocess.run([_python(), "-I", worker, libpath, hiprt_lib, inp, outp, resp], cwd=cache, timeout=timeout,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
        except subprocess.TimeoutExpired:
            return -1, f"HIP RT worker timed out after {timeout:.0f} s", None, {}
        try:
            with open(resp) as f:
                res = json.load(f)
        except (OSError, ValueError):
            tail = " | ".join(pr.stdout.strip().splitlines()[-5:])
            return -1, f"HIP RT worker failed (exit status {pr.returncode}): {tail}", None, {}
        out = np.array(np.memmap(outp, np.float32, "r", shape=shape)) if res["rc"] == 0 else None
        return res["rc"], res["error"], out, res["timings"]


_warned = False


def render_image(session, width=None, height=None, supersample=3, transparent_background=False,
                 allow_unsupported=False, ortho_sampling=None):
    """allow_unsupported: omit content the GPU path cannot draw at all (labels, mesh style, ...),
    as `rocm save allowUnsupported true`. Features the ray tracer does not reproduce on drawn
    geometry (transparency, clip planes, silhouettes, per-drawing flags) are always refused."""
    from PIL import Image
    global _warned
    _load()                              # UserError now if HIP RT is not set up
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
    R._check_size(p)
    libpath, hiprt_lib, cache = _load()
    arrays = dict(V=np.ascontiguousarray(V, np.float32), N=np.ascontiguousarray(N, np.float32),
                  C=np.ascontiguousarray(Cc, np.uint8), T=np.ascontiguousarray(T, np.uint32),
                  ms_dir=np.ascontiguousarray(ms_dir, np.float32).reshape(-1),
                  key_shadow=np.array(int(bool(lp.shadows))), nms=np.array(nms), eps=np.array(eps, np.float32))
    shape = (h * ss, w * ss, 4)
    t1 = time.time()
    global _first_render_done
    first = not _first_render_done and os.environ.get("CHIMERAX_ROCM_HIPRT_NO_LOCK") != "1"   # testing only
    if first:
        with _CacheLock(cache):
            rc, err, buf, tm = _run_hrt(libpath, hiprt_lib, cache, arrays, p, shape)
    else:
        rc, err, buf, tm = _run_hrt(libpath, hiprt_lib, cache, arrays, p, shape)
    if rc != 0:
        _first_render_done = False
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
        _first_render_done = False      # keep holding the cache lock until a render passes this check
        raise RuntimeError(f"HIP RT result failed the coverage check ({rt_cov} samples hit, rasteriser "
                           f"{raster_cov}); the HIP RT kernel may not have loaded correctly")
    if first:
        _first_render_done = True
    rgba = np.clip(buf.reshape(h, ss, w, ss, 4).mean(axis=(1, 3)) * 255 + 0.5, 0, 255).astype(np.uint8)
    if stats.get("composite") or stats.get("overlays"):
        rgba = scene.composite_overlays(session, rgba, w, h, supersample, stats["composite"], transparent_background)
    img = Image.fromarray(rgba if transparent_background else np.ascontiguousarray(rgba[:, :, :3]))
    stats.update(extract_s=t1 - t0, render_s=t2 - t1, size=(w, h), supersample=supersample, shadows=shinfo,
                 gpu_ms={"total": tm["total_ms"], "context": tm["context_ms"], "compile": tm["compile_ms"],
                         "bvh_build": tm["build_ms"], "trace": tm["trace_ms"],
                         "rays_per_sample": tm["rays_per_sample"]})
    return img, stats
