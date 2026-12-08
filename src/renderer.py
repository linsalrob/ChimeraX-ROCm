# SPDX-License-Identifier: MIT
"""ctypes wrapper for libchxhip.so, the compute-only HIP triangle renderer.

Usable from plain Python (numpy) and from inside ChimeraX. No OpenGL.
The library is looked up in $CHIMERAX_ROCM_LIBRARY, then in this package's lib/ directory.
"""
import ctypes as C
import os
import numpy as np

_here = os.path.dirname(os.path.abspath(__file__))


def library_path():
    p = os.environ.get("CHIMERAX_ROCM_LIBRARY")
    return p if p else os.path.join(_here, "lib", "libchxhip.so")


class ChxParams(C.Structure):
    _fields_ = [
        ("width", C.c_int32), ("height", C.c_int32), ("supersample", C.c_int32),
        ("orthographic", C.c_int32),
        ("camera", C.c_float * 12), ("field_of_view", C.c_float), ("ortho_width", C.c_float),
        ("background", C.c_float * 4),
        ("key_dir", C.c_float * 3), ("key_color", C.c_float * 3), ("key_intensity", C.c_float),
        ("fill_dir", C.c_float * 3), ("fill_color", C.c_float * 3), ("fill_intensity", C.c_float),
        ("ambient_color", C.c_float * 3), ("ambient_intensity", C.c_float),
        ("diffuse_reflectivity", C.c_float), ("specular_reflectivity", C.c_float),
        ("specular_exponent", C.c_float), ("ambient_reflectivity", C.c_float),
        ("depth_cue", C.c_int32), ("depth_cue_start", C.c_float), ("depth_cue_end", C.c_float),
        ("depth_cue_color", C.c_float * 3),
        ("silhouettes", C.c_int32), ("silhouette_thickness", C.c_float),
        ("silhouette_color", C.c_float * 4), ("silhouette_depth_jump", C.c_float),
        ("near_clip", C.c_float), ("far_clip", C.c_float),
        ("num_clip_planes", C.c_int32), ("clip_planes", (C.c_float * 4) * 8),
        ("sample_spread", C.c_float), ("ortho_parallel_view", C.c_int32),
    ]


class ChxTimings(C.Structure):
    _fields_ = [(n, C.c_float) for n in
                ("upload", "transform", "clear", "raster", "shade", "silhouette", "resolve",
                 "download", "total", "expand", "shadow", "depth_min", "depth_max")] + \
        [("covered_pixels", C.c_int32), ("near_clipped_triangles", C.c_int32), ("shadow_maps_reused", C.c_int32)]

    def as_dict(self):
        return {n: getattr(self, n) for n, _ in self._fields_}


class ChxShadow(C.Structure):
    _fields_ = [("key_enabled", C.c_int32), ("key_size", C.c_int32), ("key_bias", C.c_float),
                ("key_stf", C.c_float * 12),
                ("ms_count", C.c_int32), ("ms_atlas", C.c_int32), ("ms_bias", C.c_float),
                ("ms_stf", C.POINTER(C.c_float)), ("ms_dir", C.POINTER(C.c_float)),
                ("key_cache_id", C.c_uint64), ("ms_cache_id", C.c_uint64)]


class ChxMesh(C.Structure):
    _fields_ = [("vertices", C.c_void_p), ("normals", C.c_void_p), ("vertex_colors", C.c_void_p),
                ("triangles", C.c_void_p), ("nv", C.c_int32), ("nt", C.c_int32),
                ("ninst", C.c_int32), ("instances", C.c_void_p), ("instance_colors", C.c_void_p),
                ("cast_shadows", C.c_int32), ("flags", C.c_int32)]


# per-drawing flags (ChxMesh.flags), matching chxhip.hip
F_UNLIT, F_NOSHADOW, F_NOMS, F_NODC, F_NOCLIP = 4, 8, 16, 32, 64


def default_params(width, height, supersample=1):
    """ChimeraX default lighting/material (graphics/opengl.py Lighting, Material)."""
    p = ChxParams()
    p.width, p.height, p.supersample = width, height, supersample
    p.orthographic = 0
    p.camera[:] = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0]
    p.field_of_view = 30.0
    p.ortho_width = 1.0
    p.background[:] = [0, 0, 0, 1]
    p.key_dir[:] = (np.array([.577, -.577, -.577]) / np.linalg.norm([.577, -.577, -.577])).tolist()
    p.key_color[:] = [1, 1, 1]; p.key_intensity = 1.0
    p.fill_dir[:] = (np.array([-.2, -.2, -.959]) / np.linalg.norm([-.2, -.2, -.959])).tolist()
    p.fill_color[:] = [1, 1, 1]; p.fill_intensity = 0.5
    p.ambient_color[:] = [1, 1, 1]; p.ambient_intensity = 0.4
    p.diffuse_reflectivity, p.specular_reflectivity = 0.8, 0.3
    p.specular_exponent, p.ambient_reflectivity = 30.0, 0.8
    p.depth_cue = 0; p.depth_cue_start = 0; p.depth_cue_end = 1; p.depth_cue_color[:] = [0, 0, 0]
    p.silhouettes = 0; p.silhouette_thickness = 1.0; p.silhouette_color[:] = [0, 0, 0, 1]
    p.silhouette_depth_jump = 0.03
    p.near_clip, p.far_clip = 0.01, 1000.0
    return p


import threading
_gpu_lock = threading.Lock()      # the library keeps constant memory and an error string in globals


def _validate(what, v, t, n=None, c=None):
    """Host-side checks before anything reaches the GPU. An out-of-range index would make a kernel
    read out of bounds, which aborts the process (no chance to fall back). Applied to every entry
    point; the library repeats the index check (chx_scene_set_meshes)."""
    if len(t) and (int(t.min()) < 0 or int(t.max()) >= len(v)):
        raise ValueError("%s has triangle indices outside 0..%d" % (what, len(v) - 1))
    if (n is not None and len(n) != len(v)) or (c is not None and len(c) != len(v)):
        raise ValueError("%s: vertices, normals and vertex colours differ in length" % what)


class Renderer:
    def __init__(self, libpath=None):
        self.lib = C.CDLL(libpath or library_path())
        L = self.lib
        L.chx_last_error.restype = C.c_char_p
        L.chx_device_info.argtypes = [C.c_char_p, C.c_int]
        fp = np.ctypeslib.ndpointer
        L.chx_render.argtypes = [fp(np.float32, flags="C"), fp(np.float32, flags="C"),
                                 fp(np.uint8, flags="C"), fp(np.int32, flags="C"),
                                 C.c_int, C.c_int, C.POINTER(ChxParams), fp(np.uint8, flags="C"),
                                 C.POINTER(ChxTimings)]
        L.chx_render_meshes.argtypes = [C.POINTER(ChxMesh), C.c_int, C.POINTER(ChxParams),
                                        C.POINTER(ChxShadow), fp(np.uint8, flags="C"), C.POINTER(ChxTimings)]
        L.chx_scene_create.restype = C.c_void_p
        L.chx_scene_destroy.argtypes = [C.c_void_p]
        L.chx_scene_set_meshes.argtypes = [C.c_void_p, C.POINTER(ChxMesh), C.c_int,
                                           C.POINTER(C.c_float), C.POINTER(C.c_float)]
        L.chx_scene_render.argtypes = [C.c_void_p, C.POINTER(ChxParams), C.POINTER(ChxShadow),
                                       fp(np.uint8, flags="C"), C.POINTER(ChxTimings)]
        L.chx_visibility.argtypes = [fp(np.float32, flags="C"), fp(np.int32, flags="C"),
                                     C.c_int, C.c_int, C.POINTER(ChxParams), fp(np.int32, flags="C")]
        # "chimerax" (default build) or "basic ..." (MIT-only build, build_hip.sh --mit-only)
        try:
            L.chx_shading_model.restype = C.c_char_p
            self.shading_model = L.chx_shading_model().decode()
        except AttributeError:
            self.shading_model = "chimerax"         # libraries before 0.3.0

    def _call(self, fn, *args):
        """Every library call holds _gpu_lock: the library keeps render parameters, clip planes and
        the last error in process-wide state, and ctypes releases the GIL during the call. The error
        text is read under the same lock so it belongs to this call."""
        with _gpu_lock:
            if fn(*args) != 0:
                raise RuntimeError(self.lib.chx_last_error().decode())

    def device_info(self):
        buf = C.create_string_buffer(512)
        self._call(self.lib.chx_device_info, buf, 512)
        return buf.value.decode()

    def render(self, vertices, normals, colors, triangles, params):
        v = np.ascontiguousarray(vertices, np.float32).reshape(-1, 3)
        n = np.ascontiguousarray(normals, np.float32).reshape(-1, 3)
        c = np.ascontiguousarray(colors, np.uint8).reshape(-1, 4)
        t = np.ascontiguousarray(triangles, np.int32).reshape(-1, 3)
        _validate("render", v, t, n, c)
        out = np.zeros((params.height, params.width, 4), np.uint8)
        tm = ChxTimings()
        self._call(self.lib.chx_render, v, n, c, t, len(v), len(t), C.byref(params), out, C.byref(tm))
        return out, tm.as_dict()     # out row 0 = top of image

    @staticmethod
    def _mesh_array(meshes):
        keep = []
        arr = (ChxMesh * max(len(meshes), 1))()
        for i, m in enumerate(meshes):
            v = np.ascontiguousarray(m["vertices"], np.float32)
            n = np.ascontiguousarray(m["normals"], np.float32)
            t = np.ascontiguousarray(m["triangles"], np.int32)
            inst = np.ascontiguousarray(m["instances"], np.float32).reshape(-1, 12)
            vc = m.get("vertex_colors"); ic = m.get("instance_colors")
            vc = None if vc is None else np.ascontiguousarray(vc, np.uint8)
            ic = None if ic is None else np.ascontiguousarray(ic, np.uint8)
            if vc is None and (ic is None or len(ic) != len(inst)):
                raise ValueError("mesh %d needs vertex_colors or one instance colour per instance" % i)
            _validate("mesh %d" % i, v.reshape(-1, 3), t.reshape(-1, 3), n.reshape(-1, 3),
                      None if vc is None else vc.reshape(-1, 4))
            keep += [v, n, t, inst, vc, ic]
            arr[i] = ChxMesh(v.ctypes.data, n.ctypes.data, None if vc is None else vc.ctypes.data,
                             t.ctypes.data, len(v), len(t), len(inst), inst.ctypes.data,
                             None if ic is None else ic.ctypes.data, int(m.get("cast_shadows", True)),
                             int(m.get("flags", 0)))
        return arr, keep

    def render_meshes(self, meshes, params, shadow=None):
        """One-shot render. meshes: list of dicts with vertices (n,3) f4, normals (n,3) f4,
        triangles (m,3) i4, instances (k,3,4) f4, and vertex_colors (n,4) u1 or instance_colors
        (k,4) u1; optional cast_shadows (bool) and flags (F_* bits). shadow: ChxShadow or None."""
        arr, keep = self._mesh_array(meshes)
        out = np.zeros((params.height, params.width, 4), np.uint8)
        tm = ChxTimings()
        sp = C.byref(shadow) if shadow is not None else None
        self._call(self.lib.chx_render_meshes, arr, len(meshes), C.byref(params), sp, out, C.byref(tm))
        return out, tm.as_dict()

    def visibility(self, vertices, triangles, params):
        v = np.ascontiguousarray(vertices, np.float32).reshape(-1, 3)
        t = np.ascontiguousarray(triangles, np.int32).reshape(-1, 3)
        _validate("visibility", v, t)
        out = np.zeros((params.height, params.width), np.int32)
        self._call(self.lib.chx_visibility, v, t, len(v), len(t), C.byref(params), out)
        return out


def camera_looking_at(eye, target, up=(0, 1, 0)):
    """3x4 camera->scene matrix, camera looks down its -z."""
    eye, target, up = (np.asarray(a, float) for a in (eye, target, up))
    z = eye - target; z /= np.linalg.norm(z)
    x = np.cross(up, z); x /= np.linalg.norm(x)
    y = np.cross(z, x)
    m = np.zeros((3, 4)); m[:, 0], m[:, 1], m[:, 2], m[:, 3] = x, y, z, eye
    return m


class GPUScene:
    """Geometry kept on the GPU between renders (movies, repeated saves of an unchanged scene).
    Shadow maps are reused when ChxShadow.key_cache_id / ms_cache_id match the previous render."""

    def __init__(self, renderer):
        self.r = renderer
        self.handle = renderer.lib.chx_scene_create()
        self.signature = None
        self.last_upload_ms = self.last_expand_ms = 0.0

    def set_meshes(self, meshes, signature=None):
        arr, keep = Renderer._mesh_array(meshes)
        up, ex = C.c_float(), C.c_float()
        try:
            self.r._call(self.r.lib.chx_scene_set_meshes, self.handle, arr, len(meshes), C.byref(up), C.byref(ex))
        except RuntimeError:
            self.signature = None
            raise
        self.signature = signature
        self.last_upload_ms, self.last_expand_ms = up.value, ex.value

    def render(self, params, shadow=None):
        out = np.zeros((params.height, params.width, 4), np.uint8)
        tm = ChxTimings()
        sp = C.byref(shadow) if shadow is not None else None
        self.r._call(self.r.lib.chx_scene_render, self.handle, C.byref(params), sp, out, C.byref(tm))
        return out, tm.as_dict()

    def __del__(self):
        try:
            with _gpu_lock:
                self.r.lib.chx_scene_destroy(self.handle)
        except Exception:
            pass
