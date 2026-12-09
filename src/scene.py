# SPDX-License-Identifier: MIT
# ChimeraX-ROCm. Copyright (c) 2026 Robert A. Edwards. Original code; see LICENSES/MIT.txt.

"""Read the ChimeraX scene (geometry, camera, lighting, shadows) without OpenGL and render it.

Everything here reads public state of the session's Drawing tree and View; the formulas that
must reproduce ChimeraX's shadow maps are in chimerax_shadows.py (LGPL-2.1-only); the lighting
model is in hip/chimerax_shading.h.
"""
import os
import time

import numpy as np

from . import renderer as R
from .chimerax_shadows import casts_shadow, depth_cue_range, shadow_params  # noqa: F401 (re-exported)
from ctypes import c_int as C_int

_renderer = None
_renderer_lock = __import__("threading").Lock()


def gpu_renderer():
    global _renderer
    with _renderer_lock:
        if _renderer is None:
            _renderer = R.Renderer()
        return _renderer


def update_scene(session):
    """Bring lazily computed geometry (ribbons, atoms, surfaces, level of detail) up to date
    without drawing, as the ChimeraX update loop would before a frame."""
    _watch_shape_changes(session)
    try:
        from chimerax.atomic import check_for_changes
    except ImportError:                   # no atomic bundle: nothing to update
        check_for_changes = None
    if check_for_changes is not None:
        try:
            check_for_changes(session)
        except Exception as e:
            # Geometry may be stale: never render it. Callers fall back to OpenGL or refuse.
            raise UnsupportedScene(f"updating structure graphics failed ({type(e).__name__}: {e})") from e
    session.main_view.check_for_drawing_change()


def _custom_draw(d):
    """True if the drawing's class renders itself (2D labels, arrows, colour keys, volume image
    and raycast styles, VR, webcam, ...): its geometry arrays do not describe what OpenGL draws."""
    from chimerax.graphics import Drawing
    return type(d).draw is not Drawing.draw


def _usable(d, skip):
    """Displayed solid triangle drawing that the HIP renderer reproduces exactly.
    Anything else that would be visible is reported through skip(reason, drawing)."""
    if not d.display or not d.parents_displayed:
        return False
    if _custom_draw(d):
        skip(f"custom-rendered drawing ({type(d).__name__})", d); return False
    verts, tris = d.vertices, d.triangles
    if verts is None or tris is None or len(verts) == 0 or len(tris) == 0:
        return False
    if d.display_style != d.Solid:
        skip("mesh/dot style", d); return False
    if d.texture is not None or d.multitexture is not None:
        skip("textured (labels, images)", d); return False
    if getattr(d, "colormap", None) is not None:
        skip("colormap texture", d); return False
    if getattr(d, "ambient_texture", None) is not None:
        skip("ambient texture", d); return False
    if d.highlighted:
        skip("selection highlight outline", d)          # geometry is rendered; outline would be missing
    return True


def audit_view(session):
    """Scene-level features the GPU path does not reproduce. Returns a list of reasons."""
    v = session.main_view
    reasons = []
    if v.camera.name not in ('mono', 'orthographic'):
        reasons.append(f"camera mode {v.camera.name}")
    if len(v.clip_planes.planes()) > 8:
        reasons.append("more than 8 clip planes")
    return reasons


def extract_meshes(session):
    """Per drawing: base geometry plus scene instance matrices and colours (expanded on the GPU).
    Returns (meshes, shadow_drawings, stats)."""
    v = session.main_view
    update_scene(session)
    meshes, sdrawings = [], []
    stats = dict(drawings=0, instances=0, triangles=0, skipped={})
    mat = v.material

    def skip(reason, d):
        stats["skipped"].setdefault(reason, []).append(str(d.name))

    for r in audit_view(session):
        stats["skipped"].setdefault(r, []).append("view")
    # On-top drawings (e.g. 3D labels, onTop true by default) and 2D overlays are drawn by ChimeraX
    # after the scene without depth testing, so they are rendered by ChimeraX's own OpenGL on a
    # transparent background and composited over the GPU image (composite_overlays).
    composite, cids = [], set()
    for d in v.drawing.all_drawings(displayed_only=True):
        if not d.display or not d.parents_displayed:
            continue
        if getattr(d, "on_top", False):
            if not any(id(a) in cids for a in d.drawing_lineage[:-1]):
                composite.append(d); cids.add(id(d))
            continue
        if any(id(a) in cids for a in d.drawing_lineage[:-1]):
            continue                                  # child of an on-top drawing: drawn with it
        if not _usable(d, skip):
            continue
        verts = d.vertices
        t = d.masked_triangles
        if t is None or len(t) == 0:
            continue
        sp = d.get_scene_positions(displayed_only=True)
        k = len(sp)
        if k == 0:
            continue
        nn = d.normals
        if nn is None:
            nn = _vertex_normals(np.asarray(verts, np.float32), t)
        if d.triangle_mask is None:
            # Nothing hidden: pass ChimeraX's arrays through without compaction
            # (np.unique over tens of millions of indices took 13 s on the 4v6x ribosome).
            used = slice(None)
            tt = np.asarray(t, np.int32)
        else:
            used = np.unique(t)
            remap = np.full(len(verts), -1, np.int64)
            remap[used] = np.arange(len(used))
            tt = remap[t].astype(np.int32)
        m = dict(vertices=np.asarray(verts, np.float32)[used], normals=np.asarray(nn, np.float32)[used],
                 triangles=tt, instances=sp.array().astype(np.float32),
                 # 2: transparent triangles cast too (material.transparent_cast_shadows, as ChimeraX's
                 # draw_depth(..., opaque_only=False)); 1: opaque triangles only; 0: none
                 cast_shadows=(2 if mat.transparent_cast_shadows else 1) if d.casts_shadows else 0,
                 flags=((0 if d.use_lighting else R.F_UNLIT) | (0 if d.accept_shadow else R.F_NOSHADOW)
                        | (0 if d.accept_multishadow else R.F_NOMS) | (0 if d.allow_depth_cue else R.F_NODC)
                        | (0 if d.allow_clipping else R.F_NOCLIP)),
                 drawing=d)
        if d.vertex_colors is not None:
            m["vertex_colors"] = np.asarray(d.vertex_colors, np.uint8)[used]
        else:
            ic = np.asarray(d.get_colors(displayed_only=True), np.uint8)
            # scene positions are parent-major products, so own instance colours repeat per parent copy
            m["instance_colors"] = np.tile(ic, (k // max(len(ic), 1), 1)) if len(ic) != k else ic
        meshes.append(m)
        if casts_shadow(d, mat):
            sdrawings.append(d)
        stats["drawings"] += 1
        stats["instances"] += k
        stats["triangles"] += k * len(t)
    overlays = any(o.display for o in v.overlays())
    stats["composite"] = composite
    stats["overlays"] = overlays
    if (composite or overlays) and v.render is None:
        if composite:
            stats["skipped"]["on-top drawings (labels) without OpenGL for compositing"] = [str(d.name) for d in composite]
        if overlays:
            stats["skipped"]["2D overlays without OpenGL for compositing"] = ["overlays"]
    return meshes, sdrawings, stats


def composite_overlays(session, rgba, w, h, supersample, composite, transparent_background):
    """Draw on-top drawings and 2D overlays with ChimeraX's own OpenGL on a transparent background
    and composite them over the GPU image (uint8, row 0 at top). ChimeraX clears to the background
    colour with alpha 0 and blends with (SRC_ALPHA, ONE_MINUS_SRC_ALPHA; ONE, ONE_MINUS_SRC_ALPHA),
    so with accumulated alpha A: rgb_gl = S + (1 - A) bg, and the composite S + (1 - A) gpu is
    rgb_gl + (1 - A)(gpu - bg). Exact per sample; at label edges under supersampling the average of
    products is approximated by the product of averages."""
    from chimerax.graphics import View
    v = session.main_view
    # camera must be given explicitly: with a drawings list and no camera, View.image_rgba frames
    # the camera on those drawings (camera_framing_drawings), which moves and scales the labels.
    gl = View.image_rgba(v, w, h, supersample=supersample if supersample > 1 else None,
                         transparent_background=True, camera=v.camera, drawings=list(composite))
    if gl is None:
        raise UnsupportedScene("OpenGL compositing of labels/overlays failed")
    gl = gl[::-1].astype(np.float32) / 255.0
    A = gl[:, :, 3:4]
    bg = np.array(list(v.background_color)[:3], np.float32)
    g = rgba.astype(np.float32) / 255.0
    out = np.empty_like(g)
    out[:, :, :3] = gl[:, :, :3] + (1.0 - A) * (g[:, :, :3] - bg)
    out[:, :, 3:4] = A + (1.0 - A) * g[:, :, 3:4]
    return np.clip(out * 255.0 + 0.5, 0, 255).astype(np.uint8)


def flatten(meshes):
    """Expand instances on the CPU into one triangle list (for export and the HIP RT path)."""
    V, N, Cc, T = [], [], [], []
    nvert = 0
    for m in meshes:
        M = m["instances"].reshape(-1, 3, 4)
        k, vv, nn = len(M), m["vertices"], m["normals"]
        wv = np.einsum('kij,nj->kni', M[:, :, :3], vv) + M[:, None, :, 3]
        # Normals use the placement's 3x3 part, not its inverse transpose, exactly as ChimeraX's
        # vertexShader.txt (instance_placement * vec4(normal, 0)), so non-uniformly scaled
        # placements are lit as ChimeraX lights them. Same in raster.h k_expand_verts.
        wn = np.einsum('kij,nj->kni', M[:, :, :3], nn)
        wn /= np.maximum(np.linalg.norm(wn, axis=2, keepdims=True), 1e-12)
        if "vertex_colors" in m:
            cols = np.broadcast_to(m["vertex_colors"][None], (k, len(vv), 4))
        else:
            cols = np.broadcast_to(m["instance_colors"][:, None, :], (k, len(vv), 4))
        V.append(wv.reshape(-1, 3)); N.append(wn.reshape(-1, 3)); Cc.append(cols.reshape(-1, 4))
        T.append((m["triangles"][None] + (np.arange(k) * len(vv))[:, None, None]).reshape(-1, 3) + nvert)
        nvert += k * len(vv)
    if not V:
        z3 = np.zeros((0, 3), np.float32)
        return z3, z3, np.zeros((0, 4), np.uint8), np.zeros((0, 3), np.int32)
    return (np.concatenate(V).astype(np.float32), np.concatenate(N).astype(np.float32),
            np.concatenate(Cc).astype(np.uint8), np.concatenate(T).astype(np.int32))


def _vertex_normals(v, t):
    n = np.zeros_like(v)
    fn = np.cross(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]])
    for i in range(3):
        np.add.at(n, t[:, i], fn)
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)


# Orthographic supersampling: 'chimerax' reproduces ChimeraX 1.13 exactly (subsamples span half a
# pixel, see docs/upstream/chimerax_ortho_supersample.md); 'full' spreads them over the whole pixel
# (better antialiasing, differs from ChimeraX's own images). Set by `rocm backend/save orthoSampling`.
DEFAULT_ORTHO_SAMPLING = 'chimerax'


def view_params(session, width, height, supersample, transparent_background=False, ortho_sampling=None):
    """Camera, lighting, material, silhouette and depth cue from the session's View."""
    v = session.main_view
    cam = v.camera
    p = R.default_params(width, height, supersample)
    p.camera[:] = np.asarray(cam.position.matrix, np.float32).ravel().tolist()
    if cam.name == 'orthographic':
        p.orthographic = 1
        p.ortho_width = float(cam.field_width)
        # ChimeraX camera.ortho() adds the supersample pixel shift to NDC x without the factor 2
        # that frustum() applies, so its orthographic subsamples span half a pixel.
        mode = ortho_sampling or DEFAULT_ORTHO_SAMPLING
        p.sample_spread = float(os.environ.get("CHIMERAX_ROCM_ORTHO_SPREAD", "0.5" if mode == 'chimerax' else "1.0"))
        # testing only: parallel view vector instead of ChimeraX's normalize(eye-space position)
        p.ortho_parallel_view = int(os.environ.get("CHIMERAX_ROCM_ORTHO_PARALLEL_VIEW", "0"))
    elif cam.name == 'mono':
        p.field_of_view = float(cam.field_of_view)
    else:
        raise UnsupportedScene(f"camera mode {cam.name!r} (only mono and orthographic are supported)")
    near, far = v.near_far_distances(cam, None)
    p.near_clip, p.far_clip = float(near), float(far)
    planes = v.clip_planes.planes()
    if len(planes) > 8:
        raise UnsupportedScene("more than 8 clip planes")
    p.num_clip_planes = len(planes)
    for i, cp in enumerate(planes):                 # kept where n.x + w >= 0 (vertexShader.txt)
        p.clip_planes[i][:] = [float(x) for x in cp.opengl_vec4()]
    bg = list(v.background_color)
    p.background[:] = bg[:3] + [0.0 if transparent_background else 1.0]
    lp, mp = v.lighting, v.material

    def light_dir(d):
        d = np.asarray(d, float)
        d = d / np.linalg.norm(d)
        if not lp.move_lights_with_camera:         # fixed in the scene: convert to camera coordinates
            d = cam.position.inverse().transform_vector(d)
        return d.tolist()
    p.key_dir[:] = light_dir(lp.key_light_direction)
    p.key_color[:] = list(lp.key_light_color)[:3]
    p.key_intensity = lp.key_light_intensity
    p.fill_dir[:] = light_dir(lp.fill_light_direction)
    p.fill_color[:] = list(lp.fill_light_color)[:3]
    p.fill_intensity = lp.fill_light_intensity
    p.ambient_color[:] = list(lp.ambient_light_color)[:3]
    p.ambient_intensity = lp.ambient_light_intensity
    p.diffuse_reflectivity = mp.diffuse_reflectivity
    p.specular_reflectivity = mp.specular_reflectivity
    p.specular_exponent = mp.specular_exponent
    p.ambient_reflectivity = mp.ambient_reflectivity
    p.depth_cue = 1 if lp.depth_cue else 0
    p.depth_cue_start, p.depth_cue_end = depth_cue_range(near, far, lp)
    p.depth_cue_color[:] = list(lp.depth_cue_color)[:3]
    s = v.silhouette
    p.silhouettes = 1 if s.enabled else 0
    p.silhouette_thickness = float(s.thickness)
    p.silhouette_color[:] = list(s.color)[:4]
    p.silhouette_depth_jump = float(s.depth_jump)
    return p


class UnsupportedScene(Exception):
    pass


def image_size(session, width, height):
    """Match ChimeraX: a missing dimension follows the window aspect ratio."""
    ww, wh = session.main_view.window_size
    if width is None and height is None:
        return ww, wh
    if width is None:
        return int(round(height * ww / wh)), height
    if height is None:
        return width, int(round(width * wh / ww))
    return width, height


_gpu_scene = None
_shape_generation = 0
# The cached path is a sequence of library calls on one shared GPUScene (upload when the geometry
# changed, then render): hold this lock across the whole sequence so that two threads cannot
# interleave and render each other's geometry. (Each library call also takes renderer._gpu_lock.)
_scene_lock = __import__("threading").Lock()
_watched_view = None


def _watch_shape_changes(session):
    """Count ChimeraX 'shape changed' triggers (fired by View.check_for_drawing_change whenever any
    drawing's geometry changed, including in-place edits reported via redraw_needed(shape_changed=True)).
    The count is part of the cache key, so geometry is never reused across a reported shape change."""
    global _watched_view
    v = session.main_view
    if _watched_view is v:
        return
    def bump(*args):
        global _shape_generation
        _shape_generation += 1
    v.triggers.add_handler('shape changed', bump)
    _watched_view = v


def _geometry_signature(meshes):
    """Cheap identity of the uploaded geometry: array identities plus checksums of the
    per-instance data and vertex colours (ChimeraX replaces geometry arrays when they change)."""
    import zlib
    sig = []
    for m in meshes:
        d = m["drawing"]
        vc = m.get("vertex_colors")
        ic = m.get("instance_colors")
        sig.append((id(d), id(d.vertices), id(d.triangles), id(d.normals), id(d.triangle_mask),
                    len(m["triangles"]), zlib.adler32(m["instances"].tobytes()),
                    zlib.adler32(vc.tobytes()) if vc is not None else 0,
                    zlib.adler32(ic.tobytes()) if ic is not None else 0,
                    m["flags"], m["cast_shadows"]))
    return (_shape_generation, tuple(sig))


def _hash64(*parts):
    import hashlib
    h = hashlib.blake2b(digest_size=8)
    for x in parts:
        h.update(x if isinstance(x, bytes) else repr(x).encode())
    return int.from_bytes(h.digest(), 'little') or 1


def render_image(session, width=None, height=None, supersample=3, transparent_background=False,
                 extracted=None, cache=True, ortho_sampling=None):
    """Render the current scene on the GPU. Returns (PIL image, stats).
    With cache, geometry stays on the GPU and shadow maps are reused while unchanged."""
    global _gpu_scene
    from PIL import Image
    t0 = time.time()
    w, h = image_size(session, width, height)
    meshes, sdrawings, stats = extracted if extracted is not None else extract_meshes(session)
    p = view_params(session, w, h, supersample, transparent_background, ortho_sampling)
    sh, shinfo = shadow_params(session, sdrawings)
    stats["shadows"] = shinfo
    t1 = time.time()
    if gpu_renderer().shading_model != "chimerax" and os.environ.get("CHIMERAX_ROCM_ALLOW_BASIC_SHADING") != "1":
        # An MIT-only library does not reproduce ChimeraX's lighting: never substitute it silently.
        raise UnsupportedScene(f"library {R.library_path()} uses {gpu_renderer().shading_model} shading "
                               "(set CHIMERAX_ROCM_ALLOW_BASIC_SHADING=1 to use it anyway)")
    if not cache:
        rgba, tm = gpu_renderer().render_meshes(meshes, p, sh)
        stats["geometry_cached"] = False
    else:
        with _scene_lock:
            if _gpu_scene is None:
                _gpu_scene = R.GPUScene(gpu_renderer())
            sig = _geometry_signature(meshes)
            reuse = sig == _gpu_scene.signature
            if not reuse:
                _gpu_scene.set_meshes(meshes, sig)
            if sh is not None:
                gid = hash(sig)
                clip = bytes(p.clip_planes) + bytes(C_int(p.num_clip_planes))
                if sh.key_enabled:
                    sh.key_cache_id = _hash64(gid, bytes(sh.key_stf), sh.key_size, sh.key_bias, clip)
                if sh.ms_count:
                    sh.ms_cache_id = _hash64(gid, sh._keep[0].tobytes(), sh.ms_atlas, sh.ms_bias, clip)
            rgba, tm = _gpu_scene.render(p, sh)
            if not reuse:
                tm["upload"] += _gpu_scene.last_upload_ms
                tm["expand"] = _gpu_scene.last_expand_ms
                tm["total"] += _gpu_scene.last_upload_ms + _gpu_scene.last_expand_ms
            stats["geometry_cached"] = reuse
    t2 = time.time()
    if stats.get("composite") or stats.get("overlays"):
        rgba = composite_overlays(session, rgba, w, h, supersample, stats["composite"], transparent_background)
        stats["composited"] = len(stats["composite"]) + (1 if stats["overlays"] else 0)
    t3 = time.time()
    stats["composite_s"] = t3 - t2
    img = Image.fromarray(rgba if transparent_background else np.ascontiguousarray(rgba[:, :, :3]),
                          'RGBA' if transparent_background else 'RGB')
    stats.update(extract_s=t1 - t0, render_s=t2 - t1, gpu_ms=tm, size=(w, h), supersample=supersample,
                 near_clipped_triangles=tm["near_clipped_triangles"], clip_planes=p.num_clip_planes)
    return img, stats


def image_rgba(session, width=None, height=None, supersample=None, transparent_background=False):
    """Drop-in for View.image_rgba: uint8 (h, w, 4) array with row 0 at the BOTTOM (OpenGL order)."""
    img, st = render_image(session, width, height, supersample or 1, transparent_background=True)
    a = np.asarray(img)[::-1].copy()
    if not transparent_background:
        a[:, :, 3] = 255
    session._rocm_last_stats = st
    return a
