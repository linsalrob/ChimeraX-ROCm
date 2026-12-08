# SPDX-License-Identifier: LGPL-2.1-only
# ChimeraX-ROCm. Copyright (c) 2026 Robert A. Edwards
#
# This file contains the parts of the Python scene reader adapted from UCSF ChimeraX
# (RBVI/ChimeraX ce6f2b3, src/bundles/graphics/src/):
#   opengl.py lines 1590-1616 (Shadow._shadow_transforms) and 1675-1737 (multishadow tiling) -> shadow_params
#   opengl.py lines 1624-1635 and view.py lines 609-631 (shadow-caster selection, bounds)
#                                                     -> casts_shadow, shadow_params
#   opengl.py lines 1051-1055 (depth-cue range) -> depth_cue_range
# Changes: 2026-12-08 adapted to produce transforms for the HIP renderer instead of OpenGL state.
# 2026-12-09 moved out of scene.py into this file so that scene.py is separately licensed (MIT).
# Provenance: docs/LICENSING_AUDIT.md.
#
# The ChimeraX portions are distributed under the GNU Lesser General Public License version 2.1
# (LICENSES/LGPL-2.1-only.txt) and are accompanied by the following notice, as the upstream files require:
#
#   === UCSF ChimeraX Copyright ===
#   Copyright 2022 Regents of the University of California. All rights reserved.
#   The ChimeraX application is provided pursuant to the ChimeraX license
#   agreement, which covers academic and commercial uses. For more details, see
#   <https://www.rbvi.ucsf.edu/chimerax/docs/licensing.html>
#
#   This particular file is part of the ChimeraX library. You can also
#   redistribute and/or modify it under the terms of the GNU Lesser General
#   Public License version 2.1 as published by the Free Software Foundation.
#   For more details, see
#   <https://www.gnu.org/licenses/old-licenses/lgpl-2.1.html>
#
#   THIS SOFTWARE IS PROVIDED "AS IS" WITHOUT WARRANTY OF ANY KIND, EITHER
#   EXPRESSED OR IMPLIED, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED WARRANTIES
#   OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE. ADDITIONAL LIABILITY
#   LIMITATIONS ARE DESCRIBED IN THE GNU LESSER GENERAL PUBLIC LICENSE
#   VERSION 2.1
#
#   This notice must be embedded in or attached to all copies, including partial
#   copies, of the software or any revisions or derivations thereof.
#   === UCSF ChimeraX Copyright ===

"""ChimeraX-compatible shadow-map transforms, shadow-caster selection and depth-cue range."""
import numpy as np

from . import renderer as R


def casts_shadow(d, material):
    """Whether drawing d goes into the shadow maps (same selection as View._compute_shadowmaps)."""
    any_opaque, any_transp = d._transparency()
    return bool(d.casts_shadows and (any_opaque or (material.transparent_cast_shadows and any_transp)))


def depth_cue_range(near, far, lighting):
    """Eye distances where depth cueing starts and ends (opengl.py Render._depth_cue_range)."""
    return near + (far - near) * lighting.depth_cue_start, near + (far - near) * lighting.depth_cue_end


def shadow_params(session, sdrawings):
    """Key-light shadow and multishadow map transforms, replicating graphics/opengl.py
    Shadow._shadow_transforms and Multishadow.use_multishadow_map."""
    v = session.main_view
    lp, cam = v.lighting, v.camera
    if (not lp.shadows and lp.multishadow == 0) or not sdrawings:
        return None, {}
    from math import ceil, sqrt
    from chimerax.geometry import bounds, normalize_vector, orthonormal_frame, translation, scale, sphere
    b = bounds.union_bounds(d.bounds() for d in sdrawings if not getattr(d, "skip_bounds", False))
    if b is None or b.radius() == 0:
        return None, {}
    center, radius = b.center(), b.radius()

    def stf(light_direction, tile=None):
        ld = normalize_vector(light_direction)
        lv = translation(center - radius * ld) * orthonormal_frame(-ld)
        lvinv = lv.inverse(is_orthonormal=True)
        t = translation((0.5, 0.5, 0)) * scale((0.5 / radius, 0.5 / radius, -0.5 / radius)) * lvinv
        if tile is not None:
            x, y, s, w = tile
            t = translation((x / w, y / w, 0)) * scale((s / w, s / w, 1)) * t
        return np.asarray(t.matrix, np.float32).ravel()

    sh = R.ChxShadow()
    info = dict(center=[float(c) for c in center], radius=float(radius))
    if lp.shadows:
        sh.key_enabled = 1
        sh.key_size = int(lp.shadow_map_size)
        sh.key_bias = float(lp.shadow_depth_bias)
        sh.key_stf[:] = stf(cam.position.transform_vector(lp.key_light_direction)).tolist()
        info["shadow"] = dict(size=sh.key_size, bias=sh.key_bias)
    n = int(lp.multishadow)
    if n > 0:
        size = int(lp.multishadow_map_size)
        per_row = int(ceil(sqrt(n)))
        s = size // per_row
        dirs = sphere.sphere_points(n)
        ms_stf = np.concatenate([stf(dirs[l], ((l % per_row) * s, (l // per_row) * s, s, size))
                                 for l in range(n)]).astype(np.float32)
        cinv = cam.position.inverse()
        ms_dir = np.array([cinv.transform_vector(normalize_vector(d)) for d in dirs], np.float32).ravel()
        sh._keep = (ms_stf, ms_dir)          # keep the arrays alive while the struct is used
        sh.ms_count, sh.ms_atlas, sh.ms_bias = n, size, float(lp.multishadow_depth_bias)
        sh.ms_stf = ms_stf.ctypes.data_as(R.C.POINTER(R.C.c_float))
        sh.ms_dir = ms_dir.ctypes.data_as(R.C.POINTER(R.C.c_float))
        info["multishadow"] = dict(count=n, atlas=size, tile=s, bias=sh.ms_bias)
    return sh, info
