# SPDX-License-Identifier: MIT
"""Minimal reproducer (ChimeraX only, no rendering): how far does a 1-pixel supersampling shift move
a projected point, in pixels, for perspective vs orthographic cameras?

    chimerax --nogui --exit --script ortho_pixel_shift.py

Expected for both cameras: 1.0 pixel. ChimeraX 1.13 gives 1.0 for 'mono' and 0.5 for 'orthographic'.
"""
import numpy as np
from chimerax.graphics.camera import MonoCamera, OrthographicCamera

W, H = 400, 300
for cam in (MonoCamera(), OrthographicCamera(field_width=10)):
    def ndc_x(shift):
        cam.set_fixed_pixel_shift(shift)
        pm = np.array(cam.projection_matrix((1.0, 100.0), None, (W, H)), float).T   # GL column-major -> row-major
        clip = pm @ np.array([0.3, 0.2, -10.0, 1.0])
        return clip[0] / clip[3]
    moved = (ndc_x((1.0, 0.0)) - ndc_x((0.0, 0.0))) * W / 2      # NDC spans 2 units across W pixels
    print(f"{cam.name:13s} 1-pixel shift moves the image by {moved:+.3f} pixels")
