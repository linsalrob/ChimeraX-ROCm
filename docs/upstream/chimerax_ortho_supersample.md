# DRAFT report for UCSF ChimeraX (not filed; for Rob to raise with RBVI)

**Title:** Orthographic camera: supersampling jitter covers only half a pixel (`ortho()` lacks the factor 2 used by `frustum()`)

**Version:** ChimeraX 1.13rc202611192222; source RBVI/ChimeraX `ce6f2b3` (2026-12-07), `src/bundles/graphics/src/camera.py`.

**Summary.** `View.image_rgba(..., supersample=n)` renders n² images with pixel shifts `s0 + i/n`
(`s0 = -0.5 + 0.5/n`) and averages them. For perspective cameras `frustum()` turns a pixel shift
`xshift = px/ww` into an NDC offset of `2*xshift`, which is one pixel. `ortho()` adds `xshift` to NDC
x directly, which is half a pixel. Orthographic supersampled images therefore sample only the
central half of each pixel, giving weaker antialiasing than perspective images at the same setting.

**Minimal reproducer** (`ortho_pixel_shift.py`, no rendering needed):

```text
$ chimerax --nogui --exit --script ortho_pixel_shift.py
mono          1-pixel shift moves the image by +1.000 pixels
orthographic  1-pixel shift moves the image by +0.500 pixels
```

**Code.** `camera.py`:
- `frustum()` (line 613): `a = (right + left) / (right - left) - 2 * xshift`
- `ortho()` (line 633): `(- b * a + xshift, - d * c + yshift, - f * e, 1)`

**Suggested fix:** use `2 * xshift` and `2 * yshift` in `ortho()`, matching `frustum()` (also
check stereo uses of `view_pixel_shift`). This changes orthographic supersampled images slightly;
in our tests the outlines become lighter and smoother.

**Observed impact:** in synthetic scenes with silhouettes, images made with the half-pixel spread
and with a full-pixel spread differ by 35–46 dB PSNR. That is visible as darker, sharper silhouette
lines in ChimeraX's orthographic output.
