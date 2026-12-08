# Architecture

## Why a compute renderer

The MI250X (CDNA2) has no graphics queue. Mesa's radeonsi therefore refuses OpenGL contexts on it
("can't create a graphics context on a compute chip"), and no OpenGL, EGL or Vulkan rendering is
possible. ChimeraX's offscreen fallback is llvmpipe on the CPU. That is slow for shadows and
ambient occlusion, and it does not speed up with more cores. ChimeraX-ROCm renders the same scene
with HIP compute kernels.

## Data flow

```text
ChimeraX session (CPU)                                    libchxhip.so (HIP, in-process via ctypes)
  update_scene(): atomic.check_for_changes,
                  View.check_for_drawing_change            chx_scene_set_meshes  (only if geometry changed)
  extract_meshes(): per displayed solid drawing     ──►     expand instances, per-triangle flags
     vertices, normals, masked_triangles,
     vertex or instance colours, scene placements,         chx_scene_render
     flags (lighting/shadow/depth-cue/clipping)              shadow maps (reused while unchanged)
  audit: overlays, labels, textures, mesh/dot,                transform → raster opaque → raster
         highlight, custom-draw classes, cameras  ──►         nearest transparent → shade → silhouettes
  view_params(): camera, near/far, clip planes,               → blend → silhouettes → resolve
         lighting, material, silhouette, depth cue
  shadow_params(): ChimeraX's shadow transforms ──►
  PIL encode / movie frame  ◄────────────────────────────  RGBA
```

## Matching ChimeraX exactly

| Feature | ChimeraX source | Reimplementation |
| --- | --- | --- |
| Lighting | `fragmentShader.txt` (Phong key specular, key + fill diffuse, ambient) | `k_shade` |
| Two-sided lighting | `N1 = N * (gl_FrontFacing ? 1 : -1)` | triangle winding in camera space |
| Shadows | `opengl.py` `Shadow`: 2048² orthographic depth map, bias 0.005, `sampler2DShadow` linear PCF, border lit | `k_shadow_raster`, `shadow_lookup` |
| Ambient occlusion | `Multishadow`: `sphere_points(64)`, 128² tiles of a 1024² atlas, bias 0.01, `ms /= 0.25 n`, ambient only | same tiles, same transforms (built with ChimeraX's `orthonormal_frame`) |
| Transparency | `draw_transparent`: single layer, depth pre-pass, `LEQUAL`, `SRC_ALPHA` blend; view-angle alpha | second visibility buffer limited by the opaque one |
| Silhouettes | silhouette pass on GL window depth with near/far correction; drawn before and after the transparent layer | `k_silhouette` on each supersample lattice |
| Supersampling | `image_rgba` jitters `s0 + i/n` and averages n² images; orthographic jitter spans half a pixel | sample positions `spos()` |
| Clip planes | `gl_ClipDistance = dot(scene_pos, plane)` per vertex, also during shadow passes | per-fragment test in raster and shadow raster |
| Near plane | GL clipping | Sutherland–Hodgman clip into ≤ 2 sub-triangles that keep the triangle id |

## Never silently wrong

`scene.extract_meshes` records everything visible that the GPU path does not reproduce:

- 2D overlays;
- drawings whose class overrides `draw()` (labels, arrows, colour keys, volume image and raycast styles, VR, webcam);
- textures, colormaps and ambient textures;
- mesh and dot styles;
- `on_top` drawings;
- highlight outlines;
- unsupported cameras;
- more than 8 clip planes.

When any of these is present, `rocm save` refuses, and `rocm backend` falls back to ChimeraX's own
OpenGL and logs the reason. The same applies when there is no usable GPU.

## Caching (movies)

Geometry stays on the GPU while its signature is unchanged. The signature covers the array
identities plus checksums of the instance matrices and colours. Shadow maps are reused when a
64-bit key over the geometry signature, the shadow transforms and the clip planes is unchanged. The
multishadow directions are fixed in the scene, so camera-only animation reuses the atlas. The key
light moves with the camera, so the key shadow map is rebuilt each frame.
