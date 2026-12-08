# DRAFT proposal for UCSF ChimeraX: a renderer/provider interface for images

**Motivation.** HPC GPUs such as the AMD MI250X (CDNA) have no graphics queue, so ChimeraX can
only render with llvmpipe on such nodes. ChimeraX-ROCm renders the scene with HIP compute kernels
and reproduces ChimeraX's images (45–60 dB PSNR). It currently has to monkey-patch two internals:

1. `chimerax.image_formats.save.save_image` (so `save x.png` works without an OpenGL context),
2. `View.image_rgba` on the session's main view (so `movie record` and other image captures work).

**Proposal.** A small, documented registry, for example:

```python
# chimerax.graphics
class ImageRenderer:
    name = "rocm"
    def can_render(self, view, *, width, height, supersample, transparent_background) -> (bool, str): ...
    def render_rgba(self, view, *, width, height, supersample, transparent_background,
                    camera=None, drawings=None) -> numpy.ndarray: ...   # (h, w, 4) uint8, row 0 at bottom

view.set_image_renderer(renderer)   # None restores OpenGL
```

- `View.image_rgba` and `save_image` would consult the registered renderer and use OpenGL when
  `can_render` returns False, which gives a natural, logged fallback.
- `save_image` should not require `view.render` when an image renderer is registered.
- A documented scene-extraction contract would help alternative renderers stay faithful as the
  shaders evolve: which `Drawing`/`View` attributes define the image, and in which order the
  passes are drawn.

**Questions:** Would RBVI accept such an interface upstream? Which version could it target? Would
the Toolshed accept a bundle with compiled GPU code (HIP, Linux x86-64 only)?
