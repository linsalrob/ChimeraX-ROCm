# SPDX-License-Identifier: MIT
"""ChimeraX commands: rocm save, rocm backend, rocm export, rocm info."""
import os

import numpy as np

from chimerax.core.commands import CmdDesc, StringArg, PositiveIntArg, BoolArg, EnumOf, SaveFileNameArg, IntArg, Bounded

from . import scene


def _unsupported(stats):
    return "; ".join(f"{k} ({len(v)})" for k, v in stats["skipped"].items())


def rocm_save(session, filename, width=None, height=None, supersample=3, transparent_background=False,
              method='raster', quiet=False, allow_unsupported=False, ortho_sampling=None):
    """Save an image of the current scene rendered on the GPU (no OpenGL).
    Refuses, rather than silently omitting content, if the scene contains anything the GPU path
    does not reproduce, unless allow_unsupported is true."""
    extracted = scene.extract_meshes(session)
    if extracted[2]["skipped"]:
        reasons = _unsupported(extracted[2])
        if not allow_unsupported:
            from chimerax.core.errors import UserError
            raise UserError(f"rocm save: the scene contains content the GPU renderer does not reproduce: "
                            f"{reasons}. Use the ordinary save, or 'allowUnsupported true' to omit it.")
        session.logger.warning(f"rocm save: OMITTING unsupported content: {reasons}")
    if method == 'rt':
        from . import raytrace
        try:
            img, st = raytrace.render_image(session, width, height, supersample, transparent_background,
                                            allow_unsupported=allow_unsupported, ortho_sampling=ortho_sampling)
        except scene.UnsupportedScene as e:
            from chimerax.core.errors import UserError
            raise UserError(f"rocm save: {e}")
    else:
        img, st = scene.render_image(session, width, height, supersample, transparent_background,
                                     extracted=extracted, ortho_sampling=ortho_sampling)
    filename = os.path.expanduser(filename)
    if _writer is not None:
        _writer.wait_path(filename)
    img.save(filename, None if os.path.splitext(filename)[1] else 'PNG')
    if not quiet:
        msg = (f"rocm save {filename}: {st['size'][0]}x{st['size'][1]} supersample {supersample}, "
               f"{st.get('triangles', 0)} triangles in {st['drawings']} drawings ({st['instances']} instances); "
               f"extract {st['extract_s'] * 1000:.0f} ms, render {st['render_s'] * 1000:.0f} ms "
               f"(GPU {st['gpu_ms']['total']:.1f} ms)")
        if st.get("near_clipped_triangles"):
            msg += f"; {st['near_clipped_triangles']} triangles clipped at the near plane"
        if st.get("clip_planes"):
            msg += f"; {st['clip_planes']} clip planes"
        if st["skipped"]:
            msg += "; NOT RENDERED: " + _unsupported(st)
        session.logger.info(msg)
    session._rocm_last_stats = st
    return st


rocm_save_desc = CmdDesc(
    required=[('filename', SaveFileNameArg)],
    keyword=[('width', PositiveIntArg), ('height', PositiveIntArg), ('supersample', PositiveIntArg),
             ('transparent_background', BoolArg), ('method', EnumOf(('raster', 'rt'))), ('quiet', BoolArg),
             ('allow_unsupported', BoolArg), ('ortho_sampling', EnumOf(('chimerax', 'full')))],
    synopsis='save an image rendered with the HIP compute renderer')


_original_save_image = None
_backend_fallback = True
_compress_level = 6            # PIL / ChimeraX default for PNG
_writer = None                 # background PNG writer (asyncSave)


class _AsyncWriter:
    """Explicit asynchronous batch mode for `save` under `rocm backend asyncSave true`.

    Contract (ordinary save stays synchronous unless this mode is chosen):
      * bounded: at most `max_pending` images queued; `submit` blocks when the queue is full;
      * atomic: each image is encoded into a temporary file in the destination directory and
        renamed over the target (os.replace), so a reader or a killed process never sees a
        partial PNG at the target path;
      * ordered per path: a second save to a path that is still pending waits for the first, and
        a synchronous write to that path (OpenGL fallback, `rocm save`) waits too (`wait_path`);
      * private temporary files: created with mkstemp (O_EXCL, unpredictable name), so a file or
        symlink planted in a shared destination directory is never followed;
      * failures propagate: an encoder/IO error is raised by the next save, `rocm wait`,
        `rocm backend off`, or before `movie encode`; at exit it is printed to stderr;
      * flushed before `movie encode`, `exit`/`quit`, `save session`/`close session`, at
        `rocm wait`, backend off, `app quit` and interpreter exit.
    Pillow's PNG encoder releases the GIL, so encoding overlaps opening/rendering the next structure.
    """

    FLUSH_BEFORE = ("movie encode", "exit", "quit", "save session", "close session", "rocm wait")

    def __init__(self, session, workers=2, max_pending=8):
        from concurrent.futures import ThreadPoolExecutor
        import atexit, threading
        self._pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="rocm-png")
        self._max = max_pending
        self._pending = {}             # path -> future
        self._errors = []
        self._lock = threading.Lock()
        mask = os.umask(0)
        os.umask(mask)                 # permissions a plain save would give (mkstemp uses 0600)
        self._mode = 0o666 & ~mask
        self._failed_at_exit = False
        atexit.register(self._atexit)
        self._handlers = []
        try:
            self._handlers = [(session.triggers, session.triggers.add_handler('app quit', lambda *a: self._final_flush())),
                              (session.triggers, session.triggers.add_handler('command started', self._before_command))]
        except Exception:
            pass

    def close(self):
        """Flush, then release the worker threads, trigger handlers and exit hook (asyncSave false)."""
        import atexit
        try:
            self.flush()
        finally:
            self._pool.shutdown(wait=True)
            for triggers, h in self._handlers:
                try:
                    triggers.remove_handler(h)
                except Exception:
                    pass
            self._handlers = []
            atexit.unregister(self._atexit)

    def _before_command(self, trigger, cmd_text):
        t = (cmd_text or "").strip().lower()
        if any(t.startswith(c) for c in self.FLUSH_BEFORE):
            self.flush()

    def wait_path(self, path):
        """Before any other write to `path`: wait for a pending asynchronous write to it, so the
        later write is the one left on disk, and report any asynchronous failure."""
        f = self._pending.pop(os.path.abspath(path), None)
        if f is not None:
            f.result()
        self._raise_errors()

    def _raise_errors(self):
        with self._lock:
            errs, self._errors = self._errors, []
        if errs:
            from chimerax.core.errors import UserError
            raise UserError("rocm backend: asynchronous image write failed: " + "; ".join(errs))

    def submit(self, img, path, fmt, kw):
        import tempfile
        self._raise_errors()                       # report earlier failures at the next save
        path = os.path.abspath(path)
        prev = self._pending.pop(path, None)
        if prev is not None:
            prev.result()                          # same target still being written: keep order
        while len(self._pending) >= self._max:     # bounded queue: wait for the oldest
            oldest = next(iter(self._pending))
            self._pending.pop(oldest).result()
        self._raise_errors()
        img = img.copy()
        d, base = os.path.split(path)
        fmt = fmt or (os.path.splitext(base)[1][1:].upper() or "PNG")
        mode = self._mode

        def work():
            tmp = None
            try:
                fd, tmp = tempfile.mkstemp(prefix=f".{base}.", suffix=".rocm-tmp", dir=d)
                with os.fdopen(fd, "wb") as f:
                    os.fchmod(f.fileno(), mode)
                    img.save(f, fmt, **kw)
                os.replace(tmp, path)
            except Exception as e:
                if tmp is not None:
                    try:
                        os.remove(tmp)
                    except OSError:
                        pass
                with self._lock:
                    self._errors.append(f"{path}: {e}")
        self._pending[path] = self._pool.submit(work)

    def flush(self):
        for f in list(self._pending.values()):
            f.result()
        self._pending = {}
        self._raise_errors()

    def _final_flush(self):
        """At shutdown ('app quit', then exit): write everything still pending. A failure found here
        cannot be reported to a later command, so it is printed and ChimeraX exits with status 1."""
        try:
            self.flush()
        except Exception as e:
            import sys
            print(f"ChimeraX-ROCm: {e}", file=sys.stderr, flush=True)
            self._failed_at_exit = True

    def _atexit(self):
        self._final_flush()
        if self._failed_at_exit:
            # The process is already exiting with status 0 (SystemExit, or ChimeraX's --exit) and an
            # exit hook cannot change that, so end the process here with status 1. Exit hooks
            # registered before this one (ChimeraX start-up) do not run on this failure path.
            import sys
            for f in (sys.stdout, sys.stderr):
                try:
                    f.flush()
                except Exception:
                    pass
            os._exit(1)


def _gpu_save_image(session, path, format_name=None, width=None, height=None, supersample=3,
                    pixel_size=None, transparent_background=False, quality=95):
    """Replacement for chimerax.image_formats.save.save_image (same signature)."""
    orig = _original_save_image
    have_gl = session.main_view.render is not None

    def fall_back(reason):
        if _writer is not None:
            _writer.wait_path(path)       # a queued GPU image must not overwrite this later write
        if _backend_fallback and have_gl:
            session.logger.info(f"rocm backend: {reason}; using the OpenGL renderer for {path}")
            return orig(session, path, format_name, width, height, supersample, pixel_size,
                        transparent_background, quality)
        from chimerax.core.errors import LimitationError
        raise LimitationError(f"rocm backend cannot save {path}: {reason}")

    if pixel_size is not None:
        return fall_back("pixelSize option")
    try:
        extracted = scene.extract_meshes(session)
        if extracted[2]["skipped"]:
            return fall_back("unsupported content: " + ", ".join(extracted[2]["skipped"]))
        img, st = scene.render_image(session, width, height, supersample, transparent_background,
                                     extracted=extracted)          # backend default orthoSampling
    except (scene.UnsupportedScene, RuntimeError, OSError, ValueError) as e:
        # ValueError: geometry rejected by the host-side validation in renderer.py
        # OSError: library or HIP runtime not loadable (e.g. not on a GPU node)
        return fall_back(str(e))
    from os.path import dirname, exists
    d = dirname(path)
    if d and not exists(d):
        from chimerax.core.errors import UserError
        raise UserError(f'Directory "{d}" does not exist')
    fmt = (format_name or "").upper()
    kw = {"quality": quality} if fmt in ("JPEG", "JPG") else {}
    if fmt == "PNG" or (not fmt and path.lower().endswith(".png")):
        kw["compress_level"] = _compress_level
    if _writer is not None:
        _writer.submit(img, path, format_name, kw)
    else:
        img.save(path, format_name, **kw)       # (no writer: nothing can be pending)
    session._rocm_last_stats = st
    session.logger.info(f"rocm backend: {path} {st['size'][0]}x{st['size'][1]} supersample {supersample} "
                        f"({st['triangles']} triangles, GPU {st['gpu_ms']['total']:.0f} ms)")


def _install_image_rgba(session):
    """Route View.image_rgba (used by movie recording and other image capture) to the GPU."""
    v = session.main_view
    if getattr(v, "_rocm_original_image_rgba", None) is not None:
        return
    orig = v.image_rgba
    v._rocm_original_image_rgba = orig

    def image_rgba(width=None, height=None, supersample=None, transparent_background=False,
                   camera=None, drawings=None):
        reason = None
        if camera is not None or drawings is not None:
            reason = "camera/drawings arguments"
        else:
            try:
                ex = scene.extract_meshes(session)
                if ex[2]["skipped"]:
                    reason = "unsupported content: " + ", ".join(ex[2]["skipped"])
                else:
                    return scene.image_rgba(session, width, height, supersample, transparent_background)
            except (scene.UnsupportedScene, RuntimeError, OSError, ValueError) as e:
                reason = str(e)
        if _backend_fallback and v.render is not None:
            session.logger.info(f"rocm backend: {reason}; image captured with OpenGL")
            return orig(width, height, supersample=supersample,
                        transparent_background=transparent_background, camera=camera, drawings=drawings)
        from chimerax.core.errors import LimitationError
        raise LimitationError(f"rocm backend cannot capture image: {reason}")
    v.image_rgba = image_rgba


def _remove_image_rgba(session):
    v = session.main_view
    orig = getattr(v, "_rocm_original_image_rgba", None)
    if orig is not None:
        del v.image_rgba                      # remove the instance attribute, back to the class method
        v._rocm_original_image_rgba = None


def rocm_backend(session, enable=True, fallback=True, compress_level=None, async_save=None,
                 ortho_sampling=None):
    """Route ordinary `save image.png ...` commands, and View.image_rgba (movie recording),
    through the HIP renderer.

    With fallback true (default), anything the GPU path cannot reproduce (labels, mesh/dot style,
    textures, overlays, highlight outlines, pixelSize, unsupported camera, or no usable GPU) is
    rendered by the original OpenGL renderer and the log says why. Nothing is silently omitted.
    """
    global _original_save_image, _backend_fallback, _compress_level, _writer
    import chimerax.image_formats.save as ifs
    _backend_fallback = fallback
    if compress_level is not None:
        _compress_level = compress_level
    if ortho_sampling is not None:
        scene.DEFAULT_ORTHO_SAMPLING = ortho_sampling
    write_error = None          # a pending asynchronous failure; reported after the state change
    if async_save is not None:
        if async_save and _writer is None:
            _writer = _AsyncWriter(session)
        elif not async_save and _writer is not None:
            w, _writer = _writer, None
            try:
                w.close()
            except Exception as e:
                write_error = e
    if enable:
        if _original_save_image is None:
            _original_save_image = ifs.save_image
        ifs.save_image = _gpu_save_image
        _install_image_rgba(session)
        session.logger.info("rocm backend on: image saves and movie frames use the HIP renderer"
                            + ("" if fallback else " (no OpenGL fallback)"))
    else:
        # asyncSave belongs to the backend: turning the backend off flushes the writer and releases
        # its threads, trigger handlers and exit hook; `rocm backend asyncSave true` starts a new one.
        if _writer is not None:
            w, _writer = _writer, None
            try:
                w.close()               # releases its threads and hooks even if a write failed
            except Exception as e:
                write_error = write_error or e
        if _original_save_image is not None:
            ifs.save_image = _original_save_image
        _remove_image_rgba(session)
        session.logger.info("rocm backend off")
    if write_error is not None:
        raise write_error


def rocm_wait(session):
    """Wait for asynchronous image writes (rocm backend asyncSave true) to finish."""
    if _writer is not None:
        _writer.flush()


rocm_wait_desc = CmdDesc(synopsis='wait for asynchronous image writes to finish')


rocm_backend_desc = CmdDesc(optional=[('enable', BoolArg)],
                            keyword=[('fallback', BoolArg), ('compress_level', Bounded(IntArg, 0, 9)),
                                     ('async_save', BoolArg),
                                     ('ortho_sampling', EnumOf(('chimerax', 'full')))],
                            synopsis='use the HIP renderer for ordinary image saves')


def rocm_export(session, filename, width=None, height=None, supersample=3, allow_unsupported=False):
    """Write the flattened scene and the render parameters to a .npz file."""
    from chimerax.core.errors import UserError
    meshes, sdrawings, stats = scene.extract_meshes(session)
    skipped = {k: len(v) for k, v in stats["skipped"].items()}
    if skipped and not allow_unsupported:
        raise UserError("rocm export: the scene has content the GPU renderer does not draw and the "
                        f"export would omit: {skipped} (allowUnsupported true to export without it)")
    V, N, Cc, T = scene.flatten(meshes)
    w, h = scene.image_size(session, width, height)
    p = scene.view_params(session, w, h, supersample)
    params = {name: (np.array(getattr(p, name)) if not isinstance(getattr(p, name), (int, float))
                     else getattr(p, name)) for name, _ in p._fields_}
    np.savez_compressed(os.path.expanduser(filename), vertices=V, normals=N, colors=Cc, triangles=T,
                        params=np.array([params], dtype=object))
    session.logger.info(f"rocm export {filename}: {len(T)} triangles, {len(V)} vertices")
    if skipped:
        session.logger.warning(f"rocm export {filename}: omitted unsupported content {skipped}")


rocm_export_desc = CmdDesc(required=[('filename', SaveFileNameArg)],
                           keyword=[('width', PositiveIntArg), ('height', PositiveIntArg),
                                    ('supersample', PositiveIntArg), ('allow_unsupported', BoolArg)],
                           synopsis='export the flattened scene for the standalone HIP renderer')


def rocm_info(session):
    """Report the HIP device and what the GPU path would render."""
    from . import renderer
    session.logger.info(f"library {renderer.library_path()} (shading model: {scene.gpu_renderer().shading_model})")
    session.logger.info(scene.gpu_renderer().device_info())
    meshes, sdrawings, stats = scene.extract_meshes(session)
    session.logger.info(f"scene: {stats['drawings']} drawings, {stats['instances']} instances, "
                        f"{stats['triangles']} triangles; unsupported: "
                        f"{ {k: len(v) for k, v in stats['skipped'].items()} or 'none'}")


rocm_info_desc = CmdDesc(synopsis='report the HIP device and scene statistics')


def register_command(command_name, logger):
    from chimerax.core.commands import register
    table = {'rocm save': (rocm_save, rocm_save_desc),
             'rocm backend': (rocm_backend, rocm_backend_desc),
             'rocm export': (rocm_export, rocm_export_desc),
             'rocm info': (rocm_info, rocm_info_desc),
             'rocm wait': (rocm_wait, rocm_wait_desc)}
    func, desc = table[command_name]
    register(command_name, desc, func, logger=logger)
