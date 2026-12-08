# SPDX-License-Identifier: MIT
"""ChimeraX-ROCm: headless GPU rendering for ChimeraX on AMD Instinct GPUs (HIP, no OpenGL).

Commands: rocm save, rocm backend, rocm export, rocm info.
Set CHIMERAX_ROCM_BACKEND=1 to turn `rocm backend on` at startup, so unmodified scripts
render their `save image.png` commands on the GPU. Optional: CHIMERAX_ROCM_COMPRESS_LEVEL=0..9
(PNG zlib level, default 6 as ChimeraX) and CHIMERAX_ROCM_ASYNC_SAVE=1 (write images on
background threads).
"""
__version__ = "0.3.0b2"

import os

from chimerax.core.toolshed import BundleAPI


class _RocmAPI(BundleAPI):
    api_version = 1

    @staticmethod
    def register_command(bi, ci, logger):
        from . import cmd
        cmd.register_command(ci.name, logger)

    @staticmethod
    def initialize(session, bi):
        def flag(name):
            return os.environ.get(name, "").lower() in ("1", "true", "on", "yes")
        if flag("CHIMERAX_ROCM_BACKEND"):
            from . import cmd
            level = os.environ.get("CHIMERAX_ROCM_COMPRESS_LEVEL")
            cmd.rocm_backend(session, True, compress_level=int(level) if level else None,
                             async_save=True if flag("CHIMERAX_ROCM_ASYNC_SAVE") else None)


bundle_api = _RocmAPI()
