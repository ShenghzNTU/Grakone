"""Lazy loader for Grakone's compiled CUDA extension."""

from __future__ import annotations

import os
from pathlib import Path
import re
import threading


_LOCK = threading.Lock()
_MODULE = None
_ATTEMPTED = False
_ERROR = None
_UNAVAILABLE = (
    "Grakone's compiled CUDA extension could not be built or loaded. It needs "
    "a CUDA toolkit with nvcc, a C++ compiler, Ninja and "
    "nvidia-cudss-cu12>=1.0; set GRAKONE_NATIVE_BUILD_VERBOSE=1 to see the "
    "build output.")


def cudss_root():
    """Directory of the installed ``nvidia-cudss-cu12`` wheel, which holds the
    cuDSS ``include`` and ``lib`` to build against, or ``None`` without one.
    """
    try:
        import nvidia
    except ImportError:
        return None
    return next(
        (Path(path) / "cu12" for path in nvidia.__path__
         if (Path(path) / "cu12" / "include" / "cudss.h").exists()), None)


def _cudss_header_version(root):
    """``CUDSS_VERSION`` of the headers in ``root``: major*10000 + minor*100 + patch."""
    text = (root / "include" / "cudss.h").read_text(errors="replace")
    major, minor, patch = (
        int(re.search(rf"#define\s+CUDSS_VERSION_{part}\s+(\d+)", text)[1])
        for part in ("MAJOR", "MINOR", "PATCH"))
    return major * 10000 + minor * 100 + patch


def load_extension():
    """Return the compiled extension, building it on first use.

    Raises ``RuntimeError`` when it cannot be built or loaded. A failed build
    is not attempted again in the same process.
    """
    global _MODULE, _ATTEMPTED, _ERROR
    if _MODULE is not None:
        return _MODULE
    with _LOCK:
        if _MODULE is not None:
            return _MODULE
        if _ATTEMPTED:
            raise RuntimeError(_UNAVAILABLE) from _ERROR
        _ATTEMPTED = True
        try:
            from torch.utils.cpp_extension import load

            source_dir = Path(__file__).resolve().parents[1] / "csrc"
            root = cudss_root()
            if root is None:
                raise RuntimeError(
                    "could not locate the nvidia-cu12 cuDSS headers")
            cudss_library = root / "lib"
            # One build per cuDSS minor version, each in its own directory of
            # the extension cache: upgrading cuDSS then builds afresh instead
            # of loading an extension linked against the removed library, and
            # environments with different cuDSS versions that share the cache
            # do not overwrite each other's build.
            major, minor = divmod(_cudss_header_version(root) // 100, 100)
            # The wheel ships only the versioned file, whose number is the
            # major version; it has no libcudss.so for -lcudss to find.
            soname = f"libcudss.so.{major}"
            cudss_link = (f"-l:{soname}" if (cudss_library / soname).exists()
                          else "-lcudss")
            # The number in the name goes up whenever what the extension
            # exports to Python changes. Checkouts on either side of such a
            # change then build into different cache directories and cannot
            # load each other's build.
            _MODULE = load(
                name=f"grakone_solver_v7_cudss{major}_{minor}",
                sources=[
                    str(source_dir / name) for name in (
                        "bindings.cpp",
                        "session.cpp",
                        "factorization.cpp",
                        "program.cpp",
                        "ipm.cpp",
                        "centering.cpp",
                        "backward.cpp",
                        "soc.cu",
                        "ipm_state.cu",
                        "ipm_direction.cu",
                        "centering.cu",
                        "backward.cu",
                        "kkt.cu",
                        "refinement.cu",
                        "equilibration.cu",
                        "spectral.cu",
                    )
                ],
                extra_include_paths=[str(root / "include")],
                extra_cflags=["-O3"],
                # Do not use --use_fast_math: the residual controls whether a
                # numerical correction is accepted.
                extra_cuda_cflags=["-O3", "--expt-relaxed-constexpr"],
                extra_ldflags=[
                    f"-L{cudss_library}", cudss_link,
                    f"-Wl,-rpath,{cudss_library}",
                ],
                verbose=os.environ.get(
                    "GRAKONE_NATIVE_BUILD_VERBOSE", "0") == "1",
            )
        except Exception as exc:  # pragma: no cover - platform dependent
            _ERROR = exc
            raise RuntimeError(_UNAVAILABLE) from exc
        return _MODULE
