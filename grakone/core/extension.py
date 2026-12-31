"""Lazy loader for Grakone's compiled CUDA extension."""

from __future__ import annotations

import contextlib
import hashlib
import os
from pathlib import Path
import re
import shutil
import sysconfig
import threading


_LOCK = threading.Lock()
_MODULE = None
_ATTEMPTED = False
_ERROR = None
_UNAVAILABLE = (
    "Grakone's compiled CUDA extension could not be built or loaded; set "
    "GRAKONE_NATIVE_BUILD_VERBOSE=1 to see the build output.")


class _Missing(RuntimeError):
    """Something the build needs is not installed."""


def _cuda_major():
    """Major CUDA version of the installed PyTorch, as a string."""
    import torch
    return torch.version.cuda.split(".")[0]


def cudss_root():
    """Directory of the NVIDIA wheels for PyTorch's CUDA version, such as
    ``nvidia/cu13``, which holds the cuDSS ``include`` and ``lib`` to build
    against, or ``None`` without cuDSS.
    """
    try:
        import nvidia
    except ImportError:
        return None
    name = "cu" + _cuda_major()
    return next(
        (Path(path) / name for path in nvidia.__path__
         if (Path(path) / name / "include" / "cudss.h").exists()), None)


def _use_wheel_compiler(root):
    """Build with the CUDA compiler of the NVIDIA wheels in ``root``.

    The CUDA 13 wheels keep nvcc, the CUDA headers and the CUDA runtime in the
    directory of cuDSS. PyTorch links ``-lcudart``, and the wheels have the
    runtime only under its versioned name, so the returned linker flags add a
    directory that holds a link to it.
    """
    from torch.utils import cpp_extension

    cpp_extension.CUDA_HOME = str(root)
    runtime = next((root / "lib").glob("libcudart.so.*"))
    digest = hashlib.sha256(str(runtime).encode()).hexdigest()[:16]
    links = (Path(cpp_extension.get_default_build_root())
             / f"grakone_cudart_{digest}")
    links.mkdir(parents=True, exist_ok=True)
    with contextlib.suppress(FileExistsError):
        (links / "libcudart.so").symlink_to(runtime)
    return [f"-L{links}"]


@contextlib.contextmanager
def _scripts_on_path():
    """Add this interpreter's scripts to ``PATH`` during the build.

    pip installs Ninja there, and ``PATH`` has that directory only in an
    activated environment.
    """
    path = os.environ.get("PATH")
    os.environ["PATH"] = os.pathsep.join(
        filter(None, (path, sysconfig.get_path("scripts"))))
    try:
        yield
    finally:
        if path is None:
            del os.environ["PATH"]
        else:
            os.environ["PATH"] = path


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
            raise _ERROR
        _ATTEMPTED = True
        try:
            from torch.utils import cpp_extension

            source_dir = Path(__file__).resolve().parents[1] / "csrc"
            root = cudss_root()
            if root is None:
                raise _Missing(
                    "Grakone found no cuDSS for the CUDA version of PyTorch. "
                    f"Install nvidia-cudss-cu{_cuda_major()}>=1.0.")
            cudss_library = root / "lib"
            toolkit_flags = []
            if (root / "bin" / "nvcc").exists():
                toolkit_flags = _use_wheel_compiler(root)
            if cpp_extension.CUDA_HOME is None:
                raise _Missing(
                    "Grakone compiles its CUDA extension on first use and "
                    "found no nvcc. Install a CUDA toolkit of the CUDA "
                    "version of PyTorch.")
            if shutil.which(os.environ.get("CXX", "c++")) is None:
                raise _Missing(
                    "Grakone compiles its CUDA extension on first use and "
                    "found no C++ compiler. Install one, for example with "
                    "'sudo apt install g++'.")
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
            build = dict(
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
                    *toolkit_flags,
                    f"-L{cudss_library}", cudss_link,
                    f"-Wl,-rpath,{cudss_library}",
                ],
                verbose=os.environ.get(
                    "GRAKONE_NATIVE_BUILD_VERBOSE", "0") == "1",
            )
            with _scripts_on_path():
                _MODULE = cpp_extension.load(**build)
        except _Missing as exc:
            _ERROR = exc
            raise
        except Exception as exc:  # pragma: no cover - platform dependent
            _ERROR = RuntimeError(_UNAVAILABLE)
            raise _ERROR from exc
        return _MODULE
