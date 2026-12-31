"""Lazy loader for Grakone's compiled CUDA extension."""

from __future__ import annotations

import contextlib
import fcntl
import hashlib
import os
from pathlib import Path
import re
import shutil
import sys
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


def _build_directory(name):
    """Directory in which PyTorch builds the extension ``name``."""
    import torch
    from torch.utils import cpp_extension

    root = os.environ.get("TORCH_EXTENSIONS_DIR")
    if root is None:
        tag = "py{}{}{}_cu{}".format(
            sys.version_info.major, sys.version_info.minor,
            getattr(sys, "abiflags", ""), torch.version.cuda.replace(".", ""))
        root = os.path.join(cpp_extension.get_default_build_root(), tag)
    return Path(root) / name


def _build_jobs():
    """Number of source files to compile at once.

    One compiler needs up to 2.3 GiB with PyTorch's headers. One job per
    3 GiB of available memory, and at most one per CPU, keeps the build
    within the memory of the machine.
    """
    cpus = os.cpu_count() or 1
    try:
        text = Path("/proc/meminfo").read_text()
        available = int(re.search(r"MemAvailable:\s+(\d+) kB", text)[1])
    except (OSError, TypeError):
        return cpus
    return max(1, min(cpus, available // (3 * 1024 ** 2)))


@contextlib.contextmanager
def _build_environment(directory):
    """Lock ``directory`` for one build and set the variables of the build.

    The lock is released when its process ends, so the lock file that PyTorch
    leaves in ``directory`` after a build is killed belongs to no running
    build and is removed; PyTorch would wait for it forever.

    pip installs Ninja next to the interpreter, and ``PATH`` has that
    directory only in an activated environment. ``MAX_JOBS`` is the number of
    Ninja jobs.
    """
    directory.mkdir(parents=True, exist_ok=True)
    saved = {name: os.environ.get(name) for name in ("PATH", "MAX_JOBS")}
    with open(f"{directory}.building", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        (directory / "lock").unlink(missing_ok=True)
        os.environ["PATH"] = os.pathsep.join(
            filter(None, (saved["PATH"], sysconfig.get_path("scripts"))))
        os.environ.setdefault("MAX_JOBS", str(_build_jobs()))
        try:
            yield
        finally:
            for name, value in saved.items():
                if value is None:
                    os.environ.pop(name, None)
                else:
                    os.environ[name] = value


@contextlib.contextmanager
def _progress(directory, total):
    """Show on stderr the share of the ``total`` source files compiled.

    Each compiled source file leaves one object file in ``directory``. A
    terminal gets one line that is updated in place.
    """
    terminal = sys.stderr.isatty()

    def report():
        shown = None
        while True:
            finished = stop.wait(0.5)
            count = min(total, len(list(directory.glob("*.o"))))
            if count != shown:
                shown = count
                filled = 30 * count // total
                bar = "#" * filled + "-" * (30 - filled)
                print(("\r" if terminal else "")
                      + f"  [{bar}] {100 * count // total:3d}%",
                      end="" if terminal else "\n", file=sys.stderr,
                      flush=True)
            if finished:
                if terminal:
                    print(file=sys.stderr, flush=True)
                return

    stop = threading.Event()
    reporter = threading.Thread(target=report, daemon=True)
    reporter.start()
    try:
        yield
    finally:
        stop.set()
        reporter.join()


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
            directory = _build_directory(build["name"])
            building = not (directory / (build["name"] + ".so")).exists()
            with contextlib.ExitStack() as stack:
                stack.enter_context(_build_environment(directory))
                if building:
                    print("Grakone is compiling its CUDA extension with "
                          f"{os.environ['MAX_JOBS']} parallel jobs. This "
                          "happens once and takes a few minutes.",
                          file=sys.stderr, flush=True)
                    stack.enter_context(
                        _progress(directory, len(build["sources"])))
                _MODULE = cpp_extension.load(
                    build_directory=str(directory), **build)
        except _Missing as exc:
            _ERROR = exc
            raise
        except Exception as exc:  # pragma: no cover - platform dependent
            _ERROR = RuntimeError(_UNAVAILABLE)
            raise _ERROR from exc
        return _MODULE
