"""Optional CUDA backend for Roth's combinatorial height methods."""

from importlib import import_module


def load_native():
    try:
        module = import_module("._cuda_comb", __name__)
    except (ImportError, OSError) as exc:
        raise ImportError(
            "Backend 'cuda' requires a CUDA build (-Cwheel.cmake=true "
            "-Ccmake.define.BUILD_CUDA_COMB=ON) and CUDA runtime libraries. "
            f"Original error: {exc}"
        ) from exc
    if not module.device_available():
        raise ImportError("Backend 'cuda' requires a visible CUDA device and compatible driver.")
    return module
