"""Backend abstraction for model interactions."""
from .base import BackendConnectionError, BackendError, ModelBackend, ModelResponse

__all__ = [
    "ModelBackend",
    "ModelResponse",
    "BackendError",
    "BackendConnectionError",
]

try:  # Optional backends, dependent on external packages
    from .lmstudio_backend import LMStudioBackend  # noqa: F401

    __all__.append("LMStudioBackend")
except Exception:
    LMStudioBackend = None  # type: ignore

try:  # Optional backends, dependent on external packages
    from .cloud_backend import CloudBackend  # noqa: F401

    __all__.append("CloudBackend")
except Exception:
    CloudBackend = None  # type: ignore
