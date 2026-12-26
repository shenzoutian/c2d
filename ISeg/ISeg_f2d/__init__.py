"""F2D's native ISeg inference interface."""
from importlib import import_module

__all__ = ["ISegPredictor", "load_checkpoint", "prepare_image"]


def __getattr__(name):
    if name in __all__:
        return getattr(import_module(".predictor", __name__), name)
    raise AttributeError(name)
