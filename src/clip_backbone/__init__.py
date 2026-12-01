"""Bridge package reusing the Python-3.13-patched CLIP source from VadCLIP."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

VADCLIP_SRC_DIR = Path(r"E:\pythonAiAll\projects\VadCLIP\src")
VADCLIP_CLIP_INIT = VADCLIP_SRC_DIR / "clip" / "__init__.py"


def _load_vadclip_clip() -> ModuleType:
    if not VADCLIP_CLIP_INIT.is_file():
        raise FileNotFoundError(
            f"Expected VadCLIP CLIP package at {VADCLIP_CLIP_INIT}, but it was not found."
        )

    # Register VadCLIP's `clip` package cleanly under an internal package name
    # so it does not collide with the project root folder name `clip`.
    pkg_name = "_vadclip_clip"
    if pkg_name in sys.modules:
        return sys.modules[pkg_name]

    spec = importlib.util.spec_from_file_location(
        pkg_name,
        str(VADCLIP_CLIP_INIT),
        submodule_search_locations=[str(VADCLIP_CLIP_INIT.parent)],
    )
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not create module spec for {VADCLIP_CLIP_INIT}")

    module = importlib.util.module_from_spec(spec)
    sys.modules[pkg_name] = module
    spec.loader.exec_module(module)
    return module


clip = _load_vadclip_clip()
load = clip.load
tokenize = clip.tokenize
available_models = clip.available_models

__all__ = ["clip", "load", "tokenize", "available_models"]
