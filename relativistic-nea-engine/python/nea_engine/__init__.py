"""Relativistic N-body and thermophysical ephemeris engine.

Times are days of TDB from J2000.0; states are au and au/day, ICRF,
solar-system barycentric unless stated otherwise.

NEA_CORE_MODULE=_core_emu selects the build whose CUDA kernels run on the CPU
(tests only; both extension modules cannot be loaded into one process).
"""
import importlib
import os
from pathlib import Path

core = importlib.import_module("." + os.environ.get("NEA_CORE_MODULE", "_core"), __name__)

PROJECT_ROOT = Path(__file__).resolve().parents[2]

__all__ = ["core", "PROJECT_ROOT"]
__version__ = "1.0.0"
