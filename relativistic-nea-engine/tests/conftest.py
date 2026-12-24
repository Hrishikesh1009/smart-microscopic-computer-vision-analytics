"""Shared fixtures. Tests that need the JPL kernels or EOP file are skipped
when the ingestion daemon has not downloaded them yet."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "python"), str(ROOT / "analysis"), str(ROOT / "viz"), str(ROOT / "scripts")]


def have(pattern: str) -> bool:
    return any((ROOT / "data").glob(pattern))


@pytest.fixture(scope="session")
def engine():
    if not have("kernels/*.bsp"):
        pytest.skip("JPL kernels not downloaded (run python -m nea_engine.daemon)")
    from nea_engine import engine as module

    return module


@pytest.fixture(scope="session")
def eop(engine):
    if not have("eop/*"):
        pytest.skip("Earth-orientation file not downloaded")
    return engine.eop_table()
