"""Model tests run on a tiny random Qwen2.5-VL with Lingshu's real processor and a real SLAKE pool.

They are skipped unless both exist: CITE_PROCESSOR (Lingshu-7B's processor folder) and CITE_POOLS (a built pool).
CITE_IMAGES is SLAKE's folder with imgs/, when the pool was built elsewhere.
"""
import os
from pathlib import Path

import pytest

PROCESSOR = Path(os.environ.get("CITE_PROCESSOR", ".cache/lingshu_proc"))
POOLS = Path(os.environ.get("CITE_POOLS", "runs/pools/slake"))
IMAGES = os.environ.get("CITE_IMAGES")


@pytest.fixture(scope="session")
def proc():
    pytest.importorskip("peft")
    if not (PROCESSOR / "preprocessor_config.json").exists():
        pytest.skip("needs Lingshu-7B's processor (CITE_PROCESSOR)")
    from cite.vl import load_processor

    return load_processor(str(PROCESSOR))


@pytest.fixture(scope="session")
def data():
    pytest.importorskip("torch")
    if not (POOLS / "meta.json").exists():
        pytest.skip("needs a built SLAKE pool (CITE_POOLS)")
    from cite.vl import PoolData

    return PoolData(POOLS)


@pytest.fixture(scope="session")
def collator(data):
    from cite.vl import VLCollator

    def make(**kwargs):
        return VLCollator(data, image_root=IMAGES, **kwargs)

    return make
