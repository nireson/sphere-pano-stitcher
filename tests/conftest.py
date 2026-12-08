from __future__ import annotations

from pathlib import Path

import pytest

from spherepano import synthetic


@pytest.fixture(scope="session")
def shoot(tmp_path_factory: pytest.TempPathFactory):
    """A small synthetic sphere shoot on disk: (scene, shots, photo paths)."""
    out: Path = tmp_path_factory.mktemp("shoot")
    return synthetic.write_shoot(str(out), width=400, height=300, hfov_deg=72.0)
