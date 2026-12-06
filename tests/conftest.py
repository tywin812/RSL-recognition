import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

from synthetic import make_synthetic_slovo  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def synthetic_root(tmp_path_factory) -> Path:
    root = tmp_path_factory.mktemp("slovo")
    make_synthetic_slovo(root)
    return root


@pytest.fixture(scope="session")
def hand_landmarker_path() -> Path | None:
    path = os.environ.get(
        "RSL_HAND_LANDMARKER", str(REPO_ROOT / "models" / "mediapipe" / "hand_landmarker.task")
    )
    return Path(path) if Path(path).exists() else None
