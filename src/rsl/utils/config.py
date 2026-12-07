import os
from pathlib import Path

CONFIG_DIR = os.environ.get("RSL_CONFIG_DIR", str(Path.cwd() / "configs"))
