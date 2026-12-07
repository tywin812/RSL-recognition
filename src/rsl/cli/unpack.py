"""Unpack a dataset archive into a directory, dropping a single top-level folder if the archive has one.

python -m rsl.cli.unpack data/raw/slovo.zip data/raw/slovo
"""

import argparse
import shutil
import zipfile
from pathlib import Path


def unpack(archive: Path, target: Path) -> None:
    tmp = target.with_name(target.name + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    with zipfile.ZipFile(archive) as zf:
        zf.extractall(tmp)
    entries = [p for p in tmp.iterdir() if p.name not in {"__MACOSX"}]
    root = entries[0] if len(entries) == 1 and entries[0].is_dir() else tmp
    shutil.rmtree(target, ignore_errors=True)
    shutil.move(str(root), str(target))
    shutil.rmtree(tmp, ignore_errors=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("target", type=Path)
    args = parser.parse_args()
    unpack(args.archive, args.target)


if __name__ == "__main__":
    main()
