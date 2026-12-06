"""Stage `prepare_videos`: downscale Slovo videos (max side 256 by default) for fast RGB training I/O."""

import logging
from multiprocessing import get_context
from pathlib import Path

import hydra
import pandas as pd
from omegaconf import DictConfig
from tqdm import tqdm

from rsl.cli._video_index import index_videos
from rsl.data.annotations import load_annotations
from rsl.data.video import read_video, write_video
from rsl.utils.config import CONFIG_DIR
from rsl.utils.io import ensure_dir

log = logging.getLogger(__name__)


def _process(job: tuple[str, str, str, int, int | None, int | None]):
    vid, src, dst, max_side, begin, end = job
    try:
        frames, fps = read_video(src, max_side=max_side)
    except OSError as e:
        return {"attachment_id": vid, "error": str(e)}
    if begin is not None and end is not None and end > begin:
        trimmed = frames[max(0, begin) : end + 1]
        frames = trimmed if len(trimmed) else frames
    write_video(dst, frames, fps)
    h, w = frames.shape[1:3]
    return {"attachment_id": vid, "num_frames": len(frames), "fps": fps, "width": w, "height": h, "error": ""}


@hydra.main(version_base=None, config_path=CONFIG_DIR, config_name="prepare_videos")
def main(cfg: DictConfig) -> None:
    ann = load_annotations(cfg.paths.annotations)
    index = index_videos(cfg.source_dir)
    out_dir = ensure_dir(cfg.paths.videos)
    jobs = []
    for row in ann.itertuples():
        src = index.get(row.attachment_id)
        if src is None:
            continue
        begin = int(row.begin) if cfg.trim_by_annotation and "begin" in ann.columns else None
        end = int(row.end) if cfg.trim_by_annotation and "end" in ann.columns else None
        jobs.append(
            (
                row.attachment_id,
                str(src),
                str(Path(out_dir) / f"{row.attachment_id}.mp4"),
                cfg.max_side,
                begin,
                end,
            )
        )
    log.info("Videos found: %d of %d", len(jobs), len(ann))

    rows = []
    with get_context("spawn").Pool(cfg.num_workers) as pool:
        rows.extend(tqdm(pool.imap_unordered(_process, jobs, chunksize=8), total=len(jobs)))
    meta = pd.DataFrame(rows).sort_values("attachment_id")
    meta.to_csv(Path(out_dir) / "_meta.csv", index=False)
    log.info("Failed: %d", int((meta["error"] != "").sum()))


if __name__ == "__main__":
    main()
