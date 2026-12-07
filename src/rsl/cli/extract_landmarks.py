"""Stage `extract_landmarks` (optional): run our MediaPipe Hand Landmarker over the videos.

Produces the same .npz format as `prepare_landmarks`. Use it to train the skeleton branch on exactly
the extractor the service uses (set paths.landmarks=${paths.landmarks_mediapipe} in training).
"""

import logging
from multiprocessing import get_context

import hydra
from omegaconf import DictConfig
from tqdm import tqdm

from rsl.cli._video_index import index_videos
from rsl.data.annotations import load_annotations
from rsl.data.landmarks.mediapipe_extractor import HandLandmarkExtractor
from rsl.data.landmarks.store import LandmarkStoreWriter
from rsl.data.video import read_video
from rsl.utils.config import CONFIG_DIR
from rsl.utils.io import save_json

log = logging.getLogger(__name__)
_extractor: HandLandmarkExtractor | None = None
_max_side: int | None = None


def _init(model_path: str, max_side: int | None) -> None:
    global _extractor, _max_side
    _extractor = HandLandmarkExtractor(model_path, video_mode=True)
    _max_side = max_side


def _process(item: tuple[str, str]):
    vid, path = item
    try:
        frames, fps = read_video(path, max_side=_max_side)
    except OSError as e:
        return vid, None, None, None, str(e)
    points, mask = _extractor.extract(frames, fps)
    h, w = frames.shape[1:3]
    return vid, points, mask, (w, h), None


@hydra.main(version_base=None, config_path=CONFIG_DIR, config_name="extract_landmarks")
def main(cfg: DictConfig) -> None:
    ann = load_annotations(cfg.paths.annotations)
    index = index_videos(cfg.source_dir)
    items = [(vid, str(index[vid])) for vid in ann["attachment_id"] if vid in index]
    log.info("Videos found: %d of %d", len(items), len(ann))

    writer = LandmarkStoreWriter()
    errors = []
    ctx = get_context("spawn")
    with ctx.Pool(
        cfg.num_workers, initializer=_init, initargs=(cfg.paths.hand_landmarker, cfg.max_side)
    ) as pool:
        for vid, points, mask, size, err in tqdm(
            pool.imap_unordered(_process, items, chunksize=4), total=len(items)
        ):
            if err:
                errors.append({"id": vid, "error": err})
                continue
            writer.add(vid, points, mask, size)
    writer.save(cfg.output)
    save_json({"videos": len(writer), "errors": errors[:100], "num_errors": len(errors)}, cfg.stats_file)


if __name__ == "__main__":
    main()
