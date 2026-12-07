"""Stage `prepare_landmarks`: Slovo slovo_mediapipe.json -> compact landmarks.npz with the 2-slot hand layout."""

import logging

import hydra
from omegaconf import DictConfig
from tqdm import tqdm

from rsl.data.annotations import load_annotations
from rsl.data.landmarks.hands import assign_hand_slots
from rsl.data.landmarks.slovo_json import iter_slovo_landmarks
from rsl.data.landmarks.store import LandmarkStoreWriter
from rsl.utils.config import CONFIG_DIR
from rsl.utils.io import save_json

log = logging.getLogger(__name__)


@hydra.main(version_base=None, config_path=CONFIG_DIR, config_name="prepare_landmarks")
def main(cfg: DictConfig) -> None:
    ann = load_annotations(cfg.paths.annotations)
    sizes = {}
    if {"width", "height"} <= set(ann.columns):
        sizes = {r.attachment_id: (int(r.width), int(r.height)) for r in ann.itertuples()}
    wanted = set(ann["attachment_id"])

    writer = LandmarkStoreWriter()
    frames_total, frames_with_hands = 0, 0
    for vid, frames in tqdm(
        iter_slovo_landmarks(cfg.paths.landmarks_json), desc="landmarks", total=len(wanted)
    ):
        if vid not in wanted:
            continue
        points, mask = assign_hand_slots(frames)
        writer.add(vid, points, mask, sizes.get(vid, (0, 0)))
        frames_total += len(frames)
        frames_with_hands += int(mask.any(axis=1).sum())

    writer.save(cfg.paths.landmarks)
    missing = len(wanted) - len(writer)
    stats = {
        "videos": len(writer),
        "videos_missing": missing,
        "frames": frames_total,
        "frames_with_hands_share": round(frames_with_hands / max(frames_total, 1), 4),
    }
    log.info("Landmarks: %s", stats)
    save_json(stats, cfg.stats_file)


if __name__ == "__main__":
    main()
