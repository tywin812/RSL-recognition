"""Recognize a gesture in a video file: rsl-predict video=clip.mp4 mode=accurate"""

import json

import hydra
from omegaconf import DictConfig

from rsl.inference.predictor import SignPredictor
from rsl.utils.config import CONFIG_DIR


@hydra.main(version_base=None, config_path=CONFIG_DIR, config_name="predict")
def main(cfg: DictConfig) -> None:
    if not cfg.get("video"):
        raise SystemExit("Pass video=<path to clip>")
    predictor = SignPredictor.from_config(cfg.inference)
    result = predictor.predict_video(cfg.video, mode=cfg.mode, top_k=cfg.top_k)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    predictor.close()


if __name__ == "__main__":
    main()
