"""Command-line prediction with minimal dependencies (no torch, pandas, hydra or lightning).

python -m rsl.inference clip.mp4 --mode fast --top-k 5
"""

import argparse
import json

from rsl.inference.predictor import MODES, SignPredictor


def main() -> None:
    parser = argparse.ArgumentParser(description="Recognize a Russian Sign Language word in a video clip")
    parser.add_argument("video", help="path to an mp4/webm clip with one gesture")
    parser.add_argument("--config", default="configs/inference/default.yaml")
    parser.add_argument("--mode", choices=MODES, default="fast")
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()

    predictor = SignPredictor.from_config(args.config)
    try:
        result = predictor.predict_video(args.video, mode=args.mode, top_k=args.top_k)
    finally:
        predictor.close()
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
