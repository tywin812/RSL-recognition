"""Download the MediaPipe Hand Landmarker model: python -m rsl.cli.download_assets [path]"""

import sys

from rsl.data.landmarks.mediapipe_extractor import download_hand_landmarker


def main() -> None:
    path = sys.argv[1] if len(sys.argv) > 1 else "models/mediapipe/hand_landmarker.task"
    print(download_hand_landmarker(path))


if __name__ == "__main__":
    main()
