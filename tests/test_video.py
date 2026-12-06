import numpy as np

from rsl.data.augment.video import VideoAugment
from rsl.data.video import letterbox, preprocess_rgb_clip, read_video, sample_frame_indices, write_video


def test_sample_indices_long_and_short():
    idx = sample_frame_indices(100, 32, 2, train=False)
    assert len(idx) == 32 and (np.diff(idx) == 2).all() and idx.max() < 100
    idx = sample_frame_indices(20, 32, 2, train=True, rng=np.random.default_rng(0))
    assert len(idx) == 32 and idx.min() >= 0 and idx.max() < 20


def test_letterbox_keeps_aspect():
    frame = np.full((1920, 1080, 3), 255, np.uint8)
    out = letterbox(frame, 224)
    assert out.shape == (224, 224, 3)
    assert (out[:, 0] == 114).all() and (out[112, 112] == 255).all()


def test_video_roundtrip_and_preprocess(tmp_path):
    frames = np.random.randint(0, 255, (10, 48, 64, 3), np.uint8)
    write_video(tmp_path / "v.mp4", frames, 25)
    decoded, fps = read_video(tmp_path / "v.mp4")
    assert decoded.shape == frames.shape and abs(fps - 25) < 1
    clip = preprocess_rgb_clip(decoded, 8, 2, 32)
    assert clip.shape == (3, 8, 32, 32) and clip.dtype == np.float32


def test_video_augment_shape():
    clip = np.random.randint(0, 255, (8, 32, 32, 3), np.uint8)
    out = VideoAugment()(clip, np.random.default_rng(0))
    assert out.shape == clip.shape and out.dtype == np.uint8
