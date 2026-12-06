import json

import numpy as np

from rsl.data.landmarks.hands import NUM_POINTS, assign_hand_slots, mirror_slot_permutation
from rsl.data.landmarks.preprocessing import correct_aspect, fit_length, normalize_clip, preprocess_landmarks
from rsl.data.landmarks.slovo_json import iter_slovo_landmarks, parse_frame
from rsl.data.landmarks.store import LandmarkStore, LandmarkStoreWriter


def _hand(cx: float) -> np.ndarray:
    pts = np.zeros((21, 3), np.float32)
    pts[:, 0] = cx + np.linspace(-0.02, 0.02, 21)
    pts[:, 1] = 0.5
    return pts


def test_two_hands_sorted_by_x():
    points, mask = assign_hand_slots([[_hand(0.8), _hand(0.2)]])
    assert points.shape == (1, NUM_POINTS, 3) and mask.all()
    assert points[0, :21, 0].mean() < points[0, 21:, 0].mean()


def test_single_hand_tracked_to_previous_slot():
    frames = [[_hand(0.3), _hand(0.7)], [_hand(0.72)], []]
    points, mask = assign_hand_slots(frames)
    assert mask[1, 21:].all() and not mask[1, :21].any()
    assert not mask[2].any()


def test_mirror_permutation_is_involution():
    perm = mirror_slot_permutation()
    assert (perm[perm] == np.arange(NUM_POINTS)).all()


def test_parse_frame_formats():
    point = {"x": 0.1, "y": 0.2, "z": 0.3}
    frame = {"hand 2": [point] * 21, "hand 1": [[0.5, 0.5, 0.0]] * 21, "hand 3": [point] * 21}
    hands = parse_frame(frame)
    assert len(hands) == 2
    assert np.allclose(hands[0][0], [0.5, 0.5, 0.0])
    assert parse_frame({}) == [] and parse_frame(None) == []
    assert parse_frame({"hand 1": [point] * 5}) == []


def test_iter_slovo_json(tmp_path):
    point = {"x": 0.1, "y": 0.2, "z": 0.0}
    data = {"a": [{"hand 1": [point] * 21}, {}], "b": []}
    path = tmp_path / "lm.json"
    path.write_text(json.dumps(data))
    items = dict(iter_slovo_landmarks(path))
    assert len(items["a"]) == 2 and len(items["a"][0]) == 1 and items["b"] == []


def test_store_roundtrip(tmp_path):
    writer = LandmarkStoreWriter()
    writer.add("v1", np.ones((5, NUM_POINTS, 3)), np.ones((5, NUM_POINTS)), (640, 480))
    writer.add("v2", np.zeros((3, NUM_POINTS, 3)), np.zeros((3, NUM_POINTS)))
    writer.save(tmp_path / "s.npz")
    store = LandmarkStore(tmp_path / "s.npz")
    p, m, size = store.get("v1")
    assert p.shape == (5, NUM_POINTS, 3) and m.all() and size == (640, 480)
    p, m, _ = store.get("missing")
    assert not m.any()


def test_fit_length_pads_and_subsamples():
    p, m = fit_length(np.ones((10, NUM_POINTS, 3)), np.ones((10, NUM_POINTS), bool), 16)
    assert p.shape[0] == 16 and m[:10].all() and not m[10:].any()
    p, m = fit_length(np.ones((100, NUM_POINTS, 3)), np.ones((100, NUM_POINTS), bool), 16)
    assert p.shape[0] == 16 and m.all()


def test_normalization_is_translation_and_scale_invariant():
    rng = np.random.default_rng(0)
    pts = rng.random((8, NUM_POINTS, 3)).astype(np.float32)
    mask = rng.random((8, NUM_POINTS)) > 0.3
    a = normalize_clip(pts, mask)
    b = normalize_clip(pts * 3 + 1, mask)
    assert np.allclose(a, b, atol=1e-4)
    assert (a[~mask] == 0).all()


def test_preprocess_output_contract():
    x, m = preprocess_landmarks(
        np.random.rand(30, NUM_POINTS, 3), np.ones((30, NUM_POINTS)), 64, (1080, 1920)
    )
    assert x.shape == (64, NUM_POINTS, 3) and m.shape == (64, NUM_POINTS)
    assert x.dtype == np.float32 and m.dtype == np.float32


def test_aspect_correction():
    pts = np.full((1, NUM_POINTS, 3), 1.0, np.float32)
    out = correct_aspect(pts, (1080, 1920))
    assert np.isclose(out[0, 0, 0], 1080 / 1920) and np.isclose(out[0, 0, 1], 1.0)
