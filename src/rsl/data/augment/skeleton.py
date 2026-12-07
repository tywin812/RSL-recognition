"""Train-time augmentations for landmark sequences (ideas from the Kaggle ASL Signs solutions)."""

import numpy as np

from rsl.data.landmarks.hands import NUM_HAND_POINTS, NUM_HANDS, mirror_slot_permutation


class SkeletonAugment:
    def __init__(
        self,
        p_flip: float = 0.5,
        speed_range: tuple[float, float] = (0.8, 1.2),
        p_speed: float = 0.5,
        crop_range: tuple[float, float] = (0.8, 1.0),
        p_crop: float = 0.3,
        rotate_deg: float = 15.0,
        scale_range: tuple[float, float] = (0.8, 1.2),
        shear: float = 0.15,
        shift: float = 0.1,
        p_affine: float = 0.8,
        noise_std: float = 0.01,
        p_frame_drop: float = 0.1,
        p_hand_drop: float = 0.05,
        p_finger_drop: float = 0.05,
    ) -> None:
        self.p_flip = p_flip
        self.speed_range = tuple(speed_range)
        self.p_speed = p_speed
        self.crop_range = tuple(crop_range)
        self.p_crop = p_crop
        self.rotate = np.deg2rad(rotate_deg)
        self.scale_range = tuple(scale_range)
        self.shear = shear
        self.shift = shift
        self.p_affine = p_affine
        self.noise_std = noise_std
        self.p_frame_drop = p_frame_drop
        self.p_hand_drop = p_hand_drop
        self.p_finger_drop = p_finger_drop
        self._perm = mirror_slot_permutation()

    def temporal(
        self, points: np.ndarray, mask: np.ndarray, rng: np.random.Generator
    ) -> tuple[np.ndarray, np.ndarray]:
        """Applied to the raw variable-length sequence before it is fitted to T frames."""
        length = len(points)
        if length > 4 and rng.random() < self.p_crop:
            keep = max(2, int(round(length * rng.uniform(*self.crop_range))))
            start = int(rng.integers(0, length - keep + 1))
            points, mask = points[start : start + keep], mask[start : start + keep]
            length = keep
        if length > 2 and rng.random() < self.p_speed:
            new_len = max(2, int(round(length * rng.uniform(*self.speed_range))))
            idx = np.linspace(0, length - 1, new_len).round().astype(np.int64)
            points, mask = points[idx], mask[idx]
        return points, mask

    def spatial(
        self, points: np.ndarray, mask: np.ndarray, rng: np.random.Generator
    ) -> tuple[np.ndarray, np.ndarray]:
        """Applied to the normalized fixed-length sequence [T, 42, 3]."""
        points = points.copy()
        mask = mask.copy()
        if rng.random() < self.p_flip:
            points[..., 0] *= -1.0
            points, mask = points[:, self._perm], mask[:, self._perm]
        if rng.random() < self.p_affine:
            angle = rng.uniform(-self.rotate, self.rotate)
            c, s = np.cos(angle), np.sin(angle)
            rot = np.array([[c, -s], [s, c]], np.float32)
            shear = np.array(
                [[1.0, rng.uniform(-self.shear, self.shear)], [rng.uniform(-self.shear, self.shear), 1.0]],
                np.float32,
            )
            scale = rng.uniform(*self.scale_range)
            matrix = (rot @ shear * scale).astype(np.float32)
            points[..., :2] = points[..., :2] @ matrix.T + rng.uniform(
                -self.shift, self.shift, size=2
            ).astype(np.float32)
            points[..., 2] *= scale
        if self.noise_std > 0:
            points = points + rng.normal(0.0, self.noise_std, size=points.shape).astype(np.float32)

        frame_drop = rng.random(points.shape[0]) < self.p_frame_drop
        mask[frame_drop] = 0
        for hand in range(NUM_HANDS):
            if rng.random() < self.p_hand_drop:
                mask[:, hand * NUM_HAND_POINTS : (hand + 1) * NUM_HAND_POINTS] = 0
        if rng.random() < self.p_finger_drop:
            hand = int(rng.integers(NUM_HANDS))
            finger = int(rng.integers(5))
            start = hand * NUM_HAND_POINTS + 1 + finger * 4
            mask[:, start : start + 4] = 0
        points = points * mask[..., None]
        return points.astype(np.float32), mask.astype(np.float32)
