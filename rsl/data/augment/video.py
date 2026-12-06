"""Train-time augmentations for RGB clips. One random transform is applied consistently to all frames."""

import cv2
import numpy as np


class VideoAugment:
    def __init__(
        self,
        p_flip: float = 0.5,
        scale_range: tuple[float, float] = (0.85, 1.15),
        rotate_deg: float = 10.0,
        shift: float = 0.1,
        p_affine: float = 0.8,
        brightness: float = 0.2,
        contrast: float = 0.2,
        saturation: float = 0.2,
        p_color: float = 0.8,
        p_gray: float = 0.05,
        pad_value: int = 114,
    ) -> None:
        self.p_flip = p_flip
        self.scale_range = tuple(scale_range)
        self.rotate_deg = rotate_deg
        self.shift = shift
        self.p_affine = p_affine
        self.brightness = brightness
        self.contrast = contrast
        self.saturation = saturation
        self.p_color = p_color
        self.p_gray = p_gray
        self.pad_value = pad_value

    def __call__(self, clip: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """clip: uint8 [T, S, S, 3] RGB (already letterboxed)."""
        t, h, w, _ = clip.shape
        if rng.random() < self.p_flip:
            clip = clip[:, :, ::-1]
        if rng.random() < self.p_affine:
            angle = rng.uniform(-self.rotate_deg, self.rotate_deg)
            scale = rng.uniform(*self.scale_range)
            matrix = cv2.getRotationMatrix2D((w / 2, h / 2), angle, scale)
            matrix[:, 2] += rng.uniform(-self.shift, self.shift, size=2) * np.array([w, h])
            border = (self.pad_value,) * 3
            clip = np.stack(
                [cv2.warpAffine(f, matrix, (w, h), flags=cv2.INTER_LINEAR, borderValue=border) for f in clip]
            )
        clip = clip.astype(np.float32)
        if rng.random() < self.p_color:
            clip = clip * rng.uniform(1 - self.brightness, 1 + self.brightness)
            mean = clip.mean()
            clip = (clip - mean) * rng.uniform(1 - self.contrast, 1 + self.contrast) + mean
            gray = clip.mean(axis=-1, keepdims=True)
            clip = (clip - gray) * rng.uniform(1 - self.saturation, 1 + self.saturation) + gray
        if rng.random() < self.p_gray:
            clip = np.repeat(clip.mean(axis=-1, keepdims=True), 3, axis=-1)
        return np.clip(clip, 0, 255).astype(np.uint8)
