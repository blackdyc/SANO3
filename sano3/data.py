"""Local benchmark images, label decoding and deterministic evaluation order."""
from pathlib import Path

import cv2
import numpy as np


def image_mask_pairs(spec, data_root=None):
    root = Path(data_root or spec['root'])
    images = root / spec['image_dir']
    masks = root / spec['mask_dir']
    if not images.is_dir():
        raise FileNotFoundError(f'Image directory does not exist: {images}')
    suffix = spec['image_suffix']
    paths = sorted((p for p in images.rglob('*') if p.is_file() and p.name.endswith(suffix)),
                   key=lambda p: p.relative_to(images).as_posix())
    if not paths:
        raise FileNotFoundError(f'No {suffix} images in {images}')
    pairs = []
    for image in paths:
        relative = str(image.relative_to(images))[:-len(suffix)] + spec['mask_suffix']
        mask = masks / relative
        if not mask.is_file():
            raise FileNotFoundError(f'Missing annotation: {mask}')
        pairs.append((image, mask))
    return pairs


def _decode(path, flags):
    # Loading bytes first also handles non-ASCII paths on Windows.
    pixels = cv2.imdecode(np.frombuffer(Path(path).read_bytes(), dtype=np.uint8), flags)
    if pixels is None:
        raise ValueError(f'Cannot decode file: {path}')
    return pixels


def image_size(path):
    return _decode(path, cv2.IMREAD_COLOR).shape[:2]


def read_mask(path, reduce_zero_label=False):
    # Adapted from OpenMMLab MMSegmentation's LoadAnnotations (Apache-2.0).
    mask = _decode(path, cv2.IMREAD_UNCHANGED).squeeze().astype(np.uint8)
    if mask.ndim != 2:
        raise ValueError(f'Expected a single-channel label map: {path}')
    if reduce_zero_label:
        mask[mask == 0] = 255
        mask = mask - 1
        mask[mask == 254] = 255
    return mask
