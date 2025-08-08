import os
from typing import Tuple

import cv2
import numpy as np
from PIL import Image, ImageChops


def remove_black_borders(img: Image) -> Image:
    background = Image.new(img.mode, img.size, img.getpixel((0, 0)))

    diff = ImageChops.difference(img, background)
    diff = ImageChops.add(diff, diff, 2.0, -100)

    bbox = diff.getbbox()
    if not bbox:
        return img, (0, 0)

    new_img = img.crop(bbox)
    return new_img, (
        (img.size[1] - new_img.size[1]) / 2,
        (img.size[0] - new_img.size[0]) / 2,
    )


def load_img(
    img_filename: str, base_path: str = "", size=None, remove_borders: bool = False
) -> Tuple[np.ndarray, Tuple[int, int], Tuple[int, int]]:
    img_path = os.path.join(base_path, img_filename)
    pil_img = Image.open(img_path)

    original_shape = pil_img.size[::-1]

    if remove_borders:
        pil_img, removed_borders = remove_black_borders(pil_img)
    else:
        removed_borders = (0, 0)

    img = np.array(pil_img)

    if size is None:
        return img, original_shape, removed_borders

    if img.shape[:2] != size:
        if img.shape[0] > img.shape[1]:
            img = cv2.resize(img, size)
        else:
            img = cv2.resize(img, size[::-1])

    return img, original_shape, removed_borders
